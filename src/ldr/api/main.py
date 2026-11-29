import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse

from ldr.config import get_settings
from ldr.db import connect
from ldr.embed.base import Embedder
from ldr.embed.factory import make_embedder
from ldr.generate.answer import answer_events
from ldr.generate.gemini_client import GeminiClient
from ldr.generate.llm import LLMClient, LLMUnavailableError
from ldr.retrieve.rerank import FastembedReranker, Reranker
from ldr.retrieve.retriever import Mode, Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@dataclass
class Services:
    """Lo caro de crear (modelos, cliente del LLM) se crea UNA vez al arrancar, no en cada request."""

    embedder: Embedder
    reranker: Reranker | None
    llm: LLMClient | None  # None si no hay GEMINI_API_KEY: /ask responde 503 en vez de romperse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    services = Services(
        embedder=make_embedder(settings),
        # Construirlo no carga el modelo (se carga al primer uso), pero si no está habilitado ni existe.
        reranker=FastembedReranker(settings.reranker_model, settings.models_dir)
        if settings.rerank_enabled
        else None,
        llm=GeminiClient(settings.gemini_api_key.get_secret_value(), settings.gemini_model)
        if settings.gemini_api_key
        else None,
    )
    if settings.warmup_models and not settings.embedding_model.startswith("gemini-"):
        # Carga el modelo local ahora (unos segundos al arrancar) para que la primera pregunta no lo
        # pague: sin esto, la búsqueda tardaba ~3 s en la primera pregunta y ~50 ms en las siguientes.
        # Con embeddings por API no hay nada que cargar, y el warmup gastaría un request de cuota.
        services.embedder.embed_query("warmup")
    app.state.services = services
    yield


app = FastAPI(title="living-docs-rag", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def get_db() -> Iterator[psycopg.Connection]:
    with connect() as conn:
        yield conn


def get_services(request: Request) -> Services:
    return request.app.state.services


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    # vector y no hybrid: en los evals (evals/results/20261122-131606.json) vector sacó 0.89 de recall@5
    # contra 0.76 de hybrid y nunca perdió en una pregunta. La léxica es débil (y casi nula en
    # español, porque el corpus está en inglés), y la fusión RRF le metía ese ruido.
    mode: Mode = "vector"
    strategy: str = Field(default="markdown", pattern="^(markdown|recursive)$")
    k: int = Field(default=5, ge=1, le=10)
    rerank: bool = False


Db = Annotated[psycopg.Connection, Depends(get_db)]


@app.get("/health")
def health(conn: Db) -> dict[str, str]:
    """Comprueba que la API responde, que hay conexión a la BD y que pgvector está instalado."""
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return {"status": "ok", "pgvector": row[0] if row else "missing"}


@app.post("/ask")
def ask(
    body: AskRequest,
    conn: Db,
    services: Annotated[Services, Depends(get_services)],
) -> EventSourceResponse:
    """Responde en streaming (Server-Sent Events): eventos `sources`, `delta`*, y `done` o `error`.

    La búsqueda se hace ANTES de empezar a transmitir: así la conexión a la BD se libera al terminar el
    request, y el stream solo depende del LLM.
    """
    if services.llm is None:
        raise HTTPException(503, "GEMINI_API_KEY no está configurada")
    if body.rerank and services.reranker is None:
        raise HTTPException(400, "El reranker no está habilitado en este servidor")
    retriever = Retriever(
        services.embedder,
        strategy=body.strategy,
        reranker=services.reranker if body.rerank else None,
    )
    start = time.perf_counter()
    try:
        hits = retriever.search(conn, body.question, mode=body.mode, k=body.k)
    except LLMUnavailableError as exc:
        # Con embeddings por API, buscar también depende de Gemini (cuota, caídas).
        logging.getLogger(__name__).error("búsqueda falló: %s", exc)
        raise HTTPException(
            503, "La búsqueda no está disponible ahora. Intenta en un momento."
        ) from exc
    retrieval_ms = (time.perf_counter() - start) * 1000
    return EventSourceResponse(answer_events(services.llm, body.question, hits, retrieval_ms))
