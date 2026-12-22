import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import version
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette import EventSourceResponse

from ldr.api.limits import BodySizeLimit, client_ip, client_key, record_ask, refund_ask
from ldr.api.schemas import ASK_RESPONSES
from ldr.config import Settings, get_settings
from ldr.db import connect
from ldr.embed.base import Embedder
from ldr.embed.factory import make_embedder
from ldr.generate.answer import QUOTA_EXHAUSTED, answer_events
from ldr.generate.gemini_client import GeminiClient
from ldr.generate.llm import LLMClient, LLMUnavailableError, QuotaExhaustedError
from ldr.retrieve.rerank import FastembedReranker, Reranker
from ldr.retrieve.retriever import Mode, Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

DbOpener = Callable[[], AbstractContextManager[psycopg.Connection]]


@dataclass
class Services:
    """Lo caro de crear (modelos, cliente del LLM) se crea UNA vez al arrancar, no en cada request."""

    embedder: Embedder
    reranker: Reranker | None
    llm: LLMClient | None  # None si no hay GEMINI_API_KEY: /ask responde 503 en vez de romperse


def require_client_salt(settings: Settings) -> None:
    """Sin sal, el hash de una IPv4 se revierte probándolas todas: sería guardar las IPs casi a la vista.

    Solo importa donde se guardan IPs reales: detrás de un proxy y con límite diario. En local no se pide.
    """
    stores_ips = bool(settings.client_ip_header) and settings.ask_daily_limit > 0
    if stores_ips and not settings.client_hash_salt.get_secret_value().strip():
        raise RuntimeError("Falta CLIENT_HASH_SALT: sin ella, las IPs guardadas se pueden revertir")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    require_client_salt(settings)
    services = Services(
        # En /ask online no conviene esperar los 5 reintentos con backoff largo pensados para ingesta.
        embedder=make_embedder(settings, max_attempts=3, base_delay=1.0),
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
    try:
        yield
    finally:
        if hasattr(services.embedder, "close"):
            services.embedder.close()
        if services.llm is not None and hasattr(services.llm, "close"):
            services.llm.close()


# La versión sale del paquete (pyproject.toml): una sola fuente de verdad, que es la que lleva el tag.
app = FastAPI(title="living-docs-rag", version=version("ldr"), lifespan=lifespan)
# Una pregunta de 1000 caracteres ocupa unos pocos KB en JSON: 16 KB deja margen de sobra.
app.add_middleware(BodySizeLimit, max_bytes=16 * 1024)
# CORS va último para quedar por FUERA de los demás: así también los errores (413, 429) llevan sus
# headers, y el navegador muestra el error real en vez de un "CORS error".
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_origin_regex=get_settings().cors_origin_regex,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    # Sin esto, el JavaScript del frontend no puede leer cuándo se renueva el límite.
    expose_headers=["Retry-After"],
)


def get_db() -> Iterator[psycopg.Connection]:
    # autocommit: la API solo lee, salvo el contador del límite, que tiene que guardarse en el momento
    # (en su propia transacción corta) y no quedar bloqueando la fila hasta que termine el request.
    with connect(autocommit=True) as conn:
        yield conn


def get_db_opener() -> DbOpener:
    """Para abrir una conexión corta durante el stream, cuando la de `get_db` ya se cerró."""
    return lambda: connect(vector=False, autocommit=True)


def get_services(request: Request) -> Services:
    return request.app.state.services


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000)
    # vector y no hybrid: en los evals (evals/results/20261122-131606.json) vector sacó 0.89 de recall@5
    # contra 0.76 de hybrid y nunca perdió en una pregunta. La léxica es débil (y casi nula en
    # español, porque el corpus está en inglés), y la fusión RRF le metía ese ruido.
    mode: Mode = "vector"
    strategy: str = Field(default="markdown", pattern="^(markdown|recursive)$")
    k: int = Field(default=5, ge=1, le=10)
    rerank: bool = False


# scope="function": la conexión se cierra al terminar la función del endpoint. Por defecto FastAPI la
# cierra DESPUÉS de enviar la respuesta, y en /ask eso la retenía todo el stream del LLM.
Db = Annotated[psycopg.Connection, Depends(get_db, scope="function")]


def error(code: str, message: str) -> dict[str, str]:
    """El `detail` de los errores de /ask: un `code` estable para el frontend y un mensaje para el usuario."""
    return {"code": code, "message": message}


@app.exception_handler(psycopg.OperationalError)
def db_unavailable(_request: Request, exc: psycopg.OperationalError) -> JSONResponse:
    logger.error("base de datos no disponible: %s", exc)
    detail = error(
        "unavailable", "La base de datos no está disponible ahora. Intenta en un momento."
    )
    return JSONResponse(status_code=503, content={"detail": detail})


@app.get("/health")
def health(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    """Solo comprueba que la API responde. NO toca la base, a propósito.

    El frontend la usa para despertar el servidor, y un monitor podría llamarla cada pocos segundos. Si
    consultara la base, Neon nunca podría suspenderse y gastaría las horas de cómputo del plan gratis.
    Para revisar la base está /health/db. `version` es el commit desplegado.
    """
    return {"status": "ok", "version": settings.app_version}


@app.get("/health/db")
def health_db(conn: Db) -> dict[str, str]:
    """Comprueba que hay conexión a la BD y que pgvector está instalado."""
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return {"status": "ok", "pgvector": row[0] if row else "missing"}


@app.post("/ask", response_class=EventSourceResponse, responses=ASK_RESPONSES)
def ask(
    body: AskRequest,
    request: Request,
    conn: Db,
    open_db: Annotated[DbOpener, Depends(get_db_opener)],
    services: Annotated[Services, Depends(get_services)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EventSourceResponse:
    """Responde en streaming (Server-Sent Events): eventos `sources`, `delta`*, y `done` o `error`.

    La búsqueda se hace ANTES de empezar a transmitir: así la conexión a la BD se libera al terminar esta
    función (ver `Db`), y el stream solo depende del LLM.

    Si fallamos sin haber escrito nada, la pregunta no le cuenta al visitante en su límite diario.
    """
    deadline = time.monotonic() + settings.ask_first_text_timeout_s
    if services.llm is None:
        raise HTTPException(
            503, error("not_configured", "El servidor no tiene un modelo configurado.")
        )
    if body.rerank and services.reranker is None:
        raise HTTPException(
            400, error("rerank_disabled", "El reranker no está habilitado en este servidor.")
        )
    usage = None
    if settings.ask_daily_limit > 0:
        ip = client_ip(request, settings.client_ip_header)
        usage = record_ask(conn, client_key(ip, settings.client_hash_salt.get_secret_value()))
        if usage.count > settings.ask_daily_limit:
            raise HTTPException(
                429,
                error(
                    "rate_limited",
                    f"Llegaste al límite de {settings.ask_daily_limit} preguntas por día de esta "
                    "demo. Vuelve mañana.",
                ),
                headers={"Retry-After": str(usage.retry_after_s)},
            )
    retriever = Retriever(
        services.embedder,
        strategy=body.strategy,
        reranker=services.reranker if body.rerank else None,
    )
    start = time.perf_counter()
    try:
        hits = retriever.search(conn, body.question, mode=body.mode, k=body.k, deadline=deadline)
    except LLMUnavailableError as exc:
        # Con embeddings por API, buscar también depende de Gemini (cuota, caídas).
        logger.error("búsqueda falló: %s", exc)
        if usage:
            refund_ask(conn, usage)
        detail = (
            QUOTA_EXHAUSTED
            if isinstance(exc, QuotaExhaustedError)
            else error(
                "unavailable", "La búsqueda no está disponible ahora. Intenta en un momento."
            )
        )
        raise HTTPException(503, detail) from exc
    retrieval_ms = (time.perf_counter() - start) * 1000

    def refund() -> None:
        if not usage:
            return
        try:
            with open_db() as short_conn:
                refund_ask(short_conn, usage)
        except psycopg.Error as exc:
            # El usuario tiene que recibir igual su evento `error`.
            logger.error("no se pudo devolver la pregunta: %s", exc)

    return EventSourceResponse(
        answer_events(
            services.llm,
            body.question,
            hits,
            retrieval_ms,
            deadline=deadline,
            on_no_answer=refund,
        )
    )
