"""Embeddings por API (Gemini): la API queda liviana porque no carga ningún modelo en memoria.

Medido el 2026-11-27: el modelo local (embeddinggemma-300m) ocupa unos 590 MB de RAM, más que los
512 MB del plan gratuito de Render. Con este embedder el modelo corre en los servidores de Google.

Lo que hay que respetar del free tier (aistudio.google.com/rate-limit, noviembre de 2026):
100 requests y 30.000 tokens por minuto, 1.000 requests por día. Un `Pacer` espera antes de pasarse
del minuto, así la ingesta no choca con errores 429 por ritmo.

OJO, medido el 2026-11-27: para la cuota, CADA TEXTO cuenta como un request, aunque viajen 50 en una
misma llamada (968 vectores + 4 de una prueba + ~28 del lote cortado = las 1.000 del día). Los lotes
ahorran llamadas HTTP, no cuota: con el free tier se pueden embeber como mucho 1.000 textos por día.
El corpus markdown son 1.228 chunks, así que cargarlo desde cero toma dos días; para llevarlo a otra
base conviene copiar los vectores ya calculados en vez de volver a pedirlos.

Ojo con el free tier: Google usa lo que se le manda para mejorar sus productos. La documentación de
FastAPI es pública, pero las preguntas de los usuarios también pasan por aquí.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator

import numpy as np
from google import genai
from google.genai import types

from ldr.generate.gemini_client import GEMINI_API_VERSION, attempt_options, with_retries

logger = logging.getLogger(__name__)

# El mismo formato que embeddinggemma (son de la misma familia). gemini-embedding-2 no acepta el
# parámetro task_type: la tarea va escrita en el texto (ai.google.dev/gemini-api/docs/embeddings).
DOCUMENT_TEMPLATE = "title: {title} | text: {text}"
QUERY_TEMPLATE = "task: search result | query: {text}"


def estimate_tokens(text: str) -> int:
    """Estimación conservadora (~3 caracteres por token): sirve para no pasarse del límite por minuto.

    Contarlos de verdad costaría un request a la API por texto, justo lo que se quiere ahorrar.
    """
    return len(text) // 3 + 1


class Pacer:
    """Ventana deslizante de 60 s: antes de cada llamada espera lo necesario para no pasarse de
    `tokens_per_minute` ni de `requests_per_minute` (contando cada texto como un request, como Google)."""

    def __init__(
        self,
        tokens_per_minute: int,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.tokens_per_minute = tokens_per_minute
        self.requests_per_minute = requests_per_minute
        self._clock = clock
        self._sleep = sleep
        # (momento, tokens, requests) de cada llamada
        self._sent: deque[tuple[float, int, int]] = deque()
        self._lock = threading.Lock()

    def wait(self, tokens: int, requests: int = 1) -> None:
        while True:
            with self._lock:
                now = self._clock()
                while self._sent and now - self._sent[0][0] >= 60:
                    self._sent.popleft()
                used_tokens = sum(t for _, t, _ in self._sent)
                used_requests = sum(r for _, _, r in self._sent)
                if not self._sent or (
                    used_tokens + tokens <= self.tokens_per_minute
                    and used_requests + requests <= self.requests_per_minute
                ):
                    self._sent.append((now, tokens, requests))
                    return
                pause = 60 - (now - self._sent[0][0]) + 0.1
            logger.info("embeddings: límite por minuto, espero %.0f s", pause)
            self._sleep(pause)


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-2",
        dim: int = 768,
        *,
        tokens_per_minute: int = 27_000,  # 10% debajo del límite: la estimación no es exacta
        requests_per_minute: int = 90,
        max_texts_per_request: int = 50,
        max_tokens_per_request: int = 12_000,
        timeout_s: float = 30.0,
        max_attempts: int = 5,
        base_delay: float = 5.0,
        pacer: Pacer | None = None,
    ) -> None:
        self.model = model
        self.dim = dim
        # Lo que se guarda en chunk_embeddings.model: la dimensión cambia el espacio de los vectores,
        # así que 768 y 1536 del mismo modelo son modelos distintos para la base.
        self.model_name = f"{model}:{dim}"
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version=GEMINI_API_VERSION, timeout=int(timeout_s * 1000)
            ),
        )
        self._config = types.EmbedContentConfig(output_dimensionality=dim)
        self._max_texts = max_texts_per_request
        self._max_tokens = max_tokens_per_request
        self._timeout_s = timeout_s
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._pacer = pacer or Pacer(tokens_per_minute, requests_per_minute)

    def close(self) -> None:
        self._client.close()

    def embed_documents(self, items: list[tuple[str, str]]) -> list[np.ndarray]:
        texts = [DOCUMENT_TEMPLATE.format(title=t or "none", text=x) for t, x in items]
        vectors: list[np.ndarray] = []
        for batch in self._batches(texts):
            vectors.extend(self._embed(batch))
        return vectors

    def embed_query(self, query: str, *, deadline: float | None = None) -> np.ndarray:
        return self._embed([QUERY_TEMPLATE.format(text=query)], deadline)[0]

    def _batches(self, texts: list[str]) -> Iterator[list[str]]:
        batch: list[str] = []
        tokens = 0
        for text in texts:
            n = estimate_tokens(text)
            if batch and (len(batch) == self._max_texts or tokens + n > self._max_tokens):
                yield batch
                batch, tokens = [], 0
            batch.append(text)
            tokens += n
        if batch:
            yield batch

    def _embed(self, texts: list[str], deadline: float | None = None) -> list[np.ndarray]:
        # Cada texto en su propio Content: con gemini-embedding-2, varios textos dentro de UN Content
        # devuelven un solo vector que mezcla todos.
        contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]

        def call() -> list[np.ndarray]:
            response = self._client.models.embed_content(
                model=self.model,
                contents=contents,
                config=self._config.model_copy(
                    update={"http_options": attempt_options(self._timeout_s, deadline)}
                ),
            )
            embeddings = response.embeddings or []
            if len(embeddings) != len(texts):
                raise ValueError(f"{len(texts)} textos pero {len(embeddings)} vectores de Gemini")
            return [np.asarray(e.values, dtype=np.float32) for e in embeddings]

        self._pacer.wait(sum(estimate_tokens(t) for t in texts), requests=len(texts))
        return with_retries(
            call,
            model=self.model,
            max_attempts=self._max_attempts,
            base_delay=self._base_delay,
            deadline=deadline,
        )
