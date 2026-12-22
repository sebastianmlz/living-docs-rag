from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Lo que el resto del sistema necesita de un modelo de embeddings, sin saber cuál es.

    Cambiar fastembed por Gemini (o por otro) es escribir otra clase con estos métodos; nada más cambia.

    `model_name` es lo que se guarda junto a cada vector (chunk_embeddings.model): vectores de modelos
    distintos no se pueden comparar entre sí, así que cada búsqueda filtra por él.

    Medir los chunks NO es trabajo del embedder (ver ldr.ingest.tokens): si cada modelo los cortara
    con su propio tokenizer, dos modelos embeberían textos distintos y compararlos con los evals no
    sería justo.
    """

    model_name: str
    dim: int

    def embed_documents(self, items: list[tuple[str, str]]) -> list[np.ndarray]:
        """`items`: (título, texto). El título da contexto al fragmento (de qué página y sección viene)."""
        ...

    def embed_query(self, query: str, *, deadline: float | None = None) -> np.ndarray:
        """`deadline` (de `time.monotonic()`): hasta cuándo esperar, si el modelo es una API."""
        ...
