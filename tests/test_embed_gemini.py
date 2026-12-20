"""El embedder de Gemini sin red: el cliente de Google es falso y el reloj del Pacer también."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from test_generate import api_error

from ldr.embed.gemini_impl import GeminiEmbedder, Pacer, estimate_tokens
from ldr.generate.llm import LLMUnavailableError


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeModels:
    """Reemplaza `client.models`: guarda cada request y devuelve un vector por texto (o lo que diga
    `reply`)."""

    def __init__(self, reply=None) -> None:
        self.requests: list[dict] = []
        self.reply = reply

    def embed_content(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        if isinstance(self.reply, Exception):
            raise self.reply
        n = len(contents) if self.reply is None else self.reply
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 4) for _ in range(n)])


def embedder_with(models: FakeModels, **kwargs) -> GeminiEmbedder:
    clock = FakeClock()
    embedder = GeminiEmbedder(
        "fake-key",
        dim=4,
        base_delay=0,
        pacer=Pacer(
            kwargs.pop("tpm", 10_000), kwargs.pop("rpm", 100), clock=clock, sleep=clock.sleep
        ),
        **kwargs,
    )
    embedder._client = SimpleNamespace(models=models)
    return embedder


def texts_of(request: dict) -> list[str]:
    return [content.parts[0].text for content in request["contents"]]


def test_documents_and_queries_use_their_templates_and_the_dimension() -> None:
    models = FakeModels()
    embedder = embedder_with(models)

    vectors = embedder.embed_documents(
        [("Query Parameters > Defaults", "Use None."), ("", "Sin título")]
    )
    query = embedder.embed_query("¿cómo hago opcional un parámetro?")

    assert len(vectors) == 2 and vectors[0].dtype == np.float32
    assert query.shape == (4,)
    assert texts_of(models.requests[0]) == [
        "title: Query Parameters > Defaults | text: Use None.",
        "title: none | text: Sin título",
    ]
    assert texts_of(models.requests[1]) == [
        "task: search result | query: ¿cómo hago opcional un parámetro?"
    ]
    assert models.requests[0]["config"].output_dimensionality == 4
    assert embedder.model_name == "gemini-embedding-2:4"


def test_each_text_goes_in_its_own_content() -> None:
    # Varios textos en UN Content le devuelven a gemini-embedding-2 un solo vector mezclado.
    models = FakeModels()
    embedder_with(models).embed_documents([("t", "a"), ("t", "b"), ("t", "c")])

    assert len(models.requests[0]["contents"]) == 3
    assert all(len(c.parts) == 1 for c in models.requests[0]["contents"])


def test_documents_are_split_into_requests_by_count_and_by_tokens() -> None:
    models = FakeModels()
    embedder = embedder_with(models, max_texts_per_request=2, max_tokens_per_request=10_000)
    embedder.embed_documents([("t", "x")] * 5)
    assert [len(r["contents"]) for r in models.requests] == [2, 2, 1]

    models = FakeModels()
    big = "y" * 300  # ~100 tokens cada uno
    embedder = embedder_with(models, max_texts_per_request=50, max_tokens_per_request=250)
    embedder.embed_documents([("t", big)] * 5)
    assert [len(r["contents"]) for r in models.requests] == [2, 2, 1]


def test_a_missing_vector_is_an_error_not_a_silent_shift() -> None:
    # Si llegaran menos vectores que textos, zip los desalinearía: cada chunk con el vector de otro.
    embedder = embedder_with(FakeModels(reply=1))
    with pytest.raises(ValueError, match="2 textos pero 1 vectores"):
        embedder.embed_documents([("t", "a"), ("t", "b")])


def test_errors_that_retrying_cannot_fix_become_unavailable() -> None:
    embedder = embedder_with(FakeModels(reply=api_error(400)))
    with pytest.raises(LLMUnavailableError):
        embedder.embed_query("hola")


def test_pacer_waits_when_the_minute_is_full() -> None:
    clock = FakeClock()
    pacer = Pacer(tokens_per_minute=100, requests_per_minute=10, clock=clock, sleep=clock.sleep)

    pacer.wait(60)
    clock.now = 20
    pacer.wait(30)  # 90 en el minuto: entra sin esperar
    assert clock.slept == []

    clock.now = 30
    pacer.wait(30)  # serían 120: espera a que el primero (t=0) salga de la ventana
    assert clock.slept and clock.now >= 60


def test_pacer_counts_requests_too() -> None:
    clock = FakeClock()
    pacer = Pacer(tokens_per_minute=10_000, requests_per_minute=2, clock=clock, sleep=clock.sleep)
    pacer.wait(1)
    pacer.wait(1)
    pacer.wait(1)
    assert clock.now >= 60


def test_pacer_counts_each_text_as_a_request() -> None:
    # Google cuenta cada texto de una llamada como un request (medido con la cuota diaria).
    clock = FakeClock()
    pacer = Pacer(tokens_per_minute=10_000, requests_per_minute=100, clock=clock, sleep=clock.sleep)
    pacer.wait(10, requests=60)
    pacer.wait(10, requests=30)  # 90: entra
    assert clock.slept == []
    pacer.wait(10, requests=30)  # serían 120: espera
    assert clock.now >= 60


def test_token_estimate_is_conservative() -> None:
    # ~4 caracteres por token en inglés: estimar con 3 sobrestima y deja margen bajo el límite.
    assert estimate_tokens("a" * 300) > 300 / 4


def test_pacer_is_thread_safe_under_concurrent_calls() -> None:
    pacer = Pacer(tokens_per_minute=100_000, requests_per_minute=10_000)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: pacer.wait(10, requests=1), range(200)))

    assert len(pacer._sent) == 200
