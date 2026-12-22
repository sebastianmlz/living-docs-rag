import json
import time
from contextlib import nullcontext

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_pipeline import ERRORS_DOC, QUERY_DOC

from ldr.api.limits import client_key, record_ask, refund_ask
from ldr.api.main import Services, app, get_db, get_db_opener, get_services
from ldr.api.schemas import ErrorResponse
from ldr.config import Settings, get_settings
from ldr.generate.llm import Delta, LLMUnavailableError, QuotaExhaustedError, Usage
from ldr.generate.prompts import NO_ANSWER
from ldr.ingest.pipeline import ingest


class FakeLLM:
    model = "fake-llm"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.error: type[LLMUnavailableError] = LLMUnavailableError
        self.calls = 0
        self.deadline: float | None = None

    def stream(self, system: str, user: str, *, deadline: float | None = None):
        self.calls += 1
        self.deadline = deadline
        if self.fail:
            raise self.error("down")
        yield Delta(text="Usa `None` como valor por defecto ")
        yield Delta(text="[1].")
        yield Delta(usage=Usage(200, 12))


def parse_sse(body: str) -> list[tuple[str, object]]:
    events = []
    for block in body.replace("\r\n", "\n").strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


LIMIT = 3


@pytest.fixture
def client(conn, embedder):
    """La API con la BD de pruebas, el embedder falso y un LLM falso (no se llama a Gemini)."""
    llm = FakeLLM()
    settings = Settings(
        ask_daily_limit=LIMIT,
        client_ip_header="CF-Connecting-IP",
        client_hash_salt=SecretStr("test-salt"),
    )
    app.dependency_overrides[get_db] = lambda: conn
    app.dependency_overrides[get_db_opener] = lambda: lambda: nullcontext(conn)
    app.dependency_overrides[get_services] = lambda: Services(embedder, None, llm)
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app), llm
    app.dependency_overrides.clear()


def test_ask_streams_sources_then_text_then_metrics(client, conn, embedder) -> None:
    http, _llm = client
    ingest(
        conn, [QUERY_DOC, ERRORS_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens
    )
    response = http.post("/ask", json={"question": "how to make a query parameter optional?"})

    assert response.status_code == 200
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources" and names[-1] == "done"
    assert (
        "".join(d["text"] for n, d in events if n == "delta")
        == "Usa `None` como valor por defecto [1]."
    )
    assert events[0][1][0]["url"].startswith("https://example.test/tutorial/")
    assert events[-1][1]["input_tokens"] == 200


def test_ask_without_sources_does_not_call_the_llm(client) -> None:
    http, llm = client  # base vacía: no hay nada que recuperar
    events = parse_sse(http.post("/ask", json={"question": "anything at all?"}).text)

    assert llm.calls == 0
    assert ("delta", {"text": NO_ANSWER}) in events


def test_llm_failure_becomes_an_error_event(client, conn, embedder) -> None:
    http, llm = client
    llm.fail = True
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    events = parse_sse(http.post("/ask", json={"question": "query parameter optional"}).text)

    assert events[-1][0] == "error"


def test_ask_validates_the_request(client) -> None:
    http, _llm = client

    assert http.post("/ask", json={"question": "hi"}).status_code == 422  # muy corta
    assert http.post("/ask", json={"question": "   "}).status_code == 422  # solo espacios
    assert http.post("/ask", json={"question": "valid question", "k": 50}).status_code == 422


def test_ask_without_api_key_is_503(client, embedder) -> None:
    http, _llm = client
    app.dependency_overrides[get_services] = lambda: Services(embedder, None, None)

    assert http.post("/ask", json={"question": "valid question"}).status_code == 503


def test_rerank_is_refused_when_the_server_has_it_disabled(client) -> None:
    # En producción no hay reranker: usó ~4 GB de RAM en los evals y tumbaría el servidor.
    http, llm = client
    response = http.post("/ask", json={"question": "valid question", "rerank": True})

    assert response.status_code == 400
    assert llm.calls == 0


class DownEmbedder:
    """Embeddings por API caídos o sin cuota: la búsqueda misma falla antes de llamar al LLM."""

    model_name = "test/down"
    dim = 64

    def embed_documents(self, items):
        raise LLMUnavailableError("down")

    def embed_query(self, query, *, deadline=None):
        raise LLMUnavailableError("down")


def test_search_failure_is_503_not_500(client) -> None:
    http, llm = client
    app.dependency_overrides[get_services] = lambda: Services(DownEmbedder(), None, llm)

    response = http.post("/ask", json={"question": "valid question"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "unavailable"
    assert llm.calls == 0


class NoQuotaEmbedder(DownEmbedder):
    def embed_query(self, query, *, deadline=None):
        raise QuotaExhaustedError("429 PerDay")


def test_search_without_daily_quota_says_so(client) -> None:
    http, llm = client
    app.dependency_overrides[get_services] = lambda: Services(NoQuotaEmbedder(), None, llm)

    response = http.post("/ask", json={"question": "valid question"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "quota_exhausted"


def test_llm_without_daily_quota_becomes_a_quota_error_event(client, conn, embedder) -> None:
    http, llm = client
    llm.fail, llm.error = True, QuotaExhaustedError
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    events = parse_sse(http.post("/ask", json={"question": "query parameter optional"}).text)

    assert events[-1] == ("error", {"code": "quota_exhausted", "message": events[-1][1]["message"]})
    # El detalle interno (modelo, cuota de Google) no llega al usuario.
    assert "429" not in events[-1][1]["message"]


def ask_from(http, ip: str | None = None, **headers: str):
    if ip:
        headers["CF-Connecting-IP"] = ip
    return http.post("/ask", json={"question": "valid question"}, headers=headers)


def test_each_visitor_has_a_daily_limit(client) -> None:
    http, _llm = client

    assert [ask_from(http, "203.0.113.7").status_code for _ in range(LIMIT)] == [200] * LIMIT
    blocked = ask_from(http, "203.0.113.7")
    assert blocked.status_code == 429
    assert blocked.json()["detail"]["code"] == "rate_limited"
    assert 0 < int(blocked.headers["Retry-After"]) <= 25 * 3600
    # Otro visitante no se ve afectado.
    assert ask_from(http, "198.51.100.20").status_code == 200


def test_a_spoofed_x_forwarded_for_does_not_reset_the_limit(client) -> None:
    # Solo cuenta el header configurado: inventar un X-Forwarded-For distinto no da preguntas nuevas.
    http, _llm = client
    statuses = [
        ask_from(http, "203.0.113.7", **{"X-Forwarded-For": f"10.0.0.{i}"}).status_code
        for i in range(LIMIT + 1)
    ]

    assert statuses == [200] * LIMIT + [429]


def test_the_limit_is_by_ipv6_network_not_address() -> None:
    # Con IPv6 cada usuario suele tener una red /64 entera: cambiar de dirección no da otro límite.
    same_network = client_key("2001:db8:1:2::1", "s") == client_key("2001:db8:1:2:ffff::9", "s")
    other_network = client_key("2001:db8:1:3::1", "s")

    assert same_network
    assert other_network != client_key("2001:db8:1:2::1", "s")
    assert client_key("203.0.113.7", "s") != client_key("203.0.113.7", "otra-sal")


def test_rate_limit_errors_are_readable_from_the_browser(client) -> None:
    http, _llm = client
    origin = {"Origin": "http://localhost:3000"}
    for _ in range(LIMIT):
        ask_from(http, "203.0.113.7", **origin)

    blocked = ask_from(http, "203.0.113.7", **origin)

    assert blocked.status_code == 429
    assert blocked.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "retry-after" in blocked.headers["access-control-expose-headers"].lower()


def test_other_origins_get_no_cors_headers(client) -> None:
    http, _llm = client

    response = ask_from(http, "203.0.113.7", Origin="https://evil.example")

    assert "access-control-allow-origin" not in response.headers


def test_oversized_bodies_are_rejected_before_parsing(client) -> None:
    http, llm = client
    huge = '{"question": "' + "a" * 100_000 + '"}'

    response = http.post("/ask", content=huge, headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "body_too_large"
    assert llm.calls == 0


def test_missing_content_length_returns_411_length_required(client) -> None:
    http, llm = client

    response = http.post(
        "/ask",
        content=iter([b'{"question": "valid question"}']),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 411
    assert response.json()["detail"]["code"] == "length_required"
    assert llm.calls == 0


def test_db_operational_error_is_503_not_500(client) -> None:
    http, llm = client

    def broken_db():
        raise psycopg.OperationalError("connection timeout")

    app.dependency_overrides[get_db] = broken_db
    response = http.post(
        "/ask", json={"question": "valid question"}, headers={"Origin": "http://localhost:3000"}
    )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "unavailable"
    assert "connection timeout" not in response.json()["detail"]["message"]
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert llm.calls == 0


def test_the_db_connection_is_released_before_the_answer_starts(client, conn, embedder) -> None:
    http, _llm = client
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    order: list[str] = []

    def tracked_db():
        order.append("db open")
        yield conn
        order.append("db closed")

    class RecordingLLM(FakeLLM):
        def stream(self, system: str, user: str, *, deadline: float | None = None):
            order.append("llm starts")
            yield from super().stream(system, user)

    app.dependency_overrides[get_db] = tracked_db
    app.dependency_overrides[get_services] = lambda: Services(embedder, None, RecordingLLM())
    http.post("/ask", json={"question": "query parameter optional"})

    assert order == ["db open", "db closed", "llm starts"]


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        ([Delta(usage=Usage(200, 0))], ["sources", "error"]),  # terminó sin escribir nada
        ([Delta(text="\n"), Delta(usage=Usage(200, 1))], ["sources", "delta", "error"]),
        ([Delta(text="Usa"), Delta(cut_reason="MAX_TOKENS")], ["sources", "delta", "error"]),
        ([Delta(text="Usa"), Delta(usage=Usage(200, 1))], ["sources", "delta", "done"]),
    ],
)
def test_an_empty_or_cut_answer_is_an_error_not_done(
    client, conn, embedder, caplog, deltas, expected
) -> None:
    http, llm = client
    llm.stream = lambda system, user, *, deadline=None: iter(deltas)
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    events = parse_sse(http.post("/ask", json={"question": "query parameter optional"}).text)

    assert [name for name, _ in events] == expected
    if expected[-1] == "error":
        assert events[-1][1]["code"] == "unavailable"
        # El motivo queda en el log para nosotros, no en la respuesta.
        assert "incompleta" in caplog.text
        assert "MAX_TOKENS" not in events[-1][1]["message"]


def test_search_and_answer_share_one_deadline(client, conn, embedder) -> None:
    http, llm = client
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    start = time.monotonic()
    http.post("/ask", json={"question": "query parameter optional"})

    # El mismo instante para los dos: si la búsqueda gasta tiempo, a la respuesta le queda menos.
    assert llm.deadline is not None
    assert llm.deadline == embedder.deadline
    assert 44 < llm.deadline - start < 50


def questions_used(conn) -> int:
    return conn.execute("SELECT coalesce(sum(count), 0) FROM ask_usage").fetchone()[0]


@pytest.mark.parametrize("error", [LLMUnavailableError, QuotaExhaustedError])
def test_a_question_the_llm_could_not_answer_is_refunded(client, conn, embedder, error) -> None:
    http, llm = client
    llm.fail, llm.error = True, error
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    # Más intentos que el límite: ninguno cuenta, así que nunca llega el 429.
    statuses = [ask_from(http, "203.0.113.7").status_code for _ in range(LIMIT + 1)]

    assert statuses == [200] * (LIMIT + 1)
    assert questions_used(conn) == 0


def test_a_question_whose_search_failed_is_refunded(client, conn) -> None:
    http, llm = client
    app.dependency_overrides[get_services] = lambda: Services(DownEmbedder(), None, llm)

    statuses = [ask_from(http, "203.0.113.7").status_code for _ in range(LIMIT + 1)]

    assert statuses == [503] * (LIMIT + 1)
    assert questions_used(conn) == 0


def test_an_empty_answer_is_refunded_but_a_partial_one_is_not(client, conn, embedder) -> None:
    http, llm = client
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    llm.stream = lambda system, user, *, deadline=None: iter([Delta(usage=Usage(200, 0))])
    ask_from(http, "203.0.113.7")
    assert questions_used(conn) == 0

    def cut_halfway(system, user, *, deadline=None):
        yield Delta(text="Usa `None`")
        raise LLMUnavailableError("cut")

    llm.stream = cut_halfway
    ask_from(http, "203.0.113.7")
    assert questions_used(conn) == 1  # ya leyó una parte: cuenta


def test_a_failed_refund_does_not_break_the_answer(client, conn, embedder) -> None:
    http, llm = client
    llm.fail = True
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    def broken():
        raise psycopg.OperationalError("connection timeout")

    app.dependency_overrides[get_db_opener] = lambda: broken
    events = parse_sse(ask_from(http, "203.0.113.7").text)

    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "unavailable"


def test_a_refund_never_goes_below_zero_nor_touches_other_visitors(conn) -> None:
    usage = record_ask(conn, "a")
    record_ask(conn, "b")
    refund_ask(conn, usage)
    refund_ask(conn, usage)

    assert dict(conn.execute("SELECT client, count FROM ask_usage")) == {"a": 0, "b": 1}


@pytest.mark.parametrize(
    ("answer", "not_found"),
    [
        ("Usa `None` [1].", False),
        (NO_ANSWER, True),
        (f"**{NO_ANSWER}**", True),  # el modelo a veces la resalta
        (f"Usa `None` [1]. {NO_ANSWER}", False),  # respondió una parte: hay algo que leer
    ],
)
def test_done_says_if_the_docs_did_not_have_the_answer(
    client, conn, embedder, answer, not_found
) -> None:
    http, llm = client
    # La frase llega en pedazos: la decisión es sobre el texto completo.
    llm.stream = lambda system, user, *, deadline=None: iter(
        [Delta(text=answer[:20]), Delta(text=answer[20:])]
    )
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)

    events = parse_sse(http.post("/ask", json={"question": "query parameter optional"}).text)

    assert events[-1][0] == "done"
    assert events[-1][1]["not_found"] is not_found


def test_done_says_not_found_when_nothing_was_retrieved(client) -> None:
    http, _llm = client  # base vacía
    events = parse_sse(http.post("/ask", json={"question": "anything at all?"}).text)

    assert events[-1][1]["not_found"] is True


def resolve(schema: dict, spec: dict) -> dict:
    return spec["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]


def test_openapi_describes_the_stream_and_every_error() -> None:
    spec = app.openapi()
    responses = spec["paths"]["/ask"]["post"]["responses"]

    assert set(responses) == {"200", "400", "411", "413", "422", "429", "503"}
    assert list(responses["200"]["content"]) == ["text/event-stream"]
    assert "Retry-After" in responses["429"]["headers"]
    for status in ("400", "411", "413", "429", "503"):
        schema = responses[status]["content"]["application/json"]["schema"]
        assert resolve(schema, spec)["required"] == ["detail"]


def test_the_documented_stream_matches_a_real_one(client, conn, embedder) -> None:
    # Si /ask cambia un evento y nadie actualiza el ejemplo, este test lo dice.
    http, _llm = client
    ingest(conn, [QUERY_DOC], embedder, ["markdown"], count_tokens=embedder.count_tokens)
    content = app.openapi()["paths"]["/ask"]["post"]["responses"]["200"]["content"]
    documented = dict(parse_sse(content["text/event-stream"]["example"]))
    real = dict(parse_sse(http.post("/ask", json={"question": "query parameter optional"}).text))

    assert documented.keys() == real.keys()
    assert documented["sources"][0].keys() == real["sources"][0].keys()
    assert documented["delta"].keys() == real["delta"].keys()
    assert documented["done"].keys() == real["done"].keys()


@pytest.mark.parametrize("status", [411, 413, 429, 503])
def test_real_errors_match_the_documented_schema(client, embedder, status) -> None:
    http, _llm = client
    ok = {"question": "valid question"}
    if status == 411:
        response = http.post("/ask", content=iter([b"{}"]))
    elif status == 413:
        response = http.post("/ask", content="a" * 20_000)
    elif status == 429:
        response = [http.post("/ask", json=ok) for _ in range(LIMIT + 1)][-1]
    else:
        app.dependency_overrides[get_services] = lambda: Services(embedder, None, None)
        response = http.post("/ask", json=ok)

    assert response.status_code == status
    ErrorResponse.model_validate(response.json())


def production_settings(**changes) -> Settings:
    # Embeddings por API y sin reranker, como en producción: arrancar no carga ningún modelo.
    values = {
        "gemini_api_key": SecretStr("fake"),
        "embedding_model": "gemini-embedding-2:768",
        "rerank_enabled": False,
        "client_ip_header": "x-vercel-forwarded-for",
        "client_hash_salt": SecretStr("a-long-random-value"),
        "ask_daily_limit": 5,
    }
    return Settings(**(values | changes))


@pytest.mark.parametrize("salt", ["", "   "])
def test_does_not_start_behind_a_proxy_without_a_salt(monkeypatch, salt) -> None:
    settings = production_settings(client_hash_salt=SecretStr(salt))
    monkeypatch.setattr("ldr.api.main.get_settings", lambda: settings)

    with pytest.raises(RuntimeError, match="CLIENT_HASH_SALT"), TestClient(app):
        pass


@pytest.mark.parametrize(
    "changes",
    [
        {},  # producción bien configurada
        {"client_hash_salt": SecretStr(""), "client_ip_header": None},  # desarrollo local
        {"client_hash_salt": SecretStr(""), "client_ip_header": ""},  # definida pero vacía
        {"client_hash_salt": SecretStr(""), "ask_daily_limit": 0},  # sin límite no se guarda nada
    ],
)
def test_starts_when_no_unsalted_ip_would_be_stored(monkeypatch, changes) -> None:
    settings = production_settings(**changes)
    monkeypatch.setattr("ldr.api.main.get_settings", lambda: settings)

    with TestClient(app) as http:
        assert http.get("/health").status_code == 200
