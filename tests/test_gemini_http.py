"""El SDK real contra un servidor local, sin depender de Gemini ni de sus cuotas."""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx2
import pytest
from google import genai
from google.genai import types

from ldr.embed.gemini_impl import GeminiEmbedder
from ldr.generate import gemini_client
from ldr.generate.gemini_client import GeminiClient
from ldr.generate.llm import Delta, LLMUnavailableError, QuotaExhaustedError, Usage


@pytest.fixture
def server(monkeypatch):
    responses = []
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers.get("X-Server-Timeout")))
            code = responses.pop(0)
            if code is None:
                time.sleep(0.5)
                return
            self.send_response(code)
            if code == 200 and ":batchEmbedContents" in self.path:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"embeddings":[{"values":[0.0,1.0]}]}')
                return
            if code == 200:
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"candidates":[{"content":{"parts":[{"text":"Hola"}]}}]}\n\n'
                    b'data: {"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":3}}\n\n'
                )
                return
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            error = {"code": code, "status": "UNAVAILABLE", "message": "test"}
            if code == 429:
                error["status"] = "RESOURCE_EXHAUSTED"
                error["details"] = [{"violations": [{"quotaId": "GenerateRequestsPerDay"}]}]
            self.wfile.write(json.dumps({"error": error}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        original = genai.Client

        def local_client(*, api_key, http_options=None):
            options = http_options or types.HttpOptions()
            options.base_url = f"http://127.0.0.1:{httpd.server_port}"
            options.client_args = {"trust_env": False}
            return original(api_key=api_key, http_options=options)

        monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
        monkeypatch.setattr(genai, "Client", local_client)
        thread = Thread(target=httpd.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield responses, requests
        finally:
            httpd.shutdown()
            thread.join()


@pytest.fixture
def gemini(server):
    client = GeminiClient("fake-key", "gemini-test", timeout_s=0.2, max_attempts=2, base_delay=0)
    try:
        yield client, *server
    finally:
        client._client.close()


def test_sdk_timeout_retries_until_unavailable(gemini):
    client, responses, requests = gemini
    responses.extend([None, None])
    with pytest.raises(LLMUnavailableError, match="timeout") as exc:
        list(client.stream("system", "user"))
    assert isinstance(exc.value.__cause__, httpx2.ReadTimeout)
    assert len(requests) == 2


def test_sdk_retries_503_then_streams_with_server_deadline(gemini):
    client, responses, requests = gemini
    responses.extend([503, 200])
    assert list(client.stream("system", "user")) == [Delta("Hola"), Delta(usage=Usage(12, 3))]
    assert [deadline for _, deadline in requests] == ["120", "120"]
    for path, _ in requests:
        assert path.startswith("/v1beta/")


def test_sdk_attempt_only_waits_the_time_left(server, monkeypatch):
    monkeypatch.setattr(gemini_client, "MIN_ATTEMPT_S", 0.1)
    responses, requests = server
    responses.append(None)
    client = GeminiClient("fake-key", "gemini-test", timeout_s=30, base_delay=0)
    try:
        start = time.monotonic()
        with pytest.raises(LLMUnavailableError, match="timeout"):
            list(client.stream("system", "user", deadline=start + 0.3))
        assert time.monotonic() - start < 5  # y no los 30 s de un intento normal
    finally:
        client.close()
    # El plazo de Gemini para la respuesta COMPLETA no se acorta: es otro (ver http_options).
    assert [deadline for _, deadline in requests] == ["120"]


def test_sdk_embedding_only_waits_the_time_left(server, monkeypatch):
    monkeypatch.setattr(gemini_client, "MIN_ATTEMPT_S", 0.1)
    responses, requests = server
    responses.append(None)
    embedder = GeminiEmbedder("fake-key", dim=2, timeout_s=30, base_delay=0)
    try:
        start = time.monotonic()
        with pytest.raises(LLMUnavailableError, match="timeout"):
            embedder.embed_query("test", deadline=start + 0.3)
        assert time.monotonic() - start < 5
    finally:
        embedder.close()
    assert len(requests) == 1


def test_sdk_daily_quota_is_not_retried(gemini):
    client, responses, requests = gemini
    responses.append(429)
    with pytest.raises(QuotaExhaustedError, match="429 RESOURCE_EXHAUSTED"):
        list(client.stream("system", "user"))
    assert len(requests) == 1


def test_sdk_embeddings_use_v1beta(server):
    responses, requests = server
    responses.append(200)
    embedder = GeminiEmbedder("fake-key", dim=2, max_attempts=1)
    try:
        assert embedder.embed_query("test").tolist() == [0.0, 1.0]
        assert requests[0][0].startswith("/v1beta/")
    finally:
        embedder._client.close()


def test_sdk_embeddings_timeout_retries_until_unavailable(server):
    responses, requests = server
    responses.extend([None, None])
    embedder = GeminiEmbedder("fake-key", dim=2, timeout_s=0.2, max_attempts=2, base_delay=0)
    try:
        with pytest.raises(LLMUnavailableError, match="timeout") as exc:
            embedder.embed_query("test")
        assert isinstance(exc.value.__cause__, httpx2.ReadTimeout)
        assert len(requests) == 2
    finally:
        embedder._client.close()
