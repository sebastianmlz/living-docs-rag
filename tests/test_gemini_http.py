"""El SDK real contra un servidor local, sin depender de Gemini ni de sus cuotas."""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx2
import pytest

from ldr.generate import gemini_client
from ldr.generate.llm import Delta, LLMUnavailableError, QuotaExhaustedError, Usage


@pytest.fixture
def gemini(monkeypatch):
    responses = []
    deadlines = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            deadlines.append(self.headers.get("X-Server-Timeout"))
            code = responses.pop(0)
            if code is None:
                time.sleep(0.5)
                return
            self.send_response(code)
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

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        original = gemini_client.http_options

        def local_options(timeout_s, server_timeout_s):
            options = original(timeout_s, server_timeout_s)
            options.base_url = f"http://127.0.0.1:{server.server_port}"
            options.client_args = {"trust_env": False}
            return options

        monkeypatch.setattr(gemini_client, "http_options", local_options)
        client = gemini_client.GeminiClient(
            "fake-key", "gemini-test", timeout_s=0.2, max_attempts=2, base_delay=0
        )
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield client, responses, deadlines
        finally:
            client._client.close()
            server.shutdown()
            thread.join()


def test_sdk_timeout_retries_until_unavailable(gemini):
    client, responses, deadlines = gemini
    responses.extend([None, None])
    with pytest.raises(LLMUnavailableError, match="timeout") as exc:
        list(client.stream("system", "user"))
    assert isinstance(exc.value.__cause__, httpx2.ReadTimeout)
    assert len(deadlines) == 2


def test_sdk_retries_503_then_streams_with_server_deadline(gemini):
    client, responses, deadlines = gemini
    responses.extend([503, 200])
    assert list(client.stream("system", "user")) == [Delta("Hola"), Delta(usage=Usage(12, 3))]
    assert deadlines == ["120", "120"]


def test_sdk_daily_quota_is_not_retried(gemini):
    client, responses, deadlines = gemini
    responses.append(429)
    with pytest.raises(QuotaExhaustedError, match="429 RESOURCE_EXHAUSTED"):
        list(client.stream("system", "user"))
    assert len(deadlines) == 1
