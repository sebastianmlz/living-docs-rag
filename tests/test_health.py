from fastapi.testclient import TestClient

from ldr.api.main import app, get_db
from ldr.config import Settings


def test_health_does_not_touch_the_database() -> None:
    # Un monitor puede llamarla cada pocos segundos: si abriera una conexión, Neon nunca se suspendería.
    def no_db():
        raise AssertionError("/health no debe abrir una conexión a la base")

    app.dependency_overrides[get_db] = no_db
    try:
        response = TestClient(app).get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["version"]  # el commit desplegado ("dev" en local)


def test_health_db_reports_pgvector(conn) -> None:
    app.dependency_overrides[get_db] = lambda: conn
    try:
        response = TestClient(app).get("/health/db")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["pgvector"] != "missing"


def test_app_version_falls_back_to_vercel_commit_sha(monkeypatch) -> None:
    monkeypatch.setenv("APP_VERSION", "dev")
    monkeypatch.setenv("VERCEL_GIT_COMMIT_SHA", "vercel-sha-123")
    assert Settings().app_version == "vercel-sha-123"

    monkeypatch.setenv("APP_VERSION", "manual-sha-456")
    assert Settings().app_version == "manual-sha-456"
