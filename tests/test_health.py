from fastapi.testclient import TestClient

from ldr.api.main import app, get_db


def test_health_does_not_touch_the_database() -> None:
    # Render la llama cada pocos segundos: si abriera una conexión, Neon nunca se suspendería.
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
