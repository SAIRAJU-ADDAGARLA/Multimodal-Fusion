"""Phase 1 smoke tests for FastAPI application and health endpoint."""

from fastapi.testclient import TestClient

from app.main import app


def test_root_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["health"] == "/api/health"
    assert payload["docs"] == "/docs"


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database_connected"] is True
    assert payload["storage"]["data_dir_ready"] is True
    assert payload["storage"]["models_dir_ready"] is True
    assert payload["storage"]["reports_dir_ready"] is True
    assert "research prototype" in payload["disclaimer"].lower()
