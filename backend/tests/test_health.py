from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_health_endpoint_uses_isolated_database(tmp_path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    app = create_app(settings)

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_endpoint_allows_local_frontend_origin(tmp_path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    app = create_app(settings)

    with TestClient(app) as client:
        response = client.get(
            "/api/health", headers={"Origin": "http://127.0.0.1:5173"}
        )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    )


def test_health_endpoint_rejects_unknown_origin(tmp_path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    app = create_app(settings)

    with TestClient(app) as client:
        response = client.get(
            "/api/health", headers={"Origin": "http://evil.example.com"}
        )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_embedding_health_does_not_load_model_or_expose_paths(tmp_path) -> None:
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'test.db'}", embedding_model_path=tmp_path / "missing-model")
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.get("/api/embeddings/health")
        assert response.status_code == 200
        assert response.json()["model_directory_present"] is False
        assert response.json()["model_loaded"] is False
        assert response.json()["expected_dimension"] == 384
        assert str(tmp_path) not in response.text
        assert app.state.embedding_provider._model is None