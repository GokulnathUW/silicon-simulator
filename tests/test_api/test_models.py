from api.main import app
from api.routes import models as models_route

def test_get_models(client, test_db_path, test_models_db, monkeypatch):
    """Return active models grouped by provider."""
    monkeypatch.setattr(models_route, "MODEL_INFO_DB_PATH", test_db_path)

    response = client.get(app.url_path_for("get_models"))

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": 1,
            "name": "TypeSafe",
            "models": [
                {"id": 101, "name": "jev-latest"},
                {"id": 102, "name": "jev-another"},
            ],
        },
        {
            "id": 2,
            "name": "OpenAI",
            "models": [
                {"id": 201, "name": "gpt-6.1-terra"},
            ],
        },
    ]


def test_get_models_database_not_found(client, tmp_path, monkeypatch):
    """Return 404 when the models database does not exist."""
    db_path = tmp_path / "missing_models.db"
    monkeypatch.setattr(models_route, "MODEL_INFO_DB_PATH", db_path)

    response = client.get(app.url_path_for("get_models"))

    assert response.status_code == 404
    assert response.json() == {"detail": "Models database not found"}
