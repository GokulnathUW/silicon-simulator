
import sqlite3
from api.routes import campaigns as campaigns_route


def test_get_saved_campaigns(client, test_db_path, test_campaigns_db, monkeypatch):
    monkeypatch.setattr(campaigns_route, "SIMULATION_DB_PATH", test_db_path)

    response = client.get("/campaigns/saved")

    assert response.status_code == 200

    campaigns = response.json()

    assert len(campaigns) == 2
    assert [campaign["name"] for campaign in campaigns] == [
        "Campaign A",
        "Campaign B",
    ]

    assert campaigns[0]["description"] == "First saved campaign"
    assert campaigns[1]["description"] == "Second saved campaign"


def test_get_saved_campaigns_empty(client, test_db_path, test_campaigns_db, monkeypatch):
    monkeypatch.setattr(campaigns_route, "SIMULATION_DB_PATH", test_db_path)

    with sqlite3.connect(str(test_db_path)) as connection:
        connection.execute("DELETE FROM campaigns")

    response = client.get("/campaigns/saved")

    assert response.status_code == 200
    assert response.json() == []
