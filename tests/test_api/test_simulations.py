
import sqlite3

from api.routes import simulations as simulations_route


def test_create_simulation(client, test_db_path, monkeypatch):
    """Create a simulation and verify its database records."""
    monkeypatch.setattr(
        simulations_route, "SIMULATION_DB_PATH", test_db_path
    )


# class Filter(BaseModel):
#     column: str
#     type: str
#     min: int | float | None = None
#     max: int | float | None = None
#     values: list[Any] | None = None

    payload = {
        "name": "API Integration Test",
        "provider": "jev",
        "model": "test-model",
        "persona": {
            "data_source_id": "persona",
            "table": "personas",
            "persona_column": "persona_summary",
            "retained_columns": {
                "primary_key": "persona_id",
                "columns": ["age_band", "gender"],
            },
            "filters": [
                {
                    "column": "gender",
                    "type": "single_select",
                    "values": ["Female"]
                }
            ],
            "max_personas": 2
        },
        "campaigns": [
            {
                "name": "Test Campaign",
                "description": "Testing simulation creation through the API.",
                "is_saved": False,
                "is_new": True,
                "questions": [
                    {
                        "name": "Purchase interest",
                        "description": "How interested are you in this offer?",
                        "type": "choice",
                        "options": [
                            {
                                "label": "Interested",
                                "not_for": [],
                                "examples": ["I would consider buying this."]
                            },
                            {
                                "label": "Not interested",
                                "not_for": [],
                                "examples": ["I would not buy this."]
                            }
                        ],
                        "is_saved": False,
                        "is_new": True
                    }
                ]
            }
        ]
    }

    response = client.post("/simulations/", json=payload)

    assert response.status_code == 200, response.text

    simulation_id = response.json()["id"]
    assert simulation_id is not None

    with sqlite3.connect(test_db_path) as db:
        db.row_factory = sqlite3.Row

        simulation = db.execute(
            "SELECT * FROM simulations WHERE id = ?",
            (simulation_id,)
        ).fetchone()

        assert simulation is not None
        assert simulation["status"] == "queued"

        campaigns = db.execute(
            """
            SELECT campaign_id
            FROM simulation_campaigns
            WHERE simulation_id = ?
            """,
            (simulation_id,)
        ).fetchall()

        assert len(campaigns) == 1

        questions = db.execute(
            """
            SELECT cq.question_id
            FROM campaign_questions cq
            JOIN simulation_campaigns sc
                ON sc.campaign_id = cq.campaign_id
            WHERE sc.simulation_id = ?
            """,
            (simulation_id,)
        ).fetchall()

        assert len(questions) == 1


def test_get_simulation(client, test_db_path, monkeypatch):
    """Retrieve an existing simulation."""
    monkeypatch.setattr(
        simulations_route, "SIMULATION_DB_PATH", test_db_path
    )

    # Insert a minimal simulation record.
    with sqlite3.connect(test_db_path) as db:
        cursor = db.execute(
            """
            INSERT INTO simulations (
                name,
                provider_name,
                model_name,
                prompt_version,
                persona_filters_json,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "GET API Test",
                "jev",
                "test-model",
                "v0",
                "{}",
                "queued"
            )
        )
        simulation_id = cursor.lastrowid

    response = client.get(f"/simulations/{simulation_id}")

    assert response.status_code == 200

    result = response.json()
    assert result["id"] == simulation_id
    assert result["status"] == "queued"


def test_get_failed_simulation(client, test_db_path, monkeypatch):
    """Return the stored error when a simulation has failed."""
    monkeypatch.setattr(
        simulations_route, "SIMULATION_DB_PATH", test_db_path
    )

    with sqlite3.connect(test_db_path) as db:
        cursor = db.execute(
            """
            INSERT INTO simulations (
                name,
                provider_name,
                model_name,
                prompt_version,
                persona_filters_json,
                status,
                error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Failed simulation",
                "jev",
                "test-model",
                "v0",
                "{}",
                "failed",
                "Data source not found",
            ),
        )
        simulation_id = cursor.lastrowid

    response = client.get(f"/simulations/{simulation_id}")

    assert response.status_code == 200
    result = response.json()
    assert result["id"] == simulation_id
    assert result["status"] == "failed"
    assert result["error"] == "Data source not found"


def test_get_simulation_not_found(client, test_db_path, monkeypatch):
    """Return 404 when the simulation does not exist."""
    monkeypatch.setattr(
        simulations_route, "SIMULATION_DB_PATH", test_db_path
    )

    response = client.get("/simulations/999999")

    assert response.status_code == 404
