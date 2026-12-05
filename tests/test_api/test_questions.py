import sqlite3
from api.routes import questions as questions_route

def test_get_saved_questions(client, test_db_path, test_questions_db, monkeypatch):
    monkeypatch.setattr(questions_route, "SIMULATION_DB_PATH", test_db_path)

    response = client.get("/questions/saved")

    assert response.status_code == 200

    questions = response.json()

    assert len(questions) == 2

    assert [question["name"] for question in questions] == [
        "Purchase Intent",
        "Brand Preference",
    ]

    assert questions[0]["type"] == "noul"
    assert questions[0]["options"] == []

    assert questions[1]["type"] == "choice"
    assert questions[1]["options"] == [
        {
            "label": "Brand A",
            "not_for": ["Existing customers"],
            "examples": ["Nike", "Adidas"],
        },
        {
            "label": "Brand B",
            "not_for": [],
            "examples": ["Puma"],
        },
    ]


def test_get_saved_questions_empty(client, test_db_path, test_questions_db, monkeypatch):
    monkeypatch.setattr(questions_route, "SIMULATION_DB_PATH", test_db_path)

    with sqlite3.connect(test_db_path) as connection:
        connection.execute("DELETE FROM questions")
    

    response = client.get("/questions/saved")

    assert response.status_code == 200
    assert response.json() == []
