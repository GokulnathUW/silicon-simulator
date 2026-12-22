
from pathlib import Path
import sqlite3
import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from database.utils import connect_sqlite


TEST_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "tests.db"
SIMULATION_TABLES_SQL = Path(__file__).resolve().parent.parent.parent / "database/queries/simulations.sql"


@pytest.fixture(scope="session")
def test_db_path():
    """Initialize and provide the test database path."""
    TEST_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with connect_sqlite(TEST_DB_PATH) as conn:
        conn.executescript(SIMULATION_TABLES_SQL.read_text())
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(simulations)")}
        if "error_message" not in columns:
            conn.execute("ALTER TABLE simulations ADD COLUMN error_message TEXT")

        campaign_link_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(simulation_campaigns)")
        }
        if "question_id" not in campaign_link_columns:
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute("DROP TABLE IF EXISTS simulation_campaigns_new")
            conn.execute(
                """
                CREATE TABLE simulation_campaigns_new (
                    simulation_id INTEGER NOT NULL,
                    campaign_id INTEGER NOT NULL,
                    question_id INTEGER NOT NULL,
                    PRIMARY KEY (simulation_id, campaign_id, question_id),
                    FOREIGN KEY (simulation_id) REFERENCES simulations (id),
                    FOREIGN KEY (campaign_id) REFERENCES campaigns (id),
                    FOREIGN KEY (question_id) REFERENCES questions (id)
                )
                """
            )
            conn.execute(
                """
                INSERT INTO simulation_campaigns_new (simulation_id, campaign_id, question_id)
                SELECT sc.simulation_id, sc.campaign_id, cq.question_id
                FROM simulation_campaigns AS sc
                INNER JOIN campaign_questions AS cq ON cq.campaign_id = sc.campaign_id
                """
            )
            conn.execute("DROP TABLE simulation_campaigns")
            conn.execute("ALTER TABLE simulation_campaigns_new RENAME TO simulation_campaigns")
            conn.execute("DROP TABLE IF EXISTS campaign_questions")
            conn.execute("PRAGMA foreign_keys = ON")

    yield TEST_DB_PATH


@pytest.fixture
def client(test_db_path):
    """Provide a FastAPI test client."""
    with TestClient(app) as test_client:
        yield test_client

def create_test_models_db(db_path: Path):
    """Create a test models database with sample providers and models."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS llm_providers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS llm_models (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                provider_id INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (provider_id) REFERENCES llm_providers(id)
            );

            INSERT INTO llm_providers (id, name) VALUES
                (1, 'TypeSafe'),
                (2, 'OpenAI');

            INSERT INTO llm_models (id, name, provider_id, is_active) VALUES
                (101, 'jev-latest', 1, 1),
                (102, 'jev-another', 1, 1),
                (201, 'gpt-6.1-terra', 2, 1),
                (202, 'inactive-model', 2, 0);
        """)

@pytest.fixture
def test_models_db(test_db_path):
    create_test_models_db(test_db_path)

def setup_questions(db_path: Path):
    """Reset the fake questions table with test data."""

    with sqlite3.connect(str(db_path)) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT,
                type TEXT NOT NULL,
                options TEXT,
                is_saved INTEGER NOT NULL DEFAULT 0
            )
        """)

        connection.execute("DELETE FROM questions")

        connection.executemany(
            """
            INSERT INTO questions (name, description, type, options, is_saved)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    "Purchase Intent",
                    "Measures likelihood of purchasing",
                    "noul",
                    "[]",
                    1,
                ),
                (
                    "Brand Preference",
                    "Choose your preferred brand",
                    "choice",
                    json.dumps([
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
                    ]),
                    1,
                ),
                (
                    "Price Sensitivity",
                    "Rate your price sensitivity",
                    "score",
                    json.dumps([]),
                    0,
                ),
            ],
        )

@pytest.fixture
def test_questions_db(test_db_path):
    setup_questions(test_db_path)

def setup_campaigns(db_path: Path):
    """Reset the fake campaigns table with test data."""

    with sqlite3.connect(str(db_path)) as connection:
        connection.execute("""
            DELETE FROM campaigns
        """)

        connection.executemany(
            """
            INSERT INTO campaigns (name, description, is_saved)
            VALUES (?, ?, ?)
            """,
            [
                ("Campaign A", "First saved campaign", 1),
                ("Campaign B", "Second saved campaign", 1),
                ("Campaign C", "Unsaved campaign", 0),
            ],
        )


@pytest.fixture
def test_campaigns_db(test_db_path):
    setup_campaigns(test_db_path)