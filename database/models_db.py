"""Create and seed the models SQLite database."""

from pathlib import Path

from database.utils import connect_sqlite, create_tables_from_schema

MODELS_SCHEMA_PATH = Path(__file__).resolve().parent / "queries" / "models.sql"

PROVIDERS = (
    (1, "TypeSafe"),
    (2, "OpenAI"),
)

MODELS = (
    (1, 1, "jev-latest"),
    (2, 2, "gpt-6.1-terra"),
)


def ensure_models_database(db_path: str | Path) -> None:
    """Create models.db and insert the default providers and models if needed."""
    path = Path(db_path)
    create_tables_from_schema(path, MODELS_SCHEMA_PATH)

    with connect_sqlite(path) as conn:
        provider_count = conn.execute("SELECT COUNT(*) FROM llm_providers").fetchone()[0]
        if provider_count == 0:
            conn.executemany(
                "INSERT INTO llm_providers (id, name, is_active) VALUES (?, ?, 1)",
                PROVIDERS,
            )

        model_count = conn.execute("SELECT COUNT(*) FROM llm_models").fetchone()[0]
        if model_count == 0:
            conn.executemany(
                "INSERT INTO llm_models (id, provider_id, name, is_active) VALUES (?, ?, ?, 1)",
                MODELS,
            )
