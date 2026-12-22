"""Create the models SQLite database."""

import argparse
from pathlib import Path

from database.models_db import ensure_models_database


def main() -> None:
    """Create models.db at the given path, or data/models.db by default."""
    parser = argparse.ArgumentParser(description="Create the models SQLite database.")
    parser.add_argument(
        "db_path",
        nargs="?",
        type=Path,
        default=Path("data") / "models.db",
        help="SQLite database to create or fill",
    )
    args = parser.parse_args()
    ensure_models_database(args.db_path)
    print(f"Ready: {args.db_path}")


if __name__ == "__main__":
    main()
