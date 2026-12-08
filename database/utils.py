import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import aiosqlite


@contextmanager
def connect_sqlite(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign key enforcement enabled."""
    path = Path(db_path).expanduser().resolve()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row

    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def quote_identifier(identifier: str) -> str:
    """Safely quote a SQLite table or column name."""
    return '"' + identifier.replace('"', '""') + '"'


def get_db_path(data_source_id: str) -> Path:
    # TODO: Make this more robust. Maybe use a config file?
    return Path(f"data/{data_source_id}.db")


def check_if_table_exists(db_path: Path, table: str) -> bool:
    """Return whether a table exists in the database."""
    if not db_path.is_file():
        return False

    check = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
    return fetch_one(db_path, check, (table,)) is not None


def create_tables_from_schema(db_path: Path, schema_path: Path) -> None:
    """Create any missing tables and views from a SQL schema file."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with connect_sqlite(db_path) as conn:
        conn.executescript(schema_path.read_text())


def execute_query(
    db_path: Path,
    query: str,
    parameters: Sequence[Any] = (),
    *,
    many: bool = False,
) -> None:
    """Execute a SQL statement."""
    with connect_sqlite(db_path) as conn:
        if many:
            conn.executemany(query, parameters)
        else:
            conn.execute(query, parameters)


async def execute_query_async(
    db_path: Path,
    query: str,
    parameters: Sequence[Any] = (),
    *,
    many: bool = False,
) -> None:
    """Execute a SQL statement without blocking the event loop."""
    path = Path(db_path).expanduser().resolve()
    async with aiosqlite.connect(path) as connection:
        await connection.execute("PRAGMA foreign_keys = ON")
        try:
            if many:
                await connection.executemany(query, parameters)
            else:
                await connection.execute(query, parameters)
            await connection.commit()
        except Exception:
            await connection.rollback()
            raise


def fetch_one(
    db_path: Path,
    query: str,
    parameters: Sequence[Any] = (),
) -> tuple[Any, ...] | None:
    """Execute a SQL query and return the first result, if any."""
    with connect_sqlite(db_path) as conn:
        return conn.execute(query, parameters).fetchone()


def fetch_all(
    db_path: Path,
    query: str,
    parameters: Sequence[Any] = (),
) -> list[tuple[Any, ...]]:
    """Execute a SQL query and return all results."""
    with connect_sqlite(db_path) as conn:
        return conn.execute(query, parameters).fetchall()


def insert_to_table(
    db_path: Path,
    table: str,
    columns: tuple[str, ...],
    rows: Sequence[tuple[Any, ...]],
    *,
    replace: bool = False,
) -> None:
    """Insert multiple rows into a table."""
    if not columns:
        raise ValueError("At least one column is required.")

    placeholders = ", ".join("?" for _ in columns)
    column_names = ", ".join(f'"{column}"' for column in columns)

    sql = f'INSERT INTO "{table}" ({column_names}) VALUES ({placeholders})'

    with connect_sqlite(db_path) as conn:
        if replace:
            execute_query(db_path, f'DELETE FROM "{table}"')

        execute_query(
            db_path,
            f'INSERT INTO "{table}" ({column_names}) VALUES ({placeholders})',
            rows,
            many=True,
        )
