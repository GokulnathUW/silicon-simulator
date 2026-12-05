
from typing import Any
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database.utils import quote_identifier, fetch_one, fetch_all, check_if_table_exists

router = APIRouter(
    prefix="/data-sources",
    tags=["Data Sources"],
)

# The threshold for considering a column to have low cardinality.
UNIQUE_VALUES_THRESHOLD = 20


class DataSourceResponse(BaseModel):
    id: str
    name: str


class TableResponse(BaseModel):
    name: str
    row_count: int | None = None


class ColumnSchema(BaseModel):
    name: str
    data_type: str
    cardinality: int
    min: int | float | str | None = None
    max: int | float | str | None = None
    unique_values: list[Any] | None = None


class TableSchemaResponse(BaseModel):
    table: str
    primary_key: str | None = None
    columns: list[ColumnSchema]


@router.get("/", response_model=list[DataSourceResponse])
def get_data_sources():
    files = [f.lower() for f in os.listdir("data") if f.lower().endswith(".db")]
    return [DataSourceResponse(id=f.replace(".db", ""), name=f.replace(".db", "")) for f in files]


@router.get("/{source_id}/tables", response_model=list[TableResponse])
def get_tables(source_id: str):
    """Get all tables in the database and their row counts."""
    db_path = Path("data") / f"{source_id}.db"
    print(f"db_path: {db_path}")

    if not db_path.is_file():
        raise HTTPException(status_code=404, detail="Database not found")

    tables_query = "SELECT name FROM sqlite_master WHERE type='table'"
    tables = fetch_all(db_path, tables_query)

    table_row_counts = {}
    for table in tables:
        quoted_table = quote_identifier(table["name"])
        count_query = f"SELECT COUNT(*) AS row_count FROM {quoted_table}"
        count = fetch_one(db_path, count_query)["row_count"]
        table_row_counts[table["name"]] = count if count else 0

    return [TableResponse(name=table["name"], row_count=table_row_counts[table["name"]]) for table in tables]


@router.get("/{source_id}/tables/{table_name}/schema", response_model=TableSchemaResponse)
def get_table_schema(source_id: str, table_name: str):
    """Get the schema of a table."""
    db_path = Path("data") / f"{source_id}.db"

    if not db_path.is_file():
        raise HTTPException(status_code=404, detail="Database not found")

    if not check_if_table_exists(db_path, table_name):
        raise HTTPException(status_code=404, detail="Table not found")

    table_info = fetch_all(
    db_path,
    f"PRAGMA table_info({quote_identifier(table_name)})"
)

    primary_key = None
    columns = []

    for column in table_info:
        column_name = column["name"]
        raw_type = (column["type"] or "").upper()
        is_primary_key = column["pk"] > 0

        if is_primary_key:
            primary_key = column_name
            continue

        # Normalize SQLite types to frontend-supported types.
        if "BOOL" in raw_type:
            data_type = "BOOLEAN"
        elif any(t in raw_type for t in ("INT",)):
            data_type = "INTEGER"
        elif any(t in raw_type for t in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
            data_type = "REAL"
        else:
            data_type = "TEXT"

        quoted_column = quote_identifier(column_name)
        quoted_table = quote_identifier(table_name)

        # Calculate cardinality.
        cardinality_query = f"SELECT COUNT(DISTINCT {quoted_column}) AS cardinality FROM {quoted_table}"
        cardinality = fetch_one(db_path, cardinality_query)["cardinality"]

        column_schema = {
            "name": column_name,
            "data_type": data_type,
            "cardinality": cardinality or 0,
        }

        # Get min and max for numeric columns.
        if data_type in ("INTEGER", "REAL"):
            min_max_query = f"SELECT MIN({quoted_column}) AS min, MAX({quoted_column}) AS max FROM {quoted_table}"
            min_max = fetch_one(db_path, min_max_query)

            if min_max:
                column_schema["min"] = min_max["min"]
                column_schema["max"] = min_max["max"]

        # Get unique values for low-cardinality columns.
        if cardinality is not None and cardinality <= UNIQUE_VALUES_THRESHOLD:
            unique_rows = fetch_all(
                db_path,
                f"""
                SELECT DISTINCT {quoted_column} AS unique_value
                FROM {quoted_table}
                WHERE {quoted_column} IS NOT NULL
                ORDER BY {quoted_column}
                """
            )
            column_schema["unique_values"] = [row["unique_value"] for row in unique_rows]

        columns.append(ColumnSchema(**column_schema))

    return TableSchemaResponse(
        table=table_name,
        primary_key=primary_key,
        columns=columns,
    )