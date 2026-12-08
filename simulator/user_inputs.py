"""Prepare the inputs for a simulation."""

import sqlite3
from pathlib import Path

import pandas as pd

from database.utils import check_if_table_exists, fetch_all
from prompts.system_prompt import SYSTEM_PROMPT


def _check_limit(limit: int | None) -> None:
    """Raise when limit is not a non-negative integer."""
    if limit is None:
        return
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")


def prepare_filters(
    filters: list[dict[str, object]] | None,
) -> tuple[list[str], list[object]]:
    """Return the SQL conditions and parameters for the persona filters."""
    clauses: list[str] = []
    params: list[object] = []
    if not filters:
        return clauses, params
    for item in filters:
        column = item["column"]
        filter_type = item["type"]
        values = item["values"]
        if filter_type == "single_select":
            value = values[0] if isinstance(values, list) else values
            clauses.append(f"{column} = ?")
            params.append(value)
        elif filter_type == "multi_select":
            placeholders = ", ".join("?" for _ in values)
            clauses.append(f"{column} IN ({placeholders})")
            params.extend(values)
        elif filter_type == "slider":
            clauses.append(f"{column} BETWEEN ? AND ?")
            params.extend(values)
    return clauses, params


def prepare_personas_and_rows(
    persona_rows: list[sqlite3.Row], id_column: str, persona_column: str
) -> tuple[dict[object, str], dict[object, dict[str, object]]]:
    """Return persona text and the result row for each persona, both keyed by persona id."""
    
    personas = [
        {
            "id": row[id_column],
            "persona": row[persona_column],
            "attributes": {k: row[k] for k in row.keys() if k not in [id_column, persona_column]}
        }
        for row in persona_rows
    ]

    return personas


def persona_query(
    table_name: str,
    filters: str | list[dict[str, object]] | None,
    selected_columns: dict[str, object],
    limit: int | None = None,
) -> tuple[str, list[object]]:
    """Return the SQL statement and parameters for the persona query."""
    id_column = selected_columns.get("id")
    persona_column = selected_columns.get("persona_column")
    other_columns = selected_columns.get("other_columns")
    if not isinstance(id_column, str) or not isinstance(persona_column, str):
        raise TypeError("selected_columns needs id and persona_column")

    # Prepare the output columns
    output_columns = [id_column, persona_column, *other_columns]
    quoted_output = ", ".join(f'"{name}"' for name in output_columns if name is not None)

    # Prepare the filters
    clauses, params = prepare_filters(filters)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""

    # Full SQL statement
    sql = f'SELECT {quoted_output} FROM "{table_name}"{where} ORDER BY "{id_column}"'
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return sql, params


def fetch_personas(
    db_path: str | Path,
    table_name: str,
    filters: str | list[dict[str, object]] | None,
    selected_columns: dict[str, object],
    limit: int | None = None,
) -> tuple[dict[object, str], dict[object, dict[str, object]]]:
    """Return personas keyed by persona id, and a response row for each persona."""

    # Validate the limit
    _check_limit(limit)

    # Validate the table exists
    if not check_if_table_exists(db_path, table_name):
        raise ValueError(f"Table {table_name} does not exist")

    id_column = selected_columns.get("id")
    persona_column = selected_columns.get("persona_column")
    if not isinstance(id_column, str) or not isinstance(persona_column, str):
        raise TypeError("selected_columns needs id and persona_column")

    # Load the personas
    sql, params = persona_query(table_name, filters, selected_columns, limit)
    personas = fetch_all(db_path, sql, params)

    return prepare_personas_and_rows(personas, id_column, persona_column)

def fetch_questions(
    db_path: str | Path,
    simulation_id: int,
) -> list[dict[str, object]]:
    """Return the questions for a campaign."""
    
    sql = """
    SELECT q.id, q.name, q.description, q.type, q.options, cq.campaign_id
    FROM questions q
    INNER JOIN campaign_questions cq ON q.id = cq.question_id
    INNER JOIN simulation_campaigns sc ON cq.campaign_id = sc.campaign_id
    WHERE sc.simulation_id = ?
    """
    questions = fetch_all(db_path, sql, (simulation_id,))
    return questions

def fetch_campaigns(
    db_path: str | Path,
    simulation_id: int,
) -> list[dict[str, object]]:
    """Return the campaigns for a simulation."""
    query = """
    SELECT c.id, c.name, c.description
    FROM campaigns c
    INNER JOIN simulation_campaigns sc ON c.id = sc.campaign_id
    WHERE sc.simulation_id = ?
    """

    campaigns = fetch_all(db_path, query, (simulation_id,))
    return campaigns