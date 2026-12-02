"""Prepare the inputs for a simulation."""

import sqlite3
from pathlib import Path

import pandas as pd

from ingest_personas.sqlite import check_if_table_exists, connect_sqlite
from prompts.system_prompt import SYSTEM_PROMPT


def _check_limit(limit: int | None) -> None:
    """Raise when limit is not a non-negative integer."""
    if limit is None:
        return
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")


def prepare_filters(
    filters: str | list[dict[str, object]] | None,
) -> tuple[list[str], list[object]]:
    """Return the SQL conditions and parameters for the persona filters."""
    clauses: list[str] = []
    params: list[object] = []
    if not filters:
        return clauses, params
    for item in filters:
        column = item["columns"]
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
    personas_df: pd.DataFrame, id_column: str, persona_column: str
) -> tuple[dict[object, str], dict[object, dict[str, object]]]:
    """Return persona text and the result row for each persona, both keyed by persona id."""
    renamed = personas_df.rename(columns={id_column: "persona_id"})
    personas = {row["persona_id"]: row[persona_column] for _, row in renamed.iterrows()}
    rows = {
        row["persona_id"]: row
        for row in renamed.drop(columns=[persona_column]).to_dict(orient="records")
    }
    return personas, rows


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
    output_columns = list({id_column, persona_column, *other_columns})
    quoted_output = ", ".join(f'"{name}"' for name in output_columns)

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
    with connect_sqlite(db_path) as conn:
        persona_page = pd.read_sql_query(sql, conn, params=params)

    return prepare_personas_and_rows(persona_page, id_column, persona_column)


def prepare_campaign_info(
    conn: sqlite3.Connection,
    campaigns: list[dict[str, object]],
) -> pd.DataFrame:
    """Return the campaign rows for this simulation."""

    next_campaign_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM campaigns").fetchone()[0]

    # Generate new campaign ids for unsaved campaigns
    for campaign in campaigns:
        if campaign["is_saved"] != 1:
            campaign["id"] = next_campaign_id
            next_campaign_id += 1

    # Build the campaign dataframe
    return pd.DataFrame(campaigns)


def prepare_question_info(
    conn: sqlite3.Connection,
    campaigns: list[dict[str, object]],
) -> pd.DataFrame:
    """Return the question rows for this simulation."""

    # All questions
    questions = [
        (campaign["id"], question)
        for campaign in campaigns
        for question in campaign["questions"]
    ]

    next_question_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM questions").fetchone()[0]

    # Generate new question ids for unsaved questions
    for _, question in questions:
        if question["is_saved"] != 1:
            question["id"] = next_question_id
        next_question_id += 1

    # Build the question dataframe
    return pd.DataFrame(questions)