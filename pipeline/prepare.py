"""Prepare the inputs for a simulation."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from ingest_personas.sqlite import check_if_table_exists, connect_sqlite
from prompts.system_prompt import SYSTEM_PROMPT

_PERSONA_PAGE_SIZE = 500


def _check_persona_limit(limit: int | None) -> None:
    """Raise when limit is not a non-negative integer."""
    if limit is None:
        return
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")


def _persona_filters(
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


def _mappings_from_frame(
    frame: pd.DataFrame, id_column: str, persona_column: str
) -> tuple[dict[object, str], dict[object, dict[str, object]]]:
    """Return persona text and attribute rows keyed by persona id."""
    renamed = frame.rename(columns={id_column: "persona_id"})
    personas = {row["persona_id"]: row[persona_column] for _, row in renamed.iterrows()}
    rows = {
        row["persona_id"]: row
        for row in renamed.drop(columns=[persona_column]).to_dict(orient="records")
    }
    return personas, rows


def iter_persona_pages(
    db_path: str | Path,
    table_name: str,
    filters: str | list[dict[str, object]] | None,
    selected_columns: dict[str, object],
    limit: int | None = None,
) -> Iterator[tuple[dict[object, str], dict[object, dict[str, object]]]]:
    """Yield persona pages ordered by persona id."""
    _check_persona_limit(limit)
    if not check_if_table_exists(db_path, table_name):
        raise ValueError(f"Table {table_name} does not exist")

    id_column = selected_columns.get("id")
    persona_column = selected_columns.get("persona_column")
    other_columns = selected_columns.get("other_columns")
    if not isinstance(id_column, str) or not isinstance(persona_column, str):
        raise TypeError("selected_columns needs id and persona_column")

    output_columns = list({id_column, persona_column, *other_columns})
    quoted_output = ", ".join(f'"{name}"' for name in output_columns)
    clauses, params = _persona_filters(filters)
    remaining = limit
    cursor: object | None = None

    with connect_sqlite(db_path) as conn:
        while remaining != 0:
            page_limit = (
                _PERSONA_PAGE_SIZE
                if remaining is None
                else min(_PERSONA_PAGE_SIZE, remaining)
            )
            page_clauses = list(clauses)
            page_params = list(params)
            if cursor is not None:
                page_clauses.append(f'"{id_column}" > ?')
                page_params.append(cursor)
            where = f" WHERE {' AND '.join(page_clauses)}" if page_clauses else ""
            sql = (
                f'SELECT {quoted_output} FROM "{table_name}"{where} '
                f'ORDER BY "{id_column}" LIMIT ?'
            )
            frame = pd.read_sql_query(sql, conn, params=[*page_params, page_limit])
            if frame.empty:
                break
            cursor = frame.iloc[-1][id_column]
            if hasattr(cursor, "item"):
                cursor = cursor.item()
            yield _mappings_from_frame(frame, id_column, persona_column)
            if remaining is not None:
                remaining -= len(frame)


def fetch_personas(
    db_path: str | Path,
    table_name: str,
    filters: str | list[dict[str, object]] | None,
    selected_columns: dict[str, object],
    limit: int | None = None,
) -> tuple[dict[object, str], dict[object, dict[str, object]]]:
    """Return personas keyed by persona id, and a response row for each persona."""
    personas: dict[object, str] = {}
    rows: dict[object, dict[str, object]] = {}
    for page_personas, page_rows in iter_persona_pages(
        db_path, table_name, filters, selected_columns, limit
    ):
        personas.update(page_personas)
        rows.update(page_rows)
    return personas, rows


def prepare_campaign_info(
    conn: sqlite3.Connection,
    campaigns: list[dict[str, object]],
) -> pd.DataFrame:
    """Return the campaign rows for this simulation."""
    next_campaign_id = conn.execute(
        "SELECT COALESCE(MAX(id), 0) + 1 FROM campaigns"
    ).fetchone()[0]
    campaign_ids: list[int] = []

    # Generate new campaign ids for unsaved campaigns
    for campaign in campaigns:
        if campaign["is_saved"] == 1:
            campaign_ids.append(campaign["id"])
        else:
            campaign_ids.append(next_campaign_id)
            next_campaign_id += 1

    # Build the campaign rows
    return pd.DataFrame(
        {
            "id": campaign_ids,
            "name": [campaign["name"] for campaign in campaigns],
            "description": [campaign["description"] for campaign in campaigns],
            "is_saved": [campaign["is_saved"] for campaign in campaigns],
        }
    )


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

    next_question_id = conn.execute(
        "SELECT COALESCE(MAX(id), 0) + 1 FROM questions"
    ).fetchone()[0]
    question_ids: list[int] = []

    # Generate new question ids for unsaved questions
    for _campaign_id, question in questions:
        if question["is_saved"] == 1:
            question_ids.append(question["id"])
        else:
            question_ids.append(next_question_id)
            next_question_id += 1

    return pd.DataFrame(
        {
            "id": question_ids,
            "campaign_id": [campaign_id for campaign_id, _question in questions],
            "question_name": [question["question_name"] for _, question in questions],
            "question_type": [question["question_type"] for _, question in questions],
            "instructions": [question["instructions"] for _, question in questions],
            "criteria": [question["criteria"] for _, question in questions],
            "is_saved": [question["is_saved"] for _, question in questions],
        }
    )


def create_state(
    persona: str, campaign: str, campaign_id: str | None = None
) -> dict[str, str]:
    """Return one persona's state for one campaign."""
    # TODO: Add retrieval to enrich persona
    state = {"persona": persona, "campaign": campaign}
    if campaign_id is not None:
        state["campaign_id"] = campaign_id
    return state


def _remove_empty_keys(value: dict[str, object]) -> dict[str, object]:
    """Return a copy of value without empty keys."""
    cleaned: dict[str, object] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            item = _remove_empty_keys(item)
        if item is None or item == "" or item == {} or item == []:
            continue
        cleaned[key] = item
    return cleaned


def create_instructions(
    campaign_id: int,
    questions: list[dict[str, object]],
) -> list[dict[str, object]]:
    prepared: list[dict[str, object]] = []
    for question in questions:
        prepared.append(
            _remove_empty_keys(
                {
                    "id": question["id"],
                    "question_name": question["question_name"],
                    "question_type": question["question_type"],
                    "question_column_name": f"camp_{campaign_id}_ques{question['id']}",  # simulation result table uses this as column name
                    "instructions": {
                        "system_prompt": SYSTEM_PROMPT,
                        "question": question["instructions"],
                        "focus": question.get("focus"),
                        "inspect": "`campaign`",
                    },
                    "criteria": question["criteria"],
                }
            )
        )
    return prepared
