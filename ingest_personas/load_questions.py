"""Load questions into SQLite."""

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from ingest_personas.sqlite import insert_to_table

_QUESTION_COLUMNS = (
    "item_id",
    "question_id",
    "sub_id",
    "question_text",
    "item_text",
    "question_type",
    "options_json",
    "is_overlap",
    "category",
)


def _get_options(question: dict) -> str | None:
    if question["QuestionType"] == "MC":
        return json.dumps(question["Options"])
    if question["QuestionType"] == "Matrix":
        return json.dumps(question["Columns"])
    return None


def _get_sub_items_from_question(question: dict, sub_id: str | None) -> str | None:
    """Some questions have multiple statements (sub-items)
    Returns
        - the statement corresponding to the sub_id, or None if no sub-items exist.
    """
    if "Rows" not in question:
        return None
    rows = question["Rows"]
    if "RowsID" not in question:
        return rows[int(sub_id) - 1]
    return rows[question["RowsID"].index(sub_id)]


def _get_questions_from_catalog(catalog_dir: Path) -> Iterator[tuple[object, ...]]:
    """Read the questions rows from the catalog.
    Returns
        - an iterator of tuples, each containing the question row data.
    """

    # Read the question catalog
    catalog = json.loads((catalog_dir / "question_catalog.json").read_text())

    # Read the wave 4 response CSV to identify overlap questions
    wave4_response_path = catalog_dir / "wave4_response.csv"
    wave4_column_names = set(pd.read_csv(wave4_response_path, nrows=0).columns) - {"pid"}

    # Iterate over the questions in the catalog
    for question in catalog:
        question_id = question["QuestionID"]
        columns = question["csv_columns"]
        options_json = _get_options(question)

        for column in columns:
            is_overlap = 1 if column in wave4_column_names else 0

            prefix = f"{question_id}_"
            sub_id = column[len(prefix) :] if column.startswith(prefix) else None

            # Each is a row in the questions table
            yield (
                column,
                question_id,
                sub_id,
                question["QuestionText"],
                _get_sub_items_from_question(question, sub_id),
                question["QuestionType"],
                options_json,
                is_overlap,
                question["BlockName"],
            )


def load_questions(
    db_path: str | Path,
    catalog_dir: str | Path,
    *,
    replace: bool = False,
) -> int:
    """Insert one questions row per catalog column. Returns how many rows were inserted."""
    db_path = Path(db_path).expanduser().resolve()
    catalog_dir = Path(catalog_dir).expanduser().resolve()

    # Read the rows from the dataset
    rows = list(_get_questions_from_catalog(catalog_dir))
    if not rows:
        raise ValueError(f"No questions found under {catalog_dir}")

    # Write the rows to the questions table
    insert_to_table(db_path, "questions", _QUESTION_COLUMNS, rows, replace=replace)
    return len(rows)
