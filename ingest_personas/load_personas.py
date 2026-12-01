"""Load personas into SQLite."""

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from ingest_personas.sqlite import insert_to_table

# Qualtrics Demographics block. Other answers stay in the questions table.
_DEMO_QIDS = {
    "QID11": "region",
    "QID12": "gender",
    "QID13": "age_band",
    "QID14": "education_level",
    "QID15": "race",
    "QID16": "us_citizen",
    "QID17": "marital_status",
    "QID18": "religion",
    "QID19": "religious_attendance",
    "QID20": "political_affiliation",
    "QID21": "income_band",
    "QID22": "political_views",
    "QID23": "household_size",
    "QID24": "employment_status",
}

_PERSONA_COLUMNS = (
    "persona_id",
    "persona_summary",
    *_DEMO_QIDS.values(),
    "source_revision",
)


def _convert_demographic_answer_to_integer(column: str, text: str) -> str | int:
    """Turn a demographics answer into the type the personas table stores."""
    if column == "us_citizen":
        return {"Yes": 1, "No": 0}[text]

    # The top bin has no number. 5 keeps the column sortable.
    if column == "household_size":
        if text == "More than 4":
            return 5
        return int(text)
    return text


def _read_demographic_columns_from_persona_json(persona_json: str) -> dict[str, str | int]:
    """Read the Demographics block into personas columns."""

    # Get the Demographics block
    blocks = json.loads(persona_json)
    block = next(item for item in blocks if item["BlockName"] == "Demographics")
    by_qid = {question["QuestionID"]: question for question in block["Questions"]}

    values: dict[str, str | int] = {}
    for question_id, column in _DEMO_QIDS.items():
        selected_text = by_qid[question_id]["Answers"]["SelectedText"]
        values[column] = _convert_demographic_answer_to_integer(column, selected_text)
    return values


def _read_persona_rows_from_parquet(full_persona_dir: Path) -> Iterator[tuple[object, ...]]:
    """Read the personas rows from the parquet files."""

    # Read the parquet files
    chunks = sorted((full_persona_dir / "chunks").glob("*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No parquet files in {full_persona_dir / 'chunks'}")

    for path in chunks:
        chunk_content = pd.read_parquet(path)
        for record in chunk_content.itertuples(index=False):

            # Get the persona's demographics
            demographic_columns = _read_demographic_columns_from_persona_json(record.persona_json)
            yield (
                record.pid,
                record.persona_summary,
                *(demographic_columns[column] for column in _DEMO_QIDS.values()),
            )


def load_personas(
    db_path: str | Path,
    full_persona_dir: str | Path,
    source_revision: str | None = None,
    *,
    replace: bool = False,
) -> int:
    """Insert personas from full_persona parquet.
    Returns
        - how many rows were inserted.
    Raises:
        - FileNotFoundError if chunks/ has no parquet
        - ValueError if no personas were found.
    """

    db_path = Path(db_path).expanduser().resolve()
    full_persona_dir = Path(full_persona_dir).expanduser().resolve()

    # Read the rows from the dataset
    rows = [(*row, source_revision) for row in _read_persona_rows_from_parquet(full_persona_dir)]
    if not rows:
        raise ValueError(f"No personas found under {full_persona_dir}")

    # Write the rows to the personas table
    insert_to_table(db_path, "personas", _PERSONA_COLUMNS, rows, replace=replace)
    return len(rows)
