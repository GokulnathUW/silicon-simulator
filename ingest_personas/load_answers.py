"""Load answers into SQLite."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from ingest_personas.sqlite import insert_to_table

_ANSWER_COLUMNS = (
    "persona_id",
    "item_id",
    "value_numeric",
    "value_label",
)


def _convert_to_float(value: object) -> float | None:
    """Return a numbers-CSV code. Blank cells and free-text answers have no number."""
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    return float(number)


def _read_wave1_3_answers(catalog_dir: Path) -> Iterator[tuple[object, ...]]:
    """Yield one answers_wave1_3 row per answered person-item cell.
    Returns
        - an iterator of tuples, each containing the answer row data.
    Raises:
        - FileNotFoundError: if either CSV is missing.
    """

    # Check if the numeric and label CSVs exist
    numeric_path = catalog_dir / "wave1_3_response.csv"
    label_path = catalog_dir / "wave1_3_response_label.csv"
    if not numeric_path.is_file():
        raise FileNotFoundError(f"Numeric CSV not found: {numeric_path}")
    if not label_path.is_file():
        raise FileNotFoundError(f"Label CSV not found: {label_path}")

    # Read the numeric answers as numbers and the labels as text.
    numbers = pd.read_csv(numeric_path)
    labels = pd.read_csv(label_path, dtype=str)
    numbers["pid"] = numbers["pid"].astype(str)

    labels = labels.set_index("pid").loc[numbers["pid"]]
    persona_ids = numbers["pid"].tolist()
 
    for item_id in numbers.columns:
        if item_id == "pid":
            continue

        number_cells = numbers[item_id].tolist()
        label_cells = labels[item_id].tolist()

        for persona_id, raw_numeric, raw_label in zip(
            persona_ids, number_cells, label_cells, strict=True
        ):
            numeric = _convert_to_float(raw_numeric) 
            label = None if pd.isna(raw_label) else raw_label
            if numeric is None and label is None:
                continue
            yield (persona_id, item_id, numeric, label)


def load_answers_wave1_3(
    db_path: str | Path,
    catalog_dir: str | Path,
    *,
    replace: bool = False,
) -> int:
    """Insert wave 1-3 answers from the numeric and label CSVs.
    Returns
        - how many rows were inserted.
    Raises:
        FileNotFoundError: if either CSV is missing
    """
    db_path = Path(db_path).expanduser().resolve()
    catalog_dir = Path(catalog_dir).expanduser().resolve()

    # Read wave1-3 answers from the numeric and label CSVs
    rows = list(_read_wave1_3_answers(catalog_dir))
    if not rows:
        raise ValueError(f"No wave 1-3 answers found under {catalog_dir}")

    # Write the rows to the answers_wave1_3 table
    insert_to_table(
        db_path,
        "answers_wave1_3",
        _ANSWER_COLUMNS,
        rows,
        replace=replace,
    )
    return len(rows)


########################################################
# Helper functions for wave 4 answers
########################################################

def _read_wave4_answers(catalog_dir: Path) -> Iterator[tuple[object, ...]]:
    """Yield one answers_wave4 row per answered person-item cell.
    Returns
        - an iterator of tuples, each containing the answer row data.
    Raises:
        - FileNotFoundError: if either CSV is missing.
    """

    # Check if the numeric and label CSVs exist
    numeric_path = catalog_dir / "wave4_response.csv"
    label_path  = catalog_dir / "wave4_response_label.csv"
    if not numeric_path.is_file():
        raise FileNotFoundError(f"Numeric CSV not found: {numeric_path}")
    if not label_path.is_file():
        raise FileNotFoundError(f"Label CSV not found: {label_path}")

    # Read the numeric answers as numbers and the labels as text.
    numbers = pd.read_csv(numeric_path)
    labels = pd.read_csv(label_path, dtype=str)
    numbers["pid"] = numbers["pid"].astype(str)

    labels = labels.set_index("pid").loc[numbers["pid"]]
    persona_ids = numbers["pid"].tolist()

    for item_id in numbers.columns:
        if item_id == "pid":
            continue

        number_cells = numbers[item_id].tolist()
        label_cells = labels[item_id].tolist()

        for persona_id, raw_numeric, raw_label in zip(
            persona_ids, number_cells, label_cells, strict=True
        ):
            numeric = _convert_to_float(raw_numeric)
            label = None if pd.isna(raw_label) else raw_label
            if numeric is None and label is None:
                continue
            yield (persona_id, item_id, numeric, label)


def load_answers_wave4(
    db_path: str | Path,
    catalog_dir: str | Path,
    *,
    replace: bool = False,
) -> int:
    """Insert wave 4 answers from the numeric and label CSVs.
    Returns
        - how many rows were inserted.
    Raises:
        - FileNotFoundError: if either CSV is missing.
    """
    db_path = Path(db_path).expanduser().resolve()
    catalog_dir = Path(catalog_dir).expanduser().resolve()

    # Read wave4 answers from the numeric and label CSVs
    rows = list(_read_wave4_answers(catalog_dir))
    if not rows:
        raise ValueError(f"No wave 4 answers found under {catalog_dir}")

    # Write the rows to the answers_wave4 table
    insert_to_table(
        db_path,
        "answers_wave4",
        _ANSWER_COLUMNS,
        rows,
        replace=replace,
    )
    return len(rows)
