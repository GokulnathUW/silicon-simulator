"""Ask for the simulation name, study group, and filters."""

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
# Few distinct values are a discrete choice. More than this is continuous.
DISCRETE_CARDINALITY_LIMIT = 20
FILTER_TYPE_LABELS = {
    "single_select": "Single select",
    "multi_select": "Multiple select",
    "slider": "Slider",
}


class ColumnInfo(TypedDict):
    """A table column and the facts needed to choose a filter."""

    name: str
    dtype: str
    distinct_count: int
    minimum: int | None
    maximum: int | None


def save_simulation_name() -> None:
    """Store the simulation name after the field is submitted."""
    st.session_state.saved_simulation_name = st.session_state.simulation_name


def save_database() -> None:
    """Store the chosen database after the dropdown is submitted."""
    choice = st.session_state.database_choice
    if choice:
        st.session_state.saved_database = choice


def save_table() -> None:
    """Store the chosen table after the dropdown is submitted."""
    choice = st.session_state.table_choice
    if choice:
        st.session_state.saved_table = choice


def clear_filter_state() -> None:
    """Drop the persona column, filters, and their widget values."""
    for key in list(st.session_state.keys()):
        if key.startswith("persona_column"):
            st.session_state.pop(key, None)
    st.session_state.pop("show_filters", None)
    for key in list(st.session_state.keys()):
        if key.startswith("filter_"):
            st.session_state.pop(key, None)


def replace_database() -> None:
    """Store a new database and drop every choice that depended on the old one."""
    choice = st.session_state.database_edit
    if not choice or choice == st.session_state.get("saved_database"):
        return
    st.session_state.saved_database = choice
    st.session_state.pop("saved_table", None)
    st.session_state.pop("table_choice", None)
    st.session_state.pop("table_edit", None)
    clear_filter_state()


def replace_table() -> None:
    """Store a new table and drop every choice that depended on the old one."""
    choice = st.session_state.table_edit
    if not choice or choice == st.session_state.get("saved_table"):
        return
    st.session_state.saved_table = choice
    clear_filter_state()


def show_saved_choice(
    fold_key: str,
    label_key: str,
    edit_key: str,
    label: str,
    options: list[str],
    current: str,
    widget_key: str,
    on_change: Callable[[], None],
) -> None:
    """Show a saved choice that becomes a dropdown while the pointer is over it."""
    with st.container(key=fold_key, border=True, width="content"):
        with st.container(key=label_key):
            st.text(label)
        with st.container(key=edit_key):
            st.selectbox(
                label,
                options,
                index=options.index(current),
                key=widget_key,
                on_change=on_change,
                label_visibility="collapsed",
            )


def clear_filter_details(row: int) -> None:
    """Clear a row's filter type and values after its column changes."""
    for key in (
        f"filter_type_{row}",
        f"filter_single_{row}",
        f"filter_multi_{row}",
        f"filter_min_{row}",
        f"filter_max_{row}",
    ):
        st.session_state.pop(key, None)


def list_databases(data_dir: Path) -> list[str]:
    """Return the database file names in the data folder."""
    return sorted(path.name for path in data_dir.glob("*.db") if path.is_file())


def quote_identifier(name: str) -> str:
    """Return a quoted SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def normalize_dtype(declared_type: str) -> str:
    """Map a SQLite declared type to a filter datatype."""
    text = declared_type.upper()
    if "BOOL" in text:
        return "BOOLEAN"
    if "INT" in text:
        return "INTEGER"
    if any(token in text for token in ("REAL", "FLOA", "DOUB", "DEC", "NUM")):
        return "REAL"
    return "TEXT"


def eligible_filter_types(dtype: str, distinct_count: int) -> list[str]:
    """Return the filter types allowed for a column.

    A boolean column offers single select only. Discrete columns offer
    selects. A continuous integer offers a slider.
    """
    if distinct_count <= 0:
        return []
    if dtype == "BOOLEAN":
        return ["single_select"]
    by_dtype = {
        "INTEGER": ["single_select", "multi_select", "slider"],
        "REAL": ["single_select", "multi_select"],
        "TEXT": ["single_select", "multi_select"],
    }
    allowed = by_dtype.get(dtype, ["single_select", "multi_select"])
    if distinct_count <= DISCRETE_CARDINALITY_LIMIT:
        return [filter_type for filter_type in allowed if filter_type != "slider"]
    return [filter_type for filter_type in allowed if filter_type == "slider"]


def list_tables(database_path: Path) -> list[str]:
    """Return the table names in a SQLite database."""
    uri = database_path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
    return [name for (name,) in rows]


def connect_database(database_name: str) -> sqlite3.Connection:
    """Open a database from the data folder for reading."""
    uri = (DATA_DIR / database_name).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


@st.cache_data(show_spinner=False)
def load_columns(database_name: str, table_name: str) -> list[ColumnInfo]:
    """Return each column's name, datatype, cardinality, and integer range."""
    table = quote_identifier(table_name)
    columns: list[ColumnInfo] = []
    with connect_database(database_name) as connection:
        declared = connection.execute(f"PRAGMA table_info({table})").fetchall()
        for _cid, name, declared_type, *_rest in declared:
            column = quote_identifier(name)
            dtype = normalize_dtype(declared_type or "")
            distinct_count = connection.execute(
                f"SELECT COUNT(DISTINCT {column}) FROM {table}"
            ).fetchone()[0]
            minimum = None
            maximum = None
            if dtype == "INTEGER":
                minimum, maximum = connection.execute(
                    f"SELECT MIN({column}), MAX({column}) FROM {table}"
                ).fetchone()
                # A zero-one integer is a boolean column.
                if distinct_count <= 2 and minimum in (0, 1) and maximum in (0, 1):
                    dtype = "BOOLEAN"
            columns.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "distinct_count": distinct_count,
                    "minimum": minimum,
                    "maximum": maximum,
                }
            )
    return columns


@st.cache_data(show_spinner=False)
def load_unique_values(
    database_name: str, table_name: str, column_name: str
) -> list[str | int | float]:
    """Return the distinct values in one column."""
    table = quote_identifier(table_name)
    column = quote_identifier(column_name)
    with connect_database(database_name) as connection:
        rows = connection.execute(
            f"""
            SELECT DISTINCT {column}
            FROM {table}
            WHERE {column} IS NOT NULL
            ORDER BY {column}
            """
        ).fetchall()
    return [value for (value,) in rows]


def show_filter_values(
    row: int,
    column: ColumnInfo,
    filter_type: str,
    database_name: str,
    table_name: str,
) -> None:
    """Show the value control for one chosen filter type."""
    if filter_type == "slider":
        minimum, maximum = st.columns(2)
        with minimum:
            st.number_input(
                "Minimum",
                value=None,
                step=1,
                placeholder=None
                if column["minimum"] is None
                else str(column["minimum"]),
                key=f"filter_min_{row}",
                label_visibility="collapsed",
            )
        with maximum:
            st.number_input(
                "Maximum",
                value=None,
                step=1,
                placeholder=None
                if column["maximum"] is None
                else str(column["maximum"]),
                key=f"filter_max_{row}",
                label_visibility="collapsed",
            )
        return

    values = load_unique_values(database_name, table_name, column["name"])
    if filter_type == "multi_select":
        st.multiselect(
            "Values",
            values,
            key=f"filter_multi_{row}",
            label_visibility="collapsed",
            placeholder="Select values",
        )
        return
    st.selectbox(
        "Values",
        values,
        index=None,
        key=f"filter_single_{row}",
        label_visibility="collapsed",
        placeholder="Select a value",
    )


def show_filter_table(
    database_name: str,
    table_name: str,
    columns: list[ColumnInfo],
    persona_column: str,
) -> None:
    """Show the filter table and the button that adds a row."""
    st.markdown(
        """
        <style>
        div.st-key-add_filter button {
            width: 100%;
            min-height: 0;
            padding-top: 0.1rem;
            padding-bottom: 0.1rem;
            transition: transform 0.15s ease;
        }
        div.st-key-add_filter button:hover {
            transform: scaleY(1.8);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if st.button("\u200b", icon=":material/add:", key="add_filter", width="stretch"):
        st.session_state.filter_rows += 1

    filter_columns = [
        column["name"] for column in columns if column["name"] != persona_column
    ]
    columns_by_name = {column["name"]: column for column in columns}
    header = st.columns([2, 2, 3])
    header[0].write("Filter column")
    header[1].write("Filter type")
    header[2].write("Values")

    for row in range(st.session_state.filter_rows):
        taken = {
            st.session_state.get(f"filter_column_{other}")
            for other in range(st.session_state.filter_rows)
            if other != row
        }
        available_columns = [name for name in filter_columns if name not in taken]
        filter_column, filter_type, values = st.columns([2, 2, 3])
        with filter_column:
            if available_columns:
                chosen_column = st.selectbox(
                    "Filter column",
                    available_columns,
                    index=None,
                    key=f"filter_column_{row}",
                    on_change=clear_filter_details,
                    args=(row,),
                    label_visibility="collapsed",
                    placeholder="Select a column",
                )
            else:
                chosen_column = None
                st.text_input(
                    "Filter column",
                    disabled=True,
                    key=f"filter_column_locked_{row}",
                    label_visibility="collapsed",
                )
        column_info = columns_by_name.get(chosen_column) if chosen_column else None
        filter_types = (
            eligible_filter_types(column_info["dtype"], column_info["distinct_count"])
            if column_info
            else []
        )
        with filter_type:
            if filter_types:
                type_key = f"filter_type_{row}"
                if len(filter_types) == 1:
                    st.session_state[type_key] = filter_types[0]
                chosen_type = st.selectbox(
                    "Filter type",
                    filter_types,
                    index=0 if len(filter_types) == 1 else None,
                    format_func=lambda filter_type: FILTER_TYPE_LABELS[filter_type],
                    key=type_key,
                    label_visibility="collapsed",
                    placeholder="Select a type",
                )
            else:
                chosen_type = None
                st.text_input(
                    "Filter type",
                    disabled=True,
                    key=f"filter_type_locked_{row}",
                    label_visibility="collapsed",
                )
        with values:
            if column_info and chosen_type:
                show_filter_values(
                    row, column_info, chosen_type, database_name, table_name
                )
            else:
                st.text_input(
                    "Values",
                    disabled=True,
                    key=f"filter_values_locked_{row}",
                    label_visibility="collapsed",
                )


saved_name = st.session_state.get("saved_simulation_name", "")
if saved_name:
    with st.container(border=True):
        st.write(f"Simulation Name: {saved_name}")
else:
    # The name field commits when the user presses Enter.
    st.text_input(
        "What do you want to call this simulation",
        key="simulation_name",
        on_change=save_simulation_name,
    )

if saved_name:
    with st.container(border=True):
        st.write("Choose your study group")
        st.markdown(
            """
            <style>
            div.st-key-database_editor,
            div.st-key-table_editor {
                display: none;
            }
            div.st-key-database_fold:hover div.st-key-database_label,
            div.st-key-database_fold:focus-within div.st-key-database_label,
            div.st-key-table_fold:hover div.st-key-table_label,
            div.st-key-table_fold:focus-within div.st-key-table_label {
                display: none;
            }
            div.st-key-database_fold:hover div.st-key-database_editor,
            div.st-key-database_fold:focus-within div.st-key-database_editor,
            div.st-key-table_fold:hover div.st-key-table_editor,
            div.st-key-table_fold:focus-within div.st-key-table_editor {
                display: block;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        saved_database = st.session_state.get("saved_database", "")
        databases = list_databases(DATA_DIR)
        if saved_database:
            show_saved_choice(
                "database_fold",
                "database_label",
                "database_editor",
                f"Database: {saved_database}",
                databases,
                saved_database,
                "database_edit",
                replace_database,
            )
            tables = list_tables(DATA_DIR / saved_database)
            saved_table = st.session_state.get("saved_table", "")
            if saved_table:
                show_saved_choice(
                    "table_fold",
                    "table_label",
                    "table_editor",
                    f"Table: {saved_table}",
                    tables,
                    saved_table,
                    "table_edit",
                    replace_table,
                )
                columns = load_columns(saved_database, saved_table)
                persona_column = st.selectbox(
                    "Which column pertains to personas?",
                    [column["name"] for column in columns],
                    index=None,
                    key=f"persona_column_{saved_database}_{saved_table}",
                    placeholder="Select a column",
                )
                if persona_column:
                    filters_open = st.session_state.get("show_filters", False)
                    if not filters_open and st.button(
                        "Apply filters",
                        icon=":material/filter_alt:",
                        key="apply_filters",
                    ):
                        st.session_state.show_filters = True
                        st.session_state.filter_rows = 1
                        st.rerun()
                    if filters_open:
                        show_filter_table(
                            saved_database, saved_table, columns, persona_column
                        )
            elif tables:
                st.selectbox(
                    "Choose Your Table",
                    tables,
                    index=None,
                    key="table_choice",
                    on_change=save_table,
                )
        else:
            if databases:
                st.selectbox(
                    "Choose Database",
                    databases,
                    index=None,
                    key="database_choice",
                    on_change=save_database,
                )
