"""Ask for the simulation name, study group, and filters."""

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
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
    """Drop the column choices, filters, and their widget values."""
    for key in list(st.session_state.keys()):
        if key.startswith(("persona_column", "id_column")):
            st.session_state.pop(key, None)
    st.session_state.pop("show_filters", None)
    st.session_state.pop("persona_limit", None)
    st.session_state.pop("selected_columns", None)
    st.session_state.pop("filters", None)
    for key in list(st.session_state.keys()):
        if key.startswith(("filter_", "result_columns")):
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


def add_filter_row() -> None:
    """Append a blank filter row."""
    row_ids = st.session_state.setdefault("filter_row_ids", [])
    next_id = st.session_state.get("filter_row_next", 0)
    row_ids.append(next_id)
    st.session_state.filter_row_next = next_id + 1


def delete_filter_row(row_id: int) -> None:
    """Remove one filter row and the values entered on it."""
    row_ids = st.session_state.get("filter_row_ids", [])
    st.session_state.filter_row_ids = [row for row in row_ids if row != row_id]
    for name in (
        "filter_column",
        "filter_type",
        "filter_single",
        "filter_multi",
        "filter_min",
        "filter_max",
        "filter_column_locked",
        "filter_type_locked",
        "filter_values_locked",
    ):
        st.session_state.pop(f"{name}_{row_id}", None)


def package_filter(row_id: int) -> dict[str, object] | None:
    """Return one filter in the backend shape, or nothing when it is incomplete."""
    column = st.session_state.get(f"filter_column_{row_id}")
    filter_type = st.session_state.get(f"filter_type_{row_id}")
    if not column or not filter_type:
        return None
    if filter_type == "single_select":
        value = st.session_state.get(f"filter_single_{row_id}")
        if value is None:
            return None
        values: object = [value]
    elif filter_type == "multi_select":
        values = list(st.session_state.get(f"filter_multi_{row_id}") or [])
        if not values:
            return None
    elif filter_type == "slider":
        minimum = typed_int(st.session_state.get(f"filter_min_{row_id}"))
        maximum = typed_int(st.session_state.get(f"filter_max_{row_id}"))
        if minimum is None or maximum is None:
            return None
        values = [minimum, maximum]
    else:
        return None
    return {"columns": column, "type": filter_type, "values": values}


def typed_int(value: object) -> int | None:
    """Return a whole number typed into a live text field."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def prepare_live_text(key: str) -> None:
    """Store a previously saved number as text before a live field reads it."""
    value = st.session_state.get(key)
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        st.session_state[key] = str(value)


def live_text(
    label: str,
    key: str,
    placeholder: str | None = None,
    label_visibility: str = "visible",
) -> None:
    """Show a text field that stores each keystroke."""
    prepare_live_text(key)
    if key not in st.session_state:
        st.text_input(
            label,
            value=None,
            key=key,
            live="0ms",
            placeholder=placeholder,
            label_visibility=label_visibility,
        )
        return
    st.text_input(
        label,
        key=key,
        live="0ms",
        placeholder=placeholder,
        label_visibility=label_visibility,
    )


def persona_limit() -> int | None:
    """Return the persona cap when it is an integer greater than zero."""
    number = typed_int(st.session_state.get("persona_limit"))
    if number is None or number < 1:
        return None
    return number


def persona_limit_allows_submit() -> bool:
    """Allow an empty cap, and reject any value that is not above zero."""
    value = st.session_state.get("persona_limit")
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    return persona_limit() is not None


def submit_study_group(id_key: str, persona_key: str, other_key: str) -> None:
    """Store the column selection and filters, then fold the persona form."""
    if not persona_limit_allows_submit():
        return
    other_columns = list(st.session_state.get(other_key) or [])
    st.session_state.selected_columns = {
        "id": st.session_state[id_key],
        "persona_column": st.session_state[persona_key],
        "other_columns": other_columns,
    }
    st.session_state.filters = [
        item
        for row_id in st.session_state.get("filter_row_ids", [])
        if (item := package_filter(row_id)) is not None
    ]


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
            live_text(
                "Minimum",
                f"filter_min_{row}",
                None if column["minimum"] is None else str(column["minimum"]),
                "collapsed",
            )
        with maximum:
            live_text(
                "Maximum",
                f"filter_max_{row}",
                None if column["maximum"] is None else str(column["maximum"]),
                "collapsed",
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
    persona_column: str | None,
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
    st.button(
        "\u200b",
        icon=":material/add:",
        key="add_filter",
        width="stretch",
        on_click=add_filter_row,
    )

    filter_columns = [
        column["name"] for column in columns if column["name"] != persona_column
    ]
    columns_by_name = {column["name"]: column for column in columns}
    header = st.columns([2, 2, 3, 0.4], vertical_alignment="bottom")
    header[0].write("Filter column")
    header[1].write("Filter type")
    header[2].write("Values")
    row_ids = st.session_state.get("filter_row_ids", [])

    for row in row_ids:
        taken = {
            st.session_state.get(f"filter_column_{other}")
            for other in row_ids
            if other != row
        }
        available_columns = [name for name in filter_columns if name not in taken]
        column_key = f"filter_column_{row}"
        current_column = st.session_state.get(column_key)
        if current_column is not None and current_column not in available_columns:
            st.session_state.pop(column_key, None)
            clear_filter_details(row)
        filter_column, filter_type, values, remove = st.columns(
            [2, 2, 3, 0.4], vertical_alignment="bottom"
        )
        with filter_column:
            if available_columns:
                chosen_column = st.selectbox(
                    "Filter column",
                    available_columns,
                    index=None,
                    key=column_key,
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
        with remove:
            st.button(
                "\u200b",
                icon=":material/delete:",
                key=f"delete_filter_{row}",
                on_click=delete_filter_row,
                args=(row,),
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
                selected_columns = st.session_state.get("selected_columns")
                if selected_columns:
                    with st.container(border=True, width="content"):
                        st.text(f"ID: {selected_columns['id']}")
                        st.text(f"Persona: {selected_columns['persona_column']}")
                else:
                    columns = load_columns(saved_database, saved_table)
                    column_names = [column["name"] for column in columns]
                    id_key = f"id_column_{saved_database}_{saved_table}"
                    persona_key = f"persona_column_{saved_database}_{saved_table}"
                    other_key = f"result_columns_{saved_database}_{saved_table}"
                    st.write("Provide more information")
                    id_box, persona_box = st.columns(2, vertical_alignment="bottom")
                    with id_box:
                        id_column = st.selectbox(
                            "ID column",
                            column_names,
                            index=None,
                            key=id_key,
                            placeholder="Select a column",
                        )
                    with persona_box:
                        persona_column = st.selectbox(
                            "Persona column",
                            column_names,
                            index=None,
                            key=persona_key,
                            placeholder="Select a column",
                        )
                    other_options = [
                        name
                        for name in column_names
                        if name not in {id_column, persona_column}
                    ]
                    if other_key in st.session_state:
                        st.session_state[other_key] = [
                            name
                            for name in st.session_state[other_key]
                            if name in other_options
                        ]
                    st.multiselect(
                        "Select other columns you would like to see in the results",
                        other_options,
                        key=other_key,
                        help="This will help analyse results",
                    )
                    filters_open = st.session_state.get("show_filters", False)
                    if not filters_open and st.button(
                        "Apply filters",
                        icon=":material/filter_alt:",
                        key="apply_filters",
                    ):
                        st.session_state.show_filters = True
                        st.session_state.filter_row_ids = [0]
                        st.session_state.filter_row_next = 1
                        st.rerun()
                    if filters_open:
                        show_filter_table(
                            saved_database, saved_table, columns, persona_column
                        )
                    live_text(
                        "If you want a smaller run, limit max personas:",
                        "persona_limit",
                    )
                    row_ids = (
                        st.session_state.get("filter_row_ids", [])
                        if filters_open
                        else []
                    )
                    ready = (
                        bool(id_column and persona_column)
                        and persona_limit_allows_submit()
                        and all(
                            package_filter(row_id) is not None for row_id in row_ids
                        )
                    )
                    st.button(
                        "Submit",
                        key="submit_study_group",
                        disabled=not ready,
                        on_click=submit_study_group,
                        args=(id_key, persona_key, other_key),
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
