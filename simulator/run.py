"""Run a simulation from the submitted inputs."""

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from ingest_personas.sqlite import connect_sqlalchemy, connect_sqlite
from pipeline.inference import (
    _run_chatgpt_groups,
    run_jev_calls,
    run_jev_inference,
)
from pipeline.prepare import (
    create_instructions,
    create_state,
    iter_persona_pages,
    prepare_campaign_info,
    prepare_question_info,
)

SIMULATION_TABLES = (
    Path(__file__).resolve().parents[1] / "sql" / "simulation_tables.sql"
)


def persist_simulation(
    conn: sqlite3.Connection,
    simulation_id: int,
    simulation_name: str,
    model_name: str,
    status: str,
) -> None:
    """Record a simulation run or update its outcome."""
    if status == "running":
        conn.execute(
            """
            INSERT INTO simulations (simulation_id, simulation_name, model_name, status)
            VALUES (?, ?, ?, ?)
            """,
            (simulation_id, simulation_name, model_name, status),
        )
    else:
        conn.execute(
            "UPDATE simulations SET status = ? WHERE simulation_id = ?",
            (status, simulation_id),
        )


def parse_typesafe_response(answer: Any) -> tuple[Any, None]:
    """Return the stored value from a typesafe answer."""
    if answer.type == "noul":
        value = answer.noul  # value is probability of true
    if answer.type == "choice":
        value = answer.choice  # value is the chosen answer
    if answer.type == "score":
        value = answer.score  # value is the weighted score of the reaction
    return value, "Jev does not provide reasons"


def parse_openai_response(answer: Any) -> tuple[str, str]:
    """Return the stored choice and reason from a ChatGPT answer."""
    return answer.choice, answer.reason


def parse_model_response(model_name: str, answer: Any) -> tuple[Any, str | None]:
    """Return the value and reason to store for one model answer."""
    if model_name.startswith("gpt"):
        return parse_openai_response(answer)
    return parse_typesafe_response(answer)


def persist_simulation_inputs(
    simulation_path: Path,
    simulation_name: str,
    model_name: str,
    campaigns: list[dict[str, object]],
) -> int:
    """Save a new simulation with its campaigns and questions, and return its id."""
    with connect_sqlalchemy(simulation_path) as conn:
        transaction = None
        try:
            raw = conn.connection.driver_connection

            # Create the simulation tables when they are not already there.
            raw.executescript(SIMULATION_TABLES.read_text())
            transaction = conn.begin()

            # Next simulation id.
            simulation_id = raw.execute(
                "SELECT COALESCE(MAX(simulation_id), 0) + 1 FROM simulations"
            ).fetchone()[0]

            # Persist this run as in progress.
            persist_simulation(
                raw, simulation_id, simulation_name, model_name, "running"
            )

            # Persist unsaved campaigns.
            campaign_info_df = prepare_campaign_info(raw, campaigns)
            unsaved_campaigns = campaign_info_df.loc[campaign_info_df["is_saved"] != 1]

            if not unsaved_campaigns.empty:
                unsaved_campaigns.to_sql(
                    "campaigns", conn, if_exists="append", index=False
                )

            # Add campaign ids to the campaigns.
            campaign_ids = campaign_info_df["id"].tolist()
            for campaign_id, campaign in zip(campaign_ids, campaigns, strict=True):
                campaign["id"] = campaign_id

            # Persist the simulation-campaign relationships.
            simulation_campaigns_df = pd.DataFrame(
                {"simulation_id": simulation_id, "campaign_id": campaign_info_df["id"]}
            )
            simulation_campaigns_df.to_sql(
                "simulation_campaigns", conn, if_exists="append", index=False
            )

            question_info_df = prepare_question_info(raw, campaigns)

            campaign_questions_df = question_info_df.loc[
                :, ["campaign_id", "id"]
            ].rename(columns={"id": "question_id"})

            # Persist unsaved questions.
            unsaved_questions = (
                question_info_df.loc[question_info_df["is_saved"] == 0]
                .drop(columns=["campaign_id"])
                .assign(
                    criteria=lambda df: df["criteria"].map(
                        lambda v: v if isinstance(v, str) else json.dumps(v)
                    )
                )
            )

            if not unsaved_questions.empty:
                unsaved_questions.to_sql(
                    "questions", conn, if_exists="append", index=False
                )

            # Persist the campaign-question relationships.
            campaign_questions_df.to_sql(
                "campaign_questions", conn, if_exists="append", index=False
            )

            transaction.commit()
        except Exception:
            if transaction is not None and transaction.is_active:
                transaction.rollback()
            raise
    return simulation_id


def run_simulation_with_typesafe(
    model_name: str,
    pages: Iterator[tuple[dict[object, str], dict[object, dict[str, object]]]],
    campaigns: list[dict[str, object]],
    simulation_path: Path,
    simulation_name: str,
) -> None:
    """Ask Jev for each persona and store that row when its campaigns are done."""
    write_lock = threading.Lock()

    def answer_persona(row: dict[str, object], persona: str) -> None:
        """Call Jev for each of this persona's campaigns and store the row."""
        for campaign in campaigns:
            instructions = create_instructions(campaign["id"], campaign["questions"])
            state = create_state(persona, str(campaign["description"]))
            simulated_responses = run_jev_inference(model_name, instructions, state)
            for instruction in instructions:
                answer = simulated_responses.answers[instruction["question_name"]]
                value, reason = parse_typesafe_response(answer)
                column = str(instruction["question_column_name"])
                row[column] = value
                row[column + "_reason"] = reason
        # Store this persona before the worker takes another.
        with write_lock, connect_sqlite(simulation_path) as conn:
            pd.DataFrame([row]).to_sql(
                simulation_name, conn, if_exists="append", index=False
            )

    def calls() -> Iterator[Callable[[], None]]:
        # The next page is read when the queue can take another persona.
        for page_personas, page_rows in pages:
            for persona_id, persona in page_personas.items():
                row = page_rows[persona_id]
                yield lambda row=row, persona=persona: answer_persona(row, persona)

    run_jev_calls(calls())


def run_simulation_with_openai(
    model_name: str,
    pages: Iterator[tuple[dict[object, str], dict[object, dict[str, object]]]],
    campaigns: list[dict[str, object]],
    simulation_path: Path,
    simulation_name: str,
    simulation_id: int,
) -> None:
    """Ask ChatGPT for every persona page, store each finished batch, and mark success."""
    job_rows: list[tuple[dict[str, object], list[dict[str, object]]]] = []

    def groups() -> Iterator[
        list[tuple[int, list[dict[str, object]], dict[str, str], str | None]]
    ]:
        # One group per persona, so every campaign for that persona stays in one batch.
        job_index = 0
        for personas, page_rows in pages:
            for persona_id, persona in personas.items():
                group = []
                row = page_rows[persona_id]
                for campaign in campaigns:
                    instructions = create_instructions(
                        int(campaign["id"]), campaign["questions"]
                    )
                    state = create_state(str(persona), str(campaign["description"]))
                    group.append(
                        (
                            job_index,
                            instructions,
                            state,
                            f"PR_{persona_id}_CMP_{campaign['id']}",
                        )
                    )
                    job_rows.append((row, instructions))
                    job_index += 1
                yield group

    def write_batch(
        parsed: dict[str, tuple[Any, dict[str, Any]]],
    ) -> None:
        """Store this batch's persona rows without changing the simulation status."""
        ready: dict[object, dict[str, object]] = {}
        for custom_id, (answer, _usage) in parsed.items():
            job_text, question_text = custom_id.split(":")
            row, instructions = job_rows[int(job_text)]
            instruction = instructions[int(question_text)]
            value, reason = parse_openai_response(answer)
            column = str(instruction["question_column_name"])
            row[column] = value
            row[column + "_reason"] = reason
            ready[row["persona_id"]] = row
        if not ready:
            return
        with connect_sqlite(simulation_path) as conn:
            pd.DataFrame(list(ready.values())).to_sql(
                simulation_name, conn, if_exists="append", index=False
            )

    # Returns only after every submitted batch has been written.
    _run_chatgpt_groups(model_name, groups(), explicit_cache=True, on_batch=write_batch)
    with connect_sqlite(simulation_path) as conn:
        persist_simulation(conn, simulation_id, simulation_name, model_name, "success")


def prepare_simulation(
    persona_db: str | Path,
    simulation_db: str | Path,
    simulation_name: str,
    model_name: str,
    persona_table: str,
    filters: str | list[dict[str, object]],
    selected_columns: dict[str, object],
    campaigns: list[dict[str, object]],
    limit: int | None = None,
) -> None:
    """Save the simulation inputs, run the model, and store the answers."""
    personas_path = Path(persona_db).expanduser().resolve()
    simulation_path = Path(simulation_db).expanduser().resolve()
    simulation_path.parent.mkdir(parents=True, exist_ok=True)
    simulation_id = persist_simulation_inputs(
        simulation_path, simulation_name, model_name, campaigns
    )

    try:
        if model_name.startswith("jev"):
            # Read one persona page at a time. The next page waits while the queue is full.
            # Success is recorded only after every worker has finished.
            run_simulation_with_typesafe(
                model_name,
                iter_persona_pages(
                    personas_path, persona_table, filters, selected_columns, limit
                ),
                campaigns,
                simulation_path,
                simulation_name,
            )
            with connect_sqlite(simulation_path) as conn:
                persist_simulation(
                    conn, simulation_id, simulation_name, model_name, "success"
                )
        else:
            # Pages keep an unfilled batch open instead of closing it early.
            # Success is recorded after every submitted batch has been written.
            run_simulation_with_openai(
                model_name,
                iter_persona_pages(
                    personas_path, persona_table, filters, selected_columns, limit
                ),
                campaigns,
                simulation_path,
                simulation_name,
                simulation_id,
            )

    except Exception:
        with connect_sqlite(simulation_path) as conn:
            # Mark the simulation failed. Persona rows already stored stay in place.
            persist_simulation(
                conn, simulation_id, simulation_name, model_name, "failure"
            )
        raise
