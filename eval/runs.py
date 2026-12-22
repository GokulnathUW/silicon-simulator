import asyncio
import json
import random
import re
from pathlib import Path

import pandas as pd

from config import SIMULATION_DB_PATH
from database.utils import connect_sqlite
from simulator.user_inputs import fetch_personas

ROOT = Path(__file__).resolve().parents[1]
SIMULATION_TABLES = ROOT / "database" / "queries" / "simulations.sql"
EVAL_TABLES = ROOT / "database" / "queries" / "eval_tables.sql"
MAX_SUB_ITEMS = 2
SAMPLE_SEED = 30


def collect_personas(
    db_path: str | Path,
    table_name: str,
    filters: list[dict[str, object]] | None,
    selected_columns: dict[str, object],
    limit: int | None = None,
) -> list[dict[str, object]]:
    """Return personas, each with an id, persona text, and attributes."""
    return fetch_personas(
        db_path,
        table_name,
        filters,
        selected_columns,
        limit,
    )


def persona_frame(personas: list[dict[str, object]]) -> pd.DataFrame:
    """Return a persona table with persona_id, persona_summary, and attributes."""
    return pd.DataFrame(
        [
            {
                "persona_id": str(persona["id"]),
                **persona["attributes"],
                "persona_summary": str(persona["persona"]),
            }
            for persona in personas
        ]
    )


def split_sentences(text: str) -> list[str]:
    """Return the sentences in text.

    The period in U.S. is not a sentence boundary.
    """
    protected = text.replace("U.S.", "U\u0000S\u0000")
    parts = re.split(r"(?<=[.!?])\s+", protected.strip())
    return [
        part.replace("U\u0000S\u0000", "U.S.").strip() for part in parts if part.strip()
    ]


def collect_questions(db_path: str | Path) -> list[dict[str, object]]:
    """Return the wave 4 multiple-choice and matrix questions."""
    with connect_sqlite(db_path) as conn:
        question_rows = conn.execute(
            """
            SELECT
                q.item_id, q.question_id, q.sub_id, q.question_type,
                q.question_text, q.item_text, q.options_json
            FROM questions AS q
            WHERE LOWER(q.question_type) IN ('mc', 'matrix')
              AND q.is_overlap = 1
            ORDER BY q.item_id
            """
        ).fetchall()
    return _questions_from_rows(question_rows)


def _questions_from_rows(
    question_rows: list[tuple[object, ...]],
) -> list[dict[str, object]]:
    questions: list[dict[str, object]] = []
    campaign_ids: dict[str, int] = {}
    for (
        item_id,
        question_id,
        sub_id,
        question_type,
        question_text,
        item_text,
        options_json,
    ) in question_rows:
        options = json.loads(options_json)
        sentences = split_sentences(question_text or "")
        if len(sentences) > 1:
            campaign = " ".join(sentences[:-1])
            ask = sentences[-1]
        else:
            campaign = ""
            ask = (question_text or "").strip()
        if campaign not in campaign_ids:
            campaign_ids[campaign] = len(campaign_ids) + 1

        # Matrix options are score levels. Multiple choice stays a choice.
        if question_type.lower() == "matrix":
            if item_text:
                ask = f"{ask} {item_text}".strip()
            model_type = "score"
            criteria: object = options
        else:
            model_type = "choice"
            criteria = {option: option for option in options}

        questions.append(
            {
                "item_id": item_id,
                "question_id": question_id,
                "sub_id": sub_id,
                "question_type": model_type,
                "campaign": campaign,
                "campaign_id": campaign_ids[campaign],
                "instructions": ask,
                "criteria": criteria,
            }
        )
    return questions


def sample_questions(
    questions: list[dict[str, object]],
    limit: int,
    max_sub_items: int,
    seed: int,
) -> list[dict[str, object]]:
    """Return up to `limit` items, with at most `max_sub_items` sub-items of one question."""
    if limit <= 0 or not questions:
        return []
    grouped: dict[str, list[dict[str, object]]] = {}
    for question in questions:
        grouped.setdefault(str(question["question_id"]), []).append(question)

    # A question with many sub-items would otherwise dominate the sample.
    rng = random.Random(seed)
    capped: list[dict[str, object]] = []
    for items in grouped.values():
        sub_items = [question for question in items if question.get("sub_id")]
        plain = [question for question in items if not question.get("sub_id")]
        if len(sub_items) > max_sub_items:
            sub_items = rng.sample(sub_items, max_sub_items)
        capped.extend(plain)
        capped.extend(sub_items)

    chosen = capped if len(capped) <= limit else rng.sample(capped, limit)
    return sorted(chosen, key=lambda question: str(question["item_id"]))


def load_labels(
    db_path: str | Path,
    persona_ids: list[str],
) -> dict[tuple[str, str], str]:
    """Return wave 4 labels for these personas, keyed by persona id and item id."""
    if not persona_ids:
        return {}
    placeholders = ", ".join("?" for _ in persona_ids)
    with connect_sqlite(db_path) as conn:
        answer_rows = conn.execute(
            f"""
            SELECT a.persona_id, a.item_id, a.value_label
            FROM answers_wave4 AS a
            JOIN questions AS q ON q.item_id = a.item_id
            WHERE LOWER(q.question_type) IN ('mc', 'matrix')
              AND q.is_overlap = 1
              AND a.persona_id IN ({placeholders})
            """,
            persona_ids,
        ).fetchall()
    return {(persona_id, item_id): label for persona_id, item_id, label in answer_rows}


def calculate_accuracy(
    predicted: object,
    actual_label: object | None,
    options: list[str],
    question_type: str,
) -> float | None:
    """Return 1 - abs(model answer - human answer) / answer range.

    Answers are positions on the option list, and the range is its length minus one.
    """
    if question_type == "score":
        model_answer = float(predicted)
    elif str(predicted) in options:
        model_answer = float(options.index(str(predicted)))
    else:
        return None

    answer_range = len(options) - 1
    if answer_range <= 0 or actual_label is None or str(actual_label) not in options:
        return None
    human_answer = options.index(str(actual_label))
    return 1 - abs(model_answer - human_answer) / answer_range


def _option_list(criteria: object) -> list[dict[str, object]]:
    """Return answer options in the shape the async runners expect."""
    if isinstance(criteria, dict):
        return [{"label": str(label)} for label in criteria]
    if not isinstance(criteria, list):
        return []
    options: list[dict[str, object]] = []
    for item in criteria:
        if isinstance(item, dict):
            options.append(item if "label" in item else {"label": str(item)})
        else:
            options.append({"label": str(item)})
    return options


def _answer_options(criteria: object) -> list[str]:
    """Return option labels in the order used for accuracy."""
    return [str(option["label"]) for option in _option_list(criteria)]


def prepare_model_inputs(
    personas: list[dict[str, object]],
    questions: list[dict[str, object]],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[int, dict[str, object]],
]:
    """Return runner personas, campaigns, questions, and the eval question for each question id."""
    runner_personas = [
        {"id": persona["id"], "persona": persona["persona"]} for persona in personas
    ]
    campaigns: list[dict[str, object]] = []
    seen_campaigns: set[int] = set()
    runner_questions: list[dict[str, object]] = []
    questions_by_id: dict[int, dict[str, object]] = {}
    for question_id, question in enumerate(questions, start=1):
        campaign_id = int(question["campaign_id"])
        if campaign_id not in seen_campaigns:
            seen_campaigns.add(campaign_id)
            campaigns.append(
                {
                    "id": campaign_id,
                    "description": question.get("campaign") or "",
                }
            )
        questions_by_id[question_id] = question
        runner_questions.append(
            {
                "id": question_id,
                "campaign_id": campaign_id,
                "description": question["instructions"],
                "type": question["question_type"],
                "options": _option_list(question.get("criteria")),
            }
        )
    return runner_personas, campaigns, runner_questions, questions_by_id


def _ensure_simulation_rows(
    model_name: str,
    campaigns: list[dict[str, object]],
    questions: list[dict[str, object]],
) -> int:
    """Insert the rows the async runners reference and return the new simulation id."""
    provider_name = "openai" if model_name.startswith("gpt") else "typesafe"
    SIMULATION_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect_sqlite(SIMULATION_DB_PATH) as conn:
        conn.executescript(SIMULATION_TABLES.read_text())
        simulation_id = conn.execute(
            "SELECT COALESCE(MAX(id), 0) + 1 FROM simulations"
        ).fetchone()[0]
        conn.execute(
            """
            INSERT INTO simulations (
                id, name, provider_name, model_name, prompt_version, persona_filters_json
            ) VALUES (?, 'eval', ?, ?, 'eval', '[]')
            """,
            (simulation_id, provider_name, model_name),
        )
        conn.executemany(
            "INSERT OR IGNORE INTO campaigns (id, description) VALUES (?, ?)",
            [(campaign["id"], campaign["description"]) for campaign in campaigns],
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO questions (id, name, type, description, options)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    question["id"],
                    str(question["id"]),
                    question["type"],
                    question["description"],
                    json.dumps(question["options"]),
                )
                for question in questions
            ],
        )
    return simulation_id


def _read_prediction(
    model_name: str,
    question_type: str,
    response_json: str,
) -> tuple[object, str | None, str | None]:
    """Return the predicted answer, reason, and probability JSON from a stored response."""
    stored = json.loads(response_json)
    if model_name.startswith("gpt"):
        return stored.get("response"), stored.get("reason"), None

    answer = stored.get("response", stored)
    if not isinstance(answer, dict):
        return answer, None, None
    probabilities = answer.get("probabilities")
    encoded = None
    if isinstance(probabilities, dict):
        encoded = json.dumps(
            {str(level): value for level, value in probabilities.items()}
        )
    if question_type == "score":
        return answer.get("score"), None, encoded
    if "choice" in answer:
        return answer.get("choice"), None, encoded
    return answer.get("noul"), None, encoded


def _load_stored_answers(simulation_id: int) -> dict[tuple[str, int], str]:
    """Return completed response JSON keyed by persona id and question id."""
    with connect_sqlite(SIMULATION_DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT persona_id, question_id, response_json
            FROM simulation_persona_results
            WHERE simulation_id = ? AND status = 'complete' AND response_json IS NOT NULL
            """,
            (simulation_id,),
        ).fetchall()
    return {
        (str(persona_id), int(question_id)): response_json
        for persona_id, question_id, response_json in rows
    }


async def _run_model(
    simulation_id: int,
    model_name: str,
    personas: list[dict[str, object]],
    campaigns: list[dict[str, object]],
    questions: list[dict[str, object]],
    explicit_cache: bool,
    prompt_cache_key: bool,
) -> dict[str, int | float]:
    """Run the provider that matches the model name."""
    if model_name.startswith("gpt"):
        from simulator.inference.openai.run_simulation import run_simulation_with_openai

        return await run_simulation_with_openai(
            simulation_id,
            model_name,
            personas,
            campaigns,
            questions,
            explicit_cache,
            prompt_cache_key,
        )

    from simulator.inference.typesafe.run_simulation import run_simulation_with_typesafe

    metrics = await run_simulation_with_typesafe(
        simulation_id,
        model_name,
        personas,
        campaigns,
        questions,
    )
    return {
        "total_successes": metrics.successes,
        "total_failures": metrics.failures,
        "total_input_tokens": metrics.input_tokens,
        "total_output_tokens": metrics.output_tokens,
        "total_cached_reads": 0,
        "total_cached_writes": 0,
        "total_time_seconds": metrics.total_time_seconds,
    }


def run_model(
    personas: list[dict[str, object]],
    questions: list[dict[str, object]],
    model_name: str,
    *,
    explicit_cache: bool = True,
    prompt_cache_key: bool = True,
) -> tuple[int, dict[str, int | float], dict[int, dict[str, object]]]:
    """Ask the async provider and return the simulation id, totals, and eval questions."""
    runner_personas, campaigns, runner_questions, questions_by_id = (
        prepare_model_inputs(personas, questions)
    )
    simulation_id = _ensure_simulation_rows(model_name, campaigns, runner_questions)
    metrics = asyncio.run(
        _run_model(
            simulation_id,
            model_name,
            runner_personas,
            campaigns,
            runner_questions,
            explicit_cache,
            prompt_cache_key,
        )
    )
    return simulation_id, metrics, questions_by_id


def run_eval(
    personas: pd.DataFrame,
    questions: list[dict[str, object]],
    table_name: str,
    persona_column: str,
    model_name: str,
    labels: pd.DataFrame,
) -> list[dict[str, object]]:
    """Return each persona's answer, store the rows, and print accuracy."""
    table_name = f"eval_{table_name}"
    people = personas.copy()
    people["persona_id"] = people["persona_id"].astype(str)
    labels = labels.astype({"persona_id": str, "item_id": str})
    label_by_item = {
        (str(row.persona_id), str(row.item_id)): row.actual_label
        for row in labels.itertuples(index=False)
    }

    print(f"Model: {model_name}", flush=True)
    print(f"Experiment: {table_name}", flush=True)
    persona_inputs = [
        {"id": row["persona_id"], "persona": row[persona_column]}
        for _, row in personas.iterrows()
    ]
    simulation_id, metrics, questions_by_id = run_model(
        persona_inputs,
        questions,
        model_name,
    )
    stored_answers = _load_stored_answers(simulation_id)

    results: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    accuracies: list[float] = []
    for persona in persona_inputs:
        persona_id = str(persona["id"])
        for question_id, question in questions_by_id.items():
            response_json = stored_answers.get((persona_id, question_id))
            if response_json is None:
                continue
            item_id = str(question["item_id"])
            question_type = str(question["question_type"])
            predicted, reason, probabilities = _read_prediction(
                model_name,
                question_type,
                response_json,
            )
            accuracy_type = "choice" if model_name.startswith("gpt") else question_type
            row_accuracy = calculate_accuracy(
                predicted,
                label_by_item.get((persona_id, item_id)),
                _answer_options(question.get("criteria")),
                accuracy_type,
            )
            if row_accuracy is not None:
                accuracies.append(row_accuracy)
            predictions.append(
                {
                    "persona_id": persona_id,
                    "item_id": item_id,
                    "predicted": predicted,
                    "reason": reason,
                    "probabilities": probabilities,
                }
            )
            results.append(
                {
                    "persona_id": persona_id,
                    "item_id": item_id,
                    "response": json.loads(response_json),
                }
            )

    frame = pd.DataFrame(
        predictions,
        columns=["persona_id", "item_id", "predicted", "reason", "probabilities"],
    )
    frame = frame.merge(people, on="persona_id", how="left").merge(
        labels, on=["persona_id", "item_id"], how="left"
    )

    accuracy = sum(accuracies) / len(accuracies) if accuracies else None
    SIMULATION_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect_sqlite(SIMULATION_DB_PATH) as conn:
        conn.executescript(EVAL_TABLES.read_text())
        columns = [row[1] for row in conn.execute("PRAGMA table_info(eval_runs)")]
        if "accuracy" not in columns:
            conn.execute("ALTER TABLE eval_runs ADD COLUMN accuracy REAL")
        frame.to_sql(table_name, conn, if_exists="append", index=False)
        eval_id = conn.execute(
            "SELECT COALESCE(MAX(eval_id), 0) + 1 FROM eval_runs"
        ).fetchone()[0]
        conn.execute(
            """
            INSERT INTO eval_runs (
                eval_id, name, model_name, persona_limit, status,
                input_tokens, output_tokens, accuracy
            ) VALUES (?, ?, ?, ?, 'success', ?, ?, ?)
            """,
            (
                eval_id,
                table_name,
                model_name,
                len(personas),
                metrics["total_input_tokens"],
                metrics["total_output_tokens"],
                accuracy,
            ),
        )

    if accuracy is not None:
        print(f"{table_name}: accuracy {accuracy:.4f}", flush=True)

    return results
