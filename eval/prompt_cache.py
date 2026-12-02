"""Run implicit, explicit, and explicit-with-key prompt-cache conditions."""

import argparse
import json
from pathlib import Path
from typing import Literal

from tqdm import tqdm

from config import setting, setting_path
from eval.runs import collect_personas
from ingest_personas.sqlite import connect_sqlite
from simulator.inference import _ChatgptResponse, run_chatgpt_inference
from simulator.model_inputs import create_instructions, create_state

N_PERSONAS = 20
N_QUESTIONS = 30
MODES = ("implicit", "explicit", "explicit-key")


def cache_hit_rate(cached_reads: int, input_tokens: int) -> float | None:
    """Return cached reads divided by input tokens."""
    if input_tokens == 0:
        return None
    return cached_reads / input_tokens


def cache_reuse_rate(cached_reads: int, cached_writes: int) -> float | None:
    """Return cached reads divided by cached writes."""
    if cached_writes == 0:
        return None
    return cached_reads / cached_writes


# Standard short-context prices for gpt-6.1-terra, in dollars per million tokens.
TERRA_INPUT_PER_MILLION = 1.00
TERRA_CACHED_PER_MILLION = 0.05
TERRA_WRITE_PER_MILLION = 1.25


def input_cost(input_tokens: int, cached_reads: int, cached_writes: int) -> float:
    """Return the gpt-6.1-terra input cost for one run."""
    uncached = input_tokens - cached_reads - cached_writes
    return (
        uncached * TERRA_INPUT_PER_MILLION
        + cached_reads * TERRA_CACHED_PER_MILLION
        + cached_writes * TERRA_WRITE_PER_MILLION
    ) / 1_000_000


def latency_improvement(current: float | None, previous: float | None) -> float | None:
    """Return how much faster current is than previous, as a fraction of previous."""
    if current is None or previous is None or previous == 0:
        return None
    return (previous - current) / previous


ModeResult = tuple[float | None, float]


def cost_savings(current: float, previous: float | None) -> float | None:
    """Return how much cheaper current is than previous, as a fraction of previous."""
    return latency_improvement(current, previous)


def collect_demo_questions(
    questions_db: str | Path,
    limit: int,
) -> list[dict[str, object]]:
    """Return the loaded scenarios, in campaign order, up to limit."""
    if limit <= 0:
        return []

    with connect_sqlite(questions_db) as conn:
        question_rows = conn.execute(
            """
            SELECT category, campaign, instructions_json, criteria_json
            FROM questions
            ORDER BY rowid
            """
        ).fetchall()
        reaction_rows = conn.execute(
            """
            SELECT name, instructions_json, criteria_json
            FROM reactions
            ORDER BY rowid
            """
        ).fetchall()

    reactions: list[dict[str, object]] = []
    for name, instructions_json, criteria_json in reaction_rows:
        instructions = json.loads(instructions_json)
        reactions.append(
            {
                "item_id": name,
                "question_type": "score",
                "instructions": instructions["question"],
                "focus": instructions["focus"],
                "criteria": json.loads(criteria_json),
            }
        )

    questions: list[dict[str, object]] = []
    campaign_ids: dict[str, int] = {}
    for category, campaign, instructions_json, criteria_json in question_rows:
        if campaign not in campaign_ids:
            campaign_ids[campaign] = len(campaign_ids) + 1
        campaign_id = campaign_ids[campaign]
        if category == "score":
            for reaction in reactions:
                questions.append(
                    {
                        **reaction,
                        "campaign": campaign,
                        "campaign_id": campaign_id,
                    }
                )
            continue
        instructions = json.loads(instructions_json)
        questions.append(
            {
                "item_id": f"{category}-{len(questions) + 1}",
                "question_type": category,
                "instructions": instructions["question"],
                "focus": instructions["focus"],
                "criteria": json.loads(criteria_json),
                "campaign": campaign,
                "campaign_id": campaign_id,
            }
        )
    return questions[:limit]


def report_cache(
    persona_db: str | Path,
    questions_db: str | Path,
    model_name: str,
    n_personas: int,
    n_questions: int,
    label: str,
    explicit_cache: bool,
    with_key: bool,
    previous: ModeResult | None = None,
) -> ModeResult:
    """Report stats and metrics for the current prompt-cache condition."""
    if not model_name.startswith("gpt"):
        raise ValueError(
            f"Prompt cache measurement requires a gpt model, got {model_name}"
        )

    # Get the other columns from the personas table.
    with connect_sqlite(persona_db) as conn:
        column_names = [
            str(row[1])
            for row in conn.execute('PRAGMA table_info("personas")').fetchall()
        ]
    other_columns = [
        name for name in column_names if name not in {"persona_id", "persona_summary"}
    ]

    # Get the persona texts and attribute rows.
    persona_texts, _attribute_rows = collect_personas(
        persona_db,
        "personas",
        [],
        {
            "id": "persona_id",
            "persona_column": "persona_summary",
            "other_columns": other_columns,
        },
        n_personas,
    )
    # Loaded scenarios. There are no wave 4 labels to filter on.
    questions = collect_demo_questions(questions_db, n_questions)

    # Ask each persona each question in one batch.
    cached_reads = 0
    cached_writes = 0
    input_tokens = 0
    calls = [
        (persona_id, persona, question)
        for persona_id, persona in persona_texts.items()
        for question in questions
    ]
    jobs: list[
        tuple[list[dict[str, object]], dict[str, str]]
    ] = []  # [(instructions, state), ...]
    cache_keys: list[str | None] | None = [] if with_key else None
    for persona_id, persona, question in tqdm(calls, desc=label):
        state = create_state(
            str(persona),
            str(question["campaign"]),
            str(question["campaign_id"]),
        )
        instructions = create_instructions(
            int(str(question["campaign_id"])),
            [
                {
                    "id": 0,
                    "question_name": str(question["item_id"]),
                    "question_type": question["question_type"],
                    "instructions": question["instructions"],
                    "criteria": question["criteria"],
                }
            ],
        )
        jobs.append((instructions, state))
        if cache_keys is not None:
            cache_keys.append(f"PR_{persona_id}_CMP_{state['campaign_id']}")
    responses = run_chatgpt_inference(
        model_name,
        jobs,
        explicit_cache=explicit_cache,
        prompt_cache_keys=cache_keys,
    )
    # Every response carries the same batch totals, so count them once.
    elapsed_time = None
    if responses:
        elapsed_time = responses[0].elapsed
        if responses[0].usage.input_tokens is not None:
            input_tokens = responses[0].usage.input_tokens
    for response in responses:
        if not isinstance(response, _ChatgptResponse):
            raise TypeError("Prompt cache measurement requires a ChatGPT response")
        for reads, writes in zip(response.cached_reads, response.cached_writes):
            if reads is not None:
                cached_reads += reads
            if writes is not None:
                cached_writes += writes

    cost = input_cost(input_tokens, cached_reads, cached_writes)
    if previous is None:
        previous_elapsed = None
        previous_cost = None
    else:
        previous_elapsed, previous_cost = previous
    print(
        f"{label}\n"
        "Stats:\n"
        f"    1. elapsed_time: {elapsed_time}\n"
        f"    2. cached_reads: {cached_reads}\n"
        f"    3. cached_writes: {cached_writes}\n"
        "Metrics:\n"
        f"    1. cache_hit_rate: {cache_hit_rate(cached_reads, input_tokens)}\n"
        f"    2. latency_improvement_elapsed_time: "
        f"{latency_improvement(elapsed_time, previous_elapsed)}\n"
        f"    3. cache_reuse_rate: {cache_reuse_rate(cached_reads, cached_writes)}\n"
        f"    4. input_cost: {cost}\n"
        f"    5. cost_savings: {cost_savings(cost, previous_cost)}",
        flush=True,
    )
    return elapsed_time, cost


def run_implicit(
    persona_db: str | Path,
    questions_db: str | Path,
    model_name: str,
    n_personas: int = N_PERSONAS,
    n_questions: int = N_QUESTIONS,
    previous: ModeResult | None = None,
) -> ModeResult:
    """Report the cache totals for the current prompt, with no cache key."""
    return report_cache(
        persona_db,
        questions_db,
        model_name,
        n_personas,
        n_questions,
        "implicit",
        False,
        False,
        previous,
    )


def run_explicit(
    persona_db: str | Path,
    questions_db: str | Path,
    model_name: str,
    n_personas: int = N_PERSONAS,
    n_questions: int = N_QUESTIONS,
    previous: ModeResult | None = None,
) -> ModeResult:
    """Report the cache totals with an explicit breakpoint and no cache key."""
    return report_cache(
        persona_db,
        questions_db,
        model_name,
        n_personas,
        n_questions,
        "explicit",
        True,
        False,
        previous,
    )


def run_explicit_key(
    persona_db: str | Path,
    questions_db: str | Path,
    model_name: str,
    n_personas: int = N_PERSONAS,
    n_questions: int = N_QUESTIONS,
    previous: ModeResult | None = None,
) -> ModeResult:
    """Report the cache totals with an explicit breakpoint and a persona-campaign key."""
    return report_cache(
        persona_db,
        questions_db,
        model_name,
        n_personas,
        n_questions,
        "explicit-key",
        True,
        True,
        previous,
    )


def main() -> None:
    """Run the requested prompt-cache conditions."""
    parser = argparse.ArgumentParser(description="Run prompt-cache conditions.")
    parser.add_argument(
        "--persona-db",
        type=Path,
        default=setting_path("PERSONA_DB"),
        help="Persona database",
    )
    parser.add_argument(
        "--questions-db",
        type=Path,
        default=setting_path("QUESTIONS_DB"),
        help="Scenario database from scripts/load_questions.py",
    )
    parser.add_argument(
        "--model",
        default=setting("MODEL_NAME"),
        help="Model name",
    )
    parser.add_argument(
        "--n-personas",
        type=int,
        default=N_PERSONAS,
        help="Number of personas to score.",
    )
    parser.add_argument(
        "--n-questions",
        type=int,
        default=N_QUESTIONS,
        help="Maximum number of scenario questions to score.",
    )
    parser.add_argument(
        "--mode",
        nargs="*",
        choices=MODES,
        default=list[Literal["implicit", "explicit", "explicit-key"]](MODES),
        help=(
            "Conditions to score. "
            "implicit leaves caching unchanged. "
            "explicit sets a breakpoint and no cache key. "
            "explicit-key sets a breakpoint and a persona-campaign key."
        ),
    )
    args = parser.parse_args()
    modes = {
        "implicit": run_implicit,
        "explicit": run_explicit,
        "explicit-key": run_explicit_key,
    }
    previous: ModeResult | None = None
    for mode in args.mode:
        previous = modes[mode](
            args.persona_db,
            args.questions_db,
            args.model,
            args.n_personas,
            args.n_questions,
            previous,
        )


if __name__ == "__main__":
    main()
