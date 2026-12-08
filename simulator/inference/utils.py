"""Utility functions for the inference module."""

from collections.abc import Sequence

from config import SIMULATION_DB_PATH
from database.utils import execute_query_async

_UPSERT_PERSONA_RESULTS = """
INSERT INTO simulation_persona_results (
    simulation_id,
    persona_id,
    campaign_id,
    question_id,
    status,
    response_json,
    completed_at
) VALUES (?, ?, ?, ?, 'complete', ?, datetime('now'))
ON CONFLICT (simulation_id, persona_id, campaign_id, question_id) DO UPDATE SET
    status = 'complete',
    response_json = excluded.response_json,
    completed_at = datetime('now')
"""

_UPSERT_FAILED_RESULTS = """
INSERT INTO simulation_persona_results (
    simulation_id,
    persona_id,
    campaign_id,
    question_id,
    status,
    error_message,
    completed_at
) VALUES (?, ?, ?, ?, 'failed', ?, datetime('now'))
ON CONFLICT (simulation_id, persona_id, campaign_id, question_id) DO UPDATE SET
    status = 'failed',
    error_message = excluded.error_message,
    completed_at = datetime('now')
"""


def remove_empty_keys(value: dict[str, object]) -> dict[str, object]:
    """Return a copy of value without empty keys."""
    cleaned: dict[str, object] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            item = remove_empty_keys(item)
        if item is None or item == "" or item == {} or item == []:
            continue
        cleaned[key] = item
    return cleaned


async def persist_persona_results(
    simulation_id: int,
    results: Sequence[tuple[str, str, str, str]],
) -> None:
    """Upsert persona answers for one simulation and mark those rows complete."""
    if not results:
        return
    rows = [
        (simulation_id, persona_id, campaign_id, question_id, response_json)
        for persona_id, campaign_id, question_id, response_json in results
    ]
    await execute_query_async(
        SIMULATION_DB_PATH, _UPSERT_PERSONA_RESULTS, rows, many=True
    )


async def persist_failed_results(
    simulation_id: int,
    results: Sequence[tuple[str, str, str, str]],
) -> None:
    """Upsert persona rows for one simulation and mark those rows failed."""
    if not results:
        return
    rows = [
        (simulation_id, persona_id, campaign_id, question_id, error_message)
        for persona_id, campaign_id, question_id, error_message in results
    ]
    await execute_query_async(
        SIMULATION_DB_PATH, _UPSERT_FAILED_RESULTS, rows, many=True
    )
