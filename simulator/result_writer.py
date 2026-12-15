"""Utility functions for the inference module."""

import json
from collections.abc import Sequence

from config import SIMULATION_DB_PATH
from database.utils import execute_query, execute_query_async, fetch_all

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


# Yes contributes its full weight. No contributes none. A noul probability contributes that share.
_NOUL_RATIOS = """
SELECT
    r.campaign_id,
    r.question_id,
    SUM(
        CASE
            WHEN LOWER(TRIM(json_extract(r.response_json, '$.response'))) IN ('yes', 'true') THEN 1.0
            WHEN LOWER(TRIM(json_extract(r.response_json, '$.response'))) IN ('no', 'false') THEN 0.0
            WHEN json_type(r.response_json, '$.response.noul') IN ('integer', 'real')
                THEN json_extract(r.response_json, '$.response.noul')
        END
    ) * 1.0 / NULLIF(
        SUM(
            CASE
                WHEN LOWER(TRIM(json_extract(r.response_json, '$.response'))) IN ('yes', 'true') THEN 0.0
                WHEN LOWER(TRIM(json_extract(r.response_json, '$.response'))) IN ('no', 'false') THEN 1.0
                WHEN json_type(r.response_json, '$.response.noul') IN ('integer', 'real')
                    THEN 1.0 - json_extract(r.response_json, '$.response.noul')
            END
        ),
        0
    ) AS yes_to_no
FROM simulation_persona_results AS r
JOIN questions AS q ON q.id = r.question_id
WHERE r.simulation_id = ?
  AND r.status = 'complete'
  AND LOWER(TRIM(q.type)) = 'noul'
GROUP BY r.campaign_id, r.question_id
"""

# A probability distribution is the sum of level times probability. Otherwise use the reported score.
_SCORE_AVERAGES = """
SELECT campaign_id, question_id, AVG(score_value) AS average_score
FROM (
    SELECT
        r.campaign_id,
        r.question_id,
        CASE
            WHEN json_type(r.response_json, '$.response.probabilities') = 'object' THEN (
                SELECT SUM(CAST(prob.key AS REAL) * CAST(prob.value AS REAL))
                FROM json_each(r.response_json, '$.response.probabilities') AS prob
            )
            WHEN json_type(r.response_json, '$.response.score') IN ('integer', 'real') THEN
                json_extract(r.response_json, '$.response.score')
            WHEN json_type(r.response_json, '$.response') IN ('integer', 'real') THEN
                json_extract(r.response_json, '$.response')
            WHEN json_type(r.response_json, '$.response') = 'text'
                AND TRIM(json_extract(r.response_json, '$.response')) GLOB '[0-9]*'
                AND TRIM(json_extract(r.response_json, '$.response')) NOT GLOB '*[^0-9.]*'
                AND TRIM(json_extract(r.response_json, '$.response')) NOT GLOB '*.*.*'
            THEN CAST(TRIM(json_extract(r.response_json, '$.response')) AS REAL)
            ELSE (
                SELECT CAST(option.key AS INTEGER) + 1
                FROM json_each(q.options) AS option
                WHERE json_extract(option.value, '$.label') = json_extract(r.response_json, '$.response')
                   OR json_extract(option.value, '$.what') = json_extract(r.response_json, '$.response')
                LIMIT 1
            )
        END AS score_value
    FROM simulation_persona_results AS r
    JOIN questions AS q ON q.id = r.question_id
    WHERE r.simulation_id = ?
      AND r.status = 'complete'
      AND LOWER(TRIM(q.type)) = 'score'
)
WHERE score_value IS NOT NULL
GROUP BY campaign_id, question_id
"""

_CHOICE_COUNTS = """
SELECT
    r.campaign_id,
    r.question_id,
    CASE
        WHEN json_type(r.response_json, '$.response') = 'text'
            THEN json_extract(r.response_json, '$.response')
        ELSE json_extract(r.response_json, '$.response.choice')
    END AS label,
    COUNT(*) AS responses
FROM simulation_persona_results AS r
JOIN questions AS q ON q.id = r.question_id
WHERE r.simulation_id = ?
  AND r.status = 'complete'
  AND LOWER(TRIM(q.type)) = 'choice'
GROUP BY r.campaign_id, r.question_id, label
"""

_UPSERT_COMPLETE_RESULT = """
INSERT INTO simulation_complete_results (
    simulation_id,
    campaign_id,
    question_id,
    status,
    response_json,
    completed_at
) VALUES (?, ?, ?, 'complete', ?, datetime('now'))
ON CONFLICT (simulation_id, campaign_id, question_id) DO UPDATE SET
    status = 'complete',
    response_json = excluded.response_json,
    completed_at = datetime('now')
"""


def aggregate_final_results(simulation_id: int) -> None:
    """Write each question's aggregate into simulation_complete_results."""
    # simulation_id, campaign_id, question_id, response_json
    rows: list[tuple[int, int, int, str]] = []

    # Noul is stored as the yes-to-no ratio. The GET route reads it with float().
    for campaign_id, question_id, yes_to_no in fetch_all(
        SIMULATION_DB_PATH, _NOUL_RATIOS, (simulation_id,)
    ):
        if yes_to_no is None:
            continue
        rows.append(
            (
                simulation_id,
                int(campaign_id),
                int(question_id),
                json.dumps(float(yes_to_no)),
            )
        )

    # Score is stored as the average weighted score. The GET route reads it with float().
    for campaign_id, question_id, average_score in fetch_all(
        SIMULATION_DB_PATH, _SCORE_AVERAGES, (simulation_id,)
    ):
        rows.append(
            (
                simulation_id,
                int(campaign_id),
                int(question_id),
                json.dumps(float(average_score)),
            )
        )

    # Choice is stored as label counts. The GET route looks up each option label.
    counts: dict[tuple[int, int], dict[str, int]] = {}
    for campaign_id, question_id, label, responses in fetch_all(
        SIMULATION_DB_PATH, _CHOICE_COUNTS, (simulation_id,)
    ):
        if label is None:
            continue
        key = (int(campaign_id), int(question_id))
        counts.setdefault(key, {})[str(label)] = int(responses)
    for (campaign_id, question_id), histogram in counts.items():
        rows.append((simulation_id, campaign_id, question_id, json.dumps(histogram)))

    if not rows:
        return
    execute_query(SIMULATION_DB_PATH, _UPSERT_COMPLETE_RESULT, rows, many=True)
