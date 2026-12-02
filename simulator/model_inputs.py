"""Prepare the inputs for a simulation."""

import sqlite3
from pathlib import Path

import pandas as pd

from prompts.system_prompt import SYSTEM_PROMPT


def create_state(
    persona: str, campaign: str, campaign_id: str | None = None
) -> dict[str, str]:
    """Return one persona's state for one campaign."""
    # TODO: Add retrieval to enrich persona
    state = {"persona": persona, "campaign": campaign}
    if campaign_id is not None:
        state["campaign_id"] = campaign_id
    return state


def _remove_empty_keys(value: dict[str, object]) -> dict[str, object]:
    """Return a copy of value without empty keys."""
    cleaned: dict[str, object] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            item = _remove_empty_keys(item)
        if item is None or item == "" or item == {} or item == []:
            continue
        cleaned[key] = item
    return cleaned


def create_instructions(
    campaign_id: int,
    questions: list[dict[str, object]],
) -> list[dict[str, object]]:
    prepared: list[dict[str, object]] = []
    for question in questions:
        prepared.append(
            _remove_empty_keys(
                {
                    "id": question["id"],
                    "question_name": question["question_name"],
                    "question_type": question["question_type"],
                    "question_column_name": f"camp_{campaign_id}_ques{question['id']}",  # simulation result table uses this as column name
                    "instructions": {
                        "system_prompt": SYSTEM_PROMPT,
                        "question": question["instructions"],
                        "focus": question.get("focus"),
                        "inspect": "`campaign`",
                    },
                    "criteria": question["criteria"],
                }
            )
        )
    return prepared
