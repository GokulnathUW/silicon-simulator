"""Prepare the inputs for a TypeSafe simulation."""

import json
from collections.abc import Mapping, Sequence

from prompts.system_prompt import SYSTEM_PROMPT
from simulator.inference.utils import remove_empty_keys


def prepare_state(
    persona: Mapping[str, object],
    campaign: Mapping[str, object],
) -> dict[str, str]:
    """Return one persona's state for one campaign."""
    # TODO: Add retrieval to enrich persona
    return {
        "persona": str(persona["persona"]),
        "campaign": str(campaign["description"]),
    }


def prepare_questions(
    questions: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """Return TypeSafe questions for one campaign, keyed by question id.

    Raises ValueError when a question type is not noul, choice, or score.
    """
    prepared: dict[str, dict[str, object]] = {}
    for question in questions:
        raw_options = question["options"]
        parsed = (
            json.loads(raw_options) if isinstance(raw_options, str) else raw_options
        )
        options = parsed or []

        question_type = str(question["type"]).lower()
        item: dict[str, object] = {
            "type": question_type,
            "instructions": f"{SYSTEM_PROMPT}\n{question['description']}",
        }

        # Options are stored as label, not_for, and examples. TypeSafe wants
        # true/false criteria, a label map, or an ordered rubric.
        if question_type == "noul":
            criteria: dict[str, object] = {}
            for index, option in enumerate(options):
                option = remove_empty_keys(option)
                label = str(option.get("label", "")).strip().lower()
                if label in {"yes", "true"}:
                    key = "true"
                elif label in {"no", "false"}:
                    key = "false"
                else:
                    key = "true" if index == 0 else "false"
                description = remove_empty_keys(
                    {name: value for name, value in option.items() if name != "label"}
                )
                if description:
                    criteria[key] = description
                elif "label" in option:
                    criteria[key] = option["label"]
            if criteria:
                item["criteria"] = criteria
        elif question_type == "choice":
            criteria = {}
            for option in options:
                option = remove_empty_keys(option)
                description = remove_empty_keys(
                    {name: value for name, value in option.items() if name != "label"}
                )
                criteria[str(option["label"])] = description or None
            item["criteria"] = criteria
        elif question_type == "score":
            levels: list[object] = []
            for option in options:
                level = remove_empty_keys(dict(option))
                if level:
                    levels.append(level)
            item["criteria"] = levels
        else:
            raise ValueError(
                f"Question {question['id']} has unsupported type {question['type']}"
            )

        prepared[str(question["id"])] = item
    return prepared
