"""Read a finished TypeSafe response."""

import json

from typesafe_sdk import SystemOneResponse


def parse_response(
    persona_id: object,
    campaign_id: object,
    response: SystemOneResponse,
) -> list[tuple[str, str, str, str]]:
    """Return persona id, campaign id, question id, and answer JSON for each answer.

    Question ids are the names used when the request was submitted.
    """
    return [
        (
            str(persona_id),
            str(campaign_id),
            question_id,
            json.dumps({"response": answer.model_dump(exclude={"type"}, mode="json")}),
        )
        for question_id, answer in response.answers.items()
    ]
