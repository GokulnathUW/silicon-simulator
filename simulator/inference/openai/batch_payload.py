"""Build the OpenAI batch input for a simulation."""

import json
from collections.abc import Iterator, Mapping, Sequence

from prompts.system_prompt import SYSTEM_PROMPT
from simulator.result_writer import remove_empty_keys

# OpenAI accepts 50,000 requests and 200 MB in one batch file.
_MAX_REQUESTS_PER_BATCH = 50_000
_MAX_BATCH_BYTES = 200_000_000

# Responses API structured output. One predicted choice and a short reason.
_RESPONSE_TEXT_FORMAT: dict[str, object] = {
    "type": "json_schema",
    "name": "openai_question_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "response": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["response", "reason"],
        "additionalProperties": False,
    },
}


def get_options_text(raw_options: object) -> str:
    """Return the answer options as they are shown to ChatGPT."""
    options = (
        json.loads(raw_options) if isinstance(raw_options, str) else raw_options or []
    )

    option_lines: list[str] = []
    for option in options:
        option = remove_empty_keys(option)
        option_lines.append(f"- {option['label']}")
        for key, value in option.items():
            if key != "label":
                option_lines.append(
                    f"  {key.replace('_', ' ').title()}: {value}"
                )  # demo_text -> Demo Text
    return "\n".join(option_lines)


def build_prompt(
    persona: Mapping[str, object],
    campaign: Mapping[str, object],
    question: Mapping[str, object],
    explicit_cache: bool,
    prompt_cache_key: bool,
) -> dict[str, object]:
    """Return the prompt fields for one persona and question.

    explicit_cache uses cache breakpoints on the shared prompt blocks.
    prompt_cache_key adds the key ``PR_{persona_id}_CMP_{campaign_id}``.
    """
    raw_options = question["options"]
    options_text = get_options_text(raw_options)


    persona_text = f"Persona:\n{persona['persona']}"
    campaign_text = f"Campaign:\n{campaign['description']}"
    question_text = f"Question:\n{question['description']}\nOptions:\n{options_text}"

    if explicit_cache:
        prefix = "1. " if not prompt_cache_key else "2. "
        prompt: dict[str, object] = {
            "prompt_cache_options": {"mode": "explicit"},
            "input": [
                {
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prefix + SYSTEM_PROMPT,
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        },
                        {
                            "type": "input_text",
                            "text": persona_text,
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": campaign_text,
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        },
                        {
                            "type": "input_text",
                            "text": question_text,
                        },
                    ],
                },
            ],
        }
    else:
        prompt = {
            "instructions": f"{SYSTEM_PROMPT}\n{persona_text}",
            "input": f"{campaign_text}\n{question_text}",
        }

    if prompt_cache_key:
        prompt["prompt_cache_key"] = f"PR_{persona['id']}_CMP_{campaign['id']}"
    return prompt


def build_request(
    model_name: str,
    persona: Mapping[str, object],
    campaign: Mapping[str, object],
    question: Mapping[str, object],
    explicit_cache: bool,
    prompt_cache_key: bool,
) -> dict[str, object]:
    """Return one Responses batch request for a persona and question."""
    prompt = build_prompt(persona, campaign, question, explicit_cache, prompt_cache_key)
    return {
        "custom_id": f"{persona['id']}:{question['campaign_id']}:{question['id']}",
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model_name,
            "text": {"format": _RESPONSE_TEXT_FORMAT},
            **prompt,
        },
    }


def iter_batch_payloads(
    model_name: str,
    personas: Sequence[Mapping[str, object]],
    campaigns: Sequence[Mapping[str, object]],
    questions: Sequence[Mapping[str, object]],
    explicit_cache: bool = True,
    prompt_cache_key: bool = True,
) -> Iterator[bytes]:
    """Yield one JSONL batch at a time.

    Each batch stays within OpenAI's request count and file size limits.
    The custom_id on each request is ``persona_id:campaign_id:question_id``.
    Raises ValueError when a question refers to a missing campaign, or when a
    single request is larger than the file limit.
    """
    campaigns_by_id = {campaign["id"]: campaign for campaign in campaigns}
    lines: list[bytes] = []
    current_bytes = 0

    # One request per persona-question pair. Close the batch before the next request would exceed the limit.
    for persona in personas:
        for question in questions:
            campaign = campaigns_by_id.get(question["campaign_id"])
            if campaign is None:
                raise ValueError(
                    f"Campaign {question['campaign_id']} was not provided for question {question['id']}"
                )
            request = build_request(
                model_name,
                persona,
                campaign,
                question,
                explicit_cache,
                prompt_cache_key,
            )
            line = json.dumps(request, ensure_ascii=False).encode()
            line_bytes = len(line)
            if line_bytes > _MAX_BATCH_BYTES:
                raise ValueError(
                    f"A request does not fit in one OpenAI batch ({line_bytes} bytes)"
                )
            added_bytes = line_bytes if not lines else line_bytes + 1
            if lines and (
                len(lines) + 1 > _MAX_REQUESTS_PER_BATCH  #  request count limit
                or current_bytes + added_bytes > _MAX_BATCH_BYTES  #  file size limit
            ):
                yield b"\n".join(lines)
                lines = []
                current_bytes = 0
                added_bytes = line_bytes
            lines.append(line)
            current_bytes += added_bytes

    if lines:
        yield b"\n".join(lines)
