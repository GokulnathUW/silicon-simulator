"""Read finished OpenAI batches and store persona results."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class BatchLineError:
    """One request that failed inside a finished batch."""

    custom_id: str
    code: str | None
    message: str
    param: str | None
    status_code: int | None


def _text(value: object) -> str | None:
    """Return value when it is a non-empty string."""
    if isinstance(value, str) and value:
        return value
    return None


def _token_count(value: object) -> int:
    """Return a token count, or zero when the provider did not report one."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _usage_counts(item: dict[str, object]) -> tuple[int, int, int, int] | None:
    """Return input tokens, output tokens, cached reads, and cached writes.

    Returns None when the result line does not report usage.
    """
    response = item.get("response")
    if not isinstance(response, dict):
        return None
    body = response.get("body")
    if not isinstance(body, dict):
        return None
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("input_tokens_details")
    if not isinstance(details, dict):
        details = {}

    return (
        _token_count(usage.get("input_tokens")),
        _token_count(usage.get("output_tokens")),
        _token_count(details.get("cached_tokens")),  # cached reads
        _token_count(details.get("cache_write_tokens")),  # cached writes
    )


def _line_error(item: dict[str, object]) -> BatchLineError | None:
    """Return the request error on this result line, or None when the line succeeded."""
    custom_id = str(item["custom_id"])
    raw_error = item.get("error")
    if isinstance(raw_error, dict) and (
        raw_error.get("message") or raw_error.get("code")
    ):
        return BatchLineError(
            custom_id=custom_id,
            code=_text(raw_error.get("code")),
            message=str(
                raw_error.get("message") or raw_error.get("code") or "request failed"
            ),
            param=_text(raw_error.get("param")),
            status_code=None,
        )

    response = item.get("response") or {}
    if not isinstance(response, dict):
        return BatchLineError(custom_id, None, "request failed", None, None)
    status = response.get("status_code")
    if status == 200 or status is None:
        return None

    message = f"request failed with status {status}"
    code = None
    param = None
    body = response.get("body")
    if isinstance(body, dict):
        inner = body.get("error")
        if isinstance(inner, dict):
            message = str(inner.get("message") or message)
            code = _text(inner.get("code"))
            param = _text(inner.get("param"))
    status_code = status if isinstance(status, int) else None
    return BatchLineError(custom_id, code, message, param, status_code)


def _success_row(item: dict[str, object]) -> tuple[str, str, str, str]:
    """Return persona id, campaign id, question id, and response JSON for one successful line."""
    persona_id, campaign_id, question_id = str(item["custom_id"]).split(":")
    response = item["response"]
    if not isinstance(response, dict):
        raise TypeError("batch result response is missing")
    body = response["body"]
    if not isinstance(body, dict):
        raise TypeError("batch result body is missing")

    # The model answer is the output text of the Responses message.
    texts: list[str] = []
    for output in body.get("output") or []:
        if not isinstance(output, dict) or output.get("type") != "message":
            continue
        for content in output.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                texts.append(str(content["text"]))
    response_json = json.dumps(json.loads("".join(texts)))
    return persona_id, campaign_id, question_id, response_json


def parse_batch_output(
    output_text: str,
) -> tuple[
    list[tuple[str, str, str, str]],
    list[BatchLineError],
    dict[str, tuple[int, int, int, int]],
]:
    """Return successful answers, per-request errors, and reported token counts from one batch result file.

    Token counts are input tokens, output tokens, cached reads, and cached writes, keyed by custom id.
    """
    successes: list[tuple[str, str, str, str]] = []
    errors: list[BatchLineError] = []
    usage_by_id: dict[str, tuple[int, int, int, int]] = {}
    for line in output_text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict) or not item.get("custom_id"):
            continue
        # Keep reported usage even when the answer itself cannot be stored.
        usage = _usage_counts(item)
        if usage is not None:
            usage_by_id[str(item["custom_id"])] = usage
        error = _line_error(item)
        if error is not None:
            errors.append(error)
            continue
        try:
            successes.append(_success_row(item))
        except (KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(
                BatchLineError(str(item["custom_id"]), None, str(exc), None, 200)
            )
    return successes, errors, usage_by_id


def parse_batch_result_files(
    output_text: str,
    error_text: str,
) -> tuple[
    dict[str, tuple[str, str, str, str]],
    dict[str, BatchLineError],
    dict[str, tuple[int, int, int, int]],
]:
    """Return successful rows, request errors, and reported token counts from a batch's result files."""
    successes: dict[str, tuple[str, str, str, str]] = {}
    errors: dict[str, BatchLineError] = {}
    usage_by_id: dict[str, tuple[int, int, int, int]] = {}
    for text in (error_text, output_text):
        parsed_successes, parsed_errors, parsed_usage = parse_batch_output(text)
        for error in parsed_errors:
            if error.custom_id not in successes:
                errors[error.custom_id] = error
        for row in parsed_successes:
            custom_id = ":".join(row[:3])
            errors.pop(custom_id, None)
            successes[custom_id] = row
        # The output file overwrites the error file, so one request is counted once.
        usage_by_id.update(parsed_usage)
    return successes, errors, usage_by_id
