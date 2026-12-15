"""Save and load the request files for in-flight OpenAI batches."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from uuid import uuid4

from config import ROOT

# persona id, campaign id, question id, error message
FailedResult = tuple[str, str, str, str]


def batch_directory(simulation_id: int) -> Path:
    """Return the directory for one simulation's temporary batch files."""
    return ROOT / "data" / "tmp" / "openai_batches" / str(simulation_id)


def save_requests(
    directory: Path, requests: Mapping[str, Mapping[str, object]]
) -> Path:
    """Write full requests to disk and return the new file path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.json"
    temporary = path.with_suffix(".tmp")
    # Replace the real file only after the temporary file is fully written.
    temporary.write_text(json.dumps(requests, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return path


def save_request_lines(directory: Path, lines: Sequence[bytes]) -> Path:
    """Store each request line under its custom id and return the file path."""
    requests: dict[str, Mapping[str, object]] = {}
    for line in lines:
        request = json.loads(line)
        requests[str(request["custom_id"])] = request
    return save_requests(directory, requests)


def load_requests(path: Path) -> dict[str, dict[str, object]]:
    """Return saved requests keyed by custom id, in the order they were stored."""
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("saved batch requests are not an object")
    requests: dict[str, dict[str, object]] = {}
    for custom_id, request in loaded.items():
        if not isinstance(request, dict):
            raise TypeError("saved batch request is not an object")
        requests[str(custom_id)] = request
    return requests


def requests_as_jsonl(path: Path) -> bytes:
    """Return the saved requests as JSONL, in stored order."""
    requests = load_requests(path)
    if not requests:
        return b""
    return b"\n".join(
        json.dumps(request, ensure_ascii=False).encode()
        for request in requests.values()
    )


def failed_result(custom_id: str, error_message: str) -> FailedResult:
    """Return the failed-result row for one custom id."""
    persona_id, campaign_id, question_id = custom_id.split(":")
    return persona_id, campaign_id, question_id, error_message


def failed_results_in_file(path: Path, error_message: str) -> list[FailedResult]:
    """Return a failed-result row for every request saved for this batch."""
    return [
        failed_result(custom_id, error_message) for custom_id in load_requests(path)
    ]
