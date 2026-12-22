"""Submit OpenAI batches and retry a batch after it stops."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from aiolimiter import AsyncLimiter

from config import setting
from openai import APIConnectionError, APIError, APIStatusError, AsyncClient
from simulator.inference.openai.batch_files import (
    FailedResult,
    batch_directory,
    failed_result,
    failed_results_in_file,
    load_requests,
    requests_as_jsonl,
    save_request_lines,
    save_requests,
)
from simulator.inference.openai.results import BatchLineError, parse_batch_result_files
from simulator.result_writer import persist_persona_results

_BATCH_RETRY_BASE_SECONDS = int(setting("OPENAI_BATCH_RETRY_BASE_SECONDS"))
_MAX_RETRIES = int(setting("OPENAI_MAX_RETRIES"))

# OpenAI allows 2,000 batch submissions per hour.
_MAX_BATCHES_PER_HOUR = int(setting("OPENAI_MAX_BATCHES_PER_HOUR"))
_batch_submit_limiter: AsyncLimiter | None = None
_batch_submit_loop: asyncio.AbstractEventLoop | None = None


def _submit_limiter() -> AsyncLimiter:
    """Return the hourly batch limiter for the running event loop."""
    global _batch_submit_limiter, _batch_submit_loop
    loop = asyncio.get_running_loop()
    if _batch_submit_limiter is None or _batch_submit_loop is not loop:
        _batch_submit_limiter = AsyncLimiter(_MAX_BATCHES_PER_HOUR, 60 * 60)
        _batch_submit_loop = loop
    return _batch_submit_limiter

# HTTP statuses worth retrying. Connection failures have no status code.
_TRANSIENT_STATUSES = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class Metrics:
    """Success and token counts collected while a simulation runs."""

    successes: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_reads: int = 0
    cached_writes: int = 0

    def add(self, other: Metrics) -> None:
        """Add another batch's counts into this total."""
        self.successes += other.successes
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_reads += other.cached_reads
        self.cached_writes += other.cached_writes


@dataclass
class PendingBatch:
    """A submitted batch whose requests are kept on disk until it finishes."""

    batch_id: str
    input_file_id: str
    requests_path: Path
    submit_retries_left: int
    request_retries_left: int


def is_transient_api_error(error: APIError) -> bool:
    """Return whether an OpenAI client error is a connection, timeout, rate limit, or server failure."""
    if isinstance(error, APIConnectionError):
        return True
    status = error.status_code if isinstance(error, APIStatusError) else None
    return status in _TRANSIENT_STATUSES


def _format_error_message(code: str | None, message: str) -> str:
    """Return the error message stored for a failed request."""
    if code:
        return f"{code}: {message}"
    return message


def _retry_delay(retries_left: int) -> float:
    """Return how long to wait before a retry, growing as attempts are used."""
    return _BATCH_RETRY_BASE_SECONDS * (2 ** (_MAX_RETRIES - retries_left))


async def _fail_batch_file(path: Path, error_message: str) -> list[FailedResult]:
    """Store every saved request as failed and delete the file."""
    failed = await asyncio.to_thread(failed_results_in_file, path, error_message)
    path.unlink(missing_ok=True)
    return failed


def _batch_errors(batch: object) -> list[object]:
    """Return the error objects attached to a batch."""
    return list(getattr(getattr(batch, "errors", None), "data", None) or [])


def _batch_error_message(batch: object, errors: Sequence[object]) -> str:
    """Return the message stored when a whole batch fails."""
    messages = [
        str(error.message) for error in errors if getattr(error, "message", None)
    ]
    message = (
        "; ".join(messages)
        if messages
        else f"batch {getattr(batch, 'status', 'failed')}"
    )
    code = getattr(errors[0], "code", None) if errors else None
    return _format_error_message(code if isinstance(code, str) else None, message)


def _line_error_message(line_errors: Sequence[object], fallback: str) -> str:
    """Return the message stored for one permanent validation line."""
    messages = [
        str(getattr(error, "message", None) or fallback) for error in line_errors
    ]
    code = getattr(line_errors[0], "code", None)
    return _format_error_message(
        code if isinstance(code, str) else None, "; ".join(messages)
    )


def _line_is_transient(line_errors: Sequence[object]) -> bool:
    """Return whether every error on a validation line has a transient status."""
    for error in line_errors:
        status = getattr(error, "status_code", None)
        if not isinstance(status, int) or status not in _TRANSIENT_STATUSES:
            return False
    return True


async def upload_batch_file(client: AsyncClient, payload: bytes) -> str:
    """Upload one batch file and return its id."""
    uploaded = await client.files.create(
        file=("batch.jsonl", payload),
        purpose="batch",
    )
    return uploaded.id


async def create_batch(client: AsyncClient, input_file_id: str) -> str:
    """Create a batch for an uploaded file and return its id."""
    # Wait until this submission fits in the hourly batch limit.
    async with _submit_limiter():
        batch = await client.batches.create(
            input_file_id=input_file_id,
            endpoint="/v1/responses",
            completion_window="24h",
        )
    return batch.id


async def submit_saved_batch(
    client: AsyncClient,
    requests_path: Path,
    submit_retries_left: int,
    request_retries_left: int,
    input_file_id: str | None = None,
) -> tuple[list[PendingBatch], list[FailedResult]]:
    """Upload a saved batch file and create its batch.

    A transient upload or create error is tried again while submit retries remain.
    input_file_id is reused when the same uploaded file is submitted again.
    """
    file_id = input_file_id
    while True:
        try:
            if file_id is None:
                payload = await asyncio.to_thread(requests_as_jsonl, requests_path)
                if not payload:
                    requests_path.unlink(missing_ok=True)
                    return [], []
                file_id = await upload_batch_file(client, payload)
            batch_id = await create_batch(client, file_id)
        except APIError as error:
            if submit_retries_left <= 0 or not is_transient_api_error(error):
                message = _format_error_message(error.code, error.message)
                return [], await _fail_batch_file(requests_path, message)
            submit_retries_left -= 1
            continue
        return [
            PendingBatch(
                batch_id,
                file_id,
                requests_path,
                submit_retries_left,
                request_retries_left,
            )
        ], []


async def save_and_submit_batch(
    client: AsyncClient,
    simulation_id: int,
    lines: list[bytes],
    submit_retries_left: int,
    request_retries_left: int,
) -> tuple[list[PendingBatch], list[FailedResult]]:
    """Save request lines to disk, then submit that file."""
    if not lines:
        return [], []
    requests_path = await asyncio.to_thread(
        save_request_lines, batch_directory(simulation_id), lines
    )
    return await submit_saved_batch(
        client,
        requests_path,
        submit_retries_left,
        request_retries_left,
    )


async def download_result_file(client: AsyncClient, file_id: str | None) -> str:
    """Return one batch result file, or an empty string when the batch has none."""
    if not file_id:
        return ""
    content = await client.files.content(file_id)
    return content.text


async def _save_successful_results(
    client: AsyncClient,
    simulation_id: int,
    batch: object,
) -> tuple[dict[str, tuple[str, str, str, str]], dict[str, BatchLineError], Metrics]:
    """Store the successful answers from a finished batch and return the parsed files."""
    output_text = await download_result_file(
        client, getattr(batch, "output_file_id", None)
    )
    error_text = await download_result_file(
        client, getattr(batch, "error_file_id", None)
    )
    successes, errors, usage_by_id = parse_batch_result_files(output_text, error_text)
    await persist_persona_results(simulation_id, list(successes.values()))
    # Include every request that reported usage, including ones that will be retried.
    metrics = Metrics(successes=len(successes))
    for (
        input_tokens,
        output_tokens,
        cached_reads,
        cached_writes,
    ) in usage_by_id.values():
        metrics.input_tokens += input_tokens
        metrics.output_tokens += output_tokens
        metrics.cached_reads += cached_reads
        metrics.cached_writes += cached_writes
    return successes, errors, metrics


async def _submit_leftover_requests(
    client: AsyncClient,
    pending: PendingBatch,
    retry_requests: Mapping[str, Mapping[str, object]],
) -> tuple[list[PendingBatch], list[FailedResult]]:
    """Submit requests that still need a run, then delete the old request file."""
    if not retry_requests:
        pending.requests_path.unlink(missing_ok=True)
        return [], []
    await asyncio.sleep(_retry_delay(pending.request_retries_left))
    new_path = await asyncio.to_thread(
        save_requests, pending.requests_path.parent, retry_requests
    )
    opened, failed = await submit_saved_batch(
        client,
        new_path,
        _MAX_RETRIES,
        pending.request_retries_left - 1,
    )
    pending.requests_path.unlink(missing_ok=True)
    return opened, failed


async def retry_validation_failure(
    client: AsyncClient,
    pending: PendingBatch,
    batch: object,
) -> tuple[list[PendingBatch], list[FailedResult]]:
    """Resubmit a batch that failed validation, and store requests that cannot be fixed by retrying."""
    errors = _batch_errors(batch)
    message = _batch_error_message(batch, errors)
    if pending.submit_retries_left <= 0:
        return [], await _fail_batch_file(pending.requests_path, message)

    # Errors that name a request line are about that request. Other requests can be sent again.
    cites_lines = bool(errors) and all(
        getattr(error, "line", None) is not None for error in errors
    )
    if not cites_lines:
        await asyncio.sleep(_retry_delay(pending.submit_retries_left))
        return await submit_saved_batch(
            client,
            pending.requests_path,
            pending.submit_retries_left - 1,
            pending.request_retries_left,
            pending.input_file_id,
        )

    by_line: dict[int, list[object]] = {}
    for error in errors:
        by_line.setdefault(int(error.line), []).append(error)

    # Stored order matches the JSONL line numbers from the uploaded file.
    requests = await asyncio.to_thread(load_requests, pending.requests_path)
    retry_requests: dict[str, dict[str, object]] = {}
    failed: list[FailedResult] = []
    for index, (custom_id, request) in enumerate(requests.items(), start=1):
        line_errors = by_line.get(index)
        if line_errors is None or _line_is_transient(line_errors):
            retry_requests[custom_id] = request
            continue
        failed.append(
            failed_result(custom_id, _line_error_message(line_errors, message))
        )

    opened: list[PendingBatch] = []
    more_failed: list[FailedResult] = []
    if retry_requests:
        new_path = await asyncio.to_thread(
            save_requests, pending.requests_path.parent, retry_requests
        )
        opened, more_failed = await submit_saved_batch(
            client,
            new_path,
            pending.submit_retries_left - 1,
            pending.request_retries_left,
        )
    pending.requests_path.unlink(missing_ok=True)
    return opened, failed + more_failed


async def resubmit_expired_batch(
    client: AsyncClient,
    simulation_id: int,
    pending: PendingBatch,
    batch: object,
) -> tuple[list[PendingBatch], list[FailedResult], Metrics]:
    """Store successes from an expired batch and submit the requests that did not finish."""
    successes, errors, metrics = await _save_successful_results(
        client, simulation_id, batch
    )
    requests = await asyncio.to_thread(load_requests, pending.requests_path)
    retry_requests: dict[str, dict[str, object]] = {}
    failed: list[FailedResult] = []
    for custom_id, request in requests.items():
        if custom_id in successes:
            continue
        error = errors.get(custom_id)
        status = None if error is None else error.status_code
        # A real client error will fail again. Anything unfinished can be sent again.
        if (
            error is not None
            and status is not None
            and status not in _TRANSIENT_STATUSES
        ):
            failed.append(
                failed_result(
                    custom_id, _format_error_message(error.code, error.message)
                )
            )
            continue
        if pending.request_retries_left <= 0:
            message = (
                _format_error_message(error.code, error.message)
                if error is not None
                else "missing from batch output"
            )
            failed.append(failed_result(custom_id, message))
            continue
        retry_requests[custom_id] = request

    opened, more_failed = await _submit_leftover_requests(
        client, pending, retry_requests
    )
    return opened, failed + more_failed, metrics


async def save_completed_batch(
    client: AsyncClient,
    simulation_id: int,
    pending: PendingBatch,
    batch: object,
) -> tuple[list[PendingBatch], list[FailedResult], Metrics]:
    """Store successes from a completed batch and resubmit requests that failed with a transient status."""
    successes, errors, metrics = await _save_successful_results(
        client, simulation_id, batch
    )
    requests = await asyncio.to_thread(load_requests, pending.requests_path)
    retry_requests: dict[str, dict[str, object]] = {}
    failed: list[FailedResult] = []
    for custom_id, request in requests.items():
        if custom_id in successes:
            continue
        error = errors.get(custom_id)
        if (
            error is not None
            and error.status_code in _TRANSIENT_STATUSES
            and pending.request_retries_left > 0
        ):
            retry_requests[custom_id] = request
            continue
        if error is None:
            message = "missing from batch output"
        else:
            message = _format_error_message(error.code, error.message)
        failed.append(failed_result(custom_id, message))

    opened, more_failed = await _submit_leftover_requests(
        client, pending, retry_requests
    )
    return opened, failed + more_failed, metrics


async def handle_stopped_batch(
    client: AsyncClient,
    simulation_id: int,
    pending: PendingBatch,
    batch: object,
) -> tuple[list[PendingBatch], list[FailedResult], Metrics]:
    """Finish a batch that is no longer running."""
    status = getattr(batch, "status", None)
    if status == "completed":
        return await save_completed_batch(client, simulation_id, pending, batch)
    if status == "expired":
        return await resubmit_expired_batch(client, simulation_id, pending, batch)
    if status == "failed":
        opened, failed = await retry_validation_failure(client, pending, batch)
        return opened, failed, Metrics()
    message = "batch cancelled" if status == "cancelled" else f"batch {status}"
    return [], await _fail_batch_file(pending.requests_path, message), Metrics()
