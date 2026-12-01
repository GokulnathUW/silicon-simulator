"""Ask the model how a persona would answer campaign questions."""

import json
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from openai import OpenAI
from pydantic import BaseModel
from typesafe_sdk import (
    Choice,
    Noul,
    NoulCriteria,
    Score,
    SystemOneResponse,
    TypeSafeClient,
    TypeSafeRateLimitError,
)

from config import load_env
from prompts.system_prompt import SYSTEM_PROMPT

_typesafe_client: TypeSafeClient | None = None
_openai_client: OpenAI | None = None

# Responses API structured output. One object per question.
_RESPONSE_TEXT_FORMAT: dict[str, object] = {
    "type": "json_schema",
    "name": "openai_question_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "choice": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["choice", "reason"],
        "additionalProperties": False,
    },
}

# How many Jev calls may run at once. This is not Jev's per-minute rate limit.
_JEV_WORKERS = 4
# Used when a rate limit does not say how long to wait.
_JEV_BACKOFF_SECONDS = 0.5
_JEV_BACKOFF_MAX_SECONDS = 8

_FINISHED_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}
_BATCH_POLL_SECONDS = 5
_BATCH_WORKERS = 4
_MAX_REQUESTS_PER_BATCH = 50_000
_MAX_BATCH_BYTES = 200_000_000


class OpenAIQuestionResponse(BaseModel):
    """One question's structured answer."""

    choice: str
    reason: str


class _Usage(BaseModel):
    """Token totals reported by the batch objects for one run."""

    input_tokens: int | None = None
    output_tokens: int | None = None


class _ChatgptResponse(BaseModel):
    """ChatGPT answers for one persona and campaign."""

    model: str
    usage: _Usage
    answers: dict[str, OpenAIQuestionResponse]
    elapsed: float
    cached_reads: list[int | None]
    cached_writes: list[int | None]


_FinishedBatch = tuple[
    int,
    int,
    str | None,
    dict[str, tuple[OpenAIQuestionResponse, dict[str, Any]]],
]


def get_typesafe_client() -> TypeSafeClient:
    """Return the shared client, creating it the first time it is needed."""
    global _typesafe_client
    if _typesafe_client is None:
        load_env()
        _typesafe_client = TypeSafeClient()
    return _typesafe_client


def get_openai_client() -> OpenAI:
    """Return the shared OpenAI client, creating it the first time it is needed."""
    global _openai_client
    if _openai_client is None:
        load_env()
        _openai_client = OpenAI()
    return _openai_client


def _get_options(criteria: object) -> str:
    """Return the answer options as they are shown to ChatGPT."""
    if isinstance(criteria, dict):
        return "\n".join(f"{key}: {value}" for key, value in criteria.items())
    if isinstance(criteria, list):
        return "\n".join(str(option) for option in criteria)
    return "" if criteria is None else str(criteria)


def _build_openai_prompt(
    persona: str, campaign: str, item: dict[str, object]
) -> tuple[str, str]:
    """Return the system and user text for one ChatGPT question."""
    options = _get_options(item.get("criteria"))
    question = item["instructions"]["question"]
    system = f"{SYSTEM_PROMPT}\nPersona: {persona}"
    user = f"Campaign: {campaign}\nQuestion: {question}\nOptions: {options}"
    return system, user


def run_inference(
    model_name: str,
    instructions: list[dict[str, object]],
    state: dict[str, str],
) -> SystemOneResponse | _ChatgptResponse:
    """Return the model's answers for one persona and campaign."""
    if model_name.startswith("jev"):
        return run_jev_inference(model_name, instructions, state)
    if model_name.startswith("gpt"):
        return run_chatgpt_inference(model_name, [(instructions, state)])[0]
    raise ValueError(f"Unsupported model: {model_name}")


def run_jev_inference(
    model_name: str,
    instructions: list[dict[str, object]],
    state: dict[str, str],
) -> SystemOneResponse:
    """Return Jev's answers for one persona and campaign."""

    # Each instruction becomes the matching typesafe question.
    questions: dict[str, Noul | Choice | Score] = {}
    for item in instructions:
        question_type = str(item["question_type"]).lower()
        # Copy so a later persona still sees the original system prompt.
        prompt = dict(item["instructions"])
        system_prompt = prompt.pop("system_prompt")
        question = prompt["question"]
        prompt["question"] = f"{system_prompt}\n{question}"
        criteria = item["criteria"]

        if question_type == "noul":
            question = Noul(
                instructions=prompt,
                criteria=NoulCriteria(true=criteria["true"], false=criteria["false"]),
            )

        elif question_type == "choice":
            question = Choice(instructions=prompt, criteria=criteria)

        else:
            question = Score(instructions=prompt, criteria=criteria)
        questions[str(item["question_name"])] = question

    return get_typesafe_client().system_one(
        state=state, questions=questions, model=model_name
    )


def run_jev_calls(calls: Iterable[Callable[[], Any]]) -> list[Any]:
    """Run each call on the Jev worker pool and return the results in call order.

    Later calls stay unread while the queue is full. A rate limit pauses every
    worker until Jev's retry time. When that time is missing, the wait starts
    at half a second and doubles up to eight seconds, then that call runs
    again. The earliest call's exception is raised after the other calls finish.
    """
    pending = iter(calls)
    try:
        try:
            first = next(pending)
        except StopIteration:
            return []

        # The queue holds waiting calls. Workers are the only concurrency cap.
        jobs: queue.Queue[tuple[int, Callable[[], Any]] | None] = queue.Queue(
            maxsize=_JEV_WORKERS
        )
        results: dict[int, Any] = {}
        errors: list[tuple[int, Exception]] = []
        result_lock = threading.Lock()
        pause_until = 0.0
        pause_lock = threading.Lock()
        backoff_seconds = _JEV_BACKOFF_SECONDS
        count = 0

        def wait_for_rate_limit() -> None:
            while True:
                with pause_lock:
                    delay = pause_until - time.monotonic()
                if delay <= 0:
                    return
                time.sleep(delay)

        def worker() -> None:
            nonlocal pause_until, backoff_seconds
            while True:
                job = jobs.get()
                if job is None:
                    return
                index, call = job
                while True:
                    wait_for_rate_limit()
                    try:
                        value = call()
                    except TypeSafeRateLimitError as exc:
                        # Hold every worker. Use Jev's retry time, or double the wait.
                        with pause_lock:
                            if exc.retry_after_ms is None:
                                delay = backoff_seconds
                                backoff_seconds = min(
                                    backoff_seconds * 2, _JEV_BACKOFF_MAX_SECONDS
                                )
                            else:
                                delay = exc.retry_after_ms / 1000
                            pause_until = max(pause_until, time.monotonic() + delay)
                    except Exception as exc:  # noqa: BLE001
                        # Keep this worker available for the calls still in the queue.
                        with result_lock:
                            errors.append((index, exc))
                        break
                    else:
                        with result_lock:
                            results[index] = value
                        with pause_lock:
                            backoff_seconds = _JEV_BACKOFF_SECONDS
                        break

        with ThreadPoolExecutor(max_workers=_JEV_WORKERS) as pool:
            futures = [pool.submit(worker) for _ in range(_JEV_WORKERS)]
            try:
                jobs.put((0, first))
                count = 1
                for call in pending:
                    jobs.put((count, call))
                    count += 1
            finally:
                for _ in range(_JEV_WORKERS):
                    jobs.put(None)
            for future in futures:
                future.result()

        if errors:
            raise min(errors, key=lambda item: item[0])[1]
        return [results[index] for index in range(count)]
    finally:
        close = getattr(pending, "close", None)
        if callable(close):
            close()


def _empty_chatgpt_response(model_name: str) -> _ChatgptResponse:
    """Return a ChatGPT response with no answers."""
    return _ChatgptResponse(
        model=model_name,
        usage=_Usage(),
        answers={},
        elapsed=0.0,
        cached_reads=[],
        cached_writes=[],
    )


def _output_text_from_response_body(body: dict[str, Any], custom_id: str) -> str:
    """Return the model's output text string from one Responses API body."""
    texts: list[str] = []
    for output in body.get("output") or []:
        if output.get("type") != "message":
            continue
        for content in output.get("content") or []:
            if content.get("type") == "output_text" and isinstance(
                content.get("text"), str
            ):
                texts.append(content["text"])

    if not texts:
        raise TypeError(f"OpenAI batch request {custom_id} returned no text")
    return "".join(texts)


def _batch_failure(client: OpenAI, batch: Any) -> str:
    """Return the status and error text for a batch that did not succeed."""
    parts = [str(batch.status)]
    errors = getattr(batch, "errors", None)
    error_rows = getattr(errors, "data", None) or []
    parts.extend(error.message or error.code or "" for error in error_rows)
    error_file_id = getattr(batch, "error_file_id", None)
    if error_file_id:
        parts.append(client.files.content(error_file_id).text)
    return " ".join(part for part in parts if part)


def _batch_token_counts(batch: Any) -> tuple[int | None, int | None]:
    """Return the input and output token totals on a batch object."""
    usage = getattr(batch, "usage", None)
    if usage is None:
        return None, None
    if isinstance(usage, dict):
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
    else:
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
    return input_tokens, output_tokens


def _build_response_request(
    model_name: str,
    job_index: int,
    question_index: int,
    state: dict[str, str],
    item: dict[str, object],
    explicit_cache: bool,
    prompt_cache_key: str | None,
) -> dict[str, object]:
    """Return a Responses API request for one question."""
    persona = state["persona"]
    campaign = state["campaign"]
    body: dict[str, object] = {
        "model": model_name,
        "text": {"format": _RESPONSE_TEXT_FORMAT},
    }
    # Explicit mode needs breakpoints on input blocks. instructions cannot hold one.
    if explicit_cache:
        options = _get_options(item.get("criteria"))
        question = item["instructions"]["question"]
        body["prompt_cache_options"] = {"mode": "explicit"}
        body["input"] = [
            {
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": SYSTEM_PROMPT,
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    },
                    {
                        "type": "input_text",
                        "text": f"Persona: {persona}",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Campaign: {campaign}",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    },
                    {
                        "type": "input_text",
                        "text": f"Question: {question}\nOptions: {options}",
                    },
                ],
            },
        ]
    else:
        system, user = _build_openai_prompt(persona, campaign, item)
        body["instructions"] = system
        body["input"] = user
    if prompt_cache_key is not None:
        body["prompt_cache_key"] = prompt_cache_key
    return {
        "custom_id": f"{job_index}:{question_index}",
        "method": "POST",
        "url": "/v1/responses",
        "body": body,
    }


def _batch_payload(lines: list[bytes]) -> bytes:
    """Return the JSONL body for the lines in one batch."""
    return b"\n".join(lines)


# job index, instructions, state, and the prompt-cache key for that job.
_GroupJob = tuple[int, list[dict[str, object]], dict[str, str], str | None]


def _iter_job_groups(
    jobs: list[tuple[list[dict[str, object]], dict[str, str]]],
    prompt_cache_keys: list[str | None] | None,
    group_ids: list[object] | None,
) -> Iterator[list[_GroupJob]]:
    """Yield each group of jobs. A group stays inside one batch."""
    if group_ids is None:
        grouped_indexes = [[index] for index in range(len(jobs))]
    else:
        # Jobs that share a group id stay together, in the order their jobs appear.
        grouped: dict[object, list[int]] = {}
        order: list[object] = []
        for index, group_id in enumerate(group_ids):
            if group_id not in grouped:
                grouped[group_id] = []
                order.append(group_id)
            grouped[group_id].append(index)
        grouped_indexes = [grouped[group_id] for group_id in order]

    for indexes in grouped_indexes:
        group: list[_GroupJob] = []
        for job_index in indexes:
            instructions, state = jobs[job_index]
            prompt_cache_key = (
                None if prompt_cache_keys is None else prompt_cache_keys[job_index]
            )
            group.append((job_index, instructions, state, prompt_cache_key))
        yield group


def _iter_batch_payloads(
    model_name: str,
    groups: Iterator[list[_GroupJob]],
    explicit_cache: bool,
) -> Iterator[bytes]:
    """Yield each closed batch payload. Only the open batch is retained."""
    # Encode one group at a time. A group from the next page can fill this batch.
    current_lines: list[bytes] = []
    current_bytes = 0
    for group in groups:
        lines: list[bytes] = []
        for job_index, instructions, state, prompt_cache_key in group:
            for question_index, item in enumerate(instructions):
                request = _build_response_request(
                    model_name,
                    job_index,
                    question_index,
                    state,
                    item,
                    explicit_cache,
                    prompt_cache_key,
                )
                lines.append(json.dumps(request).encode())
        if not lines:
            continue
        group_bytes = sum(len(line) for line in lines) + len(lines) - 1
        if len(lines) > _MAX_REQUESTS_PER_BATCH or group_bytes > _MAX_BATCH_BYTES:
            raise ValueError(
                "A request group does not fit in one OpenAI batch "
                f"({len(lines)} requests, {group_bytes} bytes)"
            )
        if current_lines and (
            len(current_lines) + len(lines) > _MAX_REQUESTS_PER_BATCH
            or current_bytes + group_bytes + 1 > _MAX_BATCH_BYTES
        ):
            payload = _batch_payload(current_lines)
            current_lines = []
            current_bytes = 0
            yield payload
            del payload
        if current_lines:
            current_bytes += 1
        current_lines.extend(lines)
        current_bytes += group_bytes
    if current_lines:
        payload = _batch_payload(current_lines)
        current_lines = []
        yield payload
        del payload


def _cancel_running_batches(client: OpenAI, batches: list[Any]) -> None:
    """Cancel batches that are still running."""
    for batch in batches:
        if batch.status in _FINISHED_BATCH_STATUSES:
            continue
        client.batches.cancel(batch.id)


def _read_finished_batch(client: OpenAI, batch: Any) -> _FinishedBatch:
    """Read one finished batch and return its tokens, model, and answers."""
    batch_input, batch_output = _batch_token_counts(batch)
    if batch.status != "completed" or not batch.output_file_id or batch.error_file_id:
        raise RuntimeError(
            f"OpenAI batch {batch.id} failed: {_batch_failure(client, batch)}"
        )

    # Result lines are not in request order.
    parsed: dict[str, tuple[OpenAIQuestionResponse, dict[str, Any]]] = {}
    model: str | None = None
    for line in client.files.content(batch.output_file_id).text.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        custom_id = str(item["custom_id"])

        if item.get("error"):
            raise RuntimeError(
                f"OpenAI batch request {custom_id} failed: {item['error']}"
            )

        response = item.get("response") or {}
        if response.get("status_code") != 200:
            raise RuntimeError(
                f"OpenAI batch request {custom_id} failed: {response.get('body')}"
            )

        body = response["body"]
        model = body.get("model") or model
        content = _output_text_from_response_body(body, custom_id)
        parsed[custom_id] = (
            OpenAIQuestionResponse.model_validate_json(content),
            body.get("usage") or {},
        )
    return batch_input or 0, batch_output or 0, model, parsed


def _run_chatgpt_groups(
    model_name: str,
    groups: Iterator[list[_GroupJob]],
    explicit_cache: bool = False,
    on_batch: Callable[[dict[str, tuple[OpenAIQuestionResponse, dict[str, Any]]]], None]
    | None = None,
) -> tuple[
    dict[str, tuple[OpenAIQuestionResponse, dict[str, Any]]],
    int,
    int,
    str,
    float,
]:
    """Submit grouped jobs and return answers, token totals, model, and elapsed time."""
    parsed_by_id: dict[str, tuple[OpenAIQuestionResponse, dict[str, Any]]] = {}
    input_tokens = 0
    output_tokens = 0
    reported_model = model_name
    client: OpenAI | None = None
    started_at = time.perf_counter()
    pending: list[Any] = []
    futures: dict[str, Future[_FinishedBatch]] = {}
    collected: set[str] = set()
    pool: ThreadPoolExecutor | None = None
    finished = False
    elapsed_time = 0.0

    def collect_done(wait: bool) -> None:
        """Record each worker that has returned and pass its answers onward."""
        nonlocal input_tokens, output_tokens, reported_model
        for batch in pending:
            future = futures.get(batch.id)
            if future is None or batch.id in collected:
                continue
            if not wait and not future.done():
                continue
            batch_input, batch_output, model, parsed = future.result()
            collected.add(batch.id)
            input_tokens += batch_input
            output_tokens += batch_output
            reported_model = model or reported_model
            parsed_by_id.update(parsed)
            if on_batch is not None:
                on_batch(parsed)

    def hand_off_finished() -> None:
        """Parse a finished batch, or cancel the rest when one has failed."""
        nonlocal pool
        if client is None:
            return
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=_BATCH_WORKERS)
        for batch in pending:
            if batch.id in futures or batch.id in collected:
                continue
            if batch.status not in _FINISHED_BATCH_STATUSES:
                continue
            if batch.status != "completed":
                _cancel_running_batches(client, pending)
                raise RuntimeError(
                    f"OpenAI batch {batch.id} failed: {_batch_failure(client, batch)}"
                )
            futures[batch.id] = pool.submit(_read_finished_batch, client, batch)

    try:
        # Submit each closed batch and drop its payload before the next one is built.
        payloads = _iter_batch_payloads(model_name, groups, explicit_cache)
        while True:
            # A finished batch is parsed before another batch is submitted.
            if pending:
                hand_off_finished()
                collect_done(wait=True)
            try:
                payload = next(payloads)
            except StopIteration:
                break
            if client is None:
                client = get_openai_client()
            uploaded = client.files.create(
                file=("batch.jsonl", payload), purpose="batch"
            )
            batch = client.batches.create(
                input_file_id=uploaded.id,
                endpoint="/v1/responses",
                completion_window="24h",
            )
            pending.append(batch)
            del payload
        if client is None:
            return parsed_by_id, 0, 0, reported_model, 0.0

        # Keep polling batches that were still running when they were submitted.
        while True:
            hand_off_finished()
            collect_done(wait=False)
            outstanding = [
                batch
                for batch in pending
                if batch.id not in futures and batch.id not in collected
            ]
            if not outstanding:
                break
            time.sleep(_BATCH_POLL_SECONDS)
            running_ids = {batch.id for batch in outstanding}
            pending = [
                client.batches.retrieve(batch.id) if batch.id in running_ids else batch
                for batch in pending
            ]
        elapsed_time = time.perf_counter() - started_at
        collect_done(wait=True)
        finished = True
    finally:
        if pool is not None:
            pool.shutdown(wait=finished, cancel_futures=not finished)
    return parsed_by_id, input_tokens, output_tokens, reported_model, elapsed_time


def run_chatgpt_inference(
    model_name: str,
    jobs: list[
        tuple[list[dict[str, object]], dict[str, str]]
    ],  # [(instructions, state), ...]
    explicit_cache: bool = False,
    prompt_cache_keys: list[str | None] | None = None,
    group_ids: list[object] | None = None,
) -> list[_ChatgptResponse]:
    """Return ChatGPT's answers for every job.

    Jobs that share a group id stay in one batch. Each job is its own group
    when group_ids is omitted. A batch closes when the next group would exceed
    50,000 requests or 200 MB.
    """
    if prompt_cache_keys is not None and len(prompt_cache_keys) != len(jobs):
        raise ValueError("prompt_cache_keys must have one entry for each job")
    if group_ids is not None and len(group_ids) != len(jobs):
        raise ValueError("group_ids must have one entry for each job")

    # One Responses API request per question. custom_id maps a result back to its job.
    if not any(instructions for instructions, _state in jobs):
        return [_empty_chatgpt_response(model_name) for _ in jobs]

    groups = _iter_job_groups(jobs, prompt_cache_keys, group_ids)
    parsed_by_id, input_tokens, output_tokens, reported_model, elapsed_time = (
        _run_chatgpt_groups(model_name, groups, explicit_cache)
    )

    responses: list[_ChatgptResponse] = []
    for job_index, (instructions, _) in enumerate(jobs):
        answers: dict[str, OpenAIQuestionResponse] = {}
        cached_reads: list[int | None] = []
        cached_writes: list[int | None] = []
        for question_index, item in enumerate(instructions):
            custom_id = f"{job_index}:{question_index}"
            parsed, usage = parsed_by_id[custom_id]
            details = usage.get("input_tokens_details") or {}
            cached_reads.append(details.get("cached_tokens"))
            cached_writes.append(details.get("cache_write_tokens"))
            answers[str(item["question_name"])] = parsed
        responses.append(
            _ChatgptResponse(
                model=reported_model,
                usage=_Usage(input_tokens=input_tokens, output_tokens=output_tokens),
                answers=answers,
                elapsed=elapsed_time,
                cached_reads=cached_reads,
                cached_writes=cached_writes,
            )
        )
    return responses
