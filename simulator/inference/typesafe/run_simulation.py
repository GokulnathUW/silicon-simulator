"""Run a simulation with TypeSafe."""

import asyncio
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from aiolimiter import AsyncLimiter
from typesafe_sdk import AsyncTypeSafeClient, SystemOneResponse

from config import setting
from simulator.inference.typesafe import get_typesafe_client
from simulator.inference.typesafe.model_inputs import prepare_questions, prepare_state
from simulator.inference.typesafe.results import parse_response
from simulator.result_writer import persist_failed_results, persist_persona_results

# Respect TypeSafe's rate limit.
_MAX_REQUESTS_PER_SECOND = int(setting("TYPESAFE_MAX_REQUESTS_PER_SECOND"))
_RETRY_FACTOR = float(setting("TYPESAFE_RETRY_FACTOR"))

_request_limiter: AsyncLimiter | None = None
_request_limiter_loop: asyncio.AbstractEventLoop | None = None
_MAX_QUEUE_LENGTH = _MAX_REQUESTS_PER_SECOND * int(
    setting("TYPESAFE_RATIO_QUEUE_LENGTH")
)

_POLL_SECONDS = int(setting("TYPESAFE_POLL_SECONDS"))


def _submit_limiter() -> AsyncLimiter:
    """Return the request limiter for the running event loop."""
    global _request_limiter, _request_limiter_loop
    loop = asyncio.get_running_loop()
    if _request_limiter is None or _request_limiter_loop is not loop:
        _request_limiter = AsyncLimiter(_MAX_REQUESTS_PER_SECOND * _RETRY_FACTOR, 1)
        _request_limiter_loop = loop
    return _request_limiter


@dataclass
class Metrics:
    """Success and token counts collected while a simulation runs."""

    successes: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_time_seconds: float = 0

    def add(self, other: Metrics) -> None:
        """Add another batch's counts into this total."""
        self.successes += other.successes
        self.failures += other.failures
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class _Request:
    """One persona-campaign call that has not been submitted yet."""

    persona_id: object
    campaign_id: object
    state: dict[str, str]
    questions: dict[str, dict[str, object]]


@dataclass
class PendingRequest:
    """A submitted persona-campaign request kept until it finishes."""

    request: _Request
    task: asyncio.Task[SystemOneResponse]


async def _submit_request(
    client: AsyncTypeSafeClient,
    model_name: str,
    request: _Request,
) -> PendingRequest:
    """Submit one persona-campaign request and return it while the call is still running."""
    task = asyncio.create_task(
        client.system_one(
            state=request.state,
            questions=request.questions,
            model=model_name,
        )
    )
    return PendingRequest(request=request, task=task)


async def _poll_request(
    pending: PendingRequest,
) -> SystemOneResponse | Exception | None:
    """Return the response or error once the request finishes, or None while it is still running."""
    if not pending.task.done():
        return None
    error = pending.task.exception()
    if isinstance(error, Exception):
        return error
    return pending.task.result()


async def run_simulation_with_typesafe(
    simulation_id: int,
    model_name: str,
    personas: Sequence[Mapping[str, object]],
    campaigns: Sequence[Mapping[str, object]],
    questions: Sequence[Mapping[str, object]],
) -> dict[str, int | float]:
    """Submit one TypeSafe request for each persona and campaign, then store each result.

    Returns simulation stats.
    Raises ValueError when a question refers to a campaign that was not provided.
    """

    started = time.perf_counter()
    client = get_typesafe_client()

    # Collect questions by campaign
    campaigns_by_id = {campaign["id"]: campaign for campaign in campaigns}
    questions_by_campaign: dict[object, list[Mapping[str, object]]] = {}
    for question in questions:
        campaign_id = question["campaign_id"]
        if campaign_id not in campaigns_by_id:
            raise ValueError(
                f"Campaign {campaign_id} was not provided for question {question['id']}"
            )
        questions_by_campaign.setdefault(campaign_id, []).append(question)

    # Iterate over all persona-campaign pairs
    def iter_requests() -> Iterator[_Request]:
        # One call is one persona against one campaign.
        for persona in personas:
            for campaign in campaigns:
                campaign_questions = questions_by_campaign.get(campaign["id"])
                if not campaign_questions:
                    continue
                yield _Request(
                    persona_id=persona["id"],
                    campaign_id=campaign["id"],
                    state=prepare_state(persona, campaign),
                    questions=prepare_questions(campaign_questions),
                )

    # Submit requests when allowed by the API rate limit.
    async def submit_when_allowed(request: _Request) -> PendingRequest:
        async with _submit_limiter():
            return await _submit_request(client, model_name, request)

    # Limit in-flight requests
    queue_slots = asyncio.Semaphore(_MAX_QUEUE_LENGTH)
    submitted_requests: asyncio.Queue[PendingRequest | None] = asyncio.Queue()

    # Worker thread: submit requests when allowed by the API rate limit.
    async def submit_requests() -> None:
        """Submit each persona-campaign request and hand it to collect_results."""
        requests = iter_requests()
        request = next(requests, None)
        while request is not None:
            # Wait for an in-flight slot, then for the per-second limit.
            await queue_slots.acquire()
            submit_task = asyncio.create_task(submit_when_allowed(request))

            # Build the next request while this one is submitted.
            request = await asyncio.to_thread(next, requests, None)
            await submitted_requests.put(await submit_task)
        await submitted_requests.put(None)  # Sentinel to signal the end of submissions

    # Worker thread: poll submitted requests and store each success or failure.
    async def collect_results() -> Metrics:
        """Poll submitted requests and store each success or failure."""
        metrics = Metrics()
        pending: list[PendingRequest] = []
        submission_done = False

        while not submission_done or pending:
            while True:
                # Try to get a request from the queue without blocking.
                if pending:
                    try:
                        queued = submitted_requests.get_nowait()
                    except asyncio.QueueEmpty:
                        break

                # Block until a request is available.
                else:
                    queued = await submitted_requests.get()

                # If the queue is empty, the submission is done.
                if queued is None:
                    submission_done = True
                    break
                pending.append(queued)

            if not pending:
                break

            # Poll submitted requests
            await asyncio.sleep(_POLL_SECONDS)
            still_pending: list[PendingRequest] = []

            for in_flight in pending:
                outcome = await _poll_request(in_flight)

                # 1. If the request is still running, keep it in the pending list.
                if outcome is None:
                    still_pending.append(in_flight)
                    continue

                # 2. If the request is finished, store the results and free a slot.
                if isinstance(outcome, SystemOneResponse):
                    await persist_persona_results(
                        simulation_id,
                        parse_response(
                            in_flight.request.persona_id,
                            in_flight.request.campaign_id,
                            outcome,
                        ),
                    )
                    metrics.successes += 1
                    metrics.input_tokens += outcome.usage.input_tokens or 0
                    metrics.output_tokens += outcome.usage.output_tokens or 0
                    queue_slots.release()
                    continue

                # 3. If the request failed, store the failure and free a slot.
                error_message = str(outcome)
                await persist_failed_results(
                    simulation_id,
                    [
                        (
                            str(in_flight.request.persona_id),
                            str(in_flight.request.campaign_id),
                            question_id,
                            error_message,
                        )
                        for question_id in in_flight.request.questions
                    ],
                )
                metrics.failures += 1
                queue_slots.release()

            # Updated pending requests
            pending = still_pending

        return metrics

    async with asyncio.TaskGroup() as workers:
        workers.create_task(submit_requests())
        collector = workers.create_task(collect_results())

    metrics = collector.result()
    metrics.total_time_seconds = time.perf_counter() - started
    return metrics
