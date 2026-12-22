"""Run a simulation with OpenAI."""

import asyncio
import shutil
import time
from collections.abc import Mapping, Sequence

from config import setting
from openai import APIError, AsyncClient
from simulator.inference.openai.batch_files import FailedResult, batch_directory
from simulator.inference.openai.batch_payload import iter_batch_payloads
from simulator.inference.openai.batch_runner import (
    Metrics,
    PendingBatch,
    handle_stopped_batch,
    is_transient_api_error,
    save_and_submit_batch,
)
from simulator.result_writer import persist_failed_results

_BATCH_POLL_SECONDS = int(setting("OPENAI_BATCH_POLL_SECONDS"))
_MAX_RETRIES = int(setting("OPENAI_MAX_RETRIES"))
_RUNNING_STATUSES = set(setting("OPENAI_RUNNING_STATUSES").split(","))


async def check_pending_batches(
    client: AsyncClient,
    simulation_id: int,
    pending_batches: Sequence[PendingBatch],
) -> tuple[list[PendingBatch], list[FailedResult], Metrics]:
    """Store finished successes, retry transient failures, and return batches still running."""
    still_running: list[PendingBatch] = []
    failed: list[FailedResult] = []
    metrics = Metrics()
    for pending in pending_batches:
        try:
            batch = await client.batches.retrieve(pending.batch_id)
        except APIError as error:
            if is_transient_api_error(error):
                still_running.append(pending)
                continue
            raise

        if batch.status in _RUNNING_STATUSES:
            still_running.append(pending)
            continue

        try:
            opened, batch_failed, batch_metrics = await handle_stopped_batch(
                client,
                simulation_id,
                pending,
                batch,
            )
        except APIError as error:
            if is_transient_api_error(error):
                still_running.append(pending)
                continue
            raise
        still_running.extend(opened)
        failed.extend(batch_failed)
        metrics.add(batch_metrics)
    return still_running, failed, metrics


async def run_simulation_with_openai(
    simulation_id: int,
    model_name: str,
    personas: Sequence[Mapping[str, object]],
    campaigns: Sequence[Mapping[str, object]],
    questions: Sequence[Mapping[str, object]],
    explicit_cache: bool = True,
    prompt_cache_key: bool = True,
) -> dict[str, int | float]:
    """Build each batch, submit it, and retry failures. Store successes as they finish and failures at the end.

    explicit_cache uses cache breakpoints. prompt_cache_key adds a persona-campaign key.
    Returns total successes, failures, input tokens, output tokens, cached reads, cached writes, and total time in seconds.
    """
    # Imported here so this module can load before the package finishes defining the client.
    from simulator.inference.openai import get_openai_client

    started = time.perf_counter()
    client = get_openai_client()
    payloads = iter_batch_payloads(
        model_name,
        personas,
        campaigns,
        questions,
        explicit_cache,
        prompt_cache_key,
    )

    pending: list[PendingBatch] = []
    failed: list[FailedResult] = []
    metrics = Metrics()

    try:
        # Submit this batch while the next payload is built, then keep the ones still running.
        payload = next(payloads, None)
        while payload is not None:
            lines = [line for line in payload.split(b"\n") if line]
            submit_task = asyncio.create_task(
                save_and_submit_batch(
                    client, simulation_id, lines, _MAX_RETRIES, _MAX_RETRIES
                )
            )
            # Build the next batch while this one is submitted.
            payload = await asyncio.to_thread(next, payloads, None)
            opened, submit_failed = await submit_task
            pending.extend(opened)
            failed.extend(submit_failed)
            pending, settled_failed, settled_metrics = await check_pending_batches(
                client, simulation_id, pending
            )
            failed.extend(settled_failed)
            metrics.add(settled_metrics)

        # Keep checking the batches that are still running.
        while pending:
            await asyncio.sleep(_BATCH_POLL_SECONDS)
            pending, settled_failed, settled_metrics = await check_pending_batches(
                client, simulation_id, pending
            )
            failed.extend(settled_failed)
            metrics.add(settled_metrics)
        return {
            "total_successes": metrics.successes,
            "total_failures": len(failed),
            "total_input_tokens": metrics.input_tokens,
            "total_output_tokens": metrics.output_tokens,
            "total_cached_reads": metrics.cached_reads,
            "total_cached_writes": metrics.cached_writes,
            "total_time_seconds": time.perf_counter() - started,
        }
    finally:
        await persist_failed_results(simulation_id, failed)
        shutil.rmtree(batch_directory(simulation_id), ignore_errors=True)
