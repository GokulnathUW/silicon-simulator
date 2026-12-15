"""Inference pipeline tests. Clients are fakes, so no test calls a model."""

import asyncio
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from typesafe_sdk import ChoiceAnswer, SystemOneResponse, Usage

from database.utils import connect_sqlite
from simulator import result_writer
from simulator.inference.openai import batch_payload, batch_runner
from simulator.inference.openai import run_simulation as openai_run
from simulator.inference.typesafe import run_simulation as typesafe_run

SCHEMA_PATH = (
    Path(__file__).resolve().parents[1] / "database" / "queries" / "simulations.sql"
)
SIMULATION_ID = 1
CAMPAIGN_ID = 10


def persona(persona_id: int) -> dict[str, object]:
    """Return one persona input."""
    return {"id": persona_id, "persona": f"Persona {persona_id}"}


def campaign() -> dict[str, object]:
    """Return the campaign used by these tests."""
    return {"id": CAMPAIGN_ID, "description": "A new phone"}


def question(question_id: int, question_type: str = "choice") -> dict[str, object]:
    """Return one question for the shared campaign."""
    return {
        "id": question_id,
        "campaign_id": CAMPAIGN_ID,
        "description": "Would you buy it?",
        "type": question_type,
        "options": [
            {"label": "Yes", "examples": ["I would buy it"]},
            {"label": "No"},
        ],
    }


def prepare_database(db_path: Path, question_ids: list[int]) -> None:
    """Create the simulation tables and the rows results must refer to."""
    with connect_sqlite(db_path) as conn:
        conn.executescript(SCHEMA_PATH.read_text())
        conn.execute(
            """
            INSERT INTO simulations (
                id, name, provider_name, model_name, prompt_version, persona_filters_json
            ) VALUES (?, 'pipeline', 'openai', 'test-model', 'v0', '{}')
            """,
            (SIMULATION_ID,),
        )
        conn.execute(
            "INSERT INTO campaigns (id, name, description) VALUES (?, 'Launch', 'A new phone')",
            (CAMPAIGN_ID,),
        )
        conn.executemany(
            """
            INSERT INTO questions (id, name, type, description, options)
            VALUES (?, 'Question', 'choice', 'Would you buy it?', '[]')
            """,
            [(question_id,) for question_id in question_ids],
        )


def stored_rows(db_path: Path) -> list[sqlite3.Row]:
    """Return stored persona results in stable order."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return list(
            conn.execute(
                """
                SELECT persona_id, campaign_id, question_id, status, response_json, error_message
                FROM simulation_persona_results
                ORDER BY persona_id, campaign_id, question_id
                """
            )
        )


def success_line(custom_id: str) -> dict[str, object]:
    """Return one successful OpenAI batch result line."""
    return {
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "body": {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {"response": "Yes", "reason": "fits"}
                                ),
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "input_tokens_details": {
                        "cached_tokens": 3,
                        "cache_write_tokens": 1,
                    },
                },
            },
        },
    }


def failed_line(custom_id: str) -> dict[str, object]:
    """Return one permanent OpenAI request failure."""
    return {
        "custom_id": custom_id,
        "response": {
            "status_code": 400,
            "body": {"error": {"code": "invalid_request", "message": "bad request"}},
        },
    }


def custom_ids(payload: bytes) -> list[str]:
    """Return the custom ids in one uploaded batch file, in file order."""
    return [
        str(json.loads(line)["custom_id"])
        for line in payload.splitlines()
        if line.strip()
    ]


class FakeOpenAI:
    """Stand-in for the OpenAI client. It records batches and never calls the API."""

    def __init__(
        self,
        failed_ids: set[str] | None = None,
        finish_on_second_poll: bool = False,
    ) -> None:
        self.failed_ids = failed_ids or set()
        self.finish_on_second_poll = finish_on_second_poll
        self.uploaded: list[bytes] = []
        self._inputs: dict[str, bytes] = {}
        self._batch_inputs: dict[str, str] = {}
        self._retrieve_counts: dict[str, int] = {}
        self.files = self._Files(self)
        self.batches = self._Batches(self)

    class _Files:
        def __init__(self, outer: FakeOpenAI) -> None:
            self.outer = outer

        async def create(
            self, *, file: tuple[str, bytes], purpose: str
        ) -> SimpleNamespace:
            assert purpose == "batch"
            file_id = f"file_{len(self.outer._inputs) + 1}"
            self.outer.uploaded.append(file[1])
            self.outer._inputs[file_id] = file[1]
            return SimpleNamespace(id=file_id)

        async def content(self, file_id: str) -> SimpleNamespace:
            if not file_id.startswith("out_"):
                return SimpleNamespace(text="")
            batch_id = file_id.removeprefix("out_")
            payload = self.outer._inputs[self.outer._batch_inputs[batch_id]]
            lines: list[str] = []
            for custom_id in custom_ids(payload):
                if custom_id in self.outer.failed_ids:
                    lines.append(json.dumps(failed_line(custom_id)))
                else:
                    lines.append(json.dumps(success_line(custom_id)))
            return SimpleNamespace(text="\n".join(lines))

    class _Batches:
        def __init__(self, outer: FakeOpenAI) -> None:
            self.outer = outer

        async def create(
            self, *, input_file_id: str, endpoint: str, completion_window: str
        ) -> SimpleNamespace:
            assert endpoint == "/v1/responses"
            assert completion_window == "24h"
            batch_id = f"batch_{len(self.outer._batch_inputs) + 1}"
            self.outer._batch_inputs[batch_id] = input_file_id
            return SimpleNamespace(id=batch_id)

        async def retrieve(self, batch_id: str) -> SimpleNamespace:
            count = self.outer._retrieve_counts.get(batch_id, 0) + 1
            self.outer._retrieve_counts[batch_id] = count
            status = "completed"
            if self.outer.finish_on_second_poll and count == 1:
                status = "in_progress"
            return SimpleNamespace(
                id=batch_id,
                status=status,
                output_file_id=f"out_{batch_id}",
                error_file_id=None,
                errors=None,
            )


class FakeTypeSafe:
    """Stand-in for the TypeSafe client. It records calls and never calls the API."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, object]] = []

    async def system_one(
        self,
        *,
        state: dict[str, str],
        questions: dict[str, dict[str, object]],
        model: str,
    ) -> SystemOneResponse:
        self.calls.append({"state": state, "questions": questions, "model": model})
        if self.error is not None:
            raise self.error
        answers = {
            question_id: ChoiceAnswer(
                choice="Yes",
                confidence=0.9,
                probabilities={"Yes": 0.9, "No": 0.1},
            )
            for question_id in questions
        }
        return SystemOneResponse(
            model=model,
            usage=Usage(input_tokens=11, output_tokens=5),
            answers=answers,
        )


@pytest.fixture
def pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point persistence and batch files at temporary paths, and skip poll waits."""
    db_path = tmp_path / "sim.db"
    monkeypatch.setattr(result_writer, "SIMULATION_DB_PATH", db_path)
    monkeypatch.setattr(openai_run, "_BATCH_POLL_SECONDS", 0)
    monkeypatch.setattr(typesafe_run, "_POLL_SECONDS", 0)

    def batch_directory(simulation_id: int) -> Path:
        return tmp_path / "batches" / str(simulation_id)

    monkeypatch.setattr(openai_run, "batch_directory", batch_directory)
    monkeypatch.setattr(batch_runner, "batch_directory", batch_directory)
    return db_path


def test_openai_stores_answers_and_token_totals(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed batch stores each answer and adds up the reported tokens."""
    prepare_database(pipeline, [7, 8])
    client = FakeOpenAI()
    monkeypatch.setattr("simulator.inference.openai.get_openai_client", lambda: client)

    stats = asyncio.run(
        openai_run.run_simulation_with_openai(
            SIMULATION_ID,
            "test-model",
            [persona(1)],
            [campaign()],
            [question(7), question(8)],
        )
    )

    assert custom_ids(client.uploaded[0]) == ["1:10:7", "1:10:8"]
    assert (
        json.loads(client.uploaded[0].splitlines()[0])["body"]["model"] == "test-model"
    )
    rows = stored_rows(pipeline)
    assert [row["status"] for row in rows] == ["complete", "complete"]
    assert json.loads(rows[0]["response_json"]) == {"response": "Yes", "reason": "fits"}
    assert stats["total_successes"] == 2
    assert stats["total_failures"] == 0
    assert stats["total_input_tokens"] == 20
    assert stats["total_output_tokens"] == 8
    assert stats["total_cached_reads"] == 6
    assert stats["total_cached_writes"] == 2


def test_openai_stores_a_permanent_request_failure(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request that fails for good is stored, and the successful request is kept."""
    prepare_database(pipeline, [7, 8])
    client = FakeOpenAI(failed_ids={"1:10:8"})
    monkeypatch.setattr("simulator.inference.openai.get_openai_client", lambda: client)

    stats = asyncio.run(
        openai_run.run_simulation_with_openai(
            SIMULATION_ID,
            "test-model",
            [persona(1)],
            [campaign()],
            [question(7), question(8)],
        )
    )

    rows = stored_rows(pipeline)
    assert (rows[0]["question_id"], rows[0]["status"]) == (7, "complete")
    assert (rows[1]["question_id"], rows[1]["status"], rows[1]["error_message"]) == (
        8,
        "failed",
        "invalid_request: bad request",
    )
    assert stats["total_successes"] == 1
    assert stats["total_failures"] == 1


def test_openai_polls_until_a_running_batch_finishes(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch that is still running is checked again and then stored."""
    prepare_database(pipeline, [7])
    client = FakeOpenAI(finish_on_second_poll=True)
    monkeypatch.setattr("simulator.inference.openai.get_openai_client", lambda: client)

    stats = asyncio.run(
        openai_run.run_simulation_with_openai(
            SIMULATION_ID,
            "test-model",
            [persona(1)],
            [campaign()],
            [question(7)],
        )
    )

    assert client._retrieve_counts["batch_1"] == 2
    assert stored_rows(pipeline)[0]["status"] == "complete"
    assert stats["total_successes"] == 1


def test_openai_splits_requests_across_batches(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requests past the batch limit are submitted as another batch."""
    prepare_database(pipeline, [7, 8])
    monkeypatch.setattr(batch_payload, "_MAX_REQUESTS_PER_BATCH", 1)
    client = FakeOpenAI()
    monkeypatch.setattr("simulator.inference.openai.get_openai_client", lambda: client)

    asyncio.run(
        openai_run.run_simulation_with_openai(
            SIMULATION_ID,
            "test-model",
            [persona(1)],
            [campaign()],
            [question(7), question(8)],
        )
    )

    assert [custom_ids(payload) for payload in client.uploaded] == [
        ["1:10:7"],
        ["1:10:8"],
    ]
    assert [row["status"] for row in stored_rows(pipeline)] == ["complete", "complete"]


def test_openai_rejects_a_question_without_its_campaign(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question for an unknown campaign is rejected before a batch is uploaded."""
    client = FakeOpenAI()
    monkeypatch.setattr("simulator.inference.openai.get_openai_client", lambda: client)

    with pytest.raises(ValueError, match="Campaign 10"):
        asyncio.run(
            openai_run.run_simulation_with_openai(
                SIMULATION_ID,
                "test-model",
                [persona(1)],
                [],
                [question(7)],
            )
        )

    assert client.uploaded == []


def test_typesafe_stores_one_response_per_persona(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each persona is asked once per campaign, and each answer is stored."""
    prepare_database(pipeline, [7])
    client = FakeTypeSafe()
    monkeypatch.setattr(typesafe_run, "get_typesafe_client", lambda: client)

    stats = asyncio.run(
        typesafe_run.run_simulation_with_typesafe(
            SIMULATION_ID,
            "test-model",
            [persona(1), persona(2)],
            [campaign()],
            [question(7)],
        )
    )

    assert [call["model"] for call in client.calls] == ["test-model", "test-model"]
    assert [call["state"]["persona"] for call in client.calls] == [
        "Persona 1",
        "Persona 2",
    ]
    rows = stored_rows(pipeline)
    assert [(row["persona_id"], row["status"]) for row in rows] == [
        (1, "complete"),
        (2, "complete"),
    ]
    assert json.loads(rows[0]["response_json"])["response"]["choice"] == "Yes"
    assert stats.successes == 2
    assert stats.failures == 0
    assert stats.input_tokens == 22
    assert stats.output_tokens == 10


def test_typesafe_stores_a_failed_request_for_each_question(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed persona-campaign call is stored once for every question in that call."""
    prepare_database(pipeline, [7, 8])
    client = FakeTypeSafe(error=RuntimeError("service unavailable"))
    monkeypatch.setattr(typesafe_run, "get_typesafe_client", lambda: client)

    stats = asyncio.run(
        typesafe_run.run_simulation_with_typesafe(
            SIMULATION_ID,
            "test-model",
            [persona(1)],
            [campaign()],
            [question(7), question(8)],
        )
    )

    rows = stored_rows(pipeline)
    assert len(client.calls) == 1
    assert [
        (row["question_id"], row["status"], row["error_message"]) for row in rows
    ] == [
        (7, "failed", "service unavailable"),
        (8, "failed", "service unavailable"),
    ]
    assert stats.successes == 0
    assert stats.failures == 1


def test_typesafe_rejects_a_question_without_its_campaign(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question for an unknown campaign is rejected before a request is sent."""
    client = FakeTypeSafe()
    monkeypatch.setattr(typesafe_run, "get_typesafe_client", lambda: client)

    with pytest.raises(ValueError, match="Campaign 10"):
        asyncio.run(
            typesafe_run.run_simulation_with_typesafe(
                SIMULATION_ID,
                "test-model",
                [persona(1)],
                [],
                [question(7)],
            )
        )

    assert client.calls == []


def test_typesafe_rejects_an_unsupported_question_type(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question type the provider cannot ask stops the run before a request is sent."""
    client = FakeTypeSafe()
    monkeypatch.setattr(typesafe_run, "get_typesafe_client", lambda: client)

    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(
            typesafe_run.run_simulation_with_typesafe(
                SIMULATION_ID,
                "test-model",
                [persona(1)],
                [campaign()],
                [question(7, "essay")],
            )
        )

    assert any(isinstance(error, ValueError) for error in raised.value.exceptions)
    assert client.calls == []
