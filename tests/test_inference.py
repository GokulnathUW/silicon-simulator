"""Unit tests for model inference."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Self
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from pydantic import ValidationError
from typesafe_sdk import Choice, Noul, Score, TypeSafeRateLimitError

from prompts.system_prompt import SYSTEM_PROMPT
from simulator import inference
from simulator.inference import (
    run_chatgpt_inference,
    run_inference,
    run_jev_calls,
)
from simulator.prepare_inputs import create_instructions


def instruction(
    name: object,
    question_type: object,
    question: object,
    criteria: object,
) -> dict[str, object]:
    """Return one inference instruction."""
    return {
        "question_name": name,
        "question_type": question_type,
        "instructions": {
            "system_prompt": SYSTEM_PROMPT,
            "question": question,
        },
        "criteria": criteria,
    }


@contextmanager
def patched_client(response: object) -> Iterator[MagicMock]:
    """Patch the shared client and yield the client used for the call."""
    inference._client = None
    with patch("simulator.inference.TypeSafeClient") as client_cls:
        client = client_cls.return_value
        client.system_one.return_value = response
        try:
            yield client
        finally:
            inference._client = None


class TestRunInference:
    """Tests for run_inference."""

    def test_builds_noul_choice_and_score_questions(self) -> None:
        """Each instruction becomes the matching question in one client call."""
        state = {"persona": "alpha", "campaign": "launch"}
        instructions = [
            instruction(
                "like",
                "Noul",
                "Do you?",
                {"true": "yes", "false": "no", "maybe": "skip"},
            ),
            instruction("pick", "Choice", "Which one?", {"A": "first", "B": "second"}),
            instruction("rate", "SCORE", "Rate it", ["low", "high"]),
        ]
        sentinel = object()

        with patched_client(sentinel) as client:
            result = run_inference("jev", instructions, state)

        assert result is sentinel
        client.system_one.assert_called_once()
        assert client.system_one.call_args.kwargs["state"] is state
        assert client.system_one.call_args.kwargs["model"] == "jev"
        questions = client.system_one.call_args.kwargs["questions"]
        assert list(questions) == ["like", "pick", "rate"]
        assert isinstance(questions["like"], Noul)
        assert questions["like"].instructions == {
            "question": f"{SYSTEM_PROMPT}\nDo you?"
        }
        assert questions["like"].criteria == {"true": "yes", "false": "no"}
        assert isinstance(questions["pick"], Choice)
        assert questions["pick"].instructions == {
            "question": f"{SYSTEM_PROMPT}\nWhich one?"
        }
        assert questions["pick"].criteria == {"A": "first", "B": "second"}
        assert isinstance(questions["rate"], Score)
        assert questions["rate"].instructions == {
            "question": f"{SYSTEM_PROMPT}\nRate it"
        }
        assert list(questions["rate"].criteria) == ["low", "high"]

    @pytest.mark.parametrize(
        "question_type", ["noun", "noul ", "choice ", "score ", "", None, "box"]
    )
    def test_unrecognized_type_becomes_a_score(self, question_type: object) -> None:
        """Only noul and choice select their own question. Everything else is a score."""
        instructions = [instruction("q", question_type, "Rate it", ["low", "high"])]

        with patched_client(object()) as client:
            run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

        question = client.system_one.call_args.kwargs["questions"]["q"]
        assert isinstance(question, Score)

    def test_duplicate_names_keep_the_last_question(self) -> None:
        """A repeated question name replaces the earlier question."""
        instructions = [
            instruction("q", "noul", "first", {"true": "yes", "false": "no"}),
            instruction("q", "choice", "second", {"A": "first"}),
        ]

        with patched_client(object()) as client:
            run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

        question = client.system_one.call_args.kwargs["questions"]["q"]
        assert isinstance(question, Choice)
        assert question.instructions == {"question": f"{SYSTEM_PROMPT}\nsecond"}

    def test_question_name_is_stringified(self) -> None:
        """Numeric names are used as text keys."""
        instructions = [instruction(3, "choice", "Which one?", {"A": "first"})]

        with patched_client(object()) as client:
            run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

        questions = client.system_one.call_args.kwargs["questions"]
        assert list(questions) == ["3"]

    def test_empty_instructions_send_no_questions(self) -> None:
        """An empty instruction list still makes one call."""
        with patched_client(object()) as client:
            run_inference("jev", [], {"persona": "p", "campaign": "c"})

        assert client.system_one.call_args.kwargs["questions"] == {}

    def test_repeated_calls_share_one_client(self) -> None:
        """A later call uses the client created for the first call."""
        instructions = [instruction("q", "choice", "Which one?", {"A": "first"})]
        state = {"persona": "p", "campaign": "c"}

        with patched_client(object()) as client:
            run_inference("jev", instructions, state)
            run_inference("jev", instructions, state)
            assert inference.TypeSafeClient.call_count == 1

        assert client.system_one.call_count == 2
        sent = [
            call.kwargs["questions"]["q"].instructions
            for call in client.system_one.call_args_list
        ]
        assert sent[0] == sent[1] == {"question": f"{SYSTEM_PROMPT}\nWhich one?"}

    def test_client_errors_propagate(self) -> None:
        """A client failure is raised."""
        instructions = [instruction("q", "choice", "Which one?", {"A": "first"})]

        with patched_client(object()) as client:
            client.system_one.side_effect = RuntimeError("down")
            with pytest.raises(RuntimeError, match="down"):
                run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

    @pytest.mark.parametrize(
        "criteria",
        [
            {"false": "no"},
            {"true": "yes"},
            {},
        ],
    )
    def test_noul_requires_true_and_false(self, criteria: dict[str, str]) -> None:
        """A noul question reads both criterion labels before calling the client."""
        instructions = [instruction("q", "noul", "Do you?", criteria)]

        with patched_client(object()) as client, pytest.raises(KeyError):
            run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

        client.system_one.assert_not_called()

    def test_choice_requires_a_mapping(self) -> None:
        """A choice question rejects a list of criteria."""
        instructions = [instruction("q", "choice", "Which one?", ["A", "B"])]

        with patched_client(object()) as client, pytest.raises(ValidationError):
            run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

        client.system_one.assert_not_called()

    @pytest.mark.parametrize("criteria", [[], {"A": "first"}])
    def test_score_requires_a_non_empty_sequence(self, criteria: object) -> None:
        """A score question needs one or more rubric levels."""
        instructions = [instruction("q", "score", "Rate it", criteria)]

        with patched_client(object()) as client, pytest.raises(ValidationError):
            run_inference("jev", instructions, {"persona": "p", "campaign": "c"})

        client.system_one.assert_not_called()

    def test_prepared_instructions_build_sdk_questions(self) -> None:
        """Instructions from prepare are accepted for all three question types."""
        questions = [
            {
                "id": 1,
                "question_name": "like",
                "question_type": "noul",
                "instructions": "Do you like it?",
                "focus": "tone",
                "criteria": {"true": "yes", "false": "no"},
            },
            {
                "id": 2,
                "question_name": "pick",
                "question_type": "choice",
                "instructions": "Which ad?",
                "criteria": {"A": "first", "B": "second"},
            },
            {
                "id": 3,
                "question_name": "rate",
                "question_type": "score",
                "instructions": "Rate it",
                "criteria": ["low", "high"],
            },
        ]
        prepared = create_instructions(4, questions)

        with patched_client(object()) as client:
            run_inference("jev", prepared, {"persona": "alpha", "campaign": "launch"})

        built = client.system_one.call_args.kwargs["questions"]
        assert isinstance(built["like"], Noul)
        assert isinstance(built["pick"], Choice)
        assert isinstance(built["rate"], Score)
        assert built["like"].instructions == {
            "question": f"{SYSTEM_PROMPT}\nDo you like it?",
            "focus": "tone",
            "inspect": "`campaign`",
        }
        assert prepared[0]["instructions"]["system_prompt"] == SYSTEM_PROMPT
        assert prepared[0]["instructions"]["question"] == "Do you like it?"
        assert built["like"].criteria == prepared[0]["criteria"]
        assert built["pick"].criteria == prepared[1]["criteria"]
        assert list(built["rate"].criteria) == prepared[2]["criteria"]

    def test_blank_noul_criterion_is_removed_before_the_client(self) -> None:
        """An empty noul label is cleaned away, so the client is never called."""
        questions = [
            {
                "id": 1,
                "question_name": "like",
                "question_type": "noul",
                "instructions": "Do you like it?",
                "criteria": {"true": "yes", "false": ""},
            }
        ]
        prepared = create_instructions(1, questions)

        assert prepared[0]["criteria"] == {"true": "yes"}
        with (
            patched_client(object()) as client,
            pytest.raises(KeyError, match="false"),
        ):
            run_inference("jev", prepared, {"persona": "alpha", "campaign": "launch"})

        client.system_one.assert_not_called()


def _completed_batch(
    text: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> SimpleNamespace:
    """Return a batch the client can treat as already finished."""
    usage = None
    if input_tokens is not None or output_tokens is not None:
        usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    return SimpleNamespace(
        id="batch_1",
        status="completed",
        output_file_id="file_out",
        error_file_id=None,
        errors=None,
        usage=usage,
        text=text,
    )


def _output_line(
    custom_id: str,
    choice: str,
    reason: str,
    cached_tokens: int | None = None,
) -> str:
    """Return one Responses API batch result line."""
    usage: dict[str, object] = {"input_tokens": 10, "output_tokens": 4}
    if cached_tokens is not None:
        usage["input_tokens_details"] = {"cached_tokens": cached_tokens}
    return json.dumps(
        {
            "custom_id": custom_id,
            "error": None,
            "response": {
                "status_code": 200,
                "body": {
                    "model": "gpt-test",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(
                                        {"choice": choice, "reason": reason}
                                    ),
                                }
                            ],
                        }
                    ],
                    "usage": usage,
                },
            },
        }
    )


def test_chatgpt_batch_sends_every_question_together() -> None:
    """Every persona and question is one Responses API request in a single batch."""
    jobs = [
        (
            [
                {
                    "question_name": "like",
                    "instructions": {"question": "Do you like it?"},
                    "criteria": {"true": "yes", "false": "no"},
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        ),
        (
            [
                {
                    "question_name": "pick",
                    "instructions": {"question": "Which ad?"},
                    "criteria": ["first", "second"],
                }
            ],
            {"persona": "beta", "campaign": "follow up"},
        ),
    ]
    text = "\n".join(
        [
            _output_line("1:0", "first", "It is familiar.", 3),
            _output_line("0:0", "yes", "The tone fits.", 8),
        ]
    )
    inference._openai_client = None
    with patch("simulator.inference.OpenAI") as client_cls:
        client = client_cls.return_value
        client.files.create.return_value = SimpleNamespace(id="file_in")
        client.batches.create.return_value = _completed_batch(
            text, input_tokens=17, output_tokens=6
        )
        client.files.content.return_value = SimpleNamespace(text=text)
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    payload = client.files.create.call_args.kwargs["file"][1].decode()
    requests = [json.loads(line) for line in payload.splitlines()]
    assert [request["custom_id"] for request in requests] == ["0:0", "1:0"]
    assert {request["url"] for request in requests} == {"/v1/responses"}
    assert requests[0]["body"]["instructions"].endswith("Persona: alpha")
    assert "Question: Do you like it?" in requests[0]["body"]["input"]
    assert "true: yes" in requests[0]["body"]["input"]
    assert "Options: first\nsecond" in requests[1]["body"]["input"]
    assert client.batches.create.call_args.kwargs == {
        "input_file_id": "file_in",
        "endpoint": "/v1/responses",
        "completion_window": "24h",
    }
    assert results[0].answers["like"].choice == "yes"
    assert results[0].answers["like"].reason == "The tone fits."
    assert results[1].answers["pick"].choice == "first"
    assert results[0].usage.input_tokens == 17
    assert results[1].usage.output_tokens == 6
    assert results[1].cached_reads == [3]
    assert results[0].model == "gpt-test"
    assert results[0].elapsed == results[1].elapsed
    assert results[0].elapsed >= 0


def test_chatgpt_batch_waits_until_the_batch_finishes() -> None:
    """A batch that is still running is retrieved again after a pause."""
    jobs = [
        (
            [
                {
                    "question_name": "like",
                    "instructions": {"question": "Do you like it?"},
                    "criteria": {"true": "yes", "false": "no"},
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
    ]
    running = SimpleNamespace(
        id="batch_1",
        status="in_progress",
        output_file_id=None,
        error_file_id=None,
        errors=None,
    )
    text = _output_line("0:0", "yes", "Because.")
    finished = _completed_batch(text)
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference.time.sleep") as sleep,
    ):
        client = client_cls.return_value
        client.files.create.return_value = SimpleNamespace(id="file_in")
        client.batches.create.return_value = running
        client.batches.retrieve.return_value = finished
        client.files.content.return_value = SimpleNamespace(text=text)
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    sleep.assert_called_once_with(5)
    client.batches.retrieve.assert_called_once_with("batch_1")
    assert results[0].answers["like"].choice == "yes"


def test_finished_batch_is_handed_off_while_another_is_running() -> None:
    """A finished batch goes to the pool before a running batch is retrieved."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
        for name in ("one", "two")
    ]
    texts = {
        "file_out_1": _output_line("0:0", "a", "first"),
        "file_out_2": _output_line("1:0", "b", "second"),
    }
    events: list[str] = []

    class _RecordingPool:
        """Run each handed batch immediately and record the pool size."""

        def __init__(self, max_workers: int) -> None:
            events.append(f"pool {max_workers}")

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            return None

        def submit(
            self,
            fn: Callable[..., object],
            client: object,
            batch: SimpleNamespace,
        ) -> Future[object]:
            events.append(f"hand {batch.id}")
            future: Future[object] = Future()
            future.set_result(fn(client, batch))
            return future

    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 1),
        patch("simulator.inference.ThreadPoolExecutor", _RecordingPool),
        patch("simulator.inference.time.sleep"),
    ):
        client = client_cls.return_value

        def create_batch(**_kwargs: object) -> SimpleNamespace:
            number = client.batches.create.call_count
            status = "completed" if number == 1 else "in_progress"
            return SimpleNamespace(
                id=f"batch_{number}",
                status=status,
                output_file_id=f"file_out_{number}",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        def retrieve(batch_id: str) -> SimpleNamespace:
            events.append(f"retrieve {batch_id}")
            return SimpleNamespace(
                id=batch_id,
                status="completed",
                output_file_id="file_out_2",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        client.files.create.side_effect = lambda **_kwargs: SimpleNamespace(
            id=f"file_in_{client.files.create.call_count}"
        )
        client.batches.create.side_effect = create_batch
        client.batches.retrieve.side_effect = retrieve
        client.files.content.side_effect = lambda file_id: SimpleNamespace(
            text=texts[file_id]
        )
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    assert "pool 4" in events
    assert events.index("hand batch_1") < events.index("retrieve batch_2")
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"


def test_finished_batch_is_parsed_before_later_batches_are_submitted() -> None:
    """A finished batch is parsed before the next batch is submitted."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
        for name in ("one", "two")
    ]
    texts = {
        "file_out_1": _output_line("0:0", "a", "first"),
        "file_out_2": _output_line("1:0", "b", "second"),
    }
    events: list[str] = []
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 1),
        patch("simulator.inference.time.sleep"),
    ):
        client = client_cls.return_value

        def create_batch(**kwargs: object) -> SimpleNamespace:
            number = client.batches.create.call_count
            events.append(f"create {kwargs['input_file_id']}")
            status = "completed" if number == 1 else "in_progress"
            return SimpleNamespace(
                id=f"batch_{number}",
                status=status,
                output_file_id=f"file_out_{number}",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        def retrieve(batch_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                id=batch_id,
                status="completed",
                output_file_id="file_out_2",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        client.files.create.side_effect = lambda **_kwargs: SimpleNamespace(
            id=f"file_in_{client.files.create.call_count}"
        )
        client.batches.create.side_effect = create_batch
        client.batches.retrieve.side_effect = retrieve
        client.files.content.side_effect = lambda file_id: (
            events.append(f"parse {file_id}") or SimpleNamespace(text=texts[file_id])
        )
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    assert events.index("parse file_out_1") < events.index("create file_in_2")
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"


def test_chatgpt_batch_failure_raises() -> None:
    """A failed batch raises and does not read an output file."""
    jobs = [
        (
            [
                {
                    "question_name": "like",
                    "instructions": {"question": "Do you like it?"},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
    ]
    failed = SimpleNamespace(
        id="batch_1",
        status="failed",
        output_file_id=None,
        error_file_id=None,
        errors=SimpleNamespace(data=[SimpleNamespace(message="bad file", code=None)]),
    )
    inference._openai_client = None
    with patch("simulator.inference.OpenAI") as client_cls:
        client = client_cls.return_value
        client.files.create.return_value = SimpleNamespace(id="file_in")
        client.batches.create.return_value = failed
        try:
            with pytest.raises(RuntimeError, match="bad file"):
                run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    client.files.content.assert_not_called()
    client.batches.cancel.assert_not_called()


@pytest.mark.parametrize("status", ["failed", "expired", "cancelled"])
def test_failed_batch_cancels_running_batches_and_raises(status: str) -> None:
    """The first failure cancels batches still running and is raised immediately."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
        for name in ("one", "two", "three")
    ]
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 1),
        patch("simulator.inference.time.sleep") as sleep,
    ):
        client = client_cls.return_value

        def create_batch(**_kwargs: object) -> SimpleNamespace:
            number = client.batches.create.call_count
            if number == 1:
                return SimpleNamespace(
                    id="batch_1",
                    status="in_progress",
                    output_file_id=None,
                    error_file_id=None,
                    errors=None,
                )
            return SimpleNamespace(
                id="batch_2",
                status=status,
                output_file_id=None,
                error_file_id=None,
                errors=SimpleNamespace(
                    data=[SimpleNamespace(message="bad file", code=None)]
                ),
            )

        client.files.create.side_effect = lambda **_kwargs: SimpleNamespace(
            id=f"file_in_{client.files.create.call_count}"
        )
        client.batches.create.side_effect = create_batch
        try:
            with pytest.raises(RuntimeError, match="bad file"):
                run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    client.batches.cancel.assert_called_once_with("batch_1")
    assert client.batches.create.call_count == 2
    client.batches.retrieve.assert_not_called()
    client.files.content.assert_not_called()
    sleep.assert_not_called()


def test_chatgpt_batch_with_no_questions_does_not_call_the_api() -> None:
    """A campaign with no questions does not upload a batch."""
    inference._openai_client = None
    with patch("simulator.inference.OpenAI") as client_cls:
        try:
            results = run_chatgpt_inference(
                "gpt-test", [([], {"persona": "alpha", "campaign": "launch"})]
            )
        finally:
            inference._openai_client = None

    client_cls.assert_not_called()
    assert results[0].answers == {}


def test_chatgpt_requests_past_the_batch_limit_go_in_another_batch() -> None:
    """A batch holds at most 50,000 requests. The rest go in the next batch."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
        for name in ("one", "two", "three")
    ]
    first_text = "\n".join(
        [_output_line("0:0", "a", "first"), _output_line("1:0", "b", "second")]
    )
    second_text = _output_line("2:0", "c", "third")
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 2),
    ):
        client = client_cls.return_value
        client.files.create.side_effect = [
            SimpleNamespace(id="file_in_1"),
            SimpleNamespace(id="file_in_2"),
        ]
        client.batches.create.side_effect = [
            SimpleNamespace(
                id="batch_1",
                status="completed",
                output_file_id="file_out_1",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=11, output_tokens=4),
            ),
            SimpleNamespace(
                id="batch_2",
                status="completed",
                output_file_id="file_out_2",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=5, output_tokens=2),
            ),
        ]
        client.files.content.side_effect = lambda file_id: SimpleNamespace(
            text={"file_out_1": first_text, "file_out_2": second_text}[file_id]
        )
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    payloads = [
        call.kwargs["file"][1].decode() for call in client.files.create.call_args_list
    ]
    assert [len(payload.splitlines()) for payload in payloads] == [2, 1]
    assert [
        call.kwargs["input_file_id"] for call in client.batches.create.call_args_list
    ] == [
        "file_in_1",
        "file_in_2",
    ]
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"
    assert results[2].answers["three"].choice == "c"
    assert results[0].elapsed >= 0
    assert results[0].usage.input_tokens == 16
    assert results[0].usage.output_tokens == 6


def test_chatgpt_batch_keeps_a_group_together() -> None:
    """A persona is never split when the next group would pass the request cap."""
    jobs = [
        (
            [
                {
                    "question_name": "one",
                    "instructions": {"question": "one"},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        ),
        (
            [
                {
                    "question_name": "two",
                    "instructions": {"question": "two"},
                    "criteria": None,
                }
            ],
            {"persona": "beta", "campaign": "launch"},
        ),
        (
            [
                {
                    "question_name": "three",
                    "instructions": {"question": "three"},
                    "criteria": None,
                }
            ],
            {"persona": "beta", "campaign": "follow up"},
        ),
    ]
    first_text = _output_line("0:0", "a", "first")
    second_text = "\n".join(
        [_output_line("1:0", "b", "second"), _output_line("2:0", "c", "third")]
    )
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 2),
    ):
        client = client_cls.return_value
        client.files.create.side_effect = [
            SimpleNamespace(id="file_in_1"),
            SimpleNamespace(id="file_in_2"),
        ]
        client.batches.create.side_effect = [
            SimpleNamespace(
                id="batch_1",
                status="completed",
                output_file_id="file_out_1",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            ),
            SimpleNamespace(
                id="batch_2",
                status="completed",
                output_file_id="file_out_2",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            ),
        ]
        client.files.content.side_effect = lambda file_id: SimpleNamespace(
            text={"file_out_1": first_text, "file_out_2": second_text}[file_id]
        )
        try:
            results = run_chatgpt_inference(
                "gpt-test",
                jobs,
                group_ids=["alpha", "beta", "beta"],
            )
        finally:
            inference._openai_client = None

    payloads = [
        call.kwargs["file"][1].decode() for call in client.files.create.call_args_list
    ]
    custom_ids = [
        [json.loads(line)["custom_id"] for line in payload.splitlines()]
        for payload in payloads
    ]
    assert custom_ids == [["0:0"], ["1:0", "2:0"]]
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"
    assert results[2].answers["three"].choice == "c"


def test_chatgpt_batch_closes_before_the_byte_limit() -> None:
    """The byte cap closes a batch before the next group is added."""
    jobs = [
        (
            [
                {
                    "question_name": "one",
                    "instructions": {"question": "one"},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        ),
        (
            [
                {
                    "question_name": "two",
                    "instructions": {"question": "two"},
                    "criteria": None,
                }
            ],
            {"persona": "beta", "campaign": "launch"},
        ),
    ]
    first_line = json.dumps(
        inference._build_response_request(
            "gpt-test",
            0,
            0,
            {"persona": "alpha", "campaign": "launch"},
            jobs[0][0][0],
            False,
            None,
        )
    ).encode()
    first_text = _output_line("0:0", "a", "first")
    second_text = _output_line("1:0", "b", "second")
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_BATCH_BYTES", len(first_line)),
    ):
        client = client_cls.return_value
        client.files.create.side_effect = [
            SimpleNamespace(id="file_in_1"),
            SimpleNamespace(id="file_in_2"),
        ]
        client.batches.create.side_effect = [
            SimpleNamespace(
                id="batch_1",
                status="completed",
                output_file_id="file_out_1",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            ),
            SimpleNamespace(
                id="batch_2",
                status="completed",
                output_file_id="file_out_2",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            ),
        ]
        client.files.content.side_effect = lambda file_id: SimpleNamespace(
            text={"file_out_1": first_text, "file_out_2": second_text}[file_id]
        )
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    payloads = [
        call.kwargs["file"][1].decode() for call in client.files.create.call_args_list
    ]
    assert [len(payload.splitlines()) for payload in payloads] == [1, 1]
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"


def test_closed_batch_is_submitted_before_the_next_payload_is_built() -> None:
    """A closed batch is uploaded before the next payload is joined."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
        for name in ("one", "two")
    ]
    texts = {
        "file_out_1": _output_line("0:0", "a", "first"),
        "file_out_2": _output_line("1:0", "b", "second"),
    }
    events: list[str] = []
    real_payload = inference._batch_payload

    def spy_payload(lines: list[bytes]) -> bytes:
        events.append("build")
        return real_payload(lines)

    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 1),
        patch("simulator.inference._batch_payload", spy_payload),
    ):
        client = client_cls.return_value

        def create_file(**_kwargs: object) -> SimpleNamespace:
            events.append("upload")
            file_id = f"file_in_{client.files.create.call_count}"
            return SimpleNamespace(id=file_id)

        def create_batch(**_kwargs: object) -> SimpleNamespace:
            number = client.batches.create.call_count
            return SimpleNamespace(
                id=f"batch_{number}",
                status="completed",
                output_file_id=f"file_out_{number}",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        client.files.create.side_effect = create_file
        client.batches.create.side_effect = create_batch
        client.files.content.side_effect = lambda file_id: SimpleNamespace(
            text=texts[file_id]
        )
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    assert events == ["build", "upload", "build", "upload"]
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"


def test_chatgpt_group_larger_than_a_batch_raises() -> None:
    """A group that cannot fit in an empty batch is rejected before upload."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
                for name in ("one", "two", "three")
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
    ]
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 2),
    ):
        try:
            with pytest.raises(ValueError, match="does not fit"):
                run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    client_cls.assert_not_called()


def test_later_batches_are_submitted_before_earlier_ones_finish() -> None:
    """A later batch is created before an earlier batch is retrieved."""
    jobs = [
        (
            [
                {
                    "question_name": name,
                    "instructions": {"question": name},
                    "criteria": None,
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
        for name in ("one", "two")
    ]
    texts = {
        "file_out_1": _output_line("0:0", "a", "first"),
        "file_out_2": _output_line("1:0", "b", "second"),
    }
    events: list[str] = []
    inference._openai_client = None
    with (
        patch("simulator.inference.OpenAI") as client_cls,
        patch("simulator.inference._MAX_REQUESTS_PER_BATCH", 1),
        patch("simulator.inference.time.sleep"),
    ):
        client = client_cls.return_value

        def create_file(**_kwargs: object) -> SimpleNamespace:
            file_id = f"file_in_{client.files.create.call_count}"
            events.append(f"upload {file_id}")
            return SimpleNamespace(id=file_id)

        def create_batch(**kwargs: object) -> SimpleNamespace:
            number = client.batches.create.call_count
            events.append(f"create {kwargs['input_file_id']}")
            return SimpleNamespace(
                id=f"batch_{number}",
                status="in_progress",
                output_file_id=None,
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        def retrieve(batch_id: str) -> SimpleNamespace:
            events.append(f"retrieve {batch_id}")
            number = batch_id.removeprefix("batch_")
            return SimpleNamespace(
                id=batch_id,
                status="completed",
                output_file_id=f"file_out_{number}",
                error_file_id=None,
                errors=None,
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        client.files.create.side_effect = create_file
        client.batches.create.side_effect = create_batch
        client.batches.retrieve.side_effect = retrieve
        client.files.content.side_effect = lambda file_id: SimpleNamespace(
            text=texts[file_id]
        )
        try:
            results = run_chatgpt_inference("gpt-test", jobs)
        finally:
            inference._openai_client = None

    assert events.index("create file_in_2") < events.index("retrieve batch_1")
    assert results[0].answers["one"].choice == "a"
    assert results[1].answers["two"].choice == "b"


def _one_question_job() -> list[tuple[list[dict[str, object]], dict[str, str]]]:
    """Return one persona and one question."""
    return [
        (
            [
                {
                    "question_name": "like",
                    "instructions": {"question": "Do you like it?"},
                    "criteria": {"true": "yes", "false": "no"},
                }
            ],
            {"persona": "alpha", "campaign": "launch"},
        )
    ]


def test_explicit_cache_sets_breakpoints_and_no_key() -> None:
    """Explicit caching marks the stable prefix and does not send a cache key."""
    text = _output_line("0:0", "yes", "Because.")
    inference._openai_client = None
    with patch("simulator.inference.OpenAI") as client_cls:
        client = client_cls.return_value
        client.files.create.return_value = SimpleNamespace(id="file_in")
        client.batches.create.return_value = _completed_batch(text)
        client.files.content.return_value = SimpleNamespace(text=text)
        try:
            run_chatgpt_inference("gpt-test", _one_question_job(), explicit_cache=True)
        finally:
            inference._openai_client = None

    body = json.loads(client.files.create.call_args.kwargs["file"][1].decode())["body"]
    developer, user = body["input"]
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert "prompt_cache_key" not in body
    assert "instructions" not in body
    assert developer["content"][0] == {
        "type": "input_text",
        "text": SYSTEM_PROMPT,
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }
    assert developer["content"][1]["text"] == "Persona: alpha"
    assert developer["content"][1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert user["content"][0] == {
        "type": "input_text",
        "text": "Campaign: launch",
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }
    assert user["content"][1]["text"] == (
        "Question: Do you like it?\nOptions: true: yes\nfalse: no"
    )
    assert "prompt_cache_breakpoint" not in user["content"][1]


def test_explicit_cache_with_key_sends_the_persona_campaign_key() -> None:
    """An explicit request can also send a persona-campaign cache key."""
    text = _output_line("0:0", "yes", "Because.")
    inference._openai_client = None
    with patch("simulator.inference.OpenAI") as client_cls:
        client = client_cls.return_value
        client.files.create.return_value = SimpleNamespace(id="file_in")
        client.batches.create.return_value = _completed_batch(text)
        client.files.content.return_value = SimpleNamespace(text=text)
        try:
            run_chatgpt_inference(
                "gpt-test",
                _one_question_job(),
                explicit_cache=True,
                prompt_cache_keys=["PR_1_CMP_Q1"],
            )
        finally:
            inference._openai_client = None

    body = json.loads(client.files.create.call_args.kwargs["file"][1].decode())["body"]
    assert body["prompt_cache_key"] == "PR_1_CMP_Q1"
    assert body["prompt_cache_options"] == {"mode": "explicit"}


class TestRunJevCalls:
    """Tests for the bounded Jev worker pool."""

    def test_empty_calls_return_no_results(self) -> None:
        """No calls leaves the worker pool idle."""
        assert run_jev_calls([]) == []

    def test_results_stay_in_call_order(self) -> None:
        """A later call can finish first without changing result order."""
        release_first = threading.Event()

        def first() -> str:
            assert release_first.wait(2)
            return "first"

        def second() -> str:
            release_first.set()
            return "second"

        assert run_jev_calls([first, second]) == ["first", "second"]

    def test_worker_count_caps_calls_in_flight(self) -> None:
        """No more than the worker count run at the same time."""
        current = 0
        peak = 0
        lock = threading.Lock()
        full = threading.Event()

        def call() -> None:
            nonlocal current, peak
            with lock:
                current += 1
                peak = max(peak, current)
                if current == inference._JEV_WORKERS:
                    full.set()
            assert full.wait(2)
            with lock:
                current -= 1

        run_jev_calls([call for _ in range(inference._JEV_WORKERS + 3)])

        assert peak == inference._JEV_WORKERS

    def test_earliest_error_is_raised_after_the_other_calls(self) -> None:
        """A failed call still lets the remaining calls finish."""
        finished: list[int] = []
        lock = threading.Lock()

        def call(index: int) -> None:
            if index == 0:
                raise RuntimeError("down")
            with lock:
                finished.append(index)

        with pytest.raises(RuntimeError, match="down"):
            run_jev_calls([lambda index=index: call(index) for index in range(3)])

        assert sorted(finished) == [1, 2]

    def test_later_calls_stay_unread_while_the_queue_is_full(self) -> None:
        """The producer waits instead of pulling every call up front."""
        pulled = 0
        lock = threading.Lock()
        release = threading.Event()
        total = inference._JEV_WORKERS * 3

        def call() -> None:
            assert release.wait(2)

        def source() -> Iterator[Callable[[], None]]:
            nonlocal pulled
            for _ in range(total):
                with lock:
                    pulled += 1
                yield call

        finished: list[Exception | None] = []

        def run() -> None:
            try:
                run_jev_calls(source())
            except Exception as exc:
                finished.append(exc)
                raise
            else:
                finished.append(None)

        worker = threading.Thread(target=run)
        worker.start()
        stable = 0
        for _ in range(100):
            time.sleep(0.01)
            with lock:
                current = pulled
            if current == stable and current > inference._JEV_WORKERS:
                break
            stable = current
        with lock:
            stalled = pulled
        assert stalled == inference._JEV_WORKERS * 2 + 1
        release.set()
        worker.join(2)
        assert finished == [None]
        assert pulled == total

    def test_rate_limit_pauses_until_jev_says_to_retry(self) -> None:
        """A rate limit waits for Jev's retry time, then the same call runs again."""
        error = TypeSafeRateLimitError(
            429, None, httpx2.Headers({"retry-after-ms": "80"})
        )
        attempts = 0
        started: list[float] = []

        def call() -> str:
            nonlocal attempts
            started.append(time.monotonic())
            attempts += 1
            if attempts == 1:
                raise error
            return "ok"

        assert run_jev_calls([call]) == ["ok"]
        assert attempts == 2
        assert started[1] - started[0] >= 0.07

    def test_queued_call_waits_out_a_rate_limit(self) -> None:
        """A call still in the queue does not start until Jev's retry time."""
        error = TypeSafeRateLimitError(
            429, None, httpx2.Headers({"retry-after-ms": "150"})
        )
        limited_at: list[float] = []
        other_at: list[float] = []

        def limited() -> str:
            if not limited_at:
                limited_at.append(time.monotonic())
                raise error
            return "limited"

        def other() -> str:
            other_at.append(time.monotonic())
            return "other"

        run_jev_calls([limited, *[other for _ in range(inference._JEV_WORKERS + 2)]])

        assert max(other_at) - limited_at[0] >= 0.13

    def test_missing_retry_time_backs_off_up_to_the_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rate limit with no retry time doubles the wait, then stops at the cap."""
        monkeypatch.setattr(inference, "_JEV_BACKOFF_SECONDS", 0.05)
        monkeypatch.setattr(inference, "_JEV_BACKOFF_MAX_SECONDS", 0.12)
        error = TypeSafeRateLimitError(429, None, httpx2.Headers())
        started: list[float] = []

        def call() -> str:
            started.append(time.monotonic())
            if len(started) < 4:
                raise error
            return "ok"

        assert run_jev_calls([call]) == ["ok"]
        gaps = [started[index + 1] - started[index] for index in range(3)]
        assert 0.04 <= gaps[0] < 0.09
        assert 0.09 <= gaps[1] < 0.15
        assert 0.11 <= gaps[2] < 0.17
