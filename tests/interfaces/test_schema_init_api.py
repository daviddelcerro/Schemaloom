"""Tests for the schema-init API surface and its run lifecycle.

Covers ``GET /schema/templates`` and the three init-run endpoints (``POST /schema/init``,
``GET /schema/init/{id}``, ``GET /schema/init/{id}/events``) through Starlette's
:class:`~fastapi.testclient.TestClient` — in-process, no network, no provider. The
module-global :class:`~sdg.init_runs.InitRunManager` is replaced per test with one backed by
a stub drafter of the same shape as :func:`sdg.schema_init.draft_schema`, so the full HTTP
boundary is exercised against a genuine lifecycle without any LLM cost.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

import sdg.interfaces.api as api_module
from sdg._events import ProgressEvent
from sdg.init_runs import InitRunManager
from sdg.schema.templates import list_templates
from sdg.schema_init import (
    EVENT_ATTEMPT_RESULT,
    EVENT_ATTEMPT_STARTED,
    SchemaDraftResult,
    SchemaInitConfig,
)

_DRAFT = "name: books\nentities: {}\n"
_ERRORS: list[dict[str, Any]] = [
    {
        "entity": "book",
        "field": "book_id",
        "key": "generation_type",
        "message": "unknown generation type",
        "type": "union_tag_invalid",
        "input": "bogus",
        "ctx": None,
    }
]


class _StubDrafter:
    """Stand-in for ``draft_schema``: emits real attempt events, returns a real result."""

    def __init__(
        self,
        *,
        valid: bool = True,
        attempts: int = 1,
        per_attempt_sleep: float = 0.01,
        boom: bool = False,
    ) -> None:
        self.valid = valid
        self.attempts = attempts
        self.per_attempt_sleep = per_attempt_sleep
        self.boom = boom

    async def __call__(
        self,
        description: str,
        config: SchemaInitConfig,
        *,
        progress: Any,
        **kwargs: Any,
    ) -> SchemaDraftResult:
        if self.boom:
            raise RuntimeError("provider is down")
        for attempt in range(1, self.attempts + 1):
            progress(
                ProgressEvent(
                    EVENT_ATTEMPT_STARTED,
                    {"attempt": attempt, "max_attempts": config.max_attempts},
                )
            )
            await asyncio.sleep(self.per_attempt_sleep)
            last = attempt == self.attempts
            valid = self.valid and last
            errors = [] if valid else _ERRORS
            progress(
                ProgressEvent(
                    EVENT_ATTEMPT_RESULT,
                    {
                        "attempt": attempt,
                        "valid": valid,
                        "error_count": len(errors),
                        "errors": errors,
                    },
                )
            )
        return SchemaDraftResult(
            valid=self.valid,
            schema=_DRAFT,
            attempts_used=self.attempts,
            errors=[] if self.valid else _ERRORS,
        )


def _install_manager(monkeypatch: pytest.MonkeyPatch, drafter: Any) -> None:
    """Replace the module-global init manager with one driven by ``drafter``."""
    monkeypatch.setattr(api_module, "init_manager", InitRunManager(drafter=drafter))


_TERMINAL = {"completed", "failed", "cancelled"}


def _poll_status(client: TestClient, init_id: str, target: set[str], timeout: float = 5.0) -> dict:
    """Poll ``GET /schema/init/{id}`` until its status is in ``target`` or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/schema/init/{init_id}").json()
        if body["status"] in target:
            return body
        time.sleep(0.02)
    raise AssertionError(f"init run {init_id} did not reach {target}")


# ---------------------------------------------------------------------------
# GET /schema/templates
# ---------------------------------------------------------------------------


def test_templates_endpoint_returns_the_catalog_verbatim() -> None:
    with TestClient(api_module.app) as client:
        response = client.get("/schema/templates")

    assert response.status_code == 200
    body = response.json()
    # The endpoint is a pass-through: it adds nothing and reorders nothing.
    assert body == list_templates()
    assert [t["name"] for t in body][0] == "emails"
    assert all(set(t) == {"name", "description", "content"} for t in body)


def test_templates_content_is_raw_yaml_text_not_a_parsed_object() -> None:
    with TestClient(api_module.app) as client:
        body = client.get("/schema/templates").json()

    emails = next(t for t in body if t["name"] == "emails")
    assert isinstance(emails["content"], str)
    assert "generation_type: llm" in emails["content"]


# ---------------------------------------------------------------------------
# POST /schema/init
# ---------------------------------------------------------------------------


def test_create_init_run_returns_201_with_initial_state(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter())
    with TestClient(api_module.app) as client:
        response = client.post(
            "/schema/init",
            json={"description": "emails between colleagues", "model": "llama3"},
        )

    assert response.status_code == 201
    body = response.json()
    assert body["id"]
    assert body["status"] in {"pending", "running", "completed"}
    assert body["description"] == "emails between colleagues"
    assert body["config"]["provider"] == "ollama"
    assert body["config"]["max_attempts"] == 3
    # No API key is ever accepted or echoed back.
    assert "key" not in json.dumps(body).lower()


def test_create_init_run_without_description_is_422(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter())
    with TestClient(api_module.app) as client:
        assert client.post("/schema/init", json={"model": "llama3"}).status_code == 422
        assert client.post("/schema/init", json={"description": ""}).status_code == 422


def test_max_attempts_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter())
    with TestClient(api_module.app) as client:
        response = client.post("/schema/init", json={"description": "books", "max_attempts": 99})
    # A request may not commission an unbounded number of LLM calls.
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /schema/init/{id}
# ---------------------------------------------------------------------------


def test_completed_init_run_reports_the_valid_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter(valid=True, attempts=2))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]
        body = _poll_status(client, init_id, _TERMINAL)

    assert body["status"] == "completed"
    assert body["result"]["valid"] is True
    assert body["result"]["attempts_used"] == 2
    assert body["result"]["schema"] == _DRAFT
    assert body["result"]["errors"] == []
    assert body["error"] is None
    assert body["finished_at"] is not None


def test_exhausted_init_run_is_completed_and_invalid_not_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_manager(monkeypatch, _StubDrafter(valid=False, attempts=3))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]
        body = _poll_status(client, init_id, _TERMINAL)

    # Exhausting the budget is an outcome, not a crash: the last draft and its errors survive.
    assert body["status"] == "completed"
    assert body["error"] is None
    assert body["result"]["valid"] is False
    assert body["result"]["schema"] == _DRAFT
    assert body["result"]["errors"] == _ERRORS


def test_crashing_drafter_marks_the_run_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter(boom=True))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]
        body = _poll_status(client, init_id, _TERMINAL)

    assert body["status"] == "failed"
    assert "provider is down" in body["error"]
    assert body["result"] is None


def test_get_unknown_init_run_is_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter())
    with TestClient(api_module.app) as client:
        assert client.get("/schema/init/nope").status_code == 404


# ---------------------------------------------------------------------------
# GET /schema/init/{id}/events (SSE)
# ---------------------------------------------------------------------------


def test_events_stream_delivers_every_attempt_and_closes_on_the_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_manager(monkeypatch, _StubDrafter(valid=True, attempts=3, per_attempt_sleep=0.05))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]

        events: list[dict] = []
        with client.stream("GET", f"/schema/init/{init_id}/events") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))

    types = [event["event_type"] for event in events]
    assert types.count("attempt_started") == 3
    assert types.count("attempt_result") == 3
    # The stream closed on its own, ending on the terminal event.
    assert types[-1] == "init_completed"

    started = next(e for e in events if e["event_type"] == "attempt_started")
    assert set(started["payload"]) == {"attempt", "max_attempts"}

    result = next(e for e in events if e["event_type"] == "attempt_result")
    assert set(result["payload"]) == {"attempt", "valid", "error_count", "errors"}
    # The per-attempt events stay light: the draft is only in the terminal event.
    assert "schema" not in result["payload"]

    terminal = events[-1]["payload"]
    assert set(terminal) == {"status", "valid", "attempts_used", "schema", "errors", "error"}
    assert terminal["status"] == "completed"
    assert terminal["valid"] is True
    assert terminal["attempts_used"] == 3
    assert terminal["schema"] == _DRAFT
    assert terminal["errors"] == []
    assert terminal["error"] is None


def test_terminal_event_of_a_failed_run_carries_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_manager(monkeypatch, _StubDrafter(boom=True))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]
        events: list[dict] = []
        with client.stream("GET", f"/schema/init/{init_id}/events") as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))

    terminal = events[-1]
    assert terminal["event_type"] == "init_completed"
    assert terminal["payload"]["status"] == "failed"
    assert terminal["payload"]["valid"] is False
    assert terminal["payload"]["schema"] is None
    assert "provider is down" in terminal["payload"]["error"]


def test_subscribing_after_completion_replays_the_whole_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_manager(monkeypatch, _StubDrafter(attempts=2, per_attempt_sleep=0.0))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]
        _poll_status(client, init_id, _TERMINAL)

        events: list[dict] = []
        with client.stream("GET", f"/schema/init/{init_id}/events") as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))

    # A late subscriber does not hang, and does not get a truncated stream either: init-run
    # events are retained and replayed, so it sees attempt 1 even though the run is over.
    types = [event["event_type"] for event in events]
    assert types == [
        "attempt_started",
        "attempt_result",
        "attempt_started",
        "attempt_result",
        "init_completed",
    ]
    assert events[-1]["payload"]["status"] == "completed"


def test_the_first_attempt_is_never_missed_by_a_subscriber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop starts on run creation, so attempt 1 is emitted before anyone can subscribe.

    Without replay this event is lost to every SSE client — the exact race the retained
    history exists to close, pinned here so it cannot regress.
    """
    _install_manager(monkeypatch, _StubDrafter(attempts=1, per_attempt_sleep=0.2))
    with TestClient(api_module.app) as client:
        init_id = client.post("/schema/init", json={"description": "books"}).json()["id"]

        events: list[dict] = []
        with client.stream("GET", f"/schema/init/{init_id}/events") as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))

    first = events[0]
    assert first["event_type"] == "attempt_started"
    assert first["payload"] == {"attempt": 1, "max_attempts": 3}


def test_events_for_unknown_init_run_is_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_manager(monkeypatch, _StubDrafter())
    with TestClient(api_module.app) as client:
        assert client.get("/schema/init/ghost/events").status_code == 404
