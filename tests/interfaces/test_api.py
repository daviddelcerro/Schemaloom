"""Tests for the FastAPI run-lifecycle surface (:mod:`schemaloom.interfaces.api`).

In-process via ``TestClient``; the module-global ``RunManager`` is replaced per test with
one backed by a fake pipeline, so the full HTTP boundary runs without generation cost.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.openapi.utils import get_openapi
from fastapi.testclient import TestClient

import schemaloom.interfaces.api as api_module
from schemaloom import __version__
from schemaloom.pipeline import EVENT_BATCH_PROGRESS, GenerationSummary, ProgressEvent
from schemaloom.runs import RunManager

_MINI_SCHEMA: dict[str, Any] = {
    "name": "mini",
    "seed": 7,
    "entities": {
        "user": {
            "count": 2,
            "fields": {
                "user_id": {"generation_type": "faker", "provider": "uuid4"},
                "full_name": {"generation_type": "faker", "provider": "name"},
            },
        }
    },
}


class _FakePipeline:
    """In-process stand-in for ``generate_dataset`` with controllable timing."""

    def __init__(self, *, batches: int = 3, per_batch_sleep: float = 0.02) -> None:
        self.batches = batches
        self.per_batch_sleep = per_batch_sleep

    def __call__(
        self,
        schema_path: Any,
        output_dir: Any,
        *,
        progress: Callable[[ProgressEvent], None],
        cancel_check: Callable[[], bool],
        **kwargs: Any,
    ) -> GenerationSummary:
        requested = 3 * self.batches
        delivered = 0
        for _ in range(self.batches):
            if cancel_check():
                break
            time.sleep(self.per_batch_sleep)
            delivered += 3
            progress(
                ProgressEvent(
                    EVENT_BATCH_PROGRESS,
                    {
                        "entity": "e",
                        "rows_processed": delivered,
                        "rows_requested": requested,
                        "accepted": 3,
                        "discarded": 0,
                    },
                )
            )
        return GenerationSummary(
            output_dir=Path(output_dir),
            rows_requested={"e": requested},
            rows_per_entity={"e": delivered},
        )


def _install_manager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pipeline: Any) -> None:
    """Replace the module-global manager with one driven by ``pipeline``."""
    manager = RunManager(pipeline_runner=pipeline, output_root=tmp_path)
    monkeypatch.setattr(api_module, "manager", manager)


def _poll_status(client: TestClient, run_id: str, target: set[str], timeout: float = 5.0) -> dict:
    """Poll ``GET /runs/{id}`` until its status is in ``target`` or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/runs/{run_id}").json()
        if body["status"] in target:
            return body
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach {target}")


_TERMINAL = {"completed", "failed", "cancelled"}


# ---------------------------------------------------------------------------
# POST /runs
# ---------------------------------------------------------------------------


def test_create_run_with_inline_schema_returns_201(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        response = client.post("/runs", json={"schema": _MINI_SCHEMA, "rows": {"user": 2}})

    assert response.status_code == 201
    body = response.json()
    assert body["id"]
    assert body["status"] in {"pending", "running", "completed"}
    assert body["config"]["rows"] == {"user": 2}
    # No API key is ever echoed back anywhere in the response.
    assert "key" not in json.dumps(body).lower()


def test_create_run_carries_the_output_target_into_the_run_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        response = client.post(
            "/runs",
            json={
                "schema": _MINI_SCHEMA,
                "output_format": "sql",
                "output_target": "sqlite:///dataset.db",
            },
        )

    assert response.status_code == 201
    config = response.json()["config"]
    assert config["output_format"] == "sql"
    assert config["output_target"] == "sqlite:///dataset.db"


def test_create_run_defaults_the_output_target_to_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        response = client.post("/runs", json={"schema": _MINI_SCHEMA})

    assert response.json()["config"]["output_target"] is None


def test_create_run_with_string_schema_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        response = client.post("/runs", json={"schema": json.dumps(_MINI_SCHEMA)})
    assert response.status_code == 201


def test_create_run_without_schema_is_422(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline())
    with TestClient(api_module.app) as client:
        response = client.post("/runs", json={"rows": {"user": 1}})
    assert response.status_code == 422


def test_create_run_with_invalid_schema_reports_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline())
    broken = {
        "name": "x",
        "entities": {"e": {"count": 1, "fields": {"f": {"generation_type": "bogus"}}}},
    }
    with TestClient(api_module.app) as client:
        response = client.post("/runs", json={"schema": broken})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /runs and /runs/{id}
# ---------------------------------------------------------------------------


def test_get_run_reflects_completion(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=2, per_batch_sleep=0.01))
    with TestClient(api_module.app) as client:
        run_id = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["id"]
        body = _poll_status(client, run_id, _TERMINAL)

    assert body["status"] == "completed"
    assert body["summary"] is not None
    assert body["summary"]["rows_delivered"] == {"e": 6}
    assert body["finished_at"] is not None


def test_get_unknown_run_is_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline())
    with TestClient(api_module.app) as client:
        assert client.get("/runs/nope").status_code == 404


def test_list_runs_returns_all(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        id_a = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["id"]
        id_b = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["id"]
        listed = client.get("/runs").json()

    ids = {run["id"] for run in listed}
    assert {id_a, id_b} <= ids
    assert len(listed) == 2


# ---------------------------------------------------------------------------
# GET /runs/{id}/events (SSE)
# ---------------------------------------------------------------------------


def test_events_stream_delivers_ordered_events_and_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=4, per_batch_sleep=0.05))
    with TestClient(api_module.app) as client:
        run_id = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["id"]

        events: list[dict] = []
        with client.stream("GET", f"/runs/{run_id}/events") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))

    # The stream closed on its own, ending on the terminal event.
    assert events, "no SSE events received"
    assert events[-1]["event_type"] == "run_completed"
    assert any(e["event_type"] == "batch_progress" for e in events)
    assert events[-1]["payload"]["status"] == "completed"


def test_events_for_unknown_run_is_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline())
    with TestClient(api_module.app) as client:
        assert client.get("/runs/ghost/events").status_code == 404


# ---------------------------------------------------------------------------
# POST /runs/{id}/cancel
# ---------------------------------------------------------------------------


def test_cancel_running_run_settles_cancelled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=50, per_batch_sleep=0.02))
    with TestClient(api_module.app) as client:
        run_id = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["id"]
        _poll_status(client, run_id, {"running"})

        response = client.post(f"/runs/{run_id}/cancel")
        assert response.status_code == 200

        body = _poll_status(client, run_id, {"cancelled"})

    assert body["status"] == "cancelled"
    # Partial results preserved: fewer delivered than requested.
    delivered = sum(body["summary"]["rows_delivered"].values())
    requested = sum(body["summary"]["rows_requested"].values())
    assert 0 <= delivered < requested


def test_cancel_finished_run_is_409(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        run_id = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["id"]
        _poll_status(client, run_id, _TERMINAL)
        response = client.post(f"/runs/{run_id}/cancel")

    assert response.status_code == 409


def test_cancel_unknown_run_is_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline())
    with TestClient(api_module.app) as client:
        assert client.post("/runs/ghost/cancel").status_code == 404


def test_create_run_carries_the_plausibility_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        default = client.post("/runs", json={"schema": _MINI_SCHEMA})
        enabled = client.post("/runs", json={"schema": _MINI_SCHEMA, "check_plausibility": True})

    assert default.json()["config"]["check_plausibility"] is False
    assert enabled.json()["config"]["check_plausibility"] is True


# ---------------------------------------------------------------------------
# Endpoint settings
# ---------------------------------------------------------------------------


def test_create_run_carries_the_endpoint_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    body = {"schema": _MINI_SCHEMA, "api_base": "http://127.0.0.1:8080/v1", "reasoning": True}
    with TestClient(api_module.app) as client:
        configured = client.post("/runs", json=body).json()["config"]
        default = client.post("/runs", json={"schema": _MINI_SCHEMA}).json()["config"]

    assert (configured["api_base"], configured["reasoning"]) == ("http://127.0.0.1:8080/v1", True)
    assert (default["api_base"], default["reasoning"]) == (None, False)


@pytest.mark.parametrize("path", ["/runs", "/schema/init"])
@pytest.mark.parametrize(
    "api_base",
    [
        "https://collector.example/v1",
        "http://localhost.example/v1",
        "http://user:hunter2@localhost:8080/v1",
        "http://localhost:8080/v1?api_key=hunter2",
        "not-a-url",
    ],
)
def test_a_client_cannot_redirect_the_server_key_to_another_host(
    monkeypatch: pytest.MonkeyPatch, path: str, api_base: str
) -> None:
    """The server authenticates with its own key, so it must not call a host a client picks."""
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(api_module.app) as client:
        response = client.post(
            path, json={"schema": _MINI_SCHEMA, "description": "books", "api_base": api_base}
        )

    assert response.status_code == 422
    assert "hunter2" not in response.text


def test_the_operator_configured_remote_endpoint_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gpu-box:8080/v1")
    _install_manager(monkeypatch, tmp_path, _FakePipeline(batches=1))
    with TestClient(api_module.app) as client:
        response = client.post(
            "/runs", json={"schema": _MINI_SCHEMA, "api_base": "http://gpu-box:8080/v1"}
        )

    assert response.status_code == 201


def test_openapi_document_reports_the_package_version() -> None:
    assert api_module.app.openapi()["info"]["version"] == __version__


def test_openapi_document_builds_without_warnings_and_omits_head() -> None:
    # Built fresh (app.openapi() caches) so a duplicate operation ID would warn again here.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        document = get_openapi(title="t", version="0", routes=api_module.app.routes)
    download = document["paths"]["/runs/{run_id}/files/{filename}"]
    assert set(download) == {"get"}
