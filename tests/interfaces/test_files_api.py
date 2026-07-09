"""Tests for the run output-file endpoints (``GET /runs/{id}/files[/{filename}]``).

Uses a fake pipeline that writes real files into the run's output directory, then drives
the endpoints through the HTTP boundary: listing (with ``run_status``), download, unknown
run, and a path-traversal attempt that must return ``404`` and never the target file.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

import sdg.interfaces.api as api_module
from sdg.pipeline import GenerationSummary, ProgressEvent
from sdg.runs import RunManager

_SCHEMA: dict[str, Any] = {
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


class _FileWritingPipeline:
    """Fake pipeline that writes two output files, so the file endpoints have something."""

    def __call__(
        self,
        schema_path: Any,
        output_dir: Any,
        *,
        progress: Callable[[ProgressEvent], None],
        cancel_check: Callable[[], bool],
        **kwargs: Any,
    ) -> GenerationSummary:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "user.jsonl").write_text('{"user_id": "u1"}\n', encoding="utf-8")
        (out / "post.jsonl").write_text('{"post_id": "p1"}\n', encoding="utf-8")
        return GenerationSummary(
            output_dir=out,
            rows_requested={"user": 1, "post": 1},
            rows_per_entity={"user": 1, "post": 1},
        )


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Install a manager backed by the file-writing fake pipeline."""
    manager = RunManager(pipeline_runner=_FileWritingPipeline(), output_root=tmp_path)
    monkeypatch.setattr(api_module, "manager", manager)


def _start_completed_run(client: TestClient) -> str:
    body = {
        "schema": _SCHEMA,
        "rows": {"user": 1, "post": 1},
        "provider": "openai",
        "model": "gpt-4o-mini",
        "output_format": "jsonl",
    }
    run_id = client.post("/runs", json=body).json()["id"]
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if client.get(f"/runs/{run_id}").json()["status"] in {"completed", "failed", "cancelled"}:
            return run_id
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_list_files_returns_entries_and_run_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, tmp_path)
    with TestClient(api_module.app) as client:
        run_id = _start_completed_run(client)
        response = client.get(f"/runs/{run_id}/files")

    assert response.status_code == 200
    body = response.json()
    assert body["run_status"] == "completed"
    by_name = {f["filename"]: f for f in body["files"]}
    assert set(by_name) == {"user.jsonl", "post.jsonl"}
    assert by_name["user.jsonl"]["entity"] == "user"
    assert by_name["user.jsonl"]["size_bytes"] > 0


def test_download_file_streams_content(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install(monkeypatch, tmp_path)
    with TestClient(api_module.app) as client:
        run_id = _start_completed_run(client)
        response = client.get(f"/runs/{run_id}/files/user.jsonl")
        # The frontend probes with HEAD before downloading; it must be allowed (not 405).
        head = client.head(f"/runs/{run_id}/files/user.jsonl")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    # Parse rather than byte-compare: the OS text layer may have written CRLF line endings.
    assert json.loads(response.text.strip()) == {"user_id": "u1"}
    assert head.status_code == 200


def test_list_files_unknown_run_is_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install(monkeypatch, tmp_path)
    with TestClient(api_module.app) as client:
        assert client.get("/runs/nope/files").status_code == 404
        assert client.get("/runs/nope/files/user.jsonl").status_code == 404


def test_download_unknown_filename_is_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install(monkeypatch, tmp_path)
    with TestClient(api_module.app) as client:
        run_id = _start_completed_run(client)
        assert client.get(f"/runs/{run_id}/files/nope.jsonl").status_code == 404


def test_path_traversal_attempt_is_404_and_leaks_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, tmp_path)
    # A secret sibling file outside the run's own output dir (under the shared output_root).
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")

    with TestClient(api_module.app) as client:
        run_id = _start_completed_run(client)
        for attempt in [
            "../secret.txt",
            "..%2fsecret.txt",
            "..%2F..%2Fsecret.txt",
            "%2e%2e%2fsecret.txt",
        ]:
            response = client.get(f"/runs/{run_id}/files/{attempt}")
            assert response.status_code == 404, attempt
            assert "TOP SECRET" not in response.text
