"""Tests for :mod:`schemaloom.generators.endpoint` — where LLM calls are allowed to go."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from schemaloom.generators.endpoint import (
    API_BASE_ENV_VARS,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    MissingEndpointError,
    is_loopback,
    is_self_hosted_openai,
    load_env_file,
    require_endpoint,
    resolve_api_base,
    validate_api_base,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in API_BASE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_validate_api_base_blank_is_none(blank: str | None) -> None:
    assert validate_api_base(blank) is None


@pytest.mark.parametrize(
    "given, expected",
    [
        ("http://localhost:8080/v1", "http://localhost:8080/v1"),
        ("  http://localhost:8080/v1  ", "http://localhost:8080/v1"),
        ("\thttps://host/v1\n", "https://host/v1"),
    ],
)
def test_validate_api_base_strips_whitespace(given: str, expected: str) -> None:
    assert validate_api_base(given) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "localhost:8080",
        "ftp://host/v1",
        "http://",
        "http://[bad",
    ],
)
def test_validate_api_base_rejects_unusable_urls(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_api_base(bad)


@pytest.mark.parametrize(
    "secret",
    [
        "http://user:hunter2@host/v1",
        "http://host/v1?key=hunter2",
        "http://host/v1#hunter2",
    ],
)
def test_validate_api_base_rejects_secrets_without_echoing_them(secret: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        validate_api_base(secret)
    assert "hunter2" not in str(excinfo.value)


def test_resolve_api_base_prefers_explicit_url_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://env-host/v1")
    assert resolve_api_base("openai", "http://explicit-host/v1") == "http://explicit-host/v1"


def test_resolve_api_base_prefers_openai_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "http://api-base-host/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://base-url-host/v1")
    assert resolve_api_base("openai") == "http://base-url-host/v1"


def test_resolve_api_base_uses_openai_api_base_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "http://api-base-host/v1")
    assert resolve_api_base("openai") == "http://api-base-host/v1"


def test_resolve_api_base_ignores_env_for_other_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://base-url-host/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "http://api-base-host/v1")
    assert resolve_api_base("anthropic") is None


def test_resolve_api_base_treats_empty_env_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("OPENAI_API_BASE", "")
    assert resolve_api_base("openai") is None


@pytest.mark.parametrize(
    "provider, api_base, expected",
    [
        ("openai", "http://localhost:8080/v1", True),
        ("openai", None, False),
        ("openai", "https://api.openai.com/v1", False),
        ("ollama", "http://localhost:11434", False),
    ],
)
def test_is_self_hosted_openai(provider: str, api_base: str | None, expected: bool) -> None:
    assert is_self_hosted_openai(provider, api_base) is expected


@pytest.mark.parametrize(
    "api_base, expected",
    [
        ("http://localhost:1/v1", True),
        ("http://127.0.0.1:1/v1", True),
        ("http://127.8.8.8/v1", True),
        ("http://[::1]:1/v1", True),
        ("http://localhost.example/v1", False),
        ("http://192.168.1.5/v1", False),
        ("https://api.openai.com/v1", False),
    ],
)
def test_is_loopback(api_base: str, expected: bool) -> None:
    assert is_loopback(api_base) is expected


def test_require_endpoint_raises_without_url() -> None:
    with pytest.raises(MissingEndpointError) as excinfo:
        require_endpoint(DEFAULT_PROVIDER, DEFAULT_MODEL, None)
    assert "--api-base" in str(excinfo.value)


def test_require_endpoint_raises_for_openai_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(MissingEndpointError):
        require_endpoint(DEFAULT_PROVIDER, DEFAULT_MODEL, None)


def test_require_endpoint_accepts_explicit_local_url() -> None:
    require_endpoint(DEFAULT_PROVIDER, DEFAULT_MODEL, "http://localhost:8080/v1")


def test_require_endpoint_accepts_env_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8080/v1")
    require_endpoint(DEFAULT_PROVIDER, DEFAULT_MODEL, None)


def test_require_endpoint_accepts_other_model() -> None:
    require_endpoint("openai", "gpt-4o-mini", None)


def test_ollama_base_url_comes_from_its_own_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://not-this-one/v1")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://gpu-box:11434")

    assert resolve_api_base("ollama") == "http://gpu-box:11434"


def test_env_file_sets_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "environ", {"ALREADY": "kept", "EMPTY": ""})
    (tmp_path / ".env").write_text(
        "\ufeff# comment\n"
        "PLAIN=value\n"
        "export EXPORTED = spaced \n"
        'QUOTED="a # b"  # trailing\n'
        "COMMENTED=abc # note\n"
        "HASH=abc#def\n"
        "BLANK=   # nothing\n"
        "ALREADY=replaced\n"
        "EMPTY=replaced\n"
        "not a variable\n",
        encoding="utf-8",
    )

    load_env_file(tmp_path / ".env")

    assert os.environ == {
        "PLAIN": "value",
        "EXPORTED": "spaced",
        "QUOTED": "a # b",
        "COMMENTED": "abc",
        "HASH": "abc#def",
        "BLANK": "",
        "ALREADY": "kept",
        "EMPTY": "",
    }


def test_a_missing_env_file_is_fine(tmp_path: Path) -> None:
    load_env_file(tmp_path / "absent")
