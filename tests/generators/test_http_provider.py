"""Tests for :class:`HTTPProvider`: the requests it sends and how it reads the answers.

Every request goes to a stub transport, so nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from schemaloom.generators.endpoint import PROVIDERS, MissingEndpointError
from schemaloom.generators.llm import (
    HTTPProvider,
    LLMGenerationConfig,
    LLMGenerationError,
    ProviderRequestError,
    SemanticGenerator,
)
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema_from_dict

_LOCAL = "http://localhost:8080/v1"
_KEY = "sk-secret-value-123"

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start with every key set and no base URL configured."""
    for info in PROVIDERS.values():
        for name in (*info.key_env_vars, *info.base_env_vars):
            monkeypatch.delenv(name, raising=False)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, _KEY)


def _chat(text: Any = "ok") -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def _message(*blocks: dict[str, Any], stop_reason: str = "end_turn") -> httpx.Response:
    return httpx.Response(200, json={"content": list(blocks), "stop_reason": stop_reason})


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _call(response: httpx.Response | Handler, **kwargs: Any) -> tuple[str, list[httpx.Request]]:
    """Run one call against a stub; return the text and every request that was sent."""
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return response(request) if callable(response) else response

    provider = HTTPProvider(httpx.MockTransport(handle))
    return asyncio.run(provider.generate("hi", **{"model": "m", **kwargs})), sent


def _body(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


# ---------------------------------------------------------------------------
# Where requests go and what they carry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "url"),
    [
        ({"provider": "openai"}, "https://api.openai.com/v1/chat/completions"),
        ({"provider": "openai", "api_base": _LOCAL}, f"{_LOCAL}/chat/completions"),
        ({"provider": "openai", "api_base": f"{_LOCAL}/"}, f"{_LOCAL}/chat/completions"),
        (
            {"provider": "gemini"},
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        ({"provider": "ollama"}, "http://localhost:11434/v1/chat/completions"),
        (
            {"provider": "ollama", "api_base": "http://box:11434/v1"},
            "http://box:11434/v1/chat/completions",
        ),
    ],
)
def test_openai_format_endpoints(kwargs: dict[str, Any], url: str) -> None:
    text, [request] = _call(_chat("generated"), **kwargs)

    assert text == "generated"
    assert str(request.url) == url


def test_openai_format_request() -> None:
    _, [request] = _call(_chat(), provider="openai", system="Be terse.", temperature=0.3)

    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert _body(request) == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "hi"},
        ],
        "temperature": 0.3,
    }


def test_no_system_argument_means_no_system_message() -> None:
    _, [request] = _call(_chat())

    assert _body(request)["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "base", [None, "https://api.anthropic.com", "https://api.anthropic.com/v1"]
)
def test_anthropic_request(base: str | None) -> None:
    _, [request] = _call(
        _message(_text("ok")),
        provider="anthropic",
        api_base=base,
        system="Be terse.",
        temperature=0.7,
    )

    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == _KEY
    assert request.headers["anthropic-version"] == "2026-10-21"
    assert "authorization" not in request.headers
    body = _body(request)
    assert body.pop("max_tokens") > 0
    # No temperature: that API version rejects any value.
    assert body == {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "system": "Be terse.",
    }


def test_anthropic_thinking_is_left_out_of_the_text() -> None:
    answer = _message({"type": "thinking", "thinking": "hmm"}, _text("The "), _text("answer."))

    assert _call(answer, provider="anthropic")[0] == "The answer."


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_a_text_anthropic_cut_short_is_a_failure(stop_reason: str) -> None:
    with pytest.raises(LLMGenerationError, match=stop_reason):
        _call(_message(_text("Half a"), stop_reason=stop_reason), provider="anthropic")


# ---------------------------------------------------------------------------
# Reasoning
# ---------------------------------------------------------------------------


def test_reasoning_is_switched_off_on_a_self_hosted_endpoint() -> None:
    _, [request] = _call(_chat(), api_base=_LOCAL, reasoning=False)

    assert _body(request)["chat_template_kwargs"] == {"enable_thinking": False}


def test_base_url_from_the_environment_also_gets_the_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", _LOCAL)
    _, [request] = _call(_chat(), reasoning=False)

    assert str(request.url).startswith(_LOCAL)
    assert "chat_template_kwargs" in _body(request)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider": "openai", "api_base": _LOCAL, "reasoning": True},
        {"provider": "openai", "api_base": _LOCAL},
        {"provider": "openai", "reasoning": False},
        {"provider": "openai", "api_base": "https://api.openai.com/v1", "reasoning": False},
        {"provider": "gemini", "reasoning": False},
        {"provider": "ollama", "reasoning": False},
    ],
)
def test_the_switch_is_never_sent_where_it_does_not_belong(kwargs: dict[str, Any]) -> None:
    """Hosted providers reject unknown parameters, so a stray switch would fail every row."""
    _, [request] = _call(_chat(), **kwargs)

    assert set(_body(request)) == {"model", "messages"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>plan it</think>\n\nThe answer.", "The answer."),
        ("<Thinking>\nline one\nline two\n</Thinking>The answer.", "The answer."),
        ("plan it\n</think>\n\nThe answer.", "The answer."),
        ("<think>ran out of tokens", ""),
        ("  No reasoning here.\n", "  No reasoning here.\n"),
        ("I think < 3 options remain.", "I think < 3 options remain."),
    ],
)
def test_reasoning_blocks_are_removed_from_the_answer(raw: str, expected: str) -> None:
    assert _call(_chat(raw))[0] == expected


def test_an_answer_that_is_only_reasoning_is_retried() -> None:
    """Nothing left after clean-up is a blank completion, so the retry path handles it."""
    answers = iter(["<think>never finished", "<think>ok</think>A clean value."])
    provider = HTTPProvider(httpx.MockTransport(lambda request: _chat(next(answers))))
    schema = load_schema_from_dict(
        {
            "name": "s",
            "entities": {
                "item": {
                    "count": 1,
                    "fields": {
                        "id": {"generation_type": "faker", "provider": "uuid4"},
                        "text": {
                            "generation_type": "llm",
                            "prompt": "About {id}",
                            "context": ["id"],
                        },
                    },
                }
            },
        }
    )
    config = LLMGenerationConfig(
        provider="openai", model="m", max_retries=1, retry_base_delay_seconds=0
    )
    rows = asyncio.run(
        SemanticGenerator(schema, config, provider).generate_all(
            StructuralGenerator(schema).generate_all()
        )
    )

    assert rows["item"][0]["text"] == "A clean value."


# ---------------------------------------------------------------------------
# Temperature
# ---------------------------------------------------------------------------


def _no_temperature(request: httpx.Request) -> httpx.Response:
    if "temperature" in _body(request):
        return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature'"}})
    return _chat("fine")


def test_a_model_that_rejects_temperature_is_called_without_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sent: list[bool] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append("temperature" in _body(request))
        return _no_temperature(request)

    provider = HTTPProvider(httpx.MockTransport(handle))

    async def twice() -> list[str]:
        return [await provider.generate("hi", model="m", temperature=0.7) for _ in range(2)]

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(twice()) == ["fine", "fine"]

    assert sent == [True, False, False]  # learned once, not per call
    assert [r.levelname for r in caplog.records if "temperature" in r.message] == ["WARNING"]


def test_any_other_bad_request_is_not_repeated() -> None:
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(400, json={"error": {"message": "prompt too long"}})

    with pytest.raises(ProviderRequestError, match="prompt too long"):
        _call(handle, temperature=0.7)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_an_http_error_reports_status_and_wait() -> None:
    with pytest.raises(ProviderRequestError) as excinfo:
        _call(httpx.Response(429, text="slow down", headers={"retry-after": "12"}))

    assert excinfo.value.status == 429
    assert excinfo.value.retry_after_seconds == 12.0
    assert not excinfo.value.is_permanent


def test_each_call_makes_a_single_request() -> None:
    """Retries belong to the caller; hidden ones multiply the configured timeout."""
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503)

    with pytest.raises(ProviderRequestError):
        _call(handle)
    assert len(calls) == 1


def test_the_timeout_covers_the_whole_call() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return _chat()

    provider = HTTPProvider(httpx.MockTransport(slow))
    with pytest.raises(ProviderRequestError, match="no answer within 0.01 seconds"):
        asyncio.run(provider.generate("hi", model="m", timeout=0.01))


def test_an_unreachable_server_is_named() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderRequestError, match="could not reach localhost: ConnectError"):
        _call(refuse, api_base=_LOCAL)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>login</html>"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json=["nope"]),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
    ],
)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_an_unusable_answer_is_a_generation_error(response: httpx.Response, provider: str) -> None:
    with pytest.raises(LLMGenerationError):
        _call(response, provider=provider)


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
@pytest.mark.parametrize("status", [400, 401, 403, 500])
def test_a_key_the_server_echoes_never_reaches_the_error(provider: str, status: int) -> None:
    with pytest.raises(ProviderRequestError) as excinfo:
        _call(httpx.Response(status, text=f"bad key {_KEY}"), provider=provider)

    assert _KEY not in str(excinfo.value)


@pytest.mark.parametrize("bad", ["sk-sec\nret", "sk-sécret"])
def test_a_key_that_cannot_be_a_header_is_not_quoted(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", bad)
    with pytest.raises(MissingEndpointError) as excinfo:
        _call(_chat())

    assert "OPENAI_API_KEY" in str(excinfo.value)
    assert "sk-" not in str(excinfo.value)


def test_a_trailing_newline_in_a_key_is_harmless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", f"{_KEY}\n")
    _, [request] = _call(_chat())

    assert request.headers["authorization"] == f"Bearer {_KEY}"


def test_a_redirect_is_not_followed() -> None:
    """Following it would hand the key to whatever host the answer names."""
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(307, headers={"location": "https://elsewhere.example/v1"})

    with pytest.raises(ProviderRequestError, match="HTTP 307"):
        _call(handle)
    assert len(calls) == 1


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_a_missing_key_is_reported_before_any_request(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = PROVIDERS[provider].key_env_vars[0]
    monkeypatch.delenv(name)

    with pytest.raises(MissingEndpointError, match=name):
        HTTPProvider().require_endpoint(provider, "some-model", None)


@pytest.mark.parametrize("kwargs", [{"provider": "ollama"}, {"api_base": _LOCAL}])
def test_a_server_of_your_own_needs_no_key(
    kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY")
    _, [request] = _call(_chat(), **kwargs)

    assert "authorization" not in request.headers


def test_an_unknown_provider_lists_the_known_ones() -> None:
    with pytest.raises(MissingEndpointError, match="openai, anthropic, gemini, ollama"):
        HTTPProvider().require_endpoint("mistral", "m", None)


def test_calls_inside_the_context_share_one_client_and_later_ones_still_work() -> None:
    provider = HTTPProvider(httpx.MockTransport(lambda request: _chat("ok")))

    async def run() -> None:
        async with provider:
            client = provider._client
            assert client is not None
            for _ in range(2):
                assert await provider.generate("hi", model="m", api_base=_LOCAL) == "ok"
                assert provider._client is client
        assert client.is_closed
        assert await provider.generate("hi", model="m", api_base=_LOCAL) == "ok"

    asyncio.run(run())
