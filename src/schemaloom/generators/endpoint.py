"""Where LLM calls go: the default model, the known providers and their base URLs.

One home for the endpoint rules so the run config, the REST layer and the provider cannot
disagree about them. A base URL is configuration, not a secret, and it is echoed back in run
state; :func:`validate_api_base` therefore refuses any URL that could smuggle a credential.
Keys are read from the environment at call time and returned only to the HTTP client.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"

# Environment names for the OpenAI base URL, in the order they are read.
API_BASE_ENV_VARS = ("OPENAI_BASE_URL", "OPENAI_API_BASE")

_OPENAI_HOST = "api.openai.com"


@dataclass(frozen=True)
class ProviderInfo:
    """What is needed to call one provider.

    Attributes:
        default_base: Base URL used when none is configured.
        key_env_vars: Environment variables that may hold the key, in reading order.
        base_env_vars: Environment variables that may hold the base URL, in reading order.
        key_required: Whether a call without a key is pointless.
    """

    default_base: str
    key_env_vars: tuple[str, ...]
    base_env_vars: tuple[str, ...] = ()
    key_required: bool = True


PROVIDERS = {
    "openai": ProviderInfo(
        default_base=f"https://{_OPENAI_HOST}/v1",
        key_env_vars=("OPENAI_API_KEY",),
        base_env_vars=API_BASE_ENV_VARS,
    ),
    "anthropic": ProviderInfo(
        default_base="https://api.anthropic.com/v1",
        key_env_vars=("ANTHROPIC_API_KEY",),
    ),
    "gemini": ProviderInfo(
        default_base="https://generativelanguage.googleapis.com/v1beta/openai",
        key_env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    ),
    "ollama": ProviderInfo(
        default_base="http://localhost:11434",
        key_env_vars=("OLLAMA_API_KEY",),
        base_env_vars=("OLLAMA_API_BASE",),
        key_required=False,
    ),
}


class MissingEndpointError(ValueError):
    """A call cannot be made: no server for the default model, no key, or no such provider."""


def load_env_file(path: Path = Path(".env")) -> None:
    """Set variables from a ``.env`` file in the working directory, if there is one.

    Variables already set are never overridden, not even when empty. Lines that are not
    ``NAME=value`` are skipped without being quoted anywhere, since they may hold a secret.

    Args:
        path: The file to read.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return
    for line in text.splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        name = name.strip()
        if not separator or not name.isidentifier():
            continue
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1 : value.index(value[0], 1)]
        else:
            # An unquoted value ends where a comment starts.
            value = "" if value.startswith("#") else value.split(" #", 1)[0].rstrip()
        if "\0" not in value:
            os.environ.setdefault(name, value)


def provider_info(provider: str) -> ProviderInfo:
    """Return how to call ``provider``.

    Raises:
        MissingEndpointError: If the provider is not one of :data:`PROVIDERS`.
    """
    info = PROVIDERS.get(provider)
    if info is None:
        raise MissingEndpointError(
            f"unknown provider {provider!r}; use one of {', '.join(PROVIDERS)}. Any server that "
            f"speaks the OpenAI API works as 'openai' with its own base URL"
        )
    return info


def resolve_api_key(provider: str, api_base: Optional[str]) -> Optional[str]:
    """Return the provider's key from the environment, or ``None`` where none is needed.

    Args:
        provider: A name in :data:`PROVIDERS`.
        api_base: The resolved base URL; a self-hosted server may not check keys.

    Raises:
        MissingEndpointError: If a required key is unset, or cannot be sent as a header.
            The message names the variable, never its value.
    """
    info = provider_info(provider)
    for name in info.key_env_vars:
        key = os.environ.get(name, "").strip()
        if not key:
            continue
        # Checked here because an HTTP client would quote the rejected header, key included.
        if not (key.isascii() and key.isprintable()):
            raise MissingEndpointError(f"{name} holds characters that cannot be part of a key")
        return key
    if info.key_required and not is_self_hosted_openai(provider, api_base):
        raise MissingEndpointError(
            f"no API key for provider {provider!r}; set {info.key_env_vars[0]} in the environment"
        )
    return None


def validate_api_base(api_base: Optional[str]) -> Optional[str]:
    """Return ``api_base`` stripped, or ``None`` when blank, rejecting unusable URLs.

    Args:
        api_base: The base URL of an LLM endpoint, e.g. ``"http://localhost:8080/v1"``.

    Returns:
        The cleaned URL, or ``None`` if none was given.

    Raises:
        ValueError: If it is not an http(s) URL, or carries credentials, a query or a
            fragment. The message never repeats the URL, which may contain a secret.
    """
    cleaned = (api_base or "").strip()
    if not cleaned:
        return None
    try:
        parts = urlsplit(cleaned)
        usable = parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        usable = False
    if not usable:
        raise ValueError("api_base must be an http(s) URL such as http://localhost:8080/v1")
    if "@" in parts.netloc or parts.query or parts.fragment:
        raise ValueError(
            "api_base must not carry credentials, a query string or a fragment; "
            "provider keys come from environment variables only"
        )
    return cleaned


def resolve_api_base(provider: str, api_base: Optional[str] = None) -> Optional[str]:
    """Return the base URL a call will use, or ``None`` for the provider's own endpoint.

    Args:
        provider: The provider name.
        api_base: An explicitly configured URL, which wins over the environment.

    Returns:
        The explicit URL, else the first set variable among the provider's
        ``base_env_vars``, else ``None``.
    """
    if api_base:
        return api_base
    info = PROVIDERS.get(provider)
    names = info.base_env_vars if info else ()
    return next((value for name in names if (value := os.environ.get(name))), None)


def is_self_hosted_openai(provider: str, api_base: Optional[str]) -> bool:
    """Whether a call targets an OpenAI-*compatible* server rather than OpenAI itself."""
    return (
        provider == "openai"
        and api_base is not None
        and urlsplit(api_base).hostname != _OPENAI_HOST
    )


def is_loopback(api_base: str) -> bool:
    """Whether ``api_base`` names this machine."""
    host = urlsplit(api_base).hostname or ""
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def require_endpoint(provider: str, model: str, api_base: Optional[str]) -> None:
    """Fail early when the default model has no server to run on.

    Without this the call would go to OpenAI, which does not serve the model, and every row
    would exhaust its retries on an error that never mentions the missing URL.

    Raises:
        MissingEndpointError: If the default provider/model pair has no base URL.
    """
    if (provider, model) != (DEFAULT_PROVIDER, DEFAULT_MODEL):
        return
    if is_self_hosted_openai(provider, resolve_api_base(provider, api_base)):
        return
    raise MissingEndpointError(
        f"the default model {DEFAULT_MODEL!r} runs on an OpenAI-compatible server, but no "
        f"base URL is configured; set the API base URL (--api-base / api_base) or "
        f"{API_BASE_ENV_VARS[0]}, or choose another provider and model"
    )
