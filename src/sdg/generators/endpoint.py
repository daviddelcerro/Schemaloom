"""Where LLM calls go: the default model and the OpenAI-compatible base URL.

One home for the endpoint rules so the run config, the REST layer and the provider cannot
disagree about them. A base URL is configuration, not a secret, and it is echoed back in run
state; :func:`validate_api_base` therefore refuses any URL that could smuggle a credential.
"""

from __future__ import annotations

import os
from ipaddress import ip_address
from typing import Optional
from urllib.parse import urlsplit

DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"

# litellm's own names for the OpenAI base URL, in the order litellm reads them.
API_BASE_ENV_VARS = ("OPENAI_BASE_URL", "OPENAI_API_BASE")

_OPENAI_HOST = "api.openai.com"


class MissingEndpointError(ValueError):
    """The default open-weights model was selected but no server was named to serve it."""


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
        provider: The ``litellm`` provider name.
        api_base: An explicitly configured URL, which wins over the environment.

    Returns:
        The explicit URL, else (for ``openai``) the first set variable of
        :data:`API_BASE_ENV_VARS`, else ``None``.
    """
    if api_base:
        return api_base
    if provider != "openai":
        return None
    return next((value for name in API_BASE_ENV_VARS if (value := os.environ.get(name))), None)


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
