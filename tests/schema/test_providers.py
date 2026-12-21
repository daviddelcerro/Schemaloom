"""Tests for looking up Faker providers and locales when a schema loads."""

from __future__ import annotations

import pytest

from schemaloom.schema.providers import locale_error, provider_error
from schemaloom.schema.types import _FAKER_PROVIDER_TYPES


@pytest.mark.parametrize("locale", [None, "es_ES"])
def test_every_provider_with_a_known_type_is_accepted(locale: str | None) -> None:
    assert [name for name in _FAKER_PROVIDER_TYPES if provider_error(name, locale)] == []


def test_an_unknown_provider_is_reported_with_the_closest_name() -> None:
    error = provider_error("first_nam", None)
    assert error == "unknown Faker provider 'first_nam'; did you mean 'first_name'?"
    # Nothing close enough to suggest.
    assert provider_error("car_provider", None) == "unknown Faker provider 'car_provider'"


@pytest.mark.parametrize("name", ["seed_instance", "add_provider", "unique", "random", "__init__"])
def test_faker_methods_that_are_not_providers_are_rejected(name: str) -> None:
    assert "unknown Faker provider" in (provider_error(name, None) or "")


def test_a_provider_that_needs_arguments_is_rejected() -> None:
    assert "needs arguments" in (provider_error("enum", None) or "")


def test_locales_are_looked_up_in_faker() -> None:
    assert locale_error("es_ES") is None
    assert "unknown Faker locale 'xx_XX'" in (locale_error("xx_XX") or "")
