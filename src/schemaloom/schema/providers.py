"""Checks that a Faker provider and a locale exist, for schema validation.

They are open lists that depend on the installed Faker, so they are looked up there instead of
being written down here.
"""

from __future__ import annotations

import difflib
import inspect
from functools import lru_cache
from typing import Optional

from faker import Faker
from faker.generator import Generator


@lru_cache(maxsize=32)
def _faker(locale: Optional[str]) -> Optional[Faker]:
    """Return a Faker for ``locale``, or ``None`` if Faker does not have it.

    Only read from, so sharing it does not affect the values of any run.
    """
    try:
        return Faker(locale) if locale else Faker()
    except (AttributeError, ValueError, ModuleNotFoundError):
        return None


def locale_error(locale: str) -> Optional[str]:
    """Return why ``locale`` cannot be used, or ``None`` if it can."""
    if _faker(locale) is not None:
        return None
    return f"unknown Faker locale {locale!r}; use one such as 'en_US' or 'es_ES'"


def provider_error(provider: str, locale: Optional[str]) -> Optional[str]:
    """Return why a ``faker`` field cannot use ``provider``, or ``None`` if it can.

    Args:
        provider: The provider's name.
        locale: The locale the field uses, which must exist. Some providers are not in all.
    """
    fake = _faker(locale)
    assert fake is not None
    names = _provider_names(fake)
    if provider not in names:
        close = difflib.get_close_matches(provider, sorted(names), n=1, cutoff=0.8)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        where = f" for locale {locale!r}" if locale else ""
        return f"unknown Faker provider {provider!r}{where}{hint}"
    try:
        inspect.signature(getattr(fake, provider)).bind()
    except TypeError as exc:
        return f"Faker provider {provider!r} needs arguments, which a schema cannot give ({exc})"
    return None


def _provider_names(fake: Faker) -> set[str]:
    """Return the names of the methods that Faker's providers add, not its own."""
    generator = fake.factories[0]
    return {
        name
        for source in generator.get_providers()
        for name in dir(source)
        if not name.startswith("_")
        and not hasattr(Generator, name)
        and callable(getattr(generator, name, None))
    }
