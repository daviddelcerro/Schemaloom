"""Built-in schema templates: the single catalog of starting-point schemas.

The template YAML files live in this package and are shipped as package data. They are the one
source of truth for every consumer: the web UI's template picker (through the API) and the
few-shot examples used when an LLM drafts a schema from a natural-language description.

Templates are *starting points*, not grammar: the DSL catalog (``GET /schema/dsl``) describes
the grammar, this package holds example schemas that exercise it. Every template must pass
``sdg validate`` — keep it that way when editing one, and add a description below when adding
a file.

The loader lives in the package ``__init__`` (rather than a sibling ``templates.py`` module,
which would collide with this package name) so the YAML files sit next to the only code that
reads them.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = ["list_templates"]

_TEMPLATES_DIR = Path(__file__).parent

# Descriptions and catalog order in one place: one line per template, naming the DSL features it
# demonstrates. The order is the order consumers present them in; the first entry is the schema
# the editor loads on first render.
_DESCRIPTIONS: dict[str, str] = {
    "emails": "two people per row via a != sender constraint, subject and body from an LLM",
    "iot_sensors": "purely structural, no LLM fields — 500 readings from normal/uniform rules",
    "ecommerce_orders": "two relations per row, with a review anchored to the ordered product",
    "tech_support": "a single-line and a multi-line LLM field on the same entity",
    "social_reviews": "a three-entity chain, with LLM text generated at two of its levels",
    "financial_transactions": "a boolean categorical flag next to a single-line LLM memo",
}


def list_templates() -> list[dict[str, Any]]:
    """Return the built-in schema templates, in catalog order.

    Returns:
        One mapping per template, each with keys ``name`` (the file stem, e.g.
        ``"iot_sensors"``), ``description`` (a one-line summary of the DSL features the
        template demonstrates), and ``content`` (the raw YAML text, ready to hand to an
        editor as-is or to :func:`~sdg.schema.loader.load_schema` after writing it out).

    Raises:
        RuntimeError: If the shipped template files and their descriptions disagree — a
            packaging bug, never a user error.
    """
    # Copy so a caller mutating the returned mappings cannot corrupt the memoised catalog.
    return [dict(template) for template in _load_templates()]


@lru_cache(maxsize=1)
def _load_templates() -> tuple[dict[str, Any], ...]:
    """Read the template files once and memoise the catalog.

    Templates are package data: static per backend build, never request state. Like the DSL
    catalog served by the API, they are therefore read a single time and cached for the
    lifetime of the process.

    Returns:
        The catalog as an immutable tuple, ordered as declared by ``_DESCRIPTIONS``.

    Raises:
        RuntimeError: If a described template has no file, or a file has no description.
    """
    on_disk = {path.stem: path for path in sorted(_TEMPLATES_DIR.glob("*.yaml"))}

    missing = sorted(set(_DESCRIPTIONS) - set(on_disk))
    if missing:
        raise RuntimeError(
            "schema templates are described but not shipped: "
            + ", ".join(f"{name}.yaml" for name in missing)
        )
    undescribed = sorted(set(on_disk) - set(_DESCRIPTIONS))
    if undescribed:
        raise RuntimeError(
            "schema templates are shipped but undescribed in sdg.schema.templates: "
            + ", ".join(f"{name}.yaml" for name in undescribed)
        )

    return tuple(
        {
            "name": name,
            "description": description,
            "content": on_disk[name].read_text(encoding="utf-8"),
        }
        for name, description in _DESCRIPTIONS.items()
    )
