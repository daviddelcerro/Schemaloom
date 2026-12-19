"""Built-in schema templates: the single catalog of starting-point schemas.

The YAML files here ship as package data and feed both the UI's template picker (via the
API) and the few-shot examples for LLM schema drafting. Every template must pass
``schemaloom validate``; add a description below when adding a file.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = ["list_templates"]

_TEMPLATES_DIR = Path(__file__).parent

# One line per template; also the catalog order (first entry loads first in the editor).
_DESCRIPTIONS: dict[str, str] = {
    "emails": "two people per row via a != sender constraint, subject and body from an LLM",
    "iot_sensors": "purely structural, no LLM fields — 500 readings from normal/uniform rules",
    "ecommerce_orders": "two relations per row, with a review anchored to the ordered product",
    "tech_support": "a single-line and a multi-line LLM field on the same entity",
    "social_reviews": "a three-entity chain, with LLM text generated at two of its levels",
    "financial_transactions": "a boolean categorical flag next to a single-line LLM memo",
    "soporte_tecnico": "Spanish (es_ES): one schema-wide locale covering every faker field",
    "pedidos_online": "Spanish (es_ES): a review that only exists once the order is delivered",
}


def list_templates() -> list[dict[str, Any]]:
    """Return the built-in templates in catalog order.

    Returns:
        One mapping per template with keys ``name`` (file stem), ``description``, and
        ``content`` (raw YAML text).

    Raises:
        RuntimeError: If shipped files and descriptions disagree (a packaging bug).
    """
    # Copy so a caller mutating the result cannot corrupt the memoised catalog.
    return [dict(template) for template in _load_templates()]


@lru_cache(maxsize=1)
def _load_templates() -> tuple[dict[str, Any], ...]:
    """Read the template files once and memoise the catalog (ordered by ``_DESCRIPTIONS``).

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
            "schema templates are shipped but undescribed in schemaloom.schema.templates: "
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
