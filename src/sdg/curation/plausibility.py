"""Is this row *possible*? A batch-level look at the structural columns of a row.

The other curation gates judge one generated ``llm`` value at a time; nothing looks at a
row as a whole. So a schema can happily produce a ``studio`` flat of 236 m² with four
bedrooms, or a candidate with ten years of experience applying at ``junior`` level: every
field is legal on its own, the combination is not. Faker and the distributions have no
domain knowledge to notice, and the ``llm`` text written afterwards tends to *rationalise*
the contradiction rather than expose it.

This gate asks a model the one question that needs domain knowledge — "which of these rows
could not exist?" — once per batch, over the whole row: structural columns plus the opening
of each generated text (truncated, since the first line is enough to see what it claims).
It runs after curation, on the rows that are about to ship, so it also catches a generated
field contradicting its own row — an issue marked ``open`` carrying a resolution note.

It **reports, never rejects**. Re-drawing a row would break the seed's reproducibility
guarantee, and the run's own contract is that curation regenerates only the ``llm`` part.
The findings land in the run summary so the schema, which is where the real fix lives, can
be corrected. A gate that costs one call per batch and cannot fail the run: parsing is
defensive throughout, and anything unexpected yields no findings rather than an error.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional

from ..generators.llm import LLMGenerationConfig, LLMProvider, LiteLLMProvider

_logger = logging.getLogger(__name__)

# Opaque identifiers carry no domain meaning and would be most of the prompt's tokens.
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

# Enough of a generated paragraph to see what it claims, not enough to pay for it twice.
_MAX_CELL_CHARS = 160

_SYSTEM_PROMPT = (
    "You audit synthetic datasets for combinations that could not exist in reality. "
    "You are precise and conservative: you only report a row when the combination is "
    "genuinely impossible or wildly implausible, never merely unusual."
)

_INSTRUCTIONS = """\
Below is a batch of rows from the "{entity}" table of a synthetic dataset{schema_hint}.
Each row is numbered. Every value is individually valid; what may not be valid is how the \
values of one row combine.

Report ONLY rows whose combination could not exist in reality, or is so implausible that a \
reader would call the dataset broken. Examples of what counts: a category that contradicts \
a count or a size, a magnitude that contradicts a severity or a level, two fields that \
cannot both be true of the same thing. What does NOT count: a value merely being rare, \
unusual, extreme, or not to your taste; anything you would have to guess at.

Group rows that share the same problem into one finding.

Output ONLY a JSON array, no prose and no code fence. Each element:
  {{"rows": [1, 4], "columns": ["type", "rooms"], "reason": "a studio cannot have 4 bedrooms"}}
Output [] when every row is possible.

ROWS:
{table}
"""


@dataclass(frozen=True)
class PlausibilityFinding:
    """One implausible combination found in a batch.

    Attributes:
        entity: The entity the rows belong to.
        rows: Row positions within the entity (0-based, counted across the whole run).
        columns: The columns whose combination is implausible; empty when unstated.
        reason: The model's stated reason, in its own words.
    """

    entity: str
    rows: tuple[int, ...]
    columns: tuple[str, ...]
    reason: str


class PlausibilityChecker(ABC):
    """Interface for a whole-row plausibility check over a batch."""

    @abstractmethod
    async def check(
        self, entity: str, rows: Sequence[dict[str, Any]], *, start_index: int = 0
    ) -> list[PlausibilityFinding]:
        """Return the implausible combinations found in ``rows``.

        Args:
            entity: The entity these rows belong to.
            rows: The batch's structurally generated rows (``llm`` fields still ``None``).
            start_index: Position of ``rows[0]`` within the entity, so reported positions
                are run-wide rather than batch-local.

        Returns:
            One finding per distinct problem; empty when nothing is implausible.
        """


def _cell(value: Any) -> str:
    """Render a value for the prompt table: dates shortened, long text truncated.

    Generated free text is truncated hard: the opening is enough to tell whether it
    contradicts its own row, and sending it whole would make the audit cost more than the
    generation it is auditing.
    """
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).replace("\n", " ")
    return text if len(text) <= _MAX_CELL_CHARS else text[:_MAX_CELL_CHARS] + "..."


def _meaningful_columns(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Return the columns worth auditing: drop unfilled ``llm`` fields and opaque ids."""
    columns = []
    for name in rows[0]:
        values = [row.get(name) for row in rows]
        if all(v is None for v in values):  # llm fields, not generated yet
            continue
        if all(isinstance(v, str) and _UUID.match(v) for v in values if v is not None):
            continue
        columns.append(name)
    return columns


def build_prompt(entity: str, rows: Sequence[dict[str, Any]], *, schema_name: str = "") -> str:
    """Build the audit prompt for one batch.

    Args:
        entity: The entity being audited.
        rows: The batch's rows.
        schema_name: Optional dataset name, as domain context for the model.

    Returns:
        The full prompt text.
    """
    columns = _meaningful_columns(rows)
    header = " | ".join(columns)
    lines = [f"    | {header}"]
    for number, row in enumerate(rows, start=1):
        lines.append(f"{number:3d} | " + " | ".join(_cell(row.get(c)) for c in columns))
    hint = f' named "{schema_name}"' if schema_name else ""
    return _INSTRUCTIONS.format(entity=entity, schema_hint=hint, table="\n".join(lines))


def _strip_fence(text: str) -> str:
    """Drop a surrounding markdown code fence, which chat-tuned models add habitually."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped.splitlines()[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def parse_findings(
    text: str, entity: str, *, batch_size: int, start_index: int = 0
) -> list[PlausibilityFinding]:
    """Parse the model's JSON answer into findings, discarding anything malformed.

    A report-only gate must never fail a run, so every parse problem — bad JSON, wrong
    shape, out-of-range row numbers, a missing reason — drops the offending entry (or the
    whole answer) and logs, rather than raising.

    Args:
        text: The model's raw answer.
        entity: The entity being audited.
        batch_size: How many rows were sent, so invented row numbers can be dropped.
        start_index: Position of the batch's first row within the entity.

    Returns:
        The findings that survived parsing.
    """
    try:
        payload = json.loads(_strip_fence(text))
    except json.JSONDecodeError:
        _logger.warning("plausibility: answer was not JSON; ignoring it")
        return []
    if not isinstance(payload, list):
        _logger.warning("plausibility: answer was not a JSON array; ignoring it")
        return []

    findings: list[PlausibilityFinding] = []
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        reason = str(entry.get("reason", "")).strip()
        raw_rows = entry.get("rows")
        if not reason or not isinstance(raw_rows, list):
            continue
        # 1-based in the prompt (a model counts from 1 far more reliably than from 0).
        positions = tuple(
            start_index + int(n) - 1
            for n in raw_rows
            if isinstance(n, int) and 1 <= n <= batch_size
        )
        if not positions:
            continue
        raw_columns = entry.get("columns")
        columns = tuple(str(c) for c in raw_columns) if isinstance(raw_columns, list) else ()
        findings.append(PlausibilityFinding(entity, positions, columns, reason))
    return findings


class LLMPlausibilityChecker(PlausibilityChecker):
    """Asks a model, once per batch, which rows could not exist.

    Attributes:
        schema_name: Dataset name passed to the model as domain context.
    """

    def __init__(
        self,
        config: LLMGenerationConfig,
        provider: Optional[LLMProvider] = None,
        *,
        schema_name: str = "",
    ) -> None:
        """Create the checker.

        Args:
            config: Provider/model to audit with — the same one the run generates with,
                unless the caller passes a different config.
            provider: The provider to call; defaults to the litellm-backed one.
            schema_name: Dataset name, as domain context for the audit prompt.
        """
        self._config = config
        self._provider = provider if provider is not None else LiteLLMProvider()
        self.schema_name = schema_name

    async def check(
        self, entity: str, rows: Sequence[dict[str, Any]], *, start_index: int = 0
    ) -> list[PlausibilityFinding]:
        """Audit one batch; never raises, and returns no findings if the call fails."""
        if not rows:
            return []
        prompt = build_prompt(entity, rows, schema_name=self.schema_name)
        try:
            answer = await self._provider.generate(
                prompt,
                model=self._config.model,
                provider=self._config.provider,
                api_base=self._config.api_base,
                reasoning=self._config.reasoning,
                system=_SYSTEM_PROMPT,
                temperature=self._config.temperature,
                timeout=self._config.request_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - a report-only gate never fails a run
            _logger.warning("plausibility: audit call failed (%s); skipping this batch", exc)
            return []
        return parse_findings(answer, entity, batch_size=len(rows), start_index=start_index)
