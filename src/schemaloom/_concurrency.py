"""Helpers for running coroutines together."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Iterable
from typing import Any, TypeVar

_T = TypeVar("_T")


async def gather_or_cancel(coroutines: Iterable[Coroutine[Any, Any, _T]]) -> list[_T]:
    """Run ``coroutines`` together; if one raises, stop the rest before re-raising.

    ``asyncio.gather`` alone leaves the others running, still calling the provider and
    writing to rows the caller has moved on from.

    Args:
        coroutines: The coroutines to run.

    Returns:
        Their results, in the order given.
    """
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
