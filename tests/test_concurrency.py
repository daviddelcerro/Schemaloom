"""Tests for running coroutines together."""

from __future__ import annotations

import asyncio

import pytest

from schemaloom._concurrency import gather_or_cancel


def test_results_keep_the_order_given() -> None:
    async def after(delay: float, value: int) -> int:
        await asyncio.sleep(delay)
        return value

    assert asyncio.run(gather_or_cancel([after(0.02, 1), after(0, 2)])) == [1, 2]


def test_one_error_stops_the_others_before_it_is_raised() -> None:
    finished: list[str] = []

    async def slow() -> None:
        await asyncio.sleep(0.02)
        finished.append("slow")

    async def fail() -> None:
        raise ValueError("boom")

    async def run() -> None:
        with pytest.raises(ValueError, match="boom"):
            await gather_or_cancel([slow(), fail()])
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert finished == []
