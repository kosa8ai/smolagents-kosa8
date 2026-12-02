"""Shared fixtures: a fake kosa8 Cloud, and the gate for the live tier."""

from __future__ import annotations

import os

import pytest

from .fake_kosa8 import FakeCloud


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Run the live tier only with a non-empty `KOSA8_API_KEY`."""
    if item.get_closest_marker("kosa8_live") is None:
        return
    if os.getenv("KOSA8_API_KEY"):  # pragma: no cover - live job
        return
    pytest.skip("requires a non-empty KOSA8_API_KEY")


@pytest.fixture
def cloud() -> FakeCloud:
    return FakeCloud()
