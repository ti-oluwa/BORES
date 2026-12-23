"""Fixtures of the tests of the worker processes."""

import signal

import pytest


@pytest.fixture
def ctrl_break(monkeypatch: pytest.MonkeyPatch) -> signal.Signals:
    """A POSIX signal that stands in for the SIGBREAK of Windows."""
    monkeypatch.setattr(signal, "SIGBREAK", signal.SIGUSR1, raising=False)
    return signal.SIGUSR1
