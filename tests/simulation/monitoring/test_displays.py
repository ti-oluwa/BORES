"""Tests for `bores.simulation.monitoring.displays`."""

import typing

import pytest

from bores.errors import ValidationError
from bores.simulation.monitoring.displays import Display
from bores.simulation.monitoring.history import HistoryObserver
from tests.solvers.factories import make_fresh_case


@pytest.mark.integration
class TestRunDisplay:
    def test_it_runs_the_case_with_the_chosen_display_and_fills_the_history(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        summary = list(case.run(display="log", observers=[history]))[-1]
        assert len(history.steps) == summary.steps > 0
        assert history.summary is summary

    def test_an_unknown_display_is_rejected(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        with pytest.raises(ValidationError, match="display"):
            next(case.run(display=typing.cast("Display", "window")))
