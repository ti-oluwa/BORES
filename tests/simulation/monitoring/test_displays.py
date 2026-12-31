"""Tests for `bores.simulation.monitoring.displays`."""

import os
import shutil
import typing

import pytest

from bores.errors import ValidationError
from bores.simulation.monitoring.displays import Display, ProgressObserver
from bores.simulation.monitoring.history import HistoryObserver
from tests.simulation.monitoring.factories import make_info, make_step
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


class TestProgressBarLayout:
    """The figures of a step sit on the line below the bar, which they never narrow."""

    @pytest.mark.parametrize("columns", [20, 40, 120])
    def test_the_figures_are_cut_to_the_terminal_and_the_bar_has_none_of_them(
        self, monkeypatch: pytest.MonkeyPatch, columns: int
    ) -> None:
        monkeypatch.setattr(
            shutil,
            "get_terminal_size",
            lambda fallback=(80, 24): os.terminal_size((columns, 24)),
        )
        observer = ProgressObserver()
        observer.on_run_start(make_info())
        observer.on_step_accepted(make_step(step=1, worst_cell=None, load=5.0))
        try:
            assert observer.status is not None
            figures = observer.status.desc
            assert figures.startswith("step 1")
            assert len(figures) <= columns - 1
            assert "{postfix}" not in ProgressObserver.BAR_FORMAT
            assert ("load 5" in figures) == (columns == 120)
        finally:
            observer.on_run_end(None, None)


class TestProgressBarClosing:
    """Only the bar stays on the screen when the run ends."""

    def test_the_line_below_the_bar_is_cleared_and_closed_before_the_bar(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        closed: list[str] = []
        observer = ProgressObserver()
        observer.on_run_start(make_info())
        assert observer.bar is not None and observer.status is not None
        assert observer.status.leave is False

        for name, handle in (("status", observer.status), ("bar", observer.bar)):
            monkeypatch.setattr(handle, "close", lambda name=name: closed.append(name))
        observer.on_run_end(None, None)

        assert closed == ["status", "bar"]
