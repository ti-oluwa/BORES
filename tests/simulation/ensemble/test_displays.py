"""Tests for `bores.simulation.ensemble.displays`."""

import io
import typing
from pathlib import Path

import attrs
import pytest

from bores.simulation.ensemble.displays import (
    EnsembleLogObserver,
    EnsembleProgressObserver,
    build_ensemble_display_observer,
    describe_result,
)
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.ensemble.panel import EnsemblePanelObserver
from bores.simulation.ensemble.results.base import EnsembleSummary, MemberFailure, MemberResult
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.reports import RunInfo, StepReport


def make_progress(*, member: str, step: int, days: float) -> MemberProgress:
    report = StepReport(
        step=step,
        time=days,
        step_size=1.0,
        cuts=0,
        newton_iterations=3,
        switches=0,
        maximum_pressure_change=0.0,
        maximum_saturation_change=0.0,
        cnv=(),
        mass_balance=(),
        worst_cell=None,
        average_pressure=4000.0,
        minimum_pressure=3000.0,
        maximum_pressure=5000.0,
        wall_time=0.1,
        metrics={"load": 2.0},
    )
    return MemberProgress(member=member, report=report, rejections=4)


class TestEnsembleDisplays:
    """The ensemble's own displays, driven by hand with two members running at once."""

    METRIC = Metric(name="load", compute=lambda context: 2.0, unit="kW")
    INFO = EnsembleInfo(
        name="sweep", member_ids=("a", "b", "c"), resumed_ids=("c",), metrics=(METRIC,)
    )
    RUN = RunInfo(simulation_time=100.0, n_cells=1, n_active_cells=1, components=())

    def start(self, observer: EnsembleObserver) -> None:
        observer.on_ensemble_start(self.INFO)
        for member, days in (("a", 25.0), ("b", 50.0)):
            observer.on_member_start(member, self.RUN)
            observer.on_member_progress(make_progress(member=member, step=5, days=days))

    @staticmethod
    def make_failure(directory: Path) -> MemberResult:
        failure = MemberFailure(kind=FailureKind.SIMULATION, message="it diverged")
        return MemberResult(
            id="a", status=MemberState.FAILED, failure=failure, directory=directory
        )

    def test_the_bar_counts_each_running_member_for_its_share_of_the_time(
        self, tmp_path: Path
    ) -> None:
        observer = EnsembleProgressObserver()
        self.start(observer)
        assert observer.bar is not None
        assert observer.bar.n == pytest.approx(1.75)
        observer.on_member_end(self.make_failure(tmp_path))
        assert observer.bar.n == pytest.approx(2.5)
        assert observer.bar.colour == "yellow"
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)
        assert observer.bar is None

    def test_the_panel_shows_running_members_with_metrics_and_the_last_failure(
        self, tmp_path: Path
    ) -> None:
        from rich.console import Console

        console = Console(width=140, record=True, file=io.StringIO())
        observer = EnsemblePanelObserver(console=console)
        self.start(observer)
        observer.on_member_end(self.make_failure(tmp_path))
        console.print(observer.render())
        text = console.export_text()
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)
        assert "2 of 3 ended, 1 running, 1 failed" in text
        assert "a: simulation: it diverged" in text
        (row,) = [line for line in text.splitlines() if " b " in line]
        assert "2 kW" in row and "50" in row

    def test_the_panel_shows_no_more_members_than_it_has_rows_for(self) -> None:
        from rich.console import Console

        console = Console(width=140, record=True, file=io.StringIO())
        observer = EnsemblePanelObserver(maximum_rows=1, console=console)
        self.start(observer)
        console.print(observer.render())
        text = console.export_text()
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)
        assert " a " in text and " b " not in text

    def test_a_bar_that_cannot_draw_its_end_gives_the_terminal_back(self) -> None:
        observer = EnsembleProgressObserver()
        observer.on_ensemble_start(EnsembleInfo(name="e", member_ids=("a",)))
        shown = observer.bar
        assert shown is not None
        with pytest.raises(AttributeError):
            observer.on_ensemble_end(object(), None)  # type: ignore[arg-type]
        assert shown.disable

    @pytest.mark.parametrize("display", ["bar", "log", "panel"])
    def test_a_pilot_is_shown_as_compiling_until_its_first_step(
        self,
        display: typing.Any,
        caplog: pytest.LogCaptureFixture,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        from rich.console import Console

        def show() -> str:
            if isinstance(observer, EnsemblePanelObserver):
                console = Console(width=140, record=True, file=io.StringIO())
                console.print(observer.render())
                return console.export_text()
            return capfd.readouterr().err + caplog.text

        observer = build_ensemble_display_observer(display)
        assert observer is not None
        with caplog.at_level("INFO"):
            observer.on_ensemble_start(attrs.evolve(self.INFO, pilot=True))
            observer.on_member_start("a", self.RUN)
            assert "compiling" in show()
            caplog.clear()
            observer.on_member_progress(make_progress(member="a", step=1, days=1.0))
            show()
            observer.on_member_progress(make_progress(member="a", step=2, days=2.0))
            assert "compiling" not in show()
            observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)

    def test_the_log_names_the_member_and_waits_for_enough_steps(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        observer = EnsembleLogObserver(every=5)
        with caplog.at_level("INFO"):
            self.start(observer)
            caplog.clear()
            for step in (6, 9, 10, 14, 15):
                observer.on_member_progress(make_progress(member="a", step=step, days=30.0))
        assert [message.split(" day")[0] for message in caplog.messages] == [
            "a: step 10",
            "a: step 15",
        ]
        assert "cuts 4" in caplog.messages[0] and "load=2 kW" in caplog.messages[0]


class TestRetriesInTheDisplays:
    """A member that is started again is shown, since it would be a silent delay otherwise."""

    CRASH = MemberFailure(kind=FailureKind.CRASHED, message="exit code 3")

    def start(self, observer: EnsembleObserver) -> None:
        observer.on_ensemble_start(TestEnsembleDisplays.INFO)
        observer.on_member_start("a", TestEnsembleDisplays.RUN)
        observer.on_member_progress(make_progress(member="a", step=5, days=50.0))

    def test_the_log_says_why_and_which_attempt_starts(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        observer = EnsembleLogObserver()
        with caplog.at_level("INFO"):
            self.start(observer)
            caplog.clear()
            observer.on_member_retry("a", 2, self.CRASH)
        assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
            ("WARNING", "a: failed (crashed: exit code 3), attempt 2 starts")
        ]

    def test_the_bar_counts_the_retries_and_takes_the_member_back_to_the_start(self) -> None:
        observer = EnsembleProgressObserver()
        self.start(observer)
        assert observer.bar is not None
        observer.on_member_retry("a", 2, self.CRASH)
        assert (observer.retried, observer.bar.n) == (1, pytest.approx(1.0))
        assert "retried=1" in observer.bar.postfix
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)

    def test_the_panel_names_the_last_retry(self) -> None:
        from rich.console import Console

        console = Console(width=140, record=True, file=io.StringIO())
        observer = EnsemblePanelObserver(console=console)
        self.start(observer)
        observer.on_member_retry("a", 2, self.CRASH)
        console.print(observer.render())
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)
        assert "1 retried, last a: crashed, attempt 2 starts" in console.export_text()


class TestTextFromAFile:
    """A failure's message comes from a case or a file, so what it holds cannot reach the terminal."""

    def test_a_failure_message_is_written_without_its_control_characters(self) -> None:
        failure = MemberFailure(kind=FailureKind.BUILD, message="bad deck\r\x1b[2Kforged")
        result = MemberResult(
            id="a",
            status=MemberState.FAILED,
            directory=Path("a"),
            failure=failure,
            wall_time=1.0,
        )
        assert "\r" not in describe_result(result) and "\x1b" not in describe_result(result)
        summary = EnsembleSummary(name="e", member_ids=("a",), results_by_id={"a": result})
        assert "\r" not in summary.describe_failures()
        assert "\\x1b[2Kforged" in summary.describe_failures()


class TestFailureTable:
    """The failures of an ensemble can be read as a table."""

    def test_the_table_has_a_row_for_each_failed_member(self) -> None:
        failure = MemberFailure(kind=FailureKind.BUILD, message="bad deck")
        result = MemberResult(
            id="a",
            status=MemberState.FAILED,
            directory=Path("a"),
            failure=failure,
            wall_time=1.0,
        )
        summary = EnsembleSummary(name="e", member_ids=("a", "b"), results_by_id={"a": result})
        table = summary.describe_failures(table=True)
        assert "1 of 2 members of 'e' failed:" in table
        assert "a" in table and FailureKind.BUILD.value in table and "bad deck" in table
