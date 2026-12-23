"""Tests for `bores.simulation.observers`: what observers of a run are told."""

import io
import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError
from bores.simulation.ensemble import EnsembleSummary, MemberFailure, MemberResult
from bores.simulation.metrics import Metric
from bores.simulation.observers import (
    Display,
    EnsembleInfo,
    EnsembleLogObserver,
    EnsembleObserver,
    EnsemblePanelObserver,
    EnsembleProgressObserver,
    HistoryObserver,
    LivePanelObserver,
    MemberProgress,
    RunInfo,
    RunObserver,
    StepReport,
    build_ensemble_display_observer,
    notify,
)
from bores.simulation.scheduler import FailureKind, MemberState
from tests.simulation.test_run import make_fresh_case


class Breaks(RunObserver):
    def on_step_accepted(self, report) -> None:
        raise RuntimeError("a broken display")


class Counts(RunObserver):
    def __init__(self) -> None:
        self.ended = 0
        self.error: BaseException | None = None

    def on_run_end(self, summary, error) -> None:
        self.ended += 1
        self.error = error


def run_with(*observers: RunObserver, name: str = "three_phase") -> tuple[list, object]:
    case, _, _ = make_fresh_case(name=name)
    generator = case.run(yield_states=True, observers=observers)
    updates = list(generator)
    return [update.state for update in updates], updates[-1].summary


@pytest.mark.integration
class TestObservedRun:
    def test_the_history_matches_what_the_run_did(self) -> None:
        history = HistoryObserver()
        _, summary = run_with(history)
        assert len(history.steps) == summary.steps
        assert len(history.rejections) == summary.rejections
        assert history.summary is summary
        assert sum(step.newton_iterations for step in history.steps) == summary.newton_iterations
        times = [step.time for step in history.steps]
        assert times == sorted(times)
        assert history.info is not None and history.info.components == ("oil", "water", "gas")

    def test_times_are_in_days_whatever_the_unit_the_timer_counts_in(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        generator = case.run(observers=[history])
        for _ in generator:
            pass
        timer = case.runspec.timer
        assert timer is not None
        # SPE1 is a FIELD deck, whose timer counts in days
        assert history.info is not None
        assert history.info.simulation_time == pytest.approx(timer.simulation_time)
        assert history.steps[-1].time == pytest.approx(timer.simulation_time)
        assert sum(step.step_size for step in history.steps) == pytest.approx(
            timer.simulation_time
        )

    def test_the_summary_the_schedule_recorded_comes_with_the_run(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        generator = case.run(observers=[history])
        for _ in generator:
            pass
        assert history.summary is not None
        assert history.summary.report is case.summary
        table = history.summary_table(keys=["FOPR", "WBHP:PROD"])
        assert {"FOPR", "WBHP:PROD"} <= set(table.columns)
        assert len(table) > 0
        # SPE1 holds its producer at 20000 STB/day, which the last step's well report agrees with
        last = history.steps[-1].wells
        producer = next(well for well in last if well.name == "PROD")
        assert producer.oil_rate == pytest.approx(table["FOPR"].iloc[-1], rel=1e-3)
        assert producer.cumulative_oil > 0.0

    def test_the_summary_is_not_ready_before_the_run_ends(self) -> None:
        with pytest.raises(ValueError, match="not ended"):
            HistoryObserver().summary_table()

    def test_the_reports_are_physical_and_the_tables_hold_them(self) -> None:
        history = HistoryObserver()
        run_with(history)
        table = history.steps_table()
        assert len(table) == len(history.steps)
        assert (table["minimum_pressure"] <= table["average_pressure"]).all()
        assert (table["average_pressure"] <= table["maximum_pressure"]).all()
        assert np.isfinite(table[["cnv_oil", "cnv_water", "cnv_gas"]].to_numpy()).all()
        assert (table["wall_time"] > 0).all()
        assert "steps to day" in history.describe()

    def test_an_observer_that_raises_does_not_stop_the_run_or_the_others(self) -> None:
        history = HistoryObserver()
        _, summary = run_with(Breaks(), history)
        assert len(history.steps) == summary.steps > 0

    def test_the_end_is_reported_once_when_the_run_is_closed_early(self) -> None:
        counts = Counts()
        case, _, _ = make_fresh_case(name="three_phase")
        generator = case.run(observers=[counts])
        next(generator)
        generator.close()
        assert counts.ended == 1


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


class TestNotify:
    def test_a_failing_observer_is_dropped_and_the_next_one_still_hears(self) -> None:
        counts = Counts()
        observers: list[RunObserver] = [Breaks(), counts]
        notify(observers, "on_step_accepted", None)
        assert len(observers) == 1
        notify(observers, "on_run_end", None, None)
        assert counts.ended == 1

    def test_raising_lets_the_error_through_for_testing_an_observer(self) -> None:
        with pytest.raises(RuntimeError, match="a broken display"):
            notify([Breaks()], "on_step_accepted", None, raising=True)


class TestPanelRendering:
    """What the live panel shows, drawn without a terminal."""

    @pytest.fixture(scope="class")
    def drawn(self):
        from rich.console import Console

        class Capture(RunObserver):
            def __init__(self) -> None:
                self.info = None
                self.report = None

            def on_run_start(self, info) -> None:
                self.info = info

            def on_step_accepted(self, report) -> None:
                self.report = report

        capture = Capture()
        _, summary = run_with(capture)
        panel = LivePanelObserver()
        panel.info = capture.info

        def draw(**options) -> str:
            console = Console(record=True, width=110, force_terminal=False)
            console.print(panel.render(capture.report, **options))
            return console.export_text()

        return draw, summary

    def test_it_shows_every_section_and_the_wells(self, drawn) -> None:
        draw, _ = drawn
        text = draw()
        for part in (
            "Run",
            "Solver",
            "Convergence",
            "Reservoir (psi)",
            "mean P",
            "max dP",
            "newton total",
            "field",
            "oil",
            "water",
            "gas",
            "Producers (",
            "PROD",
        ):
            assert part in text
        assert "Injectors (" in text
        # Each well sits in the table of its own kind
        assert text.index("Producers (") < text.index("PROD") < text.index("Injectors (")

    def test_the_header_carries_the_case_title(self, drawn) -> None:
        draw, _ = drawn
        assert "BORES · " in draw()

    def test_a_finished_run_says_so_and_a_failed_one_names_the_error(self, drawn) -> None:
        draw, summary = drawn
        assert "finished in" in draw(summary=summary)
        assert "failed: ValueError" in draw(error=ValueError("boom"))


class TestFormatWellVolume:
    @pytest.mark.parametrize(
        ("value", "red"), [(-5.0, True), (0.0, False), (7.0, False), (float("nan"), False)]
    )
    def test_only_a_volume_against_the_well_is_red(self, value: float, red: bool) -> None:
        from bores.simulation.observers import format_well_volume

        shown = format_well_volume(value, ",.1f")
        assert (getattr(shown, "style", "") == "red") is red


class TestFormatWellVolumeRoundOff:
    @pytest.mark.parametrize("value", [-1e-17, -0.04, -0.0])
    def test_a_volume_that_shows_as_zero_is_a_plain_zero(self, value: float) -> None:
        from bores.simulation.observers import format_well_volume

        assert format_well_volume(value, ",.1f") == "0.0"

    def test_a_missing_volume_stays_a_dash(self) -> None:
        from bores.simulation.observers import format_well_volume

        assert format_well_volume(float("nan"), ",.1f") == "-"


class TestFormatOrDash:
    @pytest.mark.parametrize(
        ("value", "spec", "expected"),
        [(1234.5, ",.1f", "1,234.5"), (float("nan"), ",.1f", "-"), (0.0, ",.0f", "0")],
    )
    def test_a_missing_number_is_a_dash_and_a_present_one_is_formatted(
        self, value: float, spec: str, expected: str
    ) -> None:
        from bores.simulation.observers import format_or_dash

        assert format_or_dash(value, spec) == expected


class TestPanelMetrics:
    """The live panel gives the metrics a table of their own."""

    @pytest.fixture(scope="class")
    def shown(self):
        import attrs
        from rich.console import Console

        from bores.simulation.metrics import Metric

        class Capture(RunObserver):
            def on_run_start(self, info) -> None:
                self.info = info

            def on_step_accepted(self, report) -> None:
                self.report = report

        capture = Capture()
        run_with(capture)
        info = attrs.evolve(
            capture.info,
            metrics=(
                Metric(name="Fast", compute=lambda context: 1.0, unit="rb"),
                Metric(name="Slow", compute=lambda context: 2.0, every=5),
            ),
        )
        step = capture.report.step

        def draw(values: dict) -> str:
            panel = LivePanelObserver()
            panel.info = info
            panel.metric_values = values
            console = Console(record=True, width=110, force_terminal=False)
            console.print(panel.render(attrs.evolve(capture.report, metrics={}), **{}))
            return console.export_text()

        return draw, step

    def test_the_metrics_have_their_own_titled_table_with_units(self, shown) -> None:
        draw, step = shown
        text = draw({"Fast": (step, 1.5), "Slow": (step, 2.5)})
        assert "Metrics" in text
        assert "Fast" in text
        assert "1.5 rb" in text
        assert "at step" not in text

    def test_a_metric_that_was_not_evaluated_this_step_keeps_its_value_and_says_when(
        self, shown
    ) -> None:
        draw, step = shown
        text = draw({"Fast": (step, 1.5), "Slow": (step - 4, 2.5)})
        assert "2.5" in text
        assert "at step" in text
        assert f"{step - 4}" in text

    def test_there_is_no_table_before_any_metric_has_a_value(self, shown) -> None:
        draw, _ = shown
        assert "Metrics" not in draw({})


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
    RUN = RunInfo(
        simulation_time=100.0, n_cells=1, n_active_cells=1, components=(), precision="float64"
    )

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

        observer = EnsemblePanelObserver()
        self.start(observer)
        observer.on_member_end(self.make_failure(tmp_path))
        console = Console(width=140, record=True, file=io.StringIO())
        console.print(observer.render())
        text = console.export_text()
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)
        assert "2 of 3 ended, 1 running, 1 failed" in text
        assert "a: it diverged" in text
        (row,) = [line for line in text.splitlines() if " b " in line]
        assert "2 kW" in row and "50" in row

    def test_the_panel_shows_no_more_members_than_it_has_rows_for(self) -> None:
        from rich.console import Console

        observer = EnsemblePanelObserver(maximum_rows=1)
        self.start(observer)
        console = Console(width=140, record=True, file=io.StringIO())
        console.print(observer.render())
        text = console.export_text()
        observer.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b", "c")), None)
        assert " a " in text and " b " not in text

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
