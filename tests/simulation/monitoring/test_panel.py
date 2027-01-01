"""Tests for `bores.simulation.monitoring.panel`."""

import io
import logging
import threading
import types
import typing

import pytest
from rich.console import Console

import bores.simulation.monitoring.panel as panel_module
from bores.errors import ValidationError
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.panel import LivePanelObserver
from tests.simulation.monitoring.factories import make_info, run_with

PANEL_LOGGER = "bores.simulation.monitoring.panel"


def make_console(*, width: int = 120, terminal: bool = False) -> Console:
    return Console(
        width=width, file=io.StringIO(), force_terminal=terminal, record=True, color_system=None
    )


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
        panel = LivePanelObserver(console=Console(width=110, force_terminal=False))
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

    def test_a_well_named_like_markup_is_shown_as_it_is(self) -> None:
        import attrs
        from rich.console import Console

        reports = []

        class Capture(RunObserver):
            def on_step_accepted(self, report) -> None:
                reports.append(report)

            def on_run_start(self, info) -> None:
                reports.append(info)

        run_with(Capture())
        info, report = reports[0], reports[1]
        wells = tuple(attrs.evolve(well, name=f"[red]{well.name}[/red]") for well in report.wells)
        panel = LivePanelObserver(console=Console(width=110, force_terminal=False))
        panel.info = info
        console = Console(record=True, width=110, force_terminal=False)
        console.print(panel.render(attrs.evolve(report, wells=wells)))
        assert f"[red]{report.wells[0].name}[/red]" in console.export_text()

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
        from bores.simulation.monitoring.panel import format_well_volume

        shown = format_well_volume(value, ",.1f")
        assert (getattr(shown, "style", "") == "red") is red


class TestFormatWellVolumeRoundOff:
    @pytest.mark.parametrize("value", [-1e-17, -0.04, -0.0])
    def test_a_volume_that_shows_as_zero_is_a_plain_zero(self, value: float) -> None:
        from bores.simulation.monitoring.panel import format_well_volume

        assert format_well_volume(value, ",.1f") == "0.0"

    def test_a_missing_volume_stays_a_dash(self) -> None:
        from bores.simulation.monitoring.panel import format_well_volume

        assert format_well_volume(float("nan"), ",.1f") == "-"


class TestFormatOrDash:
    @pytest.mark.parametrize(
        ("value", "spec", "expected"),
        [(1234.5, ",.1f", "1,234.5"), (float("nan"), ",.1f", "-"), (0.0, ",.0f", "0")],
    )
    def test_a_missing_number_is_a_dash_and_a_present_one_is_formatted(
        self, value: float, spec: str, expected: str
    ) -> None:
        from bores.simulation.monitoring.panel import format_or_dash

        assert format_or_dash(value, spec) == expected


class TestPanelMetrics:
    """The live panel gives the metrics a table of their own."""

    @pytest.fixture(scope="class")
    def shown(self):
        import attrs
        from rich.console import Console

        from bores.simulation.monitoring.metrics import Metric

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
            panel = LivePanelObserver(console=Console(width=110, force_terminal=False))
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


class TestPanelDrawRate:
    """The terminal is drawn from the display's own thread, at the rate it is given."""

    @pytest.mark.parametrize("draws_per_second", [None, 1, 10])
    def test_the_display_refreshes_at_the_rate_it_is_given(
        self, draws_per_second: float | None
    ) -> None:
        options: dict[str, typing.Any] = (
            {} if draws_per_second is None else {"draws_per_second": draws_per_second}
        )
        panel = LivePanelObserver(console=make_console(terminal=True), **options)
        panel.on_run_start(make_info())
        assert panel.live is not None
        assert panel.live.refresh_per_second == (draws_per_second or panel_module.DRAWS_PER_SECOND)
        panel.on_run_end(None, None)

    def test_the_padding_defaults_to_the_constant(self) -> None:
        assert LivePanelObserver().padding == panel_module.PANEL_PADDING

    @pytest.mark.parametrize("padding", [(0, 0), (2, 5)])
    def test_the_padding_is_the_panels(self, padding: tuple[int, int]) -> None:
        panel = LivePanelObserver(padding=padding)
        panel.info = make_info()
        assert panel.render(None).padding == padding

    @pytest.mark.parametrize("padding", [(1,), (1, 2, 3), (-1, 0), (0, 1.5)])
    def test_a_padding_that_is_not_two_whole_numbers_is_refused(self, padding) -> None:
        with pytest.raises(ValidationError, match="padding"):
            LivePanelObserver(padding=padding)

    def test_it_defaults_to_the_constant(self) -> None:
        assert LivePanelObserver().draws_per_second == panel_module.DRAWS_PER_SECOND

    @pytest.mark.parametrize("draws_per_second", [0, -1, float("nan")])
    def test_a_rate_that_is_not_positive_is_refused(self, draws_per_second: float) -> None:
        with pytest.raises(ValidationError, match="draws_per_second"):
            LivePanelObserver(draws_per_second=draws_per_second)


class TestMetricNames:
    """A metric's name is text, never markup."""

    def test_a_name_like_markup_is_shown_as_it_is(self) -> None:
        from rich.console import Console

        metric = types.SimpleNamespace(name="[red]pressure[/red]", render=lambda value: f"{value}")
        panel = LivePanelObserver()
        panel.metric_values = {metric.name: (1, 2.0)}  # type: ignore[assignment]
        table = panel.build_metrics_table(info=types.SimpleNamespace(metrics=(metric,)), step=1)  # type: ignore[arg-type]
        console = Console(record=True, width=60, force_terminal=False)
        console.print(table)
        assert "[red]pressure[/red]" in console.export_text()


class TestGetToleranceStyle:
    @pytest.mark.parametrize(
        ("value", "tolerance", "relaxed_tolerance", "expected"),
        [
            (5e-5, 1e-4, 1e-3, "green"),
            (1e-4, 1e-4, 1e-3, "green"),
            (5e-4, 1e-4, 1e-3, "yellow"),
            (1e-3, 1e-4, 1e-3, "yellow"),
            (5e-3, 1e-4, 1e-3, "red"),
            (5e-4, 1e-4, 0.0, "red"),
            (5e-3, 0.0, 0.0, "green"),
        ],
    )
    def test_the_colour_follows_the_tolerances_of_the_newton_options(
        self, value: float, tolerance: float, relaxed_tolerance: float, expected: str
    ) -> None:
        from bores.simulation.monitoring.panel import get_tolerance_style

        assert (
            get_tolerance_style(
                value=value, tolerance=tolerance, relaxed_tolerance=relaxed_tolerance
            )
            == expected
        )


class TestFormatConvergenceError:
    @pytest.mark.parametrize(
        ("value", "text"),
        [(5e-4, "5.00e-04"), (5e-2, "5.00e-02 (relaxed <= 0.1)"), (0.5, "5.00e-01")],
    )
    def test_only_an_error_the_relaxed_rule_accepts_says_so(self, value: float, text: str) -> None:
        from bores.simulation.monitoring.panel import format_convergence_error

        shown, _ = format_convergence_error(value=value, tolerance=1e-3, relaxed_tolerance=0.1)
        assert shown == text


class TestGetLoadStyle:
    @pytest.mark.parametrize(
        ("value", "limit", "expected"),
        [
            (0, 10, "dim"),
            (1, 10, "green"),
            (5, 10, "green"),
            (6, 10, "yellow"),
            (8, 10, "yellow"),
            (9, 10, "red"),
            (3, 0, "green"),
        ],
    )
    def test_the_colour_follows_the_share_of_the_limit_a_count_reaches(
        self, value: int, limit: int, expected: str
    ) -> None:
        from bores.simulation.monitoring.panel import get_load_style

        assert (
            get_load_style(value=value, limit=limit, warn_fraction=0.5, alarm_fraction=0.8)
            == expected
        )


class TestCutStyle:
    @pytest.mark.parametrize(
        ("cuts", "expected"),
        [(0, "dim"), (1, "green"), (5, "green"), (6, "yellow"), (8, "yellow"), (9, "red")],
    )
    def test_the_cuts_follow_the_rule_of_the_newton_iterations(
        self, cuts: int, expected: str
    ) -> None:
        from bores.simulation.monitoring.panel import (
            CUT_ALARM_FRACTION,
            CUT_WARN_FRACTION,
            get_load_style,
        )

        style = get_load_style(
            value=cuts,
            limit=10,
            warn_fraction=CUT_WARN_FRACTION,
            alarm_fraction=CUT_ALARM_FRACTION,
        )
        assert style == expected


class TestPanelLimits:
    """The panel shows a step's work against the limits of the run spec."""

    def test_the_cuts_of_a_step_are_shown_against_the_limit_of_the_timer(self) -> None:
        import attrs
        from rich.console import Console

        from bores.simulation.monitoring.reports import StepReport
        from bores.simulation.runspec.base import RunSpec
        from bores.timestep.control import Timer

        timer = Timer(
            initial_step_size=1.0,
            maximum_step_size=1.0,
            minimum_step_size=0.01,
            simulation_time=10.0,
            maximum_rejections=10,
        )
        report = StepReport(
            step=1,
            time=1.0,
            step_size=1.0,
            cuts=6,
            newton_iterations=9,
            switches=0,
            maximum_pressure_change=0.0,
            maximum_saturation_change=0.0,
            cnv=(0.0,),
            mass_balance=(0.0,),
            worst_cell=None,
            average_pressure=1.0,
            minimum_pressure=1.0,
            maximum_pressure=1.0,
            wall_time=0.1,
        )
        panel = LivePanelObserver(console=Console(width=200, force_terminal=False))
        panel.info = attrs.evolve(make_info(), runspec=RunSpec(timer=timer))
        console = Console(record=True, width=200)
        console.print(panel.render(report))
        assert "6/10" in console.export_text()


class TestSolverTime:
    """The panel shows where the solver's time has gone so far."""

    def make_report(self, *, seconds: tuple[float, ...]):
        from bores.simulation.monitoring.reports import StepProfile, StepReport

        return StepReport(
            step=1,
            time=1.0,
            step_size=1.0,
            cuts=0,
            newton_iterations=2,
            switches=0,
            maximum_pressure_change=0.0,
            maximum_saturation_change=0.0,
            cnv=(0.0,),
            mass_balance=(0.0,),
            worst_cell=None,
            average_pressure=1.0,
            minimum_pressure=1.0,
            maximum_pressure=1.0,
            wall_time=0.1,
            profile=StepProfile(
                seconds=seconds, wasted_seconds=0.0, linearizations=3, linear_iterations=9
            ),
        )

    def test_no_table_is_built_before_any_time_is_recorded(self) -> None:
        assert LivePanelObserver().build_time_table() is None

    def test_the_shares_are_those_of_the_steps_so_far(self) -> None:
        from rich.console import Console

        from bores.profiling import NUMBER_OF_SOLVER_PHASES

        panel = LivePanelObserver()
        seconds = (3.0, 1.0, *(0.0,) * (NUMBER_OF_SOLVER_PHASES - 2))
        panel.on_step_accepted(self.make_report(seconds=seconds))
        console = Console(record=True, width=200)
        console.print(panel.build_time_table())
        text = console.export_text()
        assert "75%" in text and "25%" in text


class TestPanelSections:
    """Any section of the live panel can be left out."""

    MARKERS: typing.ClassVar[dict[str, str]] = {
        "run": "elapsed",
        "setup": "memory",
        "solver": "newton total",
        "convergence": "Convergence",
        "reservoir": "Reservoir",
        "time": "Solver time",
        "metrics": "Fast",
        "wells": "Producers (",
        "cuts": "last cut",
    }

    @pytest.fixture(scope="class")
    def draw(self):
        import attrs
        from rich.console import Console

        from bores.simulation.monitoring.metrics import Metric
        from bores.simulation.monitoring.reports import RejectionReport

        class Capture(RunObserver):
            def on_run_start(self, info) -> None:
                self.info = info

            def on_step_accepted(self, report) -> None:
                self.report = report

        capture = Capture()
        run_with(capture)
        info = attrs.evolve(
            capture.info, metrics=(Metric(name="Fast", compute=lambda context: 1.0, unit="rb"),)
        )
        cut = RejectionReport(
            step=1,
            time=0.0,
            step_size=1.0,
            next_step_size=0.5,
            reason="MAX_ITERATIONS",
            newton_iterations=3,
            cnv=(1.0,),
            worst_cell=None,
        )

        def draw(sections) -> str:
            panel = LivePanelObserver(
                sections=sections, console=Console(width=110, force_terminal=False)
            )
            panel.info = info
            panel.metric_values = {"Fast": (capture.report.step, 1.5)}
            panel.on_step_rejected(cut)
            panel.on_step_accepted(capture.report)
            console = Console(record=True, width=110, force_terminal=False)
            console.print(panel.render(capture.report))
            return console.export_text()

        return draw

    def test_every_section_is_shown_by_default(self, draw) -> None:
        text = draw(None)
        for name, marker in self.MARKERS.items():
            assert marker in text, name

    def test_the_sections_are_those_that_can_be_asked_for(self) -> None:
        from bores.simulation.monitoring.panel import PANEL_SECTIONS

        assert set(PANEL_SECTIONS) == set(self.MARKERS)

    @pytest.mark.parametrize("hidden", list(MARKERS))
    def test_a_section_left_out_is_not_drawn_and_the_others_are(self, draw, hidden: str) -> None:
        text = draw([name for name in self.MARKERS if name != hidden])
        assert self.MARKERS[hidden] not in text
        for name, marker in self.MARKERS.items():
            if name != hidden:
                assert marker in text, name

    def test_an_unknown_section_is_refused_with_the_valid_ones(self) -> None:
        with pytest.raises(ValidationError, match=r"bogus.*solver"):
            LivePanelObserver(sections=["bogus"])


class Clock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


def make_step(*, step: int = 1, days: float = 5.0, wells: tuple = ()) -> typing.Any:
    from bores.simulation.monitoring.reports import StepReport

    return StepReport(
        step=step,
        time=days,
        step_size=1.5,
        cuts=0,
        newton_iterations=3,
        switches=0,
        maximum_pressure_change=1.0,
        maximum_saturation_change=0.01,
        cnv=(1e-4,),
        mass_balance=(1e-6,),
        worst_cell=None,
        average_pressure=4000.0,
        minimum_pressure=3000.0,
        maximum_pressure=5000.0,
        wall_time=0.1,
        wells=wells,
    )


def make_well(*, name: str, injector: bool = False) -> typing.Any:
    from bores.simulation.monitoring.reports import WellReport

    return WellReport(
        name=name,
        bottom_hole_pressure=3500.0,
        oil_rate=100.0,
        water_rate=10.0,
        gas_rate=5000.0,
        cumulative_oil=1e5,
        cumulative_water=1e4,
        cumulative_gas=1e6,
        is_injector=injector,
    )


def make_panel(
    *, width: int = 120, terminal: bool = True, **options: typing.Any
) -> tuple[LivePanelObserver, Console, Clock]:
    console = make_console(width=width, terminal=terminal)
    panel = LivePanelObserver(console=console, **options)
    clock = Clock()
    panel.now = clock  # type: ignore[method-assign]
    return panel, console, clock


def draw(panel: LivePanelObserver, *, width: int = 120) -> str:
    # Not the panel's own console, whose live display adds what it drew before
    output = make_console(width=width)
    output.print(panel.render_safely())
    return output.export_text()


class TestNeverRaises:
    """A display that fails is logged once and the run goes on."""

    @pytest.mark.parametrize("hook", ["on_run_start", "on_step_rejected", "on_step_accepted"])
    def test_a_hook_that_fails_logs_once_and_does_not_raise(
        self, hook: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        # Every hook takes in what it is given under the lock
        monkeypatch.setattr(panel, "lock", None)
        with caplog.at_level(logging.WARNING, logger=PANEL_LOGGER):
            for _ in range(2):
                getattr(panel, hook)(make_info() if hook == "on_run_start" else make_step())
        monkeypatch.undo()
        panel.on_run_end(None, None)
        assert len([r for r in caplog.records if hook in r.getMessage()]) == 1

    def test_a_panel_that_cannot_be_built_says_so_once_and_in_one_line(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from rich.text import Text

        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        panel.on_step_accepted(make_step(step=3, days=4.0))

        def fail(*arguments: typing.Any, **options: typing.Any) -> typing.NoReturn:
            raise RuntimeError("no table")

        monkeypatch.setattr(panel, "render", fail)
        with caplog.at_level(logging.WARNING, logger=PANEL_LOGGER):
            first = panel.render_safely()
            second = panel.render_safely()
        panel.on_run_end(None, None)
        assert isinstance(first, Text) and isinstance(second, Text)
        assert "step 3 day 4" in first.plain
        assert len(caplog.records) == 1

    def test_the_end_gives_the_terminal_back_even_if_it_cannot_draw_or_stop(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        live = panel.live
        assert live is not None
        monkeypatch.setattr(panel, "render", lambda *a, **k: 1 / 0)
        monkeypatch.setattr(live, "stop", lambda: (_ for _ in ()).throw(OSError("closed")))
        with caplog.at_level(logging.WARNING, logger=PANEL_LOGGER):
            panel.on_run_end(None, None)
        assert panel.live is None
        assert "cannot stop" in caplog.text

    def test_a_display_that_cannot_start_draws_nothing_and_still_counts(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import rich.live

        def fail(*arguments: typing.Any, **options: typing.Any) -> typing.NoReturn:
            raise RuntimeError("only one live display at a time")

        monkeypatch.setattr(rich.live.Live, "start", fail)
        panel, console, _ = make_panel()
        with caplog.at_level(logging.WARNING, logger=PANEL_LOGGER):
            panel.on_run_start(make_info())
        panel.on_step_accepted(make_step())
        assert panel.live is None and "cannot start" in caplog.text
        # Nothing draws, so the line is what is left
        assert "BORES step 1" in console.export_text()
        panel.on_run_end(None, None)

    def test_an_interrupted_run_is_shown_as_failed_and_the_display_stops(self) -> None:
        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        live = panel.live
        assert live is not None and live.is_started
        panel.on_step_accepted(make_step())
        panel.on_run_end(None, KeyboardInterrupt())
        assert not live.is_started
        assert "failed: KeyboardInterrupt" in draw(panel)

    def test_a_run_that_starts_again_stops_the_display_it_left_open(self) -> None:
        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        first = panel.live
        panel.on_run_start(make_info())
        assert first is not None and not first.is_started
        assert panel.live is not first
        panel.on_run_end(None, None)


class TestConcurrentUpdates:
    def test_a_thread_that_draws_while_steps_come_in_sees_whole_states(self) -> None:
        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        failures: list[BaseException] = []
        stop = threading.Event()

        def draw_forever() -> None:
            try:
                while not stop.is_set():
                    panel.render(panel.shown)
            except BaseException as error:
                failures.append(error)

        thread = threading.Thread(target=draw_forever)
        thread.start()
        try:
            for step in range(1, 300):
                panel.on_step_accepted(make_step(step=step, days=min(step, 9.0)))
                if step % 50 == 0:
                    panel.on_step_rejected(
                        types.SimpleNamespace(step=step, step_size=1.0, reason="x")
                    )  # type: ignore[arg-type]
        finally:
            stop.set()
            thread.join()
        panel.on_run_end(None, None)
        assert failures == []
        assert panel.newton_total == 3 * 299


class TestOutputThatIsNoTerminal:
    """Where nothing updates in place, a line is written at a bounded rate."""

    def test_a_line_is_written_for_steps_no_closer_than_the_interval(self) -> None:
        panel, console, clock = make_panel(terminal=False, line_interval=5.0)
        panel.on_run_start(make_info())
        for step, second in enumerate((0.0, 1.0, 4.9, 5.0, 6.0, 10.5), start=1):
            clock.seconds = second
            panel.on_step_accepted(make_step(step=step, days=float(step)))
        lines = [
            line for line in console.export_text().splitlines() if line.startswith("BORES step")
        ]
        assert [line.split()[2] for line in lines] == ["1", "4", "6"]
        assert "newton 3" in lines[0] and "mean P 4000.0" in lines[0]

    def test_a_step_that_is_not_a_multiple_of_every_writes_nothing(self) -> None:
        panel, console, _ = make_panel(terminal=False, every=2)
        panel.on_run_start(make_info())
        panel.on_step_accepted(make_step(step=1))
        assert "BORES step" not in console.export_text()
        panel.on_step_accepted(make_step(step=2))
        assert "BORES step 2" in console.export_text()

    def test_the_final_panel_is_written_at_the_end(self) -> None:
        panel, console, _ = make_panel(terminal=False)
        panel.on_run_start(make_info())
        panel.on_step_accepted(make_step())
        panel.on_run_end(None, RuntimeError("boom"))
        assert "failed: RuntimeError" in console.export_text()

    def test_a_terminal_gets_no_lines(self) -> None:
        panel, console, _ = make_panel(terminal=True)
        panel.on_run_start(make_info())
        panel.on_step_accepted(make_step())
        assert "BORES step" not in console.export_text()
        panel.on_run_end(None, None)

    def test_a_line_that_cannot_be_written_is_logged_once(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        panel, console, clock = make_panel(terminal=False, line_interval=1.0)
        panel.on_run_start(make_info())
        monkeypatch.setattr(console, "print", lambda *a, **k: 1 / 0)
        with caplog.at_level(logging.WARNING, logger=PANEL_LOGGER):
            for step in (1, 2):
                clock.seconds = float(step) * 2
                panel.on_step_accepted(make_step(step=step))
        assert len([r for r in caplog.records if "write a line" in r.getMessage()]) == 1


class TestTextFromTheCase:
    """Names and messages are one line, without what a terminal acts on, and cut."""

    def test_control_characters_are_escaped_and_long_names_are_cut(self) -> None:
        panel, _, _ = make_panel()
        info = make_info()
        import attrs

        info = attrs.evolve(info, title="bad\x1b[2Jtitle\rx")
        panel.on_run_start(info)
        panel.on_step_accepted(
            make_step(
                wells=(make_well(name="W\x1b[31m" + "x" * 80), make_well(name="I", injector=True))
            )
        )
        text = draw(panel)
        panel.on_run_end(None, None)
        assert "\x1b" not in text and "\r" not in text
        assert "\\x1b" in text and "…" in text
        assert "x" * 40 not in text

    def test_the_stop_reason_is_escaped(self) -> None:
        panel, _, _ = make_panel()
        panel.on_run_start(make_info())
        panel.on_step_accepted(make_step())
        summary = types.SimpleNamespace(
            stop_reason="bad\x07reason", stopped_by_schedule=False, profile=None, steps=1
        )
        panel.on_run_end(summary, None)  # type: ignore[arg-type]
        text = draw(panel)
        assert "\x07" not in text and "stopped: bad\\x07reason" in text


class TestNarrowConsole:
    @pytest.mark.parametrize("width", [30, 50, 70, 90, 120])
    def test_no_line_is_wider_than_the_console(self, width: int) -> None:
        panel, _, _ = make_panel(width=width, padding=(0, 1))
        panel.on_run_start(make_info())
        panel.on_step_accepted(
            make_step(wells=(make_well(name="PROD-1"), make_well(name="INJ-1", injector=True)))
        )
        text = draw(panel, width=width)
        panel.on_run_end(None, None)
        assert max(len(line) for line in text.splitlines()) <= width
        # What cannot be left out stays
        assert "step" in text and "PROD-1" in text

    def test_the_last_columns_go_first(self) -> None:
        panel, _, _ = make_panel(width=60, padding=(0, 1))
        panel.on_run_start(make_info())
        panel.on_step_accepted(make_step(wells=(make_well(name="PROD-1"),)))
        text = draw(panel, width=60)
        panel.on_run_end(None, None)
        assert "BHP" in text
        assert "cum. gas" not in text

    @pytest.mark.parametrize(("width", "expected"), [(1, 2), (20, 2), (24, 3), (1000, 4)])
    def test_columns_that_fit_are_counted_from_the_first(self, width: int, expected: int) -> None:
        from bores.simulation.monitoring.panel import count_columns_that_fit

        kept = count_columns_that_fit(
            headers=("a", "bbbbbbbb", "cccccccc", "dddddddd"),
            rows=[("1", "2", "3", "4")],
            width=width,
            required=2,
        )
        assert kept == expected
