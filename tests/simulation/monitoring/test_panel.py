"""Tests for `bores.simulation.monitoring.panel`."""

import types
import typing

import pytest

import bores.simulation.monitoring.panel as panel_module
from bores.errors import ValidationError
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.panel import LivePanelObserver
from tests.simulation.monitoring.factories import make_info, run_with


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
        panel = LivePanelObserver()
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


class TestBrokenPanel:
    def test_a_panel_that_cannot_draw_gives_the_terminal_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        panel = LivePanelObserver()
        panel.on_run_start(info=make_info())
        live = panel.live
        assert live is not None and live.is_started

        def fail(*arguments: typing.Any, **options: typing.Any) -> None:
            raise RuntimeError("cannot draw")

        monkeypatch.setattr(panel, "render", fail)
        with pytest.raises(RuntimeError, match="cannot draw"):
            panel.on_run_end(None, None)
        assert not live.is_started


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


class TestPanelDrawRate:
    """A step that the next one replaces before it is drawn is not rendered."""

    @pytest.mark.parametrize(
        ("draws_per_second", "drawn_count"),
        [
            (None, 2),  # the default, 4 a second: the first and the one at 0.3 s
            (1, 1),  # a second apart: only the first
            (10, 4),  # a tenth of a second apart: all but 0.3, which float round-off puts under it
            (100, 5),
        ],
    )
    def test_steps_are_rendered_at_the_rate_the_terminal_is_drawn(
        self,
        monkeypatch: pytest.MonkeyPatch,
        draws_per_second: float | None,
        drawn_count: int,
    ) -> None:
        now = [0.0]
        monkeypatch.setattr(
            panel_module, "clock", types.SimpleNamespace(perf_counter=lambda: now[0])
        )
        reports = []

        class Capture(RunObserver):
            def on_step_accepted(self, report) -> None:
                reports.append(report)

        run_with(Capture())
        options: dict[str, typing.Any] = (
            {} if draws_per_second is None else {"draws_per_second": draws_per_second}
        )
        panel = LivePanelObserver(**options)
        panel.info = make_info()
        drawn = []
        panel.live = types.SimpleNamespace(update=drawn.append)  # type: ignore[assignment]
        for second in (0.0, 0.1, 0.2, 0.3, 0.5):
            now[0] = second
            panel.on_step_accepted(reports[0])
        assert len(drawn) == drawn_count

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
        panel = LivePanelObserver()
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

        from bores.profile import NUMBER_OF_SOLVER_PHASES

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
        "setup": "precision",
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
            panel = LivePanelObserver(sections=sections)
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
