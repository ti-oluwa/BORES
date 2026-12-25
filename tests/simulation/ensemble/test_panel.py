"""Tests for `bores.simulation.ensemble.panel`."""

import io
import json
import logging
import threading
import typing
from pathlib import Path

import pytest
from rich.console import Console

from bores.errors import ValidationError
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.observers import EnsembleInfo, MemberProgress
from bores.simulation.ensemble.panel import EnsemblePanelObserver
from bores.simulation.ensemble.results.base import EnsembleSummary, MemberFailure, MemberResult
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.reports import RunInfo, StepReport

METRIC = Metric(name="load", compute=lambda context: 2.0, unit="kW")
RUN = RunInfo(
    simulation_time=100.0, n_cells=1, n_active_cells=1, components=("oil",), precision="float64"
)


class Clock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


def make_report(*, step: int, days: float, balance: float = 2e-6) -> StepReport:
    return StepReport(
        step=step,
        time=days,
        step_size=1.5,
        cuts=0,
        newton_iterations=3,
        switches=0,
        maximum_pressure_change=0.0,
        maximum_saturation_change=0.0,
        cnv=(),
        mass_balance=(balance, balance / 2),
        worst_cell=None,
        average_pressure=4000.0,
        minimum_pressure=3000.0,
        maximum_pressure=5000.0,
        wall_time=0.1,
        metrics={"load": 2.0},
    )


def make_progress(*, member: str, step: int, days: float, **options: typing.Any) -> MemberProgress:
    return MemberProgress(
        member=member,
        report=make_report(step=step, days=days, **options),
        rejections=2,
        newton_iterations=3 * step,
    )


def make_result(
    *, member: str, status: MemberState, directory: Path, **options: typing.Any
) -> MemberResult:
    return MemberResult(id=member, status=status, directory=directory, **options)


def make_panel(
    *, width: int = 160, terminal: bool = True, **options: typing.Any
) -> tuple[EnsemblePanelObserver, Console, Clock]:
    console = Console(
        width=width, file=io.StringIO(), force_terminal=terminal, record=True, color_system=None
    )
    panel = EnsemblePanelObserver(console=console, **options)
    clock = Clock()
    panel.now = clock  # type: ignore[method-assign]
    return panel, console, clock


def start(
    panel: EnsemblePanelObserver, *, members: tuple[str, ...] = ("a", "b", "c", "d"), **options
) -> None:
    panel.on_ensemble_start(
        EnsembleInfo(name="sweep", member_ids=members, metrics=(METRIC,), **options)
    )


def draw(panel: EnsemblePanelObserver, console: Console) -> str:
    # Not the panel's own console, whose live display adds what it drew before
    output = Console(width=console.width, file=io.StringIO(), record=True, color_system=None)
    output.print(panel.render())
    return output.export_text()


class TestTotals:
    """The line above the table: where the ensemble is, how fast it goes and when it is done."""

    def test_it_counts_the_members_by_where_they_are(self, tmp_path: Path) -> None:
        panel, console, _ = make_panel()
        start(panel, resumed_ids=("d",))
        panel.on_member_start("a", RUN)
        panel.on_member_start("b", RUN)
        panel.on_member_end(
            make_result(member="a", status=MemberState.FINISHED, directory=tmp_path)
        )
        failure = MemberFailure(kind=FailureKind.SIMULATION, message="it diverged")
        panel.on_member_end(
            make_result(member="b", status=MemberState.FAILED, directory=tmp_path, failure=failure)
        )
        panel.on_member_start("c", RUN)
        text = draw(panel, console)
        (totals,) = [line for line in text.splitlines() if " ended" in line]
        assert "3 of 4 ended, 1 running, 1 failed" in totals
        assert "queued" not in totals
        assert panel.counts()["finished"] == 2
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)

    def test_it_counts_the_members_not_yet_started_as_queued(self) -> None:
        panel, console, _ = make_panel()
        start(panel)
        panel.on_member_start("a", RUN)
        assert "1 queued" not in draw(panel, console)
        assert "3 queued" in draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)

    def test_it_estimates_the_time_left_from_the_progress_of_the_running_members(self) -> None:
        panel, console, clock = make_panel()
        start(panel, members=("a", "b"))
        panel.on_member_start("a", RUN)
        panel.on_member_start("b", RUN)
        clock.seconds = 100.0
        panel.on_member_progress(make_progress(member="a", step=5, days=50.0))
        panel.on_member_progress(make_progress(member="b", step=5, days=50.0))
        rate, left = panel.estimate()
        assert rate == pytest.approx(3600.0 * 1.0 / 100.0)
        assert left == pytest.approx(100.0)
        assert "36.0 members/h" in draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a", "b")), None)

    def test_it_makes_no_estimate_before_anything_is_done(self) -> None:
        panel, _, clock = make_panel()
        start(panel)
        clock.seconds = 10.0
        assert panel.estimate() == (None, None)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=()), None)


class TestMemberRows:
    """What each member's row says."""

    def test_a_running_member_shows_its_work_its_balance_and_its_time(self) -> None:
        panel, console, clock = make_panel()
        start(panel)
        panel.on_member_start("a", RUN)
        clock.seconds = 60.0
        panel.on_member_progress(make_progress(member="a", step=5, days=25.0))
        text = draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        (row,) = [line for line in text.splitlines() if " a " in line]
        for cell in ("25", "1.5", "2.0e-06", "1m 00s", "3m 00s", "2 kW"):
            assert cell in row

    def test_a_member_that_ended_shows_its_memory_attempts_and_why_it_failed(
        self, tmp_path: Path
    ) -> None:
        panel, console, _ = make_panel()
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_retry("a", 2, MemberFailure(kind=FailureKind.CRASHED, message="exit 3"))
        panel.on_member_start("a", RUN)
        failure = MemberFailure(kind=FailureKind.OUT_OF_MEMORY, message="killed\x1b[2K")
        panel.on_member_end(
            make_result(
                member="a",
                status=MemberState.FAILED,
                directory=tmp_path,
                failure=failure,
                peak_memory=512 * 2**20,
                attempts=2,
                wall_time=75.0,
                summary=RunSummary(steps=9, rejections=1, newton_iterations=20, time=40.0),
            )
        )
        text = draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        (row,) = [line for line in text.splitlines() if " a " in line and "failed" in line]
        for cell in ("512 MiB", "1m 15s", "40"):
            assert cell in row
        assert "a: out_of_memory: killed\\x1b[2K" in text
        assert "\x1b" not in text

    def test_a_long_id_is_cut_and_the_members_beyond_the_rows_are_counted(self) -> None:
        panel, console, _ = make_panel(maximum_rows=2)
        ids = ("x" * 60, "b", "c")
        start(panel, members=ids)
        for member in ids:
            panel.on_member_start(member, RUN)
        text = draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=ids), None)
        assert "x" * 60 not in text and "…" in text
        assert "... and 1 more" in text


class TestNarrowTerminal:
    """What the table leaves out when the terminal is narrow, so no line runs past its edge."""

    @pytest.mark.parametrize("width", [40, 70, 100, 200])
    def test_no_line_is_wider_than_the_terminal(self, width: int) -> None:
        panel, console, _ = make_panel(width=width)
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_progress(make_progress(member="a", step=5, days=25.0))
        text = draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert all(len(line) <= width for line in text.splitlines())

    def test_the_wider_the_terminal_the_more_columns(self) -> None:
        shown = []
        for width in (60, 120, 200):
            panel, console, _ = make_panel(width=width)
            start(panel)
            panel.on_member_start("a", RUN)
            panel.on_member_progress(make_progress(member="a", step=5, days=25.0))
            (header,) = [line for line in draw(panel, console).splitlines() if "member" in line]
            panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
            shown.append(len(header.split()))
        assert shown == sorted(shown) and shown[0] < shown[-1]


class TestLiveFrames:
    """What stays on the terminal: output written during the display, and the last frame."""

    def test_a_line_written_during_the_display_first_takes_the_frame_away(self) -> None:
        panel, console, _ = make_panel(width=100)
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_progress(make_progress(member="a", step=2, days=10.0))
        height = len(draw(panel, console).splitlines())
        assert panel.live is not None
        panel.live.refresh()
        console.print("a line from elsewhere")
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        written = typing.cast("io.StringIO", console.file).getvalue()
        before = written.split("a line from elsewhere")[0]
        assert before.endswith("\x1b[2K" + "\x1b[1A\x1b[2K" * (height - 1))

    def test_the_last_frame_does_not_say_compiling(self) -> None:
        panel, console, _ = make_panel(width=100)
        start(panel, pilot=True)
        assert "compiling" in draw(panel, console)
        panel.on_member_start("a", RUN)
        panel.on_member_progress(make_progress(member="a", step=1, days=5.0))
        assert "compiling" not in draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert "compiling" not in console.export_text()

    def test_compiling_goes_when_the_ensemble_ends_before_any_step(self) -> None:
        panel, console, _ = make_panel(width=100)
        start(panel, pilot=True)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert "compiling" not in draw(panel, console)

    @pytest.mark.parametrize("width", [80, 100, 160, 300])
    def test_the_frame_is_as_wide_whatever_it_shows(self, width: int) -> None:
        panel, console, _ = make_panel(width=width)
        start(panel, pilot=True)
        widths = {max(map(len, draw(panel, console).splitlines()))}
        panel.on_member_start("a", RUN)
        widths.add(max(map(len, draw(panel, console).splitlines())))
        panel.on_member_progress(make_progress(member="a", step=5, days=25.0))
        widths.add(max(map(len, draw(panel, console).splitlines())))
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert len(widths) == 1


class TestFailuresInTheDisplay:
    """The panel never raises, so a bad member or a bad metric cannot end the ensemble's display."""

    def test_a_metric_that_cannot_be_shown_is_a_question_mark(self) -> None:
        panel, console, _ = make_panel()
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_progress(make_progress(member="a", step=5, days=25.0))
        panel.rows["a"].metrics["load"] = "not a number"  # type: ignore[assignment]
        text = draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        (row,) = [line for line in text.splitlines() if " a " in line]
        assert "?" in row

    def test_a_panel_that_cannot_be_built_says_so_once(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from rich.text import Text

        panel, _, _ = make_panel()
        start(panel)

        def fail(**_: typing.Any) -> typing.NoReturn:
            raise RuntimeError("no table")

        monkeypatch.setattr(panel, "build_row", fail)
        panel.on_member_start("a", RUN)
        with caplog.at_level(logging.WARNING, logger="bores.simulation.ensemble.panel"):
            first = panel.render_safely()
            second = panel.render_safely()
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert isinstance(first, Text) and isinstance(second, Text)
        assert "0 of 4 ended" in first.plain
        assert len(caplog.records) == 1

    @pytest.mark.parametrize(
        "hook, arguments",
        [
            ("on_member_start", ("a", object())),
            ("on_member_progress", (object(),)),
            ("on_member_retry", ("a", 2, object())),
            ("on_member_end", (object(),)),
        ],
    )
    def test_a_hook_given_what_it_cannot_read_logs_once_and_does_not_raise(
        self,
        hook: str,
        arguments: tuple[typing.Any, ...],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        panel, _, _ = make_panel()
        start(panel)
        with caplog.at_level(logging.WARNING, logger="bores.simulation.ensemble.panel"):
            getattr(panel, hook)(*arguments)
            getattr(panel, hook)(*arguments)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert len(caplog.records) == 1

    def test_the_end_gives_the_terminal_back_even_if_the_display_cannot_stop(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        panel, _, _ = make_panel()
        start(panel)
        assert panel.live is not None
        monkeypatch.setattr(panel.live, "stop", lambda: (_ for _ in ()).throw(OSError("closed")))
        with caplog.at_level(logging.WARNING, logger="bores.simulation.ensemble.panel"):
            panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert panel.live is None
        panel.live = None
        assert "cannot stop" in caplog.text

    def test_an_interrupted_ensemble_is_shown_as_failed(self) -> None:
        panel, console, _ = make_panel()
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_ensemble_end(
            EnsembleSummary(name="sweep", member_ids=("a",)), KeyboardInterrupt()
        )
        assert "failed: KeyboardInterrupt" in draw(panel, console)

    def test_a_display_that_cannot_start_draws_nothing_and_still_counts(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import rich.live

        def fail(*arguments: typing.Any, **options: typing.Any) -> typing.NoReturn:
            raise RuntimeError("only one live display at a time")

        monkeypatch.setattr(rich.live.Live, "start", fail)
        panel, console, _ = make_panel()
        with caplog.at_level(logging.WARNING, logger="bores.simulation.ensemble.panel"):
            start(panel)
        panel.on_member_start("a", RUN)
        assert panel.live is None and "cannot start" in caplog.text
        assert "0 of 4 ended, 1 running" in draw(panel, console)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)


class TestOutputThatIsNoTerminal:
    """Where nothing updates in place, a line is written for each member that ends."""

    def test_a_line_is_written_for_each_member_that_ends(self, tmp_path: Path) -> None:
        panel, console, _ = make_panel(terminal=False)
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_end(
            make_result(member="a", status=MemberState.FINISHED, directory=tmp_path)
        )
        written = console.export_text()
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert "a: finished; 1 of 4 ended, 0 running" in written

    def test_a_terminal_gets_no_extra_lines(self, tmp_path: Path) -> None:
        panel, console, _ = make_panel(terminal=True)
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_end(
            make_result(member="a", status=MemberState.FINISHED, directory=tmp_path)
        )
        assert "a: finished;" not in console.export_text()
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)


class TestSavedRecord:
    """The snapshots of the table saved to a file, to read after the run."""

    def read(self, path: Path) -> list[dict[str, typing.Any]]:
        return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]

    def test_nothing_is_saved_by_default(self, tmp_path: Path) -> None:
        panel, _, _ = make_panel()
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_end(
            make_result(member="a", status=MemberState.FINISHED, directory=tmp_path)
        )
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert panel.record is None and not list(tmp_path.iterdir())

    def test_a_snapshot_has_the_totals_and_a_row_for_each_member(self, tmp_path: Path) -> None:
        path = tmp_path / "record" / "panel.jsonl"
        panel, _, clock = make_panel(record=path)
        start(panel)
        panel.on_member_start("a", RUN)
        clock.seconds = 30.0
        panel.on_member_progress(make_progress(member="a", step=5, days=25.0))
        failure = MemberFailure(kind=FailureKind.SIMULATION, message="it diverged")
        panel.on_member_start("b", RUN)
        panel.on_member_end(
            make_result(
                member="b",
                status=MemberState.FAILED,
                directory=tmp_path,
                failure=failure,
                peak_memory=2**20,
                wall_time=3.0,
            )
        )
        panel.on_ensemble_end(
            EnsembleSummary(name="sweep", member_ids=("a", "b")), RuntimeError("stopped")
        )
        snapshots = self.read(path)
        last = snapshots[-1]
        assert [one["final"] for one in snapshots][-1] is True
        assert last["name"] == "sweep" and "RuntimeError" in last["error"]
        assert (last["totals"]["running"], last["totals"]["failed"]) == (1, 1)
        by_id = {row["id"]: row for row in last["members"]}
        assert by_id["a"]["state"] == "running" and by_id["a"]["step"] == 5
        assert by_id["a"]["progress"] == pytest.approx(0.25)
        assert by_id["a"]["mass_balance"] == pytest.approx(2e-6)
        assert by_id["a"]["metrics"] == {"load": 2.0}
        assert by_id["b"]["state"] == "failed" and by_id["b"]["peak_memory"] == 2**20
        assert by_id["b"]["note"] == "simulation: it diverged"

    def test_snapshots_between_two_intervals_are_left_out(self, tmp_path: Path) -> None:
        path = tmp_path / "panel.jsonl"
        panel, _, clock = make_panel(record=path, record_interval=10.0)
        start(panel)
        panel.on_member_start("a", RUN)
        for step, seconds in ((1, 1.0), (2, 5.0), (3, 11.0), (4, 12.0), (5, 22.0)):
            clock.seconds = seconds
            panel.on_member_progress(make_progress(member="a", step=step, days=float(step)))
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        steps = [one["members"][0]["step"] if one["members"] else 0 for one in self.read(path)]
        assert steps == [0, 3, 5, 5]

    def test_the_file_is_bounded_and_keeps_the_latest_snapshots(self, tmp_path: Path) -> None:
        path = tmp_path / "panel.jsonl"
        panel, _, clock = make_panel(record=path, record_interval=0.001, maximum_record_bytes=2000)
        start(panel)
        panel.on_member_start("a", RUN)
        for step in range(1, 60):
            clock.seconds = float(step)
            panel.on_member_progress(make_progress(member="a", step=step, days=float(step)))
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        snapshots = self.read(path)
        assert 1 < len(snapshots) < 20
        assert path.stat().st_size <= 2000 + len(path.read_bytes().splitlines()[-1]) + 1
        assert snapshots[-1]["final"] is True and snapshots[-1]["members"][0]["step"] == 59

    def test_one_snapshot_larger_than_the_bound_is_still_kept(self, tmp_path: Path) -> None:
        path = tmp_path / "panel.jsonl"
        panel, _, _ = make_panel(record=path, maximum_record_bytes=1)
        start(panel)
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=()), None)
        assert len(self.read(path)) == 1

    def test_the_members_listed_are_the_running_ones_and_the_last_to_end(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "panel.jsonl"
        ids = tuple("abcdef")
        panel, _, _ = make_panel(record=path, maximum_record_members=3)
        start(panel, members=ids)
        for member in "abcde":
            panel.on_member_start(member, RUN)
        for member in "abc":
            panel.on_member_end(
                make_result(member=member, status=MemberState.FINISHED, directory=tmp_path)
            )
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=ids), None)
        last = self.read(path)[-1]
        assert [row["id"] for row in last["members"]] == ["d", "e", "c"]
        assert last["totals"]["ended"] == 3

    def test_a_number_that_json_cannot_hold_is_null(self, tmp_path: Path) -> None:
        path = tmp_path / "panel.jsonl"
        panel, _, _ = make_panel(record=path)
        start(panel)
        panel.on_member_start("a", RUN)
        panel.on_member_progress(make_progress(member="a", step=1, days=1.0, balance=float("nan")))
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert self.read(path)[-1]["members"][0]["mass_balance"] is None

    def test_a_file_that_cannot_be_written_is_logged_once_and_the_run_goes_on(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "folder"
        path.mkdir()
        panel, _, _ = make_panel(record=path)
        with caplog.at_level(logging.WARNING, logger="bores.simulation.ensemble.panel"):
            start(panel)
            panel.on_member_start("a", RUN)
            panel.on_member_end(
                make_result(member="a", status=MemberState.FINISHED, directory=tmp_path)
            )
            panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=("a",)), None)
        assert [record.getMessage().split(" (")[0] for record in caplog.records] == [
            "The ensemble panel cannot save its record"
        ]


class TestThreads:
    """The live display draws from its own thread while the ensemble's thread updates the panel."""

    def test_drawing_while_members_come_and_go_never_fails(self, tmp_path: Path) -> None:
        panel, _, _ = make_panel()
        ids = tuple(f"m{index}" for index in range(200))
        start(panel, members=ids)
        errors: list[BaseException] = []
        done = threading.Event()

        def draw_forever() -> None:
            try:
                while not done.is_set():
                    panel.render()
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=draw_forever)
        thread.start()
        try:
            for member in ids:
                panel.on_member_start(member, RUN)
                panel.on_member_progress(make_progress(member=member, step=1, days=1.0))
                panel.on_member_end(
                    make_result(member=member, status=MemberState.FINISHED, directory=tmp_path)
                )
        finally:
            done.set()
            thread.join()
        panel.on_ensemble_end(EnsembleSummary(name="sweep", member_ids=ids), None)
        assert errors == []
        assert panel.counts()["ended"] == 200


class TestPanelOptions:
    """What the panel refuses at its making."""

    @pytest.mark.parametrize(
        "options",
        [
            {"draws_per_second": 0},
            {"record_interval": 0},
            {"padding": (1,)},
            {"padding": (1, -1)},
            {"padding": (0.5, 1)},
        ],
    )
    def test_it_refuses_what_makes_no_sense(self, options: dict[str, typing.Any]) -> None:
        with pytest.raises(ValidationError):
            EnsemblePanelObserver(**options)
