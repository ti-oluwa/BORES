"""Tests for `bores.outputs.run`: the summary files a run writes as it goes."""

import datetime
import hashlib
import shutil
import types
import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

import bores.outputs.run as outputs_run
from bores.deck import DeckFile
from bores.errors import FileLockError, SimulationCaseError
from bores.files.locks import FileLock
from bores.outputs.records import RecordFile, writer
from bores.outputs.restart import RestartCadence, RestartFile, RestartMode
from bores.outputs.run import OutputFormat, OutputPlan, RunOutputs, count_report_steps
from bores.outputs.summary import SummaryFile
from bores.reservoir.summary import BlockGasSaturation, BlockPressure
from bores.schedule.base import Schedule
from bores.schedule.summary import build_summary_items
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.results import RunSummary
from bores.simulation.control import RunHandle
from bores.simulation.run import run
from bores.timestep.targets import PeriodicTarget, TimeTargets
from bores.types import UnitSystem
from bores.wells.summary import (
    FieldOilProductionRate,
    FieldOilProductionTotal,
    WellBottomHolePressure,
    WellOilProductionRate,
)
from tests.factories import DATA_DIR, SPE1_DECK, SPE3_DECK
from tests.outputs.factories import make_phases
from tests.simulation.factories import build_case, raise_in_the_schedule, with_action

pytestmark = pytest.mark.integration

REPORT_TIMES = [5.0, 10.0]
"""The days the case's schedule records its summary at."""


def build_recording_case(*, days: float = 10.0) -> SimulationCase:
    """SPE1 cut short, whose schedule records field, well and block vectors."""
    case = build_case(days=days)
    quantities = [
        FieldOilProductionRate(),
        FieldOilProductionTotal(),
        WellBottomHolePressure(well_name="PROD"),
        WellOilProductionRate(well_name="PROD"),
        BlockPressure(i=0, j=0, k=0),
        BlockGasSaturation(i=0, j=0, k=0),
    ]
    items = build_summary_items(quantities, report_times=REPORT_TIMES)
    return case.update(schedule=Schedule(items=(*case.schedule.items, *items)))


def run_to_end(
    *, case: SimulationCase, plan: OutputPlan | None, restart: RunCheckpoint | None = None
) -> RunSummary:
    """Runs the case and gives its summary."""
    updates = list(run(case, outputs=plan, restart=restart))
    return updates[-1]


class TestSummaryFilesOfARun:
    @pytest.fixture(scope="class")
    def written(
        self, tmp_path_factory: pytest.TempPathFactory
    ) -> tuple[SimulationCase, Path, int]:
        directory = tmp_path_factory.mktemp("written")
        case = build_recording_case()
        summary = run_to_end(case=case, plan=OutputPlan(directory=directory))
        return case, directory, summary.steps

    def test_a_row_is_written_for_the_start_and_for_every_accepted_step(self, written) -> None:
        _, directory, steps = written
        times, _ = SummaryFile(directory / "CASE.UNSMRY").read("FOPR")
        assert len(times) == steps + 1
        assert times[0] == 0.0
        assert np.all(np.diff(times) > 0)

    def test_the_rows_at_the_times_the_case_records_hold_what_it_recorded(self, written) -> None:
        case, directory, _ = written
        file = SummaryFile(directory / "CASE.UNSMRY")
        for key in ("FOPR", "FOPT", "WBHP:PROD", "WOPR:PROD", "BPR:1,1,1", "BGSAT:1,1,1"):
            file_times, file_values = file.read(key)
            recorded_times, recorded_values = case.summary.series(key)
            assert len(recorded_times) == len(REPORT_TIMES)
            for time, recorded in zip(recorded_times, recorded_values, strict=True):
                row = int(np.argmin(np.abs(file_times - time)))
                assert file_times[row] == pytest.approx(time, rel=1e-6)
                assert file_values[row] == pytest.approx(recorded, rel=1e-6)

    def test_the_first_row_has_no_rates_and_the_pressure_of_the_wells_cell_for_a_well(
        self, written
    ) -> None:
        case, directory, _ = written
        file = SummaryFile(directory / "CASE.UNSMRY")
        assert file.read("FOPR")[1][0] == 0.0
        wells = case.model.wells
        assert wells is not None
        first = wells.perforations.connection_rows(well_row=wells.well_row(name="PROD"))[0]
        cell = wells.perforations.get_cell_index(row=first)
        assert file.read("WBHP:PROD")[1][0] == pytest.approx(
            case.initial_state.pressure[cell], rel=1e-6
        )

    def test_the_specification_names_the_vectors_with_their_units(self, written) -> None:
        _, directory, _ = written
        file = SummaryFile(directory / "CASE.SMSPEC")
        assert {"FOPR", "FOPT", "WBHP:PROD"} <= set(file.keys)
        assert file.units["FOPR"] == "STB/DAY"
        assert file.units["WBHP:PROD"] == "PSIA"

    def test_a_text_form_holds_the_same_rows(self, tmp_path: Path) -> None:
        plan = OutputPlan(
            directory=tmp_path, formats=(OutputFormat.BINARY, OutputFormat.FORMATTED)
        )
        run_to_end(case=build_recording_case(days=3.0), plan=plan)
        binary = SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")
        text = SummaryFile(tmp_path / "CASE.FUNSMRY").read("FOPR")
        np.testing.assert_allclose(text[1], binary[1], rtol=1e-6)
        np.testing.assert_allclose(text[0], binary[0], rtol=1e-6)


class TestFilesThatAreThere:
    def test_a_run_whose_files_exist_is_refused_before_it_starts(self, tmp_path: Path) -> None:
        plan = OutputPlan(directory=tmp_path)
        (tmp_path / "CASE.UNSMRY").write_bytes(b"kept")
        with pytest.raises(FileExistsError, match="overwrite=True"):
            next(run(build_recording_case(), outputs=plan))
        assert (tmp_path / "CASE.UNSMRY").read_bytes() == b"kept"

    def test_overwrite_replaces_them(self, tmp_path: Path) -> None:
        (tmp_path / "CASE.UNSMRY").write_bytes(b"old")
        plan = OutputPlan(directory=tmp_path, overwrite=True)
        run_to_end(case=build_recording_case(days=3.0), plan=plan)
        times, _ = SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")
        assert times[0] == 0.0

    def test_overwrite_leaves_no_file_of_the_earlier_run(self, tmp_path: Path) -> None:
        old = ["CASE.EGRID", "CASE.INIT", "CASE.UNRST", "CASE.ESMRY", "CASE.PRT", "CASE.DBG"]
        old += ["CASE.MSG", "CASE.FUNSMRY", "CASE.S0004", "CASE.RFT"]
        kept = ["CASE.DATA", "OTHER.UNRST", "CASE.txt"]
        for name in old + kept:
            (tmp_path / name).write_bytes(b"old")
        plan = OutputPlan(
            directory=tmp_path,
            overwrite=True,
            grid=False,
            initial=False,
            restart=None,
            reports=(),
        )

        run_to_end(case=build_recording_case(days=3.0), plan=plan)

        assert [name for name in old if (tmp_path / name).exists()] == []
        assert all((tmp_path / name).read_bytes() == b"old" for name in kept)

    def test_a_run_that_finishes_as_this_one_claims_the_files_has_it_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        acquire = FileLock.acquire

        def acquire_after_another_run(lock: FileLock, *, wait: float | None = None) -> FileLock:
            (tmp_path / "CASE.UNSMRY").write_bytes(b"theirs")
            return acquire(lock, wait=wait)

        monkeypatch.setattr(FileLock, "acquire", acquire_after_another_run)
        with pytest.raises(FileExistsError):
            RunOutputs(plan=OutputPlan(directory=tmp_path))

        monkeypatch.setattr(FileLock, "acquire", acquire)
        outputs = RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True))
        outputs.finish(step=0, time=0.0)
        outputs.release()

    def test_the_file_that_claims_the_outputs_is_gone_after_the_run(self, tmp_path: Path) -> None:
        run_to_end(case=build_recording_case(days=3.0), plan=OutputPlan(directory=tmp_path))
        assert (tmp_path / "CASE.UNSMRY").exists()
        assert not (tmp_path / ".CASE.outputs.writer").exists()

    def test_a_run_whose_files_are_being_written_by_another_is_refused(
        self, tmp_path: Path
    ) -> None:
        first = RunOutputs(plan=OutputPlan(directory=tmp_path))
        try:
            with pytest.raises(FileLockError):
                RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True))
        finally:
            first.finish(step=0, time=0.0)
            first.release()
        second = RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True))
        second.finish(step=0, time=0.0)
        second.release()


class TestFailedWrites:
    def test_a_write_that_fails_is_recorded_and_the_next_step_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_record = writer.write_record
        failures = {"left": 2}

        def failing(**options: typing.Any) -> None:
            if failures["left"] and options["record"].name == "PARAMS":
                failures["left"] -= 1
                raise OSError("the disk is full")
            write_record(**options)

        monkeypatch.setattr(writer, "write_record", failing)
        summary = run_to_end(case=build_recording_case(), plan=OutputPlan(directory=tmp_path))
        assert [error.kind for error in summary.output_errors] == ["OSError"]
        error = summary.output_errors[0]
        assert error.message == "the disk is full"
        assert error.count == 2
        assert (error.step, error.last_step) == (0, 1)
        file = SummaryFile(tmp_path / "CASE.UNSMRY")
        times, _ = file.read("FOPR")
        assert len(times) == summary.steps + 1 - 2
        assert np.all(np.diff(times) > 0)

    def test_a_run_that_wrote_everything_has_no_errors(self, tmp_path: Path) -> None:
        summary = run_to_end(
            case=build_recording_case(days=3.0), plan=OutputPlan(directory=tmp_path)
        )
        assert summary.output_errors == []


class TestFilesOfARunThatBreaks:
    def test_the_rows_before_the_break_are_in_files_that_read(self, tmp_path: Path) -> None:
        case = with_action(case=build_recording_case(), action=raise_in_the_schedule)
        with pytest.raises(SimulationCaseError):
            run_to_end(case=case, plan=OutputPlan(directory=tmp_path))
        times, values = SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")
        assert len(times) > 1
        assert times[-1] < 5.0
        assert typing.cast("float", values[-1]) >= 0.0


def build_stepped_case() -> SimulationCase:
    """The recording case, made to land on a report step at days 3 and 6 too."""
    case = build_recording_case()
    return case.update(time_targets=TimeTargets(times=(3.0, 6.0, 10.0)))


class TestContinuedRun:
    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, RunCheckpoint]:
        root = tmp_path_factory.mktemp("continued")
        whole = OutputPlan(directory=root / "whole", column_summary=True)
        run_to_end(case=build_stepped_case(), plan=whole)
        cut = OutputPlan(directory=root / "cut", column_summary=True)
        stepper = run(build_stepped_case(), outputs=cut, yield_states=False)
        checkpoint = None
        for item in stepper:
            if checkpoint is None and item.time >= 3.0:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
            elif checkpoint is not None and item.time > checkpoint.time:
                break
        stepper.close()
        assert checkpoint is not None
        run_to_end(case=build_stepped_case(), plan=cut, restart=checkpoint)
        return root / "whole", root / "cut", checkpoint

    @pytest.mark.parametrize("name", ["CASE.SMSPEC", "CASE.UNSMRY", "CASE.UNRST", "CASE.ESMRY"])
    def test_the_files_of_a_run_that_was_stopped_and_continued_equal_those_of_a_whole_run(
        self, runs: tuple[Path, Path, RunCheckpoint], name: str
    ) -> None:
        whole, cut, checkpoint = runs
        assert checkpoint.time >= 3.0
        assert (cut / name).read_bytes() == (whole / name).read_bytes()

    def test_the_summary_vectors_must_be_those_of_the_files_it_continues(
        self, runs: tuple[Path, Path, RunCheckpoint], tmp_path: Path
    ) -> None:
        _, cut, checkpoint = runs
        for name in ("CASE.SMSPEC", "CASE.UNSMRY", "CASE.UNRST"):
            shutil.copy(cut / name, tmp_path / name)
        case = build_case(days=10.0)  # records no vectors, which the files do
        with pytest.raises(SimulationCaseError, match="other vectors"):
            run_to_end(case=case, plan=OutputPlan(directory=tmp_path), restart=checkpoint)

    def test_a_continued_run_without_files_starts_them_with_what_the_checkpoint_recorded(
        self, runs: tuple[Path, Path, RunCheckpoint], tmp_path: Path
    ) -> None:
        _, _, checkpoint = runs
        run_to_end(
            case=build_stepped_case(), plan=OutputPlan(directory=tmp_path), restart=checkpoint
        )
        times, _ = SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")
        assert times[0] == pytest.approx(5.0, rel=1e-6)
        assert times[-1] == pytest.approx(10.0, rel=1e-6)


class TestReportStepNumbers:
    @pytest.fixture(scope="class")
    def written(self, tmp_path_factory: pytest.TempPathFactory) -> Path:
        directory = tmp_path_factory.mktemp("numbered")
        run_to_end(
            case=build_stepped_case(), plan=OutputPlan(directory=directory, column_summary=True)
        )
        return directory

    def test_the_steps_between_two_times_the_case_lands_on_are_one_report_step(
        self, written: Path
    ) -> None:
        with RecordFile(written / "CASE.UNSMRY") as file:
            numbers = [
                int(file.read(entry)[0]) for entry in file.entries if entry.name == "SEQHDR"
            ]
            steps = sum(1 for entry in file.entries if entry.name == "MINISTEP")
        assert numbers == [1, 2, 3]
        assert steps > len(numbers)

    def test_the_column_file_names_the_report_step_each_one_ends(self, written: Path) -> None:
        with RecordFile(written / "CASE.ESMRY") as file:
            ended = [int(value) for value in file["RSTEP"].read()]
        assert [value for value in ended if value] == [1, 2, 3]
        assert ended[-1] == 3
        assert ended[0] == 0

    def test_the_report_step_a_row_ends_is_that_of_the_time_it_ends_at(
        self, written: Path
    ) -> None:
        times, _ = SummaryFile(written / "CASE.UNSMRY").read("FOPR")
        with RecordFile(written / "CASE.ESMRY") as file:
            ended = np.array(file["RSTEP"].read())
        assert times[ended > 0] == pytest.approx([3.0, 6.0, 10.0], rel=1e-6)


SPE9_DECK = DATA_DIR / "spe9" / "SPE9_CP.DATA"
"""The corner-point SPE9 deck, which has the most wells and the least regular grid of the three."""


def digest_states(*, case: SimulationCase, plan: OutputPlan | None) -> str:
    """Hashes the pressure and saturations of every state a run yields."""
    digest = hashlib.sha256()
    for update in run(case, outputs=plan, yield_states=True):
        assert update.state is not None
        reservoir = update.state.reservoir
        for array in (
            reservoir.pressure,
            reservoir.water_saturation,
            reservoir.oil_saturation,
            reservoir.gas_saturation,
        ):
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class TestOutputsDoNotChangeTheRun:
    @pytest.mark.parametrize(
        "deck",
        [
            pytest.param(SPE1_DECK, id="spe1"),
            pytest.param(SPE3_DECK, id="spe3"),
            pytest.param(SPE9_DECK, id="spe9-cp", marks=pytest.mark.slow),
        ],
    )
    def test_every_state_of_a_run_is_the_same_bit_for_bit_with_the_files_on_and_off(
        self, tmp_path: Path, deck: Path
    ) -> None:
        def make_case() -> SimulationCase:
            return SimulationCase.from_deck(DeckFile(deck, encoding="latin-1"), temperature=200.0)

        without = digest_states(case=make_case(), plan=None)
        plan = OutputPlan(directory=tmp_path, column_summary=True, initial=True)
        assert digest_states(case=make_case(), plan=plan) == without


class TestSummaryAtReportStepsOnly:
    def test_rows_are_written_at_the_start_the_report_steps_and_the_end(
        self, tmp_path: Path
    ) -> None:
        run_to_end(
            case=build_stepped_case(),
            plan=OutputPlan(directory=tmp_path, report_steps_only=True, restart=None),
        )
        times, _ = SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")
        assert times == pytest.approx([0.0, 3.0, 6.0, 10.0], rel=1e-6)

    def test_a_vector_that_keeps_a_running_total_reads_the_steps_left_out(
        self, tmp_path: Path
    ) -> None:
        whole = tmp_path / "whole"
        part = tmp_path / "part"
        run_to_end(case=build_stepped_case(), plan=OutputPlan(directory=whole, restart=None))
        run_to_end(
            case=build_stepped_case(),
            plan=OutputPlan(directory=part, report_steps_only=True, restart=None),
        )
        times, total = SummaryFile(whole / "CASE.UNSMRY").read("FOPT")
        kept_times, kept_total = SummaryFile(part / "CASE.UNSMRY").read("FOPT")
        for time, value in zip(kept_times, kept_total, strict=True):
            assert value == pytest.approx(total[np.argmin(np.abs(times - time))])

    def test_a_run_stopped_between_report_steps_ends_with_its_last_row(
        self, tmp_path: Path
    ) -> None:
        handle = RunHandle()
        plan = OutputPlan(directory=tmp_path, report_steps_only=True, restart=None)
        last = None
        for last in run(build_stepped_case(), outputs=plan, yield_states=False, handle=handle):
            if last.steps == 1:
                handle.stop("the user")
        assert last is not None
        times, _ = SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")
        assert times[-1] == pytest.approx(last.time, rel=1e-6)


class TestReportStepCountOfARun:
    def test_a_run_counts_each_time_once_and_the_count_does_not_depend_on_how_it_asks(
        self, tmp_path: Path
    ) -> None:
        targets = TimeTargets(
            times=(5.0, 10.0), periodic=(PeriodicTarget(every=5.0, start=5.0, end=100.0),)
        )
        outputs = RunOutputs(plan=OutputPlan(directory=tmp_path))
        asked = [0.0, 4.9, 5.0, 7.0, 10.0, 12.0, 50.0, 100.0, 40.0, 5000.0]
        for time in asked:
            assert outputs.count_reports(
                targets=targets, time=time, tolerance=1e-9
            ) == count_report_steps(targets=targets, time=time, tolerance=1e-9)
        assert count_report_steps(targets=targets, time=100.0, tolerance=1e-9) == 20


class TestReportStepCount:
    @pytest.mark.parametrize(
        ("targets", "time", "count"),
        [
            (TimeTargets(times=(3.0, 6.0, 10.0)), 0.0, 0),
            (TimeTargets(times=(3.0, 6.0, 10.0)), 3.0, 1),
            (TimeTargets(times=(3.0, 6.0, 10.0)), 3.5, 1),
            (TimeTargets(times=(3.0, 6.0, 10.0)), 10.0, 3),
            (TimeTargets(periodic=(PeriodicTarget(every=5.0, start=5.0),)), 14.0, 2),
            (TimeTargets(periodic=(PeriodicTarget(every=5.0, start=5.0, end=10.0),)), 40.0, 2),
        ],
    )
    def test_it_counts_the_times_the_case_lands_on_up_to_the_time(
        self, targets: TimeTargets, time: float, count: int
    ) -> None:
        assert count_report_steps(targets=targets, time=time, tolerance=1e-9) == count


class TestStaticFiles:
    @pytest.fixture(scope="class")
    def written(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[SimulationCase, Path]:
        directory = tmp_path_factory.mktemp("static")
        case = build_recording_case(days=3.0)
        run_to_end(case=case, plan=OutputPlan(directory=directory))
        return case, directory

    def test_the_grid_file_holds_the_dimensions_and_the_active_cells(
        self, written: tuple[SimulationCase, Path]
    ) -> None:
        case, directory = written
        with RecordFile(directory / "CASE.EGRID") as file:
            head = np.asarray(file["GRIDHEAD"].read())
            assert head[1:4].tolist() == [10, 10, 3]
            assert np.asarray(file["ACTNUM"].read()).sum() == case.model.reservoir.n_cells
            assert len(file["COORD"]) == 11 * 11 * 6
            assert len(file["ZCORN"]) == 8 * 10 * 10 * 3

    def test_the_properties_file_holds_the_pore_volume_in_the_units_of_a_file(
        self, written: tuple[SimulationCase, Path]
    ) -> None:
        case, directory = written
        with RecordFile(directory / "CASE.INIT") as file:
            pore_volume = np.asarray(file["PORV"].read(), dtype=np.float64)
            cubic_feet_per_barrel = 5.614583333333333
            assert pore_volume.sum() == pytest.approx(
                case.model.reservoir.pore_volumes.sum() / cubic_feet_per_barrel, rel=1e-5
            )
            assert (np.asarray(file["TRANX"].read()) >= 0).all()
            assert np.asarray(file["TRANX"].read()).any()

    def test_a_plan_can_leave_them_out(self, tmp_path: Path) -> None:
        run_to_end(
            case=build_recording_case(days=3.0),
            plan=OutputPlan(
                directory=tmp_path, grid=False, initial=False, restart=None, reports=()
            ),
        )
        assert sorted(
            path.name for path in tmp_path.iterdir() if not path.name.startswith(".")
        ) == [
            "CASE.SMSPEC",
            "CASE.UNSMRY",
        ]


class TestRunsThatTheOutputsMustNotBreak:
    def test_a_failure_in_sorting_the_connections_is_kept_for_both_static_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(**options: typing.Any) -> typing.NoReturn:
            raise ValueError("no structured order")

        monkeypatch.setattr(outputs_run, "sort_connections", failing)
        summary = run_to_end(
            case=build_stepped_case(), plan=OutputPlan(directory=tmp_path, reports=())
        )
        targets = {Path(error.target).name for error in summary.output_errors}
        assert targets == {"CASE.EGRID", "CASE.INIT"}
        assert not (tmp_path / "CASE.EGRID").exists()
        assert len(SummaryFile(tmp_path / "CASE.UNSMRY").read("FOPR")[0]) == summary.steps + 1

    @pytest.mark.parametrize("mode", list(RestartMode))
    def test_dates_past_the_year_9999_do_not_stop_the_run_or_its_restart_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RestartMode
    ) -> None:
        start = RunOutputs.start

        def starting_late(self: RunOutputs, **options: typing.Any) -> None:
            options["start_date"] = datetime.datetime(9999, 12, 28)
            start(self, **options)

        monkeypatch.setattr(RunOutputs, "start", starting_late)
        plan = OutputPlan(directory=tmp_path, reports=(), restart=RestartCadence(mode=mode))
        summary = run_to_end(case=build_stepped_case(), plan=plan)
        assert summary.output_errors == []
        with RestartFile(tmp_path / "CASE.UNRST") as restart:
            assert restart.times[0] == 0.0
            assert restart.times[-1] == pytest.approx(10.0, rel=1e-6)

    def test_a_run_that_was_refused_leaves_the_files_free_for_the_next(
        self, tmp_path: Path
    ) -> None:
        plan = OutputPlan(directory=tmp_path, reports=())
        with pytest.raises(Exception, match="display") as refused:
            next(run(build_stepped_case(), outputs=plan, display="nonsense"))  # type: ignore[arg-type]
        assert refused.value is not None
        summary = run_to_end(case=build_stepped_case(), plan=plan)
        assert summary.output_errors == []

    def test_a_stop_asked_between_report_times_still_writes_the_end_of_the_run(
        self, tmp_path: Path
    ) -> None:
        handle = RunHandle()
        plan = OutputPlan(directory=tmp_path, reports=())
        last = None
        for last in run(build_stepped_case(), outputs=plan, yield_states=False, handle=handle):
            if last.steps == 1:
                handle.stop("the user")
        assert last is not None
        assert last.time not in (3.0, 6.0, 10.0)
        with RestartFile(tmp_path / "CASE.UNRST") as restart:
            assert restart.times[-1] == pytest.approx(last.time, rel=1e-6)


class TestRunStoppedBetweenReportTimes:
    @pytest.mark.parametrize(
        "restart",
        [RestartCadence(mode=RestartMode.REPORT_STEPS), RestartCadence(mode=RestartMode.YEARLY)],
        ids=["report-steps", "yearly"],
    )
    def test_continuing_it_gives_the_files_of_a_run_that_was_never_stopped(
        self, tmp_path: Path, restart: RestartCadence
    ) -> None:
        run_to_end(
            case=build_stepped_case(),
            plan=OutputPlan(directory=tmp_path / "whole", restart=restart),
        )
        cut = OutputPlan(directory=tmp_path / "cut", restart=restart)
        handle = RunHandle()
        checkpoint = None
        for item in run(build_stepped_case(), outputs=cut, yield_states=False, handle=handle):
            if item.steps == 1:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                handle.stop("the user")
        assert checkpoint is not None
        assert checkpoint.time not in (3.0, 6.0, 10.0)
        run_to_end(case=build_stepped_case(), plan=cut, restart=checkpoint)
        for name in ("CASE.UNSMRY", "CASE.UNRST"):
            assert (tmp_path / "cut" / name).read_bytes() == (
                tmp_path / "whole" / name
            ).read_bytes()


class FixedVector:
    """A summary vector that reads one number, for runs that need no simulation."""

    def __init__(self, *, key: str, value: float) -> None:
        self.key = key
        self.value = value

    def __call__(self, model: object, context: object) -> float:
        return self.value


def write_fixed_run(*, directory: Path, values: dict[str, float]) -> Path:
    """Writes the summary files of three steps of vectors that read the numbers given."""
    quantities = {key: FixedVector(key=key, value=value) for key, value in values.items()}
    outputs = RunOutputs(
        plan=OutputPlan(directory=directory, column_summary=True, reports=(), restart=None)
    )
    outputs.start(
        quantities=quantities,  # type: ignore[arg-type]
        unit_system=UnitSystem.FIELD,
        dimensions=(2, 2, 2),
        start_date=None,
        phases=make_phases(),
    )
    model = typing.cast("typing.Any", types.SimpleNamespace(wells=None))
    for step in range(3):
        context = typing.cast("typing.Any", types.SimpleNamespace(time=float(step), extra={}))
        outputs.step(
            model=model, context=context, step=step, is_report=step > 0, report_steps=step
        )
    outputs.finish(step=2, time=2.0)
    outputs.release()
    assert outputs.errors == []
    return directory


class TestVectorsOfAwkwardNames:
    def test_two_wells_that_share_their_first_eight_characters_keep_their_own_columns(
        self, tmp_path: Path
    ) -> None:
        write_fixed_run(
            directory=tmp_path,
            values={"FOPR": 10.0, "WOPR:PRODUCER-1": 1.0, "WOPR:PRODUCER-2": 2.0},
        )
        with RecordFile(tmp_path / "CASE.ESMRY") as file:
            columns = {name: np.asarray(file[name].read()) for name in ("V2", "V3", "V4")}
            keys = [str(key) for key in file["KEYCHECK"].read()]
        assert keys[2:] == ["FOPR", "WOPR:PRODUCER-1", "WOPR:PRODUCER-2"]
        assert columns["V2"].tolist() == [10.0] * 3
        assert columns["V3"].tolist() == [1.0] * 3
        assert columns["V4"].tolist() == [2.0] * 3

    def test_a_well_name_with_a_letter_that_has_a_mark_is_written_without_it(
        self, tmp_path: Path
    ) -> None:
        write_fixed_run(directory=tmp_path, values={"WOPR:PUÑO-1": 1.0})
        with RecordFile(tmp_path / "CASE.SMSPEC") as file:
            names = [str(name).strip() for name in file["WGNAMES"].read()]
        assert "PUNO-1" in names


class TestSeparateFilesOfARun:
    """A file for each report step holds what the one file of the run holds."""

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
        root = tmp_path_factory.mktemp("separate")
        run_to_end(case=build_stepped_case(), plan=OutputPlan(directory=root / "one"))
        run_to_end(
            case=build_stepped_case(), plan=OutputPlan(directory=root / "each", unified=False)
        )
        return root / "one", root / "each"

    def test_there_is_a_file_for_each_report_step_and_no_file_of_the_whole_run(
        self, runs: tuple[Path, Path]
    ) -> None:
        _, each = runs
        names = sorted(path.name for path in each.iterdir() if path.suffix[1:2] in "SX")
        assert names == [
            "CASE.S0001",
            "CASE.S0002",
            "CASE.S0003",
            "CASE.SMSPEC",
            "CASE.X0000",
            "CASE.X0001",
            "CASE.X0002",
            "CASE.X0003",
        ]
        assert not (each / "CASE.UNSMRY").exists()
        assert not (each / "CASE.UNRST").exists()

    def test_the_summary_reads_as_that_of_the_one_file(self, runs: tuple[Path, Path]) -> None:
        one, each = runs
        with SummaryFile(one / "CASE") as whole, SummaryFile(each / "CASE") as parts:
            for key in whole.keys:
                np.testing.assert_array_equal(parts.read(key)[1], whole.read(key)[1])

    def test_a_restart_file_of_one_step_holds_the_group_of_that_step(
        self, runs: tuple[Path, Path]
    ) -> None:
        one, each = runs
        with RestartFile(one / "CASE.UNRST") as whole, RestartFile(each / "CASE.X0002") as part:
            assert part.sequences.tolist() == [2]
            np.testing.assert_array_equal(
                part.read("PRESSURE", group=0), whole.read("PRESSURE", group=2)
            )

    def test_another_reader_takes_the_files(self, runs: tuple[Path, Path]) -> None:
        resfo = pytest.importorskip("resfo")
        _, each = runs
        names = [name.strip() for name, _ in resfo.read(each / "CASE.X0001")]
        assert names[0] == "INTEHEAD"
        assert "PRESSURE" in names

    def test_a_stopped_and_continued_run_writes_the_bytes_of_a_whole_run(
        self, runs: tuple[Path, Path], tmp_path: Path
    ) -> None:
        _, whole = runs
        plan = OutputPlan(directory=tmp_path, unified=False)
        stepper = run(build_stepped_case(), outputs=plan, yield_states=False)
        checkpoint = None
        for item in stepper:
            if checkpoint is None and item.time >= 3.0:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
            elif checkpoint is not None and item.time > 6.0:
                break
        stepper.close()
        assert checkpoint is not None

        run_to_end(case=build_stepped_case(), plan=plan, restart=checkpoint)

        written = sorted(path.name for path in whole.iterdir() if path.suffix[1:2] in "SX")
        assert (
            sorted(path.name for path in tmp_path.iterdir() if path.suffix[1:2] in "SX") == written
        )
        for name in written:
            assert (tmp_path / name).read_bytes() == (whole / name).read_bytes(), name

    def test_overwrite_removes_the_files_a_longer_run_left(self, tmp_path: Path) -> None:
        (tmp_path / "CASE.S0009").write_bytes(b"old")
        plan = OutputPlan(directory=tmp_path, unified=False)
        with pytest.raises(FileExistsError, match="overwrite=True"):
            run_to_end(case=build_stepped_case(), plan=plan)

        run_to_end(case=build_stepped_case(), plan=attrs.evolve(plan, overwrite=True))

        assert not (tmp_path / "CASE.S0009").exists()


class TestWhereARunWrites:
    """`outputs` says whether to write, and where."""

    @pytest.mark.parametrize("outputs", [None, False])
    def test_nothing_is_written_unless_asked(
        self, outputs: bool | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("BORES_OUTPUT_DIR", str(tmp_path / "set"))
        list(run(build_case(days=1.0), outputs=outputs))
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("variable", "root"), [(None, "outputs"), ("set", "set")], ids=["default", "variable"]
    )
    def test_true_writes_under_a_directory_of_the_case(
        self,
        variable: str | None,
        root: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        if variable is None:
            monkeypatch.delenv("BORES_OUTPUT_DIR", raising=False)
        else:
            monkeypatch.setenv("BORES_OUTPUT_DIR", variable)
        case = build_case(days=1.0)
        name = case.runspec.output_options.file_name
        assert name is not None

        list(run(case, outputs=True))

        assert (tmp_path / root / name / f"{name}.UNSMRY").exists()

    def test_a_directory_takes_the_files_of_the_deck(self, tmp_path: Path) -> None:
        case = build_case(days=1.0)
        name = case.runspec.output_options.file_name

        list(run(case, outputs=tmp_path))

        assert (tmp_path / f"{name}.UNSMRY").exists()
