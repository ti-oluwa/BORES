"""Tests for `bores.outputs.run`: the summary files a run writes as it goes."""

import shutil
import typing
from pathlib import Path

import numpy as np
import pytest

from bores.errors import FileLockError, SimulationCaseError
from bores.outputs.records import RecordFile, writer
from bores.outputs.run import OutputFormat, OutputPlan, RunOutputs, count_report_steps
from bores.outputs.summary import SummaryFile
from bores.reservoir.summary import BlockGasSaturation, BlockPressure
from bores.schedule.base import Schedule
from bores.schedule.summary import build_summary_items
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.results import RunSummary
from bores.simulation.run import run
from bores.timestep.targets import PeriodicTarget, TimeTargets
from bores.wells.summary import (
    FieldOilProductionRate,
    FieldOilProductionTotal,
    WellBottomHolePressure,
    WellOilProductionRate,
)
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

    def test_a_run_whose_files_are_being_written_by_another_is_refused(
        self, tmp_path: Path
    ) -> None:
        first = RunOutputs(plan=OutputPlan(directory=tmp_path))
        try:
            with pytest.raises(FileLockError):
                RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True))
        finally:
            first.finish(step=0, time=0.0)
        RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True)).finish(step=0, time=0.0)


class TestFailedWrites:
    def test_a_write_that_fails_is_recorded_and_tried_again_at_the_next_step(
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
