"""Tests for `bores.simulation.case.checkpoint`."""

import attrs
import numpy as np
import pytest

from bores.errors import SimulationCaseError, StorageError, UnsafeDataError
from bores.schedule.base import Schedule, ScheduleContext
from bores.schedule.summary import SummaryReport
from bores.schedule.utils import at
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.run import run_case
from bores.wells.controls import WellTargetMode
from bores.wells.runtime.compile import WellKind
from bores.wells.schedule import MultiplyConnectionFactors, SetWellTargets
from tests.solvers.factories import make_aquifer, make_bounded_case

pytestmark = pytest.mark.integration

END = 30.0
EDIT_TIME = 6.0
CHECKPOINT_STEP = 4


def build_case(*, edit: str = "multiply") -> SimulationCase:
    """A five-spot with two aquifers whose producers lose half their connection factor part-way through the run."""
    case, _ = make_bounded_case(
        name="layered_five_spot",
        sides={
            "west": make_aquifer(
                model="carter_tracy_bounded", initial_pressure=4600.0, strength=0.01
            ),
            "east": make_aquifer(model="fetkovich", initial_pressure=4650.0, strength=0.01),
        },
        with_wells=True,
    )
    wells = case.model.wells
    assert wells is not None
    producers = tuple(
        name
        for name, kind in zip(wells.names, wells.controls.well_kinds, strict=True)
        if kind == WellKind.PRODUCER
    )
    injectors = tuple(
        name
        for name, kind in zip(wells.names, wells.controls.well_kinds, strict=True)
        if kind == WellKind.INJECTOR
    )
    actions = {
        "multiply": MultiplyConnectionFactors(well_names=producers, multiplier=0.5),
        "target": SetWellTargets(
            well_names=injectors, control_mode=WellTargetMode.BHP, value=5200.0
        ),
    }
    case = case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=END)
        ),
        schedule=Schedule(
            items=(
                *case.schedule.items,
                at(
                    time=EDIT_TIME,
                    action=actions[edit],
                ),
            )
        ),
    )
    return case


def finish(case: SimulationCase, *, restart: RunCheckpoint | None = None) -> dict[str, object]:
    """Runs `case` to its end and returns what the run leaves, to compare."""
    last = None
    for update in run_case(case, yield_states=True, restart=restart):
        last = update
    assert last is not None
    summary = last.summary
    assert summary.ledger is not None
    return {
        "pressure": np.array(last.state.reservoir.pressure),
        "water": np.array(last.state.reservoir.water_saturation),
        "steps": summary.steps,
        "newton_iterations": summary.newton_iterations,
        "time": summary.time,
        "ledger": attrs.asdict(summary.ledger),
    }


class TestRestartFromACheckpoint:
    """A run restarted from a checkpoint is the run that was not interrupted."""

    @pytest.fixture(scope="class")
    def runs(self) -> tuple[dict[str, object], dict[str, object]]:
        whole = finish(build_case())
        checkpoint = None
        for item in run_case(build_case()):
            if item.steps == CHECKPOINT_STEP:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                break
        assert checkpoint is not None
        assert checkpoint.steps == CHECKPOINT_STEP
        return whole, finish(build_case(), restart=checkpoint)

    @pytest.mark.parametrize("name", ["pressure", "water"])
    def test_the_fields_are_bit_for_bit_the_same(
        self, runs: tuple[dict[str, object], dict[str, object]], name: str
    ) -> None:
        whole, restarted = runs
        np.testing.assert_array_equal(restarted[name], whole[name])

    @pytest.mark.parametrize("name", ["steps", "newton_iterations", "time", "ledger"])
    def test_the_totals_and_the_ledger_are_the_same(
        self, runs: tuple[dict[str, object], dict[str, object]], name: str
    ) -> None:
        whole, restarted = runs
        assert restarted[name] == whole[name]

    def test_the_checkpoint_is_after_the_schedule_edit_it_does_not_replay(self) -> None:
        checkpoint = None
        for item in run_case(build_case()):
            if item.time > EDIT_TIME:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                break
        assert checkpoint is not None
        assert checkpoint.previous_time is not None
        assert checkpoint.previous_time >= EDIT_TIME


class TestCheckpointOfAnotherCase:
    def test_a_checkpoint_of_a_case_with_other_arrays_is_refused(self) -> None:
        checkpoint = None
        for item in run_case(build_case()):
            assert item.capture_checkpoint is not None
            checkpoint = item.capture_checkpoint()
            break
        assert checkpoint is not None
        checkpoint.arrays.pop(next(iter(checkpoint.arrays)))
        with pytest.raises(SimulationCaseError, match="not of this case"):
            for _ in run_case(build_case(), restart=checkpoint):
                break


REPORT_TIMES = (3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)


@attrs.frozen(kw_only=True, slots=True)
class PressureChange:
    """A vector that remembers its last reading in the report, as the aquifer rates do."""

    key: str = "DPAVG"

    def __call__(self, model: object, context: ScheduleContext) -> float:
        from bores.reservoir.summary import FieldAveragePressure, get_report

        pressure = float(FieldAveragePressure()(model, context))  # type: ignore[arg-type]
        report = get_report(context=context)
        assert report is not None
        memory = report.run_memory.setdefault(self.key, {})
        change = pressure - memory.get("pressure", pressure)
        memory["pressure"] = pressure
        return change


def build_recording_case() -> SimulationCase:
    """`build_case` with a pressure and its change recorded at every report time."""
    from bores.reservoir.summary import FieldAveragePressure
    from bores.schedule.summary import build_summary_items

    case = build_case()
    items = build_summary_items(
        [FieldAveragePressure(), PressureChange()],  # type: ignore[list-item]
        report_times=REPORT_TIMES,
    )
    return case.update(schedule=Schedule(items=(*case.schedule.items, *items)))


def checkpoint_after(case: SimulationCase, *, steps: int) -> RunCheckpoint:
    for item in run_case(case):
        if item.steps == steps:
            assert item.capture_checkpoint is not None
            return item.capture_checkpoint()
    raise AssertionError("The run ended before the checkpoint.")


class TestRestartedReport:
    """The summary vectors a restarted run holds are those of the uninterrupted run."""

    @pytest.fixture(scope="class")
    def reports(self) -> tuple[SummaryReport, SummaryReport, RunCheckpoint]:
        whole_case = build_recording_case()
        list(run_case(whole_case))
        checkpoint = checkpoint_after(build_recording_case(), steps=4)
        restarted_case = build_recording_case()
        list(run_case(restarted_case, restart=checkpoint))
        return whole_case.summary, restarted_case.summary, checkpoint

    def test_the_restarted_report_equals_the_whole_one(
        self, reports: tuple[SummaryReport, SummaryReport, RunCheckpoint]
    ) -> None:
        whole, restarted, _ = reports
        assert len(whole) > 0
        assert restarted == whole

    def test_the_vector_that_remembers_a_call_is_in_the_checkpoint(
        self, reports: tuple[SummaryReport, SummaryReport, RunCheckpoint]
    ) -> None:
        _, _, checkpoint = reports
        assert any(checkpoint.summary_memory.values())
        assert len(checkpoint.summary) > 0


class TestCheckpointFile:
    """A checkpoint written to a file and read back restarts the run bit for bit."""

    @pytest.fixture(scope="class")
    def checkpoint(self) -> RunCheckpoint:
        return checkpoint_after(build_recording_case(), steps=4)

    def test_a_restart_from_the_file_equals_the_whole_run(
        self, checkpoint: RunCheckpoint, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        path = tmp_path_factory.mktemp("checkpoint") / "run.json"
        checkpoint.to_file(path)
        loaded = RunCheckpoint.from_file(path)
        assert loaded is not None
        assert loaded.arrays.keys() == checkpoint.arrays.keys()
        for name, array in checkpoint.arrays.items():
            assert loaded.arrays[name].dtype == array.dtype
            np.testing.assert_array_equal(loaded.arrays[name], array)
        whole_case = build_recording_case()
        whole = finish(whole_case)
        restarted_case = build_recording_case()
        restarted = finish(restarted_case, restart=loaded)
        for name in ("pressure", "water"):
            np.testing.assert_array_equal(restarted[name], whole[name])
        assert restarted["ledger"] == whole["ledger"]
        assert restarted_case.summary == whole_case.summary

    @pytest.mark.parametrize(
        "hostile",
        [{"dtype": "object"}, {"shape": [10**9, 10**9, 10**3]}, {"shape": [-1]}],
        ids=["object-dtype", "huge-shape", "negative-shape"],
    )
    def test_a_file_that_declares_an_unsafe_array_is_refused(
        self,
        checkpoint: RunCheckpoint,
        tmp_path_factory: pytest.TempPathFactory,
        hostile: dict[str, object],
    ) -> None:
        import json

        def damage(value: object) -> bool:
            if isinstance(value, dict):
                if "__ndarray__" in value:
                    value.update(hostile)
                    return True
                return any(damage(item) for item in value.values())
            if isinstance(value, list):
                return any(damage(item) for item in value)
            return False

        path = tmp_path_factory.mktemp("hostile") / "run.json"
        checkpoint.to_file(path)
        document = json.loads(path.read_text())
        assert damage(document)
        path.write_text(json.dumps(document))
        with pytest.raises(UnsafeDataError):
            RunCheckpoint.from_file(path)

    def test_a_file_that_is_not_a_checkpoint_is_refused(
        self, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        path = tmp_path_factory.mktemp("garbage") / "run.json"
        path.write_text("[1, 2")
        with pytest.raises(StorageError):
            RunCheckpoint.from_file(path)


@pytest.mark.parametrize("edit", ["multiply", "target"])
class TestEveryKindOfWellEdit:
    """A restart after each kind of edit the schedule makes to the compiled wells equals the whole run."""

    def test_the_restart_is_bit_for_bit_the_whole_run(self, edit: str) -> None:
        whole = finish(build_case(edit=edit))
        checkpoint = checkpoint_after(build_case(edit=edit), steps=4)
        restarted = finish(build_case(edit=edit), restart=checkpoint)
        for name in ("pressure", "water"):
            np.testing.assert_array_equal(restarted[name], whole[name])
        assert restarted["ledger"] == whole["ledger"]
