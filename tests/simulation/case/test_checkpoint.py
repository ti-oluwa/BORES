"""Tests for `bores.simulation.case.checkpoint`."""

import attrs
import numpy as np
import pytest

from bores.errors import SimulationCaseError
from bores.schedule.base import Schedule
from bores.schedule.utils import at
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.run import run_case
from bores.wells.runtime.compile import WellKind
from bores.wells.schedule import MultiplyConnectionFactors
from tests.solvers.factories import make_aquifer, make_bounded_case

pytestmark = pytest.mark.integration

END = 30.0
EDIT_TIME = 6.0
CHECKPOINT_STEP = 4


def build_case() -> SimulationCase:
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
    case = case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=END)
        ),
        schedule=Schedule(
            items=(
                *case.schedule.items,
                at(
                    time=EDIT_TIME,
                    action=MultiplyConnectionFactors(well_names=producers, multiplier=0.5),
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
