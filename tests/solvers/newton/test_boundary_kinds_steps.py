"""
Runs of several steps with constant-pressure, flux and productivity-index boundaries through
`solve_timestep`, and with a physical-properties Fetkovich aquifer, a refused first step at a
start time that is not zero, and an aquifer next to a gas cap.
"""

import typing

import numpy as np
import pytest

from bores.constants import c
from bores.reservoir.boundary.aquifers import FetkovichAquifer
from bores.reservoir.boundary.base import BoundaryCondition, FluxBasis
from bores.reservoir.boundary.types import (
    ConstantFluxBoundary,
    ConstantPressureBoundary,
    ProductivityIndexBoundary,
)
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.newton.ledger import build_ledger, compute_in_place_volumes
from bores.solvers.newton.step import solve_timestep
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_aquifer, make_bounded_case
from tests.solvers.newton.test_aquifer_steps import (
    fail_to_converge,
    refuse_after_converging,
)

pytestmark = pytest.mark.integration

STEPS = 8
STEP_SIZE = 2.0
CASE = "layered_five_spot"
FLUX = 3000.0

SHARED_FLUX = ConstantFluxBoundary(flux=FLUX, basis=FluxBasis.TOTAL, surface=True)

KINDS: dict[str, dict[str, BoundaryCondition]] = {
    "constant-pressure": {"west": ConstantPressureBoundary(pressure=4700.0)},
    "flux": {"west": ConstantFluxBoundary(flux=FLUX, basis=FluxBasis.TOTAL)},
    "surface-flux": {"west": ConstantFluxBoundary(flux=FLUX, basis=FluxBasis.TOTAL, surface=True)},
    "productivity-index": {
        "west": ProductivityIndexBoundary(pressure_boundary=4700.0, productivity_index=2.0)
    },
    "flux-out": {"west": ConstantFluxBoundary(flux=-FLUX, basis=FluxBasis.TOTAL)},
    "total-flux-given-for-two-sides": {"west": SHARED_FLUX, "east": SHARED_FLUX},
}
"""Boundary conditions by what they are, west and east of the five-spot."""

KIND = pytest.mark.parametrize("kind", list(KINDS))


def march(
    *,
    sides: dict[str, BoundaryCondition],
    failing_attempt: typing.Callable[[SolverWorkspace, float, float], None] | None = None,
    start: float = 0.0,
) -> SolverWorkspace:
    """Runs `STEPS` steps of `STEP_SIZE` days from `start`, each preceded by `failing_attempt`."""
    _, workspace = make_bounded_case(name=CASE, sides=sides, with_wells=True)
    boundary = workspace.boundary
    assert boundary is not None
    if start:
        boundary.aquifer_workspace.previous_time[:] = start
    for step in range(1, STEPS + 1):
        time = start + step * STEP_SIZE
        if failing_attempt is not None:
            failing_attempt(workspace, STEP_SIZE, time)
        result = solve_timestep(
            workspace=workspace,
            time_step_size=STEP_SIZE,
            time=time,
            newton_options=NewtonOptions(),
        )
        assert result.converged
    return workspace


class TestBoundaryKindsOverSteps:
    @KIND
    def test_the_water_and_oil_ledgers_close(self, kind: str) -> None:
        _, workspace = make_bounded_case(name=CASE, sides=KINDS[kind], with_wells=True)
        initial = compute_in_place_volumes(workspace=workspace)
        for step in range(1, STEPS + 1):
            result = solve_timestep(
                workspace=workspace,
                time_step_size=STEP_SIZE,
                time=step * STEP_SIZE,
                newton_options=NewtonOptions(),
            )
            assert result.converged
        ledger = build_ledger(workspace=workspace, initial_volumes=initial)
        assert max(abs(error) for error in ledger.relative_error) < 1e-6
        assert max(abs(error) for error in ledger.relative_error_after_residual) < 1e-9
        assert any(volume != 0.0 for volume in ledger.boundary_inflow)

    @KIND
    @pytest.mark.parametrize(
        "attempt", [refuse_after_converging, fail_to_converge], ids=["refused", "not-converged"]
    )
    def test_a_run_whose_steps_are_tried_first_is_a_run_that_is_not(
        self, kind: str, attempt: typing.Callable[[SolverWorkspace, float, float], None]
    ) -> None:
        direct = march(sides=KINDS[kind])
        retried = march(sides=KINDS[kind], failing_attempt=attempt)
        np.testing.assert_array_equal(retried.state.x, direct.state.x)
        assert retried.boundary is not None and direct.boundary is not None
        np.testing.assert_array_equal(
            retried.boundary.accumulated_inflow, direct.boundary.accumulated_inflow
        )


class TestSurfaceFluxThroughTheSolver:
    """A surface flux brings in what it says, and a total given for two sides is given once."""

    @pytest.mark.parametrize("kind", ["surface-flux", "total-flux-given-for-two-sides"])
    def test_the_ledger_counts_the_rate_times_the_time(self, kind: str) -> None:
        workspace = march(sides=KINDS[kind])
        assert workspace.boundary is not None
        water = workspace.phase_system.component_row[1]
        # The flux is a rate in cubic feet of surface water, and the inflow is kept in the same
        expected = FLUX * STEPS * STEP_SIZE
        assert workspace.boundary.accumulated_inflow[water] == pytest.approx(expected, rel=1e-9)


class TestBackflow:
    def test_a_flux_out_takes_water_only_in_proportion_to_its_mobile_share(self) -> None:
        workspace = march(sides=KINDS["flux-out"])
        assert workspace.boundary is not None
        water = workspace.phase_system.component_row[1]
        taken = -workspace.boundary.accumulated_inflow[water]
        # Never more than the flux asked for, which a share of one would take
        assert 0.0 < taken <= FLUX * STEPS * STEP_SIZE / c.STB_TO_CUBIC_FEET


class TestPhysicalFetkovich:
    """A Fetkovich aquifer built from rock and fluid properties runs like a calibrated one."""

    @staticmethod
    def make_sides() -> dict[str, BoundaryCondition]:
        return {
            "west": FetkovichAquifer(
                initial_pressure=4600.0,
                aquifer_permeability=1000.0,
                aquifer_porosity=0.2,
                aquifer_compressibility=3e-6,
                water_viscosity=0.5,
                inner_radius=12000.0,
                outer_radius=60000.0,
                aquifer_thickness=0.5,
            )
        }

    def test_it_feeds_the_grid_and_the_water_ledger_closes(self) -> None:
        _, workspace = make_bounded_case(name=CASE, sides=self.make_sides(), with_wells=True)
        initial = compute_in_place_volumes(workspace=workspace)
        for step in range(1, STEPS + 1):
            assert solve_timestep(
                workspace=workspace,
                time_step_size=STEP_SIZE,
                time=step * STEP_SIZE,
                newton_options=NewtonOptions(),
            ).converged
        ledger = build_ledger(workspace=workspace, initial_volumes=initial)
        water = ledger.components.index("water")
        assert ledger.boundary_inflow[water] > 0.0
        assert max(abs(error) for error in ledger.relative_error) < 1e-6

    def test_its_productivity_index_is_the_one_the_radii_give(self) -> None:
        aquifer = self.make_sides()["west"]
        assert isinstance(aquifer, FetkovichAquifer)
        # Barrels a day per psi, in cubic feet
        expected = (
            0.00708 * 1000.0 * 0.5 / (0.5 * (np.log(60000.0 / 12000.0) - 0.75))
        ) * c.BARRELS_TO_CUBIC_FEET
        assert aquifer.productivity_index == pytest.approx(expected, rel=1e-12)


class TestFirstStepAtAStartTimeThatIsNotZero:
    """The aquifers' committed state is what a refused first step goes back to."""

    START = 100.0

    @pytest.mark.parametrize(
        "model", ["fetkovich", "carter_tracy_infinite", "carter_tracy_bounded"]
    )
    @pytest.mark.parametrize(
        "attempt", [refuse_after_converging, fail_to_converge], ids=["refused", "not-converged"]
    )
    def test_a_refused_first_step_changes_nothing(
        self, model: str, attempt: typing.Callable[[SolverWorkspace, float, float], None]
    ) -> None:
        sides = {"west": make_aquifer(model=model, initial_pressure=4600.0, strength=0.01)}
        direct = march(sides=sides, start=self.START)
        retried = march(sides=sides, failing_attempt=attempt, start=self.START)
        np.testing.assert_array_equal(retried.state.x, direct.state.x)
        assert retried.boundary is not None and direct.boundary is not None
        np.testing.assert_array_equal(
            retried.boundary.aquifer_workspace.previous_cumulative_influx,
            direct.boundary.aquifer_workspace.previous_cumulative_influx,
        )


class TestAquifersWithSwitchingAndHysteresis:
    """An aquifer beside cells that switch their unknowns, and cells that keep a saturation history."""

    DECKS: typing.ClassVar[tuple[str, ...]] = (
        "three_phase",
        "three_phase_depletion",
        "three_phase_hysteresis",
        "wet_gas",
    )

    @staticmethod
    def run(
        name: str,
        *,
        failing_attempt: typing.Callable[[SolverWorkspace, float, float], None] | None = None,
    ) -> SolverWorkspace:
        sides = {"west": make_aquifer(model="fetkovich", initial_pressure=4600.0, strength=0.05)}
        _, workspace = make_bounded_case(name=name, sides=sides, with_wells=True)
        for step in range(1, 5):
            if failing_attempt is not None:
                failing_attempt(workspace, 1.0, float(step))
            assert solve_timestep(
                workspace=workspace,
                time_step_size=1.0,
                time=float(step),
                newton_options=NewtonOptions(),
            ).converged
        return workspace

    @pytest.mark.parametrize("name", DECKS)
    def test_the_water_that_comes_in_is_accounted_for(self, name: str) -> None:
        sides = {"west": make_aquifer(model="fetkovich", initial_pressure=4600.0, strength=0.05)}
        _, workspace = make_bounded_case(name=name, sides=sides, with_wells=True)
        initial = compute_in_place_volumes(workspace=workspace)
        for step in range(1, 5):
            assert solve_timestep(
                workspace=workspace,
                time_step_size=1.0,
                time=float(step),
                newton_options=NewtonOptions(),
            ).converged
        ledger = build_ledger(workspace=workspace, initial_volumes=initial)
        assert max(abs(error) for error in ledger.relative_error_after_residual) < 1e-9

    @pytest.mark.parametrize("name", DECKS)
    def test_a_refused_step_leaves_the_state_and_the_history_as_they_were(self, name: str) -> None:
        direct = self.run(name)
        retried = self.run(name, failing_attempt=refuse_after_converging)
        np.testing.assert_array_equal(retried.state.x, direct.state.x)
        np.testing.assert_array_equal(retried.state.tag, direct.state.tag)
        hysteresis = direct.inputs.hysteresis
        if hysteresis is not None:
            assert retried.inputs.hysteresis is not None
            for before, after in zip(hysteresis, retried.inputs.hysteresis, strict=False):
                if isinstance(before, np.ndarray):
                    np.testing.assert_array_equal(after, before)
