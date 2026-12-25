"""
Runs of several steps with an analytic aquifer through `solve_timestep`, wells included.

An aquifer keeps its influx from one accepted step to the next, so a run is the only place a
fault in what a step commits, or in what a refused step leaves behind, shows.
"""

import math
import typing

import numpy as np
import pytest

from bores.reservoir.boundary.aquifers import CarterTracyAquifer, FetkovichAquifer
from bores.reservoir.boundary.aquifers import carter_tracy as ct
from bores.reservoir.boundary.base import BoundaryCondition
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.newton.ledger import build_ledger, compute_in_place_volumes
from bores.solvers.newton.newton import NewtonFailure
from bores.solvers.newton.step import solve_timestep
from bores.solvers.workspace import SolverWorkspace
from bores.types import NumberArray
from tests.solvers.factories import AQUIFER_MODELS, make_aquifer, make_bounded_case

pytestmark = pytest.mark.integration

STEPS = 8
STEP_SIZE = 2.0
CASE = "layered_five_spot"
STRENGTH = 0.01
"""Weak enough that the aquifer feeds the grid without drowning its wells."""

MODELS = pytest.mark.parametrize("model", AQUIFER_MODELS)


class Run(typing.NamedTuple):
    """What a run of steps leaves, and what it saw on the way."""

    workspace: SolverWorkspace
    boundary_pressures: list[NumberArray]
    """The boundary pressure each aquifer was committed with, after each step."""

    rates: list[NumberArray]
    """The rate each aquifer brought in over each step, summed over its faces."""

    influxes: list[NumberArray]
    """The committed influx of each aquifer after each step."""


def make_sides(*, model: str) -> dict[str, BoundaryCondition]:
    """A west aquifer of `model` and a Fetkovich aquifer to the east, which starts at a higher pressure."""
    return {
        "west": make_aquifer(model=model, initial_pressure=4600.0, strength=STRENGTH),
        "east": make_aquifer(model="fetkovich", initial_pressure=4650.0, strength=STRENGTH),
    }


def march(
    *, model: str, failing_attempt: typing.Callable[[SolverWorkspace, float, float], None] | None
) -> Run:
    """
    Runs `STEPS` steps of `STEP_SIZE` days.

    :param model: The aquifer model of the west side.
    :param failing_attempt: Called before each step with the workspace, the step size and the end
        time, to try a step that does not stay.
    :returns: The run.
    """
    _, workspace = make_bounded_case(name=CASE, sides=make_sides(model=model), with_wells=True)
    boundary = workspace.boundary
    assert boundary is not None
    aquifers = boundary.compiled.aquifers
    offsets = aquifers.region_offsets
    run = Run(workspace, [], [], [])
    for step in range(1, STEPS + 1):
        time = step * STEP_SIZE
        if failing_attempt is not None:
            failing_attempt(workspace, STEP_SIZE, time)
        result = solve_timestep(
            workspace=workspace,
            time_step_size=STEP_SIZE,
            time=time,
            newton_options=NewtonOptions(),
        )
        assert result.converged
        fluxes = boundary.cache.flux_values[aquifers.face_positions]
        run.rates.append(np.add.reduceat(fluxes, offsets[:-1]))
        state = boundary.aquifer_workspace
        run.boundary_pressures.append(state.previous_boundary_pressure.copy())
        run.influxes.append(state.previous_cumulative_influx.copy())
    return run


def refuse_after_converging(workspace: SolverWorkspace, step_size: float, time: float) -> None:
    result = solve_timestep(
        workspace=workspace,
        time_step_size=step_size,
        time=time,
        newton_options=NewtonOptions(),
        maximum_pressure_change=1e-9,
    )
    assert result.reason is NewtonFailure.STEP_LIMIT


def fail_to_converge(workspace: SolverWorkspace, step_size: float, time: float) -> None:
    result = solve_timestep(
        workspace=workspace,
        time_step_size=10.0 * step_size,
        time=time - step_size + 10.0 * step_size,
        newton_options=NewtonOptions(maximum_newton_iterations=1),
    )
    assert not result.converged


class TestCommittedInflux:
    @MODELS
    def test_the_influx_grows_at_every_accepted_step(self, model: str) -> None:
        run = march(model=model, failing_attempt=None)
        influxes = np.array(run.influxes)
        assert (influxes[0] > 0.0).all()
        assert (np.diff(influxes, axis=0) > 0.0).all()

    @MODELS
    def test_it_is_the_integral_of_the_rates_of_the_steps(self, model: str) -> None:
        run = march(model=model, failing_attempt=None)
        integral = np.sum(run.rates, axis=0) * STEP_SIZE
        np.testing.assert_allclose(run.influxes[-1], integral, rtol=1e-10)

    @MODELS
    def test_the_state_is_at_the_end_of_the_run(self, model: str) -> None:
        run = march(model=model, failing_attempt=None)
        boundary = run.workspace.boundary
        assert boundary is not None
        state = boundary.aquifer_workspace
        end = STEPS * STEP_SIZE
        np.testing.assert_array_equal(state.previous_time, [end, end])
        aquifer = make_sides(model=model)["west"]
        if isinstance(aquifer, CarterTracyAquifer):
            scale = (
                aquifer.hydraulic_diffusivity / aquifer.inner_radius**2
                if aquifer.hydraulic_diffusivity is not None
                else aquifer.dimensionless_time_scale
            )
            assert state.previous_dimensionless_time[0] == pytest.approx(scale * end, rel=1e-12)


def pressure_function(
    aquifer: CarterTracyAquifer,
) -> typing.Callable[[float], tuple[float, float]]:
    """`pD` and `pD'` of an aquifer, from the functions that are tested on their own."""
    if aquifer.influence_table is not None:
        table = aquifer.influence_table
        return lambda time: ct.compute_tabulated_dimensionless_pressure(
            time, table.times, table.pressures
        )

    def read(time: float) -> tuple[float, float]:
        if aquifer.bounded_aquifer and time >= ct.compute_bounded_aquifer_threshold(
            aquifer.resolved_dimensionless_radius_ratio
        ):
            return (
                ct.compute_finite_dimensionless_pressure(
                    time,
                    aquifer.bessel_roots,
                    aquifer.pd_coefficients,
                    aquifer.linear_coefficient,
                    aquifer.constant_coefficient,
                ),
                ct.compute_finite_dimensionless_pressure_derivative(
                    time,
                    aquifer.bessel_roots,
                    aquifer.pd_prime_coefficients,
                    aquifer.linear_coefficient,
                ),
            )
        return (
            ct.compute_infinite_dimensionless_pressure(time),
            ct.compute_infinite_dimensionless_pressure_derivative(time),
        )

    return read


def replay(*, aquifer: BoundaryCondition, pressures: list[float]) -> list[float]:
    """
    The cumulative influx an aquifer has after each step, written out in plain Python from the
    boundary pressures a run committed.
    """
    influx, history = 0.0, []
    if isinstance(aquifer, FetkovichAquifer):
        initial = aquifer.initial_pressure
        water = aquifer.encroachable_water
        aquifer_pressure = initial
        for pressure in pressures:
            factor = (water / initial) * (
                1.0 - math.exp(-aquifer.productivity_index * initial * STEP_SIZE / water)
            )
            influx += factor * (aquifer_pressure - pressure)
            aquifer_pressure = initial * (1.0 - influx / water)
            history.append(influx)
        return history

    assert isinstance(aquifer, CarterTracyAquifer)
    scale = (
        aquifer.hydraulic_diffusivity / aquifer.inner_radius**2
        if aquifer.hydraulic_diffusivity is not None
        else aquifer.dimensionless_time_scale
    )
    read = pressure_function(aquifer)
    previous = 0.0
    for step, pressure in enumerate(pressures, start=1):
        current = scale * step * STEP_SIZE
        p_d, p_d_prime = read(current)
        drop = aquifer.initial_pressure - pressure
        influx += (current - previous) * (
            (aquifer.resolved_aquifer_constant * drop - influx * p_d_prime)
            / (p_d - previous * p_d_prime)
        )
        previous = current
        history.append(influx)
    return history


class TestRecursionInARun:
    @MODELS
    def test_each_aquifer_has_the_influx_its_recursion_gives_for_the_pressures_it_saw(
        self, model: str
    ) -> None:
        run = march(model=model, failing_attempt=None)
        sides = make_sides(model=model)
        pressures = np.array(run.boundary_pressures)
        influxes = np.array(run.influxes)
        for column, side in enumerate(("west", "east")):
            expected = replay(aquifer=sides[side], pressures=pressures[:, column].tolist())
            np.testing.assert_allclose(influxes[:, column], expected, rtol=1e-10)


class TestRefusedSteps:
    """A step that does not stay leaves nothing behind in the aquifers."""

    @MODELS
    @pytest.mark.parametrize(
        "attempt", [refuse_after_converging, fail_to_converge], ids=["refused", "not-converged"]
    )
    def test_a_run_whose_steps_are_tried_first_is_a_run_that_is_not(
        self, model: str, attempt: typing.Callable[[SolverWorkspace, float, float], None]
    ) -> None:
        direct = march(model=model, failing_attempt=None)
        retried = march(model=model, failing_attempt=attempt)
        np.testing.assert_array_equal(retried.workspace.state.x, direct.workspace.state.x)
        np.testing.assert_array_equal(retried.influxes, direct.influxes)
        np.testing.assert_array_equal(retried.rates, direct.rates)


class TestWaterLedger:
    @MODELS
    def test_the_water_that_comes_in_is_accounted_for(self, model: str) -> None:
        _, workspace = make_bounded_case(name=CASE, sides=make_sides(model=model), with_wells=True)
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
        water = ledger.components.index("water")
        assert ledger.boundary_inflow[water] > 0.0
        assert max(abs(error) for error in ledger.relative_error) < 1e-6


class TestCostOfALongRun:
    """An aquifer's step needs its last committed state and nothing of the steps before it."""

    LONG_RUN = 64

    @pytest.mark.parametrize("model", [m for m in AQUIFER_MODELS if m != "fetkovich"])
    def test_the_state_does_not_grow_with_the_steps_and_a_step_reads_only_the_last_one(
        self, model: str
    ) -> None:
        _, workspace = make_bounded_case(name=CASE, sides=make_sides(model=model), with_wells=True)
        boundary = workspace.boundary
        assert boundary is not None
        state = boundary.aquifer_workspace
        sizes = [array.nbytes for array in state]
        for step in range(1, self.LONG_RUN + 1):
            result = solve_timestep(
                workspace=workspace,
                time_step_size=0.5,
                time=0.5 * step,
                newton_options=NewtonOptions(),
            )
            assert result.converged
            if step == self.LONG_RUN - 1:
                last = [array.copy() for array in state]
                pressures = workspace.state.x.copy()
        final = state.previous_cumulative_influx.copy()
        assert [array.nbytes for array in state] == sizes
        assert all(array.shape == (2,) for array in state)

        # The last step again, from the state before it alone
        for array, saved in zip(state, last, strict=True):
            array[:] = saved
        workspace.state.x[:] = pressures
        again = solve_timestep(
            workspace=workspace,
            time_step_size=0.5,
            time=0.5 * self.LONG_RUN,
            newton_options=NewtonOptions(),
        )
        assert again.converged
        np.testing.assert_allclose(state.previous_cumulative_influx, final, rtol=1e-6)
