"""Tests for `bores.solvers.assembly.assembly`."""

import tracemalloc

import numpy as np
import pytest

from bores.solvers.assembly.assembly import (
    assemble_rows,
    assemble_system,
    begin_step,
    update_upwind_directions,
)
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_case_with_wells, make_tiny_case
from tests.solvers.scenarios import SINGLE_PRECISION_NOISE, step_sizes

TIME_STEP = 2.0


def start_step_and_move(workspace: SolverWorkspace, *, seed: int) -> None:
    """Starts a step at the scenario's state and moves the iterate a little away from it."""
    begin_step(workspace=workspace)
    rng = np.random.default_rng(seed)
    x = workspace.state.x
    x[:, 0] *= rng.uniform(0.97, 1.03, size=x.shape[0])
    x[:, 1:] *= rng.uniform(0.95, 0.999, size=x[:, 1:].shape)


def dense_jacobian(workspace: SolverWorkspace) -> np.ndarray:
    """The block Jacobian as a dense matrix, rows and columns ordered by row then unknown."""
    pattern = workspace.topology.pattern
    blocks = workspace.system.block_values
    n_rows, n_variables = workspace.state.x.shape
    dense = np.zeros((n_rows * n_variables, n_rows * n_variables))
    for row in range(n_rows):
        for slot in range(pattern.indptr[row], pattern.indptr[row + 1]):
            column = pattern.indices[slot]
            dense[
                row * n_variables : (row + 1) * n_variables,
                column * n_variables : (column + 1) * n_variables,
            ] = blocks[slot]
    return dense


def residual_at(workspace: SolverWorkspace, x: np.ndarray) -> np.ndarray:
    # A step holds an upwind direction once it has flipped, so a perturbation of the pressure
    # would leave the next column's differences on another direction than the Jacobian's
    upwind = workspace.upwind
    if upwind is not None:
        upwind.last[:] = 0
        upwind.flips[:] = 0
        upwind.frozen[:] = 0
    workspace.state.x[:] = x
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    return workspace.system.residual.copy().ravel()


@pytest.mark.integration
class TestInteriorConservation:
    """Without wells and boundaries, fluxes only move mass between rows."""

    def test_the_sum_of_the_residuals_is_the_total_change_in_mass(
        self, workspace: SolverWorkspace
    ) -> None:
        start_step_and_move(workspace, seed=5)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        scale = workspace.static.inverse_reference_densities
        unscaled = workspace.system.residual / scale
        accumulation = (workspace.properties.mass - workspace.state.step_start_mass) / TIME_STEP
        assert np.abs(accumulation).max() > 0.0
        for component in range(unscaled.shape[1]):
            np.testing.assert_allclose(
                unscaled[:, component].sum(),
                accumulation[:, component].sum(),
                rtol=1e-9,
                atol=1e-11 * np.abs(unscaled[:, component]).sum(),
            )


@pytest.mark.integration
class TestJacobianMatchesFiniteDifference:
    """The analytic Jacobian equals central differences of the residual, column by column."""

    def test_sampled_columns(self, workspace: SolverWorkspace) -> None:
        start_step_and_move(workspace, seed=7)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        analytic = dense_jacobian(workspace)
        x0 = workspace.state.x.copy()
        n_rows, n_variables = x0.shape
        steps = step_sizes(workspace)
        rng = np.random.default_rng(3)
        sampled = rng.choice(n_rows, size=min(n_rows, 10), replace=False)
        magnitude = np.abs(workspace.system.residual).max()

        compared = total = disagreeing = 0
        divisors = (4.0, 16.0, 64.0)
        for row in sampled:
            for variable in range(n_variables):
                columns = []
                for divisor in divisors:
                    step = steps[variable] / divisor
                    plus, minus = x0.copy(), x0.copy()
                    plus[row, variable] += step
                    minus[row, variable] -= step
                    columns.append(
                        (residual_at(workspace, plus) - residual_at(workspace, minus))
                        / (2.0 * step)
                    )
                # Single precision tables: a slope below `eps * value / step` is not resolved.
                noise = SINGLE_PRECISION_NOISE * magnitude / (steps[variable] / divisors[-1])
                atol = max(1e-6 * np.abs(columns[-1]).max(), noise)
                # A difference that straddles a table knot changes with the step.
                stable = np.isclose(columns[0], columns[-1], rtol=1e-2, atol=atol) & np.isclose(
                    columns[1], columns[-1], rtol=1e-2, atol=atol
                )
                column = analytic[:, row * n_variables + variable]
                relevant = stable & ((np.abs(column) > atol) | (np.abs(columns[-1]) > atol))
                total += relevant.size
                compared += relevant.sum()
                agrees = np.isclose(column, columns[-1], rtol=1e-2, atol=atol)
                disagreeing += (stable & ~agrees).sum()
        workspace.state.x[:] = x0
        assert compared > 0
        assert disagreeing == 0, f"{disagreeing} of {compared}"


@pytest.mark.integration
class TestAssemblyAllocatesNothing:
    """The kernel writes into the workspace's arrays and builds none of its own."""

    CALLS = 50

    def test_repeated_assembly_does_not_grow_memory_by_the_size_of_its_arrays(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0, time=1.0)
        system, topology = workspace.phase_system, workspace.topology

        def assemble() -> None:
            assemble_rows(
                pairs=system.pairs,
                component_row=system.component_row,
                has_oil=system.component_row[0] >= 0,
                has_water=system.component_row[1] >= 0,
                has_gas=system.component_row[2] >= 0,
                time_step_size=1.0,
                step_start_mass=workspace.state.step_start_mass,
                inverse_reference_densities=workspace.static.inverse_reference_densities,
                connection_rows=topology.connections.rows,
                transmissibility=topology.connections.transmissibility,
                depth_difference=topology.connections.depth_difference,
                threshold_pressure=topology.connections.threshold_pressure,
                row_indptr=topology.row_connections.indptr,
                row_connection=topology.row_connections.connection,
                row_sign=topology.row_connections.sign,
                row_slot=topology.row_connections.slot,
                pattern_indptr=topology.pattern.indptr,
                diagonal_slot=topology.pattern.diagonal_slot,
                frozen_upwind=workspace.upwind.frozen,
                properties=workspace.properties,
                out_residual=workspace.system.residual,
                out_blocks=workspace.system.block_values,
            )

        for _ in range(3):
            assemble()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            for _ in range(self.CALLS):
                assemble()
            peak = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
        # One Jacobian block array is `blocks.nbytes`; a kernel that built one would show it
        assert peak < 0.5 * workspace.system.block_values.nbytes


class TestUpwindFreezing:
    """A direction that keeps changing between iterates is held for the rest of the step."""

    @staticmethod
    def iterate(potentials: list[float], *, limit: int = 2) -> np.ndarray:
        """The held direction after iterates whose potential across one connection are given."""
        rows = np.array([[0, 1]])
        depth = np.zeros(1)
        densities = np.zeros((2, 3))
        last, flips, frozen = (np.zeros((1, 3), dtype=np.int8) for _ in range(3))
        for potential in potentials:
            pressures = np.zeros((2, 3))
            pressures[0, :] = potential
            update_upwind_directions(
                connection_rows=rows,
                depth_difference=depth,
                phase_pressures=pressures,
                densities=densities,
                flip_limit=limit,
                out_last=last,
                out_flips=flips,
                out_frozen=frozen,
            )
        return frozen[0]

    def test_a_direction_that_changes_twice_is_still_free(self) -> None:
        assert np.all(self.iterate([1.0, -1.0, 1.0]) == 0)

    def test_the_third_change_holds_the_direction_it_changed_to(self) -> None:
        assert np.all(self.iterate([1.0, -1.0, 1.0, -1.0]) == -1)

    def test_a_held_direction_ignores_later_iterates(self) -> None:
        assert np.all(self.iterate([1.0, -1.0, 1.0, -1.0, 1.0, 1.0]) == -1)

    def test_a_steady_direction_is_never_held(self) -> None:
        assert np.all(self.iterate([1.0] * 6) == 0)

    @pytest.mark.parametrize(
        ("held", "potential", "released"), [(-1, 1.0, 3), (1, 1.0, 0), (1, -1.0, 3), (0, 1.0, 0)]
    )
    def test_only_a_direction_against_the_potential_is_released(
        self, held: int, potential: float, released: int
    ) -> None:
        from bores.solvers.assembly.assembly import release_upwind_directions

        pressures = np.zeros((2, 3))
        pressures[0, :] = potential
        last = np.full((1, 3), held, dtype=np.int8)
        flips = np.full((1, 3), 5, dtype=np.int8)
        frozen = np.full((1, 3), held, dtype=np.int8)
        count = release_upwind_directions(
            connection_rows=np.array([[0, 1]]),
            depth_difference=np.zeros(1),
            phase_pressures=pressures,
            densities=np.zeros((2, 3)),
            out_last=last,
            out_flips=flips,
            out_frozen=frozen,
        )
        assert count == released
        if released:
            assert np.all(frozen == 0) and np.all(flips == 0)
            assert np.all(last == (1 if potential >= 0.0 else -1))
        else:
            assert np.all(frozen == held) and np.all(flips == 5)

    def test_a_new_step_frees_every_connection(self) -> None:
        workspace = make_tiny_case(name="three_phase")[2]
        workspace.upwind.frozen[:] = 1
        workspace.upwind.flips[:] = 3
        begin_step(workspace=workspace)
        assert not workspace.upwind.frozen.any()
        assert not workspace.upwind.flips.any()


class TestBeginStepReusesTheLastEvaluation:
    @staticmethod
    def count_evaluations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        import bores.solvers.assembly.properties as properties

        calls: list[int] = []
        original = properties.evaluate_properties

        def counted(**kwargs: object) -> object:
            calls.append(1)
            return original(**kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(properties, "evaluate_properties", counted)
        return calls

    def test_an_iterate_evaluated_in_full_is_not_evaluated_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, workspace = make_tiny_case(name="dead_oil_water")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0, time=1.0)
        calls = self.count_evaluations(monkeypatch)
        reusable = begin_step(workspace=workspace)
        assert calls == []
        assert reusable

    def test_the_mass_at_the_start_is_the_one_a_fresh_evaluation_gives(self) -> None:
        _, _, workspace = make_tiny_case(name="dead_oil_water")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0, time=1.0)
        begin_step(workspace=workspace)
        reused = workspace.state.step_start_mass.copy()
        workspace.state.evaluated[0] = False
        begin_step(workspace=workspace)
        np.testing.assert_array_equal(reused, workspace.state.step_start_mass)

    def test_a_changed_iterate_is_evaluated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The case is shared by tests, so the iterate is put back and evaluated again
        _, _, workspace = make_tiny_case(name="dead_oil_water")
        begin_step(workspace=workspace)
        original = workspace.state.x.copy()
        try:
            workspace.state.x[:, 0] *= 1.01
            calls = self.count_evaluations(monkeypatch)
            begin_step(workspace=workspace)
            assert calls == [1]
        finally:
            workspace.state.x[:] = original
            monkeypatch.undo()
            begin_step(workspace=workspace)
