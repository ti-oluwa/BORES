"""Tests for `bores.solvers.assembly`."""

import numpy as np
import pytest

from bores.solvers.assembly import assemble_system, begin_step
from bores.solvers.workspace import SolverWorkspace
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
