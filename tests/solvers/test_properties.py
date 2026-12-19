"""Tests for `bores.solvers.properties`."""

import numpy as np
import pytest

from bores.solvers.formulation import VariableTag, regime_flags_from_tag
from bores.solvers.properties import evaluate_properties
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_tiny_case

VALUE_AND_DERIVATIVE = (
    ("saturations", "saturation_derivatives"),
    ("phase_pressures", "phase_pressure_derivatives"),
    ("relative_permeabilities", "relative_permeability_derivatives"),
    ("volume_factors", "volume_factor_derivatives"),
    ("viscosities", "viscosity_derivatives"),
    ("densities", "density_derivatives"),
    ("ratios", "ratio_derivatives"),
    ("partial_densities", "partial_density_derivatives"),
    ("mobilities", "mobility_derivatives"),
    ("mass", "mass_derivatives"),
)

SATURATED = VariableTag.SATURATED


def step_sizes(workspace: SolverWorkspace) -> np.ndarray:
    """20 psi for pressure, 1e-4 for a saturation, and 1e-3 of its size for a ratio."""
    x = workspace.state.x
    scales = np.abs(x).max(axis=0)
    return np.array([20.0] + [1e-4 if scale <= 1.0 else 1e-3 * scale for scale in scales[1:]])


def move_off_the_table_knots(workspace: SolverWorkspace, *, seed: int) -> None:
    """
    Spreads the rows over the pressure and saturation range, so no row sits on a table knot. A
    ratio that is an unknown only moves down, to stay below its saturation curve.
    """
    rng = np.random.default_rng(seed)
    x = workspace.state.x
    n_rows = x.shape[0]
    x[:, 0] *= rng.uniform(0.9, 1.1, size=n_rows)
    for column in range(1, x.shape[1]):
        is_ratio = (workspace.state.tag != SATURATED) & (
            column == workspace.phase_system.switch_column
        )
        x[:, column] *= np.where(
            is_ratio, rng.uniform(0.85, 1.0, size=n_rows), rng.uniform(0.9, 1.1, size=n_rows)
        )


def switch_to_saturated_gas(workspace: SolverWorkspace, *, gas_saturation: float) -> None:
    """Gives every row free gas: `X = Sg` with the tag `SATURATED`."""
    workspace.state.tag[:] = SATURATED
    workspace.state.x[:, workspace.phase_system.switch_column] = gas_saturation


def evaluate(workspace: SolverWorkspace, x: np.ndarray) -> None:
    workspace.state.x[:] = x
    evaluate_properties(workspace=workspace)


def finite_difference(
    workspace: SolverWorkspace, name: str, column: int, step: float
) -> np.ndarray:
    x0 = workspace.state.x.copy()
    plus, minus = x0.copy(), x0.copy()
    plus[:, column] += step
    minus[:, column] -= step
    evaluate(workspace, plus)
    upper = getattr(workspace.properties, name).copy()
    evaluate(workspace, minus)
    lower = getattr(workspace.properties, name).copy()
    evaluate(workspace, x0)
    return (upper - lower) / (2.0 * step)


class Scenario:
    def __init__(self, case: str, tag: VariableTag | None, gas_saturation: float = 0.05) -> None:
        self.case = case
        self.tag = tag
        self.gas_saturation = gas_saturation

    def __repr__(self) -> str:
        return f"{self.case}-{self.tag.name if self.tag is not None else 'initial'}"


SCENARIOS = [
    Scenario("dead_oil_water", None),
    Scenario("three_phase", None),
    Scenario("three_phase", SATURATED),
    Scenario("gas_water", None),
    Scenario("gas_water", SATURATED),
]


@pytest.fixture(params=SCENARIOS, ids=repr)
def workspace(request: pytest.FixtureRequest):
    scenario: Scenario = request.param
    _, _, built = make_tiny_case(name=scenario.case)
    saved = (built.state.x.copy(), built.state.tag.copy())
    if scenario.tag is SATURATED:
        switch_to_saturated_gas(built, gas_saturation=scenario.gas_saturation)
    move_off_the_table_knots(built, seed=11)
    evaluate_properties(workspace=built)
    yield built
    built.state.x[:] = saved[0]
    built.state.tag[:] = saved[1]
    flags = built.regime_buffers
    regime_flags_from_tag(
        tag=built.state.tag,
        row_to_cell=built.topology.active.row_to_cell,
        out_oil_is_saturated=flags.oil_is_saturated,
        out_gas_is_saturated=flags.gas_is_saturated,
        out_water_is_saturated=flags.water_is_saturated,
    )


@pytest.mark.integration
class TestCellPropertyDerivatives:
    """Every property's derivative with respect to each unknown matches a central difference."""

    @pytest.mark.parametrize(("name", "derivative_name"), VALUE_AND_DERIVATIVE)
    def test_derivatives_match_finite_differences(
        self, workspace: SolverWorkspace, name: str, derivative_name: str
    ) -> None:
        """
        The tables are piecewise and stored in single precision, so a difference that straddles a
        knot is wrong whatever the derivative is. An entry whose differences at two step sizes
        disagree is left out and most of them must remain. A handful of the rest may still sit
        beside a knot at both step sizes.
        """
        steps = step_sizes(workspace)
        analytic = getattr(workspace.properties, derivative_name).copy()
        compared = total = disagreeing = 0
        for column in range(workspace.phase_system.n_variables):
            coarse = finite_difference(workspace, name, column, steps[column])
            fine = finite_difference(workspace, name, column, steps[column] / 4.0)
            scale = max(np.abs(fine).max(), 1e-300)
            stable = np.isclose(coarse, fine, rtol=2e-2, atol=1e-6 * scale)
            total += stable.size
            compared += stable.sum()
            agrees = np.isclose(analytic[..., column], fine, rtol=1e-2, atol=1e-6 * scale)
            disagreeing += int((stable & ~agrees).sum())
        assert disagreeing <= max(2, 0.005 * total), f"{name}: {disagreeing} of {total}"
        assert compared >= 0.7 * total


@pytest.mark.integration
class TestPartialDensities:
    """
    The components of a phase add up to its density. The PVT cache reads the density of a
    saturated oil from its own table, so the two agree to table interpolation error, not exactly.
    """

    def test_components_sum_to_the_phase_density(self, workspace: SolverWorkspace) -> None:
        properties = workspace.properties
        pairs = workspace.phase_system.pairs
        for phase in range(3):
            members = pairs[:, 1] == phase
            if not members.any():
                continue
            np.testing.assert_allclose(
                properties.partial_densities[:, members].sum(axis=1),
                properties.densities[:, phase],
                rtol=3e-3,
            )
