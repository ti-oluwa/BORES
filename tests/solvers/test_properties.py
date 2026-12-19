"""Tests for `bores.solvers.properties`."""

import numpy as np
import pytest

from bores.solvers.formulation import VariableTag
from bores.solvers.properties import evaluate_properties
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import (
    SCENARIOS,
    SINGLE_PRECISION_NOISE,
    finite_difference,
    prepare_workspace,
    restore_workspace,
    step_sizes,
)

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


@pytest.mark.integration
class TestCellPropertyDerivatives:
    """Every property's derivative with respect to each unknown matches a central difference."""

    @pytest.mark.parametrize(("name", "derivative_name"), VALUE_AND_DERIVATIVE)
    def test_derivatives_match_finite_differences(
        self, workspace: SolverWorkspace, name: str, derivative_name: str
    ) -> None:
        """
        The tables are piecewise and stored in single precision, so a difference that straddles a
        knot is wrong whatever the derivative is. An entry is compared only when central
        differences at three step sizes (each a quarter of the last) all agree with the smallest, which
        a difference that straddles a knot does not do, however close the knot. Most entries must be compared, and every one must match.
        """
        steps = step_sizes(workspace)
        analytic = getattr(workspace.properties, derivative_name).copy()
        magnitude = np.abs(getattr(workspace.properties, name)).max()
        compared = total = disagreeing = 0
        divisors = (4.0, 16.0, 64.0)
        for column in range(workspace.phase_system.n_variables):
            differences = [
                finite_difference(workspace, name, column, steps[column] / divisor)
                for divisor in divisors
            ]
            # The tables are single precision, so a difference cannot resolve a slope below
            # `eps * value / step`.
            atols = [
                max(
                    1e-6 * np.abs(differences[2]).max(),
                    SINGLE_PRECISION_NOISE * magnitude / (steps[column] / divisor),
                )
                for divisor in divisors
            ]
            stable = np.ones(differences[0].shape, dtype=bool)
            for k in range(2):
                stable &= np.isclose(
                    differences[k], differences[2], rtol=1e-2, atol=max(atols[k], atols[2])
                )
            total += stable.size
            compared += stable.sum()
            agrees = np.isclose(analytic[..., column], differences[2], rtol=1e-2, atol=atols[2])
            disagreeing += (stable & ~agrees).sum()
        assert disagreeing == 0, f"{name}: {disagreeing} of {total}"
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


@pytest.mark.integration
class TestMobilityOfAnAbsentPhase:
    """A phase that is all but absent must not flow: its relative permeability ramps to zero."""

    @staticmethod
    def oil_kr(workspace: SolverWorkspace, *, oil_saturation: float) -> tuple[float, float]:
        """`kro` of row 0 and its derivative against the gas saturation, at the given `So`."""
        water = workspace.state.x[0, 1]
        workspace.state.x[0, 2] = 1.0 - water - oil_saturation
        evaluate_properties(workspace=workspace)
        return (
            workspace.properties.relative_permeabilities[0, 0],
            workspace.properties.relative_permeability_derivatives[0, 0, 2],
        )

    @pytest.fixture
    def workspace(self) -> SolverWorkspace:
        scenario = next(
            s for s in SCENARIOS if s.case == "three_phase" and s.tag is VariableTag.SATURATED
        )
        built, saved = prepare_workspace(scenario)
        yield built
        restore_workspace(built, saved)

    def test_no_oil_means_no_oil_mobility(self, workspace: SolverWorkspace) -> None:
        value, _ = self.oil_kr(workspace, oil_saturation=0.0)
        assert value == 0.0

    def test_the_derivative_follows_the_ramp(self, workspace: SolverWorkspace) -> None:
        presence = workspace.static.oil_presence_saturation
        so = 0.4 * presence
        step = 1e-3 * presence
        _, analytic = self.oil_kr(workspace, oil_saturation=so)
        plus, _ = self.oil_kr(workspace, oil_saturation=so - step)  # Sg up by `step`
        minus, _ = self.oil_kr(workspace, oil_saturation=so + step)
        assert analytic == pytest.approx((plus - minus) / (2.0 * step), rel=2e-2)
