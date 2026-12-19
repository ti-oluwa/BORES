"""Tests for `bores.solvers.properties`."""

import numpy as np
import pytest

from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import SINGLE_PRECISION_NOISE, finite_difference, step_sizes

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
        knot is wrong whatever the derivative is. An entry whose differences at two step sizes
        disagree is left out and most of them must remain. A handful of the rest may still sit
        beside a knot at both step sizes.
        """
        steps = step_sizes(workspace)
        analytic = getattr(workspace.properties, derivative_name).copy()
        magnitude = np.abs(getattr(workspace.properties, name)).max()
        compared = total = disagreeing = 0
        for column in range(workspace.phase_system.n_variables):
            coarse = finite_difference(workspace, name, column, steps[column])
            fine = finite_difference(workspace, name, column, steps[column] / 4.0)
            # The tables are single precision, so a difference cannot resolve a slope below
            # `eps * value / step`.
            noise = SINGLE_PRECISION_NOISE * magnitude / (steps[column] / 4.0)
            atol = max(1e-6 * np.abs(fine).max(), noise)
            stable = np.isclose(coarse, fine, rtol=2e-2, atol=atol)
            total += stable.size
            compared += stable.sum()
            agrees = np.isclose(analytic[..., column], fine, rtol=1e-2, atol=atol)
            disagreeing += int((stable & ~agrees).sum())
        assert disagreeing <= max(2, 0.01 * total), f"{name}: {disagreeing} of {total}"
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
