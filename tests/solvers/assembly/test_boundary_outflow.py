"""Tests of the fluid that leaves through a flux face: it is the mobile share of the cell's fluid."""

import numpy as np
import pytest

from tests.solvers.assembly.test_boundary import (
    INVERSE_REFERENCE_DENSITIES,
    STATE,
    build_properties,
    productivity_face,
    run_kernel,
)

OUTFLOW = -7.0


def outflow_face(x: np.ndarray, *, boundary_pressure: float = 800.0):
    """A water productivity index face below the cell's pressure, so that water leaves."""
    return productivity_face(index=3.0, boundary_pressure=boundary_pressure, x=x)


def mobile_share_of_water(x: np.ndarray) -> float:
    properties = build_properties(x[np.newaxis, :])
    oil, water = (
        properties.relative_permeabilities[0, phase] / properties.viscosities[0, phase]
        for phase in (0, 1)
    )
    return water / (oil + water)


class TestOutflowOfAPhase:
    """What a face takes out is weighted by the phase's share of the mobility."""

    def test_a_rate_out_takes_the_phase_in_proportion_to_its_mobile_share(self) -> None:
        faces = outflow_face(STATE)._replace(
            flux_values=np.array([OUTFLOW]), flux_derivatives=np.zeros(1)
        )
        residual, _ = run_kernel(STATE, faces)
        density = build_properties(STATE[np.newaxis, :]).partial_densities[0, 0]
        expected = -INVERSE_REFERENCE_DENSITIES[1] * OUTFLOW * mobile_share_of_water(STATE)
        assert residual[1] == pytest.approx(expected * density, rel=1e-13)

    def test_a_phase_with_no_mobility_is_not_taken(self) -> None:
        connate = np.array([1500.0, 0.0])
        faces = outflow_face(connate)._replace(
            flux_values=np.array([OUTFLOW]), flux_derivatives=np.zeros(1)
        )
        residual, blocks = run_kernel(connate, faces)
        assert residual[1] == 0.0
        assert not blocks[1].any()

    def test_a_rate_in_is_not_held_back_by_the_cells_mobility(self) -> None:
        connate = np.array([1500.0, 0.0])
        faces = outflow_face(connate)._replace(
            flux_values=np.array([5.0]), flux_derivatives=np.zeros(1)
        )
        residual, _ = run_kernel(connate, faces)
        assert residual[1] < 0.0

    @pytest.mark.parametrize("water_saturation", [0.2, 0.45, 0.8])
    def test_every_entry_of_the_block_matches_central_differences(
        self, water_saturation: float
    ) -> None:
        state = np.array([1500.0, water_saturation])
        _, analytic = run_kernel(state, outflow_face(state))
        numeric = np.zeros((2, 2))
        for variable in range(2):
            step = 1e-6 * (1500.0 if variable == 0 else 1.0)
            plus, minus = state.copy(), state.copy()
            plus[variable] += step
            minus[variable] -= step
            numeric[:, variable] = (
                run_kernel(plus, outflow_face(plus))[0] - run_kernel(minus, outflow_face(minus))[0]
            ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9 * np.abs(numeric).max())
        assert np.abs(analytic).max() > 0.0
