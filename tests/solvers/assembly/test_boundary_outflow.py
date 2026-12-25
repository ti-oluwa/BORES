"""Tests of the fluid that leaves through a flux face: it is the mobile share of the cell's fluid."""

import types

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.boundary.compile import compile_boundary_conditions
from bores.reservoir.boundary.factories import make_boundary_conditions
from bores.reservoir.boundary.types import ConstantFluxBoundary
from bores.solvers.assembly.boundary import check_boundary_phases
from bores.types import FluidPhase, UnitSystem
from tests.solvers.assembly.test_boundary import (
    COMPONENT_ROW,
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


class TestBoundaryPhases:
    """A boundary may only carry a phase the model has."""

    @staticmethod
    def compile_flux(phase: FluidPhase):
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
        conditions = make_boundary_conditions(
            grid,
            sides={"west": ConstantFluxBoundary(flux=5.0, phase=phase)},
            unit_system=UnitSystem.FIELD,
        )
        return compile_boundary_conditions(conditions, reservoir, dtype=np.float64)  # type: ignore[arg-type]

    def test_a_gas_flux_in_an_oil_water_model_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="gas"):
            check_boundary_phases(
                compiled=self.compile_flux(FluidPhase.GAS), component_row=COMPONENT_ROW
            )

    def test_a_water_flux_in_an_oil_water_model_is_accepted(self) -> None:
        check_boundary_phases(
            compiled=self.compile_flux(FluidPhase.WATER), component_row=COMPONENT_ROW
        )


class TestSurfaceFlux:
    """A flux given as a surface volume brings in the phase's stock-tank mass."""

    RATE = 12.0

    def face(self):
        return productivity_face(index=0.0, boundary_pressure=0.0, x=STATE)._replace(
            flux_values=np.array([self.RATE]),
            flux_derivatives=np.zeros(1),
            flux_surface=np.array([True]),
        )

    @pytest.mark.parametrize("surface_density", [1.0, 62.0])
    def test_the_mass_in_is_the_rate_times_the_stock_tank_density(
        self, surface_density: float
    ) -> None:
        residual, _ = run_kernel(
            STATE, self.face(), surface_densities=np.full((1, 3), surface_density)
        )
        assert residual[1] == pytest.approx(
            -self.RATE * surface_density * INVERSE_REFERENCE_DENSITIES[1], rel=1e-14
        )

    def test_the_inflow_the_ledger_counts_is_the_rate_itself(self) -> None:
        inflow = np.zeros(3)
        run_kernel(STATE, self.face(), surface_densities=np.full((1, 3), 62.0), inflow=inflow)
        assert inflow[1] == pytest.approx(self.RATE, rel=1e-14)

    def test_it_does_not_depend_on_the_pressure_of_the_cell(self) -> None:
        _, blocks = run_kernel(STATE, self.face(), surface_densities=np.full((1, 3), 62.0))
        assert not blocks.any()

    def test_a_reservoir_volume_is_not_affected(self) -> None:
        reservoir = self.face()._replace(flux_surface=np.array([False]))
        surface, _ = run_kernel(STATE, self.face(), surface_densities=np.full((1, 3), 62.0))
        volume, _ = run_kernel(STATE, reservoir, surface_densities=np.full((1, 3), 62.0))
        assert not np.isclose(surface[1], volume[1], rtol=1e-6)

    def test_an_aquflux_record_is_a_surface_volume(self) -> None:
        from bores.reservoir.boundary.deck import load_flux_aquifer_from_record

        boundary = load_flux_aquifer_from_record({"flux": 1e-4}, UnitSystem.FIELD)
        assert boundary.surface
