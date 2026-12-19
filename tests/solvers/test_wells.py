"""Tests for `bores.solvers.wells`."""

import numpy as np
import pytest

from bores.solvers.assembly import assemble_system, begin_step
from bores.solvers.wells import scatter_well_rates
from bores.solvers.workspace import SolverWorkspace
from bores.wells.compile import WellKind
from tests.solvers.factories import make_case_with_bhp_wells, make_case_with_wells, make_tiny_case
from tests.solvers.scenarios import SINGLE_PRECISION_NOISE, step_sizes
from tests.solvers.test_assembly_kernel import PAIRS
from tests.solvers.test_boundary import (
    COMPONENT_ROW,
    INVERSE_REFERENCE_DENSITIES,
    build_properties,
)

TIME_STEP = 2.0


def assemble(workspace: SolverWorkspace) -> np.ndarray:
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    return workspace.system.residual.copy()


class TestWellMassRates:
    """The mass the wells add to the equations is what the wells' surface rates carry."""

    def test_the_residual_gains_the_surface_rates_times_the_stock_tank_densities(self) -> None:
        _, with_wells = make_case_with_wells(name="three_phase")
        _, _, closed = make_tiny_case(name="three_phase")
        difference = assemble(with_wells) - assemble(closed)
        terms = with_wells.wells
        assert terms is not None
        wells = terms.workspace
        rows = with_wells.topology.active.cell_to_row[terms.compiled.perforations.cell_indices]
        volume_factor = with_wells.static.stb_to_volume_factor
        densities = with_wells.static.surface_densities[rows[0]]
        sign = np.where(terms.compiled.well_kinds == WellKind.INJECTOR, -1.0, 1.0)
        expected_mass = np.array([
            (sign * wells.surface_oil_rates).sum() * volume_factor * densities[0],
            (sign * wells.surface_water_rates).sum() * volume_factor * densities[1],
            (sign * wells.surface_gas_rates).sum() * densities[2],
        ])
        mass = (difference / with_wells.static.inverse_reference_densities).sum(axis=0)
        np.testing.assert_allclose(mass, expected_mass, rtol=1e-6)
        assert np.abs(expected_mass[[0, 2]]).min() > 0.0

    def test_only_the_rows_of_the_wells_cells_change(self) -> None:
        _, with_wells = make_case_with_wells(name="three_phase")
        _, _, closed = make_tiny_case(name="three_phase")
        difference = assemble(with_wells) - assemble(closed)
        terms = with_wells.wells
        assert terms is not None
        rows = with_wells.topology.active.cell_to_row[terms.compiled.perforations.cell_indices]
        others = np.setdiff1d(np.arange(difference.shape[0]), rows)
        assert not difference[others].any()


class TestOwnCellJacobian:
    """For wells held at a bottom-hole pressure, the diagonal block includes the well's derivative."""

    def test_diagonal_blocks_of_the_wells_cells_match_finite_differences(self) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="three_phase", producer_bhp=1500.0, injector_bhp=7000.0
        )
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        rows = workspace.topology.active.cell_to_row[terms.compiled.perforations.cell_indices]
        x0 = workspace.state.x.copy()
        steps = step_sizes(workspace)
        magnitude = np.abs(workspace.system.residual).max()
        diagonal = workspace.topology.pattern.diagonal_slot
        compared = disagreeing = 0
        for row in rows:
            analytic = workspace.system.block_values[diagonal[row]].copy()
            for variable in range(x0.shape[1]):
                columns = []
                for divisor in (4.0, 16.0, 64.0):
                    step = steps[variable] / divisor
                    plus, minus = x0.copy(), x0.copy()
                    plus[row, variable] += step
                    minus[row, variable] -= step
                    workspace.state.x[:] = plus
                    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
                    upper = workspace.system.residual[row].copy()
                    workspace.state.x[:] = minus
                    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
                    lower = workspace.system.residual[row].copy()
                    columns.append((upper - lower) / (2.0 * step))
                workspace.state.x[:] = x0
                noise = SINGLE_PRECISION_NOISE * magnitude / (steps[variable] / 64.0)
                atol = max(1e-6 * np.abs(columns[-1]).max(), noise)
                stable = np.isclose(columns[0], columns[-1], rtol=1e-2, atol=atol) & np.isclose(
                    columns[1], columns[-1], rtol=1e-2, atol=atol
                )
                agrees = np.isclose(analytic[:, variable], columns[-1], rtol=1e-2, atol=atol)
                compared += stable.sum()
                disagreeing += (stable & ~agrees).sum()
        assert compared >= 0.5 * (len(rows) * x0.shape[1] * 3)
        assert disagreeing == 0


class TestScatterOnClosedFormProperties:
    """The kernel's sign, mass and derivative on properties with exact derivatives."""

    STATE = np.array([[1500.0, 0.45]])

    @staticmethod
    def run(
        x: np.ndarray, *, kind: int, pressure_difference: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Residual and block of one connection whose phase rates are `k * lambda * dp`."""
        properties = build_properties(x)
        # reservoir-condition rates of oil and water at the one connection, gas absent
        mobility = properties.relative_permeabilities[0] / properties.viscosities[0]
        rates = 0.7 * mobility * pressure_difference
        derivatives = np.zeros(9)
        d_mobility = (
            properties.relative_permeability_derivatives[0] / properties.viscosities[0][:, None]
            - properties.relative_permeabilities[0][:, None]
            * properties.viscosity_derivatives[0]
            / properties.viscosities[0][:, None] ** 2
        )
        for phase in range(2):
            for slot in range(2):
                derivatives[3 * phase + slot] = 0.7 * d_mobility[phase, slot] * pressure_difference
        residual = np.zeros((1, 2))
        blocks = np.zeros((1, 2, 2))
        scatter_well_rates(
            pairs=PAIRS,
            component_row=COMPONENT_ROW,
            water_column=1,
            switch_column=-1,
            inverse_reference_densities=INVERSE_REFERENCE_DENSITIES,
            well_kinds=np.array([kind], dtype=np.int8),
            injector_kind=int(WellKind.INJECTOR),
            well_offsets=np.array([0, 1], dtype=np.int32),
            perforation_cells=np.zeros(1, dtype=np.int32),
            cell_to_row=np.zeros(1, dtype=np.int32),
            derivative_offsets=np.array([0, 9], dtype=np.int32),
            rate_derivatives=derivatives,
            oil_rates=rates[0:1],
            water_rates=rates[1:2],
            gas_rates=np.zeros(1),
            diagonal_slot=np.zeros(1, dtype=np.int32),
            properties=properties,
            out_residual=residual,
            out_blocks=blocks,
        )
        return residual[0], blocks[0]

    @pytest.mark.parametrize("kind", [WellKind.PRODUCER, WellKind.INJECTOR])
    def test_a_rate_adds_its_mass_with_the_sign_of_its_well(self, kind: int) -> None:
        residual, _ = self.run(self.STATE, kind=kind, pressure_difference=300.0)
        properties = build_properties(self.STATE)
        sign = -1.0 if kind == WellKind.INJECTOR else 1.0
        mobility = properties.relative_permeabilities[0] / properties.viscosities[0]
        expected_oil = sign * 0.7 * mobility[0] * 300.0 * properties.partial_densities[0, 1]
        assert residual[0] == pytest.approx(
            INVERSE_REFERENCE_DENSITIES[0] * expected_oil, rel=1e-13
        )
        assert np.sign(residual[1]) == sign

    @pytest.mark.parametrize("kind", [WellKind.PRODUCER, WellKind.INJECTOR])
    def test_the_block_matches_finite_differences_of_the_residual(self, kind: int) -> None:
        _, analytic = self.run(self.STATE, kind=kind, pressure_difference=300.0)
        numeric = np.zeros((2, 2))
        for variable in range(2):
            step = 1e-6 * (1500.0 if variable == 0 else 1.0)
            plus, minus = self.STATE.copy(), self.STATE.copy()
            plus[0, variable] += step
            minus[0, variable] -= step
            numeric[:, variable] = (
                self.run(plus, kind=kind, pressure_difference=300.0)[0]
                - self.run(minus, kind=kind, pressure_difference=300.0)[0]
            ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9 * np.abs(numeric).max())
