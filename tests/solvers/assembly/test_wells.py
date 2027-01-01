"""Tests for `bores.solvers.assembly.wells`."""

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError, WellConvergenceError
from bores.simulation.runspec.options.wells import ConnectionPressureMode
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.assembly.wells import (
    DEFAULT_GAS_LIQUID_SURFACE_TENSION,
    WellTerms,
    _set_history_targets_kernel,
    compute_gas_liquid_surface_tension,
    compute_mean_surface_tension,
    compute_voidage_weights,
    holds_connection_heads,
    raise_on_invalid_well,
    record_wells_step_start,
    refresh_well_layout,
    restore_wells_step_start,
    scatter_well_rates,
)
from bores.solvers.workspace import SolverWorkspace, build_solver_workspace
from bores.types import UnitSystem
from bores.units import get_conversion_factors
from bores.wells.hydraulics.dispatch import compute_perforation_pressures
from bores.wells.runtime.compile import UNSET_INT, WellKind
from bores.wells.runtime.coupling import get_well_connection_fluids
from tests.solvers.assembly.test_assembly_kernel import PAIRS
from tests.solvers.assembly.test_boundary import (
    COMPONENT_ROW,
    INVERSE_REFERENCE_DENSITIES,
    build_properties,
)
from tests.solvers.factories import (
    make_case_with_bhp_wells,
    make_case_with_tubing_limit,
    make_case_with_wells,
    make_tiny_case,
)
from tests.solvers.scenarios import SINGLE_PRECISION_NOISE, step_sizes, switch_to_saturated_gas
from tests.wells.factories import WELLBORES

TIME_STEP = 2.0


class TestHistoryTargets:
    """History-matched surface rates are converted on the field's pore-volume basis."""

    def test_the_compiled_kernel_weights_properties_by_hydrocarbon_pore_volume(self) -> None:
        observed_rates = np.array([[0.0, 0.0, 0.0], [100.0, 50.0, 20000.0]])
        surface_rate_weights = np.ones((2, 3))
        target_rates = np.zeros(2)
        _set_history_targets_kernel(
            well_rows=np.array([1], dtype=np.int64),
            observed_rates=observed_rates,
            surface_rate_weights=surface_rate_weights,
            target_rates=target_rates,
            reference_pore_volumes=np.array([2.0, 4.0]),
            water_saturations=np.array([0.5, 0.25]),
            oil_formation_volume_factors=np.array([1.5, 1.8]),
            water_formation_volume_factors=np.array([1.0, 1.2]),
            gas_formation_volume_factors=np.array([0.001, 0.003]),
            solution_gas_oil_ratios=np.array([100.0, 300.0]),
            vaporized_oil_gas_ratios=np.zeros(2),
            solution_gas_water_ratios=np.zeros(2),
            vaporized_water_gas_ratios=np.zeros(2),
            stb_to_volume_factor=1.0,
        )

        np.testing.assert_allclose(surface_rate_weights[1], [1.225, 1.15, 0.0025])
        assert target_rates[1] == pytest.approx(230.0)


class TestVoidageWeights:
    """A well's weighted surface rates are the reservoir volume that its fluids occupy."""

    OIL_FVF = 1.2
    GAS_FVF = 0.005
    DISSOLVED = 500.0
    VAPORIZED = 0.0002

    def weights(self, oil_rate: float, gas_rate: float) -> tuple[float, float, float]:
        return compute_voidage_weights(
            observed_rates=np.array([oil_rate, 0.0, gas_rate]),
            oil_volume_factor=self.OIL_FVF,
            water_volume_factor=1.0,
            gas_volume_factor=self.GAS_FVF,
            solution_gas_oil_ratio=self.DISSOLVED,
            vaporized_oil_gas_ratio=self.VAPORIZED,
            solution_gas_water_ratio=0.0,
            vaporized_water_gas_ratio=0.0,
            stb_to_volume_factor=1.0,
        )

    def test_the_volume_is_that_of_the_oil_phase_plus_the_gas_phase(self) -> None:
        oil_rate, gas_rate = 1000.0, 600_000.0
        oil_weight, _, gas_weight = self.weights(oil_rate, gas_rate)

        determinant = 1.0 - self.DISSOLVED * self.VAPORIZED
        oil_phase = (oil_rate - self.VAPORIZED * gas_rate) / determinant
        gas_phase = (gas_rate - self.DISSOLVED * oil_rate) / determinant
        expected = self.OIL_FVF * oil_phase + self.GAS_FVF * gas_phase
        assert oil_weight * oil_rate + gas_weight * gas_rate == pytest.approx(expected)

    def test_a_well_with_less_gas_than_its_oil_dissolves_has_no_free_gas(self) -> None:
        oil_rate, gas_rate = 1000.0, 100_000.0
        oil_weight, _, gas_weight = self.weights(oil_rate, gas_rate)

        dissolved = gas_rate / oil_rate
        determinant = 1.0 - dissolved * self.VAPORIZED
        oil_phase = (oil_rate - self.VAPORIZED * gas_rate) / determinant
        assert oil_weight * oil_rate + gas_weight * gas_rate == pytest.approx(
            self.OIL_FVF * oil_phase
        )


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


def check_diagonal_blocks_against_finite_differences(workspace: SolverWorkspace) -> None:
    """
    Assembles the step once and compares the diagonal block of every well cell with central
    differences of the residual, at three step sizes. The rows the differences do not settle on
    are skipped, and most must settle.
    """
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


class TestOwnCellJacobian:
    """For wells held at a bottom-hole pressure, the diagonal block includes the well's derivative."""

    def test_diagonal_blocks_of_the_wells_cells_match_finite_differences(self) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="three_phase", producer_bhp=1500.0, injector_bhp=7000.0
        )
        check_diagonal_blocks_against_finite_differences(workspace)


class TestGroupShortfallJacobian:
    """A member held at a limit leaves its group short, and the others make up for it."""

    def test_the_cells_of_the_member_that_makes_it_up_depend_on_those_of_the_one_at_its_limit(
        self,
    ) -> None:
        from bores.solvers.linear.system import build_coupling_matrix

        _, workspace = make_case_with_wells(name="three_phase_group_shortfall")
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        compiled = terms.compiled
        held, makes_up = compiled.well_row(name="PROD"), compiled.well_row(name="PROD2")
        limit_rows = terms.workspace.active_limit_rows
        assert limit_rows[held] >= 0
        assert limit_rows[makes_up] < 0

        offsets = compiled.perforations.well_offsets
        cell_to_row = workspace.topology.active.cell_to_row
        held_row = cell_to_row[compiled.perforations.cell_indices[offsets[held]]]
        other_row = cell_to_row[compiled.perforations.cell_indices[offsets[makes_up]]]
        size = workspace.state.x.shape[1]
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None
        analytic = coupling.toarray()[
            other_row * size : (other_row + 1) * size, held_row * size : (held_row + 1) * size
        ]
        assert np.abs(analytic[:, 0]).max() > 0.0

        x0 = workspace.state.x.copy()
        step = step_sizes(workspace)[0]
        magnitude = np.abs(workspace.system.residual).max()
        responses = []
        for divisor in (4.0, 16.0):
            plus, minus = x0.copy(), x0.copy()
            plus[held_row, 0] += step / divisor
            minus[held_row, 0] -= step / divisor
            workspace.state.x[:] = plus
            assemble_system(workspace=workspace, time_step_size=TIME_STEP)
            upper = workspace.system.residual[other_row].copy()
            workspace.state.x[:] = minus
            assemble_system(workspace=workspace, time_step_size=TIME_STEP)
            lower = workspace.system.residual[other_row].copy()
            responses.append((upper - lower) / (2.0 * step / divisor))
        workspace.state.x[:] = x0
        atol = max(1e-3 * np.abs(responses[-1]).max(), SINGLE_PRECISION_NOISE * magnitude / step)
        np.testing.assert_allclose(analytic[:, 0], responses[-1], rtol=5e-2, atol=atol)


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
            rate_derivatives_by_bhp=np.zeros((1, 3)),
            bhp_response=np.zeros((1, 3)),
            partner_offsets=np.zeros(2, dtype=np.int64),
            partner_perforations=np.zeros(0, dtype=np.int64),
            partner_response=np.zeros((0, 3)),
            oil_rates=rates[0:1],
            water_rates=rates[1:2],
            gas_rates=np.zeros(1),
            diagonal_slot=np.zeros(1, dtype=np.int32),
            properties=properties,
            out_residual=residual,
            out_blocks=blocks,
            out_cross_rows=np.zeros(4, dtype=np.int64),
            out_cross_columns=np.zeros(4, dtype=np.int64),
            out_cross_values=np.zeros(4),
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
    @pytest.mark.parametrize("pressure_difference", [300.0, -300.0])
    def test_the_block_matches_finite_differences_of_the_residual(
        self, kind: int, pressure_difference: float
    ) -> None:
        _, analytic = self.run(self.STATE, kind=kind, pressure_difference=pressure_difference)
        numeric = np.zeros((2, 2))
        for variable in range(2):
            step = 1e-6 * (1500.0 if variable == 0 else 1.0)
            plus, minus = self.STATE.copy(), self.STATE.copy()
            plus[0, variable] += step
            minus[0, variable] -= step
            numeric[:, variable] = (
                self.run(plus, kind=kind, pressure_difference=pressure_difference)[0]
                - self.run(minus, kind=kind, pressure_difference=pressure_difference)[0]
            ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9 * np.abs(numeric).max())


class TestReversedConnectionMass:
    """What a reversed connection puts back in the grid is what its rate takes out of the well."""

    GAS_PAIRS = np.array([[1, 1], [0, 0], [2, 0]], dtype=np.int8)  # ww, oo, and gas in the oil
    GAS_COMPONENT_ROW = np.array([0, 1, 2], dtype=np.int8)

    @classmethod
    def run(cls, *, kind: int, oil_rate: float) -> np.ndarray:
        """The residual of one connection with an oil rate and a gas dissolved in the oil."""
        base = build_properties(np.array([[1500.0, 0.45]]))
        properties = base._replace(
            partial_densities=np.array([[0.0, 50.0, 4.0]]),
            partial_density_derivatives=np.zeros((1, 3, 3)),
        )
        residual = np.zeros((1, 3))
        scatter_well_rates(
            pairs=cls.GAS_PAIRS,
            component_row=cls.GAS_COMPONENT_ROW,
            water_column=1,
            switch_column=-1,
            inverse_reference_densities=np.ones(3),
            well_kinds=np.array([kind], dtype=np.int8),
            injector_kind=int(WellKind.INJECTOR),
            well_offsets=np.array([0, 1], dtype=np.int32),
            perforation_cells=np.zeros(1, dtype=np.int32),
            cell_to_row=np.zeros(1, dtype=np.int32),
            derivative_offsets=np.array([0, 9], dtype=np.int32),
            rate_derivatives=np.zeros(9),
            rate_derivatives_by_bhp=np.zeros((1, 3)),
            bhp_response=np.zeros((1, 3)),
            partner_offsets=np.zeros(2, dtype=np.int64),
            partner_perforations=np.zeros(0, dtype=np.int64),
            partner_response=np.zeros((0, 3)),
            oil_rates=np.array([oil_rate]),
            water_rates=np.zeros(1),
            gas_rates=np.zeros(1),
            diagonal_slot=np.zeros(1, dtype=np.int32),
            properties=properties,
            out_residual=residual,
            out_blocks=np.zeros((1, 3, 3)),
            out_cross_rows=np.zeros(4, dtype=np.int64),
            out_cross_columns=np.zeros(4, dtype=np.int64),
            out_cross_values=np.zeros(4),
        )
        return residual[0]

    def test_a_producers_reversed_connection_returns_its_dissolved_gas_too(self) -> None:
        residual = self.run(kind=WellKind.PRODUCER, oil_rate=-5.0)
        np.testing.assert_allclose(residual, [-5.0 * 50.0, 0.0, -5.0 * 4.0], rtol=1e-14)

    def test_a_producers_forward_connection_takes_its_dissolved_gas_too(self) -> None:
        residual = self.run(kind=WellKind.PRODUCER, oil_rate=5.0)
        np.testing.assert_allclose(residual, [5.0 * 50.0, 0.0, 5.0 * 4.0], rtol=1e-14)

    def test_an_injectors_phase_enters_pure(self) -> None:
        residual = self.run(kind=WellKind.INJECTOR, oil_rate=5.0)
        np.testing.assert_allclose(residual, [-5.0 * 50.0, 0.0, 0.0], rtol=1e-14)


class TestInvalidWells:
    """A rate or derivative that is not finite is refused, naming the well, before it is scattered."""

    @staticmethod
    def get_flowing_terms() -> tuple[WellTerms, int]:
        _, workspace = make_case_with_bhp_wells(
            name="three_phase", producer_bhp=1500.0, injector_bhp=7000.0
        )
        assemble(workspace)
        terms = workspace.wells
        assert terms is not None
        return terms, int(terms.coupling.flowing_perforations[0])

    def test_finite_wells_are_accepted(self) -> None:
        terms, _ = self.get_flowing_terms()
        raise_on_invalid_well(terms=terms)

    def test_a_well_that_was_not_resolved_is_not_looked_at(self) -> None:
        terms, perforation = self.get_flowing_terms()
        well = (
            int(np.searchsorted(terms.compiled.perforations.well_offsets, perforation, "right"))
            - 1
        )
        terms.workspace.bhps[well] = np.nan
        terms.workspace.connection_oil_rates[perforation] = np.nan
        raise_on_invalid_well(terms=terms)

    @pytest.mark.parametrize(
        "name", ["connection_oil_rates", "connection_water_rates", "connection_gas_rates"]
    )
    def test_a_rate_that_is_not_finite_names_the_well(self, name: str) -> None:
        terms, perforation = self.get_flowing_terms()
        getattr(terms.workspace, name)[perforation] = np.nan
        with pytest.raises(WellConvergenceError, match=rf"{terms.compiled.names[0]!r}.*rate"):
            raise_on_invalid_well(terms=terms)

    def test_a_derivative_that_is_infinite_names_the_well(self) -> None:
        terms, perforation = self.get_flowing_terms()
        terms.workspace.dq_dbhp_connection[perforation, 1] = np.inf
        with pytest.raises(WellConvergenceError, match=rf"{terms.compiled.names[0]!r}"):
            raise_on_invalid_well(terms=terms)

    def test_a_response_that_is_not_finite_is_refused(self) -> None:
        terms, perforation = self.get_flowing_terms()
        terms.bhp_response[perforation, 0] = np.nan
        with pytest.raises(WellConvergenceError, match="derivative"):
            raise_on_invalid_well(terms=terms)

    def test_a_block_entry_that_is_not_finite_is_refused(self) -> None:
        terms, _ = self.get_flowing_terms()
        terms.workspace.dq_dx_connection[0] = np.nan
        with pytest.raises(WellConvergenceError, match="derivative"):
            raise_on_invalid_well(terms=terms)


class TestBottomHolePressureResponse:
    """A rate-controlled well's bottom-hole pressure moves with every cell it perforates."""

    STATE = np.array([[1500.0, 0.45], [1800.0, 0.30]])
    DQ_DBHP = np.array([[0.02, 0.01, 0.0], [0.03, 0.05, 0.0]])
    RESPONSE = np.array([[-0.4, 0.1, 0.0], [-0.6, 0.2, 0.0]])

    def run(self, *, kind: int) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
        properties = build_properties(self.STATE)
        residual = np.zeros((2, 2))
        blocks = np.zeros((2, 2, 2))
        rows, columns, values = (
            np.zeros(8, dtype=np.int64),
            np.zeros(8, dtype=np.int64),
            np.zeros(8),
        )
        count = scatter_well_rates(
            pairs=PAIRS,
            component_row=COMPONENT_ROW,
            water_column=1,
            switch_column=-1,
            inverse_reference_densities=INVERSE_REFERENCE_DENSITIES,
            well_kinds=np.array([kind], dtype=np.int8),
            injector_kind=int(WellKind.INJECTOR),
            well_offsets=np.array([0, 2], dtype=np.int32),
            perforation_cells=np.array([0, 1], dtype=np.int32),
            cell_to_row=np.array([0, 1], dtype=np.int32),
            derivative_offsets=np.array([0, 36], dtype=np.int32),
            rate_derivatives=np.zeros(36),
            rate_derivatives_by_bhp=self.DQ_DBHP,
            bhp_response=self.RESPONSE,
            partner_offsets=np.zeros(2, dtype=np.int64),
            partner_perforations=np.zeros(0, dtype=np.int64),
            partner_response=np.zeros((0, 3)),
            oil_rates=np.array([5.0, 7.0]),
            water_rates=np.array([2.0, 3.0]),
            gas_rates=np.zeros(2),
            diagonal_slot=np.array([0, 1], dtype=np.int32),
            properties=properties,
            out_residual=residual,
            out_blocks=blocks,
            out_cross_rows=rows,
            out_cross_columns=columns,
            out_cross_values=values,
        )
        return blocks, residual, count, np.stack([rows, columns]), values

    @pytest.mark.parametrize("kind", [WellKind.PRODUCER, WellKind.INJECTOR])
    def test_own_cell_gets_the_response_in_its_block_and_the_other_cell_in_a_cross_entry(
        self, kind: int
    ) -> None:
        blocks, _, count, index, values = self.run(kind=kind)
        properties = build_properties(self.STATE)
        direction = -1.0 if kind == WellKind.INJECTOR else 1.0
        # oil component (equation 0) of connection 0, from oil (phase 0) of its own pressure and
        # from the water saturation of the other cell's response, through the oil partial density
        scale, xi = INVERSE_REFERENCE_DENSITIES[0], properties.partial_densities[0, 1]
        own = blocks[0, 0, 0] - self.run_without_response(kind=kind)[0, 0, 0]
        assert own == pytest.approx(
            scale * direction * self.DQ_DBHP[0, 0] * self.RESPONSE[0, 0] * xi, rel=1e-12
        )
        # the entry of row 0, equation 0, against row 1, pressure: unknown index 1 * 2 + 0
        found = [values[k] for k in range(count) if index[0, k] == 0 and index[1, k] == 2]
        assert found == [
            pytest.approx(scale * direction * self.DQ_DBHP[0, 0] * self.RESPONSE[1, 0] * xi)
        ]

    def run_without_response(self, *, kind: int) -> np.ndarray:
        saved = self.RESPONSE.copy()
        type(self).RESPONSE = np.zeros((2, 3))
        try:
            return self.run(kind=kind)[0]
        finally:
            type(self).RESPONSE = saved


class TestWellsStepStart:
    """A step that fails leaves the wells as the step found them."""

    def test_what_an_iteration_changes_is_undone_by_going_back(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        names = ("bhps", "active_limit_rows", "group_target_rates")
        before = {name: getattr(terms.workspace, name).copy() for name in names}
        record_wells_step_start(terms=terms)
        for name in names:
            array = getattr(terms.workspace, name)
            array[:] = array + 7
        restore_wells_step_start(terms=terms)
        for name in names:
            np.testing.assert_array_equal(getattr(terms.workspace, name), before[name])

    def test_every_persistent_array_comes_back_and_keeps_its_identity(self) -> None:
        from bores.solvers.assembly.wells import PERSISTENT_ARRAYS

        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        before = {name: getattr(terms.workspace, name).copy() for name in PERSISTENT_ARRAYS}
        identities = {name: id(getattr(terms.workspace, name)) for name in PERSISTENT_ARRAYS}
        record_wells_step_start(terms=terms)
        for name in PERSISTENT_ARRAYS:
            getattr(terms.workspace, name)[...] = 7
        restore_wells_step_start(terms=terms)
        for name in PERSISTENT_ARRAYS:
            array = getattr(terms.workspace, name)
            np.testing.assert_array_equal(array, before[name], err_msg=name)
            assert id(array) == identities[name], name

    def test_the_rates_and_connection_results_of_an_attempt_are_undone_too(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        names = (
            "oil_rates",
            "surface_gas_rates",
            "connection_pressures",
            "connection_water_rates",
        )
        before = {name: getattr(terms.workspace, name).copy() for name in names}
        record_wells_step_start(terms=terms)
        for name in names:
            getattr(terms.workspace, name)[:] = 11.0
        restore_wells_step_start(terms=terms)
        for name in names:
            np.testing.assert_array_equal(getattr(terms.workspace, name), before[name])


class TestFrozenConnectionHeads:
    """The weight of the fluid between a well's datum and its connections is held over a step."""

    @staticmethod
    def get_producer_slots(terms: WellTerms) -> slice:
        row = int(np.flatnonzero(terms.compiled.well_kinds == WellKind.PRODUCER)[0])
        return slice(
            int(terms.coupling.flowing_offsets[row]), int(terms.coupling.flowing_offsets[row + 1])
        )

    def test_the_heads_of_a_layered_producer_are_the_weight_of_the_column_to_each_layer(
        self,
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        heads = terms.connection_heads[self.get_producer_slots(terms)]
        assert heads.shape[0] == 3
        # The datum is at the middle of the top layer, and each layer lies deeper than the last
        assert heads[0] == pytest.approx(0.0, abs=1e-6)
        assert np.all(np.diff(heads) > 0.0)

    def test_the_heads_do_not_change_between_iterates_of_a_step_when_the_rates_do(self) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        held = terms.connection_heads.copy()
        for rates in (
            terms.workspace.connection_oil_rates,
            terms.workspace.connection_water_rates,
        ):
            rates[:] = rates * 7.0 + 5.0
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        np.testing.assert_array_equal(terms.connection_heads, held)

    def test_the_heads_follow_the_rates_again_at_the_next_step(self) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        held = terms.connection_heads.copy()
        # Only water flows, which is heavier than the oil it flowed with before
        wells = terms.workspace
        wells.connection_oil_rates[:] = 0.0
        wells.connection_water_rates[:] = 100.0
        assemble(workspace)
        slots = self.get_producer_slots(terms)
        assert np.all(terms.connection_heads[slots][1:] > held[slots][1:])

    def test_a_retry_of_a_cut_step_weighs_the_column_with_the_rates_it_started_from(
        self,
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        first_attempt = terms.connection_heads.copy()
        assert np.any(terms.workspace.connection_oil_rates != 0.0)
        # The attempt failed: its rates are thrown away
        restore_wells_step_start(terms=terms)
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        np.testing.assert_array_equal(terms.connection_heads, first_attempt)

    def test_the_connection_pressures_reported_are_the_bottom_hole_pressure_plus_the_head(
        self,
    ) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="layered_five_spot", producer_bhp=3000.0, injector_bhp=5000.0
        )
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        coupling = terms.coupling
        for row in range(len(terms.compiled.names)):
            start, stop = coupling.flowing_offsets[row], coupling.flowing_offsets[row + 1]
            reported = terms.workspace.connection_pressures[
                coupling.flowing_perforations[start:stop]
            ]
            np.testing.assert_allclose(
                reported,
                terms.workspace.bhps[row] + terms.connection_heads[start:stop],
                rtol=1e-12,
            )

    def test_the_diagonal_blocks_match_finite_differences_with_the_heads_held(self) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="layered_five_spot", producer_bhp=3000.0, injector_bhp=5000.0
        )
        # Away from the connate water saturation, where the relative permeabilities have a kink
        workspace.state.x[:, 1] = 0.4
        check_diagonal_blocks_against_finite_differences(workspace)

    @staticmethod
    def attach_wellbore_models(
        workspace: SolverWorkspace, *, name: str = "homogeneous"
    ) -> WellTerms:
        """The well terms of `workspace` with a wellbore model on every well."""
        terms = workspace.wells
        assert terms is not None
        model = WELLBORES[name](tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        return terms._replace(get_tubing_performance=lambda row: model)

    @pytest.mark.parametrize("name", ["homogeneous", "beggs_brill", "gray"])
    def test_a_well_with_a_wellbore_model_holds_the_walk_of_its_model(self, name: str) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = self.attach_wellbore_models(workspace, name=name)
        assemble(workspace._replace(wells=terms))
        compiled = terms.compiled
        coupling = terms.coupling
        row = int(np.flatnonzero(compiled.well_kinds == WellKind.PRODUCER)[0])
        slots = slice(int(coupling.flowing_offsets[row]), int(coupling.flowing_offsets[row + 1]))
        heads = terms.connection_heads[slots]
        assert heads.shape[0] == 3
        assert heads[0] == pytest.approx(0.0, abs=1e-6)
        assert np.all(np.diff(heads) > 0.0)

        # The walk of the model from the pressure the well started the step with, which a well
        # never solved takes as the mean of its cells
        perforations = compiled.perforations
        rows = coupling.flowing_perforations[slots]
        cell_pressures = coupling.fluids.pressures[slots] + heads
        reference_pressure = float(np.mean(cell_pressures))
        model = terms.get_tubing_performance(row)
        expected = compute_perforation_pressures(
            wellbore=model,
            reference_depth=float(compiled.reference_depths[row]),
            reference_measured_depth=float(compiled.reference_measured_depths[row]),
            reference_pressure=reference_pressure,
            representative_depths=np.asarray(perforations.representative_depths[rows], np.float64),
            representative_measured_depths=np.asarray(
                perforations.representative_measured_depths[rows], np.float64
            ),
            connection_fluids=get_well_connection_fluids(coupling, well_row=row),
            connection_oil_rates=np.zeros(3),
            connection_water_rates=np.zeros(3),
            connection_gas_rates=np.zeros(3),
            is_injector=False,
        )
        np.testing.assert_allclose(heads, expected - reference_pressure, rtol=1e-10, atol=1e-9)

    def test_the_heads_of_a_well_with_a_wellbore_model_do_not_change_between_iterates(
        self,
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = self.attach_wellbore_models(workspace)
        held_workspace = workspace._replace(wells=terms)
        assemble(held_workspace)
        held = terms.connection_heads.copy()
        assert held.any()
        for rates in (
            terms.workspace.connection_oil_rates,
            terms.workspace.connection_water_rates,
        ):
            rates[:] = rates * 7.0 + 5.0
        assemble_system(workspace=held_workspace, time_step_size=TIME_STEP)
        np.testing.assert_array_equal(terms.connection_heads, held)

    def test_the_wells_see_the_cell_pressure_less_the_head_with_the_pressure_applied_unchanged(
        self,
    ) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="layered_five_spot", producer_bhp=3000.0, injector_bhp=5000.0
        )
        terms = self.attach_wellbore_models(workspace)
        assemble(workspace._replace(wells=terms))
        coupling = terms.coupling
        for row in range(len(terms.compiled.names)):
            start, stop = coupling.flowing_offsets[row], coupling.flowing_offsets[row + 1]
            reported = terms.workspace.connection_pressures[
                coupling.flowing_perforations[start:stop]
            ]
            np.testing.assert_allclose(
                reported,
                terms.workspace.bhps[row] + terms.connection_heads[start:stop],
                rtol=1e-12,
            )

    def test_a_well_held_to_a_tubing_head_pressure_limit_still_meets_it(self) -> None:
        case = make_case_with_tubing_limit(thp=1500.0)
        workspace = build_solver_workspace(case=case, simulation_workspace=case.build_workspace())
        terms = workspace.wells
        assert terms is not None
        assemble(workspace)
        row = int(np.flatnonzero(terms.compiled.well_kinds == WellKind.PRODUCER)[0])
        wells = terms.workspace
        assert wells.active_limit_rows[row] != UNSET_INT
        assert wells.thps[row] == pytest.approx(1500.0, rel=1e-3)
        assert wells.surface_oil_rates[row] > 0.0

    def test_the_diagonal_blocks_match_finite_differences_with_the_heads_of_a_model_held(
        self,
    ) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="layered_five_spot", producer_bhp=3000.0, injector_bhp=5000.0
        )
        terms = self.attach_wellbore_models(workspace)
        held_workspace = workspace._replace(wells=terms)
        held_workspace.state.x[:, 1] = 0.4
        check_diagonal_blocks_against_finite_differences(held_workspace)

    def test_a_head_that_is_not_finite_names_the_well(self) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = self.attach_wellbore_models(workspace)
        assemble(workspace._replace(wells=terms))
        terms.workspace.connection_oil_rates[:] = np.inf
        terms.heads_are_stale[0] = True
        with pytest.raises(WellConvergenceError, match=rf"{terms.compiled.names[0]!r}"):
            assemble_system(workspace=workspace._replace(wells=terms), time_step_size=TIME_STEP)

    def test_a_well_that_does_not_flow_and_has_no_model_leaves_the_others_their_heads(
        self,
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        compiled = terms.compiled
        producer = int(np.flatnonzero(compiled.well_kinds == WellKind.PRODUCER)[0])
        model = WELLBORES["homogeneous"](tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        hydraulic = terms._replace(
            options=attrs.evolve(
                terms.options, connection_pressure_mode=ConnectionPressureMode.HYDRAULIC
            ),
            get_tubing_performance=lambda row: model if row == producer else None,
        )
        # The injector's connections are shut, so it does not flow and has no model to need
        offsets = compiled.perforations.well_offsets
        shut = [row for row in range(len(compiled.names)) if row != producer]
        perforations = compiled.perforations
        saved = perforations.completion_statuses.copy()
        for row in shut:
            perforations.completion_statuses[offsets[row] : offsets[row + 1]] = 0
        refresh_well_layout(workspace=workspace, cell_center_depths=hydraulic.cell_center_depths)
        try:
            assert holds_connection_heads(terms=hydraulic)
            assemble(workspace._replace(wells=hydraulic))
        finally:
            perforations.completion_statuses[:] = saved
            refresh_well_layout(
                workspace=workspace, cell_center_depths=hydraulic.cell_center_depths
            )
        coupling = hydraulic.coupling
        slots = slice(
            int(coupling.flowing_offsets[producer]), int(coupling.flowing_offsets[producer + 1])
        )
        assert np.all(np.diff(hydraulic.connection_heads[slots]) > 0.0)

    def test_a_well_the_layout_has_just_brought_in_reads_zero_rates(self) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        rates = terms.workspace.surface_oil_rates
        rates[:] = 5.0
        rates[0] = np.nan

        refresh_well_layout(workspace=workspace, cell_center_depths=terms.cell_center_depths)

        assert rates[0] == 0.0
        assert np.all(rates[1:] == 5.0)

    def test_a_well_that_was_never_solved_has_zero_derivatives(self) -> None:
        # Its zero rates are added to the system, and `0 * nan` made the whole diagonal block nan
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        derivatives = (terms.workspace.dq_dx_connection, terms.workspace.dq_dbhp_connection)
        for values in derivatives:
            values[:] = np.nan

        refresh_well_layout(workspace=workspace, cell_center_depths=terms.cell_center_depths)

        assert all(np.all(values == 0.0) for values in derivatives)

    @pytest.mark.parametrize("has_model", [True, False], ids=["with_model", "without_model"])
    def test_a_stopped_well_takes_part_in_the_decision_as_an_open_one_does(
        self, has_model: bool
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        compiled = terms.compiled
        model = WELLBORES["homogeneous"](tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        hydraulic = terms._replace(
            options=attrs.evolve(
                terms.options, connection_pressure_mode=ConnectionPressureMode.HYDRAULIC
            ),
            get_tubing_performance=lambda row: model if has_model else None,
        )
        saved = compiled.open_statuses.copy()
        compiled.open_statuses[:] = 2
        try:
            if has_model:
                assert holds_connection_heads(terms=hydraulic)
            else:
                with pytest.raises(ValidationError, match="HYDRAULIC"):
                    holds_connection_heads(terms=hydraulic)
        finally:
            compiled.open_statuses[:] = saved

    def test_a_well_without_a_model_is_refused_under_hydraulic_pressures_as_ever(self) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        hydraulic = terms._replace(
            options=attrs.evolve(
                terms.options, connection_pressure_mode=ConnectionPressureMode.HYDRAULIC
            )
        )
        with pytest.raises(ValidationError, match="HYDRAULIC"):
            assemble(workspace._replace(wells=hydraulic))

    def test_no_well_has_a_head_with_gravity_off(self) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        terms = workspace.wells
        assert terms is not None
        gravity_off = terms._replace(hydrostatic_scale=0.0)
        assemble(workspace._replace(wells=gravity_off))
        assert not gravity_off.connection_heads.any()


class TestWellToleranceOfTheSolverWells:
    """The wells are solved to the strict tolerance, or the relaxed one when the loop asks."""

    @pytest.mark.parametrize(("relax", "expected"), [(False, 1e-5), (True, 1e-2)])
    def test_the_tolerance_the_wells_are_solved_to_follows_the_loop(
        self, relax: bool, expected: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.solvers.assembly import wells as wells_module

        _, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        options = attrs.evolve(
            terms.options, well_convergence_tolerance=1e-5, relaxed_well_convergence_tolerance=1e-2
        )
        workspace = workspace._replace(wells=terms._replace(options=options))
        seen: list[float] = []
        real = wells_module.resolve_wells

        def record(**kwargs: object) -> object:
            seen.append(kwargs["options"].well_convergence_tolerance)  # type: ignore[attr-defined]
            return real(**kwargs)

        monkeypatch.setattr(wells_module, "resolve_wells", record)
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP, relax_wells=relax)
        assert seen == [expected]


class TestTubingPerformanceOfTheSolverWells:
    def test_each_well_gets_the_tubing_performance_its_model_names_for_it(self) -> None:
        case, workspace = make_case_with_wells(name="three_phase")
        terms = workspace.wells
        assert terms is not None
        assert case.source_model is not None and case.source_model.wells is not None
        source = case.source_model.wells
        for row, name in enumerate(terms.compiled.names):
            assert terms.get_tubing_performance(row) is source.get_tubing_performance(name)


class TestSurfaceTension:
    # Baker and Swerdloff: 39 - 0.2571 API at 68 F, 37.5 - 0.2571 API at 100 F, times 1 - 0.024 p^0.45
    @pytest.mark.parametrize(
        ("temperature", "pressure", "expected"),
        [(68.0, 0.0, 39.0 - 0.2571 * 30.0), (100.0, 0.0, 37.5 - 0.2571 * 30.0)],
    )
    def test_dead_oil_at_the_two_reference_temperatures(
        self, temperature: float, pressure: float, expected: float
    ) -> None:
        density = 62.37 * 141.5 / (30.0 + 131.5)
        assert compute_gas_liquid_surface_tension(
            oil_density=density, temperature=temperature, pressure=pressure
        ) == pytest.approx(expected, rel=1e-9)

    def test_it_falls_as_pressure_rises(self) -> None:
        density = 62.37 * 141.5 / (30.0 + 131.5)
        tensions = [
            compute_gas_liquid_surface_tension(oil_density=density, temperature=150.0, pressure=p)
            for p in (14.7, 1000.0, 4000.0)
        ]
        assert tensions[0] > tensions[1] > tensions[2] >= 1.0

    def test_an_oil_without_a_density_gets_the_default(self) -> None:
        assert compute_gas_liquid_surface_tension(
            oil_density=0.0, temperature=150.0, pressure=1000.0
        ) == pytest.approx(DEFAULT_GAS_LIQUID_SURFACE_TENSION)


class TestSurfaceTensionInTheModelsUnits:
    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.SI, UnitSystem.LAB])
    def test_the_same_fluid_has_the_same_tension_in_any_unit_system(
        self, unit_system: UnitSystem
    ) -> None:
        field = get_conversion_factors(UnitSystem.FIELD, unit_system)
        back = get_conversion_factors(unit_system, UnitSystem.FIELD)

        def tension(*, factors, density, temperature, pressure) -> float:
            return compute_mean_surface_tension(
                density_sum=2 * density,
                temperature_sum=2 * temperature,
                pressures=np.array([pressure, pressure]),
                density_factor=factors["density"],
                temperature_factor=factors["temperature"],
                temperature_offset=factors["temperature_offset"],
                pressure_factor=factors["pressure"],
            )

        reference = tension(
            factors=get_conversion_factors(UnitSystem.FIELD, UnitSystem.FIELD),
            density=52.0,
            temperature=180.0,
            pressure=2500.0,
        )
        converted = tension(
            factors=back,
            density=52.0 * field["density"],
            temperature=180.0 * field["temperature"] + field["temperature_offset"],
            pressure=2500.0 * field["pressure"],
        )
        assert converted == pytest.approx(reference, rel=1e-9)


class TestGasDissolvedInWaterAtTheWells:
    def test_the_connections_see_the_gas_their_cells_water_holds(self) -> None:
        _, workspace = make_case_with_wells(name="dissolved_gas_in_water")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0)
        coupling = workspace.wells.coupling
        slots = coupling.flowing_offsets[-1]
        rows = workspace.topology.active.cell_to_row[coupling.perforation_cells[:slots]]
        expected = workspace.properties.ratios[rows, 1]
        assert expected.max() > 0.0
        np.testing.assert_allclose(
            coupling.fluids.solution_gas_water_ratios[:slots], expected, rtol=1e-12
        )
        # and the derivative against the cell's pressure is carried too, as the third row
        assert np.any(coupling.derivatives.dr_dx[:slots, 2, 0] != 0.0)


class TestWaterVaporAtTheWells:
    def test_the_connections_see_the_water_their_cells_gas_carries(self) -> None:
        _, workspace = make_case_with_wells(name="vaporized_water")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0)
        coupling = workspace.wells.coupling
        slots = coupling.flowing_offsets[-1]
        rows = workspace.topology.active.cell_to_row[coupling.perforation_cells[:slots]]
        expected = workspace.properties.ratios[rows, 3]
        assert expected.max() > 0.0
        np.testing.assert_allclose(
            coupling.fluids.vaporized_water_gas_ratios[:slots], expected, rtol=1e-12
        )
        # and its derivative against the cell's pressure is the fourth row
        assert np.any(coupling.derivatives.dr_dx[:slots, 3, 0] != 0.0)

    @pytest.mark.parametrize("name", ["three_phase", "gas_water", "dissolved_gas_in_water"])
    def test_the_connections_of_a_model_whose_gas_carries_no_water_see_none(
        self, name: str
    ) -> None:
        _, workspace = make_case_with_wells(name=name)
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0)
        coupling = workspace.wells.coupling
        slots = coupling.flowing_offsets[-1]
        assert not coupling.fluids.vaporized_water_gas_ratios[:slots].any()
        assert not coupling.derivatives.dr_dx[:slots, 3, :].any()

    def test_the_water_the_wells_take_is_the_water_their_surface_rates_report_vapor_included(
        self,
    ) -> None:
        _, with_wells = make_case_with_bhp_wells(
            name="vaporized_water", producer_bhp=100.0, injector_bhp=300.0
        )
        _, _, closed = make_tiny_case(name="vaporized_water")
        saved = (closed.state.x.copy(), closed.state.tag.copy())
        try:
            for workspace in (with_wells, closed):
                switch_to_saturated_gas(workspace, gas_saturation=0.4)
            difference = assemble(with_wells) - assemble(closed)
        finally:
            closed.state.x[:] = saved[0]
            closed.state.tag[:] = saved[1]
        terms = with_wells.wells
        assert terms is not None
        wells = terms.workspace
        rows = with_wells.topology.active.cell_to_row[terms.compiled.perforations.cell_indices]
        densities = with_wells.static.surface_densities[rows[0]]
        sign = np.where(terms.compiled.well_kinds == WellKind.INJECTOR, -1.0, 1.0)
        expected_water = (
            (sign * wells.surface_water_rates).sum()
            * with_wells.static.stb_to_volume_factor
            * densities[1]
        )
        water = (difference / with_wells.static.inverse_reference_densities).sum(axis=0)[0]
        assert expected_water > 0.0
        assert water == pytest.approx(expected_water, rel=1e-6)

    def test_the_diagonal_blocks_match_finite_differences(self) -> None:
        _, workspace = make_case_with_bhp_wells(
            name="vaporized_water", producer_bhp=1500.0, injector_bhp=7000.0
        )
        check_diagonal_blocks_against_finite_differences(workspace)


class TestGatheredSlotConditions:
    def test_every_slot_holds_its_cells_properties(self) -> None:
        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0)
        coupling = workspace.wells.coupling
        fluids = coupling.fluids
        properties = workspace.properties
        slots = coupling.flowing_offsets[-1]
        rows = workspace.topology.active.cell_to_row[coupling.perforation_cells[:slots]]
        assert slots > 0 and (rows >= 0).all()
        for phase, (densities, viscosities, saturations, mobilities, factors) in enumerate(
            zip(
                (fluids.oil_densities, fluids.water_densities, fluids.gas_densities),
                (fluids.oil_viscosities, fluids.water_viscosities, fluids.gas_viscosities),
                (fluids.oil_saturations, fluids.water_saturations, fluids.gas_saturations),
                (fluids.oil_mobilities, fluids.water_mobilities, fluids.gas_mobilities),
                (
                    fluids.oil_formation_volume_factors,
                    fluids.water_formation_volume_factors,
                    fluids.gas_formation_volume_factors,
                ),
                strict=True,
            )
        ):
            np.testing.assert_array_equal(densities[:slots], properties.densities[rows, phase])
            np.testing.assert_array_equal(viscosities[:slots], properties.viscosities[rows, phase])
            np.testing.assert_array_equal(saturations[:slots], properties.saturations[rows, phase])
            # Every slot, an injector's too, holds the cell's own mobility of the phase
            np.testing.assert_allclose(
                mobilities[:slots],
                properties.relative_permeabilities[rows, phase]
                / properties.viscosities[rows, phase],
                rtol=1e-14,
            )

            np.testing.assert_array_equal(factors[:slots], properties.volume_factors[rows, phase])

    def test_the_pressure_adds_the_column_between_the_cell_centre_and_the_perforation(
        self,
    ) -> None:
        from bores.solvers.assembly.wells import refresh_slot_conditions

        _, workspace = make_case_with_wells(name="three_phase")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=1.0)
        terms = workspace.wells
        coupling = terms.coupling
        slots = coupling.flowing_offsets[-1]
        # The case's perforations sit at their cell centres, so give them a column to add
        coupling.depth_offsets[:slots] = np.linspace(5.0, 25.0, slots)
        scale = terms.hydrostatic_scale
        assert scale > 0.0
        refresh_slot_conditions(workspace=workspace)
        fluids = coupling.fluids
        rows = workspace.topology.active.cell_to_row[coupling.perforation_cells[:slots]]
        mixture = (
            fluids.oil_saturations[:slots] * fluids.oil_densities[:slots]
            + fluids.water_saturations[:slots] * fluids.water_densities[:slots]
            + fluids.gas_saturations[:slots] * fluids.gas_densities[:slots]
        )
        np.testing.assert_array_equal(
            fluids.pressures[:slots],
            workspace.state.x[rows, 0] + mixture * scale * coupling.depth_offsets[:slots],
        )
        assert (mixture > 0.0).all()


class TestStackedFluidsForTheCompiledPass:
    """Handing the compiled pass the coupling buffers as they are resolves the wells the same."""

    @pytest.mark.parametrize("name", ["three_phase", "wet_gas"])
    def test_the_wells_resolve_as_they_do_with_the_fluids_gathered_well_by_well(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        import bores.solvers.assembly.wells as wells_module

        calls: list[bool] = []
        mode = {"stacked": True}
        original = wells_module.resolve_wells

        def resolve(**kwargs):
            calls.append(kwargs["stacked_fluids"] is not None)
            if not mode["stacked"]:
                kwargs["stacked_fluids"] = None
            return original(**kwargs)

        monkeypatch.setattr(wells_module, "resolve_wells", resolve)
        results = []
        for mode["stacked"] in (True, False):
            _, workspace = make_case_with_wells(name=name)
            begin_step(workspace=workspace)
            assemble_system(workspace=workspace, time_step_size=1.0)
            wells = workspace.wells.workspace
            results.append((
                wells.bhps.copy(),
                wells.oil_rates.copy(),
                wells.water_rates.copy(),
                wells.gas_rates.copy(),
                wells.dq_dx_connection.copy(),
                workspace.system.residual.copy(),
            ))
        assert calls[0] and not all(np.array_equal(a, np.zeros_like(a)) for a in results[0][:4]), (
            "the stacked path ran on wells that produce"
        )
        for stacked, gathered in zip(*results, strict=True):
            np.testing.assert_array_equal(stacked, gathered)


class TestComputeVoidageWeights:
    def test_free_gas_and_oil_are_each_counted_once(self) -> None:
        weights = compute_voidage_weights(
            observed_rates=np.array([100.0, 50.0, 80000.0]),
            oil_volume_factor=1.5,
            water_volume_factor=1.0,
            gas_volume_factor=0.005,
            solution_gas_oil_ratio=500.0,
            vaporized_oil_gas_ratio=0.0,
            solution_gas_water_ratio=0.0,
            vaporized_water_gas_ratio=0.0,
            stb_to_volume_factor=1.0,
        )

        volume = np.dot(weights, [100.0, 50.0, 80000.0])
        assert volume == pytest.approx(100 * 1.5 + 50 * 1.0 + (80000 - 500 * 100) * 0.005)

    def test_a_well_with_too_little_gas_has_no_free_gas(self) -> None:
        weights = compute_voidage_weights(
            observed_rates=np.array([100.0, 0.0, 20000.0]),
            oil_volume_factor=1.5,
            water_volume_factor=1.0,
            gas_volume_factor=0.005,
            solution_gas_oil_ratio=500.0,
            vaporized_oil_gas_ratio=0.0,
            solution_gas_water_ratio=0.0,
            vaporized_water_gas_ratio=0.0,
            stb_to_volume_factor=1.0,
        )

        assert np.dot(weights, [100.0, 0.0, 20000.0]) == pytest.approx(100 * 1.5)


class TestVoidageWeightsWithVaporizedWater:
    """A gas-water well's weighted surface rates are the reservoir volume its fluids occupy."""

    WATER_FVF = 1.02
    GAS_FVF = 0.004
    DISSOLVED_IN_WATER = 20.0
    VAPORIZED_WATER = 0.0001

    def weights(self, water_rate: float, gas_rate: float) -> tuple[float, float, float]:
        return compute_voidage_weights(
            observed_rates=np.array([0.0, water_rate, gas_rate]),
            oil_volume_factor=1.0,
            water_volume_factor=self.WATER_FVF,
            gas_volume_factor=self.GAS_FVF,
            solution_gas_oil_ratio=0.0,
            vaporized_oil_gas_ratio=0.0,
            solution_gas_water_ratio=self.DISSOLVED_IN_WATER,
            vaporized_water_gas_ratio=self.VAPORIZED_WATER,
            stb_to_volume_factor=1.0,
        )

    def test_the_volume_is_that_of_the_liquid_water_plus_the_gas_that_carries_vapor(self) -> None:
        water_rate, gas_rate = 500.0, 3_000_000.0
        _, water_weight, gas_weight = self.weights(water_rate, gas_rate)

        determinant = 1.0 - self.DISSOLVED_IN_WATER * self.VAPORIZED_WATER
        liquid_water = (water_rate - self.VAPORIZED_WATER * gas_rate) / determinant
        free_gas = (gas_rate - self.DISSOLVED_IN_WATER * water_rate) / determinant
        # The wet gas takes the volume of the dry gas, the vapor being put in its volume factor
        expected = self.WATER_FVF * liquid_water + self.GAS_FVF * free_gas
        assert water_weight * water_rate + gas_weight * gas_rate == pytest.approx(expected)

    def test_the_vapor_ratio_is_not_taken_above_what_the_measured_rates_carry(self) -> None:
        water_rate, gas_rate = 100.0, 3_000_000.0
        _, water_weight, gas_weight = self.weights(water_rate, gas_rate)

        # The gas carries all the water, `Rvw = W / G`, so no liquid water remains and the whole
        # gas rate is free gas
        vaporized = water_rate / gas_rate
        determinant = 1.0 - self.DISSOLVED_IN_WATER * vaporized
        gas_volume = (self.GAS_FVF - vaporized * self.WATER_FVF) / determinant
        assert gas_weight == pytest.approx(gas_volume)
        assert water_weight == pytest.approx(self.WATER_FVF - self.DISSOLVED_IN_WATER * gas_volume)


class TestConnectionsInCellsWithoutARow:
    """A connection in a cell the solver has no row for does not flow, so no fluid is made."""

    @staticmethod
    def make_case_without_the_injectors_layer():
        """The `three_phase` case with the minimum pore volume above that of the top layer."""
        case, _, _ = make_tiny_case(name="three_phase")
        pore_volumes = case.model.reservoir.pore_volumes
        physics = attrs.evolve(
            case.runspec.physics_options, minimum_pore_volume=float(pore_volumes.min()) * 1.01
        )
        return attrs.evolve(case, runspec=attrs.evolve(case.runspec, physics_options=physics))

    def test_the_wells_in_removed_cells_have_no_flowing_connection(self) -> None:
        case = self.make_case_without_the_injectors_layer()
        workspace = build_solver_workspace(case=case, simulation_workspace=case.build_workspace())
        terms = workspace.wells
        assert terms is not None
        rows = workspace.topology.active.cell_to_row[terms.compiled.perforations.cell_indices]
        removed = rows < 0
        assert removed.any()
        flowing = terms.coupling.flowing_perforations[: terms.coupling.flowing_offsets[-1]]
        assert not removed[flowing].any()
        assert (terms.compiled.perforations.row_statuses == ~removed).all()

    def test_a_schedule_opening_cannot_bring_them_back(self) -> None:
        case = self.make_case_without_the_injectors_layer()
        workspace = build_solver_workspace(case=case, simulation_workspace=case.build_workspace())
        terms = workspace.wells
        assert terms is not None
        perforations = terms.compiled.perforations
        perforations.completion_statuses[:] = 1
        for well_row in range(len(terms.compiled.names)):
            rows = terms.compiled.get_flowing_connection_rows(well_row=well_row)
            assert (perforations.row_statuses[rows] == 1).all()

    def test_the_material_balance_closes(self) -> None:
        case = self.make_case_without_the_injectors_layer()
        # The balance is only as close as the linear systems are solved
        case = case.update(
            runspec=lambda runspec: runspec.update(
                newton_options=lambda options: options.update(linear_tolerance=1e-4)
            )
        )
        ledger = list(case.run())[-1].ledger
        assert ledger is not None
        assert max(abs(error) for error in ledger.relative_error) < 1e-6


class TestJudgeEconomicLimits:
    """A failed solve under group limits after the step converged does not end the run."""

    def test_the_converged_wells_and_targets_are_put_back_and_the_failure_is_warned(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import types

        from bores.solvers.assembly import wells as solver_wells
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck()
        group_controls = deck.compiled.group_controls
        assert group_controls is not None
        targets = group_controls.target_rates.copy()
        calls: list[bool] = []

        def fail_when_enforcing(*, workspace: object, enforce_economic_limits: bool) -> None:
            calls.append(enforce_economic_limits)
            if enforce_economic_limits:
                group_controls.target_rates[:] *= 0.5
                deck.workspace.economic_shutins[0] = 1
                raise WellConvergenceError("Group 'G0', Well 'W2': did not settle")

        monkeypatch.setattr(solver_wells, "couple_wells", fail_when_enforcing)
        stand_in = types.SimpleNamespace(
            wells=types.SimpleNamespace(compiled=deck.compiled, workspace=deck.workspace)
        )
        with caplog.at_level("WARNING"):
            shut = solver_wells.judge_economic_limits(workspace=stand_in)  # type: ignore[arg-type]
        assert shut == 0
        assert calls == [True, False]
        np.testing.assert_array_equal(group_controls.target_rates, targets)
        assert not deck.workspace.economic_shutins.any()
        assert "Group 'G0', Well 'W2'" in caplog.text
