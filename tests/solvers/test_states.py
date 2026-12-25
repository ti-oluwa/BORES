"""Tests for `bores.solvers.states`."""

import numpy as np
import pytest

from bores.reservoir.mass import compute_masses
from bores.solvers.formulation import VariableTag
from bores.solvers.states import ReservoirStateBuilder
from bores.solvers.workspace import SolverWorkspace
from bores.types import UnitSystem
from tests.solvers.factories import make_fresh_case
from tests.solvers.scenarios import switch_to_saturated_gas, switch_to_undersaturated

PHASE_SYSTEMS = [
    "three_phase",
    "wet_gas",
    "gas_water",
    "dissolved_gas_in_water",
    "dead_oil_water",
    "vaporized_water",
]


def make_builder(*, name: str) -> tuple[ReservoirStateBuilder, SolverWorkspace]:
    """A builder over a fresh case of the named phase system."""
    case, _, workspace = make_fresh_case(name=name)
    builder = ReservoirStateBuilder(
        workspace=workspace,
        initial_state=case.initial_state,
        unit_system=case.model.unit_system,
        dtype=np.float64,
    )
    return builder, workspace


class TestReservoirStateRatios:
    """The ratios and saturation pressures of a state are those of the accepted iterate."""

    def test_a_cell_with_free_gas_reports_the_ratio_of_its_own_pressure(self) -> None:
        builder, workspace = make_builder(name="three_phase")
        switch_to_saturated_gas(workspace, gas_saturation=0.05)
        state, fault = builder.build()
        assert fault is None
        cells = workspace.topology.active.row_to_cell
        on_the_curve = workspace.pvt_cache.saturated_solution_gas_oil_ratio[cells]
        np.testing.assert_allclose(state.solution_gor[cells], on_the_curve, rtol=1e-12)

    def test_the_bubble_point_of_a_saturated_cell_is_its_pressure(self) -> None:
        builder, workspace = make_builder(name="three_phase")
        switch_to_saturated_gas(workspace, gas_saturation=0.05)
        state, _ = builder.build()
        cells = workspace.topology.active.row_to_cell
        np.testing.assert_array_equal(
            state.oil_bubble_point_pressure[cells], state.pressure[cells]
        )

    def test_an_undersaturated_cell_has_a_bubble_point_below_its_pressure(self) -> None:
        builder, workspace = make_builder(name="three_phase")
        switch_to_undersaturated(workspace, tag=VariableTag.UNDERSATURATED_OIL)
        state, _ = builder.build()
        cells = workspace.topology.active.row_to_cell
        bubble = state.oil_bubble_point_pressure[cells]
        assert np.isfinite(bubble).all()
        assert (bubble < state.pressure[cells]).all()

    def test_a_system_without_dissolved_gas_shares_one_read_only_ratio_between_states(
        self,
    ) -> None:
        builder, _ = make_builder(name="dead_oil_water")
        first, _ = builder.build()
        second, _ = builder.build()
        assert first.solution_gor is second.solution_gor
        assert not first.solution_gor.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            first.solution_gor[0] = 1.0


class TestReservoirStateMasses:
    """The masses of a state are those the solve balances."""

    @pytest.mark.parametrize("name", PHASE_SYSTEMS)
    def test_the_masses_add_up_to_the_component_masses_of_the_solve(self, name: str) -> None:
        builder, workspace = make_builder(name=name)
        state, fault = builder.build()
        assert fault is None
        cells = workspace.topology.active.row_to_cell
        components = [component.name.lower() for component in workspace.phase_system.components]
        expected = {
            "oil": state.oil_mass + state.vaporized_oil_mass_in_gas,
            "water": state.total_water_mass,
            "gas": (
                state.free_gas_mass
                + state.dissolved_gas_mass_in_oil
                + state.dissolved_gas_mass_in_water
            ),
        }
        for column, component in enumerate(components):
            np.testing.assert_allclose(
                expected[component][cells], workspace.properties.mass[:, column], rtol=1e-10
            )

    @pytest.mark.parametrize("name", ["three_phase", "wet_gas", "vaporized_water"])
    def test_the_masses_agree_with_the_tables(self, name: str) -> None:
        builder, workspace = make_builder(name=name)
        state, _ = builder.build()
        inputs = workspace.inputs
        reference = compute_masses(
            pressure=state.pressure,
            temperature=state.temperature,
            oil_saturation=state.oil_saturation,
            water_saturation=state.water_saturation,
            gas_saturation=state.gas_saturation,
            solution_gor=state.solution_gor,
            vaporized_oil_gas_ratio=state.vaporized_oil_gas_ratio,
            pore_volumes=inputs.pore_volumes,
            pvt=inputs.fluid.pvt,
            pvt_region_index=inputs.pvt_region,
            gas_solubility_in_water=state.gas_solubility_in_water,
            salinity=inputs.salinity,
            oil_water_capillary_pressure=workspace.satfunc_cache.oil_water_capillary_pressure,
            gas_oil_capillary_pressure=workspace.satfunc_cache.gas_oil_capillary_pressure,
            gas_water_capillary_pressure=workspace.satfunc_cache.gas_water_capillary_pressure,
            vaporized_water=state.vaporized_water_gas_ratio is not None,
            unit_system=UnitSystem.FIELD,
            dtype=np.float64,
        )
        for field in reference._fields:
            if getattr(reference, field) is None:
                assert getattr(state, field) is None
                continue
            np.testing.assert_allclose(
                getattr(state, field), getattr(reference, field), rtol=1e-9, atol=1e-12
            )


class TestReservoirStateWaterVapor:
    """A state whose gas carries water reports the vapor, and no other state does."""

    def test_the_vapor_is_the_water_the_gas_carries_at_its_saturated_ratio(self) -> None:
        builder, workspace = make_builder(name="vaporized_water")
        switch_to_saturated_gas(workspace, gas_saturation=0.3)
        state, fault = builder.build()
        assert fault is None
        cells = workspace.topology.active.row_to_cell
        assert state.vaporized_water_gas_ratio is not None
        assert state.vaporized_water_mass_in_gas is not None
        on_the_curve = workspace.pvt_cache.vaporized_water_gas_ratio[cells]
        np.testing.assert_allclose(
            state.vaporized_water_gas_ratio[cells], on_the_curve, rtol=1e-12
        )
        assert (state.vaporized_water_mass_in_gas[cells] > 0.0).all()
        assert (state.total_water_mass[cells] > state.water_mass[cells]).all()

    @pytest.mark.parametrize("name", ["three_phase", "gas_water", "dissolved_gas_in_water"])
    def test_a_system_whose_gas_carries_no_water_reports_none(self, name: str) -> None:
        builder, _ = make_builder(name=name)
        state, _ = builder.build()
        assert state.vaporized_water_gas_ratio is None
        assert state.vaporized_water_mass_in_gas is None


class TestStatesAreIndependent:
    """A state owns every array that can change."""

    def test_a_state_does_not_change_when_the_workspace_does(self) -> None:
        builder, workspace = make_builder(name="three_phase")
        first, _ = builder.build()
        kept = {name: getattr(first, name).copy() for name in ("pressure", "oil_mass")}
        workspace.state.x[:, 0] *= 0.9
        second, _ = builder.build()
        for name, values in kept.items():
            np.testing.assert_array_equal(getattr(first, name), values)
        assert not np.array_equal(first.pressure, second.pressure)

    def test_the_temperature_is_shared_and_read_only(self) -> None:
        builder, _ = make_builder(name="three_phase")
        first, _ = builder.build()
        second, _ = builder.build()
        assert first.temperature is second.temperature
        assert not first.temperature.flags.writeable
        assert first.pressure is not second.pressure
        assert first.pressure.flags.writeable


class TestNotFiniteState:
    """A value that is not finite is found and named."""

    def test_a_value_that_is_not_finite_is_named_with_its_field_and_cell(self) -> None:
        builder, workspace = make_builder(name="three_phase")
        builder.build()
        workspace.properties.volume_factors[3, 0] = np.nan
        _, fault = builder.build()
        assert fault is not None
        assert "oil_mass" in fault
        assert f"cell {int(workspace.topology.active.row_to_cell[3])}" in fault


class TestBuilderChecks:
    """The arrays of a state must fit the cells of the run."""

    def test_every_array_of_another_size_is_named_before_the_first_state(self) -> None:
        from bores.errors import ValidationError

        case, _, workspace = make_fresh_case(name="three_phase")
        inputs = workspace.inputs._replace(pore_volumes=np.zeros(3))
        broken = workspace._replace(inputs=inputs, state=workspace.state)
        with pytest.raises(ValidationError, match="pore volumes"):
            ReservoirStateBuilder(
                workspace=broken,
                initial_state=case.initial_state,
                unit_system=case.model.unit_system,
                dtype=np.float64,
            )
