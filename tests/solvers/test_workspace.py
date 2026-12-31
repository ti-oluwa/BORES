"""Tests for `bores.solvers.workspace`."""

from typing import NamedTuple

import numpy as np
import pytest

from bores.simulation.case.base import SimulationCase
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.workspace import (
    SolverWorkspace,
    assign_initial_tags,
)
from tests.solvers.factories import make_tiny_case


class Built(NamedTuple):
    case: SimulationCase
    workspace: SolverWorkspace


def build(name: str) -> Built:
    case, _, workspace = make_tiny_case(name=name)
    return Built(case, workspace)


@pytest.fixture(scope="module")
def spe1() -> Built:
    return build("three_phase")


@pytest.fixture(scope="module")
def dead_oil() -> Built:
    return build("dead_oil_water")


@pytest.mark.integration
class TestWorkspaceShapes:
    """Every array has its documented shape and type, and is laid out for the kernels."""

    @pytest.mark.parametrize("fixture", ["spe1", "dead_oil"])
    def test_arrays_have_the_documented_shapes_and_types(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        workspace = request.getfixturevalue(fixture).workspace
        n = workspace.topology.active.n_rows
        nv = workspace.phase_system.n_variables
        nc = workspace.phase_system.n_components
        nb = workspace.topology.pattern.indices.shape[0]
        expected = [
            (workspace.state.x, ((n, nv), np.float64)),
            (workspace.state.tag, ((n,), np.int8)),
            (workspace.state.switch_count, ((n,), np.int8)),
            (workspace.state.step_start_mass, ((n, nc), np.float64)),
            (workspace.properties.phase_pressures, ((n, 3), np.float64)),
            (workspace.properties.mass_derivatives, ((n, nc, nv), np.float64)),
            (workspace.system.block_values, ((nb, nv, nv), np.float64)),
            (workspace.system.residual, ((n, nc), np.float64)),
            (workspace.system.update, ((n, nv), np.float64)),
            (workspace.static.reference_pore_volumes, ((n,), np.float64)),
            (workspace.static.surface_densities, ((n, 3), np.float64)),
        ]
        for array, (shape, dtype) in expected:
            assert array.shape == shape
            assert array.dtype == dtype
            assert array.flags.c_contiguous


@pytest.mark.integration
class TestStaticTerms:
    """What the run keeps fixed."""

    def test_the_inverse_pore_volumes_invert_the_pore_volumes(self, spe1: Built) -> None:
        static = spe1.workspace.static
        np.testing.assert_allclose(
            static.inverse_reference_pore_volumes * static.reference_pore_volumes, 1.0, rtol=1e-15
        )

    def test_the_surface_densities_are_those_of_the_regions_tables(self, spe1: Built) -> None:
        pvt_static = spe1.case.model.fluid.pvt.region(1).static
        densities = spe1.workspace.static.surface_densities
        assert np.all(densities[:, 0] == pvt_static.stock_tank_oil_density)
        assert np.all(densities[:, 2] == pvt_static.stock_tank_gas_density)

    def test_the_critical_saturations_are_the_rock_end_points_and_off_where_they_are_zero(
        self, spe1: Built
    ) -> None:
        rock = spe1.case.model.reservoir.rock
        row_to_cell = spe1.workspace.topology.active.row_to_cell
        static = spe1.workspace.static
        for critical, end_points in (
            (static.critical_water_saturation, rock.irreducible_water_saturation),
            (static.critical_gas_saturation, rock.residual_gas_saturation),
        ):
            expected = np.asarray(end_points, dtype=np.float64)[row_to_cell]
            positive = expected > 0.0
            np.testing.assert_array_equal(critical[positive], expected[positive])
            assert np.isnan(critical[~positive]).all()


@pytest.mark.integration
class TestInitialTags:
    """The tags follow the initial state."""

    def test_spe1_oil_is_undersaturated_everywhere(self, spe1: Built) -> None:
        assert np.all(spe1.workspace.state.tag == VariableTag.UNDERSATURATED_OIL)

    def test_dead_oil_has_nothing_to_switch(self, dead_oil: Built) -> None:
        assert np.all(dead_oil.workspace.state.tag == VariableTag.SATURATED)

    def test_the_regime_flags_follow_the_tags(self, spe1: Built) -> None:
        buffers = spe1.workspace.regime_buffers
        assert not buffers.oil_is_saturated.any()
        assert buffers.gas_is_saturated.all() and buffers.water_is_saturated.all()


class TestAssignInitialTags:
    """The rules, on states a deck cannot easily make."""

    @staticmethod
    def assign(
        *,
        gas: list[float],
        oil: list[float],
        rs: list[float],
        rv: list[float] | None = None,
        rsw: list[float] | None = None,
        rvw: list[float] | None = None,
        has_oil_and_gas: bool = True,
        allow_gas: bool = True,
        allow_water: bool = False,
        allow_dry: bool = False,
    ) -> list[int]:
        n = len(gas)
        one = np.ones(n)
        tag = np.zeros(n, dtype=np.int8)
        assign_initial_tags(
            gas_saturation=np.array(gas),
            oil_saturation=np.array(oil),
            solution_gor=np.array(rs),
            vaporized_oil_ratio=np.array(rv if rv is not None else [0.0] * n),
            gas_solubility_in_water=np.array(rsw if rsw is not None else [0.0] * n),
            vaporized_water_ratio=np.array(rvw if rvw is not None else [0.0] * n),
            water_saturation=0.2 * one,
            saturated_solution_gor=100.0 * one,
            saturated_vaporized_oil_ratio=1e-4 * one,
            saturated_gas_solubility_in_water=10.0 * one,
            saturated_vaporized_water_ratio=2e-5 * one,
            has_oil_and_gas=has_oil_and_gas,
            allow_undersaturated_oil=True,
            allow_undersaturated_gas=allow_gas,
            allow_undersaturated_water=allow_water,
            allow_dry_gas=allow_dry,
            allow_dry_saturated=False,
            oil_presence_saturation=1e-3,
            gas_presence_saturation=1e-3,
            out_tag=tag,
        )
        return tag.tolist()

    def test_a_gas_cap_is_saturated_and_oil_below_it_is_undersaturated(self) -> None:
        tags = self.assign(gas=[0.6, 0.0], oil=[0.2, 0.7], rs=[100.0, 60.0], allow_gas=False)
        assert tags == [VariableTag.SATURATED, VariableTag.UNDERSATURATED_OIL]

    def test_a_water_zone_cell_is_saturated_with_nothing_to_track(self) -> None:
        assert self.assign(gas=[0.0], oil=[0.0], rs=[0.0]) == [VariableTag.SATURATED]

    def test_a_gas_cell_without_oil_that_can_take_more_is_undersaturated_gas(self) -> None:
        tags = self.assign(gas=[0.8], oil=[0.0], rs=[0.0], rv=[2e-5])
        assert tags == [VariableTag.UNDERSATURATED_GAS]

    def test_oil_at_its_bubble_point_is_saturated(self) -> None:
        assert self.assign(gas=[0.0], oil=[0.7], rs=[100.0]) == [VariableTag.SATURATED]

    def test_gas_water_below_the_solubility_limit_is_undersaturated_water(self) -> None:
        tags = self.assign(
            gas=[0.0, 0.0, 0.3],
            oil=[0.0] * 3,
            rs=[0.0] * 3,
            rsw=[4.0, 10.0, 4.0],
            has_oil_and_gas=False,
            allow_water=True,
        )
        assert tags == [
            VariableTag.UNDERSATURATED_WATER,
            VariableTag.SATURATED,
            VariableTag.SATURATED,
        ]

    def test_a_gas_filled_cell_that_holds_less_water_than_it_could_starts_dry(self) -> None:
        tags = self.assign(
            gas=[1.0, 1.0, 0.6],
            oil=[0.0] * 3,
            rs=[0.0] * 3,
            rvw=[1e-5, 2e-5, 1e-5],
            has_oil_and_gas=False,
            allow_dry=True,
        )
        assert tags == [VariableTag.DRY_GAS, VariableTag.SATURATED, VariableTag.SATURATED]

    def test_no_cell_starts_dry_where_the_system_does_not_allow_it(self) -> None:
        tags = self.assign(
            gas=[1.0], oil=[0.0], rs=[0.0], rvw=[1e-5], has_oil_and_gas=False, allow_dry=False
        )
        assert tags == [VariableTag.SATURATED]


class TestRestrictGroupsToActive:
    def test_the_inactive_cells_leave_the_groups_when_many_are_inactive(self) -> None:
        from bores.reservoir.regions import group_cells_by_region
        from bores.solvers.workspace import restrict_groups_to_active

        regions = np.array([1, 1, 2, 2, 1, 2], dtype=np.int32)
        cell_to_row = np.array([0, -1, 1, -1, -1, 2], dtype=np.int32)
        groups = restrict_groups_to_active(
            groups=group_cells_by_region(saturation_region=regions),
            cell_to_row=cell_to_row,
            minimum_inactive_fraction=0.2,
        )
        assert groups.saturation_regions == (1, 2)
        np.testing.assert_array_equal(groups.cell_indices[0], [0])
        np.testing.assert_array_equal(groups.cell_indices[1], [2, 5])

    def test_a_group_left_with_no_active_cell_is_dropped(self) -> None:
        from bores.reservoir.regions import group_cells_by_region
        from bores.solvers.workspace import restrict_groups_to_active

        regions = np.array([1, 1, 2, 2], dtype=np.int32)
        cell_to_row = np.array([0, 1, -1, -1], dtype=np.int32)
        groups = restrict_groups_to_active(
            groups=group_cells_by_region(saturation_region=regions),
            cell_to_row=cell_to_row,
            minimum_inactive_fraction=0.2,
        )
        assert groups.saturation_regions == (1,)

    def test_few_inactive_cells_leave_the_groups_alone(self) -> None:
        from bores.reservoir.regions import group_cells_by_region
        from bores.solvers.workspace import restrict_groups_to_active

        groups = group_cells_by_region(saturation_region=np.ones(10, dtype=np.int32))
        cell_to_row = np.arange(10, dtype=np.int32)
        cell_to_row[3] = -1
        restricted = restrict_groups_to_active(
            groups=groups, cell_to_row=cell_to_row, minimum_inactive_fraction=0.2
        )
        assert restricted is groups


class TestRestrictedSaturationFunctionInputs:
    def test_the_curves_of_the_active_cells_equal_those_of_a_full_grid_evaluation(self) -> None:
        from bores.blackoil.caches.satfunc import compute_satfunc_cache
        from bores.solvers.workspace import restrict_satfunc_inputs

        case, simulation_workspace, workspace = make_tiny_case(name="three_phase")
        inputs = workspace.inputs
        n_cells = inputs.saturation_region.shape[0]
        cell_to_row = np.full(n_cells, -1, dtype=np.int32)
        active = np.arange(0, n_cells, 2)
        cell_to_row[active] = np.arange(active.size)
        groups, endpoints, leverett_rock = restrict_satfunc_inputs(
            simulation_workspace=simulation_workspace,
            case=case,
            cell_to_row=cell_to_row,
            minimum_inactive_fraction=0.2,
        )
        assert sum(len(cells) for cells in groups.cell_indices) == active.size

        def evaluate(**grouping: object):
            state = inputs.reservoir
            return compute_satfunc_cache(
                water_saturation=state.water_saturation,
                oil_saturation=state.oil_saturation,
                gas_saturation=state.gas_saturation,
                saturation_region=inputs.saturation_region,
                satfunc=inputs.fluid.satfunc,
                dtype=np.float64,
                **grouping,  # type: ignore[arg-type]
            )

        full = evaluate(
            region_groups=inputs.region_groups,
            endpoints=inputs.endpoints,
            leverett_rock=inputs.leverett_rock,
        )
        restricted = evaluate(
            region_groups=groups, endpoints=endpoints, leverett_rock=leverett_rock
        )
        for name in (
            "water_relative_permeability",
            "oil_relative_permeability",
            "gas_relative_permeability",
            "oil_water_capillary_pressure",
        ):
            reference, value = getattr(full, name), getattr(restricted, name)
            np.testing.assert_array_equal(value[active], reference[active], err_msg=name)


class TestSolverRefreshesTheSimulationCaches:
    def test_the_physics_a_report_reads_follows_the_last_evaluation(self) -> None:
        from bores.solvers.assembly.properties import evaluate_properties

        _, simulation_workspace, workspace = make_tiny_case(name="dead_oil_water")
        original = workspace.state.x.copy()
        try:
            evaluate_properties(workspace=workspace)
            before = simulation_workspace.physics.pvt.oil_formation_volume_factor.copy()
            workspace.state.x[:, 0] *= 1.3
            evaluate_properties(workspace=workspace)
            after = simulation_workspace.physics.pvt.oil_formation_volume_factor
            assert not np.array_equal(before, after)
        finally:
            workspace.state.x[:] = original
            evaluate_properties(workspace=workspace)
