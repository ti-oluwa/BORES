"""Tests for `bores.wells.resolution.groups.allocation`."""

import typing
from collections.abc import Callable

import numpy as np
import pytest

from bores.types import Number
from bores.wells.base import Wells
from bores.wells.compile import CompiledWellSystem
from bores.wells.controls import EconomicLimit
from bores.wells.hydraulics.base import ConnectionFluids, WellBoreModel, compile_connection_fluids
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.workspace import WellsWorkspace


def build_group_system(
    *,
    wells_per_group: int = 4,
    groups: int = 2,
    connections: int = 4,
    weak_well: int | None = None,
    gas_heavy_well: int | None = None,
    group_limits: tuple[EconomicLimit] = (),
    return_system: bool = False,
) -> (
    tuple[
        WellsWorkspace
        | Number
        | int
        | tuple[
            CompiledWellSystem | ConnectionFluids | WellBoreModel | WellControlSpec | Wells, ...
        ],
        ...,
    ]
    | tuple[WellsWorkspace, Number, int, int]
):
    """
    Resolves producers in group control, in several groups, each with an oil rate target, on a real
    compiled system. A `weak_well` is given too little productivity to reach its share, and a `gas_heavy_well` a
    gas mobility fifty times the others'. `group_limits` are every group's economic limits.
    """
    import attrs

    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.types import Orientation, PhaseValues
    from bores.wells.compile import compile_well_system
    from bores.wells.controls import ProducerControlMode
    from bores.wells.factories import (
        make_group_control,
        make_producer,
        make_well_controls,
        make_wells,
    )
    from bores.wells.groups import GroupControls, WellGroup, WellGroups
    from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
    from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
    from bores.wells.resolution.system import resolve_wells
    from bores.wells.state import ConnectionSample
    from bores.wells.workspace import build_wells_workspace

    count = wells_per_group * groups
    grid = make_cartesian_grid(nx=count, ny=1, nz=connections, dx=50.0, dy=50.0, dz=10.0)
    wells, controls = [], {}
    for i in range(count):
        well, control = make_producer(
            f"W{i}",
            surface_location=(25.0 + 50.0 * i, 25.0),
            perforation_depths=(0.0, 10.0 * connections),
            target_bhp=1000.0,
            reference_depth=5.0,
            group=f"G{i % groups}",
        )
        wells.append(well)
        controls[f"W{i}"] = attrs.evolve(
            control, mode=ProducerControlMode.GROUP, guide_rate=1.0 + (i % 3) * 0.5
        )
    group_target = wells_per_group * 400.0
    rich_wells = make_wells(*wells)
    compiled = compile_well_system(
        rich_wells,
        make_well_controls(**controls),
        grid,
        permeabilities={
            orientation: np.full(count * connections, 100.0) for orientation in Orientation
        },
        group_controls=GroupControls({
            f"G{g}": make_group_control(target_rate=group_target, limits=group_limits)
            for g in range(groups)
        }),
        groups=WellGroups({
            f"G{g}": WellGroup(name=f"G{g}", parent="FIELD") for g in range(groups)
        }),
    )
    if weak_well is not None:
        offsets = compiled.perforations.well_offsets
        compiled.perforations.well_indices[offsets[weak_well] : offsets[weak_well + 1]] *= 1e-4

    samples = [
        ConnectionSample(
            cell_index=k,
            pressure=3000.0 + 2.0 * k,
            temperature=200.0,
            saturations=PhaseValues(0.6, 0.3, 0.1),
            mobilities=PhaseValues(0.2, 0.1, 0.5),
            densities=PhaseValues(50.0, 62.4, 5.0),
            viscosities=PhaseValues(1.0, 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.2, 1.0, 0.01),
        )
        for k in range(connections)
    ]
    fluids = compile_connection_fluids(connection_samples=samples)
    heavy_fluids = compile_connection_fluids(
        connection_samples=[
            sample._replace(mobilities=PhaseValues(0.2, 0.1, 25.0)) for sample in samples
        ]
    )

    def get_fluids(row: int | np.integer) -> ConnectionFluids:
        return heavy_fluids if row == gas_heavy_well else fluids

    tubing = homogeneous_wellbore(tubing_inner_diameter=0.25)
    workspace = build_wells_workspace(
        n_wells=count, n_connections=int(compiled.perforations.well_indices.shape[0])
    )
    spec = WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HYDRAULIC)
    resolve_wells(
        compiled_system=compiled,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=lambda row: tubing,
        get_connection_fluids=get_fluids,
    )
    if return_system:
        return workspace, group_target, groups, count, (compiled, spec, fluids, tubing, rich_wells)
    return workspace, group_target, groups, count


def resolve_group_system_again(
    system: tuple[
        CompiledWellSystem | ConnectionFluids | WellBoreModel | WellControlSpec | Wells, ...
    ],
) -> Callable[..., typing.Any]:
    from bores.wells.resolution.system import resolve_wells

    compiled, spec, fluids, tubing, _ = system
    return lambda workspace: resolve_wells(
        compiled_system=compiled,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=lambda row: tubing,
        get_connection_fluids=lambda row: fluids,
    )


class TestGroupAllocation:
    """Group targets are allocated across member wells."""

    def test_group_oil_rate_targets_are_met_across_the_wells_of_each_group(self) -> None:
        workspace, group_target, groups, count = build_group_system()
        for group in range(groups):
            total = float(workspace.surface_oil_rates[group:count:groups].sum())
            assert total == pytest.approx(group_target, rel=1e-3)
        assert np.all(workspace.surface_oil_rates > 0.0)

    def test_a_well_that_cannot_reach_its_share_has_the_shortfall_taken_up_by_its_group(
        self,
    ) -> None:
        even, group_target, groups, count = build_group_system()
        workspace, _, _, _ = build_group_system(weak_well=0)
        # The weak well falls short of what it produced with the others, and its group still makes
        # its target, so the other wells in the group are producing more.
        assert workspace.surface_oil_rates[0] < 0.5 * even.surface_oil_rates[0]
        total = float(workspace.surface_oil_rates[0:count:groups].sum())
        assert total == pytest.approx(group_target, rel=1e-3)
        others = workspace.surface_oil_rates[groups:count:groups]
        assert np.all(others > even.surface_oil_rates[groups:count:groups])

    def test_group_control_stays_configured_after_wells_are_resolved(self) -> None:
        from bores.wells.compile import ProducerControlModeTag

        workspace, _, _, count, system = build_group_system(return_system=True)
        compiled = system[0]
        assert (compiled.controls.control_modes == ProducerControlModeTag.GROUP).all()
        assert (workspace.group_control_modes != -1).all()
        assert not np.isnan(workspace.group_target_rates).any()
        assert workspace.group_control_modes.shape[0] == count

    def test_a_changed_group_target_is_allocated_again_on_the_next_resolve(self) -> None:
        workspace, target, groups, count, system = build_group_system(return_system=True)
        compiled = system[0]
        compiled.group_controls.target_rates[:] = 1.5 * target
        resolve_group_system_again(system)(workspace)
        for group in range(groups):
            delivered = workspace.surface_oil_rates[group:count:groups].sum()
            assert delivered == pytest.approx(1.5 * target, rel=1e-3)

    def test_a_member_that_was_short_of_its_share_recovers_when_it_can_deliver_again(self) -> None:
        workspace, target, groups, count, system = build_group_system(
            weak_well=0, return_system=True
        )
        compiled = system[0]
        shortfall = workspace.surface_oil_rates[0]
        offsets = compiled.perforations.well_offsets
        compiled.perforations.well_indices[offsets[0] : offsets[1]] *= 1e4
        resolve_group_system_again(system)(workspace)
        assert workspace.surface_oil_rates[0] > shortfall
        assert workspace.surface_oil_rates[0:count:groups].sum() == pytest.approx(target, rel=1e-3)

    def test_a_group_member_is_reported_with_the_control_its_group_gave_it(self) -> None:
        from bores.wells.compile import ProducerControlModeTag
        from bores.wells.workspace import load_wells_states

        workspace, _, _, _, system = build_group_system(return_system=True)
        compiled = system[0]
        states = load_wells_states(wells=system[4], compiled_system=compiled, workspace=workspace)
        assert (workspace.group_control_modes == ProducerControlModeTag.OIL_RATE).all()
        assert all(
            state.active_control.mode.value == "oil_rate" for state in states.states.values()
        )
        assert all(state.active_control.target_rate > 0.0 for state in states.states.values())

    def test_a_group_reallocates_a_shut_in_members_share_to_the_wells_still_open(self) -> None:
        from bores.wells.controls import EconomicLimit, EconomicQuantity, WorkoverAction

        limit = EconomicLimit(
            quantity=EconomicQuantity.GOR, max_value=2000.0, workover_action=WorkoverAction.WELL
        )
        workspace, target, groups, count, system = build_group_system(
            wells_per_group=4, gas_heavy_well=0, group_limits=(limit,), return_system=True
        )
        compiled = system[0]
        members = list(range(0, count, groups))
        assert workspace.economic_shutins[0] == 1
        assert workspace.surface_oil_rates[0] == 0.0
        assert not workspace.economic_shutins[members[1:]].any()
        assert workspace.surface_oil_rates[members].sum() == pytest.approx(target, rel=1e-3)
        assert (compiled.controls.control_modes == compiled.controls.control_modes[0]).all()
