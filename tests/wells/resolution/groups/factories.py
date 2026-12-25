"""Builders of small group decks for the tests of `bores.wells.resolution.groups`."""

import typing

import attrs
import numpy as np

from bores.grids.factories.cartesian import make_cartesian_grid
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import FluidPhase, Number, Orientation, PhaseValues
from bores.wells.controls import EconomicLimit, InjectorControlMode, Limit, ProducerControlMode
from bores.wells.factories import (
    make_group_control,
    make_injector,
    make_producer,
    make_well_controls,
    make_wells,
)
from bores.wells.groups import GroupControls, WellGroup, WellGroups
from bores.wells.hydraulics.base import ConnectionFluids, compile_connection_fluids
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.runtime.compile import CompiledWellSystem, compile_well_system
from bores.wells.runtime.workspace import WellsWorkspace, build_wells_workspace
from bores.wells.state import ConnectionSample

CONNECTIONS = 4
"""Connections of every well of a deck."""

GAS_HEAVY_MOBILITY = 25.0
"""Gas mobility of a well made gas heavy, fifty times the others'."""

INJECTOR_BHP = 6000.0
"""Bottom-hole pressure an injector of a deck is held to if its group does not control it."""

WEAK_FACTOR = 1e-4
"""What a weak well's connection factors are multiplied by."""


@attrs.define(slots=False)
class GroupDeck:
    """A compiled system of producers under group control, with what resolves it."""

    compiled: CompiledWellSystem
    """The compiled wells, with their groups."""

    workspace: WellsWorkspace
    """Where the wells are resolved into."""

    options: WellSolveOptions
    """The solver tunables."""

    fluids: ConnectionFluids
    """The conditions at the connections of an ordinary well."""

    heavy_fluids: ConnectionFluids
    """The conditions at the connections of a gas heavy well."""

    gas_heavy_wells: tuple[int, ...]
    """Rows of the wells given `heavy_fluids`."""

    group_target: Number
    """What each top-level group's target was set to."""

    def get_fluids(self, row: typing.Any) -> ConnectionFluids:
        """The conditions at the connections of one well."""
        return self.heavy_fluids if int(row) in self.gas_heavy_wells else self.fluids

    def get_tubing(self, row: typing.Any) -> typing.Any:
        """The wellbore of every well."""
        return homogeneous_wellbore(tubing_inner_diameter=0.25)


def make_group_deck(
    *,
    wells_per_group: int = 4,
    groups: int = 2,
    nested: bool = False,
    weak_wells: typing.Sequence[int] = (),
    gas_heavy_wells: typing.Sequence[int] = (),
    group_limits: tuple[EconomicLimit, ...] = (),
    guide_rates: typing.Sequence[Number | None] | None = None,
    target_per_well: Number = 400.0,
    injected_phase: FluidPhase | None = None,
    well_limits: typing.Mapping[int, typing.Sequence[Limit]] | None = None,
    **spec_options: typing.Any,
) -> GroupDeck:
    """
    Builds producers under group control, each group with an oil rate target and the wells of
    its own.

    :param wells_per_group: Wells in each group.
    :param groups: How many groups. With `nested` the groups are the children of one more.
    :param nested: Whether the groups sit under a group `A` that has a target of its own, which
        makes every well a member of two groups.
    :param weak_wells: Rows of wells given too little productivity to reach their share.
    :param gas_heavy_wells: Rows of wells given fifty times the gas mobility of the others.
    :param group_limits: Economic limits of every group.
    :param guide_rates: The guide rate of each well, `None` for none, repeating from the start.
        `1.0 + (row % 3) * 0.5` if not given.
    :param target_per_well: The oil rate target of a group, for each well in it.
    :param injected_phase: If given, the wells are injectors of this phase, in groups with a rate
        target of it, and `weak_wells` and `gas_heavy_wells` are not used.
    :param well_limits: The limits of each well, by row.
    :param spec_options: Further fields of the `WellSolveOptions`.
    :returns: The deck, not yet resolved.
    """
    count = wells_per_group * groups
    grid = make_cartesian_grid(nx=count, ny=1, nz=CONNECTIONS, dx=50.0, dy=50.0, dz=10.0)
    names = [f"G{g}" for g in range(groups)]
    parent = "A" if nested else "FIELD"
    wells, controls = [], {}
    for i in range(count):
        if injected_phase is None:
            well, control = make_producer(
                f"W{i}",
                surface_location=(25.0 + 50.0 * i, 25.0),
                perforation_depths=(0.0, 10.0 * CONNECTIONS),
                target_bhp=1000.0,
                reference_depth=5.0,
                group=names[i % groups],
                limits=(well_limits or {}).get(i),
            )
            group_mode = ProducerControlMode.GROUP
        else:
            well, control = make_injector(
                f"W{i}",
                injected_phase=injected_phase,
                surface_location=(25.0 + 50.0 * i, 25.0),
                perforation_depths=(0.0, 10.0 * CONNECTIONS),
                target_bhp=INJECTOR_BHP,
                reference_depth=5.0,
                group=names[i % groups],
                limits=(well_limits or {}).get(i),
            )
            group_mode = InjectorControlMode.GROUP
        if guide_rates is None:
            guide_rate = 1.0 + (i % 3) * 0.5
        else:
            guide_rate = guide_rates[i % len(guide_rates)]
        wells.append(well)
        controls[f"W{i}"] = attrs.evolve(control, mode=group_mode, guide_rate=guide_rate)

    group_target = wells_per_group * target_per_well
    group_controls = {
        name: make_group_control(
            target_rate=group_target, limits=group_limits, injected_phase=injected_phase
        )
        for name in names
    }
    hierarchy = {name: WellGroup(name=name, parent=parent) for name in names}
    if nested:
        group_controls["A"] = make_group_control(target_rate=groups * group_target)
        hierarchy["A"] = WellGroup(name="A", parent="FIELD")
    compiled = compile_well_system(
        make_wells(*wells),
        make_well_controls(**controls),
        grid,
        permeabilities={
            orientation: np.full(count * CONNECTIONS, 100.0) for orientation in Orientation
        },
        group_controls=GroupControls(group_controls),
        groups=WellGroups(hierarchy),
    )
    offsets = compiled.perforations.well_offsets
    for row in weak_wells:
        compiled.perforations.well_indices[offsets[row] : offsets[row + 1]] *= WEAK_FACTOR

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
        for k in range(CONNECTIONS)
    ]
    heavy = [
        sample._replace(mobilities=PhaseValues(0.2, 0.1, GAS_HEAVY_MOBILITY)) for sample in samples
    ]
    return GroupDeck(
        compiled=compiled,
        workspace=build_wells_workspace(
            n_wells=count, n_connections=int(compiled.perforations.well_indices.shape[0])
        ),
        options=WellSolveOptions(
            connection_pressure_mode=ConnectionPressureMode.HELD_HEADS, **spec_options
        ),
        fluids=compile_connection_fluids(connection_samples=samples),
        heavy_fluids=compile_connection_fluids(connection_samples=heavy),
        gas_heavy_wells=tuple(gas_heavy_wells),
        group_target=group_target,
    )


def check_group_invariants(deck: GroupDeck, *, groups: int = 2) -> None:
    """
    Resolves a deck and checks what a group must satisfy whatever its members do: every rate is
    finite, a group delivers no more than its target, and a well an economic limit shut in flows
    nothing.

    :param deck: A deck, not yet resolved.
    :param groups: How many groups it was built with, the members of group `g` being the wells
        `g, g + groups, ...`.
    """
    from bores.wells.resolution.system import resolve_wells

    resolve_wells(
        compiled_system=deck.compiled,
        workspace=deck.workspace,
        options=deck.options,
        get_tubing_performance=deck.get_tubing,
        get_connection_fluids=deck.get_fluids,
    )
    workspace = deck.workspace
    count = len(deck.compiled.names)
    assert np.isfinite(workspace.surface_oil_rates).all()
    assert np.isfinite(workspace.surface_gas_rates).all()
    shut = workspace.economic_shutins != 0
    assert (workspace.surface_oil_rates[shut] == 0.0).all()
    target = deck.group_target
    group_targets = deck.compiled.group_controls.target_rates
    for group in range(groups):
        delivered = float(workspace.surface_oil_rates[group:count:groups].sum())
        assert delivered <= max(target, float(group_targets[group])) * (1.0 + 1e-3)
