"""
One Newton update of the unknowns: relax, limit, then switch the rows that left their regime.

References:
    Appleyard, J. R., Cheshire, I. M. and Pollard, R. K. (1981). Special techniques for fully-
        implicit simulators. Proceedings of the European Symposium on Enhanced Oil Recovery,
        Bournemouth, 395-408 (to verify pages).
    Coats, K. H. (1982). Reservoir simulation: state of the art. Journal of Petroleum Technology
        34(8), 1633-1642.

Method: the update is limited so that a saturation which starts above its critical value and would
cross it stops just above it (the Appleyard chop, named for the cited paper of Appleyard et al.),
and rows that leave their regime are switched to the other primary variable (variable switching,
Coats 1982).
"""

import typing

import numpy as np

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.unknowns.ratio_limits import effective_curves
from bores.solvers.unknowns.variables import (
    apply_newton_update,
    apply_variable_switching,
    apply_water_vapor_switching,
    fill_ratio_scale,
)
from bores.solvers.workspace import SolverWorkspace
from bores.types import Integer, Number

__all__ = ["UpdateResult", "update_variables"]


class UpdateResult(typing.NamedTuple):
    """What an update did."""

    maximum_pressure_change: Number
    """Largest pressure change applied to a row."""

    maximum_saturation_change: Number
    """Largest water or gas saturation change applied to a row (before switching)."""

    switches: Integer
    """Rows whose tag changed."""


def update_variables(
    *, workspace: SolverWorkspace, relaxation: Number, newton_options: NewtonOptions
) -> UpdateResult:
    """
    Adds `relaxation * workspace.system.update` to `workspace.state.x`, within the limits of
    `newton_options`, and switches the rows that left their regime.

    The switching tests need the saturation curves and volume factors at the new pressures, so
    the caches are refreshed at the new `x` before switching. The next `assemble_system` refreshes
    them again for the tags that changed.

    :param workspace: The solver workspace. `state.x`, `state.tag`, `state.switch_count` and
        `state.applied_update` change.
    :param relaxation: Factor in `(0, 1]` on the whole update.
    :param newton_options: Supplies the limits and the switching tolerance.
    :returns: The largest applied changes and the number of switches.
    """
    system = workspace.phase_system
    state = workspace.state
    row_to_cell = workspace.topology.active.row_to_cell
    pvt = workspace.pvt_cache

    rs_curve, rv_curve = effective_curves(workspace=workspace)
    fill_ratio_scale(
        tag=state.tag,
        row_to_cell=row_to_cell,
        oil_curve=rs_curve,
        gas_curve=rv_curve,
        water_curve=pvt.water_gas_solubility_ratio,  # type: ignore[arg-type]
        water_vapor_curve=pvt.vaporized_water_gas_ratio,  # type: ignore[arg-type]
        out_scale=state.ratio_scale,
    )

    tag_before = state.tag.copy()
    can_dry_with_oil = VariableTag.DRY_SATURATED in system.allowed_tags
    apply_newton_update(
        x=state.x,
        update=workspace.system.update,
        tag=state.tag,
        relaxation=relaxation,
        has_oil=system.component_row[0] >= 0,
        water_column=system.water_column,
        switch_column=system.switch_column,
        maximum_pressure_change_relative=newton_options.maximum_pressure_change_relative,
        maximum_saturation_change=newton_options.maximum_newton_saturation_change,
        maximum_ratio_change_relative=newton_options.maximum_ratio_change_relative,
        minimum_pressure=workspace.static.minimum_pressure,
        ratio_scale=state.ratio_scale,
        critical_water_saturation=workspace.static.critical_water_saturation,
        critical_gas_saturation=workspace.static.critical_gas_saturation,
        switch_count=state.switch_count,
        maximum_switches=newton_options.maximum_switches_per_step,
        switch_tolerance=newton_options.switch_tolerance,
        can_leave_saturated=(
            VariableTag.UNDERSATURATED_OIL in system.allowed_tags
            if system.component_row[0] >= 0
            else VariableTag.UNDERSATURATED_WATER in system.allowed_tags
        ),
        can_go_dry=VariableTag.DRY_GAS in system.allowed_tags,
        row_to_cell=row_to_cell,
        water_vapor_curve=pvt.vaporized_water_gas_ratio,  # type: ignore[arg-type]
        gas_presence_saturation=workspace.static.gas_presence_saturation,
        oil_presence_saturation=workspace.static.oil_presence_saturation,
        can_dry_with_oil=can_dry_with_oil,
        out_applied=state.applied_update,
    )
    applied = state.applied_update
    saturation_change = 0.0
    if system.water_column >= 0:
        water_change = applied[:, system.water_column]
        if can_dry_with_oil:
            # The water column of a dry row holds a ratio, not a saturation
            dry_rows = (tag_before == VariableTag.DRY_SATURATED) | (
                tag_before == VariableTag.DRY_UNDERSATURATED_GAS
            )
            water_change = water_change[~dry_rows]
        if water_change.size:
            saturation_change = np.abs(water_change).max()
    if system.switch_column >= 0:
        gas_rows = state.tag == VariableTag.SATURATED
        if can_dry_with_oil:
            gas_rows = gas_rows | (state.tag == VariableTag.DRY_SATURATED)
        if gas_rows.any():
            saturation_change = max(
                saturation_change, np.abs(applied[gas_rows, system.switch_column]).max()
            )

    x_before = None
    in_band = False
    curves_only = False
    if system.switch_column >= 0:
        # After an update that could not be reused the iterate is not about to be, so the
        # saturation functions, pore volumes and cell properties are left for the assembly: the
        # switching tests read only the PVT curves and volume factors
        curves_only = not bool(state.last_update_reusable[0])
        in_band = evaluate_properties(
            workspace=workspace, clip_saturations=True, curves_only=curves_only
        )
        # The curves at the pressure the update has just set
        rs_curve, rv_curve = effective_curves(workspace=workspace)
        x_before = state.x.copy()
        if can_dry_with_oil:
            apply_water_vapor_switching(
                x=state.x,
                tag=state.tag,
                switch_count=state.switch_count,
                row_to_cell=row_to_cell,
                water_column=system.water_column,
                switch_column=system.switch_column,
                allow_dry_undersaturated_gas=VariableTag.DRY_UNDERSATURATED_GAS
                in system.allowed_tags,
                switch_tolerance=newton_options.switch_tolerance,
                maximum_switches=newton_options.maximum_switches_per_step,
                gas_presence_saturation=workspace.static.gas_presence_saturation,
                stb_to_volume_factor=workspace.static.stb_to_volume_factor,
                saturated_vaporized_oil_gas_ratio=rv_curve,
                saturated_vaporized_water_gas_ratio=pvt.vaporized_water_gas_ratio,
                oil_formation_volume_factor=pvt.oil_formation_volume_factor,
                water_formation_volume_factor=pvt.water_formation_volume_factor,
                gas_formation_volume_factor=pvt.gas_formation_volume_factor,
            )

        apply_variable_switching(
            x=state.x,
            tag=state.tag,
            switch_count=state.switch_count,
            row_to_cell=row_to_cell,
            has_oil=system.component_row[0] >= 0,
            water_column=system.water_column,
            switch_column=system.switch_column,
            allow_undersaturated_oil=VariableTag.UNDERSATURATED_OIL in system.allowed_tags,
            allow_undersaturated_gas=VariableTag.UNDERSATURATED_GAS in system.allowed_tags,
            allow_undersaturated_water=VariableTag.UNDERSATURATED_WATER in system.allowed_tags,
            allow_dry_gas=VariableTag.DRY_GAS in system.allowed_tags,
            switch_tolerance=newton_options.switch_tolerance,
            maximum_switches=newton_options.maximum_switches_per_step,
            oil_presence_saturation=workspace.static.oil_presence_saturation,
            stb_to_volume_factor=workspace.static.stb_to_volume_factor,
            surface_densities=workspace.static.surface_densities,
            saturated_solution_gas_oil_ratio=rs_curve,
            saturated_vaporized_oil_gas_ratio=rv_curve,
            saturated_gas_solubility_in_water=pvt.water_gas_solubility_ratio,
            saturated_vaporized_water_gas_ratio=pvt.vaporized_water_gas_ratio,
            oil_formation_volume_factor=pvt.oil_formation_volume_factor,
            water_formation_volume_factor=pvt.water_formation_volume_factor,
            gas_formation_volume_factor=pvt.gas_formation_volume_factor,
        )

    switches = (state.tag != tag_before).sum()
    if x_before is not None:
        reusable = bool(in_band and switches == 0 and np.array_equal(x_before, state.x))
        state.last_update_reusable[0] = reusable
        if reusable and not curves_only:
            # Nothing the evaluation read has changed since, so the next assembly can use it, and
            # so can the next step if it starts here
            state.properties_current[0] = True
            np.copyto(state.evaluated_x, state.x)
            np.copyto(state.evaluated_tag, state.tag)
            state.evaluated[0] = True
    return UpdateResult(
        maximum_pressure_change=np.abs(applied[:, 0]).max(),
        maximum_saturation_change=saturation_change,
        switches=switches,
    )
