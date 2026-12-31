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

import numba
import numpy as np
import numpy.typing as npt

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.properties import evaluate_properties, refresh_changed_rows
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.unknowns.ratio_limits import effective_curves
from bores.solvers.unknowns.variables import (
    apply_newton_update,
    apply_variable_switching,
    apply_water_vapor_switching,
    fill_ratio_scale,
)
from bores.solvers.workspace import SolverWorkspace
from bores.types import Boolean, Integer, Number

__all__ = ["UpdateResult", "update_variables"]


class UpdateResult(typing.NamedTuple):
    """What an update did."""

    maximum_pressure_change: Number
    """Largest pressure change applied to a row."""

    maximum_saturation_change: Number
    """Largest water or gas saturation change applied to a row (before switching)."""

    switches: Integer
    """Rows whose tag changed."""


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def measure_update(
    applied: npt.NDArray,
    tag_before: npt.NDArray,
    tag: npt.NDArray,
    water_column: Integer,
    switch_column: Integer,
    can_dry_with_oil: Boolean,
) -> tuple[Number, Number, Number, Boolean]:
    """
    The largest applied changes of an update. A change that is not a number is kept.

    :param applied: Shape `(n_rows, n_variables)`, the change of each unknown.
    :param tag_before: Shape `(n_rows,)`, the tags the update started from.
    :param tag: Shape `(n_rows,)`, the tags it was taken with, before any switching.
    :param water_column: The column of the water saturation, -1 for none.
    :param switch_column: The column of the switching unknown, -1 for none.
    :param can_dry_with_oil: Whether the water column of a dry row holds a ratio.
    :returns: The largest pressure change, the largest water saturation change (0 if there is
        none), the largest gas saturation change and whether any row has a gas saturation.
    """
    pressure_change = 0.0
    water_change = 0.0
    gas_change = 0.0
    has_gas = False
    for row in range(applied.shape[0]):
        value = abs(applied[row, 0])
        if value > pressure_change or value != value:
            pressure_change = value

        if water_column >= 0 and not (
            can_dry_with_oil
            and (
                tag_before[row] == VariableTag.DRY_SATURATED
                or tag_before[row] == VariableTag.DRY_UNDERSATURATED_GAS
            )
        ):
            value = abs(applied[row, water_column])
            if value > water_change or value != value:
                water_change = value

        if switch_column >= 0 and (
            tag[row] == VariableTag.SATURATED
            or (can_dry_with_oil and tag[row] == VariableTag.DRY_SATURATED)
        ):
            has_gas = True
            value = abs(applied[row, switch_column])
            if value > gas_change or value != value:
                gas_change = value
    return pressure_change, water_change, gas_change, has_gas


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def count_differences(first: npt.NDArray, second: npt.NDArray) -> Integer:
    """
    The positions at which two arrays of one dimension differ.

    :param first: An array.
    :param second: An array of the same length.
    :returns: The count.
    """
    count = 0
    for i in range(first.shape[0]):
        if first[i] != second[i]:
            count += 1
    return count


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def are_equal(first: npt.NDArray, second: npt.NDArray) -> Boolean:
    """
    Whether two arrays of two dimensions hold equal values, as `np.array_equal` does.

    :param first: An array.
    :param second: An array of the same shape.
    :returns: `False` also if a value is not a number.
    """
    for i in range(first.shape[0]):
        for j in range(first.shape[1]):
            if first[i, j] != second[i, j]:
                return False
    return True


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

    tag_before = state.previous_tag
    np.copyto(tag_before, state.tag)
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
        maximum_pressure_fall_relative=newton_options.maximum_pressure_fall_relative,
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
    pressure_change, water_change, gas_change, has_gas = measure_update(
        applied=applied,
        tag_before=tag_before,
        tag=state.tag,
        water_column=system.water_column,
        switch_column=system.switch_column,
        can_dry_with_oil=can_dry_with_oil,
    )
    saturation_change = water_change
    if has_gas:
        saturation_change = max(saturation_change, gas_change)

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
        if not curves_only:
            # What was evaluated, in case only some rows need it again after the switching
            np.copyto(state.evaluated_x, state.x)
            np.copyto(state.evaluated_tag, state.tag)
            reservoir = workspace.inputs.reservoir
            np.copyto(state.previous_saturations[0], reservoir.water_saturation)
            np.copyto(state.previous_saturations[1], reservoir.oil_saturation)
            np.copyto(state.previous_saturations[2], reservoir.gas_saturation)

        # The curves at the pressure the update has just set
        rs_curve, rv_curve = effective_curves(workspace=workspace)
        x_before = state.previous_x
        np.copyto(x_before, state.x)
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

    switches = count_differences(first=state.tag, second=tag_before)
    if x_before is not None:
        reusable = bool(in_band and switches == 0 and are_equal(first=x_before, second=state.x))
        state.last_update_reusable[0] = reusable
        if reusable and not curves_only:
            # Nothing the evaluation read has changed since, so the next assembly can use it, and
            # so can the next step if it starts here
            state.properties_current[0] = True
            np.copyto(state.evaluated_x, state.x)
            np.copyto(state.evaluated_tag, state.tag)
            state.evaluated[0] = True
        elif not curves_only and refresh_changed_rows(workspace=workspace):
            state.properties_current[0] = True
    return UpdateResult(
        maximum_pressure_change=pressure_change,
        maximum_saturation_change=saturation_change,
        switches=switches,
    )
