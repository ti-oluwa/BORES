"""
One Newton update of the unknowns: relax, limit, then switch the rows that left their regime.
"""

import typing

import numpy as np

from bores.constants import c
from bores.simulation.options import NewtonOptions
from bores.solvers.formulation import VariableTag
from bores.solvers.properties import evaluate_properties
from bores.solvers.ratio_limits import effective_curves
from bores.solvers.variables import apply_newton_update, apply_variable_switching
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

    state.ratio_scale[:] = 0.0
    rs_curve, rv_curve = effective_curves(workspace=workspace)
    for tag, curve in (
        (VariableTag.UNDERSATURATED_OIL, rs_curve),
        (VariableTag.UNDERSATURATED_GAS, rv_curve),
        (VariableTag.UNDERSATURATED_WATER, pvt.water_gas_solubility_ratio),
    ):
        if tag in system.allowed_tags:
            rows = state.tag == tag
            state.ratio_scale[rows] = curve[row_to_cell[rows]]

    tag_before = state.tag.copy()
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
        minimum_pressure=c.MINIMUM_VALID_PRESSURE,
        ratio_scale=state.ratio_scale,
        critical_water_saturation=workspace.static.critical_water_saturation,
        critical_gas_saturation=workspace.static.critical_gas_saturation,
        switch_count=state.switch_count,
        maximum_switches=newton_options.maximum_switches_per_step,
        switch_tolerance=newton_options.switch_tolerance,
        out_applied=state.applied_update,
    )
    applied = state.applied_update
    saturation_change = 0.0
    if system.water_column >= 0:
        saturation_change = np.abs(applied[:, system.water_column]).max()
    if system.switch_column >= 0:
        gas_rows = state.tag == VariableTag.SATURATED
        if gas_rows.any():
            saturation_change = max(
                saturation_change, np.abs(applied[gas_rows, system.switch_column]).max()
            )

    if system.switch_column >= 0:
        evaluate_properties(workspace=workspace, clip_saturations=True, curves_only=True)
        # The curves at the pressure the update has just set
        rs_curve, rv_curve = effective_curves(workspace=workspace)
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
            switch_tolerance=newton_options.switch_tolerance,
            maximum_switches=newton_options.maximum_switches_per_step,
            oil_presence_saturation=workspace.static.oil_presence_saturation,
            stb_to_volume_factor=workspace.static.stb_to_volume_factor,
            saturated_solution_gas_oil_ratio=rs_curve,
            saturated_vaporized_oil_gas_ratio=rv_curve,
            saturated_gas_solubility_in_water=pvt.water_gas_solubility_ratio,
            oil_formation_volume_factor=pvt.oil_formation_volume_factor,
            water_formation_volume_factor=pvt.water_formation_volume_factor,
            gas_formation_volume_factor=pvt.gas_formation_volume_factor,
        )
    return UpdateResult(
        maximum_pressure_change=np.abs(applied[:, 0]).max(),
        maximum_saturation_change=saturation_change,
        switches=(state.tag != tag_before).sum(),
    )
