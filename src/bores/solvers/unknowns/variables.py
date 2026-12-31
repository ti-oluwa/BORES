"""
Packing the physical state of the active cells into the solver's unknowns and back.

The physical state (pressure, saturations, dissolved and vaporized ratios) stays full-grid, one
copy for the whole run. The solver's `x` has one row per active cell and one column per primary
variable (`PhaseSystem`), and `tag` says what its last column means in each row. `pack` reads the
state into `x`, and `unpack` writes a Newton iterate back into the state through `row_to_cell`.
Cells without a row are never touched.

Both kernels are parallel over rows. Each writes only its own row, and output arrays are bound to
locals first, because numba does not write back arrays held in tuples from a parallel loop.

References:
    Appleyard, J. R., Cheshire, I. M. and Pollard, R. K. (1981). Special techniques for fully-
        implicit simulators. Proceedings of the European Symposium on Enhanced Oil Recovery,
        Bournemouth, 395-408 (to verify pages).
    Coats, K. H. (1982). Reservoir simulation: state of the art. Journal of Petroleum Technology
        34(8), 1633-1642.

The saturation that would cross its critical value stops 1e-6 above it (the Appleyard rule, as the
code states); the rows that leave their regime take the part of the update that reaches the edge
and are then switched.
"""

import numba
import numpy as np

from bores.types import (
    Boolean,
    CellArray,
    FloatArray,
    IntArray,
    Integer,
    Number,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "apply_newton_update",
    "apply_variable_switching",
    "pack_variables",
    "unpack_variables",
]

SATURATED = 0
UNDERSATURATED_OIL = 1
UNDERSATURATED_GAS = 2
UNDERSATURATED_WATER = 3
DRY_GAS = 4
DRY_SATURATED = 5
DRY_UNDERSATURATED_GAS = 6
"""`VariableTag` values, as integers so that the kernels do not import an enum."""


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def pack_variables(
    *,
    pressure: CellArray,
    water_saturation: CellArray,
    gas_saturation: CellArray,
    solution_gor: CellArray,
    vaporized_oil_ratio: CellArray,
    gas_solubility_in_water: CellArray,
    vaporized_water_ratio: CellArray,
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    water_column: Integer,
    switch_column: Integer,
    out_x: FloatArray[TwoDimensions],
) -> None:
    """
    Reads each active cell's state into its row of `x`: the pressure in column 0, the water
    saturation in `water_column` if there is one (the vaporized water ratio under the tags of a
    gas with no liquid water beside oil), and in `switch_column` the quantity the row's tag says
    (`Sg`, `Rs`, `Rv`, `Rsw` or `Rvw`).

    :param pressure: Shape `(n_cells,)` reference-phase pressure.
    :param water_saturation: Shape `(n_cells,)`.
    :param gas_saturation: Shape `(n_cells,)`.
    :param solution_gor: Shape `(n_cells,)`.
    :param vaporized_oil_ratio: Shape `(n_cells,)`.
    :param gas_solubility_in_water: Shape `(n_cells,)`.
    :param vaporized_water_ratio: Shape `(n_cells,)`.
    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param row_to_cell: Shape `(n_rows,)` cell of each row.
    :param water_column: Column of `Sw` in `x`, `-1` if it is not a variable.
    :param switch_column: Column of the third unknown in `x`, `-1` if there is none.
    :param out_x: Shape `(n_rows, n_variables)`, written.
    """
    x = out_x
    for row in numba.prange(row_to_cell.shape[0]):
        cell = row_to_cell[row]
        x[row, 0] = pressure[cell]
        if water_column >= 0:
            if tag[row] == DRY_SATURATED or tag[row] == DRY_UNDERSATURATED_GAS:
                # No liquid water: the column holds the water the gas carries
                x[row, water_column] = vaporized_water_ratio[cell]
            else:
                x[row, water_column] = water_saturation[cell]

        if switch_column >= 0:
            if tag[row] == UNDERSATURATED_OIL:
                x[row, switch_column] = solution_gor[cell]
            elif tag[row] == UNDERSATURATED_GAS or tag[row] == DRY_UNDERSATURATED_GAS:
                x[row, switch_column] = vaporized_oil_ratio[cell]
            elif tag[row] == UNDERSATURATED_WATER:
                x[row, switch_column] = gas_solubility_in_water[cell]
            elif tag[row] == DRY_GAS:
                x[row, switch_column] = vaporized_water_ratio[cell]
            else:
                x[row, switch_column] = gas_saturation[cell]


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def unpack_variables(
    *,
    x: FloatArray[TwoDimensions],
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    has_oil: Boolean,
    vaporizes_water: Boolean,
    water_column: Integer,
    switch_column: Integer,
    out_pressure: CellArray,
    out_water_saturation: CellArray,
    out_oil_saturation: CellArray,
    out_gas_saturation: CellArray,
    out_solution_gor: CellArray,
    out_vaporized_oil_ratio: CellArray,
    out_gas_solubility_in_water: CellArray,
    out_vaporized_water_ratio: CellArray,
) -> None:
    """
    Writes each row of `x` back into the full-grid state of its cell.

    The saturations follow the tag. Under `SATURATED` the third unknown is `Sg`. Under
    `UNDERSATURATED_OIL` and `UNDERSATURATED_WATER` there is no free gas and the unknown is `Rs`
    or `Rsw`. Under `UNDERSATURATED_GAS` there is no mobile oil, `Sg = 1 - Sw` and the unknown is
    `Rv`. Under `DRY_GAS` the gas fills the pore space, `Sg = 1`, and the unknown is `Rvw`. Under
    `DRY_SATURATED` and `DRY_UNDERSATURATED_GAS` there is no liquid water, the column of `Sw` holds
    `Rvw`, and the unknown is `Sg` or `Rv` (with `Sg = 1`).

    Oil takes what water and gas leave when the system has oil, and a system without oil has
    `Sw = 1 - Sg`. A ratio is written only where the tag makes it the unknown; elsewhere the PVT
    evaluation reports it. The vaporized water ratio of a row that is not dry is written as `NaN`,
    which says that its gas is saturated with its vapor (in a system with oil only where the model
    vaporizes water). A system with one phase writes the pressure only.

    :param x: Shape `(n_rows, n_variables)`.
    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param row_to_cell: Shape `(n_rows,)` cell of each row.
    :param has_oil: Whether the system has an oil phase.
    :param vaporizes_water: Whether the gas of the system carries water as vapor.
    :param water_column: Column of `Sw` in `x`, `-1` if it is not a variable.
    :param switch_column: Column of the third unknown in `x`, `-1` if there is none.
    :param out_pressure: Shape `(n_cells,)`, written at the cells that have a row.
    :param out_water_saturation: Shape `(n_cells,)`, written the same way.
    :param out_oil_saturation: Shape `(n_cells,)`, written where the system has oil.
    :param out_gas_saturation: Shape `(n_cells,)`, written where the system has gas.
    :param out_solution_gor: Shape `(n_cells,)`, written under `UNDERSATURATED_OIL`.
    :param out_vaporized_oil_ratio: Shape `(n_cells,)`, written under `UNDERSATURATED_GAS`.
    :param out_gas_solubility_in_water: Shape `(n_cells,)`, written under `UNDERSATURATED_WATER`.
    :param out_vaporized_water_ratio: Shape `(n_cells,)`, written under the dry tags.
    """
    pressure = out_pressure
    water = out_water_saturation
    oil = out_oil_saturation
    gas = out_gas_saturation
    solution_gor = out_solution_gor
    vaporized = out_vaporized_oil_ratio
    dissolved = out_gas_solubility_in_water
    water_vapor = out_vaporized_water_ratio
    for row in numba.prange(row_to_cell.shape[0]):
        cell = row_to_cell[row]
        pressure[cell] = x[row, 0]
        sw = x[row, water_column] if water_column >= 0 else 0.0
        if switch_column < 0:
            if has_oil:
                water[cell] = sw
                oil[cell] = 1.0 - sw
            continue

        unknown = x[row, switch_column]
        sg = unknown
        if has_oil and vaporizes_water:
            if tag[row] == DRY_SATURATED or tag[row] == DRY_UNDERSATURATED_GAS:
                water_vapor[cell] = sw
                sw = 0.0
            else:
                water_vapor[cell] = np.nan

        if tag[row] == UNDERSATURATED_OIL:
            sg = 0.0
            solution_gor[cell] = unknown
        elif tag[row] == UNDERSATURATED_GAS:
            sg = 1.0 - sw
            vaporized[cell] = unknown
        elif tag[row] == DRY_UNDERSATURATED_GAS:
            sg = 1.0
            vaporized[cell] = unknown
        elif tag[row] == UNDERSATURATED_WATER:
            sg = 0.0
            dissolved[cell] = unknown
        elif tag[row] == DRY_GAS:
            sg = 1.0
            water_vapor[cell] = unknown

        if not has_oil and tag[row] != DRY_GAS:
            water_vapor[cell] = np.nan

        if not has_oil:
            sw = 1.0 - sg

        water[cell] = sw
        gas[cell] = sg
        if has_oil:
            oil[cell] = 1.0 - sw - sg


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def fill_ratio_scale(
    *,
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    oil_curve: FloatArray[OneDimension],
    gas_curve: FloatArray[OneDimension],
    water_curve: FloatArray[OneDimension],
    water_vapor_curve: FloatArray[OneDimension],
    out_scale: FloatArray[OneDimension],
) -> None:
    """
    Writes the saturated value of the ratio each undersaturated row holds, which scales how far
    that ratio may change in one iteration. A saturated row gets zero.

    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param row_to_cell: Shape `(n_rows,)` the cell of each row.
    :param oil_curve: Shape `(n_cells,)` saturated `Rs` of each cell.
    :param gas_curve: Shape `(n_cells,)` saturated `Rv` of each cell.
    :param water_curve: Shape `(n_cells,)` saturated `Rsw` of each cell.
    :param water_vapor_curve: Shape `(n_cells,)` saturated `Rvw` of each cell.
    :param out_scale: Shape `(n_rows,)`, written.
    """
    for row in numba.prange(tag.shape[0]):
        cell = row_to_cell[row]
        if tag[row] == UNDERSATURATED_OIL:
            out_scale[row] = oil_curve[cell]
        elif tag[row] == UNDERSATURATED_GAS:
            out_scale[row] = gas_curve[cell]
        elif tag[row] == UNDERSATURATED_WATER:
            out_scale[row] = water_curve[cell]
        elif tag[row] == DRY_GAS:
            out_scale[row] = water_vapor_curve[cell]
        else:
            out_scale[row] = 0.0


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def apply_newton_update(
    *,
    x: FloatArray[TwoDimensions],
    update: FloatArray[TwoDimensions],
    tag: IntArray[OneDimension],
    relaxation: Number,
    has_oil: Boolean,
    water_column: Integer,
    switch_column: Integer,
    maximum_pressure_change_relative: Number,
    maximum_saturation_change: Number,
    maximum_ratio_change_relative: Number,
    minimum_pressure: Number,
    ratio_scale: FloatArray[OneDimension],
    critical_water_saturation: FloatArray[OneDimension],
    critical_gas_saturation: FloatArray[OneDimension],
    switch_count: IntArray[OneDimension],
    maximum_switches: Integer,
    switch_tolerance: Number,
    can_leave_saturated: Boolean,
    can_go_dry: Boolean,
    out_applied: FloatArray[TwoDimensions],
) -> None:
    """
    Adds a relaxed and limited Newton update to `x`.

    Each limit scales or clips the update of its own variables and keeps its sign:

    - the pressure change is at most `maximum_pressure_change_relative` of the pressure, and the
      pressure stays above `minimum_pressure`;
    - the water and gas saturation changes of a row are scaled by one common factor so that the
      larger is at most `maximum_saturation_change`, which keeps their direction;
    - a ratio that is an unknown changes by at most `maximum_ratio_change_relative` of the larger of
      its value and `ratio_scale`, so that a ratio of zero can still grow;
    - a saturation that starts above its critical value and would cross it stops 1e-6 above it
      (the Appleyard rule), where the critical value is not `NaN`;
    - water saturation stays in `[0, 1]`;
    - a row whose regime variable would cross the edge of its regime (a free gas saturation below
      zero, or a dissolved ratio above its saturated value) takes only the part of its whole
      update that reaches the edge, plus a margin of two `switch_tolerance` so that the switch
      sees the crossing. Without this, the other unknowns of the row take the full step of a
      linearization that no longer holds once the regime has changed, and the pressure of a cell
      that is about to change regime swings by tens of bars. A row that has used its switches is
      not chopped. A row with free gas is chopped only when it can switch (`can_leave_saturated`):
      one that cannot has nowhere to go at the edge, and cutting its pressure change with the gas
      would freeze its pressure, so it takes the full pressure change and its gas stops at zero.
      A row with free gas and no oil that can go dry (`can_go_dry`) is chopped at the other edge
      too, at a gas saturation of one, and may pass it by the margin so that the switch sees it.

    A gas saturation that goes negative, or leaves no room for oil, is for
    `apply_variable_switching` to settle.

    :param x: Shape `(n_rows, n_variables)`, updated in place.
    :param update: Shape `(n_rows, n_variables)` the Newton step `dx`.
    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param relaxation: Factor multiplying the whole update, in `(0, 1]`.
    :param has_oil: Whether oil is a phase. Without it, the free gas fills the pore space the water
        does not, so its saturation cannot pass one.
    :param water_column: Column of `Sw`, -1 if there is none.
    :param switch_column: Column of the third unknown, -1 if there is none.
    :param maximum_pressure_change_relative: Largest pressure change as a fraction of pressure.
    :param maximum_saturation_change: Largest saturation change per iteration.
    :param maximum_ratio_change_relative: Largest ratio change as a fraction of its scale.
    :param minimum_pressure: Smallest pressure allowed.
    :param ratio_scale: Shape `(n_rows,)` the saturated value of the row's ratio, to scale its chop.
    :param critical_water_saturation: Shape `(n_rows,)` `NaN` where the rule is off.
    :param critical_gas_saturation: Shape `(n_rows,)` `NaN` where the rule is off.
    :param switch_count: Shape `(n_rows,)` switches each row has made this step.
    :param maximum_switches: Switches after which a row is no longer chopped at its regime edge.
    :param switch_tolerance: How far a row must pass the edge of its regime to switch.
    :param can_leave_saturated: Whether a row with free gas has a regime to switch to when its gas
        runs out (undersaturated oil, or undersaturated water without oil).
    :param can_go_dry: Whether a row with free gas and no oil has a regime to switch to when its
        gas takes the whole pore space (`DRY_GAS`).
    :param out_applied: Shape `(n_rows, n_variables)`, written with the change actually applied.
    """
    applied = out_applied
    appleyard_margin = 1e-6
    for row in numba.prange(x.shape[0]):
        row_tag = tag[row]
        has_gas_saturation = switch_column >= 0 and row_tag == SATURATED
        gas_ceiling = 1.0
        if can_go_dry and switch_count[row] < maximum_switches:
            gas_ceiling = 1.0 + 2.0 * switch_tolerance

        step = relaxation
        if switch_column >= 0 and switch_count[row] < maximum_switches:
            fraction = 1.0
            margin = 2.0 * switch_tolerance
            start = x[row, switch_column]
            raw = relaxation * update[row, switch_column]
            if has_gas_saturation:
                if can_leave_saturated and raw < 0.0 and start + raw < 0.0 and start > -margin:
                    fraction = (start + margin) / -raw
                elif can_go_dry and raw > 0.0 and start + raw > 1.0 and start < gas_ceiling:
                    fraction = (gas_ceiling - start) / raw
            elif row_tag != SATURATED:
                edge = ratio_scale[row] * (1.0 + margin)
                if raw > 0.0 and ratio_scale[row] > 0.0 and start + raw > edge > start:
                    fraction = (edge - start) / raw
            if 0.0 < fraction < 1.0:
                step = relaxation * fraction

        change_pressure = step * update[row, 0]
        limit = maximum_pressure_change_relative * x[row, 0]
        change_pressure = min(max(change_pressure, -limit), limit)
        change_pressure = max(change_pressure, minimum_pressure - x[row, 0])

        change_water = 0.0
        if water_column >= 0:
            change_water = step * update[row, water_column]

        change_gas = 0.0
        if has_gas_saturation:
            change_gas = step * update[row, switch_column]

        largest = max(abs(change_water), abs(change_gas))
        if largest > maximum_saturation_change:
            factor = maximum_saturation_change / largest
            change_water *= factor
            change_gas *= factor

        if water_column >= 0:
            critical = critical_water_saturation[row]
            start = x[row, water_column]
            if start > critical + appleyard_margin and start + change_water < critical:
                change_water = critical + appleyard_margin - start
            change_water = min(max(change_water, -start), 1.0 - start)

        if has_gas_saturation:
            critical = critical_gas_saturation[row]
            start = x[row, switch_column]
            if start > critical + appleyard_margin and start + change_gas < critical:
                change_gas = critical + appleyard_margin - start
            if not has_oil:
                change_gas = min(change_gas, gas_ceiling - start)

        change_ratio = 0.0
        if switch_column >= 0 and not has_gas_saturation:
            change_ratio = step * update[row, switch_column]
            limit = maximum_ratio_change_relative * max(
                abs(x[row, switch_column]), ratio_scale[row]
            )
            change_ratio = min(max(change_ratio, -limit), limit)

        applied[row, 0] = change_pressure
        if water_column >= 0:
            applied[row, water_column] = change_water
        if switch_column >= 0:
            applied[row, switch_column] = change_gas if has_gas_saturation else change_ratio

        for column in range(x.shape[1]):
            x[row, column] += applied[row, column]


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def apply_variable_switching(
    *,
    x: FloatArray[TwoDimensions],
    tag: IntArray[OneDimension],
    switch_count: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    has_oil: Boolean,
    water_column: Integer,
    switch_column: Integer,
    allow_undersaturated_oil: Boolean,
    allow_undersaturated_gas: Boolean,
    allow_undersaturated_water: Boolean,
    allow_dry_gas: Boolean,
    switch_tolerance: Number,
    maximum_switches: Integer,
    oil_presence_saturation: Number,
    stb_to_volume_factor: Number,
    surface_densities: FloatArray[TwoDimensions],
    saturated_solution_gas_oil_ratio: CellArray,
    saturated_vaporized_oil_gas_ratio: CellArray,
    saturated_gas_solubility_in_water: CellArray,
    saturated_vaporized_water_gas_ratio: CellArray,
    oil_formation_volume_factor: CellArray,
    water_formation_volume_factor: CellArray,
    gas_formation_volume_factor: CellArray,
) -> None:
    """
    Changes the tag of each row whose state has left its regime, and sets the new unknown.

    The cache arrays are the saturation curves and volume factors at the pressure of `x`. Leaving
    a regime needs a violation by `switch_tolerance`, and the new unknown is set strictly inside
    the new regime, so that one iterate cannot send a row back and forth across one threshold.
    Gas that appears from solution (and oil that drops out of vapour) keeps its mass, to the extent
    that the volume factor of the new state is that of the old: the excess dissolved gas
    `(R - R_sat)` becomes the free gas saturation that holds the same mass. A row
    that has switched `maximum_switches` times is locked: it is clamped but no longer switched.

    - `SATURATED`, `Sg < -eps`: to `UNDERSATURATED_OIL` at `Rs_sat` when there is oil to dissolve
      into, else `Sg = 0`. In a gas-water system to `UNDERSATURATED_WATER` at `Rsw_sat`.
    - `SATURATED`, `So < -eps` with vaporizing oil and gas present: to `UNDERSATURATED_GAS` at `Rv_sat`.
    - `UNDERSATURATED_OIL`, `Rs > Rs_sat (1 + eps)`: to `SATURATED`, `Sg = (Rs - Rs_sat) So Bg / (f Bo)`.
    - `UNDERSATURATED_GAS`, `Rv > Rv_sat (1 + eps)`: to `SATURATED`, with the oil
      `So = (Rv - Rv_sat) f Sg Bo / Bg` that dropped out.
    - `UNDERSATURATED_WATER`, `Rsw > Rsw_sat (1 + eps)`: to `SATURATED`, `Sg = (Rsw - Rsw_sat) Bg / (f Bw)`.
    - `SATURATED` without oil, `Sg > 1 + eps`: to `DRY_GAS` at the `Rvw` that holds the water the
      row held, `Sw = 1 - Sg` being negative.
    - `DRY_GAS`, `Rvw > Rvw_sat (1 + eps)`: to `SATURATED`, with the water `Sw` that condensed, found
      from the water the row holds.
    - A negative ratio is set to zero.

    The water a row holds, per unit of pore volume and of water density, is
    `Sw / Bw + f Rvw Sg / Bg`, where `Bg` of a gas with `Rvw` is the saturated one scaled by the
    volume the vapor takes, `(1 + k Rvw) / (1 + k Rvw_sat)`, with `k = f rho_w / rho_g`. A switch
    between the two regimes keeps it exactly.

    :param x: Shape `(n_rows, n_variables)`, updated in place.
    :param tag: Shape `(n_rows,)` `VariableTag`, updated in place.
    :param switch_count: Shape `(n_rows,)` int8, incremented per switch.
    :param row_to_cell: Shape `(n_rows,)` cell of each row.
    :param has_oil: Whether the system has an oil phase.
    :param water_column: Column of `Sw`, -1 if there is none.
    :param switch_column: Column of the third unknown, -1 if there is none.
    :param allow_undersaturated_oil: Whether `UNDERSATURATED_OIL` exists in this system.
    :param allow_undersaturated_gas: Whether `UNDERSATURATED_GAS` exists.
    :param allow_undersaturated_water: Whether `UNDERSATURATED_WATER` exists.
    :param allow_dry_gas: Whether `DRY_GAS` exists.
    :param switch_tolerance: `eps`.
    :param maximum_switches: The lock.
    :param oil_presence_saturation: Smallest oil saturation that counts as oil being present.
    :param stb_to_volume_factor: `f`.
    :param surface_densities: Shape `(n_rows, 3)` stock-tank densities, oil, water, gas.
    :param saturated_solution_gas_oil_ratio: Shape `(n_cells,)` `Rs_sat(p)`.
    :param saturated_vaporized_oil_gas_ratio: Shape `(n_cells,)` `Rv_sat(p)`.
    :param saturated_gas_solubility_in_water: Shape `(n_cells,)` `Rsw_sat(p)`.
    :param saturated_vaporized_water_gas_ratio: Shape `(n_cells,)` `Rvw_sat(p)`.
    :param oil_formation_volume_factor: Shape `(n_cells,)` `Bo`.
    :param water_formation_volume_factor: Shape `(n_cells,)` `Bw`.
    :param gas_formation_volume_factor: Shape `(n_cells,)` `Bg`.
    """
    if switch_column < 0:
        return

    tags = tag
    counts = switch_count
    for row in numba.prange(x.shape[0]):
        cell = row_to_cell[row]
        row_tag = tags[row]
        unknown = x[row, switch_column]
        unlocked = counts[row] < maximum_switches
        water = x[row, water_column] if water_column >= 0 else 0.0

        if row_tag == SATURATED:
            if unknown < -switch_tolerance:
                oil = 1.0 - water
                if (
                    has_oil
                    and allow_undersaturated_oil
                    and unlocked
                    and oil > oil_presence_saturation
                ):
                    tags[row] = UNDERSATURATED_OIL
                    x[row, switch_column] = saturated_solution_gas_oil_ratio[cell]
                    counts[row] += 1
                elif (not has_oil) and allow_undersaturated_water and unlocked:
                    tags[row] = UNDERSATURATED_WATER
                    x[row, switch_column] = saturated_gas_solubility_in_water[cell]
                    counts[row] += 1
                else:
                    x[row, switch_column] = 0.0
            elif (not has_oil) and unknown > 1.0 + switch_tolerance:
                if allow_dry_gas and unlocked:
                    ratio_sat = saturated_vaporized_water_gas_ratio[cell]
                    wetness = (
                        stb_to_volume_factor
                        * surface_densities[row, 1]
                        / surface_densities[row, 2]
                    )
                    bg = gas_formation_volume_factor[cell]
                    held_water = (1.0 - unknown) / water_formation_volume_factor[
                        cell
                    ] + stb_to_volume_factor * ratio_sat * unknown / bg
                    scaled = held_water * bg / (1.0 + wetness * ratio_sat)
                    room = stb_to_volume_factor - scaled * wetness
                    ratio = scaled / room if room > 0.0 else ratio_sat
                    tags[row] = DRY_GAS
                    x[row, switch_column] = min(max(ratio, 0.0), ratio_sat)
                    counts[row] += 1
                else:
                    x[row, switch_column] = 1.0
            elif has_oil and 1.0 - water - unknown < -switch_tolerance:
                if allow_undersaturated_gas and unlocked and unknown > oil_presence_saturation:
                    tags[row] = UNDERSATURATED_GAS
                    x[row, switch_column] = saturated_vaporized_oil_gas_ratio[cell]
                    counts[row] += 1
                else:
                    x[row, switch_column] = 1.0 - water
        elif row_tag == UNDERSATURATED_OIL:
            curve = saturated_solution_gas_oil_ratio[cell]
            if 1.0 - water < oil_presence_saturation:
                # No oil is left to hold the gas, so its row would be singular in `Rs`.
                tags[row] = SATURATED
                x[row, switch_column] = 0.0
                counts[row] += 1
            elif unknown > curve * (1.0 + switch_tolerance):
                if unlocked:
                    oil = 1.0 - water
                    gas = (
                        (unknown - curve)
                        * oil
                        * gas_formation_volume_factor[cell]
                        / (stb_to_volume_factor * oil_formation_volume_factor[cell])
                    )
                    tags[row] = SATURATED
                    x[row, switch_column] = min(max(gas, 0.0), oil)
                    counts[row] += 1
                else:
                    x[row, switch_column] = curve
            elif unknown < 0.0:
                x[row, switch_column] = 0.0
        elif row_tag == UNDERSATURATED_GAS:
            curve = saturated_vaporized_oil_gas_ratio[cell]
            if 1.0 - water < oil_presence_saturation:
                # No gas is left to hold the oil, so its row would be singular in `Rv`.
                tags[row] = SATURATED
                x[row, switch_column] = 1.0 - water
                counts[row] += 1
            elif unknown > curve * (1.0 + switch_tolerance):
                if unlocked:
                    gas = 1.0 - water
                    oil = (
                        (unknown - curve)
                        * stb_to_volume_factor
                        * gas
                        * oil_formation_volume_factor[cell]
                        / gas_formation_volume_factor[cell]
                    )
                    tags[row] = SATURATED
                    x[row, switch_column] = gas - min(max(oil, 0.0), gas)
                    counts[row] += 1
                else:
                    x[row, switch_column] = curve
            elif unknown < 0.0:
                x[row, switch_column] = 0.0
        elif row_tag == UNDERSATURATED_WATER:
            curve = saturated_gas_solubility_in_water[cell]
            if unknown > curve * (1.0 + switch_tolerance):
                if unlocked:
                    gas = (
                        (unknown - curve)
                        * gas_formation_volume_factor[cell]
                        / (stb_to_volume_factor * water_formation_volume_factor[cell])
                    )
                    tags[row] = SATURATED
                    x[row, switch_column] = min(max(gas, 0.0), 1.0)
                    counts[row] += 1
                else:
                    x[row, switch_column] = curve
            elif unknown < 0.0:
                x[row, switch_column] = 0.0
        elif row_tag == DRY_GAS:
            curve = saturated_vaporized_water_gas_ratio[cell]
            if unknown > curve * (1.0 + switch_tolerance):
                if unlocked:
                    wetness = (
                        stb_to_volume_factor
                        * surface_densities[row, 1]
                        / surface_densities[row, 2]
                    )
                    bg = gas_formation_volume_factor[cell]
                    saturated_vapor = stb_to_volume_factor * curve / bg
                    held_water = (
                        stb_to_volume_factor
                        * unknown
                        * (1.0 + wetness * curve)
                        / (bg * (1.0 + wetness * unknown))
                    )
                    condensed = (held_water - saturated_vapor) / (
                        1.0 / water_formation_volume_factor[cell] - saturated_vapor
                    )
                    tags[row] = SATURATED
                    x[row, switch_column] = 1.0 - min(max(condensed, 0.0), 1.0)
                    counts[row] += 1
                else:
                    x[row, switch_column] = curve
            elif unknown < 0.0:
                x[row, switch_column] = 0.0
