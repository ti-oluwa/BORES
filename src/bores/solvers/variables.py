"""
Packing the physical state of the active cells into the solver's unknowns and back.

The physical state (pressure, saturations, dissolved and vaporized ratios) stays full-grid, one
copy for the whole run. The solver's `x` has one row per active cell and one column per primary
variable (`PhaseSystem`), and `tag` says what its last column means in each row. `pack` reads the
state into `x`, and `unpack` writes a Newton iterate back into the state through `row_to_cell`.
Cells without a row are never touched.

Both kernels are parallel over rows. Each writes only its own row, and output arrays are bound to
locals first, because numba does not write back arrays held in tuples from a parallel loop.
"""

import numba

from bores.types import (
    Boolean,
    CellArray,
    FloatArray,
    IntArray,
    Integer,
    OneDimension,
    TwoDimensions,
)

__all__ = ["pack_variables", "unpack_variables"]

SATURATED = 0
UNDERSATURATED_OIL = 1
UNDERSATURATED_GAS = 2
UNDERSATURATED_WATER = 3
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
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    water_column: Integer,
    switch_column: Integer,
    out_x: FloatArray[TwoDimensions],
) -> None:
    """
    Reads each active cell's state into its row of `x`: the pressure in column 0, the water
    saturation in `water_column` if there is one, and in `switch_column` the quantity the row's tag
    says (`Sg`, `Rs`, `Rv` or `Rsw`).

    :param pressure: Shape `(n_cells,)` reference-phase pressure.
    :param water_saturation: Shape `(n_cells,)`.
    :param gas_saturation: Shape `(n_cells,)`.
    :param solution_gor: Shape `(n_cells,)`.
    :param vaporized_oil_ratio: Shape `(n_cells,)`.
    :param gas_solubility_in_water: Shape `(n_cells,)`.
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
            x[row, water_column] = water_saturation[cell]
        if switch_column >= 0:
            if tag[row] == UNDERSATURATED_OIL:
                x[row, switch_column] = solution_gor[cell]
            elif tag[row] == UNDERSATURATED_GAS:
                x[row, switch_column] = vaporized_oil_ratio[cell]
            elif tag[row] == UNDERSATURATED_WATER:
                x[row, switch_column] = gas_solubility_in_water[cell]
            else:
                x[row, switch_column] = gas_saturation[cell]


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def unpack_variables(
    *,
    x: FloatArray[TwoDimensions],
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    has_oil: Boolean,
    water_column: Integer,
    switch_column: Integer,
    out_pressure: CellArray,
    out_water_saturation: CellArray,
    out_oil_saturation: CellArray,
    out_gas_saturation: CellArray,
    out_solution_gor: CellArray,
    out_vaporized_oil_ratio: CellArray,
    out_gas_solubility_in_water: CellArray,
) -> None:
    """
    Writes each row of `x` back into the full-grid state of its cell.

    The saturations follow the tag. Under `SATURATED` the third unknown is `Sg`. Under
    `UNDERSATURATED_OIL` and `UNDERSATURATED_WATER` there is no free gas and the unknown is `Rs`
    or `Rsw`. Under `UNDERSATURATED_GAS` there is no mobile oil, `Sg = 1 - Sw` and the unknown is
    `Rv`. Oil takes what water and gas leave when the system has oil, and a system without oil
    has `Sw = 1 - Sg`. A ratio is written only where the tag makes it the unknown; elsewhere the
    PVT evaluation reports it. A system with one phase writes the pressure only.

    :param x: Shape `(n_rows, n_variables)`.
    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param row_to_cell: Shape `(n_rows,)` cell of each row.
    :param has_oil: Whether the system has an oil phase.
    :param water_column: Column of `Sw` in `x`, `-1` if it is not a variable.
    :param switch_column: Column of the third unknown in `x`, `-1` if there is none.
    :param out_pressure: Shape `(n_cells,)`, written at the cells that have a row.
    :param out_water_saturation: Shape `(n_cells,)`, written the same way.
    :param out_oil_saturation: Shape `(n_cells,)`, written where the system has oil.
    :param out_gas_saturation: Shape `(n_cells,)`, written where the system has gas.
    :param out_solution_gor: Shape `(n_cells,)`, written under `UNDERSATURATED_OIL`.
    :param out_vaporized_oil_ratio: Shape `(n_cells,)`, written under `UNDERSATURATED_GAS`.
    :param out_gas_solubility_in_water: Shape `(n_cells,)`, written under `UNDERSATURATED_WATER`.
    """
    pressure = out_pressure
    water = out_water_saturation
    oil = out_oil_saturation
    gas = out_gas_saturation
    solution_gor = out_solution_gor
    vaporized = out_vaporized_oil_ratio
    dissolved = out_gas_solubility_in_water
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
        if tag[row] == UNDERSATURATED_OIL:
            sg = 0.0
            solution_gor[cell] = unknown
        elif tag[row] == UNDERSATURATED_GAS:
            sg = 1.0 - sw
            vaporized[cell] = unknown
        elif tag[row] == UNDERSATURATED_WATER:
            sg = 0.0
            dissolved[cell] = unknown
        if not has_oil:
            sw = 1.0 - sg
        water[cell] = sw
        gas[cell] = sg
        if has_oil:
            oil[cell] = 1.0 - sw - sg
