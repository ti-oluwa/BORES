"""
Cell properties of the implicit solver and their derivatives with respect to the unknowns.

`evaluate_properties` refreshes everything a residual needs for the current iterate `x`:
it unpacks `x` into the full-grid state, refreshes the saturation function and PVT caches with the
regime each row's tag imposes, the pore volumes, and then `build_cell_properties` turns the cache
values (which are derivatives with respect to pressure and saturations) into derivatives with
respect to the unknowns by the chain rule.

**Chain rule.** Every derived quantity depends on the unknowns through the saturations, the
phase pressures and the ratio `R` (`Rs`, `Rv` or `Rsw`) that is the switching variable of the
row:

- `dS/dx` is fixed by the row's tag and phase system (see `formulation.py`).
- A phase pressure is the reference pressure plus or minus capillary pressures, so
  `dp_a/dx = e_0 -/+ dPc/dS . dS/dx`.
- A PVT quantity `q` at the phase pressure has `dq/dx = dq/dp . dp_a/dx`, plus `dq/dR` along the
  switching column when the tag makes `R` an unknown. When the phase is saturated the cache's
  `dq/dp` is already the total derivative along the saturation curve, and `dq/dR` is not used.

**Partial densities.** `xi_ca` is the mass of component `c` per reservoir volume of phase `a`:
`rho_c,sc / B` for a phase's own component, `R rho_g,sc / (f B)` for gas dissolved in oil or
water, and `R rho_o,sc f / B` for oil vaporized in gas, with `f` the stock-tank volume factor
that reconciles gas-oil ratio units (`Rvw rho_w,sc f / B` for water vaporized in gas). They sum to
the phase density the PVT cache reports.

**Dry rows.** In a row with no liquid water whose gas holds less water than it could, the column of
`Rvw` is the unknown: that of `Sw` beside oil (`DRY_SATURATED`, `DRY_UNDERSATURATED_GAS`), where the
water saturation is zero with no derivative, and the switching column of a gas and water model
(`DRY_GAS`). The gas properties take their derivative with respect to `Rvw` from the PVT cache in
that column. A gas with no `PVTGW` rows in its tables (CO2 storage) takes its volume from the vapor
it holds instead.
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.blackoil.caches.pvt import PVTCache, compute_pvt_cache
from bores.blackoil.caches.satfunc import SatFuncCache, compute_satfunc_cache
from bores.reservoir.regions import RegionGroups
from bores.solvers.unknowns.formulation import PhaseSystem, VariableTag, regime_flags_from_tag
from bores.solvers.unknowns.variables import unpack_variables
from bores.solvers.workspace import PACKED_WIDTH, CellProperties, SolverWorkspace
from bores.types import (
    Boolean,
    BooleanArray,
    CellArray,
    FloatArray,
    IntArray,
    Integer,
    Number,
    OneDimension,
    TwoDimensions,
)

__all__ = ["build_cell_properties", "evaluate_properties"]

UNDERSATURATED_OIL = 1
UNDERSATURATED_GAS = 2
UNDERSATURATED_WATER = 3
DRY_GAS = 4
DRY_SATURATED = 5
DRY_UNDERSATURATED_GAS = 6
"""`VariableTag` values, as integers so the kernel does not import an enum."""

OIL, WATER, GAS = 0, 1, 2
VAPOR_WATER = 3
"""Column of `ratios` that holds `Rvw`, the water the gas carries; column 2 is `Rv`."""


ROWS_PER_CHUNK = 128
"""Rows a thread of `build_cell_properties` takes at a time, which share its scratch arrays."""

NO_PACKED_ROWS = np.zeros((0, PACKED_WIDTH), dtype=np.float64)
"""The packed rows of a model that has none."""

NO_PACK_PLACES = np.zeros(0, dtype=np.int64)

ROUNDOFF_SATURATION = 1e-6
"""How far outside `[0, 1]` a saturation may be and still count as round-off."""


def evaluate_properties(
    *,
    workspace: SolverWorkspace,
    clip_saturations: Boolean = False,
    curves_only: Boolean = False,
    rows: IntArray[OneDimension] | None = None,
) -> Boolean:
    """
    Refreshes the caches and every `CellProperties` array for the iterate `workspace.state.x`.

    :param workspace: The solver workspace. Its full-grid state, caches and properties are
        overwritten in place. The hysteresis history is only read.
    :param clip_saturations: Clip the full-grid saturations to `[0, 1]` after unpacking. For an
        iterate that has not been switched yet, whose saturations may lie outside, when only
        the saturation curves and volume factors at its pressure are wanted.
    :returns: Whether every saturation was within round-off of `[0, 1]` before any clipping.
    :param curves_only: Refresh only the PVT cache (the saturated ratio curves and volume factors
        at the iterate's pressure, which is what the variable switching reads, and nothing else of it). The saturation
        functions keep what the last full evaluation left, which only enter the PVT through
        capillary pressure.
    :param rows: The only rows to evaluate again, for a caller that has unpacked the iterate and
        knows the others still hold what a full evaluation would make of them
        (`refresh_changed_rows`). The saturation functions are still evaluated at every cell.
    """
    inputs = workspace.inputs
    state = inputs.reservoir
    system = workspace.phase_system
    topology = workspace.topology
    row_to_cell = topology.active.row_to_cell

    if not curves_only and not clip_saturations and workspace.state.properties_current[0]:
        # The variable update evaluated this iterate and switched nothing
        workspace.state.properties_current[0] = False
        return True

    workspace.state.evaluated[0] = False
    in_band = True
    if rows is None:
        unpack_iterate(workspace=workspace)
        for saturation in (state.water_saturation, state.oil_saturation, state.gas_saturation):
            within = bound_saturations(saturation=saturation, clip=clip_saturations)
            in_band = in_band and within

    oil_is_saturated, gas_is_saturated, water_is_saturated = workspace.regime_buffers
    regime_flags_from_tag(
        tag=workspace.state.tag,
        row_to_cell=row_to_cell,
        out_oil_is_saturated=oil_is_saturated,
        out_gas_is_saturated=gas_is_saturated,
        out_water_is_saturated=water_is_saturated,
    )

    hysteresis = inputs.hysteresis
    satfunc = (
        workspace.satfunc_cache
        if curves_only
        else compute_satfunc_cache(
            water_saturation=state.water_saturation,
            oil_saturation=state.oil_saturation,
            gas_saturation=state.gas_saturation,
            saturation_region=inputs.saturation_region,
            satfunc=inputs.fluid.satfunc,
            max_water_saturation=hysteresis.max_water_saturation if hysteresis else None,
            max_gas_saturation=hysteresis.max_gas_saturation if hysteresis else None,
            min_water_saturation=hysteresis.min_water_saturation if hysteresis else None,
            min_gas_saturation=hysteresis.min_gas_saturation if hysteresis else None,
            water_imbibition_flag=hysteresis.water_imbibition_flag if hysteresis else None,
            gas_imbibition_flag=hysteresis.gas_imbibition_flag if hysteresis else None,
            water_reversal_saturation=hysteresis.water_reversal_saturation if hysteresis else None,
            gas_reversal_saturation=hysteresis.gas_reversal_saturation if hysteresis else None,
            region_groups=inputs.region_groups,
            endpoints=inputs.endpoints,
            leverett_rock=inputs.leverett_rock,
            capillary_effects_enabled=inputs.capillary_effects_enabled,
            out=workspace.satfunc_cache,
            dtype=np.float64,
        )
    )
    pvt_arguments = dict(
        pressure=state.pressure,
        temperature=inputs.temperature,
        solution_gas_oil_ratio=state.solution_gor,
        pvt_region=inputs.pvt_region,
        pvt=inputs.fluid.pvt,
        salinity=inputs.salinity,
        out=workspace.pvt_cache,
        dtype=np.float64,
        vaporized_oil_ratio=state.vaporized_oil_gas_ratio,
        freeze_saturation_pressure=inputs.freeze_saturation_pressure,
        frozen_bubble_point_pressure=inputs.frozen_bubble_point_pressure,
        frozen_dew_point_pressure=inputs.frozen_dew_point_pressure,
        gas_solubility_in_water=state.gas_solubility_in_water,
        reference_phase=inputs.reference_phase,
        oil_water_capillary_pressure=satfunc.oil_water_capillary_pressure,
        gas_oil_capillary_pressure=satfunc.gas_oil_capillary_pressure,
        gas_water_capillary_pressure=satfunc.gas_water_capillary_pressure,
        capillary_effects_enabled=inputs.capillary_effects_enabled,
        oil_is_saturated=oil_is_saturated,
        gas_is_saturated=gas_is_saturated,
        water_is_saturated=water_is_saturated,
        pvt_region_groups=inputs.pvt_region_groups,
        vaporized_water_ratio=state.vaporized_water_gas_ratio,
        switching_only=curves_only,
        # A full evaluation writes every field it ever writes, over every cell, so the NaN fill
        # is for the curves-only pass, which leaves most of them unwritten
        reset_cache=curves_only,
    )
    pvt_arguments["solution_gor_ceiling"], pvt_arguments["vaporized_oil_ratio_ceiling"] = (
        scatter_ratio_ceilings(workspace=workspace)
    )
    if rows is not None:
        pvt_arguments["pvt_region_groups"] = group_by_pvt_region(
            cells=row_to_cell[rows],  # type: ignore[arg-type]
            pvt_region=inputs.pvt_region,
        )

    pvt = compute_pvt_cache(**pvt_arguments)  # type: ignore[arg-type]
    if curves_only:
        return in_band

    inputs.reservoir_model.compute_pore_volumes_and_derivative(
        pressure=state.pressure,
        reference_pore_volumes=inputs.reference_pore_volumes,
        out=inputs.pore_volumes,
        out_derivative=inputs.pore_volume_derivatives,
    )
    refresh_transmissibility_multipliers(workspace=workspace)
    build_cell_properties(
        x=workspace.state.x,
        tag=workspace.state.tag,
        row_to_cell=row_to_cell,
        pairs=system.pairs,
        has_oil=system.component_row[OIL] >= 0,
        has_water=system.component_row[WATER] >= 0,
        has_gas=system.component_row[GAS] >= 0,
        component_row=system.component_row,
        water_column=system.water_column,
        switch_column=system.switch_column,
        capillary_effects_enabled=inputs.capillary_effects_enabled,
        stb_to_volume_factor=workspace.static.stb_to_volume_factor,
        presence_saturation=workspace.static.oil_presence_saturation,
        surface_densities=workspace.static.surface_densities,
        pore_volumes=inputs.pore_volumes,
        pore_volume_derivatives=inputs.pore_volume_derivatives,
        satfunc=satfunc,
        pvt=pvt,
        detailed=mark_detailed_rows(workspace=workspace),
        packed=NO_PACKED_ROWS if workspace.packed_rows is None else workspace.packed_rows.values,
        pack_places=(
            NO_PACK_PLACES if workspace.packed_rows is None else workspace.packed_rows.places
        ),
        rows=workspace.state.all_rows if rows is None else rows,
        out=workspace.properties,
    )
    if not clip_saturations:
        np.copyto(workspace.state.evaluated_x, workspace.state.x)
        np.copyto(workspace.state.evaluated_tag, workspace.state.tag)
        workspace.state.evaluated[0] = True
    return in_band


def unpack_iterate(*, workspace: SolverWorkspace) -> None:
    """
    Writes the iterate `workspace.state.x` into the full-grid state, before any clipping.

    :param workspace: The solver workspace.
    """
    state = workspace.inputs.reservoir
    system = workspace.phase_system
    unpack_variables(
        x=workspace.state.x,
        tag=workspace.state.tag,
        row_to_cell=workspace.topology.active.row_to_cell,
        has_oil=system.component_row[OIL] >= 0,
        vaporizes_water=has_water_vapor_pair(system=system),
        water_column=system.water_column,
        switch_column=system.switch_column,
        out_pressure=state.pressure,
        out_water_saturation=state.water_saturation,
        out_oil_saturation=state.oil_saturation,
        out_gas_saturation=state.gas_saturation,
        out_solution_gor=state.solution_gor,
        out_vaporized_oil_ratio=state.vaporized_oil_gas_ratio,
        out_gas_solubility_in_water=state.gas_solubility_in_water,
        out_vaporized_water_ratio=state.vaporized_water_gas_ratio,
    )


def group_by_pvt_region(
    *, cells: IntArray[OneDimension], pvt_region: IntArray[OneDimension]
) -> RegionGroups:
    """
    Groups some cells by their PVT region.

    :param cells: The cells, ascending.
    :param pvt_region: The PVT region of every cell.
    :returns: The groups.
    """
    regions = pvt_region[cells]
    numbers = (regions[0],) if (regions == regions[0]).all() else tuple(np.unique(regions))
    return RegionGroups(
        saturation_regions=tuple(int(number) for number in numbers),
        imbibition_regions=(0,) * len(numbers),
        cell_indices=(cells,)  # type: ignore[arg-type]
        if len(numbers) == 1
        else tuple(cells[regions == number] for number in numbers),
    )


def refresh_changed_rows(*, workspace: SolverWorkspace) -> Boolean:
    """
    Makes the properties those of the iterate after an update evaluated it (with its saturations
    clipped) and then switched some rows, evaluating again only the rows that another full
    evaluation would leave different: the rows switched, and those of the cells whose clipped
    saturations are not the ones the iterate has.

    The caller has put the unknowns and tags it evaluated in `state.evaluated_x` and
    `state.evaluated_tag`, and the saturations in `state.previous_saturations`.

    :param workspace: The solver workspace.
    :returns: Whether the properties are now those of the iterate. `False` if a saturation is
        beyond round-off of `[0, 1]`, which is left for the assembly to refuse.
    """
    state = workspace.inputs.reservoir
    unpack_iterate(workspace=workspace)
    in_band = True
    for saturation in (state.water_saturation, state.oil_saturation, state.gas_saturation):
        within = bound_saturations(saturation=saturation, clip=False)
        in_band = in_band and within

    if not in_band:
        return False

    count = find_changed_rows(
        x=workspace.state.x,
        tag=workspace.state.tag,
        evaluated_x=workspace.state.evaluated_x,
        evaluated_tag=workspace.state.evaluated_tag,
        row_to_cell=workspace.topology.active.row_to_cell,
        water_saturation=state.water_saturation,
        oil_saturation=state.oil_saturation,
        gas_saturation=state.gas_saturation,
        evaluated_saturations=workspace.state.previous_saturations,
        out=workspace.state.changed_rows,
    )
    if count > 0:
        evaluate_properties(workspace=workspace, rows=workspace.state.changed_rows[:count])  # type: ignore[arg-type]
    else:
        np.copyto(workspace.state.evaluated_x, workspace.state.x)
        np.copyto(workspace.state.evaluated_tag, workspace.state.tag)
        workspace.state.evaluated[0] = True
    return True


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def find_changed_rows(
    x: npt.NDArray,
    tag: npt.NDArray,
    evaluated_x: npt.NDArray,
    evaluated_tag: npt.NDArray,
    row_to_cell: npt.NDArray,
    water_saturation: npt.NDArray,
    oil_saturation: npt.NDArray,
    gas_saturation: npt.NDArray,
    evaluated_saturations: npt.NDArray,
    out: npt.NDArray,
) -> Integer:
    """
    Finds the rows whose unknowns, tag or cell saturations are not the ones that were evaluated.

    :param x: The unknowns.
    :param tag: The tags.
    :param evaluated_x: The unknowns evaluated.
    :param evaluated_tag: The tags evaluated.
    :param row_to_cell: The cell of each row.
    :param water_saturation: The water saturation of each cell now.
    :param oil_saturation: The oil saturation of each cell now.
    :param gas_saturation: The gas saturation of each cell now.
    :param evaluated_saturations: Shape `(3, n_cells)`, water, oil and gas, as evaluated.
    :param out: The rows found, ascending, written from the front.
    :returns: How many.
    """
    count = 0
    for row in range(tag.shape[0]):
        cell = row_to_cell[row]
        changed = (
            tag[row] != evaluated_tag[row]
            or water_saturation[cell] != evaluated_saturations[0, cell]
            or oil_saturation[cell] != evaluated_saturations[1, cell]
            or gas_saturation[cell] != evaluated_saturations[2, cell]
        )
        for column in range(x.shape[1]):
            changed = changed or x[row, column] != evaluated_x[row, column]

        if changed:
            out[count] = row
            count += 1
    return count


def has_water_vapor_pair(*, system: PhaseSystem) -> Boolean:
    """
    Whether the gas of the system carries water as vapor.

    :param system: The phase system.
    :returns: Whether it balances the water in the gas phase.
    """
    for component, phase in system.pairs:
        if component == WATER and phase == GAS:
            return True
    return False


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def bound_saturations(saturation: npt.NDArray, clip: Boolean) -> Boolean:
    """
    Brings saturations into `[0, 1]`. A saturation a round-off outside it (the oil of a cell with
    none left, found as `1 - Sw - Sg`) is brought in. One further out is left, for the saturation
    curves to refuse, unless `clip` is set.

    :param saturation: Shape `(n_cells,)`, clipped in place.
    :param clip: Whether to clip whatever the values are.
    :returns: Whether every value was within round-off of `[0, 1]`.
    """
    within = True
    for i in range(saturation.shape[0]):
        value = saturation[i]
        if not (value >= -ROUNDOFF_SATURATION and value <= 1.0 + ROUNDOFF_SATURATION):
            within = False
            break

    if clip or within:
        for i in range(saturation.shape[0]):
            value = saturation[i]
            # As `np.clip` does: a value that is not a number stays, and a negative zero is zero
            if value == value:
                if not value > 0.0:
                    value = 0.0
                if not value < 1.0:
                    value = 1.0
                saturation[i] = value
    return within


def mark_detailed_rows(*, workspace: SolverWorkspace) -> BooleanArray[OneDimension]:
    """
    Marks the rows whose intermediate properties are stored: the rows of the wells' connections
    and of the boundary faces, which are the only rows those properties are read for.

    :param workspace: The solver workspace.
    :returns: Shape `(n_rows,)`, the workspace's own array refilled, or all `True` when the
        workspace keeps none.
    """
    detailed = workspace.detailed_rows
    if detailed is None:
        return np.ones(workspace.topology.active.n_rows, dtype=np.bool_)  # type: ignore[return-value]

    cells = None
    if workspace.wells is not None:
        cells = workspace.wells.compiled.perforations.cell_indices

    mark_rows(
        boundary_rows=workspace.topology.boundary_faces.row,
        well_cells=cells,
        cell_to_row=workspace.topology.active.cell_to_row,
        out=detailed,
    )
    return detailed


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def mark_rows(
    boundary_rows: npt.NDArray,
    well_cells: npt.NDArray | None,
    cell_to_row: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes `True` into the rows of the boundary faces and of the wells' cells, `False` elsewhere.

    :param boundary_rows: The row of each boundary face.
    :param well_cells: The cell of each well connection, `None` without wells.
    :param cell_to_row: The row of each cell, negative for an inactive one.
    :param out: Shape `(n_rows,)`, written.
    """
    for row in range(out.shape[0]):
        out[row] = False
    for i in range(boundary_rows.shape[0]):
        out[boundary_rows[i]] = True
    if well_cells is None:
        return
    for i in range(well_cells.shape[0]):
        row = cell_to_row[well_cells[i]]
        if row >= 0:
            out[row] = True


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def scatter_ceilings(
    tag: npt.NDArray,
    row_to_cell: npt.NDArray,
    solution_gor_ceiling: npt.NDArray,
    vaporized_ceiling: npt.NDArray,
    out_solution_gor: npt.NDArray,
    out_vaporized: npt.NDArray,
) -> Boolean:
    """
    Puts the ceilings of the rows with free gas at their cells, and infinity at the other cells,
    if any row has a ceiling.

    :param tag: The tag of each row.
    :param row_to_cell: The cell of each row.
    :param solution_gor_ceiling: The `Rs` ceiling of each row, infinite for none.
    :param vaporized_ceiling: The `Rv` ceiling of each row, infinite for none.
    :param out_solution_gor: Shape `(n_cells,)`, written when there is a ceiling.
    :param out_vaporized: Shape `(n_cells,)`, written when there is a ceiling.
    :returns: Whether any row has a ceiling.
    """
    limited = False
    for row in range(tag.shape[0]):
        if np.isfinite(solution_gor_ceiling[row]) or np.isfinite(vaporized_ceiling[row]):
            limited = True
            break
    if not limited:
        return False

    for cell in range(out_solution_gor.shape[0]):
        out_solution_gor[cell] = np.inf
        out_vaporized[cell] = np.inf

    for row in range(tag.shape[0]):
        # A gas that holds less water than it could still has free gas, and its ratios are capped
        if tag[row] == VariableTag.SATURATED or tag[row] == VariableTag.DRY_SATURATED:
            cell = row_to_cell[row]
            out_solution_gor[cell] = solution_gor_ceiling[row]
            out_vaporized[cell] = vaporized_ceiling[row]
    return True


def scatter_ratio_ceilings(
    *, workspace: SolverWorkspace
) -> tuple[FloatArray[OneDimension] | None, FloatArray[OneDimension] | None]:
    """
    Puts the `Rs` and `Rv` ceilings of the rows with free gas (or free oil) at their cells, which
    is where `compute_pvt_cache` reads them: a ratio above its ceiling there is evaluated as an
    undersaturated one at the ceiling, which is what the limit on the rise of `Rs` (`DRSDT`) or
    `Rv` (`DRVDT`) makes of it. Other cells get no limit.

    :param workspace: The solver workspace.
    :returns: The `Rs` and `Rv` ceilings by cell, or `None` for both if no ceiling is set.
    """
    state = workspace.state
    system = workspace.phase_system
    if system.component_row[OIL] < 0 or system.component_row[GAS] < 0:
        return None, None

    if not scatter_ceilings(
        tag=state.tag,
        row_to_cell=workspace.topology.active.row_to_cell,
        solution_gor_ceiling=state.solution_gor_ceiling,
        vaporized_ceiling=state.vaporized_oil_ratio_ceiling,
        out_solution_gor=state.solution_gor_ceiling_cells,
        out_vaporized=state.vaporized_ceiling_cells,
    ):
        return None, None
    return state.solution_gor_ceiling_cells, state.vaporized_ceiling_cells


def refresh_transmissibility_multipliers(*, workspace: SolverWorkspace) -> None:
    """
    Evaluates the `ROCKTAB` transmissibility multiplier and its derivative at each row's
    pressure. A rock without the table keeps the ones and zeros it was allocated with.

    :param workspace: The solver workspace, whose `properties` receive the multipliers.
    """
    inputs = workspace.inputs
    rock = inputs.reservoir_model.rock
    if not rock.has_pressure_dependent_transmissibility:
        return

    state = inputs.reservoir
    regions = inputs.reservoir_model.regions
    rock_region = regions.rock_region if regions is not None else None
    row_to_cell = workspace.topology.active.row_to_cell
    multipliers = rock.get_transmissibility_multiplier(
        pressure=state.pressure,
        rock_region=rock_region,
        dtype=np.float64,
        out=inputs.transmissibility_multiplier_buffer,
        region_cells=inputs.rock_region_cells,
    )
    derivatives = rock.get_transmissibility_multiplier_derivative(
        pressure=state.pressure,
        rock_region=rock_region,
        dtype=np.float64,
        out=inputs.transmissibility_multiplier_derivative_buffer,
        region_cells=inputs.rock_region_cells,
    )
    np.take(multipliers, row_to_cell, out=workspace.properties.transmissibility_multipliers)
    np.take(
        derivatives, row_to_cell, out=workspace.properties.transmissibility_multiplier_derivatives
    )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def build_cell_properties(
    *,
    x: FloatArray[TwoDimensions],
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    pairs: IntArray[TwoDimensions],
    has_oil: Boolean,
    has_water: Boolean,
    has_gas: Boolean,
    component_row: IntArray[OneDimension],
    water_column: Integer,
    switch_column: Integer,
    capillary_effects_enabled: Boolean,
    stb_to_volume_factor: Number,
    presence_saturation: Number,
    surface_densities: FloatArray[TwoDimensions],
    pore_volumes: CellArray,
    pore_volume_derivatives: CellArray,
    satfunc: SatFuncCache,
    pvt: PVTCache,
    detailed: BooleanArray[OneDimension],
    packed: FloatArray[TwoDimensions],
    pack_places: IntArray[OneDimension],
    rows: IntArray[OneDimension],
    out: CellProperties,
) -> None:
    """
    Fills `out` for each of `rows` from the caches: saturations, phase pressures, relative
    permeabilities, volume factors, viscosities, densities, ratios, partial densities, mobilities
    and accumulations, each with its derivatives with respect to the row's unknowns.

    Each row writes only its own slice.

    :param x: Shape `(n_rows, n_variables)` the current iterate.
    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param row_to_cell: Shape `(n_rows,)` cell of each row.
    :param pairs: Shape `(n_pairs, 2)` (component, phase) pairs, `PhaseSystem.pairs`.
    :param has_oil: Whether the system has oil.
    :param has_water: Whether the system has water.
    :param has_gas: Whether the system has gas.
    :param component_row: Shape `(3,)` row of oil, water and gas among the components, -1 if absent.
    :param water_column: Column of `Sw` in `x`, -1 if `Sw` is not an unknown.
    :param switch_column: Column of the third unknown, -1 if there is none.
    :param capillary_effects_enabled: Whether capillary pressure separates the phase pressures.
    :param stb_to_volume_factor: `f` of the partial densities.
    :param presence_saturation: Saturation below which oil or gas in a three-phase row has its
        relative permeability scaled down linearly to zero.
    :param surface_densities: Shape `(n_rows, 3)` stock-tank densities, oil, water, gas.
    :param pore_volumes: Shape `(n_cells,)` `PV(p)`.
    :param pore_volume_derivatives: Shape `(n_cells,)` `dPV/dp`.
    :param satfunc: The saturation function cache evaluated at `x`.
    :param pvt: The PVT cache evaluated at `x` with the regimes the tags impose.
    :param detailed: Shape `(n_rows,)` whether a row's derivatives of the intermediate properties
        (`saturation_derivatives`, `relative_permeabilities`, `relative_permeability_derivatives`,
        `viscosities`, `viscosity_derivatives`, `volume_factor_derivatives`, `ratio_derivatives`,
        `partial_densities`, `partial_density_derivatives`) are stored. The others are computed in
        scratch and not kept: a reader of them reads only the rows of the wells' connections and
        of the boundary faces.
    :param packed: Shape `(n_rows, PACKED_WIDTH)`, or `PACKED_WIDTH_WITH_VAPORIZED_WATER` for a
        model whose gas carries water, what `assemble_packed_rows` reads of each row, written
        alongside, or shape `(0, PACKED_WIDTH)` to write nothing.
    :param pack_places: Shape `(n_pairs,)` where the mobility of each pair goes in a packed row.
    :param rows: The rows to fill, every row for a full evaluation.
    :param out: The arrays to fill.
    """
    saturations = out.saturations
    saturation_derivatives = out.saturation_derivatives
    phase_pressures = out.phase_pressures
    phase_pressure_derivatives = out.phase_pressure_derivatives
    relative_permeabilities = out.relative_permeabilities
    relative_permeability_derivatives = out.relative_permeability_derivatives
    volume_factors = out.volume_factors
    volume_factor_derivatives = out.volume_factor_derivatives
    viscosities = out.viscosities
    viscosity_derivatives = out.viscosity_derivatives
    densities = out.densities
    density_derivatives = out.density_derivatives
    ratios = out.ratios
    ratio_derivatives = out.ratio_derivatives
    partial_densities = out.partial_densities
    partial_density_derivatives = out.partial_density_derivatives
    mobilities = out.mobilities
    mobility_derivatives = out.mobility_derivatives
    mass = out.mass
    mass_derivatives = out.mass_derivatives

    n_variables = x.shape[1]
    n_pairs = pairs.shape[0]
    has_dissolved_gas_in_oil = False
    has_dissolved_gas_in_water = False
    has_vaporized_oil = False
    has_vaporized_water = False
    for pair in range(n_pairs):
        if pairs[pair, 0] == GAS and pairs[pair, 1] == OIL:
            has_dissolved_gas_in_oil = True
        elif pairs[pair, 0] == GAS and pairs[pair, 1] == WATER:
            has_dissolved_gas_in_water = True
        elif pairs[pair, 0] == OIL and pairs[pair, 1] == GAS:
            has_vaporized_oil = True
        elif pairs[pair, 0] == WATER and pairs[pair, 1] == GAS:
            has_vaporized_water = True

    n_components = mass.shape[1]
    # Rows with no liquid water hold `Rvw` in the column of `Sw`
    water_vapor_with_oil = has_vaporized_water and has_oil

    n_rows = rows.shape[0]
    chunk_size = ROWS_PER_CHUNK
    for chunk in numba.prange((n_rows + chunk_size - 1) // chunk_size):
        scratch_saturation_derivatives = np.empty((1, 3, n_variables))
        scratch_relative_permeability_derivatives = np.empty((1, 3, n_variables))
        scratch_volume_factor_derivatives = np.empty((1, 3, n_variables))
        scratch_viscosity_derivatives = np.empty((1, 3, n_variables))
        scratch_ratio_derivatives = np.empty((1, 4, n_variables))
        scratch_relative_permeabilities = np.empty((1, 3))
        scratch_viscosities = np.empty((1, 3))
        scratch_partial_densities = np.empty((1, n_pairs))
        scratch_partial_density_derivatives = np.empty((1, n_pairs, n_variables))
        for index in range(chunk * chunk_size, min(n_rows, (chunk + 1) * chunk_size)):
            row = rows[index]
            cell = row_to_cell[row]
            row_tag = tag[row]
            pressure = x[row, 0]
            dry_water = water_vapor_with_oil and (
                row_tag == DRY_SATURATED or row_tag == DRY_UNDERSATURATED_GAS
            )

            # Saturations and their derivatives, fixed by the tag and the phase system.
            for phase in range(3):
                saturations[row, phase] = 0.0
                for j in range(n_variables):
                    scratch_saturation_derivatives[0, phase, j] = 0.0

            if water_column >= 0:
                water = x[row, water_column]
                if dry_water:
                    # No liquid water: the column holds `Rvw`, and `Sw` does not depend on it
                    water = 0.0

                saturations[row, WATER] = water
                saturations[row, OIL] = 1.0 - water
                if not dry_water:
                    scratch_saturation_derivatives[0, WATER, water_column] = 1.0
                    scratch_saturation_derivatives[0, OIL, water_column] = -1.0

                if switch_column >= 0:
                    if row_tag == UNDERSATURATED_GAS:
                        saturations[row, OIL] = 0.0
                        scratch_saturation_derivatives[0, OIL, water_column] = 0.0
                        saturations[row, GAS] = 1.0 - water
                        scratch_saturation_derivatives[0, GAS, water_column] = -1.0
                    elif row_tag == DRY_UNDERSATURATED_GAS:
                        saturations[row, OIL] = 0.0
                        saturations[row, GAS] = 1.0
                    elif row_tag != UNDERSATURATED_OIL:
                        gas = x[row, switch_column]
                        saturations[row, GAS] = gas
                        scratch_saturation_derivatives[0, GAS, switch_column] = 1.0
                        saturations[row, OIL] = 1.0 - water - gas
                        scratch_saturation_derivatives[0, OIL, switch_column] = -1.0
            elif switch_column >= 0:
                if row_tag == UNDERSATURATED_WATER:
                    saturations[row, WATER] = 1.0
                elif row_tag == DRY_GAS:
                    saturations[row, GAS] = 1.0
                else:
                    gas = x[row, switch_column]
                    saturations[row, GAS] = gas
                    scratch_saturation_derivatives[0, GAS, switch_column] = 1.0
                    saturations[row, WATER] = 1.0 - gas
                    scratch_saturation_derivatives[0, WATER, switch_column] = -1.0
            elif has_oil:
                saturations[row, OIL] = 1.0
            elif has_water:
                saturations[row, WATER] = 1.0
            else:
                saturations[row, GAS] = 1.0

            # Phase pressures: the reference pressure and the capillary pressures that separate them.
            for phase in range(3):
                phase_pressures[row, phase] = pressure
                for j in range(n_variables):
                    phase_pressure_derivatives[row, phase, j] = 1.0 if j == 0 else 0.0

            if capillary_effects_enabled:
                if has_oil:
                    if has_water:
                        phase_pressures[row, WATER] = (
                            pressure - satfunc.oil_water_capillary_pressure[cell]
                        )
                    if has_gas:
                        phase_pressures[row, GAS] = (
                            pressure + satfunc.gas_oil_capillary_pressure[cell]
                        )

                    for j in range(n_variables):
                        d_water = scratch_saturation_derivatives[0, WATER, j]
                        d_oil = scratch_saturation_derivatives[0, OIL, j]
                        d_gas = scratch_saturation_derivatives[0, GAS, j]
                        if has_water:
                            phase_pressure_derivatives[row, WATER, j] -= (
                                satfunc.dpcow_dsw[cell] * d_water + satfunc.dpcow_dso[cell] * d_oil
                            )
                        if has_gas:
                            phase_pressure_derivatives[row, GAS, j] += (
                                satfunc.dpcgo_dso[cell] * d_oil + satfunc.dpcgo_dsg[cell] * d_gas
                            )
                elif has_water and has_gas:
                    phase_pressures[row, GAS] = (
                        pressure + satfunc.gas_water_capillary_pressure[cell]
                    )
                    for j in range(n_variables):
                        phase_pressure_derivatives[row, GAS, j] += (
                            satfunc.dpcgw_dsg[cell] * scratch_saturation_derivatives[0, GAS, j]
                        )

            # Properties of each phase at its own pressure.
            for phase in range(3):
                for j in range(n_variables):
                    scratch_relative_permeability_derivatives[0, phase, j] = 0.0
                    scratch_volume_factor_derivatives[0, phase, j] = 0.0
                    scratch_viscosity_derivatives[0, phase, j] = 0.0
                    density_derivatives[row, phase, j] = 0.0
                    scratch_ratio_derivatives[0, phase, j] = 0.0
                scratch_relative_permeabilities[0, phase] = 0.0
                volume_factors[row, phase] = 1.0
                scratch_viscosities[0, phase] = 1.0
                densities[row, phase] = 0.0
                ratios[row, phase] = 0.0

            ratios[row, VAPOR_WATER] = 0.0
            for j in range(n_variables):
                scratch_ratio_derivatives[0, VAPOR_WATER, j] = 0.0

            if has_oil:
                undersaturated = row_tag == UNDERSATURATED_OIL
                volume_factors[row, OIL] = pvt.oil_formation_volume_factor[cell]
                scratch_viscosities[0, OIL] = pvt.oil_viscosity[cell]
                densities[row, OIL] = pvt.oil_density[cell]
                scratch_relative_permeabilities[0, OIL] = satfunc.oil_relative_permeability[cell]
                ratios[row, OIL] = (
                    pvt.solution_gas_oil_ratio[cell] if has_dissolved_gas_in_oil else 0.0
                )
                for j in range(n_variables):
                    d_pressure = phase_pressure_derivatives[row, OIL, j]
                    scratch_volume_factor_derivatives[0, OIL, j] = pvt.dbo_dp[cell] * d_pressure
                    scratch_viscosity_derivatives[0, OIL, j] = pvt.dμo_dp[cell] * d_pressure
                    density_derivatives[row, OIL, j] = pvt.dρo_dp[cell] * d_pressure
                    if has_dissolved_gas_in_oil:
                        if not undersaturated:
                            scratch_ratio_derivatives[0, OIL, j] = pvt.drs_dp[cell] * d_pressure
                        if undersaturated and j == switch_column:
                            scratch_ratio_derivatives[0, OIL, j] = 1.0
                            scratch_volume_factor_derivatives[0, OIL, j] += pvt.dbo_drs[cell]
                            scratch_viscosity_derivatives[0, OIL, j] += pvt.dμo_drs[cell]
                            density_derivatives[row, OIL, j] += pvt.dρo_drs[cell]
                    scratch_relative_permeability_derivatives[0, OIL, j] = (
                        satfunc.dkro_dsw[cell] * scratch_saturation_derivatives[0, WATER, j]
                        + satfunc.dkro_dso[cell] * scratch_saturation_derivatives[0, OIL, j]
                        + satfunc.dkro_dsg[cell] * scratch_saturation_derivatives[0, GAS, j]
                    )

            if has_water:
                undersaturated = row_tag == UNDERSATURATED_WATER
                volume_factors[row, WATER] = pvt.water_formation_volume_factor[cell]
                scratch_viscosities[0, WATER] = pvt.water_viscosity[cell]
                densities[row, WATER] = pvt.water_density[cell]
                scratch_relative_permeabilities[0, WATER] = satfunc.water_relative_permeability[
                    cell
                ]
                if has_dissolved_gas_in_water:
                    # The cache holds the solubility limit; an undersaturated row's own ratio is `x`.
                    ratios[row, WATER] = (
                        x[row, switch_column]
                        if undersaturated
                        else pvt.water_gas_solubility_ratio[cell]
                    )

                for j in range(n_variables):
                    d_pressure = phase_pressure_derivatives[row, WATER, j]
                    scratch_volume_factor_derivatives[0, WATER, j] = pvt.dbw_dp[cell] * d_pressure
                    scratch_viscosity_derivatives[0, WATER, j] = pvt.dμw_dp[cell] * d_pressure
                    density_derivatives[row, WATER, j] = pvt.dρw_dp[cell] * d_pressure
                    if has_dissolved_gas_in_water:
                        if not undersaturated:
                            scratch_ratio_derivatives[0, WATER, j] = pvt.drsw_dp[cell] * d_pressure
                        if undersaturated and j == switch_column:
                            scratch_ratio_derivatives[0, WATER, j] = 1.0
                            scratch_volume_factor_derivatives[0, WATER, j] += pvt.dbw_drsw[cell]
                            density_derivatives[row, WATER, j] += pvt.dρw_drsw[cell]
                    scratch_relative_permeability_derivatives[0, WATER, j] = (
                        satfunc.dkrw_dsw[cell] * scratch_saturation_derivatives[0, WATER, j]
                        + satfunc.dkrw_dso[cell] * scratch_saturation_derivatives[0, OIL, j]
                        + satfunc.dkrw_dsg[cell] * scratch_saturation_derivatives[0, GAS, j]
                    )

            if has_gas:
                undersaturated = row_tag == UNDERSATURATED_GAS or row_tag == DRY_UNDERSATURATED_GAS
                dry = row_tag == DRY_GAS
                # The gas of a `PVTGW` table has the properties of its rows in the cache, in the
                # column of its `Rvw`. A gas with none (CO2 storage) takes its volume from the
                # vapor it holds
                tabulated_vapor = pvt.dbg_drvw.shape[0] > 0
                vapor_column = water_column if dry_water else switch_column
                vapor_volume = 0.0
                saturated_wetness = 1.0
                wetness = 1.0
                volume_factors[row, GAS] = pvt.gas_formation_volume_factor[cell]
                scratch_viscosities[0, GAS] = pvt.gas_viscosity[cell]
                densities[row, GAS] = pvt.gas_density[cell]
                scratch_relative_permeabilities[0, GAS] = satfunc.gas_relative_permeability[cell]
                if has_vaporized_oil:
                    ratios[row, GAS] = pvt.vaporized_oil_gas_ratio[cell]
                if has_vaporized_water:
                    # A dry row's own ratio is `x`; the cache holds the saturated one
                    if dry_water:
                        ratios[row, VAPOR_WATER] = x[row, water_column]
                    elif dry:
                        ratios[row, VAPOR_WATER] = x[row, switch_column]
                    else:
                        ratios[row, VAPOR_WATER] = pvt.vaporized_water_gas_ratio[cell]
                    if dry and not tabulated_vapor:
                        # The cache's volume factor is that of gas saturated with its vapor, and the
                        # vapor adds its volume to the gas that carries it
                        vapor_volume = (
                            stb_to_volume_factor
                            * surface_densities[row, WATER]
                            / surface_densities[row, GAS]
                        )
                        saturated_wetness = (
                            1.0 + vapor_volume * pvt.vaporized_water_gas_ratio[cell]
                        )
                        wetness = 1.0 + vapor_volume * ratios[row, VAPOR_WATER]
                        volume_factors[row, GAS] = (
                            pvt.gas_formation_volume_factor[cell] * wetness / saturated_wetness
                        )

                for j in range(n_variables):
                    d_pressure = phase_pressure_derivatives[row, GAS, j]
                    scratch_volume_factor_derivatives[0, GAS, j] = pvt.dbg_dp[cell] * d_pressure
                    scratch_viscosity_derivatives[0, GAS, j] = pvt.dμg_dp[cell] * d_pressure
                    density_derivatives[row, GAS, j] = pvt.dρg_dp[cell] * d_pressure
                    if dry_water or (dry and tabulated_vapor):
                        # No liquid water: the ratio is the unknown of its column, and the cache
                        # holds the properties of the gas with that vapor
                        if j == vapor_column:
                            scratch_ratio_derivatives[0, VAPOR_WATER, j] = 1.0
                            scratch_volume_factor_derivatives[0, GAS, j] += pvt.dbg_drvw[cell]
                            scratch_viscosity_derivatives[0, GAS, j] += pvt.dμg_drvw[cell]
                            density_derivatives[row, GAS, j] += pvt.dρg_drvw[cell]
                    elif has_vaporized_water and not dry:
                        # Gas in contact with water is saturated with its vapor, which depends on
                        # pressure alone
                        scratch_ratio_derivatives[0, VAPOR_WATER, j] = (
                            pvt.drvw_dp[cell] * d_pressure
                        )
                    elif has_vaporized_water:
                        # Gas that holds less than it could: its pressure derivatives are those
                        # of the saturated curve at the vapor it holds, and its ratio is `x`
                        scratch_volume_factor_derivatives[0, GAS, j] = (
                            wetness
                            / saturated_wetness
                            * (
                                pvt.dbg_dp[cell]
                                - pvt.gas_formation_volume_factor[cell]
                                * vapor_volume
                                * pvt.drvw_dp[cell]
                                / saturated_wetness
                            )
                            * d_pressure
                        )
                        if j == switch_column:
                            scratch_ratio_derivatives[0, VAPOR_WATER, j] = 1.0
                            scratch_volume_factor_derivatives[0, GAS, j] += (
                                pvt.gas_formation_volume_factor[cell]
                                * vapor_volume
                                / saturated_wetness
                            )

                    if has_vaporized_oil:
                        if not undersaturated:
                            scratch_ratio_derivatives[0, GAS, j] = pvt.drv_dp[cell] * d_pressure
                        if undersaturated and j == switch_column:
                            scratch_ratio_derivatives[0, GAS, j] = 1.0
                            scratch_volume_factor_derivatives[0, GAS, j] += pvt.dbg_drv[cell]
                            scratch_viscosity_derivatives[0, GAS, j] += pvt.dμg_drv[cell]
                            density_derivatives[row, GAS, j] += pvt.dρg_drv[cell]

                    scratch_relative_permeability_derivatives[0, GAS, j] = (
                        satfunc.dkrg_dsw[cell] * scratch_saturation_derivatives[0, WATER, j]
                        + satfunc.dkrg_dso[cell] * scratch_saturation_derivatives[0, OIL, j]
                        + satfunc.dkrg_dsg[cell] * scratch_saturation_derivatives[0, GAS, j]
                    )

            # A phase that is all but absent barely flows. Saturation tables read a mobility at its zero
            # saturation (a three-phase model gives a small `kro` at `So = 0` beside gas), which would
            # carry mass out of a cell that holds none, and the jump at the edge of the regime sends
            # the row back and forth. The mobility goes to zero smoothly below the presence saturation.
            if water_column >= 0 and switch_column >= 0:
                for phase in (OIL, GAS):
                    phase_saturation = saturations[row, phase]
                    if phase_saturation < presence_saturation:
                        weight = max(phase_saturation, 0.0) / presence_saturation
                        unscaled = scratch_relative_permeabilities[0, phase]
                        for j in range(n_variables):
                            scratch_relative_permeability_derivatives[0, phase, j] *= weight
                            if phase_saturation > 0.0:
                                scratch_relative_permeability_derivatives[0, phase, j] += (
                                    unscaled
                                    * scratch_saturation_derivatives[0, phase, j]
                                    / presence_saturation
                                )
                        scratch_relative_permeabilities[0, phase] = unscaled * weight

            # Partial densities, mobilities and accumulations of the (component, phase) pairs.
            for component in range(n_components):
                mass[row, component] = 0.0
                for j in range(n_variables):
                    mass_derivatives[row, component, j] = 0.0

            pore_volume = pore_volumes[cell]
            for pair in range(n_pairs):
                component = pairs[pair, 0]
                phase = pairs[pair, 1]
                inverse_b = 1.0 / volume_factors[row, phase]
                # The water in the gas has a ratio of its own, beside the oil in it
                ratio_column = VAPOR_WATER if component == WATER and phase == GAS else phase
                if component == phase:
                    scale = surface_densities[row, component]
                    ratio = 1.0
                elif component == GAS:
                    scale = surface_densities[row, GAS] / stb_to_volume_factor
                    ratio = ratios[row, ratio_column]
                else:
                    # The component vaporized in gas: oil, or water
                    scale = surface_densities[row, component] * stb_to_volume_factor
                    ratio = ratios[row, ratio_column]

                xi = scale * ratio * inverse_b
                scratch_partial_densities[0, pair] = xi
                relative_permeability = scratch_relative_permeabilities[0, phase]
                viscosity = scratch_viscosities[0, phase]
                mobilities[row, pair] = xi * relative_permeability / viscosity
                row_of_component = component_row[component]
                saturation = saturations[row, phase]
                mass[row, row_of_component] += pore_volume * xi * saturation
                for j in range(n_variables):
                    d_ratio = (
                        0.0
                        if component == phase
                        else scratch_ratio_derivatives[0, ratio_column, j]
                    )
                    d_xi = scale * (
                        d_ratio * inverse_b
                        - ratio
                        * scratch_volume_factor_derivatives[0, phase, j]
                        * inverse_b
                        * inverse_b
                    )
                    scratch_partial_density_derivatives[0, pair, j] = d_xi
                    mobility_derivatives[row, pair, j] = (
                        d_xi * relative_permeability / viscosity
                        + xi * scratch_relative_permeability_derivatives[0, phase, j] / viscosity
                        - xi
                        * relative_permeability
                        * scratch_viscosity_derivatives[0, phase, j]
                        / (viscosity * viscosity)
                    )
                    d_saturation = scratch_saturation_derivatives[0, phase, j]
                    mass_derivatives[row, row_of_component, j] += pore_volume * (
                        d_xi * saturation + xi * d_saturation
                    )
                    if j == 0:
                        mass_derivatives[row, row_of_component, j] += (
                            pore_volume_derivatives[cell] * xi * saturation
                        )

            if detailed[row]:
                for phase in range(3):
                    relative_permeabilities[row, phase] = scratch_relative_permeabilities[0, phase]

                for phase in range(3):
                    viscosities[row, phase] = scratch_viscosities[0, phase]

                for phase in range(3):
                    for j in range(n_variables):
                        saturation_derivatives[row, phase, j] = scratch_saturation_derivatives[
                            0, phase, j
                        ]

                for phase in range(3):
                    for j in range(n_variables):
                        relative_permeability_derivatives[row, phase, j] = (
                            scratch_relative_permeability_derivatives[0, phase, j]
                        )

                for phase in range(3):
                    for j in range(n_variables):
                        volume_factor_derivatives[row, phase, j] = (
                            scratch_volume_factor_derivatives[0, phase, j]
                        )

                for phase in range(3):
                    for j in range(n_variables):
                        viscosity_derivatives[row, phase, j] = scratch_viscosity_derivatives[
                            0, phase, j
                        ]

                for phase in range(4):
                    for j in range(n_variables):
                        ratio_derivatives[row, phase, j] = scratch_ratio_derivatives[0, phase, j]

                for pair in range(n_pairs):
                    partial_densities[row, pair] = scratch_partial_densities[0, pair]
                    for j in range(n_variables):
                        partial_density_derivatives[row, pair, j] = (
                            scratch_partial_density_derivatives[0, pair, j]
                        )

            if packed.shape[0] > 0:
                for phase in range(3):
                    packed[row, 8 * phase] = phase_pressures[row, phase]
                    packed[row, 8 * phase + 1] = densities[row, phase]
                    for j in range(3):
                        packed[row, 8 * phase + 2 + j] = phase_pressure_derivatives[row, phase, j]
                        packed[row, 8 * phase + 5 + j] = density_derivatives[row, phase, j]

                for pair in range(n_pairs):
                    place = pack_places[pair]
                    packed[row, place] = mobilities[row, pair]
                    for j in range(3):
                        packed[row, place + 1 + j] = mobility_derivatives[row, pair, j]
                packed[row, 44] = out.transmissibility_multipliers[row]
                packed[row, 45] = out.transmissibility_multiplier_derivatives[row]
