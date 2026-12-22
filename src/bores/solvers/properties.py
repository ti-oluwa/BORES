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
that reconciles gas-oil ratio units. They sum to the phase density the PVT cache reports.
"""

import typing

import numba
import numpy as np

from bores.blackoil.caches.pvt import PVTCache, compute_pvt_cache
from bores.blackoil.caches.satfunc import SatFuncCache, compute_satfunc_cache
from bores.reservoir.regions import RegionGroups
from bores.solvers.formulation import VariableTag, regime_flags_from_tag
from bores.solvers.variables import unpack_variables
from bores.solvers.workspace import CellProperties, SolverWorkspace
from bores.types import (
    Boolean,
    CellArray,
    FloatArray,
    FluidPhase,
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
"""`VariableTag` values, as integers so the kernel does not import an enum."""

OIL, WATER, GAS = 0, 1, 2


ROUNDOFF_SATURATION = 1e-6
"""How far outside `[0, 1]` a saturation may be and still count as round-off."""

CEILING_TOLERANCE = 1e-9
"""
How far a saturated ratio must be above its ceiling for the ceiling to bind. A ratio that has
exactly reached the curve is still on the curve, whose oil properties are those of the saturated
tables, which differ a little from the undersaturated tables at the same ratio.
"""


def evaluate_properties(
    *, workspace: SolverWorkspace, clip_saturations: Boolean = False, curves_only: Boolean = False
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
        at the iterate's pressure), which is what the variable switching reads. The saturation
        functions keep what the last full evaluation left, which only enter the PVT through
        capillary pressure.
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

    unpack_variables(
        x=workspace.state.x,
        tag=workspace.state.tag,
        row_to_cell=row_to_cell,
        has_oil=system.component_row[OIL] >= 0,
        water_column=system.water_column,
        switch_column=system.switch_column,
        out_pressure=state.pressure,
        out_water_saturation=state.water_saturation,
        out_oil_saturation=state.oil_saturation,
        out_gas_saturation=state.gas_saturation,
        out_solution_gor=state.solution_gor,
        out_vaporized_oil_ratio=state.vaporized_oil_gas_ratio,
        out_gas_solubility_in_water=state.gas_solubility_in_water,
    )
    in_band = True
    for saturation in (state.water_saturation, state.oil_saturation, state.gas_saturation):
        # A saturation a round-off outside `[0, 1]` (the oil of a cell with none left, found as
        # `1 - Sw - Sg`) is brought in. One further out is left, for the saturation curves to refuse.
        within = (
            saturation.min() >= -ROUNDOFF_SATURATION
            and saturation.max() <= 1.0 + ROUNDOFF_SATURATION
        )
        in_band = in_band and bool(within)
        if clip_saturations or within:
            np.clip(saturation, 0.0, 1.0, out=saturation)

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
    )
    pvt = compute_pvt_cache(**pvt_arguments)  # type: ignore[arg-type]
    apply_ratio_ceilings(workspace=workspace, pvt_arguments=pvt_arguments)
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
        out=workspace.properties,
    )
    return in_band


def apply_ratio_ceilings(
    *, workspace: SolverWorkspace, pvt_arguments: dict[str, typing.Any]
) -> None:
    """
    Evaluates a row with free gas (or free oil) whose saturated ratio is above its ceiling as an
    undersaturated oil (or gas) at the ceiling, which is what the limit on the rise of `Rs`
    (`DRSDT`) or `Rv` (`DRVDT`) makes of it.

    Only those cells are evaluated again, from the full arrays the first evaluation used with the
    regime flag and the ratio of these cells changed. Their ratio then does not move with
    pressure.

    :param workspace: The solver workspace, whose PVT cache was just filled.
    :param pvt_arguments: The arguments `compute_pvt_cache` was called with.
    """
    if (
        not np.isfinite(workspace.state.solution_gor_ceiling).any()
        and not np.isfinite(workspace.state.vaporized_oil_ratio_ceiling).any()
    ):
        return

    state = workspace.state
    system = workspace.phase_system
    row_to_cell = workspace.topology.active.row_to_cell
    pvt = workspace.pvt_cache
    free = state.tag == VariableTag.SATURATED
    capped_oil = capped_gas = np.zeros(free.shape, dtype=np.bool_)
    if system.component_row[OIL] >= 0 and system.component_row[GAS] >= 0:
        capped_oil = free & (
            pvt.saturated_solution_gas_oil_ratio[row_to_cell]
            > state.solution_gor_ceiling * (1.0 + CEILING_TOLERANCE) + CEILING_TOLERANCE
        )
        capped_gas = free & (
            pvt.saturated_vaporized_oil_gas_ratio[row_to_cell]
            > state.vaporized_oil_ratio_ceiling * (1.0 + CEILING_TOLERANCE) + CEILING_TOLERANCE
        )

    if not (capped_oil.any() or capped_gas.any()):
        return

    inputs = workspace.inputs
    oil_cells = row_to_cell[capped_oil]
    gas_cells = row_to_cell[capped_gas]
    oil_flags, gas_flags = state.capped_oil_flags, state.capped_gas_flags
    solution_gor, vaporized = state.capped_solution_gor, state.capped_vaporized_ratio
    np.copyto(oil_flags, pvt_arguments["oil_is_saturated"])
    np.copyto(gas_flags, pvt_arguments["gas_is_saturated"])
    np.copyto(solution_gor, pvt_arguments["solution_gas_oil_ratio"])
    np.copyto(vaporized, pvt_arguments["vaporized_oil_ratio"])
    oil_flags[oil_cells] = False
    solution_gor[oil_cells] = state.solution_gor_ceiling[capped_oil]
    gas_flags[gas_cells] = False
    vaporized[gas_cells] = state.vaporized_oil_ratio_ceiling[capped_gas]

    # Only the phase that is capped is evaluated again, at the cells where it is: the water never
    # moves with the ceilings, and the other phase of a cell keeps what the first pass gave it
    arguments = {
        **pvt_arguments,
        "oil_is_saturated": oil_flags,
        "gas_is_saturated": gas_flags,
        "solution_gas_oil_ratio": solution_gor,
        "vaporized_oil_ratio": vaporized,
        "reset_cache": False,
    }
    for cells, phase in ((oil_cells, FluidPhase.OIL), (gas_cells, FluidPhase.GAS)):
        if cells.size == 0:
            continue
        regions = inputs.pvt_region[cells]
        unique = np.unique(regions)
        groups = RegionGroups(
            saturation_regions=tuple(int(region) for region in unique),
            imbibition_regions=tuple(0 for _ in unique),
            cell_indices=tuple(cells[regions == region] for region in unique),  # type: ignore[arg-type]
        )
        compute_pvt_cache(  # type: ignore[arg-type]
            **{**arguments, "pvt_region_groups": groups, "phases": frozenset({phase})}
        )
    pvt.drs_dp[oil_cells] = 0.0
    pvt.drv_dp[gas_cells] = 0.0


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
    )
    derivatives = rock.get_transmissibility_multiplier_derivative(
        pressure=state.pressure,
        rock_region=rock_region,
        dtype=np.float64,
        out=inputs.transmissibility_multiplier_derivative_buffer,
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
    out: CellProperties,
) -> None:
    """
    Fills `out` for every row from the caches: saturations, phase pressures, relative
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
    for pair in range(n_pairs):
        if pairs[pair, 0] == GAS and pairs[pair, 1] == OIL:
            has_dissolved_gas_in_oil = True
        elif pairs[pair, 0] == GAS and pairs[pair, 1] == WATER:
            has_dissolved_gas_in_water = True
        elif pairs[pair, 0] == OIL and pairs[pair, 1] == GAS:
            has_vaporized_oil = True
    n_components = mass.shape[1]

    for row in numba.prange(row_to_cell.shape[0]):
        cell = row_to_cell[row]
        row_tag = tag[row]
        pressure = x[row, 0]

        # Saturations and their derivatives, fixed by the tag and the phase system.
        for phase in range(3):
            saturations[row, phase] = 0.0
            for j in range(n_variables):
                saturation_derivatives[row, phase, j] = 0.0

        if water_column >= 0:
            water = x[row, water_column]
            saturations[row, WATER] = water
            saturation_derivatives[row, WATER, water_column] = 1.0
            saturations[row, OIL] = 1.0 - water
            saturation_derivatives[row, OIL, water_column] = -1.0
            if switch_column >= 0:
                if row_tag == UNDERSATURATED_GAS:
                    saturations[row, OIL] = 0.0
                    saturation_derivatives[row, OIL, water_column] = 0.0
                    saturations[row, GAS] = 1.0 - water
                    saturation_derivatives[row, GAS, water_column] = -1.0
                elif row_tag != UNDERSATURATED_OIL:
                    gas = x[row, switch_column]
                    saturations[row, GAS] = gas
                    saturation_derivatives[row, GAS, switch_column] = 1.0
                    saturations[row, OIL] = 1.0 - water - gas
                    saturation_derivatives[row, OIL, switch_column] = -1.0
        elif switch_column >= 0:
            if row_tag == UNDERSATURATED_WATER:
                saturations[row, WATER] = 1.0
            else:
                gas = x[row, switch_column]
                saturations[row, GAS] = gas
                saturation_derivatives[row, GAS, switch_column] = 1.0
                saturations[row, WATER] = 1.0 - gas
                saturation_derivatives[row, WATER, switch_column] = -1.0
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
                    phase_pressures[row, GAS] = pressure + satfunc.gas_oil_capillary_pressure[cell]

                for j in range(n_variables):
                    d_water = saturation_derivatives[row, WATER, j]
                    d_oil = saturation_derivatives[row, OIL, j]
                    d_gas = saturation_derivatives[row, GAS, j]
                    if has_water:
                        phase_pressure_derivatives[row, WATER, j] -= (
                            satfunc.dpcow_dsw[cell] * d_water + satfunc.dpcow_dso[cell] * d_oil
                        )
                    if has_gas:
                        phase_pressure_derivatives[row, GAS, j] += (
                            satfunc.dpcgo_dso[cell] * d_oil + satfunc.dpcgo_dsg[cell] * d_gas
                        )
            elif has_water and has_gas:
                phase_pressures[row, GAS] = pressure + satfunc.gas_water_capillary_pressure[cell]
                for j in range(n_variables):
                    phase_pressure_derivatives[row, GAS, j] += (
                        satfunc.dpcgw_dsg[cell] * saturation_derivatives[row, GAS, j]
                    )

        # Properties of each phase at its own pressure.
        for phase in range(3):
            for j in range(n_variables):
                relative_permeability_derivatives[row, phase, j] = 0.0
                volume_factor_derivatives[row, phase, j] = 0.0
                viscosity_derivatives[row, phase, j] = 0.0
                density_derivatives[row, phase, j] = 0.0
                ratio_derivatives[row, phase, j] = 0.0
            relative_permeabilities[row, phase] = 0.0
            volume_factors[row, phase] = 1.0
            viscosities[row, phase] = 1.0
            densities[row, phase] = 0.0
            ratios[row, phase] = 0.0

        if has_oil:
            undersaturated = row_tag == UNDERSATURATED_OIL
            volume_factors[row, OIL] = pvt.oil_formation_volume_factor[cell]
            viscosities[row, OIL] = pvt.oil_viscosity[cell]
            densities[row, OIL] = pvt.oil_density[cell]
            relative_permeabilities[row, OIL] = satfunc.oil_relative_permeability[cell]
            ratios[row, OIL] = (
                pvt.solution_gas_oil_ratio[cell] if has_dissolved_gas_in_oil else 0.0
            )
            for j in range(n_variables):
                d_pressure = phase_pressure_derivatives[row, OIL, j]
                volume_factor_derivatives[row, OIL, j] = pvt.dbo_dp[cell] * d_pressure
                viscosity_derivatives[row, OIL, j] = pvt.dμo_dp[cell] * d_pressure
                density_derivatives[row, OIL, j] = pvt.dρo_dp[cell] * d_pressure
                if has_dissolved_gas_in_oil:
                    if not undersaturated:
                        ratio_derivatives[row, OIL, j] = pvt.drs_dp[cell] * d_pressure
                    if undersaturated and j == switch_column:
                        ratio_derivatives[row, OIL, j] = 1.0
                        volume_factor_derivatives[row, OIL, j] += pvt.dbo_drs[cell]
                        viscosity_derivatives[row, OIL, j] += pvt.dμo_drs[cell]
                        density_derivatives[row, OIL, j] += pvt.dρo_drs[cell]
                relative_permeability_derivatives[row, OIL, j] = (
                    satfunc.dkro_dsw[cell] * saturation_derivatives[row, WATER, j]
                    + satfunc.dkro_dso[cell] * saturation_derivatives[row, OIL, j]
                    + satfunc.dkro_dsg[cell] * saturation_derivatives[row, GAS, j]
                )

        if has_water:
            undersaturated = row_tag == UNDERSATURATED_WATER
            volume_factors[row, WATER] = pvt.water_formation_volume_factor[cell]
            viscosities[row, WATER] = pvt.water_viscosity[cell]
            densities[row, WATER] = pvt.water_density[cell]
            relative_permeabilities[row, WATER] = satfunc.water_relative_permeability[cell]
            if has_dissolved_gas_in_water:
                # The cache holds the solubility limit; an undersaturated row's own ratio is `x`.
                ratios[row, WATER] = (
                    x[row, switch_column]
                    if undersaturated
                    else pvt.water_gas_solubility_ratio[cell]
                )

            for j in range(n_variables):
                d_pressure = phase_pressure_derivatives[row, WATER, j]
                volume_factor_derivatives[row, WATER, j] = pvt.dbw_dp[cell] * d_pressure
                viscosity_derivatives[row, WATER, j] = pvt.dμw_dp[cell] * d_pressure
                density_derivatives[row, WATER, j] = pvt.dρw_dp[cell] * d_pressure
                if has_dissolved_gas_in_water:
                    if not undersaturated:
                        ratio_derivatives[row, WATER, j] = pvt.drsw_dp[cell] * d_pressure
                    if undersaturated and j == switch_column:
                        ratio_derivatives[row, WATER, j] = 1.0
                        volume_factor_derivatives[row, WATER, j] += pvt.dbw_drsw[cell]
                        density_derivatives[row, WATER, j] += pvt.dρw_drsw[cell]
                relative_permeability_derivatives[row, WATER, j] = (
                    satfunc.dkrw_dsw[cell] * saturation_derivatives[row, WATER, j]
                    + satfunc.dkrw_dso[cell] * saturation_derivatives[row, OIL, j]
                    + satfunc.dkrw_dsg[cell] * saturation_derivatives[row, GAS, j]
                )

        if has_gas:
            undersaturated = row_tag == UNDERSATURATED_GAS
            volume_factors[row, GAS] = pvt.gas_formation_volume_factor[cell]
            viscosities[row, GAS] = pvt.gas_viscosity[cell]
            densities[row, GAS] = pvt.gas_density[cell]
            relative_permeabilities[row, GAS] = satfunc.gas_relative_permeability[cell]
            ratios[row, GAS] = pvt.vaporized_oil_gas_ratio[cell] if has_vaporized_oil else 0.0
            for j in range(n_variables):
                d_pressure = phase_pressure_derivatives[row, GAS, j]
                volume_factor_derivatives[row, GAS, j] = pvt.dbg_dp[cell] * d_pressure
                viscosity_derivatives[row, GAS, j] = pvt.dμg_dp[cell] * d_pressure
                density_derivatives[row, GAS, j] = pvt.dρg_dp[cell] * d_pressure
                if has_vaporized_oil:
                    if not undersaturated:
                        ratio_derivatives[row, GAS, j] = pvt.drv_dp[cell] * d_pressure
                    if undersaturated and j == switch_column:
                        ratio_derivatives[row, GAS, j] = 1.0
                        volume_factor_derivatives[row, GAS, j] += pvt.dbg_drv[cell]
                        viscosity_derivatives[row, GAS, j] += pvt.dμg_drv[cell]
                        density_derivatives[row, GAS, j] += pvt.dρg_drv[cell]
                relative_permeability_derivatives[row, GAS, j] = (
                    satfunc.dkrg_dsw[cell] * saturation_derivatives[row, WATER, j]
                    + satfunc.dkrg_dso[cell] * saturation_derivatives[row, OIL, j]
                    + satfunc.dkrg_dsg[cell] * saturation_derivatives[row, GAS, j]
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
                    unscaled = relative_permeabilities[row, phase]
                    for j in range(n_variables):
                        relative_permeability_derivatives[row, phase, j] *= weight
                        if phase_saturation > 0.0:
                            relative_permeability_derivatives[row, phase, j] += (
                                unscaled
                                * saturation_derivatives[row, phase, j]
                                / presence_saturation
                            )
                    relative_permeabilities[row, phase] = unscaled * weight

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
            if component == phase:
                scale = surface_densities[row, component]
                ratio = 1.0
            elif component == GAS:
                scale = surface_densities[row, GAS] / stb_to_volume_factor
                ratio = ratios[row, phase]
            else:
                scale = surface_densities[row, OIL] * stb_to_volume_factor
                ratio = ratios[row, phase]

            xi = scale * ratio * inverse_b
            partial_densities[row, pair] = xi
            relative_permeability = relative_permeabilities[row, phase]
            viscosity = viscosities[row, phase]
            mobilities[row, pair] = xi * relative_permeability / viscosity
            row_of_component = component_row[component]
            saturation = saturations[row, phase]
            mass[row, row_of_component] += pore_volume * xi * saturation
            for j in range(n_variables):
                d_ratio = 0.0 if component == phase else ratio_derivatives[row, phase, j]
                d_xi = scale * (
                    d_ratio * inverse_b
                    - ratio * volume_factor_derivatives[row, phase, j] * inverse_b * inverse_b
                )
                partial_density_derivatives[row, pair, j] = d_xi
                mobility_derivatives[row, pair, j] = (
                    d_xi * relative_permeability / viscosity
                    + xi * relative_permeability_derivatives[row, phase, j] / viscosity
                    - xi
                    * relative_permeability
                    * viscosity_derivatives[row, phase, j]
                    / (viscosity * viscosity)
                )
                d_saturation = saturation_derivatives[row, phase, j]
                mass_derivatives[row, row_of_component, j] += pore_volume * (
                    d_xi * saturation + xi * d_saturation
                )
                if j == 0:
                    mass_derivatives[row, row_of_component, j] += (
                        pore_volume_derivatives[cell] * xi * saturation
                    )
