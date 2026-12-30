"""
What relates a well's bottom-hole pressure to its tubing head pressure, evaluated inside compiled
kernels: a hydraulics correlation, a tubing fluid table or a VFP table.
"""

import math
import typing

import numba
import numpy as np

from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
    TwoDimensions,
)
from bores.wells.hydraulics.base import BranchTree, ConnectionFluids, SurfaceSample
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure as thp_beggs_and_brill,
)
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure_from_table as thp_from_table_beggs_and_brill,
)
from bores.wells.hydraulics.beggs_and_brill import (
    walk_perforation_pressures as walk_beggs_and_brill,
)
from bores.wells.hydraulics.beggs_and_brill import (
    walk_perforation_pressures_from_table as walk_beggs_and_brill_from_table,
)
from bores.wells.hydraulics.gray import compute_tubing_head_pressure as thp_gray
from bores.wells.hydraulics.gray import (
    compute_tubing_head_pressure_from_table as thp_from_table_gray,
)
from bores.wells.hydraulics.gray import walk_perforation_pressures as walk_gray
from bores.wells.hydraulics.gray import (
    walk_perforation_pressures_from_table as walk_gray_from_table,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure as thp_hagedorn_brown,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure_from_table as thp_from_table_hagedorn_brown,
)
from bores.wells.hydraulics.hagedorn_brown import walk_perforation_pressures as walk_hagedorn_brown
from bores.wells.hydraulics.hagedorn_brown import (
    walk_perforation_pressures_from_table as walk_hagedorn_brown_from_table,
)
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure as thp_homogeneous,
)
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure_from_table as thp_from_table_homogeneous,
)
from bores.wells.hydraulics.homogeneous import walk_perforation_pressures as walk_homogeneous
from bores.wells.hydraulics.homogeneous import (
    walk_perforation_pressures_from_table as walk_homogeneous_from_table,
)
from bores.wells.hydraulics.hydrostatic import (
    walk_hydrostatic_pressures,
    walk_hydrostatic_pressures_from_table,
)
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable
from bores.wells.hydraulics.vfp import (
    VFPGrid,
    get_lookup_variables_from_grid,
    get_thp_from_grid,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    compute_tubing_head_pressure as thp_woldesemayat_ghajar,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    compute_tubing_head_pressure_from_table as thp_from_table_woldesemayat_ghajar,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    walk_perforation_pressures as walk_woldesemayat_ghajar,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    walk_perforation_pressures_from_table as walk_woldesemayat_ghajar_from_table,
)
from bores.wells.resolution.controls import (
    BEGGS_AND_BRILL,
    GRAY,
    HAGEDORN_BROWN,
    HOMOGENEOUS,
    INJECTOR_KIND,
)
from bores.wells.resolution.status import (
    DETAIL_COLUMNS,
    INVALID_TUBING_DIAMETER,
    MISSING_COLUMN_DENSITY,
    MISSING_SURFACE_DENSITY,
    MISSING_SURFACE_TENSION,
    MISSING_SURFACE_VISCOSITY,
    NO_SATURATION,
    NON_FINITE_PRESSURE,
    NOT_ATTEMPTED,
    RESOLVED,
)
from bores.wells.resolution.sweep.inputs import (
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    build_compiled_fluid_tables,
    build_compiled_wellbores,
    slice_connection_fluids,
)
from bores.wells.runtime.workspace import ConnectionRates, PerforationWorkspace

__all__ = [
    "CompiledHeads",
    "build_compiled_heads",
    "classify_thp_failure",
    "compute_datum_shift",
    "compute_heads_kernel",
    "compute_thp",
    "compute_well_zero_flow_density",
    "get_surface_sample",
    "get_tubing_fluid_table",
    "get_vfp_grid",
]

DATUM_TOLERANCE = 1e-6
"""How close a VFP table's datum depth is to the well's reference depth for them to be the same."""


@numba.njit(cache=True, error_model="numpy")
def get_surface_sample(samples: CompiledSurfaceSamples, row: Integer) -> SurfaceSample:
    """
    Returns the surface sample of one well.

    :param samples: The surface samples of every well.
    :param row: The well's row.
    :returns: Its `SurfaceSample`.
    """
    return SurfaceSample(
        density=samples.density[row],
        viscosity=samples.viscosity[row],
        densities=PhaseValues(
            oil=samples.oil_density[row],
            water=samples.water_density[row],
            gas=samples.gas_density[row],
        ),
        viscosities=PhaseValues(
            oil=samples.oil_viscosity[row],
            water=samples.water_viscosity[row],
            gas=samples.gas_viscosity[row],
        ),
        gas_liquid_surface_tension=samples.gas_liquid_surface_tension[row],
    )


@numba.njit(cache=True, error_model="numpy")
def get_tubing_fluid_table(tables: CompiledTubingFluidTables, index: Integer) -> TubingFluidTable:
    """
    Returns one of the joined tubing fluid tables.

    :param tables: The tables in use.
    :param index: The position of the table among them.
    :returns: The table, whose arrays are views.
    """
    start = tables.offsets[index]
    stop = tables.offsets[index + 1]
    return TubingFluidTable(
        pressures=tables.pressures[start:stop],  # type: ignore[arg-type]
        oil_formation_volume_factors=tables.oil_formation_volume_factors[start:stop],  # type: ignore[arg-type]
        water_formation_volume_factors=tables.water_formation_volume_factors[start:stop],  # type: ignore[arg-type]
        gas_formation_volume_factors=tables.gas_formation_volume_factors[start:stop],  # type: ignore[arg-type]
        solution_gas_oil_ratios=tables.solution_gas_oil_ratios[start:stop],  # type: ignore[arg-type]
        oil_densities=tables.oil_densities[start:stop],  # type: ignore[arg-type]
        water_densities=tables.water_densities[start:stop],  # type: ignore[arg-type]
        gas_densities=tables.gas_densities[start:stop],  # type: ignore[arg-type]
        oil_viscosities=tables.oil_viscosities[start:stop],  # type: ignore[arg-type]
        water_viscosities=tables.water_viscosities[start:stop],  # type: ignore[arg-type]
        gas_viscosities=tables.gas_viscosities[start:stop],  # type: ignore[arg-type]
        gas_liquid_surface_tensions=tables.gas_liquid_surface_tensions[start:stop],  # type: ignore[arg-type]
        vaporized_oil_gas_ratios=tables.vaporized_oil_gas_ratios[start:stop],  # type: ignore[arg-type]
        solution_gas_water_ratios=tables.solution_gas_water_ratios[start:stop],  # type: ignore[arg-type]
        vaporized_water_gas_ratios=tables.vaporized_water_gas_ratios[start:stop],  # type: ignore[arg-type]
        oil_density_compressibilities=tables.oil_density_compressibilities[start:stop],  # type: ignore[arg-type]
        oil_formation_volume_factor_compressibilities=(
            tables.oil_formation_volume_factor_compressibilities[start:stop]
        ),  # type: ignore[arg-type]
        oil_viscosity_pressure_coefficients=tables.oil_viscosity_pressure_coefficients[start:stop],  # type: ignore[arg-type]
        highest_bubble_point_pressure=tables.highest_bubble_point_pressures[index],
        oil_surface_density=tables.oil_surface_densities[index],
        gas_surface_density=tables.gas_surface_densities[index],
        water_surface_density=tables.water_surface_densities[index],
        stb_to_volume_factor=tables.stb_to_volume_factors[index],
        segment_count=tables.segment_counts[index],
        unit_system_tag=tables.unit_system_tags[index],
    )


@numba.njit(cache=True, error_model="numpy")
def get_vfp_grid(vfps: CompiledVFPTables, index: Integer) -> VFPGrid:
    """
    Returns one of the joined VFP tables as the grid the lookups read.

    :param vfps: The tables in use.
    :param index: The position of the table among them.
    :returns: The grid, whose arrays are views.
    """
    offsets = vfps.axis_offsets
    flow_rates = vfps.flow_rates[offsets[index, 0] : offsets[index + 1, 0]]
    thps = vfps.thps[offsets[index, 1] : offsets[index + 1, 1]]
    water_fractions = vfps.water_fractions[offsets[index, 2] : offsets[index + 1, 2]]
    gas_fractions = vfps.gas_fractions[offsets[index, 3] : offsets[index + 1, 3]]
    lifts = vfps.artificial_lift_quantities[offsets[index, 4] : offsets[index + 1, 4]]
    bhps = vfps.bhps[vfps.bhp_offsets[index] : vfps.bhp_offsets[index + 1]].reshape((
        flow_rates.shape[0],
        water_fractions.shape[0],
        gas_fractions.shape[0],
        lifts.shape[0],
        thps.shape[0],
    ))
    return VFPGrid(
        flow_rates=flow_rates,  # type: ignore[arg-type]
        thps=thps,  # type: ignore[arg-type]
        water_fractions=water_fractions,  # type: ignore[arg-type]
        gas_fractions=gas_fractions,  # type: ignore[arg-type]
        artificial_lift_quantities=lifts,  # type: ignore[arg-type]
        bhps=bhps,
        in_single_precision=vfps.in_single_precision[index] == 1,
        is_injector=vfps.is_injector[index] == 1,
        flow_type_code=vfps.flow_type_codes[index],
        water_fraction_type_code=vfps.water_fraction_type_codes[index],
        gas_fraction_type_code=vfps.gas_fraction_type_codes[index],
    )


@numba.njit(cache=True, error_model="numpy")
def compute_well_zero_flow_density(
    workspace: PerforationWorkspace,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
) -> Number:
    """
    Computes the density of a well's column when it flows nothing, as the weights of its
    connections give it. The well indices must be those of the static well.

    :param workspace: The well's perforation workspace.
    :param relevant_oil: Whether oil flows.
    :param relevant_water: Whether water flows.
    :param relevant_gas: Whether gas flows.
    :returns: The density.
    """
    fluids = workspace.connection_fluids
    return compute_zero_flow_density(
        well_indices=workspace.well_indices,
        oil_mobilities=fluids.oil_mobilities,
        water_mobilities=fluids.water_mobilities,
        gas_mobilities=fluids.gas_mobilities,
        oil_densities=fluids.oil_densities,
        water_densities=fluids.water_densities,
        gas_densities=fluids.gas_densities,
        oil_flows=relevant_oil,
        water_flows=relevant_water,
        gas_flows=relevant_gas,
    )


@numba.njit(cache=True, error_model="numpy")
def compute_datum_shift(
    vfps: CompiledVFPTables,
    table_index: Integer,
    reference_depth: Number,
    fluids: ConnectionFluids,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    zero_flow_density: Number,
) -> Number:
    """
    Computes the pressure to add to the bottom-hole pressure at a well's reference depth to get
    the one at a VFP table's datum depth, as `compute_datum_pressure_shift` does.

    :param vfps: The VFP tables in use.
    :param table_index: The position of the well's table among them.
    :param reference_depth: The well's reference depth.
    :param fluids: Reservoir conditions at the well's connections.
    :param connection_oil_rates: Reservoir-condition oil rate at each connection.
    :param connection_water_rates: Reservoir-condition water rate at each connection.
    :param connection_gas_rates: Reservoir-condition gas rate at each connection.
    :param zero_flow_density: Density of the column when nothing flows.
    :returns: The shift, zero if the two depths are the same.
    """
    depth_difference = vfps.datum_depths[table_index] - reference_depth
    if abs(depth_difference) <= DATUM_TOLERANCE:
        return 0.0

    density = compute_flowing_density(
        flowing_fluid=FlowingFluid(
            oil_densities=fluids.oil_densities,
            water_densities=fluids.water_densities,
            gas_densities=fluids.gas_densities,
            zero_flow_density=zero_flow_density,
        ),
        connection_rates=ConnectionRates(
            oil=connection_oil_rates, water=connection_water_rates, gas=connection_gas_rates
        ),
    )
    return (density * vfps.gravities[table_index] * depth_difference) / (
        vfps.hydrostatic_divisors[table_index]
    )


@numba.njit(cache=True, error_model="numpy")
def compute_thp(
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    row: Integer,
    reference_depth: Number,
    reference_pressure: Number,
    rates: PhaseValues,
    surface_rates: PhaseValues,
    is_injector: Boolean,
    fluids: ConnectionFluids,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    zero_flow_density: Number,
) -> Number:
    """
    Returns the tubing head pressure of a well whose bottom-hole pressure is `reference_pressure`,
    as `compute_tubing_head_pressure` does: through the well's VFP table if it has one, else by
    marching up its tubing with its tubing fluid table if it has one, else with its correlation
    and surface sample.

    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row. It must have a VFP table or a wellbore model.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param reference_pressure: The bottom-hole pressure at that datum.
    :param rates: The well's reservoir-condition phase rates (read by a correlation).
    :param surface_rates: The well's surface-condition phase rates (read by a VFP table and a
        tubing fluid table).
    :param is_injector: Whether the well is an injector.
    :param fluids: Reservoir conditions at the well's connections.
    :param connection_oil_rates: Reservoir-condition oil rate at each connection, at
        `reference_pressure` (read by a VFP table whose datum depth differs from the reference).
    :param connection_water_rates: Reservoir-condition water rate at each connection.
    :param connection_gas_rates: Reservoir-condition gas rate at each connection.
    :param zero_flow_density: Density of the column when nothing flows, for a VFP table or a
        tubing fluid table.
    :returns: The tubing head pressure, `NaN` if a VFP table does not give one.
    """
    tag = wellbores.tags[row]
    if tag < 0:
        table_index = vfps.well_indices[row]
        shift = compute_datum_shift(
            vfps=vfps,
            table_index=table_index,
            reference_depth=reference_depth,
            fluids=fluids,
            connection_oil_rates=connection_oil_rates,
            connection_water_rates=connection_water_rates,
            connection_gas_rates=connection_gas_rates,
            zero_flow_density=zero_flow_density,
        )
        grid = get_vfp_grid(vfps=vfps, index=table_index)
        flow_rate, water_fraction, gas_fraction = get_lookup_variables_from_grid(
            grid=grid,
            oil_rate=surface_rates.oil,
            water_rate=surface_rates.water,
            gas_rate=surface_rates.gas,
        )
        return get_thp_from_grid(
            grid=grid,
            flow_rate=flow_rate,
            bhp=reference_pressure + shift,
            water_fraction=water_fraction,
            gas_fraction=gas_fraction,
            artificial_lift_quantity=vfps.well_artificial_lift_quantities[row],
        )

    index = wellbores.indices[row]
    table_index = tubing_fluids.well_indices[row]
    if table_index >= 0:
        table = get_tubing_fluid_table(tables=tubing_fluids, index=table_index)
        if tag == HOMOGENEOUS:
            return thp_from_table_homogeneous(
                model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                surface_rates=surface_rates,
                tubing_fluid_table=table,
                is_injector=is_injector,
                static_density=zero_flow_density,
            )
        if tag == BEGGS_AND_BRILL:
            return thp_from_table_beggs_and_brill(
                model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                surface_rates=surface_rates,
                tubing_fluid_table=table,
                is_injector=is_injector,
                static_density=zero_flow_density,
            )
        if tag == HAGEDORN_BROWN:
            return thp_from_table_hagedorn_brown(
                model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                surface_rates=surface_rates,
                tubing_fluid_table=table,
                is_injector=is_injector,
                static_density=zero_flow_density,
            )
        if tag == GRAY:
            return thp_from_table_gray(
                model=wellbores.gray[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                surface_rates=surface_rates,
                tubing_fluid_table=table,
                is_injector=is_injector,
                static_density=zero_flow_density,
            )
        return thp_from_table_woldesemayat_ghajar(
            model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            surface_rates=surface_rates,
            tubing_fluid_table=table,
            is_injector=is_injector,
            static_density=zero_flow_density,
        )

    sample = get_surface_sample(samples=surface_samples, row=row)
    if tag == HOMOGENEOUS:
        return thp_homogeneous(
            model=wellbores.homogeneous[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    if tag == BEGGS_AND_BRILL:
        return thp_beggs_and_brill(
            model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    if tag == HAGEDORN_BROWN:
        return thp_hagedorn_brown(
            model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    if tag == GRAY:
        return thp_gray(
            model=wellbores.gray[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    return thp_woldesemayat_ghajar(
        model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
        reference_depth=reference_depth,
        reference_pressure=reference_pressure,
        rates=rates,
        surface_sample=sample,
        is_injector=is_injector,
    )


@numba.njit(cache=True, error_model="numpy")
def get_tubing_diameter(wellbores: CompiledWellbores, row: Integer) -> Number:
    """
    :param wellbores: The correlation of every well.
    :param row: The well's row. It must have a wellbore model.
    :returns: The inner diameter of the well's tubing.
    """
    tag = wellbores.tags[row]
    index = wellbores.indices[row]
    if tag == HOMOGENEOUS:
        return wellbores.homogeneous[index].tubing_inner_diameter  # type: ignore[arg-type]
    if tag == BEGGS_AND_BRILL:
        return wellbores.beggs_and_brill[index].tubing_inner_diameter  # type: ignore[arg-type]
    if tag == HAGEDORN_BROWN:
        return wellbores.hagedorn_brown[index].tubing_inner_diameter  # type: ignore[arg-type]
    if tag == GRAY:
        return wellbores.gray[index].tubing_inner_diameter  # type: ignore[arg-type]
    return wellbores.woldesemayat_ghajar[index].tubing_inner_diameter  # type: ignore[arg-type]


@numba.njit(cache=True, error_model="numpy")
def classify_thp_failure(
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    tubing_fluids: CompiledTubingFluidTables,
    row: Integer,
    rates: PhaseValues,
    zero_flow_density: Number,
) -> Integer:
    """
    Says why a correlation gave a tubing head pressure that is not finite, from the first of
    these that fits: the tubing diameter is not positive, nothing flows and nothing gives the
    density of the column, the surface sample lacks the density, the viscosity or (for a
    two-phase correlation) the surface tension the correlation needs, or none of these. Called
    only for a value that is not finite, so a good solve pays nothing for it.

    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param row: The well's row. It must have a wellbore model.
    :param rates: The reservoir-condition phase rates the tubing head pressure was asked for.
    :param zero_flow_density: Density of the column when nothing flows, for a tubing fluid table.
    :returns: The failure code: `INVALID_TUBING_DIAMETER`, `MISSING_COLUMN_DENSITY`,
        `MISSING_SURFACE_DENSITY`, `MISSING_SURFACE_VISCOSITY`, `MISSING_SURFACE_TENSION`, or
        `NON_FINITE_PRESSURE` for what is left.
    """
    if not get_tubing_diameter(wellbores=wellbores, row=row) > 0.0:
        return INVALID_TUBING_DIAMETER

    no_flow = rates.oil + rates.water + rates.gas == 0.0
    if tubing_fluids.well_indices[row] >= 0:
        if no_flow and math.isnan(zero_flow_density):
            return MISSING_COLUMN_DENSITY
        return NON_FINITE_PRESSURE

    if no_flow:
        if math.isnan(surface_samples.density[row]):
            return MISSING_COLUMN_DENSITY
        return NON_FINITE_PRESSURE

    two_phase = wellbores.tags[row] != HOMOGENEOUS
    oil_density = surface_samples.oil_density[row]
    water_density = surface_samples.water_density[row]
    gas_density = surface_samples.gas_density[row]
    oil_viscosity = surface_samples.oil_viscosity[row]
    water_viscosity = surface_samples.water_viscosity[row]
    gas_viscosity = surface_samples.gas_viscosity[row]
    if two_phase:
        if math.isnan(oil_density) or math.isnan(water_density) or math.isnan(gas_density):
            return MISSING_SURFACE_DENSITY
        if math.isnan(oil_viscosity) or math.isnan(water_viscosity) or math.isnan(gas_viscosity):
            return MISSING_SURFACE_VISCOSITY
        if math.isnan(surface_samples.gas_liquid_surface_tension[row]):
            return MISSING_SURFACE_TENSION
        return NON_FINITE_PRESSURE

    # A phase that does not flow adds nothing to the mixture, whatever its property
    if math.isnan(surface_samples.density[row]) and (
        (rates.oil != 0.0 and math.isnan(oil_density))
        or (rates.water != 0.0 and math.isnan(water_density))
        or (rates.gas != 0.0 and math.isnan(gas_density))
    ):
        return MISSING_SURFACE_DENSITY

    if math.isnan(surface_samples.viscosity[row]) and (
        (rates.oil != 0.0 and math.isnan(oil_viscosity))
        or (rates.water != 0.0 and math.isnan(water_viscosity))
        or (rates.gas != 0.0 and math.isnan(gas_viscosity))
    ):
        return MISSING_SURFACE_VISCOSITY
    return NON_FINITE_PRESSURE


class CompiledHeads(typing.NamedTuple):
    """
    What the weight of each well's column between its reference depth and its connections is
    worked out from, besides the rates and fluids of the step. It holds the wells' geometry and
    correlations, laid out by the flowing connections, and is kept while they stay as they were.
    """

    wellbores: CompiledWellbores
    """The correlation of every well."""

    tubing_fluids: CompiledTubingFluidTables
    """
    The tubing fluid table of every well: that of its correlation, or, for a well with none, the
    one its hydrostatic column is weighed with.
    """

    reference_depths: NumberArray[OneDimension]
    """Per well, its reference depth, in double precision."""

    reference_measured_depths: NumberArray[OneDimension]
    """Per well, the measured depth along its bore of its reference depth."""

    is_injector: IntArray[OneDimension]
    """Per well, `1` for an injector."""

    branch_offsets: IntArray[OneDimension]
    """Per well, where its laterals start in the arrays below. One extra entry."""

    branch_numbers: IntArray[OneDimension]
    """The deck branch number of each lateral."""

    branch_parents: IntArray[OneDimension]
    """The branch each lateral leaves."""

    junction_measured_depths: NumberArray[OneDimension]
    """Measured depth on its parent branch at which each lateral leaves it."""

    junction_depths: NumberArray[OneDimension]
    """True vertical depth at which each lateral leaves its parent branch."""

    depths: NumberArray[OneDimension]
    """Vertical depth of each flowing connection, in double precision."""

    measured_depths: NumberArray[OneDimension]
    """Measured depth of each flowing connection, in double precision."""

    branch_indices: IntArray[OneDimension]
    """The branch each flowing connection is on."""

    oil_rates: NumberArray[OneDimension]
    """Scratch, one entry per flowing connection: its oil rate, a rate that is not known as none."""

    water_rates: NumberArray[OneDimension]
    """Scratch, as `oil_rates`, for water."""

    gas_rates: NumberArray[OneDimension]
    """Scratch, as `oil_rates`, for gas."""

    statuses: IntArray[OneDimension]
    """
    Per well, what the kernel did: `NOT_ATTEMPTED` if the well holds no head, `RESOLVED`, or a
    failure code. Written by the kernel.
    """

    details: NumberArray[TwoDimensions]
    """Per well, the numbers that explain a failure, as `raise_well_failures` reads them."""


def build_compiled_heads(
    *,
    compiled_system: typing.Any,
    flowing_rows: IntArray[OneDimension],
    wellbore_models: typing.Sequence[typing.Any],
    column_fluids: typing.Sequence[TubingFluidTable | None] | None = None,
) -> CompiledHeads:
    """
    Lays out what the column heads are worked out from, for the flowing connections as they are.

    :param compiled_system: The compiled well system.
    :param flowing_rows: The row in the per-connection arrays of the system of each flowing
        connection, well after well.
    :param wellbore_models: Per well, its `WellBoreModel`, `None` for a well with none.
    :param column_fluids: Per well, the fluids against pressure that the hydrostatic column of a
        well with no `WellBoreModel` is weighed with. A well without them is weighed at the
        pressure of the connected cells.
    :returns: The inputs.
    """
    perforations = compiled_system.perforations
    n_wells = len(compiled_system.names)
    return CompiledHeads(
        wellbores=build_compiled_wellbores(wellbore_models=list(wellbore_models)),
        tubing_fluids=build_compiled_fluid_tables(
            wellbore_models=list(wellbore_models), column_fluids=column_fluids
        ),
        reference_depths=np.asarray(compiled_system.reference_depths, dtype=np.float64),  # type: ignore[arg-type]
        reference_measured_depths=np.asarray(  # type: ignore[arg-type]
            compiled_system.reference_measured_depths, dtype=np.float64
        ),
        is_injector=(compiled_system.well_kinds == INJECTOR_KIND).astype(np.int64),
        branch_offsets=np.asarray(compiled_system.branch_offsets, dtype=np.int64),  # type: ignore[arg-type]
        branch_numbers=np.asarray(compiled_system.branch_numbers, dtype=np.int64),  # type: ignore[arg-type]
        branch_parents=np.asarray(compiled_system.branch_parents, dtype=np.int64),  # type: ignore[arg-type]
        junction_measured_depths=np.asarray(  # type: ignore[arg-type]
            compiled_system.junction_measured_depths, dtype=np.float64
        ),
        junction_depths=np.asarray(compiled_system.junction_depths, dtype=np.float64),  # type: ignore[arg-type]
        depths=np.asarray(perforations.representative_depths[flowing_rows], dtype=np.float64),  # type: ignore[arg-type]
        measured_depths=np.asarray(  # type: ignore[arg-type]
            perforations.representative_measured_depths[flowing_rows], dtype=np.float64
        ),
        branch_indices=np.asarray(perforations.branch_indices[flowing_rows], dtype=np.int64),  # type: ignore[arg-type]
        oil_rates=np.zeros(len(flowing_rows), dtype=np.float64),
        water_rates=np.zeros(len(flowing_rows), dtype=np.float64),
        gas_rates=np.zeros(len(flowing_rows), dtype=np.float64),
        statuses=np.zeros(n_wells, dtype=np.int64),
        details=np.zeros((n_wells, DETAIL_COLUMNS), dtype=np.float64),
    )


@numba.njit(cache=True, error_model="numpy")
def pairwise_mean(values: NumberArray[OneDimension]) -> Number:
    """
    Averages values by summing them in pairs, in the order `numpy` sums a contiguous array, so
    that the result has the same bits as `numpy.mean` of it.

    :param values: The values. At least one.
    :returns: Their mean.
    """
    return pairwise_sum(values=values, start=0, count=values.shape[0]) / values.shape[0]


@numba.njit(cache=True, error_model="numpy")
def sum_block(values: NumberArray[OneDimension], start: Integer, count: Integer) -> Number:
    """
    Sums up to a hundred and twenty eight values from `start` as `numpy` does: in order below
    eight, and in eight running sums above.

    :param values: The values.
    :param start: Where the sum starts.
    :param count: How many values to sum, at most 128.
    :returns: Their sum.
    """
    if count < 8:
        total = 0.0
        for index in range(count):
            total += values[start + index]
        return total

    r0 = values[start]
    r1 = values[start + 1]
    r2 = values[start + 2]
    r3 = values[start + 3]
    r4 = values[start + 4]
    r5 = values[start + 5]
    r6 = values[start + 6]
    r7 = values[start + 7]
    index = 8
    while index < count - (count % 8):
        r0 += values[start + index]
        r1 += values[start + index + 1]
        r2 += values[start + index + 2]
        r3 += values[start + index + 3]
        r4 += values[start + index + 4]
        r5 += values[start + index + 5]
        r6 += values[start + index + 6]
        r7 += values[start + index + 7]
        index += 8

    total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while index < count:
        total += values[start + index]
        index += 1
    return total


@numba.njit(cache=True, error_model="numpy")
def pairwise_sum(values: NumberArray[OneDimension], start: Integer, count: Integer) -> Number:
    """
    Sums `count` values from `start` as `numpy` sums a contiguous array: in order below eight, in
    eight running sums up to one hundred and twenty eight, and by halves above. The halves are
    walked with a stack of their own and no recursion, so that the kernel has one compiled form.

    :param values: The values.
    :param start: Where the sum starts.
    :param count: How many values to sum.
    :returns: Their sum.
    """
    if count <= 128:
        return sum_block(values=values, start=start, count=count)

    # Each level at least halves its count, so a few dozen levels cover any array
    starts = np.empty(64, dtype=np.int64)
    counts = np.empty(64, dtype=np.int64)
    lefts = np.empty(64, dtype=np.float64)
    stages = np.zeros(64, dtype=np.int8)
    depth = 0
    starts[0] = start
    counts[0] = count
    while True:
        level_count = counts[depth]
        if level_count > 128:
            half = level_count // 2
            half -= half % 8
            stages[depth] = 0
            starts[depth + 1] = starts[depth]
            counts[depth + 1] = half
            depth += 1
            continue

        result = sum_block(values=values, start=starts[depth], count=level_count)
        while True:
            if depth == 0:
                return result
            depth -= 1
            if stages[depth] == 0:
                lefts[depth] = result
                stages[depth] = 1
                half = counts[depth] // 2
                half -= half % 8
                starts[depth + 1] = starts[depth] + half
                counts[depth + 1] = counts[depth] - half
                depth += 1
                break
            result = lefts[depth] + result


@numba.njit(cache=True, error_model="numpy")
def compute_heads_kernel(
    heads_inputs: CompiledHeads,
    flowing_offsets: IntArray[OneDimension],
    flowing_rows: IntArray[OneDimension],
    fluids: ConnectionFluids,
    bhps: NumberArray[OneDimension],
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    hydrostatic: Boolean,
    pressure_per_density_and_depth: Number,
    heads: NumberArray[OneDimension],
) -> Integer:
    """
    Works out the weight of the fluid between each well's reference depth and its connections,
    from the connection rates and fluids as they are now, one well after another.

    A well with a wellbore model holds the model's own walk, friction included, taken from the
    bottom-hole pressure it had, or the mean pressure of its connections' cells if it has none
    yet, less that pressure. A well without a model holds the hydrostatic column if `hydrostatic`,
    weighed at the pressure in the wellbore if it has a fluid table and at that of the cells if
    not, and no head otherwise, as does a well with no flowing connection. A rate that is not known
    counts as none. A well whose head is not finite has none and a failure code in
    `heads_inputs.statuses`.

    :param heads_inputs: The wells' geometry and correlations, and the scratch and the statuses.
    :param flowing_offsets: Per well, where its flowing connections start. One extra entry.
    :param flowing_rows: The perforation row of each flowing connection.
    :param fluids: Reservoir conditions at the flowing connections, well after well.
    :param bhps: Per well, the bottom-hole pressure it had, `NaN` if none yet.
    :param oil_rates: The oil rate of every perforation of every well.
    :param water_rates: The water rate of every perforation of every well.
    :param gas_rates: The gas rate of every perforation of every well.
    :param hydrostatic: Whether a well without a model holds the hydrostatic column.
    :param pressure_per_density_and_depth: The pressure of a column of density one and depth one.
    :param heads: Written, the head of each flowing connection. Zero where there is none.
    :returns: How many wells failed.
    """
    inputs = heads_inputs
    wellbores = inputs.wellbores
    failed = 0
    heads[: flowing_offsets[-1]] = 0.0
    for row in range(inputs.statuses.shape[0]):
        start = flowing_offsets[row]
        stop = flowing_offsets[row + 1]
        tag = wellbores.tags[row]
        has_model = tag >= 0
        if stop <= start or not (has_model or hydrostatic):
            inputs.statuses[row] = NOT_ATTEMPTED
            continue

        for index in range(start, stop):
            perforation = flowing_rows[index]
            oil = oil_rates[perforation]
            water = water_rates[perforation]
            gas = gas_rates[perforation]
            inputs.oil_rates[index] = 0.0 if math.isnan(oil) else oil
            inputs.water_rates[index] = 0.0 if math.isnan(water) else water
            inputs.gas_rates[index] = 0.0 if math.isnan(gas) else gas

        # A well that was never solved has no pressure yet, so the cells' mean stands in for it
        reference_pressure = 0.0
        table_index = inputs.tubing_fluids.well_indices[row]
        if has_model or table_index >= 0:
            reference_pressure = bhps[row]
            if not math.isfinite(reference_pressure):
                reference_pressure = pairwise_mean(values=fluids.pressures[start:stop])  # type: ignore[arg-type]

        first = inputs.branch_offsets[row]
        last = inputs.branch_offsets[row + 1]
        # A well with only a main bore has no laterals, and no branch is read
        tree = BranchTree(
            branch_indices=inputs.branch_indices[start:stop]  # type: ignore[arg-type]
            if last > first
            else inputs.branch_indices[start:start],
            branch_numbers=inputs.branch_numbers[first:last],  # type: ignore[arg-type]
            branch_parents=inputs.branch_parents[first:last],  # type: ignore[arg-type]
            junction_measured_depths=inputs.junction_measured_depths[first:last],  # type: ignore[arg-type]
            junction_depths=inputs.junction_depths[first:last],  # type: ignore[arg-type]
        )
        well_fluids = slice_connection_fluids(fluids=fluids, start=start, stop=stop)
        well_heads = heads[start:stop]
        reference_depth = inputs.reference_depths[row]
        reference_measured_depth = inputs.reference_measured_depths[row]
        is_injector = inputs.is_injector[row] == 1
        oil_slice = inputs.oil_rates[start:stop]
        water_slice = inputs.water_rates[start:stop]
        gas_slice = inputs.gas_rates[start:stop]
        depths = inputs.depths[start:stop]
        measured_depths = inputs.measured_depths[start:stop]
        if not has_model and table_index >= 0:
            walk_hydrostatic_pressures_from_table(
                reference_depth=reference_depth,
                reference_measured_depth=reference_measured_depth,
                reference_pressure=reference_pressure,
                representative_depths=depths,  # type: ignore[arg-type]
                representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                connection_fluids=well_fluids,
                connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                connection_water_rates=water_slice,  # type: ignore[arg-type]
                connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                tubing_fluid_table=get_tubing_fluid_table(
                    tables=inputs.tubing_fluids, index=table_index
                ),
                is_injector=is_injector,
                branches=tree,
                pressure_per_density_and_depth=pressure_per_density_and_depth,
                pressures=well_heads,  # type: ignore[arg-type]
            )
        elif not has_model:
            walk_hydrostatic_pressures(
                reference_depth=reference_depth,
                reference_measured_depth=reference_measured_depth,
                reference_pressure=reference_pressure,
                representative_depths=depths,  # type: ignore[arg-type]
                representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                connection_fluids=well_fluids,
                connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                connection_water_rates=water_slice,  # type: ignore[arg-type]
                connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                branches=tree,
                pressure_per_density_and_depth=pressure_per_density_and_depth,
                pressures=well_heads,  # type: ignore[arg-type]
            )
        else:
            index = wellbores.indices[row]
            scale = wellbores.unit_scales[row]
            if inputs.tubing_fluids.pressures_from_table[row] == 1 and table_index >= 0:
                table = get_tubing_fluid_table(tables=inputs.tubing_fluids, index=table_index)
                if tag == HOMOGENEOUS:
                    walk_homogeneous_from_table(
                        model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                        reference_depth=reference_depth,
                        reference_measured_depth=reference_measured_depth,
                        reference_pressure=reference_pressure,
                        connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                        connection_water_rates=water_slice,  # type: ignore[arg-type]
                        connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                        representative_depths=depths,  # type: ignore[arg-type]
                        representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                        connection_fluids=well_fluids,
                        tubing_fluid_table=table,
                        is_injector=is_injector,
                        branches=tree,
                        pressures=well_heads,  # type: ignore[arg-type]
                    )
                elif tag == BEGGS_AND_BRILL:
                    walk_beggs_and_brill_from_table(
                        model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                        reference_depth=reference_depth,
                        reference_measured_depth=reference_measured_depth,
                        reference_pressure=reference_pressure,
                        connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                        connection_water_rates=water_slice,  # type: ignore[arg-type]
                        connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                        representative_depths=depths,  # type: ignore[arg-type]
                        representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                        connection_fluids=well_fluids,
                        tubing_fluid_table=table,
                        is_injector=is_injector,
                        branches=tree,
                        pressures=well_heads,  # type: ignore[arg-type]
                    )
                elif tag == HAGEDORN_BROWN:
                    walk_hagedorn_brown_from_table(
                        model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                        reference_depth=reference_depth,
                        reference_measured_depth=reference_measured_depth,
                        reference_pressure=reference_pressure,
                        connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                        connection_water_rates=water_slice,  # type: ignore[arg-type]
                        connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                        representative_depths=depths,  # type: ignore[arg-type]
                        representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                        connection_fluids=well_fluids,
                        tubing_fluid_table=table,
                        is_injector=is_injector,
                        branches=tree,
                        pressures=well_heads,  # type: ignore[arg-type]
                    )
                elif tag == GRAY:
                    walk_gray_from_table(
                        model=wellbores.gray[index],  # type: ignore[arg-type]
                        reference_depth=reference_depth,
                        reference_measured_depth=reference_measured_depth,
                        reference_pressure=reference_pressure,
                        connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                        connection_water_rates=water_slice,  # type: ignore[arg-type]
                        connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                        representative_depths=depths,  # type: ignore[arg-type]
                        representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                        connection_fluids=well_fluids,
                        tubing_fluid_table=table,
                        is_injector=is_injector,
                        branches=tree,
                        pressures=well_heads,  # type: ignore[arg-type]
                    )
                else:
                    walk_woldesemayat_ghajar_from_table(
                        model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
                        reference_depth=reference_depth,
                        reference_measured_depth=reference_measured_depth,
                        reference_pressure=reference_pressure,
                        connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                        connection_water_rates=water_slice,  # type: ignore[arg-type]
                        connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                        representative_depths=depths,  # type: ignore[arg-type]
                        representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                        connection_fluids=well_fluids,
                        tubing_fluid_table=table,
                        is_injector=is_injector,
                        branches=tree,
                        pressures=well_heads,  # type: ignore[arg-type]
                    )
            elif tag == HOMOGENEOUS:
                walk_homogeneous(
                    model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                    reference_depth=reference_depth,
                    reference_measured_depth=reference_measured_depth,
                    reference_pressure=reference_pressure,
                    connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                    connection_water_rates=water_slice,  # type: ignore[arg-type]
                    connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                    representative_depths=depths,  # type: ignore[arg-type]
                    representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                    connection_fluids=well_fluids,
                    is_injector=is_injector,
                    hydrostatic_divisor=scale,
                    branches=tree,
                    pressures=well_heads,  # type: ignore[arg-type]
                )
            elif tag == BEGGS_AND_BRILL:
                walk_beggs_and_brill(
                    model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                    reference_depth=reference_depth,
                    reference_measured_depth=reference_measured_depth,
                    reference_pressure=reference_pressure,
                    connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                    connection_water_rates=water_slice,  # type: ignore[arg-type]
                    connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                    representative_depths=depths,  # type: ignore[arg-type]
                    representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                    connection_fluids=well_fluids,
                    is_injector=is_injector,
                    hydrostatic_divisor=scale,
                    branches=tree,
                    pressures=well_heads,  # type: ignore[arg-type]
                )
            elif tag == HAGEDORN_BROWN:
                walk_hagedorn_brown(
                    model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                    reference_depth=reference_depth,
                    reference_measured_depth=reference_measured_depth,
                    reference_pressure=reference_pressure,
                    connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                    connection_water_rates=water_slice,  # type: ignore[arg-type]
                    connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                    representative_depths=depths,  # type: ignore[arg-type]
                    representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                    connection_fluids=well_fluids,
                    is_injector=is_injector,
                    hydrostatic_divisor=scale,
                    branches=tree,
                    pressures=well_heads,  # type: ignore[arg-type]
                )
            elif tag == GRAY:
                walk_gray(
                    model=wellbores.gray[index],  # type: ignore[arg-type]
                    reference_depth=reference_depth,
                    reference_measured_depth=reference_measured_depth,
                    reference_pressure=reference_pressure,
                    connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                    connection_water_rates=water_slice,  # type: ignore[arg-type]
                    connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                    representative_depths=depths,  # type: ignore[arg-type]
                    representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                    connection_fluids=well_fluids,
                    is_injector=is_injector,
                    hydrostatic_divisor=scale,
                    branches=tree,
                    pressures=well_heads,  # type: ignore[arg-type]
                )
            else:
                walk_woldesemayat_ghajar(
                    model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
                    reference_depth=reference_depth,
                    reference_measured_depth=reference_measured_depth,
                    reference_pressure=reference_pressure,
                    connection_oil_rates=oil_slice,  # type: ignore[arg-type]
                    connection_water_rates=water_slice,  # type: ignore[arg-type]
                    connection_gas_rates=gas_slice,  # type: ignore[arg-type]
                    representative_depths=depths,  # type: ignore[arg-type]
                    representative_measured_depths=measured_depths,  # type: ignore[arg-type]
                    connection_fluids=well_fluids,
                    is_injector=is_injector,
                    hydrostatic_divisor=scale,
                    branches=tree,
                    pressures=well_heads,  # type: ignore[arg-type]
                )

        # The pressures a walk from a pressure gave are the column and that pressure together
        for position in range(stop - start):
            well_heads[position] -= reference_pressure

        finite = True
        for position in range(stop - start):
            if not math.isfinite(well_heads[position]):
                finite = False
        if finite:
            inputs.statuses[row] = RESOLVED
            continue

        well_heads[:] = 0.0
        failed += 1
        inputs.statuses[row] = NON_FINITE_PRESSURE
        # No fluid to weigh: a connection whose saturations sum to zero
        for index in range(start, stop):
            if (
                fluids.oil_saturations[index]
                + fluids.water_saturations[index]
                + fluids.gas_saturations[index]
                == 0.0
            ):
                inputs.statuses[row] = NO_SATURATION
    return failed


class FlowingFluid(typing.NamedTuple):
    """What a well's connections hold, characterised well enough to weigh a column of what it flows."""

    oil_densities: NumberArray[OneDimension]
    """Reservoir-condition oil density at each connection."""

    water_densities: NumberArray[OneDimension]
    """Reservoir-condition water density at each connection."""

    gas_densities: NumberArray[OneDimension]
    """Reservoir-condition gas density at each connection."""

    zero_flow_density: Number
    """
    Density of the column when the well flows nothing: each flowing phase's density, weighted by
    that phase's share of the well's total deliverability.
    """


@numba.njit(cache=True, error_model="numpy")
def compute_zero_flow_density(
    well_indices: NumberArray[OneDimension],
    oil_mobilities: NumberArray[OneDimension],
    water_mobilities: NumberArray[OneDimension],
    gas_mobilities: NumberArray[OneDimension],
    oil_densities: NumberArray[OneDimension],
    water_densities: NumberArray[OneDimension],
    gas_densities: NumberArray[OneDimension],
    oil_flows: Boolean,
    water_flows: Boolean,
    gas_flows: Boolean,
) -> Number:
    oil_weights = well_indices * oil_mobilities
    water_weights = well_indices * water_mobilities
    gas_weights = well_indices * gas_mobilities

    oil_total = oil_weights.sum()
    water_total = water_weights.sum()
    gas_total = gas_weights.sum()

    oil_average = (
        np.dot(oil_weights, oil_densities) / oil_total if oil_total > 0.0 else oil_densities.mean()
    )
    water_average = (
        np.dot(water_weights, water_densities) / water_total
        if water_total > 0.0
        else water_densities.mean()
    )
    gas_average = (
        np.dot(gas_weights, gas_densities) / gas_total if gas_total > 0.0 else gas_densities.mean()
    )

    oil_deliverability = oil_total if oil_flows else 0.0
    water_deliverability = water_total if water_flows else 0.0
    gas_deliverability = gas_total if gas_flows else 0.0
    total_deliverability = oil_deliverability + water_deliverability + gas_deliverability

    if total_deliverability > 0.0:
        oil_fraction = oil_deliverability / total_deliverability
        water_fraction = water_deliverability / total_deliverability
        gas_fraction = gas_deliverability / total_deliverability
    else:
        flowing = int(oil_flows) + int(water_flows) + int(gas_flows)
        oil_fraction = 1.0 / flowing if oil_flows else 0.0
        water_fraction = 1.0 / flowing if water_flows else 0.0
        gas_fraction = 1.0 / flowing if gas_flows else 0.0

    return oil_fraction * oil_average + water_fraction * water_average + gas_fraction * gas_average


@numba.njit(cache=True, error_model="numpy")
def compute_flowing_density(
    flowing_fluid: FlowingFluid, connection_rates: ConnectionRates
) -> Number:
    """
    Computes the density of the mixture a well flows as its total mass rate over its total volume rate,
    both at reservoir conditions, summed over every phase at every connection.

    A well flowing nothing is given `flowing_fluid.zero_flow_density`.

    :param flowing_fluid: What the well's connections hold.
    :param connection_rates: Reservoir-condition rate of each phase at each connection.
    :returns: The mixture density.
    """
    oil_rate = np.abs(connection_rates.oil)
    water_rate = np.abs(connection_rates.water)
    gas_rate = np.abs(connection_rates.gas)
    volumetric_rate = oil_rate.sum() + water_rate.sum() + gas_rate.sum()
    if volumetric_rate <= 0.0:
        return flowing_fluid.zero_flow_density

    mass_rate = (
        np.dot(oil_rate, flowing_fluid.oil_densities)
        + np.dot(water_rate, flowing_fluid.water_densities)
        + np.dot(gas_rate, flowing_fluid.gas_densities)
    )
    return mass_rate / volumetric_rate
