"""
What relates a well's bottom-hole pressure to its tubing head pressure, evaluated inside compiled
kernels: a hydraulics correlation, a tubing fluid table or a VFP table.
"""

import numba

from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, PhaseValues
from bores.wells.hydraulics.base import ConnectionFluids, SurfaceSample
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure as thp_beggs_and_brill,
)
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure_from_table as thp_from_table_beggs_and_brill,
)
from bores.wells.hydraulics.gray import compute_tubing_head_pressure as thp_gray
from bores.wells.hydraulics.gray import (
    compute_tubing_head_pressure_from_table as thp_from_table_gray,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure as thp_hagedorn_brown,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure_from_table as thp_from_table_hagedorn_brown,
)
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure as thp_homogeneous,
)
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure_from_table as thp_from_table_homogeneous,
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
from bores.wells.resolution.compiled.common import (
    BEGGS_AND_BRILL,
    GRAY,
    HAGEDORN_BROWN,
    HOMOGENEOUS,
)
from bores.wells.resolution.compiled.inputs import (
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
)
from bores.wells.resolution.tubing import (
    FlowingFluid,
    compute_flowing_density,
    compute_zero_flow_density,
)
from bores.wells.workspace import ConnectionRates, PerforationWorkspace

__all__ = [
    "compute_datum_shift",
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
        oil_density_compressibilities=tables.oil_density_compressibilities[start:stop],  # type: ignore[arg-type]
        oil_formation_volume_factor_compressibilities=(
            tables.oil_formation_volume_factor_compressibilities[start:stop]
        ),  # type: ignore[arg-type]
        oil_viscosity_pressure_coefficients=tables.oil_viscosity_pressure_coefficients[start:stop],  # type: ignore[arg-type]
        highest_bubble_point_pressure=tables.highest_bubble_point_pressures[index],
        oil_surface_density=tables.oil_surface_densities[index],
        gas_surface_density=tables.gas_surface_densities[index],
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
