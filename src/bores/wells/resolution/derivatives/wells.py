"""
The derivatives of many wells in one compiled pass, spread across threads.

`compute_wells_derivatives` takes every well in effect in one call that runs the kernels well after
well, together with the response of the well's bottom-hole pressure to its cells
(the response of the solver). A well that is shut, stopped, held to a rate of zero, held
to a tubing head pressure, or has a VFP table or tubing fluid tables is taken like any other. A
well whose derivatives are not finite gets the code `NON_FINITE_DERIVATIVE` in its status, and the
pass raises it after every well is written.
"""

import math
import typing

import numba
import numpy as np

from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)
from bores.wells.hydraulics.base import (
    CONNECTION_FLUID_FIELD_COUNT,
    BranchTree,
    ConnectionDerivatives,
    ConnectionFluids,
)
from bores.wells.resolution.controls import (
    GAS_QUANTITY,
    INJECTOR_KIND,
    LIMIT_BHP,
    LIMIT_DRAWDOWN,
    QUANTITY_RESERVOIR_RATE,
    QUANTITY_SURFACE_RATE,
    QUANTITY_THP,
    get_control_quantity,
    get_injected_phases,
    get_weight,
)
from bores.wells.resolution.derivatives.connections import (
    compute_connection_partials,
    convert_to_surface,
    solve_rate_derivatives_by_pressure,
    write_well_derivatives,
)
from bores.wells.resolution.derivatives.thp import (
    CompiledDerivativeOutputs,
    ThpProbe,
    differentiate_thp,
)
from bores.wells.resolution.status import (
    FIRST_FAILURE_CODE,
    NON_FINITE_DERIVATIVE,
    RESOLVED,
    UNEXPECTED_FAILURE,
    raise_well_failures,
)
from bores.wells.resolution.sweep.inputs import (
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
    slice_connection_fluids,
)
from bores.wells.resolution.sweep.plan import (
    WellPass,
    WellPlan,
    get_thread_order,
    refresh_well_targets,
)
from bores.wells.resolution.tubing.heads import (
    compute_well_zero_flow_density,
)
from bores.wells.runtime.compile import UNSET_INT, CompiledWellSystem
from bores.wells.runtime.workspace import (
    DerivativeScratch,
    PerforationWorkspace,
    WellsWorkspace,
    apply_connection_factor_corrections,
    build_thread_derivative_scratch,
)

__all__ = [
    "compute_wells_derivatives",
    "compute_wells_derivatives_kernel",
    "stack_connection_derivatives",
]


@numba.njit(cache=True, error_model="numpy")
def compute_response_of_well(
    row: Integer,
    code: Integer,
    weight_oil: Number,
    weight_water: Number,
    weight_gas: Number,
    inputs: CompiledWellInputs,
    derivative_outputs: CompiledDerivativeOutputs,
    ceiling_dx: NumberArray[TwoDimensions],
) -> None:
    """
    Fills the response of one well's bottom-hole pressure to its cells: `-dr/dx / dr/dbhp` for the control `r` the well is held to, a rate or its tubing head
    pressure.

    :param row: The well's row.
    :param code: What the well is held to, `get_control_quantity`.
    :param weight_oil: Weight of the oil rate in a rate control.
    :param weight_water: Weight of the water rate in a rate control.
    :param weight_gas: Weight of the gas rate in a rate control.
    :param inputs: What is read about every well.
    :param derivative_outputs: Where the derivatives are, and where the response is written.
    :param ceiling_dx: Shape `(connections, 3)`, how the rate a drawdown limit holds the well to
        changes with the cell of each connection, or no rows when the well is not held to one. The
        target then moves with the cells as the rate does.
    """
    start = inputs.perforation_offsets[row]
    stop = inputs.perforation_offsets[row + 1]
    has_ceiling = ceiling_dx.shape[0] > 0
    response = derivative_outputs.bhp_response
    for index in range(start, stop):
        for slot in range(3):
            response[index, slot] = 0.0

    if code != QUANTITY_RESERVOIR_RATE and code != QUANTITY_SURFACE_RATE and code != QUANTITY_THP:
        return

    if code == QUANTITY_THP:
        dr_dbhp = derivative_outputs.dthp_dbhp[row]
    elif code == QUANTITY_RESERVOIR_RATE:
        dr_dbhp = (
            weight_oil * derivative_outputs.dq_dbhp_well[row, 0]
            + weight_water * derivative_outputs.dq_dbhp_well[row, 1]
            + weight_gas * derivative_outputs.dq_dbhp_well[row, 2]
        )
    else:
        dr_dbhp = (
            weight_oil * derivative_outputs.dqs_dbhp_well[row, 0]
            + weight_water * derivative_outputs.dqs_dbhp_well[row, 1]
            + weight_gas * derivative_outputs.dqs_dbhp_well[row, 2]
        )

    if dr_dbhp == 0.0:
        return

    for index in range(start, stop):
        for slot in range(3):
            if code == QUANTITY_THP:
                dr_dx = derivative_outputs.dthp_dx[index, slot]
            elif code == QUANTITY_RESERVOIR_RATE:
                dr_dx = (
                    weight_oil * derivative_outputs.dq_dx_well[index, 0, slot]
                    + weight_water * derivative_outputs.dq_dx_well[index, 1, slot]
                    + weight_gas * derivative_outputs.dq_dx_well[index, 2, slot]
                )
            else:
                dr_dx = (
                    weight_oil * derivative_outputs.dqs_dx_well[index, 0, slot]
                    + weight_water * derivative_outputs.dqs_dx_well[index, 1, slot]
                    + weight_gas * derivative_outputs.dqs_dx_well[index, 2, slot]
                )
            if has_ceiling:
                dr_dx -= ceiling_dx[index - start, slot]
            value = -dr_dx / dr_dbhp
            response[index, slot] = value if math.isfinite(value) else 0.0


@numba.njit(cache=True, error_model="numpy")
def differentiate_drawdown_ceiling(
    row: Integer,
    count: Integer,
    cell: ConnectionFluids,
    derivatives: ConnectionDerivatives,
    flowing_rows: IntArray[OneDimension],
    static_well_indices: NumberArray[OneDimension],
    inputs: CompiledWellInputs,
    limit_row: Integer,
    radial_flow_constant: Number,
    stb_to_volume_factor: Number,
) -> NumberArray[TwoDimensions]:
    """
    Differentiates the rate a drawdown limit holds a producer to, the limit times the surface
    productivity `get_surface_productivity`, against the cell of each connection.

    :param row: The well's row.
    :param count: Number of flowing connections.
    :param cell: The fluids of the flowing connections.
    :param derivatives: How those fluids change with their cells.
    :param flowing_rows: The flowing connections' rows in the compiled system.
    :param static_well_indices: The flowing connections' well indices at zero rate.
    :param inputs: What is read about every well.
    :param limit_row: The drawdown limit that holds the well.
    :param radial_flow_constant: The constant in the radial flow equation.
    :param stb_to_volume_factor: What turns a stock-tank barrel into the volume unit.
    :returns: Shape `(connections, 3)` with a row for each of the well's compiled connections.
    """
    start = inputs.perforation_offsets[row]
    stop = inputs.perforation_offsets[row + 1]
    ceiling_dx = np.zeros((stop - start, 3))
    is_gas = inputs.limit_quantities[limit_row] == GAS_QUANTITY
    limit = inputs.limit_max_values[limit_row]
    for index in range(count):
        factor = radial_flow_constant * static_well_indices[index] * limit
        oil_scale = 1.0 / (cell.oil_formation_volume_factors[index] * stb_to_volume_factor)
        water_scale = 1.0 / (cell.water_formation_volume_factors[index] * stb_to_volume_factor)
        gas_scale = 1.0 / cell.gas_formation_volume_factors[index]
        oil = cell.oil_mobilities[index] * oil_scale
        water = cell.water_mobilities[index] * water_scale
        gas = cell.gas_mobilities[index] * gas_scale
        local = flowing_rows[index] - start
        for unknown in range(3):
            d_oil = (
                derivatives.dʎ_dx[index, 0, unknown]
                - cell.oil_mobilities[index]
                * derivatives.db_dx[index, 0, unknown]
                / cell.oil_formation_volume_factors[index]
            ) * oil_scale
            d_water = (
                derivatives.dʎ_dx[index, 1, unknown]
                - cell.water_mobilities[index]
                * derivatives.db_dx[index, 1, unknown]
                / cell.water_formation_volume_factors[index]
            ) * water_scale
            d_gas = (
                derivatives.dʎ_dx[index, 2, unknown]
                - cell.gas_mobilities[index]
                * derivatives.db_dx[index, 2, unknown]
                / cell.gas_formation_volume_factors[index]
            ) * gas_scale
            if is_gas:
                d_mobility = (
                    d_gas
                    + d_oil * cell.solution_gas_oil_ratios[index]
                    + oil * derivatives.dr_dx[index, 0, unknown]
                    + d_water * cell.solution_gas_water_ratios[index]
                    + water * derivatives.dr_dx[index, 2, unknown]
                )
            else:
                d_mobility = (
                    d_oil
                    + d_water
                    + d_gas
                    * (
                        cell.vaporized_oil_gas_ratios[index]
                        + cell.vaporized_water_gas_ratios[index]
                    )
                    + gas
                    * (derivatives.dr_dx[index, 1, unknown] + derivatives.dr_dx[index, 3, unknown])
                )
            ceiling_dx[local, unknown] = factor * d_mobility
    return ceiling_dx


@numba.njit(cache=True, error_model="numpy")
def copy_fluids(cell: ConnectionFluids, out: NumberArray[TwoDimensions]) -> ConnectionFluids:
    """
    Copies the fluids of a well's connections into the rows of a buffer, one row for each field in
    the order of `ConnectionFluids`.

    :param cell: The fluids of the well's connections.
    :param out: Shape `(CONNECTION_FLUID_FIELD_COUNT, count)`, written.
    :returns: The fluids as views of the rows of `out`.
    """
    out[0] = cell.pressures
    out[1] = cell.gas_liquid_surface_tensions
    out[2] = cell.oil_densities
    out[3] = cell.water_densities
    out[4] = cell.gas_densities
    out[5] = cell.oil_viscosities
    out[6] = cell.water_viscosities
    out[7] = cell.gas_viscosities
    out[8] = cell.oil_saturations
    out[9] = cell.water_saturations
    out[10] = cell.gas_saturations
    out[11] = cell.oil_mobilities
    out[12] = cell.water_mobilities
    out[13] = cell.gas_mobilities
    out[14] = cell.oil_formation_volume_factors
    out[15] = cell.water_formation_volume_factors
    out[16] = cell.gas_formation_volume_factors
    out[17] = cell.solution_gas_oil_ratios
    out[18] = cell.vaporized_oil_gas_ratios
    out[19] = cell.solution_gas_water_ratios
    out[20] = cell.vaporized_water_gas_ratios
    return ConnectionFluids(
        pressures=out[0],
        gas_liquid_surface_tensions=out[1],
        oil_densities=out[2],
        water_densities=out[3],
        gas_densities=out[4],
        oil_viscosities=out[5],
        water_viscosities=out[6],
        gas_viscosities=out[7],
        oil_saturations=out[8],
        water_saturations=out[9],
        gas_saturations=out[10],
        oil_mobilities=out[11],
        water_mobilities=out[12],
        gas_mobilities=out[13],
        oil_formation_volume_factors=out[14],
        water_formation_volume_factors=out[15],
        gas_formation_volume_factors=out[16],
        solution_gas_oil_ratios=out[17],
        vaporized_oil_gas_ratios=out[18],
        solution_gas_water_ratios=out[19],
        vaporized_water_gas_ratios=out[20],
    )


@numba.njit(cache=True, error_model="numpy")
def get_thread_scratch(block: DerivativeScratch, thread: Integer) -> DerivativeScratch:
    """
    Gives one thread its buffers out of the block of every thread's.

    :param block: Buffers of shape `(thread_count, entries)`, `build_thread_derivative_scratch`.
    :param thread: The thread's id, below the thread count the block was built for.
    :returns: The thread's own buffers, views of the block.
    """
    return DerivativeScratch(
        oil_rates=block.oil_rates[thread],
        water_rates=block.water_rates[thread],
        gas_rates=block.gas_rates[thread],
        connection_pressures=block.connection_pressures[thread],
        well_indices=block.well_indices[thread],
        dpc_dq=block.dpc_dq[thread],
        dpc_dbhp=block.dpc_dbhp[thread],
        dpc_dx=block.dpc_dx[thread],
        fluids=block.fluids[thread],
        dq_dpc=block.dq_dpc[thread],
        dq_dx_direct=block.dq_dx_direct[thread],
        dq_dqg=block.dq_dqg[thread],
        dq_dstream=block.dq_dstream[thread],
        dstream_dq=block.dstream_dq[thread],
        dstream_dx=block.dstream_dx[thread],
        stream_dpc=block.stream_dpc[thread],
        stream_dcells=block.stream_dcells[thread],
        stream_total=block.stream_total[thread],
        system=block.system[thread],
        right_hand_side=block.right_hand_side[thread],
        dq_dx=block.dq_dx[thread],
        dq_dbhp=block.dq_dbhp[thread],
        dqs_dx=block.dqs_dx[thread],
        dqs_dbhp=block.dqs_dbhp[thread],
    )


@numba.njit(cache=True, error_model="numpy")
def differentiate_well(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    settings: CompiledSettings,
    fluids: ConnectionFluids,
    all_derivatives: ConnectionDerivatives,
    outputs: CompiledWellOutputs,
    derivative_outputs: CompiledDerivativeOutputs,
    scratch: DerivativeScratch,
) -> Integer:
    """
    Computes one resolved well's derivatives and the response of its bottom-hole pressure, for a
    well that is open. A well held to its tubing head pressure also gets that pressure's
    derivatives.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation and tubing fluid table of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param settings: Numbers shared by every well.
    :param fluids: Stacked reservoir conditions at the connections of every well.
    :param all_derivatives: Stacked derivatives of those conditions.
    :param outputs: The resolved wells.
    :param derivative_outputs: Where the derivatives and the response are written.
    :param scratch: The thread's buffers, of at least the well's connections.
    :returns: `RESOLVED`, or `NON_FINITE_DERIVATIVE` if the derivatives of the connection rates
        are not finite, in which case none are written for the well.
    """
    start = inputs.perforation_offsets[row]
    stop = inputs.perforation_offsets[row + 1]
    flowing_start = inputs.flowing_offsets[row]
    flowing_stop = inputs.flowing_offsets[row + 1]
    count = flowing_stop - flowing_start
    flowing_rows = inputs.flowing_rows[flowing_start:flowing_stop]
    block_start = derivative_outputs.derivative_offsets[row]
    block_stop = derivative_outputs.derivative_offsets[row + 1]
    bhp = outputs.bhps[row]
    if math.isnan(bhp) or outputs.economic_shutins[row]:
        derivative_outputs.dq_dx_connection[block_start:block_stop] = 0.0
        derivative_outputs.dqs_dx_connection[block_start:block_stop] = 0.0
        derivative_outputs.dq_dbhp_connection[start:stop] = 0.0
        derivative_outputs.dqs_dbhp_connection[start:stop] = 0.0
        derivative_outputs.dq_dx_well[start:stop] = 0.0
        derivative_outputs.dqs_dx_well[start:stop] = 0.0
        derivative_outputs.dq_dbhp_well[row] = 0.0
        derivative_outputs.dqs_dbhp_well[row] = 0.0
        derivative_outputs.dthp_dbhp[row] = math.nan
        derivative_outputs.dthp_dx[start:stop] = math.nan
        derivative_outputs.bhp_response[start:stop] = 0.0
        return RESOLVED

    code, weight_oil, weight_water, weight_gas = get_control_quantity(
        bhp=bhp,
        is_shut_in=outputs.economic_shutins[row] != 0,
        open_status=inputs.open_statuses[row],
        is_injector=inputs.well_kinds[row] == INJECTOR_KIND,
        mode=inputs.control_modes[row],
        target_rate=inputs.target_rates[row],
        injected_phase=inputs.injected_phases[row],
        surface_rate_weights=inputs.surface_rate_weights[row],
        limit_row=outputs.active_limit_rows[row],
        limit_kinds=inputs.limit_kinds,
        limit_quantities=inputs.limit_quantities,
    )
    is_injector = inputs.well_kinds[row] == INJECTOR_KIND
    if is_injector:
        injected_oil, injected_water, injected_gas = get_injected_phases(
            phase=inputs.injected_phases[row]
        )
        relevant_oil, relevant_water, relevant_gas = (
            get_weight(flag=injected_oil),
            get_weight(flag=injected_water),
            get_weight(flag=injected_gas),
        )
    else:
        relevant_oil, relevant_water, relevant_gas = 1.0, 1.0, 1.0

    # An injector that allows crossflow and that is above the pressure its limit holds it to is
    # floating to the pressure at which its connections' flows cancel: its net rate is held to zero
    limit_row = outputs.active_limit_rows[row]
    if (
        is_injector
        and inputs.crossflow_flags[row] == 1
        and limit_row != UNSET_INT
        and inputs.limit_kinds[limit_row] == LIMIT_BHP
        and bhp > inputs.limit_max_values[limit_row] * (1.0 + 1e-9)
    ):
        code = QUANTITY_RESERVOIR_RATE
        weight_oil, weight_water, weight_gas = relevant_oil, relevant_water, relevant_gas

    fluid_start = inputs.fluid_starts[row]
    cell = slice_connection_fluids(fluids=fluids, start=fluid_start, stop=fluid_start + count)
    fluid_stop = fluid_start + count
    derivatives = ConnectionDerivatives(
        ds_dx=all_derivatives.ds_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
        dʎ_dx=all_derivatives.dʎ_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
        db_dx=all_derivatives.db_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
        dr_dx=all_derivatives.dr_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
        dρ_dx=all_derivatives.dρ_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
        dμ_dx=all_derivatives.dμ_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
        dσ_dx=all_derivatives.dσ_dx[fluid_start:fluid_stop],  # type: ignore[arg-type]
    )
    fluid_rows = scratch.fluids[: CONNECTION_FLUID_FIELD_COUNT * count].reshape(
        CONNECTION_FLUID_FIELD_COUNT, count
    )
    working = copy_fluids(cell=cell, out=fluid_rows)
    for index in range(count):
        scratch.oil_rates[index] = outputs.connection_oil_rates[flowing_rows[index]]
        scratch.water_rates[index] = outputs.connection_water_rates[flowing_rows[index]]
        scratch.gas_rates[index] = outputs.connection_gas_rates[flowing_rows[index]]
        scratch.connection_pressures[index] = outputs.connection_pressures[flowing_rows[index]]

    lateral_start = inputs.branch_offsets[row]
    lateral_stop = inputs.branch_offsets[row + 1]
    n_laterals = lateral_stop - lateral_start
    # A well with no laterals has no branch index of its connections, as `make_single_bore_tree`
    branch_indices = (
        inputs.branch_indices[flowing_start:flowing_stop]
        if n_laterals > 0
        else inputs.branch_indices[flowing_start:flowing_start]
    )
    workspace = PerforationWorkspace(
        surface_rate_weights=inputs.surface_rate_weights[row],
        well_indices=inputs.well_indices[flowing_start:flowing_stop],  # type: ignore[arg-type]
        static_well_indices=inputs.well_indices[flowing_start:flowing_stop],  # type: ignore[arg-type]
        connection_conductivities=inputs.connection_conductivities[flowing_start:flowing_stop],  # type: ignore[arg-type]
        d_factor=inputs.d_factors[row],
        d_coefficients=inputs.d_coefficients[flowing_start:flowing_stop],  # type: ignore[arg-type]
        injectivity_pressures=inputs.injectivity_pressures[flowing_start:flowing_stop],  # type: ignore[arg-type]
        injectivity_gradients=inputs.injectivity_gradients[flowing_start:flowing_stop],  # type: ignore[arg-type]
        injectivity_modes=inputs.injectivity_modes[flowing_start:flowing_stop],  # type: ignore[arg-type]
        injectivity_peaks=inputs.injectivity_peaks[flowing_start:flowing_stop],  # type: ignore[arg-type]
        allows_crossflow=inputs.crossflow_flags[row] == 1,
        connection_fluids=working,
        representative_depths=inputs.representative_depths[flowing_start:flowing_stop],  # type: ignore[arg-type]
        representative_measured_depths=inputs.representative_measured_depths[
            flowing_start:flowing_stop
        ],  # type: ignore[arg-type]
        reference_measured_depth=inputs.reference_measured_depths[row],  # type: ignore[arg-type]
        branches=BranchTree(
            branch_indices=branch_indices,  # type: ignore[arg-type]
            branch_numbers=inputs.branch_numbers[lateral_start:lateral_stop],  # type: ignore[arg-type]
            branch_parents=inputs.branch_parents[lateral_start:lateral_stop],  # type: ignore[arg-type]
            junction_measured_depths=inputs.junction_measured_depths[lateral_start:lateral_stop],  # type: ignore[arg-type]
            junction_depths=inputs.junction_depths[lateral_start:lateral_stop],  # type: ignore[arg-type]
        ),
        connection_pressures=scratch.connection_pressures[:count],  # type: ignore[arg-type]
        connection_oil_rates=scratch.oil_rates[:count],  # type: ignore[arg-type]
        connection_water_rates=scratch.water_rates[:count],  # type: ignore[arg-type]
        connection_gas_rates=scratch.gas_rates[:count],  # type: ignore[arg-type]
        dissolved_gas_ratios=cell.solution_gas_oil_ratios,
        dissolved_gas_water_ratios=cell.solution_gas_water_ratios,
        vaporized_oil_ratios=cell.vaporized_oil_gas_ratios,
        vaporized_water_ratios=cell.vaporized_water_gas_ratios,
        stb_to_volume_factor=settings.stb_to_volume_factor,
    )
    apply_connection_factor_corrections(
        static_well_indices=workspace.static_well_indices,
        connection_conductivities=workspace.connection_conductivities,
        connection_gas_rates=scratch.gas_rates[:count],  # type: ignore[arg-type]
        connection_pressures=scratch.connection_pressures[:count],  # type: ignore[arg-type]
        gas_densities=workspace.connection_fluids.gas_densities,
        gas_viscosities=workspace.connection_fluids.gas_viscosities,
        d_factor=workspace.d_factor,
        d_coefficients=workspace.d_coefficients,
        injectivity_pressures=workspace.injectivity_pressures,
        injectivity_gradients=workspace.injectivity_gradients,
        injectivity_modes=workspace.injectivity_modes,
        injectivity_peaks=workspace.injectivity_peaks,
        out_well_indices=scratch.well_indices[:count],  # type: ignore[arg-type]
    )

    # The pressure of every connection follows the reference pressure one to one: the heads of the
    # columns are out of the pressures already
    scratch.dpc_dq[: count * 3 * count] = 0.0
    scratch.dpc_dx[: count * 3 * count] = 0.0
    scratch.dpc_dbhp[:count] = 1.0

    stream_count = compute_connection_partials(
        workspace=workspace,
        derivatives=derivatives,
        count=count,
        radial_flow_constant=settings.radial_flow_constant,
        is_injector=is_injector,
        relevant_oil=relevant_oil,
        relevant_water=relevant_water,
        relevant_gas=relevant_gas,
        oil_rates=scratch.oil_rates,
        water_rates=scratch.water_rates,
        gas_rates=scratch.gas_rates,
        connection_pressures=scratch.connection_pressures,
        well_indices=scratch.well_indices,
        dq_dpc_buffer=scratch.dq_dpc,
        dq_dx_direct_buffer=scratch.dq_dx_direct,
        dq_dqg_buffer=scratch.dq_dqg,
        dq_dstream_buffer=scratch.dq_dstream,
        dstream_dq_buffer=scratch.dstream_dq,
        dstream_dx_buffer=scratch.dstream_dx,
    )
    size = 3 * count
    solve_rate_derivatives_by_pressure(
        count=count,
        stream_count=stream_count,
        dq_dpc_buffer=scratch.dq_dpc,
        dq_dx_direct_buffer=scratch.dq_dx_direct,
        dq_dqg_buffer=scratch.dq_dqg,
        dq_dstream_buffer=scratch.dq_dstream,
        dstream_dq_buffer=scratch.dstream_dq,
        dstream_dx_buffer=scratch.dstream_dx,
        dpc_dq_buffer=scratch.dpc_dq,
        dpc_dx_buffer=scratch.dpc_dx,
        dpc_dbhp=scratch.dpc_dbhp,
        stream_dpc_buffer=scratch.stream_dpc,
        stream_dcells_buffer=scratch.stream_dcells,
        stream_total_buffer=scratch.stream_total,
        system_buffer=scratch.system,
        right_hand_side_buffer=scratch.right_hand_side,
        dq_dx_buffer=scratch.dq_dx,
        dq_dbhp=scratch.dq_dbhp,
    )
    for index in range(size * size):
        if not math.isfinite(scratch.dq_dx[index]):
            return NON_FINITE_DERIVATIVE

    for index in range(size):
        if not math.isfinite(scratch.dq_dbhp[index]):
            return NON_FINITE_DERIVATIVE

    convert_to_surface(
        workspace=workspace,
        derivatives=derivatives,
        count=count,
        is_injector=is_injector,
        oil_rates=scratch.oil_rates,
        water_rates=scratch.water_rates,
        gas_rates=scratch.gas_rates,
        dq_dx_buffer=scratch.dq_dx,
        dq_dbhp=scratch.dq_dbhp,
        dqs_dx_buffer=scratch.dqs_dx,
        dqs_dbhp=scratch.dqs_dbhp,
    )
    write_well_derivatives(
        count=count,
        active_rows=flowing_rows,  # type: ignore[arg-type]
        start=start,
        n_compiled=stop - start,
        well_row=row,
        block_start=block_start,
        dq_dx_buffer=scratch.dq_dx,
        dq_dbhp=scratch.dq_dbhp,
        dqs_dx_buffer=scratch.dqs_dx,
        dqs_dbhp=scratch.dqs_dbhp,
        dq_dx_connection=derivative_outputs.dq_dx_connection,
        dqs_dx_connection=derivative_outputs.dqs_dx_connection,
        dq_dbhp_connection=derivative_outputs.dq_dbhp_connection,
        dqs_dbhp_connection=derivative_outputs.dqs_dbhp_connection,
        dq_dx_well=derivative_outputs.dq_dx_well,
        dqs_dx_well=derivative_outputs.dqs_dx_well,
        dq_dbhp_well=derivative_outputs.dq_dbhp_well,
        dqs_dbhp_well=derivative_outputs.dqs_dbhp_well,
    )
    derivative_outputs.dthp_dbhp[row] = math.nan
    derivative_outputs.dthp_dx[start:stop] = math.nan
    if (code == QUANTITY_THP or settings.every_thp) and not math.isnan(outputs.thps[row]):
        zero_flow_density = 0.0
        if vfps.well_indices[row] >= 0 or tubing_fluids.well_indices[row] >= 0:
            zero_flow_density = compute_well_zero_flow_density(
                workspace=workspace,
                relevant_oil=relevant_oil > 0.0,
                relevant_water=relevant_water > 0.0,
                relevant_gas=relevant_gas > 0.0,
            )

        differentiate_thp(
            probe=ThpProbe(
                wellbores=wellbores,
                surface_samples=surface_samples,
                vfps=vfps,
                tubing_fluids=tubing_fluids,
                row=row,
                reference_depth=inputs.reference_depths[row],
                is_injector=is_injector,
                flows=np.array([relevant_oil, relevant_water, relevant_gas]),  # type: ignore[arg-type]
                fluids=cell,
                zero_flow_density=zero_flow_density,
                reservoir_rates=np.array([  # type: ignore[arg-type]
                    outputs.oil_rates[row],
                    outputs.water_rates[row],
                    outputs.gas_rates[row],
                ]),
                surface_rates=np.array([  # type: ignore[arg-type]
                    outputs.surface_oil_rates[row],
                    outputs.surface_water_rates[row],
                    outputs.surface_gas_rates[row],
                ]),
                oil_rates=scratch.oil_rates[:count],  # type: ignore[arg-type]
                water_rates=scratch.water_rates[:count],  # type: ignore[arg-type]
                gas_rates=scratch.gas_rates[:count],  # type: ignore[arg-type]
                relative_step=settings.relative_step,
            ),
            pressure=bhp,
            flowing_rows=flowing_rows,  # type: ignore[arg-type]
            start=start,
            stop=stop,
            dq_dx=scratch.dq_dx[: size * size],  # type: ignore[arg-type]
            dq_dbhp=scratch.dq_dbhp[:size],  # type: ignore[arg-type]
            derivative_outputs=derivative_outputs,
        )

    limit_row = outputs.active_limit_rows[row]
    if (
        limit_row != UNSET_INT
        and inputs.limit_kinds[limit_row] == LIMIT_DRAWDOWN
        and not is_injector
    ):
        ceiling_dx = differentiate_drawdown_ceiling(
            row=row,
            count=count,
            cell=cell,
            derivatives=derivatives,
            flowing_rows=flowing_rows,  # type: ignore[arg-type]
            static_well_indices=workspace.static_well_indices,
            inputs=inputs,
            limit_row=limit_row,
            radial_flow_constant=settings.radial_flow_constant,
            stb_to_volume_factor=settings.stb_to_volume_factor,
        )
    else:
        ceiling_dx = np.zeros((0, 3))
    compute_response_of_well(
        row=row,
        code=code,
        weight_oil=weight_oil,
        weight_water=weight_water,
        weight_gas=weight_gas,
        inputs=inputs,
        derivative_outputs=derivative_outputs,
        ceiling_dx=ceiling_dx,
    )
    return RESOLVED


@numba.njit(cache=True, error_model="numpy")
def differentiate_well_safely(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    settings: CompiledSettings,
    fluids: ConnectionFluids,
    all_derivatives: ConnectionDerivatives,
    outputs: CompiledWellOutputs,
    derivative_outputs: CompiledDerivativeOutputs,
    scratch: DerivativeScratch,
) -> Integer:
    """
    Differentiates one well, and turns an exception a kernel should not have raised into a code, so
    that it costs this well its derivatives and no other well in the pass.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation and tubing fluid table of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param settings: Numbers shared by every well.
    :param fluids: Stacked reservoir conditions at the connections of every well.
    :param all_derivatives: Stacked derivatives of those conditions.
    :param outputs: The resolved wells.
    :param derivative_outputs: Where the derivatives and the response are written.
    :param scratch: The thread's buffers.
    :returns: What `differentiate_well` gives, or `UNEXPECTED_FAILURE`. A code of a failure is also
        the well's status in `outputs`, written here and not in the loop over the wells, which
        does not keep a write to an array in a tuple it was given.
    """
    code = UNEXPECTED_FAILURE
    try:
        code = differentiate_well(
            row=row,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            settings=settings,
            fluids=fluids,
            all_derivatives=all_derivatives,
            outputs=outputs,
            derivative_outputs=derivative_outputs,
            scratch=scratch,
        )
    except Exception:
        code = UNEXPECTED_FAILURE

    if code >= FIRST_FAILURE_CODE:
        outputs.statuses[row] = code
    return code


@numba.njit(cache=True, parallel=True, nogil=True, error_model="numpy")
def compute_wells_derivatives_kernel(
    rows: IntArray[OneDimension],
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    vfps: CompiledVFPTables,
    tubing_fluids: CompiledTubingFluidTables,
    settings: CompiledSettings,
    fluids: ConnectionFluids,
    all_derivatives: ConnectionDerivatives,
    outputs: CompiledWellOutputs,
    derivative_outputs: CompiledDerivativeOutputs,
    scratch_block: DerivativeScratch,
) -> None:
    """
    Computes the derivatives of the wells in `rows`, in parallel, each as `differentiate_well`
    does. Each thread works in buffers of its own, and a well writes only its own rows and blocks. A well
    whose derivatives cannot be had has its status set to the code of what failed.

    :param rows: The rows of the wells to compute.
    :param inputs: What is read about every well.
    :param wellbores: The correlation and tubing fluid table of every well.
    :param surface_samples: The surface samples of every well.
    :param vfps: The VFP table of every well.
    :param tubing_fluids: The tubing fluid table of every well.
    :param settings: Numbers shared by every well.
    :param fluids: Stacked reservoir conditions at the connections of those wells.
    :param all_derivatives: Stacked derivatives of those conditions.
    :param outputs: The resolved wells, and the status of each.
    :param derivative_outputs: Where the derivatives and the response are written.
    :param scratch_block: Every thread's buffers, `build_thread_derivative_scratch`.
    """
    for index in numba.prange(rows.shape[0]):
        row = rows[index]
        scratch = get_thread_scratch(block=scratch_block, thread=numba.get_thread_id())
        differentiate_well_safely(
            row=row,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            vfps=vfps,
            tubing_fluids=tubing_fluids,
            settings=settings,
            fluids=fluids,
            all_derivatives=all_derivatives,
            outputs=outputs,
            derivative_outputs=derivative_outputs,
            scratch=scratch,
        )


def stack_connection_derivatives(
    *, derivatives: typing.Sequence[ConnectionDerivatives], dtype: np.dtype
) -> ConnectionDerivatives:
    """
    Joins the derivatives of several wells' connection fluids into one, one well after another.

    :param derivatives: The derivatives of each well.
    :param dtype: Data type of the result.
    :returns: Derivatives of every connection of every well.
    """
    if not derivatives:
        # No connection flows: arrays with no entries, of the shapes a connection's have
        ranks = (3, 3, 3, 3, 3, 3, 2)
        return ConnectionDerivatives(
            *(np.zeros((0,) * 1 + (3,) * (rank - 1), dtype=dtype) for rank in ranks)  # type: ignore[arg-type]
        )
    return ConnectionDerivatives(
        *(  # type: ignore[arg-type]
            np.concatenate([field[index] for field in derivatives]).astype(dtype, copy=False)
            for index in range(len(ConnectionDerivatives._fields))
        )
    )


def get_scratch_block(*, plan: WellPlan) -> DerivativeScratch:
    """
    Gives the buffers every thread works in, made once per plan and per threading limit.

    :param plan: The plan of the wells.
    :returns: The block, sized by the well with the most flowing connections and by the most
        threads the threading layer can run.
    """
    key = (int(np.diff(plan.flowing_offsets).max(initial=0)), numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]
    block = plan.derivative_blocks.get(key)
    if block is None:
        block = build_thread_derivative_scratch(max_connections=key[0], thread_count=key[1])
        plan.derivative_blocks[key] = block
    return block


def compute_wells_derivatives(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    wells_pass: WellPass,
    stacked_derivatives: ConnectionDerivatives,
    bhp_response: FloatArray[TwoDimensions],
    every_thp: Boolean = False,
) -> IntArray[OneDimension]:
    """
    Computes the derivatives of every well in effect in one compiled pass, and the response of
    their bottom-hole pressures to their cells.

    A well that is not resolved, because it is shut, has no control, or flows nothing, has zero
    derivatives. A pending well is left as it is. Every well is written before a failure is raised.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, resolved, updated in place.
    :param wells_pass: The pass the wells were resolved in, whose targets are current.
    :param stacked_derivatives: How the pass's connection fluids change with the cells' unknowns,
        in the same order.
    :param bhp_response: Shape `(n_perforations, 3)`. Written for the wells taken.
    :param every_thp: Whether the derivatives of the tubing head pressure are computed for every
        well that has one, and not only for a well held to it.
    :returns: The rows of the wells it computed, which are the wells in effect.
    :raises ValidationError: If the derivatives are not in the compute precision.
    :raises WellConvergenceError: If the derivatives of a well are not finite.
    """
    dtype = np.dtype(get_compute_dtype())
    if (
        stacked_derivatives.ds_dx.dtype != dtype
        or workspace.dq_dx_connection.dtype != dtype
        or bhp_response.dtype != dtype
    ):
        raise ValidationError(
            f"The derivatives are not all in the compute precision {dtype}. Gather them, and "
            "build the workspace, in it."
        )

    # The wells in effect, and the order the threads take them in, follow from the plan
    plan = wells_pass.selection.plan
    rows = plan.memo.get("in_effect_rows")
    if rows is None:
        rows = np.flatnonzero(wells_pass.selection.in_effect)
        plan.memo["in_effect_rows"] = rows

    if rows.size == 0:
        return typing.cast("IntArray[OneDimension]", rows)

    refresh_well_targets(
        compiled_system=compiled_system, workspace=workspace, wells_pass=wells_pass
    )
    flowing_counts = np.diff(wells_pass.inputs.flowing_offsets)
    kernel_rows = get_thread_order(
        plan=plan,
        name="derivatives",
        rows=rows,  # type: ignore[arg-type]
        relative_costs=flowing_counts[rows] ** 2,  # type: ignore[arg-type]
        thread_count=numba.get_num_threads(),
        chunk_size=0,
    )
    compute_wells_derivatives_kernel(
        scratch_block=get_scratch_block(plan=wells_pass.selection.plan),
        rows=kernel_rows,
        inputs=wells_pass.inputs,
        wellbores=wells_pass.wellbores,
        surface_samples=wells_pass.surface_samples,
        vfps=wells_pass.vfps,
        tubing_fluids=wells_pass.tubing_fluids,
        settings=wells_pass.settings._replace(every_thp=every_thp),
        fluids=wells_pass.fluids,
        all_derivatives=stacked_derivatives,
        outputs=wells_pass.outputs,
        derivative_outputs=CompiledDerivativeOutputs(
            derivative_offsets=workspace.derivative_offsets,
            dq_dx_connection=workspace.dq_dx_connection,
            dqs_dx_connection=workspace.dqs_dx_connection,
            dq_dbhp_connection=workspace.dq_dbhp_connection,
            dqs_dbhp_connection=workspace.dqs_dbhp_connection,
            dq_dx_well=workspace.dq_dx_well,  # type: ignore[arg-type]
            dqs_dx_well=workspace.dqs_dx_well,  # type: ignore[arg-type]
            dq_dbhp_well=workspace.dq_dbhp_well,
            dqs_dbhp_well=workspace.dqs_dbhp_well,
            dthp_dbhp=workspace.dthp_dbhp,
            dthp_dx=workspace.dthp_dx,
            bhp_response=bhp_response,
        ),
    )
    if (workspace.statuses[rows] >= FIRST_FAILURE_CODE).any():
        names = compiled_system.names
        raise_well_failures(
            statuses=workspace.statuses,
            rows=rows,
            details=workspace.failure_details,
            describe=lambda well_row: f"Well {names[well_row]!r}: ",
        )
    return typing.cast("IntArray[OneDimension]", rows)
