"""
The derivatives of many wells in one compiled pass, spread across threads.

`compute_well_derivatives` does one well at a time from Python, and most of its time goes to
building the arguments of the compiled kernels it calls. `compute_wells_derivatives` takes every
well it can in one call that runs those kernels well after well, together with the response of
the well's bottom-hole pressure to its cells (`compute_bhp_response` of the solver). A well it
cannot take is left for `compute_well_derivatives`: one with a VFP table or tubing fluid tables,
a stopped well, a pending well, and a well held to its tubing head
pressure. The two give the same arrays for a well they both take.
"""

import math
import typing

import numba
import numpy as np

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
from bores.wells.compile import UNSET_INT, CompiledWellSystem, ProducerControlModeTag
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionDerivatives,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
)
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.resolution.compiled.common import (
    BEGGS_AND_BRILL,
    GRAY,
    HAGEDORN_BROWN,
    HOMOGENEOUS,
    HYDROSTATIC_PRESSURE,
    INJECTOR_BHP,
    INJECTOR_KIND,
    INJECTOR_RATE,
    INJECTOR_RESERVOIR_RATE,
    INJECTOR_THP,
    LIMIT_BHP,
    LIMIT_RATE,
    LIMIT_THP,
    PRODUCER_BHP,
    PRODUCER_RESERVOIR_RATE,
    PRODUCER_THP,
    get_injected_phases,
    get_quantity_phases,
)
from bores.wells.resolution.compiled.inputs import (
    CompiledSettings,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
    build_settings,
    build_well_outputs,
    slice_connection_fluids,
)
from bores.wells.resolution.compiled.plan import (
    build_well_inputs,
    get_compiled_wellbores,
    order_wells_for_threads,
    select_wells,
)
from bores.wells.resolution.derivatives import (
    WALK_BEGGS_BRILL,
    WALK_GRAY,
    WALK_HAGEDORN_BROWN,
    WALK_HOMOGENEOUS,
    WALK_HYDROSTATIC,
    WALK_TOKENS,
    WALK_WOLDESEMAYAT_GHAJAR,
    WalkSetup,
    compute_connection_partials,
    convert_to_surface,
    differentiate_pressures,
    differentiate_pressures_by_segment,
    differentiate_pressures_with_cells,
    solve_rate_derivatives,
    solve_rate_derivatives_by_pressure,
    write_well_derivatives,
)
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.workspace import DerivativeScratch, PerforationWorkspace, WellsWorkspace

__all__ = [
    "CompiledDerivativeOutputs",
    "compute_wells_derivatives",
    "compute_wells_derivatives_kernel",
]

DEFERRED = 0
"""`done` entry of a well the compiled pass left alone."""

DONE = 1
"""`done` entry of a well the compiled pass computed."""

QUANTITY_NONE = 0
QUANTITY_BHP = 1
QUANTITY_THP = 2
QUANTITY_RESERVOIR_RATE = 3
QUANTITY_SURFACE_RATE = 4
"""What a well is held to, as `get_control_quantity` names it."""

HISTORY_RATE = int(ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE)
"""The producer mode that holds a well to a surface rate of its own weights."""

WALK_HYDROSTATIC_TOKEN = WALK_TOKENS[WALK_HYDROSTATIC]
WALK_HOMOGENEOUS_TOKEN = WALK_TOKENS[WALK_HOMOGENEOUS]
WALK_BEGGS_BRILL_TOKEN = WALK_TOKENS[WALK_BEGGS_BRILL]
WALK_HAGEDORN_BROWN_TOKEN = WALK_TOKENS[WALK_HAGEDORN_BROWN]
WALK_GRAY_TOKEN = WALK_TOKENS[WALK_GRAY]
WALK_WOLDESEMAYAT_GHAJAR_TOKEN = WALK_TOKENS[WALK_WOLDESEMAYAT_GHAJAR]
"""What tells a kernel which wellbore walk to take, as `run_walk` reads it."""


class CompiledDerivativeOutputs(typing.NamedTuple):
    """The arrays of a `WellsWorkspace` a compiled pass writes the derivatives into."""

    derivative_offsets: IntArray[OneDimension]
    """Per well, where its block starts in the per-block arrays. One extra entry."""

    dq_dx_connection: NumberArray[OneDimension]
    """Reservoir rates of each connection against the unknowns of each connection's cell."""

    dqs_dx_connection: NumberArray[OneDimension]
    """Surface rates of each connection against the unknowns of each connection's cell."""

    dq_dbhp_connection: NumberArray[TwoDimensions]
    """Reservoir rates of each connection against the bottom-hole pressure."""

    dqs_dbhp_connection: NumberArray[TwoDimensions]
    """Surface rates of each connection against the bottom-hole pressure."""

    dq_dx_well: NumberArray[OneDimension]
    """Reservoir rates of the well against the unknowns of each connection's cell."""

    dqs_dx_well: NumberArray[OneDimension]
    """Surface rates of the well against the unknowns of each connection's cell."""

    dq_dbhp_well: NumberArray[TwoDimensions]
    """Reservoir rates of the well against its bottom-hole pressure."""

    dqs_dbhp_well: NumberArray[TwoDimensions]
    """Surface rates of the well against its bottom-hole pressure."""

    dthp_dbhp: NumberArray[OneDimension]
    """Tubing head pressure against the bottom-hole pressure."""

    dthp_dx: NumberArray[TwoDimensions]
    """Tubing head pressure against the unknowns of each connection's cell."""

    bhp_response: NumberArray[TwoDimensions]
    """How each well's bottom-hole pressure changes with each connection's cell."""


@numba.njit(cache=True)
def get_weight(flag: Boolean) -> Number:
    """
    Turns whether a phase counts into its weight.

    :param flag: Whether the phase counts.
    :returns: One if it does, zero if not.
    """
    return 1.0 if flag else 0.0


@numba.njit(cache=True)
def get_mode_code(
    mode: Integer,
    is_injector: Boolean,
    injected_phase: Integer,
    surface_rate_weights: NumberArray[OneDimension],
) -> tuple[Integer, Number, Number, Number]:
    """
    Finds the quantity a control mode holds a well to, as `get_mode_quantity` does.

    :param mode: The control mode tag, of an injector or of a producer.
    :param is_injector: Whether the well is an injector.
    :param injected_phase: The phase an injector injects.
    :param surface_rate_weights: What a unit of each phase's surface rate counts toward a rate.
    :returns: The quantity code and the weights of the oil, water and gas rate in it.
    """
    if is_injector:
        injected_oil, injected_water, injected_gas = get_injected_phases(phase=injected_phase)
        oil, water, gas = (
            get_weight(flag=injected_oil),
            get_weight(flag=injected_water),
            get_weight(flag=injected_gas),
        )
        if mode == INJECTOR_BHP:
            return QUANTITY_BHP, 1.0, 1.0, 1.0
        if mode == INJECTOR_THP:
            return QUANTITY_THP, 1.0, 1.0, 1.0
        if mode == INJECTOR_RATE:
            return QUANTITY_SURFACE_RATE, oil, water, gas
        if mode == INJECTOR_RESERVOIR_RATE:
            return QUANTITY_RESERVOIR_RATE, oil, water, gas
        return QUANTITY_NONE, 1.0, 1.0, 1.0
    if mode == PRODUCER_BHP:
        return QUANTITY_BHP, 1.0, 1.0, 1.0
    if mode == PRODUCER_THP:
        return QUANTITY_THP, 1.0, 1.0, 1.0
    if mode == PRODUCER_RESERVOIR_RATE:
        return QUANTITY_RESERVOIR_RATE, 1.0, 1.0, 1.0
    if mode == HISTORY_RATE:
        return (
            QUANTITY_SURFACE_RATE,
            surface_rate_weights[0],
            surface_rate_weights[1],
            surface_rate_weights[2],
        )
    if 0 <= mode <= 3:
        oil, water, gas = get_quantity_phases(quantity=mode)
        return (
            QUANTITY_SURFACE_RATE,
            get_weight(flag=oil),
            get_weight(flag=water),
            get_weight(flag=gas),
        )
    return QUANTITY_NONE, 1.0, 1.0, 1.0


@numba.njit(cache=True)
def get_control_code(
    row: Integer,
    inputs: CompiledWellInputs,
    outputs: CompiledWellOutputs,
) -> tuple[Integer, Number, Number, Number]:
    """
    Finds the quantity a well is held to, as `get_control_quantity` does: its binding limit if one
    limited it in the last solve, else the control it was resolved under.

    :param row: The well's row.
    :param inputs: What is read about every well, whose control modes have the group's allocation
        in place.
    :param outputs: The resolved wells.
    :returns: The quantity code and the weights of the oil, water and gas rate in it.
    """
    if math.isnan(outputs.bhps[row]) or outputs.economic_shutins[row]:
        return QUANTITY_NONE, 1.0, 1.0, 1.0
    limit_row = outputs.active_limit_rows[row]
    if limit_row != UNSET_INT:
        kind = inputs.limit_kinds[limit_row]
        if kind == LIMIT_BHP:
            return QUANTITY_BHP, 1.0, 1.0, 1.0
        if kind == LIMIT_THP:
            return QUANTITY_THP, 1.0, 1.0, 1.0
        if kind == LIMIT_RATE:
            quantity = inputs.limit_quantities[limit_row]
            oil, water, gas = get_quantity_phases(quantity=quantity)  # type: ignore[arg-type]
            code = QUANTITY_RESERVOIR_RATE if quantity == 4 else QUANTITY_SURFACE_RATE
            return code, get_weight(flag=oil), get_weight(flag=water), get_weight(flag=gas)
        return QUANTITY_NONE, 1.0, 1.0, 1.0
    return get_mode_code(
        mode=inputs.control_modes[row],
        is_injector=inputs.well_kinds[row] == INJECTOR_KIND,
        injected_phase=inputs.injected_phases[row],
        surface_rate_weights=inputs.surface_rate_weights[row],
    )


@numba.njit(cache=True)
def compute_response_of_well(
    row: Integer,
    code: Integer,
    weight_oil: Number,
    weight_water: Number,
    weight_gas: Number,
    inputs: CompiledWellInputs,
    derivative_outputs: CompiledDerivativeOutputs,
) -> None:
    """
    Fills the response of one well's bottom-hole pressure to its cells, as `compute_bhp_response`
    does: `-dr/dx / dr/dbhp` for the control `r` the well is held to.

    :param row: The well's row.
    :param code: What the well is held to, `get_control_code`.
    :param weight_oil: Weight of the oil rate in a rate control.
    :param weight_water: Weight of the water rate in a rate control.
    :param weight_gas: Weight of the gas rate in a rate control.
    :param inputs: What is read about every well.
    :param derivative_outputs: Where the derivatives are, and where the response is written.
    """
    start = inputs.perforation_offsets[row]
    stop = inputs.perforation_offsets[row + 1]
    response = derivative_outputs.bhp_response
    for index in range(start, stop):
        for slot in range(3):
            response[index, slot] = 0.0
    if code != QUANTITY_RESERVOIR_RATE and code != QUANTITY_SURFACE_RATE:
        return

    if code == QUANTITY_RESERVOIR_RATE:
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
            if code == QUANTITY_RESERVOIR_RATE:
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
            value = -dr_dx / dr_dbhp
            response[index, slot] = value if math.isfinite(value) else 0.0


@numba.njit(cache=True)
def correct_well_indices(
    static_well_indices: NumberArray[OneDimension],
    connection_conductivities: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    d_factor: Number,
    out_well_indices: NumberArray[OneDimension],
) -> None:
    """
    Corrects each connection's well index for non-Darcy flow, as
    `apply_non_darcy_correction_to_well_indices` does, on one thread.

    :param static_well_indices: Each connection's well index at zero rate.
    :param connection_conductivities: Each connection's Peaceman numerator, `NaN` at an
        overridden connection.
    :param connection_gas_rates: Each connection's own gas rate.
    :param d_factor: The well's non-Darcy flow coefficient, `NaN` for none.
    :param out_well_indices: Written, the corrected well index of each connection.
    """
    for index in range(static_well_indices.shape[0]):
        conductivity = connection_conductivities[index]
        if math.isnan(d_factor) or math.isnan(conductivity):
            out_well_indices[index] = static_well_indices[index]
        else:
            out_well_indices[index] = 1.0 / (
                1.0 / static_well_indices[index]
                + d_factor * abs(connection_gas_rates[index]) / conductivity
            )


@numba.njit(cache=True)
def differentiate_walk(
    token: typing.Any,
    setup: WalkSetup,
    workspace: PerforationWorkspace,
    derivatives: ConnectionDerivatives,
    count: Integer,
    reference_pressure: Number,
    separable: Boolean,
    scratch: DerivativeScratch,
    fluid_rows: NumberArray[TwoDimensions],
    n_laterals: Integer,
) -> None:
    """
    Differentiates the pressures of a well's connections with the wellbore walk a token names.

    :param token: Names the walk, from `WALK_TOKENS`.
    :param setup: How the walk is set up.
    :param workspace: The well's perforation workspace, with the working copy of its fluids.
    :param derivatives: How the fluids change with the cells' unknowns.
    :param count: The well's connections.
    :param reference_pressure: The well's bottom-hole pressure.
    :param separable: Whether to difference segment by segment.
    :param scratch: The buffers the derivative computation works in.
    :param fluid_rows: Shape `(20, count)`, the working copy of the fluids.
    :param n_laterals: How many laterals the well has.
    """
    if separable:
        nodes = count + n_laterals
        segments_needed = 13 * nodes + 2 * count
        forward = (
            scratch.forward_pressures
            if scratch.forward_pressures.shape[0] >= nodes
            else np.empty(nodes, dtype=np.float64)
        )
        backward = (
            scratch.backward_pressures
            if scratch.backward_pressures.shape[0] >= nodes
            else np.empty(nodes, dtype=np.float64)
        )
        segments = (
            scratch.segments
            if scratch.segments.shape[0] >= segments_needed
            else np.empty(segments_needed, dtype=np.float64)
        )
        differentiate_pressures_by_segment(
            walk_kind=token,
            setup=setup,
            workspace=workspace,
            derivatives=derivatives,
            count=count,
            reference_pressure=reference_pressure,
            oil_rates=scratch.oil_rates,
            water_rates=scratch.water_rates,
            gas_rates=scratch.gas_rates,
            fluids=fluid_rows,
            fluids_saved=scratch.fluids_saved[: 20 * count].reshape(20, count),
            fluid_direction=scratch.fluid_direction,
            shifted_oil_rates=scratch.shifted_oil_rates,
            shifted_water_rates=scratch.shifted_water_rates,
            shifted_gas_rates=scratch.shifted_gas_rates,
            forward_pressures=forward,
            backward_pressures=backward,
            segments=segments,
            dpc_dq_buffer=scratch.dpc_dq,
            dpc_dx_buffer=scratch.dpc_dx,
            dpc_dbhp=scratch.dpc_dbhp,
        )
    else:
        differentiate_pressures(
            walk_kind=token,
            setup=setup,
            workspace=workspace,
            count=count,
            reference_pressure=reference_pressure,
            oil_rates=scratch.oil_rates,
            water_rates=scratch.water_rates,
            gas_rates=scratch.gas_rates,
            shifted_oil_rates=scratch.shifted_oil_rates,
            shifted_water_rates=scratch.shifted_water_rates,
            shifted_gas_rates=scratch.shifted_gas_rates,
            forward_pressures=scratch.forward_pressures,
            backward_pressures=scratch.backward_pressures,
            dpc_dq_buffer=scratch.dpc_dq,
            dpc_dbhp=scratch.dpc_dbhp,
        )
        differentiate_pressures_with_cells(
            walk_kind=token,
            setup=setup,
            workspace=workspace,
            derivatives=derivatives,
            count=count,
            reference_pressure=reference_pressure,
            oil_rates=scratch.oil_rates,
            water_rates=scratch.water_rates,
            gas_rates=scratch.gas_rates,
            fluids=fluid_rows,
            fluid_base=scratch.fluid_base,
            fluid_direction=scratch.fluid_direction,
            forward_pressures=scratch.forward_pressures,
            backward_pressures=scratch.backward_pressures,
            dpc_dx_buffer=scratch.dpc_dx,
        )


@numba.njit(cache=True)
def copy_fluids(cell: ConnectionFluids, out: NumberArray[TwoDimensions]) -> ConnectionFluids:
    """
    Copies the fluids of a well's connections into the rows of a buffer, one row for each field in
    the order of `ConnectionFluids`.

    :param cell: The fluids of the well's connections.
    :param out: Shape `(20, count)`, written.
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
    )


@numba.njit(cache=True)
def allocate_scratch(count: Integer) -> DerivativeScratch:
    """
    Allocates the buffers of one well's derivative computation, as `build_derivative_scratch` does
    for the well with the most connections.

    :param count: The well's flowing connections.
    :returns: Buffers, all `NaN`, in double precision.
    """
    size = 3 * count
    return DerivativeScratch(
        oil_rates=np.full(count, np.nan),
        water_rates=np.full(count, np.nan),
        gas_rates=np.full(count, np.nan),
        connection_pressures=np.full(count, np.nan),
        well_indices=np.full(count, np.nan),
        shifted_oil_rates=np.full(size * count, np.nan),
        shifted_water_rates=np.full(size * count, np.nan),
        shifted_gas_rates=np.full(size * count, np.nan),
        forward_pressures=np.full(size * count, np.nan),
        backward_pressures=np.full(size * count, np.nan),
        dpc_dq=np.full(count * size, np.nan),
        dpc_dbhp=np.full(count, np.nan),
        dpc_dx=np.full(count * size, np.nan),
        fluids=np.full(20 * count, np.nan),
        fluid_base=np.full(20, np.nan),
        fluids_saved=np.full(20 * count, np.nan),
        segments=np.full(15 * count, np.nan),
        fluid_direction=np.full(20, np.nan),
        dq_dpc=np.full(count * 3, np.nan),
        dq_dx_direct=np.full(count * 9, np.nan),
        dq_dqg=np.full(count * 3, np.nan),
        dq_dq_composition=np.full(size * size, np.nan),
        system=np.full(size * size, np.nan),
        right_hand_side=np.full(size * (size + 1), np.nan),
        dq_dx=np.full(size * size, np.nan),
        dq_dbhp=np.full(size, np.nan),
        dqs_dx=np.full(size * size, np.nan),
        dqs_dbhp=np.full(size, np.nan),
    )


@numba.njit(cache=True)
def differentiate_well(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    settings: CompiledSettings,
    fluids: ConnectionFluids,
    all_derivatives: ConnectionDerivatives,
    outputs: CompiledWellOutputs,
    derivative_outputs: CompiledDerivativeOutputs,
) -> Integer:
    """
    Computes one resolved well's derivatives and the response of its bottom-hole pressure, as
    `compute_well_derivatives` and `compute_bhp_response` do, for a well that is open and not held to
    its tubing head pressure.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param settings: Numbers shared by every well.
    :param fluids: Stacked reservoir conditions at the connections of every well.
    :param all_derivatives: Stacked derivatives of those conditions.
    :param outputs: The resolved wells.
    :param derivative_outputs: Where the derivatives and the response are written.
    :returns: `DONE`, or `DEFERRED` if the well is held to its tubing head pressure.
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
        return DONE

    code, weight_oil, weight_water, weight_gas = get_control_code(
        row=row, inputs=inputs, outputs=outputs
    )
    if code == QUANTITY_THP:
        return DEFERRED

    scratch = allocate_scratch(count=count)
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
    fluid_rows = scratch.fluids[: 20 * count].reshape(20, count)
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
        inclinations_from_vertical=inputs.inclinations_from_vertical[flowing_start:flowing_stop],  # type: ignore[arg-type]
        connection_pressures=scratch.connection_pressures[:count],  # type: ignore[arg-type]
        connection_oil_rates=scratch.oil_rates[:count],  # type: ignore[arg-type]
        connection_water_rates=scratch.water_rates[:count],  # type: ignore[arg-type]
        connection_gas_rates=scratch.gas_rates[:count],  # type: ignore[arg-type]
        dissolved_gas_ratios=cell.solution_gas_oil_ratios,
        dissolved_gas_water_ratios=cell.solution_gas_water_ratios,
        vaporized_oil_ratios=cell.vaporized_oil_gas_ratios,
        stb_to_volume_factor=settings.stb_to_volume_factor,
    )
    correct_well_indices(
        static_well_indices=workspace.static_well_indices,
        connection_conductivities=workspace.connection_conductivities,
        connection_gas_rates=scratch.gas_rates[:count],  # type: ignore[arg-type]
        d_factor=workspace.d_factor,
        out_well_indices=scratch.well_indices[:count],  # type: ignore[arg-type]
    )

    tag = wellbores.tags[row]
    reference_depth = inputs.reference_depths[row]
    if tag >= 0:
        index = wellbores.indices[row]
        scale = wellbores.unit_scales[row]
        if tag == HOMOGENEOUS:
            differentiate_walk(
                token=WALK_HOMOGENEOUS_TOKEN,
                setup=WalkSetup(
                    model=wellbores.homogeneous[index],
                    unit_scale=scale,
                    tubing_fluid_table=None,
                    reference_depth=reference_depth,
                    is_injector=is_injector,
                ),
                workspace=workspace,
                derivatives=derivatives,
                count=count,
                reference_pressure=bhp,
                separable=True,
                scratch=scratch,
                fluid_rows=fluid_rows,
                n_laterals=n_laterals,
            )
        elif tag == BEGGS_AND_BRILL:
            differentiate_walk(
                token=WALK_BEGGS_BRILL_TOKEN,
                setup=WalkSetup(
                    model=wellbores.beggs_and_brill[index],
                    unit_scale=scale,
                    tubing_fluid_table=None,
                    reference_depth=reference_depth,
                    is_injector=is_injector,
                ),
                workspace=workspace,
                derivatives=derivatives,
                count=count,
                reference_pressure=bhp,
                separable=True,
                scratch=scratch,
                fluid_rows=fluid_rows,
                n_laterals=n_laterals,
            )
        elif tag == HAGEDORN_BROWN:
            differentiate_walk(
                token=WALK_HAGEDORN_BROWN_TOKEN,
                setup=WalkSetup(
                    model=wellbores.hagedorn_brown[index],
                    unit_scale=scale,
                    tubing_fluid_table=None,
                    reference_depth=reference_depth,
                    is_injector=is_injector,
                ),
                workspace=workspace,
                derivatives=derivatives,
                count=count,
                reference_pressure=bhp,
                separable=True,
                scratch=scratch,
                fluid_rows=fluid_rows,
                n_laterals=n_laterals,
            )
        elif tag == GRAY:
            differentiate_walk(
                token=WALK_GRAY_TOKEN,
                setup=WalkSetup(
                    model=wellbores.gray[index],
                    unit_scale=scale,
                    tubing_fluid_table=None,
                    reference_depth=reference_depth,
                    is_injector=is_injector,
                ),
                workspace=workspace,
                derivatives=derivatives,
                count=count,
                reference_pressure=bhp,
                separable=True,
                scratch=scratch,
                fluid_rows=fluid_rows,
                n_laterals=n_laterals,
            )
        else:
            differentiate_walk(
                token=WALK_WOLDESEMAYAT_GHAJAR_TOKEN,
                setup=WalkSetup(
                    model=wellbores.woldesemayat_ghajar[index],
                    unit_scale=scale,
                    tubing_fluid_table=None,
                    reference_depth=reference_depth,
                    is_injector=is_injector,
                ),
                workspace=workspace,
                derivatives=derivatives,
                count=count,
                reference_pressure=bhp,
                separable=True,
                scratch=scratch,
                fluid_rows=fluid_rows,
                n_laterals=n_laterals,
            )
    elif settings.pressure_kind == HYDROSTATIC_PRESSURE:
        differentiate_walk(
            token=WALK_HYDROSTATIC_TOKEN,
            setup=WalkSetup(
                model=None,
                unit_scale=settings.hydrostatic_scale,
                tubing_fluid_table=None,
                reference_depth=reference_depth,
                is_injector=is_injector,
            ),
            workspace=workspace,
            derivatives=derivatives,
            count=count,
            reference_pressure=bhp,
            separable=False,
            scratch=scratch,
            fluid_rows=fluid_rows,
            n_laterals=n_laterals,
        )
    else:
        scratch.dpc_dq[: count * 3 * count] = 0.0
        scratch.dpc_dx[: count * 3 * count] = 0.0
        scratch.dpc_dbhp[:count] = 1.0

    compute_connection_partials(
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
        dq_dq_composition_buffer=scratch.dq_dq_composition,
    )
    size = 3 * count
    if not scratch.dq_dq_composition[: size * size].any():
        solve_rate_derivatives_by_pressure(
            count=count,
            dq_dpc_buffer=scratch.dq_dpc,
            dq_dx_direct_buffer=scratch.dq_dx_direct,
            dq_dqg_buffer=scratch.dq_dqg,
            dpc_dq_buffer=scratch.dpc_dq,
            dpc_dx_buffer=scratch.dpc_dx,
            dpc_dbhp=scratch.dpc_dbhp,
            system_buffer=scratch.system,
            right_hand_side_buffer=scratch.right_hand_side,
            dq_dx_buffer=scratch.dq_dx,
            dq_dbhp=scratch.dq_dbhp,
        )
    else:
        solve_rate_derivatives(
            count=count,
            dq_dpc=scratch.dq_dpc,
            dq_dx_direct_buffer=scratch.dq_dx_direct,
            dq_dqg=scratch.dq_dqg,
            dq_dq_composition_buffer=scratch.dq_dq_composition,
            dpc_dq_buffer=scratch.dpc_dq,
            dpc_dx_buffer=scratch.dpc_dx,
            dpc_dbhp=scratch.dpc_dbhp,
            system_buffer=scratch.system,
            right_hand_side_buffer=scratch.right_hand_side,
            dq_dx_buffer=scratch.dq_dx,
            dq_dbhp=scratch.dq_dbhp,
        )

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
    compute_response_of_well(
        row=row,
        code=code,
        weight_oil=weight_oil,
        weight_water=weight_water,
        weight_gas=weight_gas,
        inputs=inputs,
        derivative_outputs=derivative_outputs,
    )
    return DONE


@numba.njit(cache=True, parallel=True, nogil=True)
def compute_wells_derivatives_kernel(
    rows: IntArray[OneDimension],
    done: IntArray[OneDimension],
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    settings: CompiledSettings,
    fluids: ConnectionFluids,
    all_derivatives: ConnectionDerivatives,
    outputs: CompiledWellOutputs,
    derivative_outputs: CompiledDerivativeOutputs,
) -> None:
    """
    Computes the derivatives of the wells in `rows`, in parallel, each as `differentiate_well`
    does. Each well works in buffers of its own, and writes only its own rows and blocks.

    :param rows: The rows of the wells to compute.
    :param done: Per well, receives `DONE` or `DEFERRED` for each well in `rows`.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param settings: Numbers shared by every well.
    :param fluids: Stacked reservoir conditions at the connections of those wells.
    :param all_derivatives: Stacked derivatives of those conditions.
    :param outputs: The resolved wells.
    :param derivative_outputs: Where the derivatives and the response are written.
    """
    for index in numba.prange(rows.shape[0]):
        row = rows[index]
        done[row] = differentiate_well(
            row=row,
            inputs=inputs,
            wellbores=wellbores,
            settings=settings,
            fluids=fluids,
            all_derivatives=all_derivatives,
            outputs=outputs,
            derivative_outputs=derivative_outputs,
        )


def compute_wells_derivatives(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None,
    stacked_fluids: tuple[ConnectionFluids, IntArray[OneDimension]],
    stacked_derivatives: ConnectionDerivatives,
    bhp_response: FloatArray[TwoDimensions],
    plan_cache: dict[str, typing.Any] | None = None,
) -> IntArray[OneDimension]:
    """
    Computes the derivatives of every well it can take in one compiled pass, and the response of
    their bottom-hole pressures to their cells.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, resolved, updated in place for the wells taken.
    :param spec: Solver tunables the wells were resolved with.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any.
    :param stacked_fluids: The connection fluids of every well in one array per property, well
        after well, and where each well's begin.
    :param stacked_derivatives: How those fluids change with the cells' unknowns, in the same
        order.
    :param bhp_response: Shape `(n_perforations, 3)`. Written for the wells taken.
    :param plan_cache: Passed to `select_wells`.
    :returns: The rows of the wells it did not take, for `compute_well_derivatives`.
    """
    n_wells = len(compiled_system.names)
    everything = np.arange(n_wells)
    dtype = np.dtype(get_compute_dtype())
    if (
        stacked_fluids[0].pressures.dtype != dtype
        or stacked_derivatives.ds_dx.dtype != dtype
        or workspace.dq_dx_connection.dtype != dtype
        or bhp_response.dtype != dtype
    ):
        return typing.cast("IntArray[OneDimension]", everything)

    selection = select_wells(
        compiled_system=compiled_system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=get_tubing_performance,
        get_surface_sample=get_surface_sample,
        plan_cache=plan_cache,
    )
    if selection is None or not selection.taken:
        return typing.cast("IntArray[OneDimension]", everything)

    fluid_starts = np.full(n_wells, -1, dtype=np.int64)
    fluid_starts[selection.taken] = stacked_fluids[1][selection.taken]
    inputs = build_well_inputs(
        compiled_system=compiled_system,
        selection=selection,
        fluid_starts=fluid_starts,
        dtype=dtype,
    )
    done = np.zeros(n_wells, dtype=np.int64)
    taken_rows = np.asarray(selection.taken, dtype=np.int64)
    flowing_counts = np.diff(inputs.flowing_offsets)
    kernel_rows = order_wells_for_threads(
        rows=taken_rows,  # type: ignore[arg-type]
        relative_costs=flowing_counts[taken_rows] ** 2,  # type: ignore[arg-type]
        thread_count=numba.get_num_threads(),
        chunk_size=0,
    )
    compute_wells_derivatives_kernel(
        rows=kernel_rows,  # type: ignore[arg-type]
        done=done,
        inputs=inputs,
        wellbores=get_compiled_wellbores(selection=selection),
        settings=build_settings(compiled_system=compiled_system, spec=spec, dtype=dtype),
        fluids=stacked_fluids[0],
        all_derivatives=stacked_derivatives,
        outputs=build_well_outputs(workspace=workspace),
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
    return typing.cast("IntArray[OneDimension]", np.flatnonzero(done != DONE))
