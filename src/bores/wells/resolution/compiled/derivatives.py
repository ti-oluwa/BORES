"""
The derivatives of many wells in one compiled pass, spread across threads.

`compute_wells_derivatives` takes every well in effect in one call that runs the kernels well after
well, together with the response of the well's bottom-hole pressure to its cells
(`compute_bhp_response` of the solver). A well that is shut, stopped, held to a rate of zero, held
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
    PhaseValues,
    TwoDimensions,
)
from bores.wells.compile import UNSET_INT, CompiledWellSystem, ProducerControlModeTag
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionDerivatives,
    ConnectionFluids,
)
from bores.wells.resolution.compiled.common import (
    BEGGS_AND_BRILL,
    GRAY,
    HAGEDORN_BROWN,
    HELD_PRESSURE,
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
    is_well_stopped,
)
from bores.wells.resolution.compiled.inputs import (
    CompiledSettings,
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
    CompiledWellInputs,
    CompiledWellOutputs,
    slice_connection_fluids,
)
from bores.wells.resolution.compiled.plan import (
    WellPass,
    order_wells_for_threads,
    refresh_well_targets,
)
from bores.wells.resolution.compiled.tubing import (
    DATUM_TOLERANCE,
    compute_thp,
    compute_well_zero_flow_density,
    get_tubing_fluid_table,
)
from bores.wells.resolution.derivatives import (
    WALK_BEGGS_BRILL,
    WALK_BEGGS_BRILL_FROM_TABLE,
    WALK_GRAY,
    WALK_GRAY_FROM_TABLE,
    WALK_HAGEDORN_BROWN,
    WALK_HAGEDORN_BROWN_FROM_TABLE,
    WALK_HOMOGENEOUS,
    WALK_HOMOGENEOUS_FROM_TABLE,
    WALK_HYDROSTATIC,
    WALK_TOKENS,
    WALK_WOLDESEMAYAT_GHAJAR,
    WALK_WOLDESEMAYAT_GHAJAR_FROM_TABLE,
    WalkSetup,
    compute_connection_partials,
    convert_to_surface,
    differentiate_pressures,
    differentiate_pressures_by_segment,
    differentiate_pressures_with_cells,
    get_step,
    solve_rate_derivatives_by_pressure,
    write_well_derivatives,
)
from bores.wells.resolution.status import (
    FIRST_FAILURE_CODE,
    NON_FINITE_DERIVATIVE,
    RESOLVED,
    UNEXPECTED_FAILURE,
    raise_well_failures,
)
from bores.wells.workspace import (
    STREAM_COMPONENTS,
    DerivativeScratch,
    PerforationWorkspace,
    WellsWorkspace,
)

__all__ = [
    "CompiledDerivativeOutputs",
    "compute_wells_derivatives",
    "compute_wells_derivatives_kernel",
    "stack_connection_derivatives",
]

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
WALK_HOMOGENEOUS_FROM_TABLE_TOKEN = WALK_TOKENS[WALK_HOMOGENEOUS_FROM_TABLE]
WALK_BEGGS_BRILL_FROM_TABLE_TOKEN = WALK_TOKENS[WALK_BEGGS_BRILL_FROM_TABLE]
WALK_HAGEDORN_BROWN_FROM_TABLE_TOKEN = WALK_TOKENS[WALK_HAGEDORN_BROWN_FROM_TABLE]
WALK_GRAY_FROM_TABLE_TOKEN = WALK_TOKENS[WALK_GRAY_FROM_TABLE]
WALK_WOLDESEMAYAT_GHAJAR_FROM_TABLE_TOKEN = WALK_TOKENS[WALK_WOLDESEMAYAT_GHAJAR_FROM_TABLE]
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


@numba.njit(cache=True, error_model="numpy")
def get_weight(flag: Boolean) -> Number:
    """
    Turns whether a phase counts into its weight.

    :param flag: Whether the phase counts.
    :returns: One if it does, zero if not.
    """
    return 1.0 if flag else 0.0


@numba.njit(cache=True, error_model="numpy")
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


@numba.njit(cache=True, error_model="numpy")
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
    is_injector = inputs.well_kinds[row] == INJECTOR_KIND
    if is_well_stopped(
        open_status=inputs.open_statuses[row],
        is_injector=is_injector,
        mode=inputs.control_modes[row],
        target_rate=inputs.target_rates[row],
    ):
        # Held to no flow in total, whatever it was asked for: every phase at the surface for a
        # producer, and the injected phase at the reservoir for an injector
        if is_injector:
            injected_oil, injected_water, injected_gas = get_injected_phases(
                phase=inputs.injected_phases[row]
            )
            return (
                QUANTITY_RESERVOIR_RATE,
                get_weight(flag=injected_oil),
                get_weight(flag=injected_water),
                get_weight(flag=injected_gas),
            )
        return QUANTITY_SURFACE_RATE, 1.0, 1.0, 1.0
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


@numba.njit(cache=True, error_model="numpy")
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
    does: `-dr/dx / dr/dbhp` for the control `r` the well is held to, a rate or its tubing head
    pressure.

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
            value = -dr_dx / dr_dbhp
            response[index, slot] = value if math.isfinite(value) else 0.0


@numba.njit(cache=True, error_model="numpy")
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


@numba.njit(cache=True, error_model="numpy")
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


@numba.njit(cache=True, error_model="numpy")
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


@numba.njit(cache=True, error_model="numpy")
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
        dq_dstream=np.full(3 * STREAM_COMPONENTS * count, np.nan),
        dstream_dq=np.full(3 * STREAM_COMPONENTS * count, np.nan),
        dstream_dx=np.full(3 * STREAM_COMPONENTS * count, np.nan),
        stream_dpc=np.full(STREAM_COMPONENTS * count, np.nan),
        stream_dcells=np.full(STREAM_COMPONENTS * size, np.nan),
        stream_total=np.full(STREAM_COMPONENTS * (size + 1), np.nan),
        system=np.full(size * size, np.nan),
        right_hand_side=np.full(size * (size + 1), np.nan),
        dq_dx=np.full(size * size, np.nan),
        dq_dbhp=np.full(size, np.nan),
        dqs_dx=np.full(size * size, np.nan),
        dqs_dbhp=np.full(size, np.nan),
    )


class ThpProbe(typing.NamedTuple):
    """What a finite difference of a well's tubing head pressure evaluates it with."""

    wellbores: CompiledWellbores
    """The correlation and tubing fluid table of every well."""

    surface_samples: CompiledSurfaceSamples
    """The surface samples of every well."""

    vfps: CompiledVFPTables
    """The VFP table of every well."""

    tubing_fluids: CompiledTubingFluidTables
    """The tubing fluid table of every well."""

    row: Integer
    """The well's row."""

    reference_depth: Number
    """The well's bottom-hole pressure datum."""

    is_injector: Boolean
    """Whether the well is an injector."""

    flows: NumberArray[OneDimension]
    """Per phase, oil, water and gas, `1` if it counts toward the rates the tubing carries."""

    fluids: ConnectionFluids
    """Reservoir conditions at the well's connections."""

    zero_flow_density: Number
    """Density of the column when nothing flows."""

    reservoir_rates: NumberArray[OneDimension]
    """The well's reservoir-condition oil, water and gas rates. Perturbed and restored in place."""

    surface_rates: NumberArray[OneDimension]
    """The well's surface-condition oil, water and gas rates. Perturbed and restored in place."""

    oil_rates: NumberArray[OneDimension]
    """Reservoir-condition oil rate at each connection. Perturbed and restored in place."""

    water_rates: NumberArray[OneDimension]
    """Reservoir-condition water rate at each connection. Perturbed and restored in place."""

    gas_rates: NumberArray[OneDimension]
    """Reservoir-condition gas rate at each connection. Perturbed and restored in place."""


@numba.njit(cache=True, error_model="numpy")
def probe_thp(probe: ThpProbe, pressure: Number) -> Number:
    """
    Evaluates a well's tubing head pressure at a bottom-hole pressure, with the rates the probe
    holds now. A phase the tubing does not carry has no rate.

    :param probe: What the well is evaluated with.
    :param pressure: The bottom-hole pressure.
    :returns: The tubing head pressure.
    """
    flows = probe.flows
    return compute_thp(
        wellbores=probe.wellbores,
        surface_samples=probe.surface_samples,
        vfps=probe.vfps,
        tubing_fluids=probe.tubing_fluids,
        row=probe.row,
        reference_depth=probe.reference_depth,
        reference_pressure=pressure,
        rates=PhaseValues(
            oil=probe.reservoir_rates[0] if flows[0] > 0.0 else 0.0,
            water=probe.reservoir_rates[1] if flows[1] > 0.0 else 0.0,
            gas=probe.reservoir_rates[2] if flows[2] > 0.0 else 0.0,
        ),
        surface_rates=PhaseValues(
            oil=probe.surface_rates[0] if flows[0] > 0.0 else 0.0,
            water=probe.surface_rates[1] if flows[1] > 0.0 else 0.0,
            gas=probe.surface_rates[2] if flows[2] > 0.0 else 0.0,
        ),
        is_injector=probe.is_injector,
        fluids=probe.fluids,
        connection_oil_rates=probe.oil_rates,
        connection_water_rates=probe.water_rates,
        connection_gas_rates=probe.gas_rates,
        zero_flow_density=probe.zero_flow_density,
    )


@numba.njit(cache=True, error_model="numpy")
def difference_thp(
    probe: ThpProbe,
    target: NumberArray[OneDimension],
    position: Integer,
    scale: Number,
    pressure: Number,
) -> Number:
    """
    Differentiates the tubing head pressure against one entry of an array of rates, centrally
    unless the entry is too small for a step, as `differentiate_tubing_head_pressure` does.

    :param probe: What the well is evaluated with. `target` is one of its arrays.
    :param target: The array whose entry is perturbed, and restored.
    :param position: Which entry.
    :param scale: What the size of the step is relative to.
    :param pressure: The bottom-hole pressure.
    :returns: The derivative.
    """
    value = target[position]
    step = get_step(value=value, scale=scale)
    if abs(value) > 2.0 * step:
        target[position] = value + step
        upper = probe_thp(probe=probe, pressure=pressure)
        target[position] = value - step
        lower = probe_thp(probe=probe, pressure=pressure)
        target[position] = value
        return (upper - lower) / (2.0 * step)

    target[position] = value + step
    upper = probe_thp(probe=probe, pressure=pressure)
    target[position] = value
    return (upper - probe_thp(probe=probe, pressure=pressure)) / step


@numba.njit(cache=True, error_model="numpy")
def differentiate_thp(
    probe: ThpProbe,
    pressure: Number,
    flowing_rows: IntArray[OneDimension],
    start: Integer,
    stop: Integer,
    dq_dx: NumberArray[OneDimension],
    dq_dbhp: NumberArray[OneDimension],
    derivative_outputs: CompiledDerivativeOutputs,
) -> None:
    """
    Differentiates a well's tubing head pressure against its bottom-hole pressure and its cells'
    unknowns, as `compute_well_derivatives` does: directly against the pressure and the rates it
    is found from, and through those rates against everything they respond to.

    A VFP table reads surface rates only, so its derivatives with the reservoir-condition rates are
    zero, and so are its derivatives with the rate at each connection, unless its datum depth
    differs from the reference depth, when the weight of the column between them depends on them.

    :param probe: What the well is evaluated with. Its rates are those the well resolved to.
    :param pressure: The well's bottom-hole pressure.
    :param flowing_rows: The rows of the well's flowing connections.
    :param start: Where the well's connections start in the per-connection arrays.
    :param stop: Where they stop.
    :param dq_dx: The well's connection rates against its cells' unknowns, flat, three per
        connection in each direction.
    :param dq_dbhp: The well's connection rates against its bottom-hole pressure.
    :param derivative_outputs: Where the derivatives are, and where these are written.
    """
    row = probe.row
    count = flowing_rows.shape[0]
    size = 3 * count
    derivative_outputs.dthp_dbhp[row] = math.nan
    derivative_outputs.dthp_dx[start:stop] = math.nan

    bhp_step = get_step(value=pressure, scale=1.0)
    direct = (
        probe_thp(probe=probe, pressure=pressure + bhp_step)
        - probe_thp(probe=probe, pressure=pressure - bhp_step)
    ) / (2.0 * bhp_step)
    rate_scale = max(
        abs(probe.reservoir_rates[0]),
        abs(probe.reservoir_rates[1]),
        abs(probe.reservoir_rates[2]),
        1.0,
    )
    surface_scale = max(
        abs(probe.surface_rates[0]),
        abs(probe.surface_rates[1]),
        abs(probe.surface_rates[2]),
        1.0,
    )
    is_table = probe.wellbores.tags[probe.row] < 0
    dthp_dq = np.zeros(3)
    dthp_dqs = np.zeros(3)
    for phase in range(3):
        if probe.flows[phase] > 0.0:
            if not is_table:
                dthp_dq[phase] = difference_thp(
                    probe=probe,
                    target=probe.reservoir_rates,
                    position=phase,
                    scale=rate_scale,
                    pressure=pressure,
                )
            dthp_dqs[phase] = difference_thp(
                probe=probe,
                target=probe.surface_rates,
                position=phase,
                scale=surface_scale,
                pressure=pressure,
            )

    dthp_dbhp = direct
    for phase in range(3):
        dthp_dbhp += dthp_dq[phase] * derivative_outputs.dq_dbhp_well[row, phase]
        dthp_dbhp += dthp_dqs[phase] * derivative_outputs.dqs_dbhp_well[row, phase]
    dthp_dx = np.zeros((count, 3))
    for connection in range(count):
        well_row = flowing_rows[connection]
        for slot in range(3):
            total = 0.0
            for phase in range(3):
                total += dthp_dq[phase] * derivative_outputs.dq_dx_well[well_row, phase, slot]
            for phase in range(3):
                total += dthp_dqs[phase] * derivative_outputs.dqs_dx_well[well_row, phase, slot]
            dthp_dx[connection, slot] = total

    weighs_column = (
        is_table
        and abs(probe.vfps.datum_depths[probe.vfps.well_indices[row]] - probe.reference_depth)
        > DATUM_TOLERANCE
    )
    if weighs_column:
        gradient = np.zeros(size)
        for connection in range(count):
            gradient[3 * connection] = difference_thp(
                probe=probe,
                target=probe.oil_rates,
                position=connection,
                scale=rate_scale,
                pressure=pressure,
            )
            gradient[3 * connection + 1] = difference_thp(
                probe=probe,
                target=probe.water_rates,
                position=connection,
                scale=rate_scale,
                pressure=pressure,
            )
            gradient[3 * connection + 2] = difference_thp(
                probe=probe,
                target=probe.gas_rates,
                position=connection,
                scale=rate_scale,
                pressure=pressure,
            )
        for index in range(size):
            dthp_dbhp += gradient[index] * dq_dbhp[index]
        for index in range(size):
            for column in range(size):
                dthp_dx[column // 3, column % 3] += gradient[index] * dq_dx[index * size + column]

    derivative_outputs.dthp_dbhp[row] = dthp_dbhp
    for connection in range(count):
        for slot in range(3):
            derivative_outputs.dthp_dx[flowing_rows[connection], slot] = dthp_dx[connection, slot]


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
) -> Integer:
    """
    Computes one resolved well's derivatives and the response of its bottom-hole pressure, as
    `compute_well_derivatives` and `compute_bhp_response` do, for a well that is open. A well held
    to its tubing head pressure also gets that pressure's derivatives.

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

    code, weight_oil, weight_water, weight_gas = get_control_code(
        row=row, inputs=inputs, outputs=outputs
    )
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
    from_table = tubing_fluids.pressures_from_table[row] == 1
    if tag >= 0 and settings.pressure_kind != HELD_PRESSURE:
        index = wellbores.indices[row]
        scale = wellbores.unit_scales[row]
        if tag == HOMOGENEOUS:
            if from_table:
                table = get_tubing_fluid_table(
                    tables=tubing_fluids, index=tubing_fluids.well_indices[row]
                )
                differentiate_walk(
                    token=WALK_HOMOGENEOUS_FROM_TABLE_TOKEN,
                    setup=WalkSetup(
                        model=wellbores.homogeneous[index],
                        unit_scale=scale,
                        tubing_fluid_table=table,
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
            if from_table:
                table = get_tubing_fluid_table(
                    tables=tubing_fluids, index=tubing_fluids.well_indices[row]
                )
                differentiate_walk(
                    token=WALK_BEGGS_BRILL_FROM_TABLE_TOKEN,
                    setup=WalkSetup(
                        model=wellbores.beggs_and_brill[index],
                        unit_scale=scale,
                        tubing_fluid_table=table,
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
            if from_table:
                table = get_tubing_fluid_table(
                    tables=tubing_fluids, index=tubing_fluids.well_indices[row]
                )
                differentiate_walk(
                    token=WALK_HAGEDORN_BROWN_FROM_TABLE_TOKEN,
                    setup=WalkSetup(
                        model=wellbores.hagedorn_brown[index],
                        unit_scale=scale,
                        tubing_fluid_table=table,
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
            if from_table:
                table = get_tubing_fluid_table(
                    tables=tubing_fluids, index=tubing_fluids.well_indices[row]
                )
                differentiate_walk(
                    token=WALK_GRAY_FROM_TABLE_TOKEN,
                    setup=WalkSetup(
                        model=wellbores.gray[index],
                        unit_scale=scale,
                        tubing_fluid_table=table,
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
            if from_table:
                table = get_tubing_fluid_table(
                    tables=tubing_fluids, index=tubing_fluids.well_indices[row]
                )
                differentiate_walk(
                    token=WALK_WOLDESEMAYAT_GHAJAR_FROM_TABLE_TOKEN,
                    setup=WalkSetup(
                        model=wellbores.woldesemayat_ghajar[index],
                        unit_scale=scale,
                        tubing_fluid_table=table,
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
                reference_depth=reference_depth,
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
            ),
            pressure=bhp,
            flowing_rows=flowing_rows,  # type: ignore[arg-type]
            start=start,
            stop=stop,
            dq_dx=scratch.dq_dx[: size * size],  # type: ignore[arg-type]
            dq_dbhp=scratch.dq_dbhp[:size],  # type: ignore[arg-type]
            derivative_outputs=derivative_outputs,
        )
    compute_response_of_well(
        row=row,
        code=code,
        weight_oil=weight_oil,
        weight_water=weight_water,
        weight_gas=weight_gas,
        inputs=inputs,
        derivative_outputs=derivative_outputs,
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
    :returns: What `differentiate_well` gives, or `UNEXPECTED_FAILURE`.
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
        )
    except Exception:
        code = UNEXPECTED_FAILURE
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
) -> None:
    """
    Computes the derivatives of the wells in `rows`, in parallel, each as `differentiate_well`
    does. Each well works in buffers of its own, and writes only its own rows and blocks. A well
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
    """
    for index in numba.prange(rows.shape[0]):
        row = rows[index]
        code = differentiate_well_safely(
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
        )
        if code >= FIRST_FAILURE_CODE:
            outputs.statuses[row] = code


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
            *(np.zeros((0,) * 1 + (3,) * (rank - 1), dtype=dtype) for rank in ranks)
        )  # type: ignore[arg-type]
    return ConnectionDerivatives(
        *(
            np.concatenate([field[index] for field in derivatives]).astype(dtype, copy=False)
            for index in range(len(ConnectionDerivatives._fields))
        )
    )  # type: ignore[arg-type]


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

    rows = np.flatnonzero(wells_pass.selection.in_effect)
    if rows.size == 0:
        return typing.cast("IntArray[OneDimension]", rows)

    refresh_well_targets(
        compiled_system=compiled_system, workspace=workspace, wells_pass=wells_pass
    )
    flowing_counts = np.diff(wells_pass.inputs.flowing_offsets)
    kernel_rows = order_wells_for_threads(
        rows=rows,  # type: ignore[arg-type]
        relative_costs=flowing_counts[rows] ** 2,  # type: ignore[arg-type]
        thread_count=numba.get_num_threads(),
        chunk_size=0,
    )
    compute_wells_derivatives_kernel(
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
