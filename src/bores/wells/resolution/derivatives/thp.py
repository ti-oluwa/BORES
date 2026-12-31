"""The tubing head pressure of a well, and how it moves with the cells and the bottom-hole pressure."""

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
from bores.wells.hydraulics.base import (
    ConnectionFluids,
)
from bores.wells.resolution.derivatives.connections import (
    get_step,
)
from bores.wells.resolution.sweep.inputs import (
    CompiledSurfaceSamples,
    CompiledTubingFluidTables,
    CompiledVFPTables,
    CompiledWellbores,
)
from bores.wells.resolution.tubing.heads import (
    DATUM_TOLERANCE,
    compute_thp,
)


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

    relative_step: Number
    """Relative size of the step of the finite differences."""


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
    step = get_step(value=value, scale=scale, relative_step=probe.relative_step)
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
    unknowns: directly against the pressure and the rates it is found from, and through those
    rates against everything they respond to.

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

    bhp_step = get_step(value=pressure, scale=1.0, relative_step=probe.relative_step)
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
