"""Compiled (buffer-reuse) structures for the well-control resolution."""

import math
import typing

import numba
import numpy as np

from bores.errors import ValidationError
from bores.precision import COMPUTE_DTYPE
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
    ThreeDimensions,
    TwoDimensions,
)
from bores.wells.hydraulics.base import CONNECTION_FLUID_FIELD_COUNT, BranchTree, ConnectionFluids
from bores.wells.resolution.status import DETAIL_COLUMNS
from bores.wells.runtime.compile import UNSET_INT

STREAM_COMPONENTS = 6
"""
How many quantities a reversed producer connection's split can depend on: the oil, water and gas
of the well's surface stream, then the oil, water and gas volumes the forward connections flow at
reservoir conditions, which the split follows where the stream cannot be split at the cell.
"""

__all__ = [
    "STREAM_COMPONENTS",
    "ConnectionRates",
    "DerivativeScratch",
    "PerforationWorkspace",
    "WellsWorkspace",
    "accumulate_rates",
    "accumulate_well_volumes",
    "apply_connection_factor_corrections",
    "build_derivative_scratch",
    "build_thread_derivative_scratch",
    "build_wells_workspace",
    "compute_perforation_drawdown",
    "get_injectivity_multiplier",
    "get_mixture_fractions",
    "sum_connection_rates",
]


class PerforationWorkspace(typing.NamedTuple):
    """
    One well's active-connection data for the resolution hot path.

    Built once per well per control resolution call, and reused across every
    fixed-point and bisection iteration within that call.

    The per-connection values never change mid-resolution, and `connection_pressures`
    is a scratch buffer callers overwrite in place on every iteration.
    The other arrays are read-only for the duration of a control resolution call.
    """

    surface_rate_weights: NumberArray[OneDimension]
    """What a unit of the oil, water and gas surface rate counts toward a rate target."""

    well_indices: NumberArray[OneDimension]
    """
    This well's active connections' connection factors, at the current
    fixed-point iteration. Equal to `static_well_indices` unless a
    non-Darcy correction is active, in which case this is overwritten in
    place every iteration from `static_well_indices` and the previous
    iteration's gas rate.
    """

    static_well_indices: NumberArray[OneDimension]
    """
    This well's active connections' connection factors, at zero rate.
    Never mutated during resolution. The non-Darcy correction recomputes
    `well_indices` from this array every iteration rather than
    compounding a previous correction.
    """

    connection_conductivities: NumberArray[OneDimension]
    """
    This well's active connections' Peaceman numerator, isolated from
    skin/geometry. `NaN` at a connection with an overridden well index,
    where there's no such decomposition. Feeds the non-Darcy correction;
    a `NaN` entry leaves that connection's well index at its static value.
    """

    d_factor: Number
    """This well's non-Darcy flow coefficient. `NaN` disables the correction."""

    d_coefficients: NumberArray[OneDimension]
    """
    This well's active connections' non-Darcy skin per unit of reservoir gas rate and of gas
    density over gas viscosity, from a correlation (`WDFACCOR`). `NaN` at a connection with no
    correlation. It adds to the skin the well's `d_factor` gives.
    """

    injectivity_pressures: NumberArray[OneDimension]
    """
    This well's active connections' pressure above which their factors grow (`WINJMULT`), `NaN`
    where there is no such rule.
    """

    injectivity_gradients: NumberArray[OneDimension]
    """
    This well's active connections' growth of the multiplier of their factors per unit of
    pressure above `injectivity_pressures`.
    """

    injectivity_modes: IntArray[OneDimension]
    """
    This well's active connections' `InjectivityModeTag`, which says whose pressure the
    multiplier follows and whether it falls back.
    """

    injectivity_peaks: NumberArray[OneDimension]
    """
    This well's active connections' largest multiplier so far, which an irreversible connection
    keeps.
    """

    allows_crossflow: Boolean
    """
    Whether this well allows its connections to flow in the opposite direction to the well. A
    connection with reversed drawdown is given zero flow when this is `False`.
    """

    connection_fluids: ConnectionFluids
    """Matching reservoir conditions at each connection."""

    representative_depths: NumberArray[OneDimension]
    """Representative depth of each connection, for hydrostatic pressure correction."""

    representative_measured_depths: NumberArray[OneDimension]
    """Representative measured depth of each connection along the wellbore, for friction."""

    reference_measured_depth: Number
    """Measured depth along the wellbore of this well's reference depth."""

    branches: BranchTree
    """How the branches of this well's wellbore join. No laterals for a well with a single bore."""

    connection_pressures: NumberArray[OneDimension]
    """Buffer for the flowing pressure at each connection, at this well's current BHP. Overwritten on every call."""

    connection_oil_rates: NumberArray[OneDimension]
    """
    Buffer for the reservoir-condition oil rate at each connection, 
    at this well's current BHP. Overwritten on every call.
    """

    connection_water_rates: NumberArray[OneDimension]
    """
    Buffer for the reservoir-condition water rate at each connection, 
    at this well's current BHP. Overwritten on every call.
    """

    connection_gas_rates: NumberArray[OneDimension]
    """
    Buffer for the reservoir-condition gas rate at each connection, 
    at this well's current BHP. Overwritten on every call.
    """

    dissolved_gas_ratios: NumberArray[OneDimension]
    """
    Gas each connection's oil holds in solution, per stock-tank barrel of oil. Multiplying a
    connection's surface oil rate by it gives the gas that oil brings to the surface in solution.
    """

    dissolved_gas_water_ratios: NumberArray[OneDimension]
    """
    Gas each connection's water holds in solution, per stock-tank barrel of water. Multiplying a
    connection's surface water rate by it gives the gas that water brings to the surface.
    """

    vaporized_oil_ratios: NumberArray[OneDimension]
    """
    Oil each connection's gas carries as vapor, in stock-tank barrels per standard cubic foot of
    gas. Multiplying a connection's free gas rate at the surface by it gives the oil that gas
    brings to the surface as condensate.
    """

    vaporized_water_ratios: NumberArray[OneDimension]
    """
    Water each connection's gas carries as vapor, in stock-tank barrels per standard cubic foot of
    gas. Multiplying a connection's free gas rate at the surface by it gives the water that gas
    brings to the surface.
    """

    stb_to_volume_factor: Number
    """
    Volume of one stock-tank barrel in the volume unit of reservoir rates. Reservoir rates are
    in volume per day, while oil and water rates at the surface are in stock-tank barrels per day.
    """


class DerivativeScratch(typing.NamedTuple):
    """
    Double-precision buffers the well derivative computation works in, sized once for the
    well with the most connections, so that computing a well's derivatives allocates none.

    For a well with `n` connections, `n <= max_connections`, each buffer is used through its
    first `n` (or `3 * n`, `3 * n * n`...) entries and reshaped there. The names give each
    buffer's logical shape, with `size` standing for `3 * n`.
    """

    oil_rates: NumberArray[OneDimension]
    """Shape `(n,)`. The final oil rate at each flowing connection."""

    water_rates: NumberArray[OneDimension]
    """Shape `(n,)`. The final water rate at each flowing connection."""

    gas_rates: NumberArray[OneDimension]
    """Shape `(n,)`. The final gas rate at each flowing connection."""

    connection_pressures: NumberArray[OneDimension]
    """Shape `(n,)`. The final pressure at each flowing connection."""

    well_indices: NumberArray[OneDimension]
    """Shape `(n,)`. Each flowing connection's well index after the non-Darcy correction."""

    dpc_dq: NumberArray[OneDimension]
    """Shape `(n, size)`. How each connection's pressure changes with every connection rate."""

    dpc_dbhp: NumberArray[OneDimension]
    """Shape `(n,)`. How each connection's pressure changes with the reference pressure."""

    dpc_dx: NumberArray[OneDimension]
    """
    Shape `(n, size)`. How each connection's pressure changes with the unknowns of every
    connection's cell, through the fluid properties the wellbore pressure is computed from, with
    the rates held fixed. Entry `(i, 3 * k + v)` is unknown `v` of connection `k`'s cell.
    """

    fluids: NumberArray[OneDimension]
    """
    Shape `(CONNECTION_FLUID_FIELD_COUNT, n)`. A copy of the well's connection fluids, one row per `ConnectionFluids` field in
    its order, which the derivative of the tubing head pressure shifts while it differences.
    """

    dq_dpc: NumberArray[OneDimension]
    """Shape `(n, 3)`. Each connection's rates against the pressure in the wellbore beside it."""

    dq_dx_direct: NumberArray[OneDimension]
    """Shape `(n, 3, 3)`. Each connection's rates against its cell's pressure and saturations."""

    dq_dqg: NumberArray[OneDimension]
    """Shape `(n, 3)`. Each connection's rates against its own gas rate, through non-Darcy flow."""

    dq_dstream: NumberArray[OneDimension]
    """
    Shape `(n, 3, STREAM_COMPONENTS)`. Entry `(i, a, c)` is how the phase `a` rate of a producer
    connection that takes its fluid from the well's stream changes with component `c` of the stream. Zero at a
    connection that does not.
    """

    dstream_dq: NumberArray[OneDimension]
    """
    Shape `(n, STREAM_COMPONENTS, 3)`. Entry `(k, c, a)` is how component `c` of the stream changes
    with the phase `a` rate of forward connection `k`. Zero at a connection that is not forward.
    """

    dstream_dx: NumberArray[OneDimension]
    """
    Shape `(n, STREAM_COMPONENTS, 3)`. Entry `(k, c, v)` is how component `c` of the stream changes with unknown
    `v` of forward connection `k`'s cell, through the fluid properties that turn its rates into
    surface rates, the rates held fixed.
    """

    stream_dpc: NumberArray[OneDimension]
    """
    Shape `(STREAM_COMPONENTS, n)`. How each component of the stream changes with the pressure in the wellbore
    beside each forward connection, through its rates.
    """

    stream_dcells: NumberArray[OneDimension]
    """
    Shape `(STREAM_COMPONENTS, size)`. How each component of the stream changes with the unknowns of every
    connection's cell, the pressures in the wellbore held.
    """

    stream_total: NumberArray[OneDimension]
    """
    Shape `(STREAM_COMPONENTS, size + 1)`. How each component of the stream changes with the unknowns of every
    connection's cell, then with the bottom-hole pressure, all effects included.
    """

    system: NumberArray[OneDimension]
    """Shape `(size, size)`. The matrix the total derivatives are solved with."""

    right_hand_side: NumberArray[OneDimension]
    """Shape `(size, size + 1)`. The cell unknowns' columns, then the bottom-hole pressure's."""

    dq_dx: NumberArray[OneDimension]
    """Shape `(size, size)`. The connection rates against the cell unknowns."""

    dq_dbhp: NumberArray[OneDimension]
    """Shape `(size,)`. The connection rates against the bottom-hole pressure."""

    dqs_dx: NumberArray[OneDimension]
    """Shape `(size, size)`. The surface component rates against the cell unknowns."""

    dqs_dbhp: NumberArray[OneDimension]
    """Shape `(size,)`. The surface component rates against the bottom-hole pressure."""


def build_derivative_scratch(*, max_connections: Integer) -> DerivativeScratch:
    """
    Allocates the buffers of `DerivativeScratch`.

    :param max_connections: The most connections any one well has.
    :returns: Buffers, all `NaN`, in double precision.
    """
    count = int(max_connections)
    size = 3 * count

    def buffer(entries: Integer) -> NumberArray[OneDimension]:
        return typing.cast(
            "NumberArray[OneDimension]", np.full(int(entries), np.nan, dtype=np.float64)
        )

    return DerivativeScratch(
        oil_rates=buffer(count),
        water_rates=buffer(count),
        gas_rates=buffer(count),
        connection_pressures=buffer(count),
        well_indices=buffer(count),
        dpc_dq=buffer(count * size),
        dpc_dbhp=buffer(count),
        dpc_dx=buffer(count * size),
        fluids=buffer(CONNECTION_FLUID_FIELD_COUNT * count),
        dq_dpc=buffer(count * 3),
        dq_dx_direct=buffer(count * 9),
        dq_dqg=buffer(count * 3),
        dq_dstream=buffer(3 * STREAM_COMPONENTS * count),
        dstream_dq=buffer(3 * STREAM_COMPONENTS * count),
        dstream_dx=buffer(3 * STREAM_COMPONENTS * count),
        stream_dpc=buffer(STREAM_COMPONENTS * count),
        stream_dcells=buffer(STREAM_COMPONENTS * size),
        stream_total=buffer(STREAM_COMPONENTS * (size + 1)),
        system=buffer(size * size),
        right_hand_side=buffer(size * (size + 1)),
        dq_dx=buffer(size * size),
        dq_dbhp=buffer(size),
        dqs_dx=buffer(size * size),
        dqs_dbhp=buffer(size),
    )


def build_thread_derivative_scratch(
    *, max_connections: Integer, thread_count: Integer
) -> DerivativeScratch:
    """
    Allocates the buffers of `DerivativeScratch` once for every thread of a parallel pass, each
    buffer one row per thread, so that a pass over the wells allocates none.

    :param max_connections: The most connections any one well has.
    :param thread_count: How many threads may work at once, the limit of the threading layer
        and not the number in use, so that a thread id is always inside the block.
    :returns: Buffers of shape `(thread_count, entries)`, in double precision. They are not
        initialized: the pass writes a buffer before it reads it.
    """
    single = build_derivative_scratch(max_connections=max_connections)
    return DerivativeScratch(
        *(np.zeros((int(thread_count), buffer.shape[0]), dtype=np.float64) for buffer in single)  # type: ignore[arg-type]
    )


class WellsWorkspace(typing.NamedTuple):
    """Every well's control-resolution result, one row per well."""

    bhps: NumberArray[OneDimension]
    """Shape `(n_wells,)`. `NaN` for a well not yet resolved this pass."""

    oil_rates: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Reservoir-condition oil phase rate."""

    water_rates: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Reservoir-condition water phase rate."""

    gas_rates: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Reservoir-condition gas phase rate."""

    surface_oil_rates: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Surface-condition oil phase rate."""

    surface_water_rates: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Surface-condition water phase rate."""

    surface_gas_rates: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Surface-condition gas phase rate."""

    thps: NumberArray[OneDimension]
    """Shape `(n_wells,)`. `NaN` where not computed."""

    active_limit_rows: IntArray[OneDimension]
    """
    Shape `(n_wells,)`. Row index into that well's slice of
    `CompiledLimits` identifying the currently-binding limit; `UNSET_INT`
    if none is binding.
    """

    economic_shutins: IntArray[OneDimension]
    """
    Shape `(n_wells,)`. `1` if an `EconomicLimit` shut this well in
    this pass, `0` otherwise.
    """

    connection_pressures: NumberArray[OneDimension]
    """
    Shape `(n_connections,)`, CSR-indexed by well the same way
    `CompiledPerforations`' own arrays are (use the same `well_offsets`
    to slice out one well's rows). Flowing pressure at each active
    connection, at that well's final governing BHP. `NaN` for a
    connection whose well hasn't been resolved this pass.

    Not zeroed for an economically shut-in well, as a shut well still has a
    real wellbore pressure profile at zero flow, only its rates are zero.
    """

    connection_oil_rates: NumberArray[OneDimension]
    """
    Shape `(n_connections,)` each, same CSR indexing as `connection_pressures`.
    Each active connection's own reservoir-condition oil phase rate, at that
    well's final governing BHP. Zeroed (not `NaN`) for a connection
    belonging to an economically shut-in well, matching `oil_rates`'s own zeroing. 
    `NaN` means "not resolved this pass", not "resolved to zero".
    """

    connection_water_rates: NumberArray[OneDimension]
    """
    Shape `(n_connections,)` each, same CSR indexing as `connection_pressures`.
    Each active connection's own reservoir-condition water phase rate, at that
    well's final governing BHP. Zeroed (not `NaN`) for a connection
    belonging to an economically shut-in well, matching `water_rates`'s own zeroing. 
    `NaN` means "not resolved this pass", not "resolved to zero".
    """

    connection_gas_rates: NumberArray[OneDimension]
    """
    Shape `(n_connections,)` each, same CSR indexing as `connection_pressures`.
    Each active connection's own reservoir-condition gas phase rate, at that
    well's final governing BHP. Zeroed (not `NaN`) for a connection
    belonging to an economically shut-in well, matching `gas_rates`'s own zeroing. 
    `NaN` means "not resolved this pass", not "resolved to zero".
    """

    derivative_offsets: IntArray[OneDimension]
    """
    Shape `(n_wells + 1,)`. Where each well's block starts in `dq_dx_connection`
    and `dqs_dx_connection`. A well with `n` connections has a block of
    `(3 * n) ** 2` entries, so its block is `derivative_offsets[w]:derivative_offsets[w + 1]`.
    All zero when the workspace was built without `well_offsets`, and then no derivatives are
    stored.
    """

    dq_dx_connection: NumberArray[OneDimension]
    """
    Each well's block, flattened row by row, of how its connections' reservoir-condition phase
    rates change with the primary unknowns of every one of its connections' cells. A well's
    block reshapes to `(3 * n, 3 * n)`. Row `3 * i + a` is phase `a` (oil, water, gas) at
    connection `i`. Column `3 * k + v` is unknown `v` (pressure, water saturation, gas
    saturation) of connection `k`'s cell. These are total derivatives: they include the change
    in the pressure at every connection that the change in rate makes through the wellbore, the
    change in that pressure that the cell's fluid properties make, the non-Darcy correction, and
    the reversed connections' dependence on the producing ones, with the well's bottom-hole
    pressure held fixed. A connection that is not flowing has zero
    rows and columns.
    """

    dqs_dx_connection: NumberArray[OneDimension]
    """
    As `dq_dx_connection`, for the surface-condition rate of each component at
    each connection: stock-tank oil, stock-tank water and standard gas, in that order. The gas
    that a producer's oil carries in solution and the oil its gas carries as vapor are included,
    so these are the rates at which the reservoir's components leave or enter through the well.
    """

    dq_dbhp_connection: NumberArray[TwoDimensions]
    """
    Shape `(n_connections, 3)`. How each connection's reservoir-condition oil, water and gas rates
    change with the well's bottom-hole pressure, indexed like `connection_pressures`. A total
    derivative, with every cell's unknowns held fixed.
    """

    dqs_dbhp_connection: NumberArray[TwoDimensions]
    """
    Shape `(n_connections, 3)`. As `dq_dbhp_connection`, for the surface-condition
    oil, water and gas component rates.
    """

    dq_dx_well: NumberArray[ThreeDimensions]
    """
    Shape `(n_connections, 3, 3)`. For the well each connection belongs to, how that well's
    total reservoir-condition oil, water and gas rates (axis 1) change with the pressure, water
    saturation and gas saturation (axis 2) of the cell at that connection, indexed like
    `connection_pressures`. These are the sums of the well's rows of `dq_dx_connection`
    and give the Jacobian row of a reservoir-volume-rate control.
    """

    dqs_dx_well: NumberArray[ThreeDimensions]
    """
    Shape `(n_connections, 3, 3)`. As `dq_dx_well`, for the well's total
    surface-condition oil, water and gas rates. A surface rate control's Jacobian row is the
    sum of these over the phases it counts.
    """

    dq_dbhp_well: NumberArray[TwoDimensions]
    """
    Shape `(n_wells, 3)`. How each well's total reservoir-condition oil, water and gas rates
    change with its own bottom-hole pressure.
    """

    dqs_dbhp_well: NumberArray[TwoDimensions]
    """
    Shape `(n_wells, 3)`. As `dq_dbhp_well`, for the surface-condition oil, water and
    gas rates.
    """

    dthp_dbhp: NumberArray[OneDimension]
    """
    Shape `(n_wells,)`. How each well's tubing head pressure changes with its own bottom-hole
    pressure, including the change in the rates that the bottom-hole pressure makes. `NaN` for
    a well with no tubing head pressure.
    """

    dthp_dx: NumberArray[TwoDimensions]
    """
    Shape `(n_connections, 3)`. For the well each connection belongs to, how that well's tubing
    head pressure changes with the pressure, water saturation and gas saturation of the cell at
    that connection, through the rates, with the bottom-hole pressure held fixed. `NaN` for a
    well with no tubing head pressure.
    """

    group_control_modes: IntArray[OneDimension]
    """
    Shape `(n_wells,)`. For a well configured for group control, the concrete control mode tag
    (`ProducerControlModeTag` or `InjectorControlModeTag`) its group's allocation gave it this
    pass; `UNSET_INT` for every other well and for a group-controlled well not yet allocated.
    The well's own configured control mode stays group control throughout.
    """

    group_target_rates: NumberArray[OneDimension]
    """
    Shape `(n_wells,)`. The rate target in `group_control_modes`' quantity that the well's group
    allocation gave it this pass, after any redistribution of a group's shortfall. `NaN` where
    `group_control_modes` is `UNSET_INT`.
    """

    potentials: NumberArray[TwoDimensions]
    """
    Shape `(n_wells, 4)`. Each well's potential surface oil, water and gas rates and reservoir
    volume rate at its bottom-hole pressure limit, which a group weighs a member without a guide
    rate by. `NaN` before the well has been solved.
    """

    group_weights: NumberArray[OneDimension]
    """
    Shape `(n_wells,)`. The weight the well's group shares its target by, as the last allocation
    wrote it.
    """

    cumulative_oil_volumes: NumberArray[OneDimension]
    """
    Shape `(n_wells,)`. Surface-condition oil volume each well has produced
    or injected since the start of the run. Never `NaN`. Always double
    precision, whatever the run's working precision, so a small step's volume is
    not lost against a large running total. Advanced by `accumulate_well_volumes`.
    """

    cumulative_water_volumes: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Same as `cumulative_oil_volumes`, for water."""

    cumulative_gas_volumes: NumberArray[OneDimension]
    """Shape `(n_wells,)`. Same as `cumulative_oil_volumes`, for gas."""

    statuses: IntArray[OneDimension]
    """
    Shape `(n_wells,)`, `int16`. What the last pass did with each well, a code of
    `bores.wells.resolution.status`: `RESOLVED`, `SHUT`, `NOT_ATTEMPTED`, or the failure that cost
    the well its solve. Not part of the step snapshot.
    """

    notices: IntArray[OneDimension]
    """
    Shape `(n_wells,)`, `int16`. Bit flags of what the last pass has to tell the user about each
    well that is not a failure: a rate or tubing head pressure target missed, a VFP table looked up
    outside its axes, a tubing head pressure that could not be found. The bits are the `NOTICE_*`
    constants of `bores.wells.resolution.status`.
    """

    failure_places: IntArray[OneDimension]
    """
    Shape `(n_wells,)`. Where a failure of the last pass was found: the row of a connection in the
    system's per-connection arrays, the row of a limit, or `-1` where it has no place.
    """

    failure_details: NumberArray[TwoDimensions]
    """
    Shape `(n_wells, DETAIL_COLUMNS)`, double precision. The numbers that explain a failure, the
    `DETAIL_*` columns of `bores.wells.resolution.status`. Meaningless for a well that did not fail.
    """


def build_wells_workspace(
    *,
    n_wells: Integer,
    n_connections: Integer,
    well_offsets: IntArray[OneDimension] | None = None,
) -> WellsWorkspace:
    """
    Builds an empty `WellsWorkspace` for a system of `n_wells` wells with
    `n_connections` active connections in total. To be called once at the start
    of a run. Every `resolve_control` call across every timestep updates rows in
    this same object in place.

    :param n_wells: Number of wells.
    :param n_connections: Total active connections across every well,
        matching `CompiledPerforations`' own row count. Sizes `connection_pressures`.
    :param well_offsets: Shape `(n_wells + 1,)`. Where each well's connections start, as
        `CompiledPerforations.well_offsets` gives it. Sizes the stored well derivatives. Without
        it no derivatives can be stored.
    :returns: `WellsWorkspace` with every row `NaN`/`UNSET_INT`/`0`.
    :raises ValidationError: If `well_offsets` does not match `n_wells` and `n_connections`.
    """
    if well_offsets is None:
        derivative_offsets = np.zeros(n_wells + 1, dtype=np.int64)
    else:
        offsets = np.asarray(well_offsets, dtype=np.int64)
        if offsets.shape != (n_wells + 1,) or offsets[-1] != n_connections:
            raise ValidationError(
                f"`well_offsets` must have {n_wells + 1} entries ending at {n_connections}; "
                f"got {offsets.tolist()}."
            )
        derivative_offsets = np.concatenate(([0], np.cumsum((3 * np.diff(offsets)) ** 2)))

    n_block_entries = int(derivative_offsets[-1])
    return WellsWorkspace(
        bhps=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        oil_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        water_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        gas_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        surface_oil_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        surface_water_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        surface_gas_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        thps=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        active_limit_rows=np.full(n_wells, UNSET_INT, dtype=np.int32),
        economic_shutins=np.zeros(n_wells, dtype=np.int32),
        connection_pressures=np.full(n_connections, np.nan, dtype=COMPUTE_DTYPE),
        connection_oil_rates=np.full(n_connections, np.nan, dtype=COMPUTE_DTYPE),
        connection_water_rates=np.full(n_connections, np.nan, dtype=COMPUTE_DTYPE),
        connection_gas_rates=np.full(n_connections, np.nan, dtype=COMPUTE_DTYPE),
        derivative_offsets=typing.cast("IntArray[OneDimension]", derivative_offsets),
        dq_dx_connection=np.full(n_block_entries, np.nan, dtype=COMPUTE_DTYPE),
        dqs_dx_connection=np.full(n_block_entries, np.nan, dtype=COMPUTE_DTYPE),
        dq_dbhp_connection=typing.cast(
            "NumberArray[TwoDimensions]", np.full((n_connections, 3), np.nan, dtype=COMPUTE_DTYPE)
        ),
        dqs_dbhp_connection=typing.cast(
            "NumberArray[TwoDimensions]", np.full((n_connections, 3), np.nan, dtype=COMPUTE_DTYPE)
        ),
        dq_dx_well=typing.cast(
            "NumberArray[ThreeDimensions]",
            np.full((n_connections, 3, 3), np.nan, dtype=COMPUTE_DTYPE),
        ),
        dqs_dx_well=typing.cast(
            "NumberArray[ThreeDimensions]",
            np.full((n_connections, 3, 3), np.nan, dtype=COMPUTE_DTYPE),
        ),
        dq_dbhp_well=typing.cast(
            "NumberArray[TwoDimensions]", np.full((n_wells, 3), np.nan, dtype=COMPUTE_DTYPE)
        ),
        dqs_dbhp_well=typing.cast(
            "NumberArray[TwoDimensions]", np.full((n_wells, 3), np.nan, dtype=COMPUTE_DTYPE)
        ),
        dthp_dbhp=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        dthp_dx=typing.cast(
            "NumberArray[TwoDimensions]", np.full((n_connections, 3), np.nan, dtype=COMPUTE_DTYPE)
        ),
        group_control_modes=np.full(n_wells, UNSET_INT, dtype=np.int32),
        group_target_rates=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        potentials=typing.cast(
            "NumberArray[TwoDimensions]", np.full((n_wells, 4), np.nan, dtype=COMPUTE_DTYPE)
        ),
        group_weights=np.full(n_wells, np.nan, dtype=COMPUTE_DTYPE),
        cumulative_oil_volumes=np.zeros(n_wells, dtype=np.float64),
        cumulative_water_volumes=np.zeros(n_wells, dtype=np.float64),
        cumulative_gas_volumes=np.zeros(n_wells, dtype=np.float64),
        statuses=np.zeros(n_wells, dtype=np.int16),
        notices=np.zeros(n_wells, dtype=np.int16),
        failure_places=np.full(n_wells, -1, dtype=np.int64),
        failure_details=np.zeros((n_wells, DETAIL_COLUMNS), dtype=np.float64),  # type: ignore[arg-type]
    )


class ConnectionRates(typing.NamedTuple):
    """Reservoir-condition rate of each phase at every one of a well's connections."""

    oil: NumberArray[OneDimension]
    """Oil rate at each connection."""

    water: NumberArray[OneDimension]
    """Water rate at each connection."""

    gas: NumberArray[OneDimension]
    """Gas rate at each connection."""


@numba.njit(cache=True, error_model="numpy")
def add_step_volumes(
    rates: NumberArray[OneDimension], volumes: NumberArray[OneDimension], step_size: Number
) -> None:
    """
    Adds one step's volume of a phase to each well's running total, in place, skipping any well
    whose rate is `NaN`.

    :param rates: Each well's rate of the phase over the step.
    :param volumes: Each well's running total of the phase.
    :param step_size: The step's size, in the run's time unit.
    """
    for well in range(volumes.shape[0]):
        if not np.isnan(rates[well]):
            volumes[well] += rates[well] * step_size


@numba.njit(cache=True, error_model="numpy")
def accumulate_well_volumes(workspace: WellsWorkspace, step_size: Number) -> None:
    """
    Adds one accepted time step's surface volumes to every well's running totals, in place.

    Each well's rate from the step just resolved is taken as constant over
    the whole step, which is exactly how an implicit step applies it. Call
    once per accepted step, after well control resolution and never for a
    rejected attempt, so totals stay exact no matter how rarely summaries
    are recorded. A well with a `NaN` rate (not yet resolved) adds nothing.

    :param workspace: The run's wells workspace.
    :param step_size: The accepted step's size, in the run's time unit.
    """
    add_step_volumes(
        rates=workspace.surface_oil_rates,
        volumes=workspace.cumulative_oil_volumes,
        step_size=step_size,
    )
    add_step_volumes(
        rates=workspace.surface_water_rates,
        volumes=workspace.cumulative_water_volumes,
        step_size=step_size,
    )
    add_step_volumes(
        rates=workspace.surface_gas_rates,
        volumes=workspace.cumulative_gas_volumes,
        step_size=step_size,
    )


@numba.njit(cache=True, error_model="numpy")
def sum_connection_rates(
    workspace: PerforationWorkspace, is_injector: Boolean
) -> tuple[PhaseValues, PhaseValues]:
    """
    Sums a well's per-connection rates, as the most recent solve left them in its
    `PerforationWorkspace`, into well totals of every phase.

    An injector's connections that flow against the well take back the phase it injects, so that
    phase's total is net of them. A producer's connection brings the gas its oil and water hold in
    solution and the oil and water its gas carries as vapor to the surface with it. An injector's phase is pure, so what it takes
    back carries neither.

    :param workspace: The well's perforation workspace.
    :param is_injector: Whether the well is an injector.
    :returns: `(rates, surface_rates)`, the reservoir- and surface-condition totals.
    """
    fluids = workspace.connection_fluids
    oil = workspace.connection_oil_rates
    water = workspace.connection_water_rates
    gas = workspace.connection_gas_rates
    carries = np.full(oil.shape[0], not is_injector, dtype=np.bool_)

    factor = workspace.stb_to_volume_factor
    surface_oil = oil / (fluids.oil_formation_volume_factors * factor)
    surface_free_gas = gas / fluids.gas_formation_volume_factors
    surface_water = water / (fluids.water_formation_volume_factors * factor)
    rates = PhaseValues(oil=oil.sum(), water=water.sum(), gas=gas.sum())
    surface_rates = PhaseValues(
        oil=(
            surface_oil + np.where(carries, surface_free_gas * workspace.vaporized_oil_ratios, 0.0)
        ).sum(),
        water=(
            surface_water
            + np.where(carries, surface_free_gas * workspace.vaporized_water_ratios, 0.0)
        ).sum(),
        gas=(
            surface_free_gas
            + np.where(carries, surface_oil * workspace.dissolved_gas_ratios, 0.0)
            + np.where(carries, surface_water * workspace.dissolved_gas_water_ratios, 0.0)
        ).sum(),
    )
    return rates, surface_rates


@numba.njit(cache=True, error_model="numpy")
def compute_perforation_drawdown(
    reservoir_pressure: Number, connection_pressure: Number, is_injector: Boolean
) -> Number:
    """
    Computes one connection's drawdown: the pressure difference driving
    flow at that connection.

    :param reservoir_pressure: Reservoir pressure at the connection.
    :param connection_pressure: Flowing wellbore pressure at the connection.
    :param is_injector: Whether this well is an injector.
    :returns: The driving pressure difference, clipped to `>= 0` so a connection with reversed
        drawdown contributes no forward flow. Reverse flow, where a well allows it, is added
        separately by `accumulate_rates`.
    """
    if is_injector:
        drawdown = connection_pressure - reservoir_pressure
    else:
        drawdown = reservoir_pressure - connection_pressure
    return max(drawdown, 0.0)


@numba.njit(cache=True, error_model="numpy")
def get_injectivity_multiplier(
    pressure: Number,
    fracture_pressure: Number,
    gradient: Number,
    peak: Number,
    is_irreversible: Boolean,
) -> Number:
    """
    Gives the multiplier of a connection's factor for the pressure of the injector it belongs to.

    :param pressure: The pressure the multiplier follows.
    :param fracture_pressure: The pressure above which the multiplier grows.
    :param gradient: How much the multiplier grows for a unit of pressure above the fracture
        pressure.
    :param peak: The largest multiplier the connection has had.
    :param is_irreversible: Whether the multiplier keeps the largest value it has had.
    :returns: `1 + gradient * (pressure - fracture_pressure)` above the fracture pressure and one
        below it, and at least `peak` for an irreversible connection.
    """
    multiplier = 1.0
    if pressure > fracture_pressure:
        multiplier = 1.0 + gradient * (pressure - fracture_pressure)
    if is_irreversible and multiplier < peak:
        return peak
    return multiplier


@numba.njit(cache=True, error_model="numpy")
def apply_connection_factor_corrections(
    static_well_indices: NumberArray[OneDimension],
    connection_conductivities: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    connection_pressures: NumberArray[OneDimension],
    gas_densities: NumberArray[OneDimension],
    gas_viscosities: NumberArray[OneDimension],
    d_factor: Number,
    d_coefficients: NumberArray[OneDimension],
    injectivity_pressures: NumberArray[OneDimension],
    injectivity_gradients: NumberArray[OneDimension],
    injectivity_modes: IntArray[OneDimension],
    injectivity_peaks: NumberArray[OneDimension],
    out_well_indices: NumberArray[OneDimension],
) -> None:
    """
    Corrects each connection's well index in place for what depends on the flow and the pressure:
    the non-Darcy (rate-dependent) skin, and the multiplier of an injector's connection factor
    above its fracture pressure.

    Recomputes from `static_well_indices` every call rather than compounding a previous
    correction, using `connection_gas_rates` and `connection_pressures` from the previous
    fixed-point iteration (lagged, avoiding an implicit solve). A connection with no conductivity
    decomposition (`NaN`) is left at its static well index by the non-Darcy corrections, as is
    every connection when `d_factor` itself is `NaN` and it has no `d_coefficients`.

    The skin of the well's `d_factor` is `d_factor * |q|` and that of a correlation is
    `d_coefficient * density / viscosity * |q|`, with `q` the connection's reservoir gas rate and
    the density and viscosity those of the gas phase in its cell. Both add to the resistance of the
    Peaceman equation, `1 / well_index`, as `skin / conductivity`.

    :param static_well_indices: Each connection's well index at zero rate.
    :param connection_conductivities: Each connection's Peaceman
        numerator, `NaN` at an overridden connection.
    :param connection_gas_rates: Each connection's own reservoir-condition
        gas rate from the previous iteration.
    :param connection_pressures: Each connection's flowing pressure from the previous iteration.
    :param gas_densities: The density of the gas in each connection's cell.
    :param gas_viscosities: The viscosity of the gas in each connection's cell.
    :param d_factor: This well's non-Darcy flow coefficient.
    :param d_coefficients: Each connection's correlation of non-Darcy skin, `NaN` for none.
    :param injectivity_pressures: Each connection's fracture pressure, `NaN` for none.
    :param injectivity_gradients: Each connection's growth of the multiplier per unit of pressure.
    :param injectivity_modes: Each connection's `InjectivityModeTag`.
    :param injectivity_peaks: Each connection's largest multiplier so far.
    :param out_well_indices: Buffer to write the corrected well index
        into, same shape as `static_well_indices`. May be
        `static_well_indices` itself only when the caller no longer needs
        the uncorrected value.
    """
    count = static_well_indices.shape[0]
    has_d_factor = not math.isnan(d_factor)
    well_pressure = math.nan
    for idx in range(count):
        well_index = static_well_indices[idx]
        conductivity = connection_conductivities[idx]
        if not math.isnan(conductivity):
            if has_d_factor:
                well_index = 1.0 / (
                    1.0 / well_index + d_factor * abs(connection_gas_rates[idx]) / conductivity
                )
            coefficient = d_coefficients[idx]
            if not math.isnan(coefficient):
                well_index = 1.0 / (
                    1.0 / well_index
                    + coefficient
                    * gas_densities[idx]
                    / gas_viscosities[idx]
                    * abs(connection_gas_rates[idx])
                    / conductivity
                )

        mode = injectivity_modes[idx]
        if mode != 0:
            pressure = connection_pressures[idx]
            if mode == 3:
                # One multiplier for the well, from the mean of its connections' pressures, which
                # is its bottom hole pressure to within the head between them
                if math.isnan(well_pressure):
                    well_pressure = 0.0
                    for other in range(count):
                        well_pressure += connection_pressures[other]
                    well_pressure /= count
                pressure = well_pressure

            well_index *= get_injectivity_multiplier(
                pressure=pressure,
                fracture_pressure=injectivity_pressures[idx],
                gradient=injectivity_gradients[idx],
                peak=injectivity_peaks[idx],
                is_irreversible=mode == 1,
            )
        out_well_indices[idx] = well_index


@numba.njit(cache=True, error_model="numpy")
def get_mixture_fractions(
    oil: Number,
    water: Number,
    gas: Number,
    oil_formation_volume_factor: Number,
    water_formation_volume_factor: Number,
    gas_formation_volume_factor: Number,
    dissolved_gas_ratio: Number,
    vaporized_oil_ratio: Number,
    dissolved_gas_water_ratio: Number,
    vaporized_water_ratio: Number,
    stb_to_volume_factor: Number,
) -> tuple[Number, Number, Number, Number, Boolean]:
    """
    Splits a stream of surface oil, water and gas into the oil, water and gas phases it makes at
    the conditions of one cell, as fractions of the volume it takes there.

    The oil phase holds the gas dissolved in it, the water phase the gas dissolved in it, and the
    gas phase the oil and the water vaporized in it. With `d = 1 - Rs * Rv - Rsw * Rvw` the free
    gas of the stream, the gas that is neither dissolved in its oil nor in its water, is
    `g = (gas - Rs * oil - Rsw * water) / d`, and the phase volumes are
    `oil_volume = (oil - Rv * g) * Bo * f`, `water_volume = (water - Rvw * g) * Bw * f` and
    `gas_volume = g * Bg`. A volume is negative where the stream holds less of a component than
    the cell's phase would hold in solution, which is meant, and conserves mass. Without water
    vapor (`Rvw = 0`) the water is the stream's own and the oil is
    `(oil - Rv * (gas - Rsw * water)) / d`.

    :param oil: Surface oil rate of the stream.
    :param water: Surface water rate of the stream.
    :param gas: Surface gas rate of the stream.
    :param oil_formation_volume_factor: `Bo` of the cell.
    :param water_formation_volume_factor: `Bw` of the cell.
    :param gas_formation_volume_factor: `Bg` of the cell.
    :param dissolved_gas_ratio: `Rs` of the cell.
    :param vaporized_oil_ratio: `Rv` of the cell.
    :param dissolved_gas_water_ratio: `Rsw` of the cell.
    :param vaporized_water_ratio: `Rvw` of the cell.
    :param stb_to_volume_factor: Reservoir volume of a stock-tank barrel.
    :returns: `(oil_fraction, water_fraction, gas_fraction, volume, composed)`, with `composed`
        `False`, and the fractions and volume zero, when `1 - Rs * Rv - Rsw * Rvw` is not positive
        or the volume is not positive and finite.
    """
    denominator = (
        1.0
        - dissolved_gas_ratio * vaporized_oil_ratio
        - dissolved_gas_water_ratio * vaporized_water_ratio
    )
    if not denominator > 0.0:
        return 0.0, 0.0, 0.0, 0.0, False

    if vaporized_water_ratio == 0.0:
        free_gas = gas - dissolved_gas_water_ratio * water
        oil_volume = (
            (oil - vaporized_oil_ratio * free_gas)
            / denominator
            * oil_formation_volume_factor
            * stb_to_volume_factor
        )
        gas_volume = (
            (free_gas - dissolved_gas_ratio * oil) / denominator * gas_formation_volume_factor
        )
        water_volume = water * water_formation_volume_factor * stb_to_volume_factor
    else:
        free_gas = (
            gas - dissolved_gas_ratio * oil - dissolved_gas_water_ratio * water
        ) / denominator
        oil_volume = (
            (oil - vaporized_oil_ratio * free_gas)
            * oil_formation_volume_factor
            * stb_to_volume_factor
        )
        gas_volume = free_gas * gas_formation_volume_factor
        water_volume = (
            (water - vaporized_water_ratio * free_gas)
            * water_formation_volume_factor
            * stb_to_volume_factor
        )
    volume = oil_volume + water_volume + gas_volume
    if not (volume > 0.0 and math.isfinite(volume)):
        return 0.0, 0.0, 0.0, 0.0, False

    return oil_volume / volume, water_volume / volume, gas_volume / volume, volume, True


@numba.njit(cache=True, error_model="numpy")
def accumulate_rates(
    connection_pressures: NumberArray[OneDimension],
    well_indices: NumberArray[OneDimension],
    reservoir_pressures: NumberArray[OneDimension],
    oil_mobilities: NumberArray[OneDimension],
    water_mobilities: NumberArray[OneDimension],
    gas_mobilities: NumberArray[OneDimension],
    oil_formation_volume_factors: NumberArray[OneDimension],
    water_formation_volume_factors: NumberArray[OneDimension],
    gas_formation_volume_factors: NumberArray[OneDimension],
    dissolved_gas_ratios: NumberArray[OneDimension],
    dissolved_gas_water_ratios: NumberArray[OneDimension],
    vaporized_oil_ratios: NumberArray[OneDimension],
    vaporized_water_ratios: NumberArray[OneDimension],
    stb_to_volume_factor: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    radial_flow_constant: Number,
    allows_crossflow: Boolean,
    out_connection_oil_rates: NumberArray[OneDimension],
    out_connection_water_rates: NumberArray[OneDimension],
    out_connection_gas_rates: NumberArray[OneDimension],
) -> tuple[Number, Number, Number, Number, Number, Number]:
    """
    Sums each relevant phase's reservoir-condition and surface-condition
    rate across every connection in a `PerforationWorkspace`, at a given
    set of connection pressures.

    Also writes each connection's own reservoir-condition contribution
    into the `out_connection_*` buffers, in the same pass.
    These feed the segmented hydraulics walk's `connection_phase_rates`,
    which needs each connection's individual rate rather than only the well total.

    :param connection_pressures: Flowing pressure at each connection.
    :param well_indices: `PerforationWorkspace.well_indices`.
    :param reservoir_pressures: `PerforationWorkspace.reservoir_pressures`.
    :param oil_mobilities: `PerforationWorkspace.oil_mobilities`.
    :param water_mobilities: `PerforationWorkspace.water_mobilities`.
    :param gas_mobilities: `PerforationWorkspace.gas_mobilities`.
    :param oil_formation_volume_factors: `PerforationWorkspace.oil_formation_volume_factors`.
    :param water_formation_volume_factors: `PerforationWorkspace.water_formation_volume_factors`.
    :param gas_formation_volume_factors: `PerforationWorkspace.gas_formation_volume_factors`.
    :param dissolved_gas_ratios: `PerforationWorkspace.dissolved_gas_ratios`.
    :param dissolved_gas_water_ratios: `PerforationWorkspace.dissolved_gas_water_ratios`.
    :param vaporized_oil_ratios: `PerforationWorkspace.vaporized_oil_ratios`.
    :param vaporized_water_ratios: `PerforationWorkspace.vaporized_water_ratios`.
    :param stb_to_volume_factor: `PerforationWorkspace.stb_to_volume_factor`.
    :param relevant_oil: Whether oil counts toward the primary target.
    :param relevant_water: Whether water counts toward the primary target.
    :param relevant_gas: Whether gas counts toward the primary target.
    :param is_injector: Whether this well is an injector.
    :param radial_flow_constant: `WellSolveOptions.radial_flow_constant` -
        converts `well_index * mobility * drawdown` (`compute_peaceman_well_index`'s
        own units, which have no 2*pi built in) into a real reservoir-condition
        rate in this simulation's own unit system.
    :param allows_crossflow: Whether a connection whose drawdown is reversed flows the other
        way instead of giving no flow. A producer's reversed connection takes fluid from the
        wellbore into the formation, in the proportions of the surface stream the well's other
        connections produce, split into phases at the reversed connection's own cell
        (`get_mixture_fractions`), so that oil, water and gas return in the proportion they came.
        Where the stream cannot be split there, the proportions are those of the forward
        reservoir-condition rates. An injector's reversed connection takes back the phase it
        injects and no other, with the total mobility of its cell as that phase flows in with, and
        carries no dissolved gas or vaporized oil or water. Both use the connection's own formation volume
        factors to find surface rates, and are negative in the connection and well rates. A producer with nothing flowing the normal way
        has no fluid to give a reversed connection, so those get no flow.
    :param out_connection_oil_rates: Written in place with each
        connection's own reservoir-condition oil rate (`0.0` if
        `relevant_oil` is `False`). `PerforationWorkspace.connection_oil_rates`.
    :param out_connection_water_rates: Water analogue of `out_connection_oil_rates`.
    :param out_connection_gas_rates: Gas analogue of `out_connection_oil_rates`.
    :returns: `(oil_rate, water_rate, gas_rate, surface_oil_rate,
        surface_water_rate, surface_gas_rate)` - reservoir- and surface-condition well totals. A
        non-relevant phase's rate is `0.0`. Surface oil and water rates are in stock-tank barrels
        per day and the surface gas rate in standard cubic feet per day. A producer's surface gas
        rate is the total, the gas that flows free at the connections plus the gas its oil carries
        in solution, and its surface oil rate is the total as well, the oil that flows as liquid
        plus the condensate its gas carries, and its surface water rate is the total too, the
        water that flows as liquid plus the vapor its gas carries. The reservoir-condition rates
        are those of the phases that flow at the connections.
    """
    oil_rate = 0.0
    water_rate = 0.0
    gas_rate = 0.0
    surface_oil_rate = 0.0
    surface_water_rate = 0.0
    surface_gas_rate = 0.0

    carries_dissolved_gas = relevant_gas and not is_injector
    carries_condensate = relevant_oil and not is_injector
    carries_water_vapor = relevant_water and not is_injector
    # What an injector pushes into a cell moves through the pore space of every fluid there, so
    # the injected phase flows with the total mobility, whichever phase it is. The cell's own
    # mobilities are what a reversed connection produces with
    injects_with_total_mobility = is_injector and (
        int(relevant_oil) + int(relevant_water) + int(relevant_gas) == 1
    )
    for idx in range(well_indices.shape[0]):
        total_mobility = oil_mobilities[idx] + water_mobilities[idx] + gas_mobilities[idx]
        forward_oil_mobility = (
            total_mobility if injects_with_total_mobility else oil_mobilities[idx]
        )
        forward_water_mobility = (
            total_mobility if injects_with_total_mobility else water_mobilities[idx]
        )
        forward_gas_mobility = (
            total_mobility if injects_with_total_mobility else gas_mobilities[idx]
        )
        drawdown = compute_perforation_drawdown(
            reservoir_pressure=reservoir_pressures[idx],
            connection_pressure=connection_pressures[idx],
            is_injector=is_injector,
        )
        well_index = well_indices[idx]

        out_connection_oil_rates[idx] = 0.0
        if relevant_oil or carries_dissolved_gas:
            contribution = radial_flow_constant * well_index * forward_oil_mobility * drawdown
            surface_oil_contribution = contribution / (
                oil_formation_volume_factors[idx] * stb_to_volume_factor
            )
            if relevant_oil:
                oil_rate += contribution
                surface_oil_rate += surface_oil_contribution
                out_connection_oil_rates[idx] = contribution
            if carries_dissolved_gas:
                surface_gas_rate += surface_oil_contribution * dissolved_gas_ratios[idx]

        if relevant_water:
            contribution = radial_flow_constant * well_index * forward_water_mobility * drawdown
            water_rate += contribution
            surface_water_contribution = contribution / (
                water_formation_volume_factors[idx] * stb_to_volume_factor
            )
            surface_water_rate += surface_water_contribution
            if carries_dissolved_gas:
                surface_gas_rate += surface_water_contribution * dissolved_gas_water_ratios[idx]
            out_connection_water_rates[idx] = contribution
        else:
            out_connection_water_rates[idx] = 0.0

        out_connection_gas_rates[idx] = 0.0
        if relevant_gas or carries_condensate or carries_water_vapor:
            contribution = radial_flow_constant * well_index * forward_gas_mobility * drawdown
            surface_free_gas_contribution = contribution / gas_formation_volume_factors[idx]
            if relevant_gas:
                gas_rate += contribution
                surface_gas_rate += surface_free_gas_contribution
                out_connection_gas_rates[idx] = contribution
            if carries_condensate:
                surface_oil_rate += surface_free_gas_contribution * vaporized_oil_ratios[idx]
            if carries_water_vapor:
                surface_water_rate += surface_free_gas_contribution * vaporized_water_ratios[idx]

    if allows_crossflow:
        forward_oil_rate = oil_rate
        forward_water_rate = water_rate
        forward_gas_rate = gas_rate
        forward_total_rate = forward_oil_rate + forward_water_rate + forward_gas_rate
        stream_oil_rate = surface_oil_rate
        stream_water_rate = surface_water_rate
        stream_gas_rate = surface_gas_rate
        for idx in range(well_indices.shape[0]):
            if is_injector:
                signed_drawdown = connection_pressures[idx] - reservoir_pressures[idx]
            else:
                signed_drawdown = reservoir_pressures[idx] - connection_pressures[idx]

            if signed_drawdown >= 0.0:
                continue

            reverse_drawdown = -signed_drawdown
            well_index = well_indices[idx]
            if is_injector:
                # An injector takes back the phase it injected and no other, with the total
                # mobility of the cell as the phase flows in with
                reverse_factor = radial_flow_constant * well_index * reverse_drawdown
                reverse_total_mobility = (
                    oil_mobilities[idx] + water_mobilities[idx] + gas_mobilities[idx]
                )
                reverse_oil_rate = (
                    reverse_factor
                    * (
                        reverse_total_mobility
                        if injects_with_total_mobility
                        else oil_mobilities[idx]
                    )
                    if relevant_oil
                    else 0.0
                )
                reverse_water_rate = (
                    reverse_factor
                    * (
                        reverse_total_mobility
                        if injects_with_total_mobility
                        else water_mobilities[idx]
                    )
                    if relevant_water
                    else 0.0
                )
                reverse_gas_rate = (
                    reverse_factor
                    * (
                        reverse_total_mobility
                        if injects_with_total_mobility
                        else gas_mobilities[idx]
                    )
                    if relevant_gas
                    else 0.0
                )
            else:
                if forward_total_rate <= 0.0:
                    continue

                total_reverse_rate = (
                    radial_flow_constant
                    * well_index
                    * (oil_mobilities[idx] + water_mobilities[idx] + gas_mobilities[idx])
                    * reverse_drawdown
                )
                oil_fraction, water_fraction, gas_fraction, _, composed = get_mixture_fractions(
                    oil=stream_oil_rate,
                    water=stream_water_rate,
                    gas=stream_gas_rate,
                    oil_formation_volume_factor=oil_formation_volume_factors[idx],
                    water_formation_volume_factor=water_formation_volume_factors[idx],
                    gas_formation_volume_factor=gas_formation_volume_factors[idx],
                    dissolved_gas_ratio=dissolved_gas_ratios[idx],
                    vaporized_oil_ratio=vaporized_oil_ratios[idx],
                    dissolved_gas_water_ratio=dissolved_gas_water_ratios[idx],
                    vaporized_water_ratio=vaporized_water_ratios[idx],
                    stb_to_volume_factor=stb_to_volume_factor,
                )
                if not composed:
                    oil_fraction = forward_oil_rate / forward_total_rate
                    water_fraction = forward_water_rate / forward_total_rate
                    gas_fraction = forward_gas_rate / forward_total_rate

                reverse_oil_rate = total_reverse_rate * oil_fraction
                reverse_water_rate = total_reverse_rate * water_fraction
                reverse_gas_rate = total_reverse_rate * gas_fraction

            # `0.0 - x` and not `-x`: a phase that does not flow back has no reverse rate, and its
            # connection reports zero, not negative zero
            out_connection_oil_rates[idx] = 0.0 - reverse_oil_rate
            out_connection_water_rates[idx] = 0.0 - reverse_water_rate
            out_connection_gas_rates[idx] = 0.0 - reverse_gas_rate
            oil_rate -= reverse_oil_rate
            water_rate -= reverse_water_rate
            gas_rate -= reverse_gas_rate

            # What goes back into the formation brings its dissolved gas and vaporized oil and water with it,
            # which only the stream of a producer has. An injector's phase is pure
            returns_dissolved = 0.0 if is_injector else 1.0
            surface_oil_contribution = reverse_oil_rate / (
                oil_formation_volume_factors[idx] * stb_to_volume_factor
            )
            surface_oil_rate -= surface_oil_contribution
            surface_gas_rate -= (
                returns_dissolved * surface_oil_contribution * dissolved_gas_ratios[idx]
            )
            surface_water_contribution = reverse_water_rate / (
                water_formation_volume_factors[idx] * stb_to_volume_factor
            )
            surface_water_rate -= surface_water_contribution
            surface_gas_rate -= (
                returns_dissolved * surface_water_contribution * dissolved_gas_water_ratios[idx]
            )
            surface_free_gas_contribution = reverse_gas_rate / gas_formation_volume_factors[idx]
            surface_gas_rate -= surface_free_gas_contribution
            surface_oil_rate -= (
                returns_dissolved * surface_free_gas_contribution * vaporized_oil_ratios[idx]
            )
            surface_water_rate -= (
                returns_dissolved * surface_free_gas_contribution * vaporized_water_ratios[idx]
            )

    return (
        oil_rate,
        water_rate,
        gas_rate,
        surface_oil_rate,
        surface_water_rate,
        surface_gas_rate,
    )
