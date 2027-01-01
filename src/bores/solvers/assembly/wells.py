"""
Wells in the residual and the block Jacobian.

Each iteration the wells are solved locally, at the cell conditions of the current iterate and
with their bottom-hole pressure free to meet their controls. The reservoir-condition phase rate of
every connection and its derivatives against the unknowns of its cell then enter the equations of
the cell the connection belongs to, as a source or a sink.

**Mass of a connection.** With `q_a` the reservoir-condition rate of phase `a` at the connection
and `xi[c, a]` the cell's partial density of component `c` in that phase, the mass rate of `c` is
`sum_a q_a * xi[c, a]`, the same `xi` that the interior flux uses. A phase that leaves the
reservoir carries what the cell's fluid holds in it (gas dissolved in the oil, oil vaporized in the
gas). A phase that enters it, an injected phase or a crossflow, is the pure component of that phase,
so only `xi[a, a]` counts.

**Unknowns.** The wells' derivatives are against `(p, Sw, X)` per cell, a third unknown that
is `Sg`, `Rs`, `Rv` or `Rsw` according to the row. A system without a water saturation or without a
third unknown leaves that slot zero. `Embedding` maps those three slots to the columns of `x`.

**What is written.** The residual of every connection's row, and the derivative of its mass rate
against the unknowns of the cells of the well, at the bottom-hole pressure the well's control
leaves it: `dq/dx` at fixed bottom-hole pressure plus `dq/dbhp * dbhp/dx`, where `dbhp/dx` is what
keeps a rate (or tubing head pressure) control met. Against the connection's own cell this goes
to the diagonal block. Against another cell of the same well it has no place in the block pattern,
so it is kept as triplets (`WellTerms.cross_*`) that `linear.build_coupling_matrix` adds to the
matrix. A bottom-hole pressure control has no response, `dbhp/dx = 0`.

References:
    Peaceman, D. W. (1978). Interpretation of well-block pressures in numerical reservoir
        simulation. SPE Journal 18(3), 183-194.

Each connection's rate comes from the well index and the pressure difference between the cell and
the wellbore, as `bores.wells.indices` documents.
"""

import functools
import logging
import math
import typing

import attrs
import numba
import numpy as np

from bores.errors import ValidationError, WellConvergenceError
from bores.logs import log_event
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import (
    Boolean,
    BooleanArray,
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)
from bores.wells.base import CompletionStatus
from bores.wells.hydraulics.base import (
    ConnectionDerivatives,
    ConnectionFluids,
    WellBoreModel,
)
from bores.wells.hydraulics.hydrostatic import (
    get_pressure_per_density_and_depth,
)
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable, get_stb_to_volume_factor
from bores.wells.resolution.groups.potentials import compute_well_potentials
from bores.wells.resolution.groups.response import fill_group_partners
from bores.wells.resolution.status import FIRST_FAILURE_CODE, raise_well_failures
from bores.wells.resolution.sweep.inputs import (
    CompiledSurfaceSamples,
    build_compiled_surface_samples,
)
from bores.wells.resolution.system import resolve_wells
from bores.wells.resolution.tubing.heads import (
    CompiledHeads,
    build_compiled_heads,
    compute_heads_kernel,
    pairwise_mean,
)
from bores.wells.resolution.validation import validate_well_resolution
from bores.wells.runtime.compile import (
    INJECTOR_KIND,
    UNSET_INT,
    CompiledWellSystem,
    EconomicQuantityTag,
    InjectivityModeTag,
    LimitKind,
    ProducerControlModeTag,
    WellKind,
    WorkoverActionTag,
    get_well_open_status_tag,
)
from bores.wells.runtime.coupling import (
    WellCouplingBuffers,
    build_well_coupling_buffers,
    get_well_connection_derivatives,
    get_well_connection_fluids,
    refresh_flowing_layout,
)
from bores.wells.runtime.workspace import WellsWorkspace

logger = logging.getLogger(__name__)

if typing.TYPE_CHECKING:
    from bores.solvers.workspace import CellProperties, SolverWorkspace

__all__ = [
    "DEFAULT_GAS_LIQUID_SURFACE_TENSION",
    "WellTerms",
    "build_well_terms",
    "commit_injectivity_peaks",
    "compute_bhp_response",
    "compute_connection_heads",
    "compute_gas_liquid_surface_tension",
    "compute_group_response",
    "compute_voidage_weights",
    "couple_wells",
    "find_invalid_well",
    "gather_slot_conditions",
    "get_connection_surface_rates",
    "get_cross_entries",
    "judge_connection_limits",
    "judge_economic_limits",
    "record_wells_step_start",
    "refresh_well_layout",
    "restore_wells_step_start",
    "scatter_well_rates",
    "set_history_targets",
    "shut_economically_limited_wells",
    "update_well_potentials",
]

OIL, WATER, GAS = 0, 1, 2
VAPOR_WATER = 3
"""Column of `CellProperties.ratios` that holds `Rvw`, the water the gas carries."""

INVALID_RATE, INVALID_DERIVATIVE = 1, 2
"""What `find_invalid_well` found not finite: a connection's rate, or one of its derivatives."""

INVALID_QUANTITIES = {INVALID_RATE: "rate", INVALID_DERIVATIVE: "rate derivative"}
"""The words that name `INVALID_RATE` and `INVALID_DERIVATIVE` in an error."""

DEFAULT_GAS_LIQUID_SURFACE_TENSION = 25.0
"""Gas-liquid surface tension (dyn/cm) used when the oil has no usable gravity."""
"""
Gas-liquid surface tension given to every cell, in dyn/cm. Nothing in the project computes it from
the state, and only the wellbore pressure correlations read it.
"""


PERSISTENT_ARRAYS = (
    "bhps",
    "thps",
    "active_limit_rows",
    "economic_shutins",
    "group_control_modes",
    "group_target_rates",
    "oil_rates",
    "water_rates",
    "gas_rates",
    "surface_oil_rates",
    "surface_water_rates",
    "surface_gas_rates",
    "connection_pressures",
    "connection_oil_rates",
    "connection_water_rates",
    "connection_gas_rates",
)
"""
What the wells workspace carries from one iteration to the next: the bottom-hole pressures they
start from, the limit each well is held to, shut-ins and the group allocation. A step that fails
must not leave its last iterate's switches behind.

The rates and connection results are here too, though no iteration reads them. They are what a
state built from the workspace reports, so after a refused step they must still be the accepted
step's, or a well would be reported with the rates and flowing pressures of an attempt that was
thrown away (even a shut well with perforation states).
"""


class WellTerms(typing.NamedTuple):
    """The wells of a run and the buffers their coupling fills."""

    compiled: CompiledWellSystem
    """The compiled wells: connections, controls and limits."""

    workspace: WellsWorkspace
    """What the wells resolution reads and writes: rates, pressures, active limits."""

    options: WellSolveOptions
    """Solver tunables shared by every well and group."""

    coupling: WellCouplingBuffers
    """Per-connection fluids and derivatives, refreshed every iteration."""

    hydrostatic_scale: Number
    """Pressure of a unit column of unit density, zero with gravity off."""

    get_tubing_performance: typing.Callable[[Integer], typing.Any]
    """Given a well row, what relates its BHP to its THP, `None` for none."""

    bhp_response: FloatArray[TwoDimensions]
    """
    Shape `(n_perforations, 3)`. How each well's bottom-hole pressure changes with the
    `(p, Sw, X)` of the cell of each of its connections, so that its control stays met.
    """

    partner_offsets: IntArray[OneDimension]
    """
    Shape `(n_wells + 1,)`. Well `w`'s group partners are the entries
    `partner_offsets[w]:partner_offsets[w + 1]` of the two arrays below.
    """

    partner_perforations: IntArray[OneDimension]
    """
    The perforation of another well that a well's target depends on: a member of its group that
    sits at a limit, whose shortfall the well makes up for.
    """

    partner_response: FloatArray[TwoDimensions]
    """
    Shape `(capacity, 3)`. How the well's bottom-hole pressure changes with the `(p, Sw, X)` of
    each partner perforation's cell, so that its control, whose target moves with the partner's
    rate, stays met.
    """

    cross_rows: IntArray[OneDimension]
    """
    Row of the whole matrix (cell row times the number of unknowns plus the equation) of each
    derivative of a connection's mass rate against the unknowns of another cell of the same well.
    The block pattern has no place for these. Only the first `cross_count[0]` entries are in use.
    """

    cross_columns: IntArray[OneDimension]
    """Column of the whole matrix (unknown index) of each cross entry."""

    cross_values: FloatArray[OneDimension]
    """Value of each cross entry."""

    cross_count: IntArray[OneDimension]
    """Shape `(1,)`. How many entries of the `cross_*` arrays are in use."""

    matrix_cache: dict[str, typing.Any]
    """What `linear.merge` keeps between assemblies: the merged block pattern of the matrix."""

    plan_cache: dict[str, typing.Any]
    """What the compiled well passes keep between iterations: which wells they take and how."""

    connection_heads: FloatArray[OneDimension]
    """
    Shape `(n_perforations,)`, indexed like the flowing slots of `coupling`. The weight of the
    fluid between a well's reference depth and each of its connections, held over a time step.
    A well whose tubing performance is a `WellBoreModel`, and every well with gravity off, has
    zero.
    """

    heads_are_stale: BooleanArray[OneDimension]
    """Shape `(1,)`. Whether the heads must be computed again, which every step start sets."""

    get_column_fluids: typing.Callable[[Integer], TubingFluidTable | None] = lambda cell: None
    """
    Given a cell, the fluids against pressure that the hydrostatic column of a well connected
    there is weighed with, or `None` to weigh it with the fluids at the pressure of the cells.
    """

    cell_center_depths: FloatArray[OneDimension] | None = None
    """Depth of every cell centre, to lay the flowing connections out again when a well is shut."""

    step_start: tuple[NumberArray[OneDimension], ...] = ()
    """Copies of `PERSISTENT_ARRAYS` as the step started, to go back to if it fails."""


def mark_connections_without_rows(
    *, compiled: CompiledWellSystem, cell_to_row: IntArray[OneDimension]
) -> None:
    """
    Marks the connections whose cell has no row, so that they do not flow: their rate would reach
    no equation, and the well would make fluid from nothing.

    :param compiled: The compiled wells, changed in place.
    :param cell_to_row: Shape `(n_cells,)` the row of each cell, negative for a cell without one.
    """
    perforations = compiled.perforations
    reached = cell_to_row[perforations.cell_indices] >= 0
    perforations.row_statuses[:] = reached
    offsets = perforations.well_offsets
    for well_row, name in enumerate(compiled.names):
        lost = int(np.count_nonzero(~reached[offsets[well_row] : offsets[well_row + 1]]))
        if lost:
            logger.warning(
                "Well %s has %d connection(s) in cells without a row (inactive or below the "
                "minimum pore volume); they do not flow.",
                name,
                lost,
            )


def build_well_terms(
    *,
    compiled: CompiledWellSystem,
    workspace: WellsWorkspace,
    options: WellSolveOptions,
    cell_center_depths: FloatArray[OneDimension],
    hydrostatic_scale: Number,
    get_tubing_performance: typing.Callable[[Integer], typing.Any] | None = None,
    get_column_fluids: typing.Callable[[Integer], TubingFluidTable | None] | None = None,
    cell_to_row: IntArray[OneDimension] | None = None,
) -> WellTerms:
    """
    Allocates the well buffers of a run.

    :param compiled: The compiled wells.
    :param workspace: The run's wells workspace, built with room for derivatives.
    :param options: The well control tunables.
    :param cell_center_depths: Shape `(n_cells,)` depth of each cell centre, positive down.
    :param hydrostatic_scale: Pressure of a unit column of unit density, zero with gravity off.
    :param get_tubing_performance: Given a well row, its tubing performance. Without it no well
        has one, so a well with a tubing head pressure control cannot be resolved.
    :param get_column_fluids: Given a cell, the fluids against pressure that the hydrostatic
        column of a well connected there is weighed with. Without it, or where it gives `None`,
        a column is weighed with the fluids at the pressure of the cells.
    :param cell_to_row: Shape `(n_cells,)` the row of each cell, negative for a cell without one.
        A connection in such a cell is marked so (`CompiledPerforations.row_statuses`) and does
        not flow, which a well with one is warned about. `None` for every cell to have a row.
    :returns: The well terms.
    """
    if cell_to_row is not None:
        mark_connections_without_rows(compiled=compiled, cell_to_row=cell_to_row)

    get_tubing = get_tubing_performance or (lambda well_row: None)
    validate_well_resolution(
        compiled_system=compiled, get_tubing_performance=get_tubing, options=options
    )
    offsets = compiled.perforations.well_offsets
    perforation_counts = np.diff(offsets)
    partner_capacity = 0
    group_controls = compiled.group_controls
    if group_controls is not None:
        for group in range(len(group_controls.names)):
            members = group_controls.member_well_indices[
                group_controls.member_offsets[group] : group_controls.member_offsets[group + 1]
            ]
            partner_capacity += len(members) * int(perforation_counts[members].sum())

    capacity = 18 * (int(np.sum(perforation_counts**2)) + partner_capacity)
    return WellTerms(
        compiled=compiled,
        workspace=workspace,
        options=options,
        coupling=build_well_coupling_buffers(
            compiled_system=compiled,
            cell_center_depths=cell_center_depths,
        ),
        hydrostatic_scale=hydrostatic_scale,
        get_tubing_performance=get_tubing,
        bhp_response=np.zeros((compiled.perforations.cell_indices.shape[0], 3)),
        partner_offsets=np.zeros(len(compiled.names) + 1, dtype=np.int64),
        partner_perforations=np.zeros(partner_capacity, dtype=np.int64),
        partner_response=np.zeros((partner_capacity, 3)),
        cross_rows=np.zeros(capacity, dtype=np.int64),
        cross_columns=np.zeros(capacity, dtype=np.int64),
        cross_values=np.zeros(capacity, dtype=np.float64),
        cross_count=np.zeros(1, dtype=np.int64),
        matrix_cache={},
        plan_cache={},
        connection_heads=np.zeros(compiled.perforations.cell_indices.shape[0], dtype=np.float64),
        heads_are_stale=np.ones(1, dtype=np.bool_),
        get_column_fluids=get_column_fluids or (lambda cell: None),
        cell_center_depths=cell_center_depths,  # type: ignore[arg-type]
        step_start=tuple(getattr(workspace, name).copy() for name in PERSISTENT_ARRAYS),
    )


def refresh_well_layout(
    *, workspace: "SolverWorkspace", cell_center_depths: FloatArray[OneDimension]
) -> None:
    """
    Rewrites the flowing connection layout after a schedule event that opened or shut completions,
    and gives a well or connection the event brought in zero rates, as it has not flowed yet.

    :param workspace: The solver workspace. Nothing happens without wells.
    :param cell_center_depths: Shape `(n_cells,)` depth of each cell centre, positive down.
    """
    terms = workspace.wells
    if terms is None:
        return
    refresh_flowing_layout(
        terms.coupling,
        compiled_system=terms.compiled,
        cell_center_depths=cell_center_depths,
    )
    # A zero rate is added to the system, so what goes with it must be a number as well
    for name in (*FLOWED_RATE_ARRAYS, *DERIVATIVE_ARRAYS):
        values = getattr(terms.workspace, name)
        np.copyto(values, 0.0, where=np.isnan(values))


def has_economic_limits(*, terms: WellTerms) -> Boolean:
    """
    Whether any well or group has an economic limit (`WECON`, `GECON`) that could act on it.

    The answer depends only on the compiled system, so it is worked out once for each and kept.

    :param terms: The well terms.
    :returns: `True` if a well's or a group's limit row carries a workover action.
    """
    compiled = terms.compiled
    kept = terms.plan_cache.get("has_economic_limits")
    if kept is not None and kept[0] is compiled:
        return kept[1]

    found = bool(np.any(compiled.controls.limits.workover_actions != UNSET_INT))
    group_controls = compiled.group_controls
    if not found and group_controls is not None:
        found = bool(np.any(group_controls.limits.workover_actions != UNSET_INT))
    terms.plan_cache["has_economic_limits"] = (compiled, found)
    return found


FLOWED_ARRAYS = (
    "bhps",
    "thps",
    "oil_rates",
    "water_rates",
    "gas_rates",
    "surface_oil_rates",
    "surface_water_rates",
    "surface_gas_rates",
    "connection_pressures",
    "connection_oil_rates",
    "connection_water_rates",
    "connection_gas_rates",
)
"""The well arrays a step reports, as the converged solution left them."""

FLOWED_RATE_ARRAYS = tuple(name for name in FLOWED_ARRAYS if name.endswith("rates"))
"""The rates among `FLOWED_ARRAYS`."""

DERIVATIVE_ARRAYS = (
    "dq_dx_connection",
    "dqs_dx_connection",
    "dq_dbhp_connection",
    "dqs_dbhp_connection",
    "dq_dx_well",
    "dqs_dx_well",
    "dq_dbhp_well",
    "dqs_dbhp_well",
)
"""The derivatives of the wells' rates, which a well that has never been solved has none of."""


def judge_economic_limits(*, workspace: "SolverWorkspace") -> Integer:
    """
    Solves the wells of a converged step once more with their economic limits enforced, and shuts
    the wells that breached one.

    A well that fails in that solve, a member of a group among them, does not end the run: the
    step has converged, and the limits are judged again at the end of the next one. The group
    targets and shut-ins the failed call may have changed are put back, the wells are solved again
    at the converged state without the limits, and a warning names what failed.

    :param workspace: The solver workspace, at a converged step.
    :returns: How many wells were shut.
    :raises WellConvergenceError: If the wells cannot be solved at the converged state either.
    """
    terms = workspace.wells
    if terms is None:
        return 0

    group_controls = terms.compiled.group_controls
    saved_targets = group_controls.target_rates.copy() if group_controls is not None else None
    saved_shutins = terms.workspace.economic_shutins.copy()
    flowed = {name: getattr(terms.workspace, name).copy() for name in FLOWED_ARRAYS}
    try:
        couple_wells(workspace=workspace, enforce_economic_limits=True)
    except WellConvergenceError as error:
        if group_controls is not None and saved_targets is not None:
            group_controls.target_rates[:] = saved_targets
        terms.workspace.economic_shutins[:] = saved_shutins
        logger.warning(
            "The economic limits could not be judged at this step and are judged again at the "
            "end of the next one: %s",
            error,
        )
        couple_wells(workspace=workspace, enforce_economic_limits=False)
        return 0
    # The judging solve writes no rates for a well it shuts, and a group cutback moves the rates of
    # the others, while the step flowed (and its volumes were counted) at the converged solution.
    # The step reports what it flowed, and the next solve of the wells shows the shut state.
    for name, values in flowed.items():
        getattr(terms.workspace, name)[:] = values
    closed = close_worst_connections(terms=terms)
    shut = shut_economically_limited_wells(terms=terms)
    if closed and not shut:
        assert terms.cell_center_depths is not None
        refresh_flowing_layout(
            terms.coupling,
            compiled_system=terms.compiled,
            cell_center_depths=terms.cell_center_depths,
        )
    return shut + closed


def commit_injectivity_peaks(*, terms: WellTerms | None) -> Integer:
    """
    Raises the largest multiplier of each irreversible injector connection (`CIRR`) to the one the
    pressure of the converged step gives it.

    :param terms: The well terms, at a converged step.
    :returns: How many connections have such a rule.
    """
    if terms is None:
        return 0

    perforations = terms.compiled.perforations
    rows = np.flatnonzero(perforations.injectivity_modes == InjectivityModeTag.IRREVERSIBLE)
    if rows.shape[0] == 0:
        return 0

    excess = np.maximum(
        terms.workspace.connection_pressures[rows] - perforations.injectivity_pressures[rows], 0.0
    )
    # `fmax` keeps the old peak where the connection has no pressure, as a shut well's has none
    perforations.injectivity_peaks[rows] = np.fmax(
        perforations.injectivity_peaks[rows],
        1.0 + perforations.injectivity_gradients[rows] * excess,
    )
    return int(rows.shape[0])


def split_surface_rates(
    *,
    terms: WellTerms,
    slots: IntArray[OneDimension],
    rows: IntArray[OneDimension],
    carries: NumberArray[OneDimension],
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Makes the surface oil, water and gas rates of flowing connections from their reservoir rates
    and the conditions of their cells, as those of a well are made.

    :param terms: The well terms, with the wells solved.
    :param slots: The connections' places among the flowing ones.
    :param rows: The connections' rows.
    :param carries: Whether each connection's phases bring to the surface what they hold in
        solution or as vapor, which the pure phase of an injector does not.
    :returns: The surface oil, water and gas rates of each connection.
    """
    fluids = terms.coupling.fluids
    volume_factor = get_stb_to_volume_factor(terms.compiled.unit_system)
    flowed = terms.workspace
    oil = flowed.connection_oil_rates[rows] / (
        fluids.oil_formation_volume_factors[slots] * volume_factor
    )
    water = flowed.connection_water_rates[rows] / (
        fluids.water_formation_volume_factors[slots] * volume_factor
    )
    free_gas = flowed.connection_gas_rates[rows] / fluids.gas_formation_volume_factors[slots]
    surface_oil = oil + np.where(carries, free_gas * fluids.vaporized_oil_gas_ratios[slots], 0.0)
    surface_water = water + np.where(
        carries, free_gas * fluids.vaporized_water_gas_ratios[slots], 0.0
    )
    surface_gas = free_gas + np.where(
        carries,
        oil * fluids.solution_gas_oil_ratios[slots]
        + water * fluids.solution_gas_water_ratios[slots],
        0.0,
    )
    return surface_oil, surface_water, surface_gas  # type: ignore[return-value]


def get_connection_surface_rates(*, terms: WellTerms) -> NumberArray[TwoDimensions]:
    """
    Gives the surface rates of every connection of the wells, for the result files.

    :param terms: The well terms, at a converged step.
    :returns: The surface oil, water and gas rates of each compiled connection, one row each, 0
        for a connection that is not flowing.
    """
    compiled = terms.compiled
    perforations = compiled.perforations
    coupling = terms.coupling
    n_slots = int(coupling.flowing_offsets[-1])
    rows = coupling.flowing_perforations[:n_slots]
    well_rows = np.searchsorted(perforations.well_offsets, rows, side="right") - 1
    rates = np.zeros((perforations.cell_indices.shape[0], 3), dtype=np.float64)
    rates[rows] = np.column_stack(
        split_surface_rates(
            terms=terms,
            slots=np.arange(n_slots),  # type: ignore[arg-type]
            rows=rows,  # type: ignore[arg-type]
            carries=compiled.well_kinds[well_rows] != INJECTOR_KIND,  # type: ignore[arg-type]
        )
    )
    return np.nan_to_num(rates, copy=False, nan=0.0, posinf=0.0, neginf=0.0)  # type: ignore[return-value]


def get_connection_ratios(
    *, terms: WellTerms, slots: IntArray[OneDimension], rows: IntArray[OneDimension]
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Computes the water cut, gas-oil ratio and water-gas ratio of flowing connections at the surface.

    The surface rates of a connection are made from its reservoir rates and the conditions of its
    cell, as those of a well are.

    :param terms: The well terms, with the wells solved.
    :param slots: The connections' places among the flowing ones.
    :param rows: The connections' rows.
    :returns: The water cut, gas-oil ratio and water-gas ratio of each connection.
    """
    surface_oil, surface_water, surface_gas = split_surface_rates(
        terms=terms,
        slots=slots,
        rows=rows,
        carries=np.ones(rows.shape[0], dtype=np.bool_),  # type: ignore[arg-type]
    )
    liquid = surface_oil + surface_water
    water_cut = np.divide(surface_water, liquid, out=np.zeros_like(liquid), where=liquid > 0.0)
    # A ratio is large without bound where its denominator is nothing and its numerator is not
    gas_oil_ratio = np.divide(
        surface_gas, surface_oil, out=np.zeros_like(liquid), where=surface_oil > 0.0
    )
    gas_oil_ratio[(surface_oil <= 0.0) & (surface_gas > 0.0)] = np.inf
    water_gas_ratio = np.divide(
        surface_water, surface_gas, out=np.zeros_like(liquid), where=surface_gas > 0.0
    )
    water_gas_ratio[(surface_gas <= 0.0) & (surface_water > 0.0)] = np.inf
    return water_cut, gas_oil_ratio, water_gas_ratio  # type: ignore[return-value]


def close_worst_connections(*, terms: WellTerms) -> Integer:
    """
    Does the connection workover of the producers whose `WECON` ratio limit says so.

    A producer over a water cut, gas-oil ratio or water-gas ratio limit with the workover `CON`
    loses the connection with the largest value of that ratio, and with `+CON` every connection
    below it too, and goes on flowing. A well left with no connection keeps its shut-in flag.

    :param terms: The well terms, at a converged step, after the limits were judged and with the
        connection rates of the step in place.
    :returns: How many connections were closed.
    """
    compiled = terms.compiled
    perforations = compiled.perforations
    limits = compiled.controls.limits
    workspace = terms.workspace
    offsets = terms.coupling.flowing_offsets
    slot_rows = terms.coupling.flowing_perforations
    ratio_of = {
        int(EconomicQuantityTag.WATER_CUT): 0,
        int(EconomicQuantityTag.GOR): 1,
        int(EconomicQuantityTag.WATER_GAS_RATIO): 2,
    }
    closed = 0
    for well_row in np.flatnonzero(workspace.economic_shutins).tolist():
        limit_row = int(workspace.active_limit_rows[well_row])
        if limit_row == UNSET_INT or limits.kinds[limit_row] != LimitKind.ECONOMIC:
            continue

        action = limits.workover_actions[limit_row]
        position = ratio_of.get(int(limits.quantities[limit_row]))
        if position is None or action not in (WorkoverActionTag.CON, WorkoverActionTag.PLUS_CON):
            continue

        start, stop = perforations.well_offsets[well_row : well_row + 2]
        slots = np.arange(offsets[well_row], offsets[well_row + 1])
        if slots.shape[0] == 0:
            continue

        rows = slot_rows[slots]
        ratios = get_connection_ratios(terms=terms, slots=slots, rows=rows)[position]  # type: ignore[arg-type]
        worst = rows[np.argmax(ratios)]
        closing = np.array([worst])
        if action == WorkoverActionTag.PLUS_CON:
            depths = perforations.representative_depths[start:stop]
            closing = np.arange(start, stop)[depths >= perforations.representative_depths[worst]]

        count = int(np.count_nonzero(perforations.completion_statuses[closing] == 1))
        perforations.completion_statuses[closing] = 0
        closed += count
        log_event(
            logger,
            logging.INFO,
            "connections_closed",
            "Well %s: %d connection(s) closed by an economic limit.",
            compiled.names[well_row],
            count,
            well=compiled.names[well_row],
            cause="economic_limit",
        )
        if (perforations.completion_statuses[start:stop] == 1).any():
            workspace.economic_shutins[well_row] = 0

    return closed


def judge_connection_limits(*, terms: WellTerms | None) -> Integer:
    """
    Finds the connections of the producers that broke a limit of their own (`CECON`) in the
    converged step, and does what the limit says: closes the connection, closes it and every
    connection below it in the well, or shuts the well.

    The surface rates of a connection are made from its reservoir rates and the conditions of its
    cell, as those of a well are. A well that is not open is not judged. What is closed takes
    effect from the next solve, with the flowing connections laid out again.

    :param terms: The well terms, with the wells solved at the converged step.
    :returns: How many connections were closed, and wells shut by a connection's limit.
    """
    if terms is None:
        return 0

    compiled = terms.compiled
    perforations = compiled.perforations
    if not (perforations.connection_limit_actions != UNSET_INT).any():
        return 0

    coupling = terms.coupling
    n_slots = int(coupling.flowing_offsets[-1])
    slot_rows = coupling.flowing_perforations[:n_slots]
    slots = np.flatnonzero(perforations.connection_limit_actions[slot_rows] != UNSET_INT)
    if slots.shape[0] == 0:
        return 0

    rows = slot_rows[slots]
    well_rows = np.searchsorted(perforations.well_offsets, rows, side="right") - 1
    open_tag = get_well_open_status_tag(status=CompletionStatus.OPEN)
    judged = (compiled.well_kinds[well_rows] != INJECTOR_KIND) & (
        compiled.open_statuses[well_rows] == open_tag
    )
    slots, rows, well_rows = slots[judged], rows[judged], well_rows[judged]
    if slots.shape[0] == 0:
        return 0

    water_cut, gas_oil_ratio, water_gas_ratio = get_connection_ratios(
        terms=terms,
        slots=slots,  # type: ignore[arg-type]
        rows=rows,  # type: ignore[arg-type]
    )
    values = perforations.connection_limit_values[rows]
    actions = perforations.connection_limit_actions[rows]
    violated = (
        (water_cut > values[:, 0])
        | (gas_oil_ratio > values[:, 1])
        | (water_gas_ratio > values[:, 2])
    ) & (actions != WorkoverActionTag.NONE)
    if not violated.any():
        return 0

    closed = 0
    shut_wells: set[int] = set()
    for row, well_row, action in zip(
        rows[violated].tolist(),
        well_rows[violated].tolist(),
        actions[violated].tolist(),
        strict=True,
    ):
        if action == WorkoverActionTag.WELL:
            shut_wells.add(well_row)
            continue

        if action == WorkoverActionTag.PLUS_CON:
            start, stop = perforations.well_offsets[well_row : well_row + 2]
            below = np.arange(start, stop)[
                perforations.representative_depths[start:stop]
                >= perforations.representative_depths[row]
            ]
        else:
            below = np.array([row])
        closed += int(np.count_nonzero(perforations.completion_statuses[below] == 1))
        perforations.completion_statuses[below] = 0

    if shut_wells:
        closing = np.array(sorted(shut_wells))
        compiled.open_statuses[closing] = compiled.shut_in_tags[closing]
        for well_row in sorted(shut_wells):
            log_event(
                logger,
                logging.WARNING,
                "well_shut",
                "Well %s shut in by the economic limit of a connection.",
                compiled.names[well_row],
                well=compiled.names[well_row],
                cause="connection_limit",
            )

    if closed:
        log_event(
            logger,
            logging.INFO,
            "connections_closed",
            "%d connection(s) closed by their economic limits.",
            closed,
            connections=closed,
            cause="connection_limit",
        )

    assert terms.cell_center_depths is not None
    refresh_flowing_layout(
        terms.coupling, compiled_system=compiled, cell_center_depths=terms.cell_center_depths
    )
    return closed + len(shut_wells)


def shut_economically_limited_wells(*, terms: WellTerms | None) -> Integer:
    """
    Shuts the wells whose economic limits were just found violated, as a workover would.

    The well's own open flag is set to its `Well.shut_in_status`, shut or stopped, which a
    `WELOPEN` undoes, so a schedule can open the well again. The violation flag is cleared, because the status carries it from here.

    :param terms: The well terms, after `couple_wells` with the limits enforced.
    :returns: How many wells were shut.
    """
    if terms is None:
        return 0
    shutins = terms.workspace.economic_shutins
    rows = np.flatnonzero(shutins)
    if rows.shape[0]:
        terms.compiled.open_statuses[rows] = terms.compiled.shut_in_tags[rows]
        shutins[rows] = 0
        for row in rows.tolist():
            log_event(
                logger,
                logging.WARNING,
                "well_shut",
                "Well %s shut in by an economic limit.",
                terms.compiled.names[row],
                well=terms.compiled.names[row],
                cause="economic_limit",
            )
        assert terms.cell_center_depths is not None
        refresh_flowing_layout(
            terms.coupling,
            compiled_system=terms.compiled,
            cell_center_depths=terms.cell_center_depths,
        )
    return int(rows.shape[0])


def refresh_slot_conditions(*, workspace: "SolverWorkspace") -> None:
    """
    Writes the conditions of every flowing connection's cell, and their derivatives, into the
    wells' coupling buffers.

    :param workspace: The solver workspace, with wells and its properties evaluated.
    """
    terms = typing.cast("WellTerms", workspace.wells)
    system = workspace.phase_system
    topology = workspace.topology
    properties = workspace.properties
    coupling = terms.coupling
    gather_slot_conditions(
        properties=properties,
        cell_to_row=topology.active.cell_to_row,
        slot_cells=coupling.perforation_cells,
        depth_offsets=coupling.depth_offsets,
        hydrostatic_scale=terms.hydrostatic_scale,
        n_slots=coupling.flowing_offsets[-1],
        has_oil=system.component_row[OIL] >= 0,
        has_water=system.component_row[WATER] >= 0,
        has_gas=system.component_row[GAS] >= 0,
        water_column=system.water_column,
        switch_column=system.switch_column,
        pressures=workspace.state.x[:, 0],  # type: ignore[arg-type]
        surface_tension=get_cell_surface_tension(workspace=workspace),
        out_fluids=coupling.fluids,
        out_derivatives=coupling.derivatives,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_voidage_weights(
    observed_rates: NumberArray[OneDimension],
    oil_volume_factor: Number,
    water_volume_factor: Number,
    gas_volume_factor: Number,
    solution_gas_oil_ratio: Number,
    vaporized_oil_gas_ratio: Number,
    solution_gas_water_ratio: Number,
    vaporized_water_gas_ratio: Number,
    stb_to_volume_factor: Number,
) -> tuple[Number, Number, Number]:
    """
    Computes the reservoir volume that a unit of each phase's surface rate stands for.

    A unit of surface gas is the free gas that carries oil and water as vapor, and a unit of
    surface oil or water is the liquid that holds gas in solution. No ratio is taken above what the
    measured rates can carry, so a well that produces less gas than its oil can dissolve has no
    free gas.

    :param observed_rates: Measured oil, water and gas surface rates of the well.
    :param oil_volume_factor: Average oil formation volume factor.
    :param water_volume_factor: Average water formation volume factor.
    :param gas_volume_factor: Average gas formation volume factor.
    :param solution_gas_oil_ratio: Average gas dissolved in oil.
    :param vaporized_oil_gas_ratio: Average oil vaporized in gas.
    :param solution_gas_water_ratio: Average gas dissolved in water.
    :param vaporized_water_gas_ratio: Average water vaporized in gas.
    :param stb_to_volume_factor: Volume of one stock-tank barrel in the unit of reservoir rates.
    :returns: The weights of oil, water and gas.
    """
    oil_rate, water_rate, gas_rate = observed_rates
    dissolved = (
        min(solution_gas_oil_ratio, gas_rate / oil_rate)
        if oil_rate > 0.0
        else solution_gas_oil_ratio
    )
    vaporized = (
        min(vaporized_oil_gas_ratio, oil_rate / gas_rate)
        if gas_rate > 0.0
        else vaporized_oil_gas_ratio
    )
    dissolved_in_water = (
        min(solution_gas_water_ratio, gas_rate / water_rate)
        if water_rate > 0.0
        else solution_gas_water_ratio
    )
    vaporized_water = (
        min(vaporized_water_gas_ratio, water_rate / gas_rate)
        if gas_rate > 0.0
        else vaporized_water_gas_ratio
    )
    determinant = 1.0 - dissolved * vaporized - dissolved_in_water * vaporized_water
    if determinant <= 0.0:
        dissolved, vaporized, determinant = 0.0, 0.0, 1.0
        dissolved_in_water, vaporized_water = 0.0, 0.0

    oil_volume = oil_volume_factor * stb_to_volume_factor
    water_volume = water_volume_factor * stb_to_volume_factor
    gas_weight = (gas_volume_factor - vaporized * oil_volume - vaporized_water * water_volume) / (
        determinant
    )
    return (
        (
            oil_volume
            - dissolved * gas_volume_factor
            - oil_volume * dissolved_in_water * vaporized_water
            + dissolved * vaporized_water * water_volume
        )
        / determinant,
        water_volume - dissolved_in_water * gas_weight,
        gas_weight,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def _set_history_targets_kernel(
    *,
    well_rows: IntArray[OneDimension],
    observed_rates: NumberArray[TwoDimensions],
    surface_rate_weights: NumberArray[TwoDimensions],
    target_rates: NumberArray[OneDimension],
    reference_pore_volumes: NumberArray[OneDimension],
    water_saturations: NumberArray[OneDimension],
    oil_formation_volume_factors: NumberArray[OneDimension],
    water_formation_volume_factors: NumberArray[OneDimension],
    gas_formation_volume_factors: NumberArray[OneDimension],
    solution_gas_oil_ratios: NumberArray[OneDimension],
    vaporized_oil_gas_ratios: NumberArray[OneDimension],
    solution_gas_water_ratios: NumberArray[OneDimension],
    vaporized_water_gas_ratios: NumberArray[OneDimension],
    stb_to_volume_factor: Number,
) -> None:
    """
    Sets history-matched well targets from properties averaged over the hydrocarbon pore volume.

    If the field has no hydrocarbon pore volume, reference pore volumes are used instead. The
    resulting phase weights put each well's observed surface rates on the reservoir-volume basis.

    :param well_rows: Rows of wells whose targets are history-matched reservoir volumes.
    :param observed_rates: Measured oil, water and gas surface rates of each well.
    :param surface_rate_weights: Shape `(n_wells, 3)`, output weights in oil, water, gas order.
    :param target_rates: Shape `(n_wells,)`, output reservoir-volume rate targets.
    :param reference_pore_volumes: Reference pore volume of each active solver row.
    :param water_saturations: Water saturation of every active row.
    :param oil_formation_volume_factors: Oil formation volume factor of every active row.
    :param water_formation_volume_factors: Water formation volume factor of every active row.
    :param gas_formation_volume_factors: Gas formation volume factor of every active row.
    :param solution_gas_oil_ratios: Solution gas-oil ratio of every active row.
    :param vaporized_oil_gas_ratios: Vaporized oil-gas ratio of every active row.
    :param solution_gas_water_ratios: Solution gas-water ratio of every active row.
    :param vaporized_water_gas_ratios: Vaporized water-gas ratio of every active row.
    :param stb_to_volume_factor: Volume of one stock-tank barrel in reservoir-rate units.
    """
    total_volume = 0.0
    for row in range(reference_pore_volumes.shape[0]):
        total_volume += reference_pore_volumes[row] * (1.0 - water_saturations[row])

    use_hydrocarbon_pore_volume = True
    if total_volume <= 0.0:
        use_hydrocarbon_pore_volume = False
        total_volume = 0.0
        for row in range(reference_pore_volumes.shape[0]):
            total_volume += reference_pore_volumes[row]

    oil_volume_factor = 0.0
    water_volume_factor = 0.0
    gas_volume_factor = 0.0
    solution_gas_oil_ratio = 0.0
    vaporized_oil_gas_ratio = 0.0
    solution_gas_water_ratio = 0.0
    vaporized_water_gas_ratio = 0.0
    for row in range(reference_pore_volumes.shape[0]):
        volume = reference_pore_volumes[row]
        if use_hydrocarbon_pore_volume:
            volume *= 1.0 - water_saturations[row]
        oil_volume_factor += oil_formation_volume_factors[row] * volume
        water_volume_factor += water_formation_volume_factors[row] * volume
        gas_volume_factor += gas_formation_volume_factors[row] * volume
        solution_gas_oil_ratio += solution_gas_oil_ratios[row] * volume
        vaporized_oil_gas_ratio += vaporized_oil_gas_ratios[row] * volume
        solution_gas_water_ratio += solution_gas_water_ratios[row] * volume
        vaporized_water_gas_ratio += vaporized_water_gas_ratios[row] * volume

    oil_volume_factor /= total_volume
    water_volume_factor /= total_volume
    gas_volume_factor /= total_volume
    solution_gas_oil_ratio /= total_volume
    vaporized_oil_gas_ratio /= total_volume
    solution_gas_water_ratio /= total_volume
    vaporized_water_gas_ratio /= total_volume
    for row in well_rows:
        weights = compute_voidage_weights(
            observed_rates=observed_rates[row],
            oil_volume_factor=oil_volume_factor,
            water_volume_factor=water_volume_factor,
            gas_volume_factor=gas_volume_factor,
            solution_gas_oil_ratio=solution_gas_oil_ratio,
            vaporized_oil_gas_ratio=vaporized_oil_gas_ratio,
            solution_gas_water_ratio=solution_gas_water_ratio,
            vaporized_water_gas_ratio=vaporized_water_gas_ratio,
            stb_to_volume_factor=stb_to_volume_factor,
        )
        surface_rate_weights[row, 0] = weights[0]
        surface_rate_weights[row, 1] = weights[1]
        surface_rate_weights[row, 2] = weights[2]
        target_rates[row] = (
            weights[0] * observed_rates[row, 0]
            + weights[1] * observed_rates[row, 1]
            + weights[2] * observed_rates[row, 2]
        )


def set_history_targets(*, workspace: "SolverWorkspace") -> None:
    """
    Sets the rate target of every well that reproduces a measured reservoir volume.

    Fluid properties are averaged over the hydrocarbon pore volume of the whole field. The same
    weights then measure what the well produces, so the two are on one basis. Call once at the
    start of a step, with the properties evaluated.

    :param workspace: The solver workspace.
    """
    terms = workspace.wells
    if terms is None:
        return

    controls = terms.compiled.controls
    matching = (controls.well_kinds == WellKind.PRODUCER) & (
        controls.control_modes == ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE
    )
    controls.surface_rate_weights[~matching] = 1.0
    if not matching.any():
        return

    system = workspace.phase_system
    properties = workspace.properties
    has_oil = system.component_row[OIL] >= 0
    has_water = system.component_row[WATER] >= 0
    has_gas = system.component_row[GAS] >= 0
    n_rows = properties.saturations.shape[0]
    # What `gather_slot_conditions` gives a cell: an absent phase has no saturation, unit volume
    # factor, and no ratio that involves it
    water_saturations = properties.saturations[:, WATER] if has_water else np.zeros(n_rows)
    factors = [
        properties.volume_factors[:, phase] if present else np.ones(n_rows)
        for phase, present in ((OIL, has_oil), (WATER, has_water), (GAS, has_gas))
    ]
    solution_ratios = properties.ratios[:, OIL] if has_oil else np.zeros(n_rows)
    vaporized_ratios = properties.ratios[:, GAS] if has_oil and has_gas else np.zeros(n_rows)
    # Water dissolves gas, and the gas carries water, only where there is gas
    solution_water_ratios = (
        properties.ratios[:, WATER] if has_water and has_gas else np.zeros(n_rows)
    )
    vaporized_water_ratios = (
        properties.ratios[:, VAPOR_WATER] if has_water and has_gas else np.zeros(n_rows)
    )
    _set_history_targets_kernel(
        well_rows=np.flatnonzero(matching),  # type: ignore[arg-type]
        observed_rates=controls.observed_rates,
        surface_rate_weights=controls.surface_rate_weights,
        target_rates=controls.target_rates,
        reference_pore_volumes=workspace.static.reference_pore_volumes,
        water_saturations=water_saturations,  # type: ignore[arg-type]
        oil_formation_volume_factors=factors[0],  # type: ignore[arg-type]
        water_formation_volume_factors=factors[1],  # type: ignore[arg-type]
        gas_formation_volume_factors=factors[2],  # type: ignore[arg-type]
        solution_gas_oil_ratios=solution_ratios,  # type: ignore[arg-type]
        vaporized_oil_gas_ratios=vaporized_ratios,  # type: ignore[arg-type]
        solution_gas_water_ratios=solution_water_ratios,  # type: ignore[arg-type]
        vaporized_water_gas_ratios=vaporized_water_ratios,  # type: ignore[arg-type]
        stb_to_volume_factor=workspace.static.stb_to_volume_factor,
    )


class HeadsCache(typing.NamedTuple):
    """What the column heads are worked out from, kept while the wells stay as they were."""

    models: list[WellBoreModel | None]
    """Per well, its `WellBoreModel` as it was when this was made, compared by identity."""

    schedule_statuses: IntArray[OneDimension]
    """Per well, a copy of its schedule status."""

    open_statuses: IntArray[OneDimension]
    """Per well, a copy of its open status."""

    offsets: IntArray[OneDimension]
    """A copy of the flowing layout's `flowing_offsets`."""

    rows: IntArray[OneDimension]
    """A copy of the flowing layout's `flowing_perforations`, for the connections that flow."""

    inputs: CompiledHeads
    """What the kernel reads."""

    has_flowing_model: Boolean
    """Whether any well that flows has a `WellBoreModel`."""

    first_without_model: Integer
    """The row of the first well that flows and has no `WellBoreModel`, `-1` if none."""

    sample_rows: IntArray[OneDimension]
    """The wells that flow and need a surface sample: a correlation and no tubing fluid table."""


def get_relaxed_options(*, terms: WellTerms, options: WellSolveOptions) -> WellSolveOptions:
    """
    Gives the options with the relaxed well tolerance in place of the strict one, made again only
    for other options.

    :param terms: The well terms, whose `plan_cache` keeps them.
    :param options: The options.
    :returns: The relaxed options.
    """
    kept = terms.plan_cache.get("relaxed_options")
    if kept is None or kept[0] is not options:
        kept = (
            options,
            attrs.evolve(
                options, well_convergence_tolerance=options.relaxed_well_convergence_tolerance
            ),
        )
        terms.plan_cache["relaxed_options"] = kept
    return kept[1]


def get_heads_cache(*, terms: WellTerms) -> HeadsCache:
    """
    Gives what the column heads are worked out from, made again only if a tubing object, a status
    of a well or the flowing layout changed.

    :param terms: The well terms.
    :returns: The cache, kept in `terms.plan_cache`.
    """
    compiled = terms.compiled
    coupling = terms.coupling
    n_slots = int(coupling.flowing_offsets[-1])
    models = [
        tubing if isinstance(tubing, WellBoreModel) else None
        for tubing in map(terms.get_tubing_performance, range(len(compiled.names)))
    ]
    kept: HeadsCache | None = terms.plan_cache.get("heads")
    if (
        kept is not None
        and all(a is b for a, b in zip(kept.models, models, strict=True))
        and np.array_equal(kept.schedule_statuses, compiled.schedule_statuses)
        and np.array_equal(kept.open_statuses, compiled.open_statuses)
        and np.array_equal(kept.offsets, coupling.flowing_offsets)
        and np.array_equal(kept.rows, coupling.flowing_perforations[:n_slots])
    ):
        return kept

    offsets = coupling.flowing_offsets
    flowing = [
        row
        for row in range(len(compiled.names))
        if compiled.schedule_statuses[row] != 0
        and compiled.open_statuses[row] != 0
        and offsets[row + 1] > offsets[row]
    ]
    rows = coupling.flowing_perforations[:n_slots]
    # The fluids of a column are those of the region of the well's first flowing connection
    weighs_columns = terms.options.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC
    column_fluids: list[TubingFluidTable | None] = [None] * len(compiled.names)
    if weighs_columns:
        for row in flowing:
            if models[row] is None:
                column_fluids[row] = terms.get_column_fluids(
                    int(coupling.perforation_cells[offsets[row]])
                )

    cache = HeadsCache(
        models=models,
        schedule_statuses=compiled.schedule_statuses.copy(),
        open_statuses=compiled.open_statuses.copy(),
        offsets=offsets.copy(),
        rows=rows.copy(),  # type: ignore[arg-type]
        inputs=build_compiled_heads(
            compiled_system=compiled,
            flowing_rows=rows,  # type: ignore[arg-type]
            wellbore_models=models,
            column_fluids=column_fluids,
        ),
        has_flowing_model=any(models[row] is not None for row in flowing),
        first_without_model=next((row for row in flowing if models[row] is None), -1),
        sample_rows=np.array(
            [
                row
                for row in flowing
                if models[row] is not None and models[row].tubing_fluid_table is None  # type: ignore[union-attr]
            ],
            dtype=np.int64,
        ),
    )
    terms.plan_cache["heads"] = cache
    return cache


def holds_connection_heads(*, terms: WellTerms, cache: HeadsCache | None = None) -> Boolean:
    """
    Whether the wells' connection heads are held over a step.

    The weight of the column between a well's reference depth and its connections is held for a
    well that has a wellbore model, whatever the connection pressure mode, and in
    `ConnectionPressureMode.HYDROSTATIC` for the others. The decision is made over the wells that
    flow: a shut well, or one with no wellbore model that does not flow, changes nothing for the
    rest.

    :param terms: The well terms.
    :param cache: What `get_heads_cache` gave, if the caller has it already.
    :returns: `True` when heads are held.
    :raises ValidationError: Under `ConnectionPressureMode.HYDRAULIC`, if a well that flows has no
        wellbore model, naming the well. Such a well has no pressure to hold.
    """
    mode = terms.options.connection_pressure_mode
    if cache is None:
        cache = get_heads_cache(terms=terms)
    if mode == ConnectionPressureMode.HYDRAULIC and cache.first_without_model >= 0:
        raise ValidationError(
            f"Well {terms.compiled.names[cache.first_without_model]!r} has no `WellBoreModel` "
            "assigned, and `options.connection_pressure_mode` is `HYDRAULIC`. Assign it a "
            "`WellBoreModel`, or set `connection_pressure_mode` to "
            "`ConnectionPressureMode.HYDROSTATIC` or `ConnectionPressureMode.UNIFORM_BHP`."
        )

    return mode == ConnectionPressureMode.HYDROSTATIC or cache.has_flowing_model


def compute_connection_heads(*, terms: WellTerms, cache: HeadsCache | None = None) -> None:
    """
    Computes the weight of the fluid between each well's reference depth and its connections, from
    the connection rates and the fluids as they are now, into `terms.connection_heads`.

    The column of a well is weighed once per time step with the mixture it flowed at the start of
    the step, not with the rate of every iterate. A column that followed the current rates would
    turn heavy or light with a connection that reverses, and the well's rate would jump with its
    bottom-hole pressure, so that no pressure meets a target.

    A well with a `WellBoreModel` holds the model's own walk, friction included, taken from the
    bottom-hole pressure the well had at the start of the step, or the mean pressure of its
    connections' cells if it has none yet. A well without one holds the hydrostatic column in
    `ConnectionPressureMode.HYDROSTATIC`, from the same pressure and with the fluids at the pressure
    in the wellbore where `terms.get_column_fluids` gives them, and none in the other modes. Every
    well has none with gravity off. One compiled call weighs every well.

    :param terms: The well terms, with the coupling buffers gathered at the current iterate.
    :param cache: What `get_heads_cache` gave, if the caller has it already.
    :raises WellConvergenceError: If the head of a well is not finite, naming the well.
    """
    coupling = terms.coupling
    workspace = terms.workspace
    heads = terms.connection_heads
    if terms.hydrostatic_scale == 0:
        heads[:] = 0.0
        return

    if cache is None:
        cache = get_heads_cache(terms=terms)

    failed = compute_heads_kernel(
        heads_inputs=cache.inputs,
        flowing_offsets=coupling.flowing_offsets,
        flowing_rows=coupling.flowing_perforations,
        fluids=coupling.fluids,
        bhps=workspace.bhps,
        oil_rates=workspace.connection_oil_rates,
        water_rates=workspace.connection_water_rates,
        gas_rates=workspace.connection_gas_rates,
        hydrostatic=terms.options.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC,
        pressure_per_density_and_depth=float(
            get_pressure_per_density_and_depth(terms.options.unit_system)
        ),
        heads=heads,
    )
    if failed:
        names = terms.compiled.names
        statuses = cache.inputs.statuses
        raise_well_failures(
            statuses=statuses,
            rows=np.flatnonzero(statuses >= FIRST_FAILURE_CODE),
            details=cache.inputs.details,
            describe=lambda well_row: f"Well {names[well_row]!r}: ",
        )


# TODO(performance): the Python around the well kernels takes about 2 s of SPE10 model 1's
# run (about 10%), spread over many places. Profile it here and reduce it without changing
# results.
def couple_wells(
    *,
    workspace: "SolverWorkspace",
    enforce_economic_limits: Boolean = False,
    relax_wells: Boolean = False,
) -> None:
    """
    Solves the wells at the current iterate and adds their terms to the residual and diagonal.

    Call it after `assemble_rows`, which overwrites the residual and blocks, with the properties
    evaluated at the iterate. It does nothing without wells.

    :param workspace: The solver workspace.
    :param enforce_economic_limits: Whether `WECON` and `GECON` limits act. A Newton iteration
        leaves them off, so that an unconverged pressure does not shut a well for good.
    :param relax_wells: Whether the wells are solved to `options.relaxed_well_convergence_tolerance`
        instead of `options.well_convergence_tolerance`.
    """
    terms = workspace.wells
    if terms is None:
        return

    system = workspace.phase_system
    topology = workspace.topology
    properties = workspace.properties
    refresh_slot_conditions(workspace=workspace)
    coupling = terms.coupling
    options = terms.plan_cache.get("retuned_options", terms.options)
    if relax_wells:
        options = get_relaxed_options(terms=terms, options=options)

    n_slots = int(coupling.flowing_offsets[-1])
    heads_cache = get_heads_cache(terms=terms)
    holding_heads = holds_connection_heads(terms=terms, cache=heads_cache)
    if holding_heads:
        # The wells see each connection's cell pressure less the held head, and resolve with the
        # reference pressure applied unchanged: the same pressure drop, with a column that does not
        # move with the iterate
        if terms.heads_are_stale[0]:
            compute_connection_heads(terms=terms, cache=heads_cache)
            terms.heads_are_stale[0] = False
        coupling.fluids.pressures[:n_slots] -= terms.connection_heads[:n_slots]
        # The options that hold the heads are made once for the options they come from
        held = terms.plan_cache.get("held_options")
        if held is None or held[0] is not options:
            held = (
                options,
                attrs.evolve(options, connection_pressure_mode=ConnectionPressureMode.HELD_HEADS),
            )
            terms.plan_cache["held_options"] = held
        options = held[1]

    # The fluids do not change while the wells resolve, so each well's are made once and shared
    # by the resolve and derivative passes
    fluids_of: dict[Integer, ConnectionFluids] = {}
    derivatives_of: dict[Integer, ConnectionDerivatives] = {}

    def get_fluids(well_row: Integer) -> ConnectionFluids:
        if well_row not in fluids_of:
            fluids_of[well_row] = get_well_connection_fluids(coupling, well_row=well_row)
        return fluids_of[well_row]

    def get_derivatives(well_row: Integer) -> ConnectionDerivatives:
        if well_row not in derivatives_of:
            derivatives_of[well_row] = get_well_connection_derivatives(coupling, well_row=well_row)
        return derivatives_of[well_row]

    response_done = terms.plan_cache.get("response_done")
    if response_done is None or response_done.shape[0] != len(terms.compiled.names):
        response_done = np.zeros(len(terms.compiled.names), dtype=bool)
        terms.plan_cache["response_done"] = response_done

    response_done.fill(False)
    resolve = functools.partial(
        resolve_wells,
        compiled_system=terms.compiled,
        workspace=terms.workspace,
        options=options,
        get_tubing_performance=terms.get_tubing_performance,
        get_connection_fluids=get_fluids,
        get_connection_derivatives=get_derivatives,
        surface_samples=get_surface_samples(workspace=workspace, terms=terms, cache=heads_cache),
        enforce_economic_limits=enforce_economic_limits,
        only_binding_thp=True,
        stacked_fluids=(coupling.fluids, coupling.flowing_offsets[:-1].astype(np.int64)),  # type: ignore[arg-type]
        stacked_derivatives=coupling.derivatives,
        bhp_response=terms.bhp_response,
        response_done=response_done,
        plan_cache=terms.plan_cache,
    )
    resolve()
    # A group weighs a member without a guide rate by its potential, which a well that has just
    # entered its group has only once it is solved
    if terms.compiled.group_controls is not None and update_well_potentials(
        terms=terms, only_missing=True
    ):
        response_done.fill(False)
        resolve()

    wells = terms.workspace
    if holding_heads:
        # The wells reported the reference pressure at every connection, and the pressure a
        # connection flows at is that and its head
        wells.connection_pressures[coupling.flowing_perforations[:n_slots]] += (
            terms.connection_heads[:n_slots]
        )

    perforations = terms.compiled.perforations
    compute_bhp_response(terms=terms, rows=np.flatnonzero(~response_done))  # type: ignore[arg-type]
    compute_group_response(terms=terms)
    raise_on_invalid_well(terms=terms)
    terms.cross_count[0] = scatter_well_rates(
        pairs=system.pairs,
        component_row=system.component_row,
        water_column=system.water_column,
        switch_column=system.switch_column,
        inverse_reference_densities=workspace.static.inverse_reference_densities,
        well_kinds=terms.compiled.well_kinds,
        injector_kind=INJECTOR_KIND,
        well_offsets=perforations.well_offsets,
        perforation_cells=perforations.cell_indices,
        cell_to_row=topology.active.cell_to_row,
        derivative_offsets=wells.derivative_offsets,
        rate_derivatives=wells.dq_dx_connection,  # type: ignore[arg-type]
        rate_derivatives_by_bhp=wells.dq_dbhp_connection,  # type: ignore[arg-type]
        bhp_response=terms.bhp_response,
        partner_offsets=terms.partner_offsets,
        partner_perforations=terms.partner_perforations,
        partner_response=terms.partner_response,
        oil_rates=wells.connection_oil_rates,  # type: ignore[arg-type]
        water_rates=wells.connection_water_rates,  # type: ignore[arg-type]
        gas_rates=wells.connection_gas_rates,  # type: ignore[arg-type]
        diagonal_slot=topology.pattern.diagonal_slot,
        properties=properties,
        out_residual=workspace.system.residual,
        out_blocks=workspace.system.block_values,
        out_cross_rows=terms.cross_rows,
        out_cross_columns=terms.cross_columns,
        out_cross_values=terms.cross_values,
    )


def update_well_potentials(*, terms: WellTerms, only_missing: Boolean = False) -> Integer:
    """
    Works out the potential of every solved well from its rates and their slopes against its
    bottom-hole pressure, for the groups to share their targets by.

    :param terms: The well terms, with the wells solved and their derivatives computed.
    :param only_missing: Whether a well that has a potential keeps it.
    :returns: How many wells had no potential before and have one now.
    """
    wells = terms.workspace
    limits = terms.compiled.controls.limits
    return compute_well_potentials(
        well_kinds=terms.compiled.well_kinds,
        limit_offsets=limits.well_offsets,
        limit_kinds=limits.kinds,
        minimum_values=limits.min_values,
        maximum_values=limits.max_values,
        bhps=wells.bhps,
        surface_oil_rates=wells.surface_oil_rates,
        surface_water_rates=wells.surface_water_rates,
        surface_gas_rates=wells.surface_gas_rates,
        oil_rates=wells.oil_rates,
        water_rates=wells.water_rates,
        gas_rates=wells.gas_rates,
        surface_slopes=wells.dqs_dbhp_well,
        reservoir_slopes=wells.dq_dbhp_well,
        potentials=wells.potentials,
        only_missing=only_missing,
    )


def raise_on_invalid_well(*, terms: WellTerms) -> None:
    """
    Raises if a well's connection rates or their derivatives are not finite.

    A rate or derivative that is not finite would enter the residual or the Jacobian and spoil
    every row it reaches, so the wells are refused before they are scattered.

    :param terms: The well terms, after the wells were solved and their responses computed.
    :raises WellConvergenceError: Naming the first well whose values are not finite.
    """
    wells = terms.workspace
    well, quantity = find_invalid_well(
        flowing_offsets=terms.coupling.flowing_offsets,
        flowing_perforations=terms.coupling.flowing_perforations,
        well_offsets=terms.compiled.perforations.well_offsets,
        derivative_offsets=wells.derivative_offsets,
        bhps=wells.bhps,  # type: ignore[arg-type]
        oil_rates=wells.connection_oil_rates,  # type: ignore[arg-type]
        water_rates=wells.connection_water_rates,  # type: ignore[arg-type]
        gas_rates=wells.connection_gas_rates,  # type: ignore[arg-type]
        rate_derivatives=wells.dq_dx_connection,  # type: ignore[arg-type]
        rate_derivatives_by_bhp=wells.dq_dbhp_connection,  # type: ignore[arg-type]
        bhp_response=terms.bhp_response,
    )
    if well < 0:
        return

    name = terms.compiled.names[well]
    raise WellConvergenceError(
        f"Well {name!r}: a connection {INVALID_QUANTITIES[int(quantity)]} is not finite, so the well "
        "cannot enter the equations."
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def fill_surface_samples(
    rows: IntArray[OneDimension],
    flowing_offsets: IntArray[OneDimension],
    perforation_cells: IntArray[OneDimension],
    cell_to_row: IntArray[OneDimension],
    surface_densities: FloatArray[TwoDimensions],
    temperatures: NumberArray[OneDimension],
    x: FloatArray[TwoDimensions],
    oil_viscosities: NumberArray[OneDimension],
    water_viscosities: NumberArray[OneDimension],
    gas_viscosities: NumberArray[OneDimension],
    density_factor: Number,
    temperature_factor: Number,
    temperature_offset: Number,
    pressure_factor: Number,
    samples: CompiledSurfaceSamples,
) -> None:
    """
    Writes the fluids a well's tubing head pressure is computed with, taken from its connections,
    into `samples`.

    The phase densities are the stock-tank densities of the cell of the well's first connection
    that the solver solves for. The phase viscosities are the average over its connections, at
    reservoir conditions, as nothing here evaluates the PVT at surface conditions. The surface
    tension is that of the oil at that cell's temperature and pressure. A well with no flowing
    connection in a cell the solver solves for has no sample.

    :param rows: The wells that need a sample.
    :param flowing_offsets: Per well, where its flowing connections start. One extra entry.
    :param perforation_cells: The cell of each flowing connection.
    :param cell_to_row: The row of each cell among the cells the solver solves for, negative
        for a cell it does not.
    :param surface_densities: Per row, the stock-tank density of oil, water and gas.
    :param temperatures: The temperature of every cell.
    :param x: The unknowns, whose first column is the pressure.
    :param oil_viscosities: The oil viscosity at each flowing connection.
    :param water_viscosities: The water viscosity at each flowing connection.
    :param gas_viscosities: The gas viscosity at each flowing connection.
    :param density_factor: What turns a density into field units.
    :param temperature_factor: What turns a temperature into field units.
    :param temperature_offset: What is added to it after.
    :param pressure_factor: What turns a pressure into field units.
    :param samples: Written for `rows`. The other wells' entries are not read.
    """
    for row in rows:
        start = flowing_offsets[row]
        stop = flowing_offsets[row + 1]
        cell = -1
        for slot in range(start, stop):
            if cell_to_row[perforation_cells[slot]] >= 0:
                cell = perforation_cells[slot]
                break
        if cell < 0:
            samples.available[row] = 0
            samples.density[row] = math.nan
            samples.viscosity[row] = math.nan
            samples.oil_density[row] = math.nan
            samples.water_density[row] = math.nan
            samples.gas_density[row] = math.nan
            samples.oil_viscosity[row] = math.nan
            samples.water_viscosity[row] = math.nan
            samples.gas_viscosity[row] = math.nan
            samples.gas_liquid_surface_tension[row] = math.nan
            continue

        solver_row = cell_to_row[cell]
        oil = surface_densities[solver_row, 0]
        samples.available[row] = 1
        samples.density[row] = math.nan
        samples.viscosity[row] = math.nan
        samples.oil_density[row] = oil
        samples.water_density[row] = surface_densities[solver_row, 1]
        samples.gas_density[row] = surface_densities[solver_row, 2]
        samples.oil_viscosity[row] = pairwise_mean(values=oil_viscosities[start:stop])  # type: ignore[arg-type]
        samples.water_viscosity[row] = pairwise_mean(values=water_viscosities[start:stop])  # type: ignore[arg-type]
        samples.gas_viscosity[row] = pairwise_mean(values=gas_viscosities[start:stop])  # type: ignore[arg-type]
        samples.gas_liquid_surface_tension[row] = _compute_surface_tension(
            float(oil) * density_factor,
            float(temperatures[cell]) * temperature_factor + temperature_offset,
            float(x[solver_row, 0]) * pressure_factor,
        )


def get_surface_samples(
    *, workspace: "SolverWorkspace", terms: WellTerms, cache: HeadsCache | None = None
) -> CompiledSurfaceSamples:
    """
    Gives the surface samples of the wells whose tubing head pressure is found by a correlation
    with no fluid table, written for the current iterate into arrays kept in the plan cache.

    :param workspace: The solver workspace.
    :param terms: The well terms.
    :param cache: What `get_heads_cache` gave, if the caller has it already.
    :returns: The samples. A well that needs none has none.
    """
    coupling = terms.coupling
    if cache is None:
        cache = get_heads_cache(terms=terms)

    samples: CompiledSurfaceSamples | None = terms.plan_cache.get("surface_samples")
    if samples is None or samples.available.shape[0] != len(terms.compiled.names):
        samples = build_compiled_surface_samples(samples=[None] * len(terms.compiled.names))
        terms.plan_cache["surface_samples"] = samples

    to_field = workspace.static.to_field_units
    fluids = coupling.fluids
    fill_surface_samples(
        rows=cache.sample_rows,
        flowing_offsets=coupling.flowing_offsets,
        perforation_cells=coupling.perforation_cells,
        cell_to_row=workspace.topology.active.cell_to_row,
        surface_densities=workspace.static.surface_densities,
        temperatures=np.asarray(workspace.inputs.temperature).ravel(),  # type: ignore[arg-type]
        x=workspace.state.x,
        oil_viscosities=fluids.oil_viscosities,
        water_viscosities=fluids.water_viscosities,
        gas_viscosities=fluids.gas_viscosities,
        density_factor=to_field["density"],
        temperature_factor=to_field["temperature"],
        temperature_offset=to_field["temperature_offset"],
        pressure_factor=to_field["pressure"],
        samples=samples,
    )
    return samples


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def _compute_surface_tension(oil_density: Number, temperature: Number, pressure: Number) -> Number:
    """Positional core of `compute_gas_liquid_surface_tension`, which numba can call from a kernel."""
    if oil_density <= 0.0:
        return DEFAULT_GAS_LIQUID_SURFACE_TENSION

    api = 141.5 / (oil_density / 62.37) - 131.5
    at_68 = 39.0 - 0.2571 * api
    at_100 = 37.5 - 0.2571 * api
    dead = at_68 + (at_100 - at_68) * (temperature - 68.0) / 32.0
    live = dead * max(1.0 - 0.024 * max(pressure, 0.0) ** 0.45, 0.1)
    return max(live, 1.0)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_gas_liquid_surface_tension(
    *,
    oil_density: Number,
    temperature: Number,
    pressure: Number,
) -> Number:
    """
    Computes the gas-oil surface tension with Baker and Swerdloff's correlation.

    The dead-oil value at 68 and 100 °F, `39 - 0.2571 API` and `37.5 - 0.2571 API`, is
    interpolated (and extrapolated, down to a floor of 1 dyn/cm) to the temperature, then
    multiplied by the pressure correction `1 - 0.024 p^0.45`.

    :param oil_density: Stock-tank oil density (lb/ft³).
    :param temperature: Temperature (°F).
    :param pressure: Pressure (psia).
    :returns: The surface tension (dyn/cm), `DEFAULT_GAS_LIQUID_SURFACE_TENSION` if the oil
        density is not positive.
    """
    return _compute_surface_tension(oil_density, temperature, pressure)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_mean_surface_tension(
    *,
    density_sum: Number,
    temperature_sum: Number,
    pressures: FloatArray[OneDimension],
    density_factor: Number,
    temperature_factor: Number,
    temperature_offset: Number,
    pressure_factor: Number,
) -> Number:
    """
    The gas-liquid surface tension at the mean oil density, temperature and pressure of the rows.

    :param density_sum: The stock-tank oil densities of the rows added up.
    :param temperature_sum: The temperatures of the cells of the rows added up.
    :param pressures: Shape `(n_rows,)` oil pressure of each row.
    :param density_factor: Turns a density in the model's unit system into lb/ft³, which the
        correlation is in.
    :param temperature_factor: Turns a temperature into °F, with `temperature_offset`.
    :param temperature_offset: Added after `temperature_factor`.
    :param pressure_factor: Turns a pressure into psia.
    :returns: The surface tension (dyn/cm).
    """
    n_rows = pressures.shape[0]
    pressure = 0.0
    for row in range(n_rows):
        pressure += pressures[row]
    # The conversions are affine, so they commute with the mean
    return _compute_surface_tension(
        density_sum / n_rows * density_factor,
        temperature_sum / n_rows * temperature_factor + temperature_offset,  # type: ignore[arg-type]
        pressure / n_rows * pressure_factor,
    )  # type: ignore[arg-type]


def get_cell_surface_tension(*, workspace: "SolverWorkspace") -> Number:
    """
    The gas-liquid surface tension at the mean pressure, temperature and oil density of the grid.

    :param workspace: The solver workspace.
    :returns: The surface tension (dyn/cm).
    """
    return compute_mean_surface_tension(
        density_sum=workspace.static.oil_surface_density_sum,
        temperature_sum=workspace.static.temperature_sum,
        pressures=workspace.state.x[:, 0],  # type: ignore[arg-type]
        density_factor=workspace.static.to_field_units["density"],
        temperature_factor=workspace.static.to_field_units["temperature"],
        temperature_offset=workspace.static.to_field_units["temperature_offset"],
        pressure_factor=workspace.static.to_field_units["pressure"],
    )


def record_wells_step_start(*, terms: WellTerms | None) -> None:
    """Remembers the persistent state of the wells, to go back to if the step fails."""
    if terms is None:
        return
    for name, saved in zip(PERSISTENT_ARRAYS, terms.step_start, strict=True):
        np.copyto(saved, getattr(terms.workspace, name))
    # The connection heads are held from here to the end of the step, and a retry of a cut step
    # starts from the rates of the last accepted one
    terms.heads_are_stale[0] = True


def restore_wells_step_start(*, terms: WellTerms | None) -> None:
    """Puts the persistent state of the wells back to what `record_wells_step_start` kept."""
    if terms is None:
        return
    for name, saved in zip(PERSISTENT_ARRAYS, terms.step_start, strict=True):
        np.copyto(getattr(terms.workspace, name), saved)


def get_cross_entries(
    *, terms: WellTerms
) -> tuple[IntArray[OneDimension], IntArray[OneDimension], FloatArray[OneDimension]]:
    """
    Reads the cross-cell derivatives of the last coupling.

    :param terms: The well terms, after `couple_wells`.
    :returns: The rows, columns and values of the entries in use, as views.
    """
    count = terms.cross_count[0]
    return terms.cross_rows[:count], terms.cross_columns[:count], terms.cross_values[:count]  # type: ignore[return-value]


def compute_bhp_response(*, terms: WellTerms, rows: IntArray[OneDimension]) -> None:
    """
    Zeroes `terms.bhp_response` for the wells the compiled pass did not give a response.

    The pass writes the response of every well it took: a well held to a control `r(x, bhp) =
    target` has its bottom-hole pressure move with the cells as `dbhp/dx = -(dr/dx) / (dr/dbhp)`.
    A well it did not take has no result of this pass, so its bottom-hole pressure does not move.

    :param terms: The well terms.
    :param rows: The wells the pass did not take.
    """
    offsets = terms.compiled.perforations.well_offsets
    response = terms.bhp_response
    for well_row in rows.tolist():
        response[offsets[well_row] : offsets[well_row + 1]] = 0.0


def compute_group_response(*, terms: WellTerms) -> None:
    """
    Fills the group partners of each well: how its bottom-hole pressure moves with the cells of
    the group members that sit at a limit.

    A group target is shared out by guide rate. A member held at a limit delivers less than its
    share, and the members that still reach their targets make up the difference, so a headroom
    member `B` is held to `T_B = w_B / W_head * (G - sum_A q_A)`, with `A` the members at a limit
    and `W_head` the weights of the members with headroom. `T_B` falls as `A` delivers more, so
    `B`'s bottom-hole pressure moves with the cells of `A` as
    `dbhp_B/dx = -(w_B / W_head) * (dq_A/dx) / (dr_B/dbhp)`.

    :param terms: The well terms, after `compute_bhp_response`.
    """
    fill_group_partners(
        compiled_system=terms.compiled,
        workspace=terms.workspace,
        bhp_response=terms.bhp_response,
        partner_offsets=terms.partner_offsets,
        partner_perforations=terms.partner_perforations,
        partner_response=terms.partner_response,
        plan_cache=terms.plan_cache,
    )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def gather_slot_conditions(
    *,
    properties: "CellProperties",
    cell_to_row: IntArray[OneDimension],
    slot_cells: IntArray[OneDimension],
    depth_offsets: NumberArray[OneDimension],
    hydrostatic_scale: Number,
    n_slots: Integer,
    has_oil: Boolean,
    has_water: Boolean,
    has_gas: Boolean,
    water_column: Integer,
    switch_column: Integer,
    pressures: FloatArray[OneDimension],
    surface_tension: Number,
    out_fluids: ConnectionFluids,
    out_derivatives: ConnectionDerivatives,
) -> None:
    """
    Writes the conditions of each flowing connection's cell, and their derivatives against
    `(p, Sw, X)`, into the flat per-connection buffers, with the column between the cell centre and
    the perforation added to the pressure. Slots write their own entries, so the loop is parallel.
    A slot in a cell the solver does not solve for gets unit conditions and zero derivatives.

    A mobility is `kr / mu`. An absent phase has zero saturation, density and mobility, and unit
    viscosity and volume factor, so that nothing divides by zero downstream.

    :param properties: The cell properties at the current iterate.
    :param cell_to_row: Shape `(n_cells,)` row of each cell, negative for one that has none.
    :param slot_cells: The cell of each slot, `WellCouplingBuffers.perforation_cells`.
    :param depth_offsets: Perforation depth minus cell centre depth, per slot.
    :param hydrostatic_scale: Pressure of a unit column of unit density, zero with gravity off.
    :param n_slots: How many slots are in use, `flowing_offsets[-1]`.
    :param has_oil: Whether the system has oil.
    :param has_water: Whether the system has water.
    :param has_gas: Whether the system has gas.
    :param water_column: Column of `Sw` in `x`, -1 if there is none.
    :param switch_column: Column of the third unknown in `x`, -1 if there is none.
    :param pressures: Shape `(n_rows,)` pressure of each row, the first unknown.
    :param surface_tension: Gas-liquid surface tension given to every cell.
    :param out_fluids: `WellCouplingBuffers.fluids`, written for the first `n_slots` entries.
    :param out_derivatives: `WellCouplingBuffers.derivatives`, written the same way.
    """
    out_pressures = out_fluids.pressures
    out_tensions = out_fluids.gas_liquid_surface_tensions
    out_densities = (
        out_fluids.oil_densities,
        out_fluids.water_densities,
        out_fluids.gas_densities,
    )
    out_viscosities = (
        out_fluids.oil_viscosities,
        out_fluids.water_viscosities,
        out_fluids.gas_viscosities,
    )
    out_saturations = (
        out_fluids.oil_saturations,
        out_fluids.water_saturations,
        out_fluids.gas_saturations,
    )
    out_mobilities = (
        out_fluids.oil_mobilities,
        out_fluids.water_mobilities,
        out_fluids.gas_mobilities,
    )
    out_factors = (
        out_fluids.oil_formation_volume_factors,
        out_fluids.water_formation_volume_factors,
        out_fluids.gas_formation_volume_factors,
    )
    out_solution_ratio = out_fluids.solution_gas_oil_ratios
    out_vaporized_ratio = out_fluids.vaporized_oil_gas_ratios
    out_water_solution_ratio = out_fluids.solution_gas_water_ratios
    out_water_vapor_ratio = out_fluids.vaporized_water_gas_ratios
    out_ds = out_derivatives.ds_dx
    out_dm = out_derivatives.dʎ_dx
    out_db = out_derivatives.db_dx
    out_dr = out_derivatives.dr_dx
    out_dd = out_derivatives.dρ_dx
    out_dv = out_derivatives.dμ_dx
    out_dsigma = out_derivatives.dσ_dx

    for connection in numba.prange(n_slots):
        row = cell_to_row[slot_cells[connection]]
        if row < 0:
            # A cell that is not solved for keeps unit conditions, as the cell buffers began with
            out_pressures[connection] = 1.0 + 3.0 * hydrostatic_scale * depth_offsets[connection]
            out_tensions[connection] = 1.0
            out_solution_ratio[connection] = 1.0
            out_vaporized_ratio[connection] = 1.0
            out_water_solution_ratio[connection] = 1.0
            out_water_vapor_ratio[connection] = 1.0
            out_dsigma[connection, :] = 0.0
            out_dr[connection, :, :] = 0.0
            for phase in range(3):
                out_densities[phase][connection] = 1.0
                out_viscosities[phase][connection] = 1.0
                out_saturations[phase][connection] = 1.0
                out_mobilities[phase][connection] = 1.0
                out_factors[phase][connection] = 1.0
                out_ds[connection, phase, :] = 0.0
                out_dm[connection, phase, :] = 0.0
                out_db[connection, phase, :] = 0.0
                out_dd[connection, phase, :] = 0.0
                out_dv[connection, phase, :] = 0.0
            continue

        out_tensions[connection] = surface_tension
        out_dsigma[connection, :] = 0.0
        out_dr[connection, :, :] = 0.0
        for phase in range(3):
            present = (
                (phase == OIL and has_oil)
                or (phase == WATER and has_water)
                or (phase == GAS and has_gas)
            )
            out_ds[connection, phase, :] = 0.0
            out_dm[connection, phase, :] = 0.0
            out_db[connection, phase, :] = 0.0
            out_dd[connection, phase, :] = 0.0
            out_dv[connection, phase, :] = 0.0
            if not present:
                out_densities[phase][connection] = 0.0
                out_viscosities[phase][connection] = 1.0
                out_saturations[phase][connection] = 0.0
                out_mobilities[phase][connection] = 0.0
                out_factors[phase][connection] = 1.0
                continue

            viscosity = properties.viscosities[row, phase]
            permeability = properties.relative_permeabilities[row, phase]
            out_densities[phase][connection] = properties.densities[row, phase]
            out_viscosities[phase][connection] = viscosity
            out_saturations[phase][connection] = properties.saturations[row, phase]
            out_mobilities[phase][connection] = permeability / viscosity
            out_factors[phase][connection] = properties.volume_factors[row, phase]
            for slot in range(3):
                column = 0 if slot == 0 else (water_column if slot == 1 else switch_column)
                if column < 0:
                    continue

                dviscosity = properties.viscosity_derivatives[row, phase, column]
                dpermeability = properties.relative_permeability_derivatives[row, phase, column]
                out_ds[connection, phase, slot] = properties.saturation_derivatives[
                    row, phase, column
                ]
                out_dm[connection, phase, slot] = (
                    dpermeability / viscosity - permeability * dviscosity / viscosity**2
                )
                out_db[connection, phase, slot] = properties.volume_factor_derivatives[
                    row, phase, column
                ]
                out_dd[connection, phase, slot] = properties.density_derivatives[
                    row, phase, column
                ]
                out_dv[connection, phase, slot] = dviscosity

        mixture_density = (
            out_saturations[OIL][connection] * out_densities[OIL][connection]
            + out_saturations[WATER][connection] * out_densities[WATER][connection]
            + out_saturations[GAS][connection] * out_densities[GAS][connection]
        )
        out_pressures[connection] = (
            pressures[row] + mixture_density * hydrostatic_scale * depth_offsets[connection]
        )
        out_solution_ratio[connection] = properties.ratios[row, OIL] if has_oil else 0.0
        out_vaporized_ratio[connection] = (
            properties.ratios[row, GAS] if has_oil and has_gas else 0.0
        )
        out_water_solution_ratio[connection] = (
            properties.ratios[row, WATER] if has_water and has_gas else 0.0
        )
        out_water_vapor_ratio[connection] = (
            properties.ratios[row, VAPOR_WATER] if has_water and has_gas else 0.0
        )
        for slot in range(3):
            column = 0 if slot == 0 else (water_column if slot == 1 else switch_column)
            if column < 0:
                continue

            if has_oil:
                out_dr[connection, 0, slot] = properties.ratio_derivatives[row, OIL, column]
            if has_oil and has_gas:
                out_dr[connection, 1, slot] = properties.ratio_derivatives[row, GAS, column]
            if has_water and has_gas:
                out_dr[connection, 2, slot] = properties.ratio_derivatives[row, WATER, column]
            if has_water and has_gas:
                out_dr[connection, 3, slot] = properties.ratio_derivatives[
                    row, VAPOR_WATER, column
                ]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def find_invalid_well(
    *,
    flowing_offsets: IntArray[OneDimension],
    flowing_perforations: IntArray[OneDimension],
    well_offsets: IntArray[OneDimension],
    derivative_offsets: IntArray[OneDimension],
    bhps: FloatArray[OneDimension],
    oil_rates: FloatArray[OneDimension],
    water_rates: FloatArray[OneDimension],
    gas_rates: FloatArray[OneDimension],
    rate_derivatives: FloatArray[OneDimension],
    rate_derivatives_by_bhp: FloatArray[TwoDimensions],
    bhp_response: FloatArray[TwoDimensions],
) -> tuple[Integer, Integer]:
    """
    Finds the first well that was resolved and has a flowing connection whose rate or derivative
    is not finite.

    :param flowing_offsets: Shape `(n_wells + 1,)` where each well's flowing slots start.
    :param flowing_perforations: Shape `(n_slots,)` the perforation of each flowing slot.
    :param well_offsets: `CompiledPerforations.well_offsets`.
    :param derivative_offsets: `WellsWorkspace.derivative_offsets`.
    :param bhps: `WellsWorkspace.bhps`. A well with no bottom-hole pressure (`NaN`) was not
        resolved, because it is not in effect or is shut, and is not looked at.
    :param oil_rates: `WellsWorkspace.connection_oil_rates`.
    :param water_rates: `WellsWorkspace.connection_water_rates`.
    :param gas_rates: `WellsWorkspace.connection_gas_rates`.
    :param rate_derivatives: `WellsWorkspace.dq_dx_connection`.
    :param rate_derivatives_by_bhp: Shape `(n_perforations, 3)`, `WellsWorkspace.dq_dbhp_connection`.
    :param bhp_response: Shape `(n_perforations, 3)`, `WellTerms.bhp_response`.
    :returns: The well's row and what is not finite (`INVALID_RATE`, `INVALID_DERIVATIVE`), or
        `(-1, 0)` when everything is finite.
    """
    for well in range(flowing_offsets.shape[0] - 1):
        if np.isnan(bhps[well]):
            continue

        start = well_offsets[well]
        size = 3 * (well_offsets[well + 1] - start)
        block = derivative_offsets[well]
        for slot in range(flowing_offsets[well], flowing_offsets[well + 1]):
            perforation = flowing_perforations[slot]
            local = perforation - start
            if not (
                np.isfinite(oil_rates[perforation])
                and np.isfinite(water_rates[perforation])
                and np.isfinite(gas_rates[perforation])
            ):
                return well, INVALID_RATE

            for phase in range(3):
                if not np.isfinite(rate_derivatives_by_bhp[perforation, phase]):
                    return well, INVALID_DERIVATIVE

                if not np.isfinite(bhp_response[perforation, phase]):
                    return well, INVALID_DERIVATIVE

                row = block + (3 * local + phase) * size
                for other in range(flowing_offsets[well], flowing_offsets[well + 1]):
                    column = 3 * (flowing_perforations[other] - start)
                    for variable in range(3):
                        if not np.isfinite(rate_derivatives[row + column + variable]):
                            return well, INVALID_DERIVATIVE
    return -1, 0


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def scatter_well_rates(
    *,
    pairs: IntArray[TwoDimensions],
    component_row: IntArray[OneDimension],
    water_column: Integer,
    switch_column: Integer,
    inverse_reference_densities: FloatArray[OneDimension],
    well_kinds: IntArray[OneDimension],
    injector_kind: Integer,
    well_offsets: IntArray[OneDimension],
    perforation_cells: IntArray[OneDimension],
    cell_to_row: IntArray[OneDimension],
    derivative_offsets: IntArray[OneDimension],
    rate_derivatives: FloatArray[OneDimension],
    rate_derivatives_by_bhp: FloatArray[TwoDimensions],
    bhp_response: FloatArray[TwoDimensions],
    partner_offsets: IntArray[OneDimension],
    partner_perforations: IntArray[OneDimension],
    partner_response: FloatArray[TwoDimensions],
    oil_rates: FloatArray[OneDimension],
    water_rates: FloatArray[OneDimension],
    gas_rates: FloatArray[OneDimension],
    diagonal_slot: IntArray[OneDimension],
    properties: "CellProperties",
    out_residual: FloatArray[TwoDimensions],
    out_blocks: FloatArray[ThreeDimensions],
    out_cross_rows: IntArray[OneDimension],
    out_cross_columns: IntArray[OneDimension],
    out_cross_values: FloatArray[OneDimension],
) -> Integer:
    """
    Adds every connection's mass rate to the residual of its row, and the derivative against
    the row's own unknowns, at fixed bottom-hole pressure, to its diagonal block.

    A producer's rate is positive when the fluid leaves the reservoir, an injector's when it enters,
    so the residual gains `rate` of a producer and loses it for an injector. A negative rate is
    the fluid going the other way, a crossflow. An injector's phase enters pure, so only the
    component of that phase is added. A producer's reversed connection puts back what the
    stream in the well holds, dissolved gas and vaporized oil included. The loop is serial,
    because two connections can share a cell.

    :param pairs: Shape `(n_pairs, 2)` (component, phase) pairs, `PhaseSystem.pairs`.
    :param component_row: Shape `(3,)` equation of oil, water and gas, -1 if absent.
    :param water_column: Column of `Sw` in `x`, -1 if there is none.
    :param switch_column: Column of the third unknown in `x`, -1 if there is none.
    :param inverse_reference_densities: Shape `(n_components,)` equation scale.
    :param well_kinds: `CompiledWellSystem.well_kinds`.
    :param injector_kind: The `WellKind` value of an injector.
    :param well_offsets: `CompiledPerforations.well_offsets`.
    :param perforation_cells: Shape `(n_perforations,)` cell of each perforation.
    :param cell_to_row: Shape `(n_cells,)` row of each cell, negative for none.
    :param derivative_offsets: `WellsWorkspace.derivative_offsets`.
    :param rate_derivatives: `WellsWorkspace.dq_dx_connection`, at fixed bottom-hole pressure.
    :param rate_derivatives_by_bhp: Shape `(n_perforations, 3)` how each connection's oil, water
        and gas rates change with the well's bottom-hole pressure,
        `WellsWorkspace.dq_dbhp_connection`.
    :param bhp_response: Shape `(n_perforations, 3)` how the well's bottom-hole pressure changes
        with the `(p, Sw, X)` of each connection's cell, so that its control stays met.
    :param partner_offsets: `WellTerms.partner_offsets`.
    :param partner_perforations: `WellTerms.partner_perforations`.
    :param partner_response: `WellTerms.partner_response`, how a well's bottom-hole pressure
        changes with the cells of the group members it makes up the shortfall of.
    :param oil_rates: `WellsWorkspace.connection_oil_rates`.
    :param water_rates: `WellsWorkspace.connection_water_rates`.
    :param gas_rates: `WellsWorkspace.connection_gas_rates`.
    :param diagonal_slot: `BlockPattern.diagonal_slot`.
    :param properties: The cell properties at the current iterate.
    :param out_residual: Shape `(n_rows, n_components)`, added to.
    :param out_blocks: Shape `(n_blocks, n_variables, n_variables)`, added to.
    :param out_cross_rows: Shape `(capacity,)`, written. Equation index (row times the number of
        variables plus the equation) of each derivative that reaches another cell.
    :param out_cross_columns: Shape `(capacity,)`, written. The matching unknown index.
    :param out_cross_values: Shape `(capacity,)`, written. The derivative.
    :returns: How many cross entries were written.
    """
    n_pairs = pairs.shape[0]
    n_variables = out_blocks.shape[1]
    n_cross = 0
    for well in range(well_offsets.shape[0] - 1):
        start = well_offsets[well]
        n_connections = well_offsets[well + 1] - start
        block = derivative_offsets[well]
        size = 3 * n_connections
        direction = -1.0 if well_kinds[well] == injector_kind else 1.0
        for i in range(n_connections):
            cell = perforation_cells[start + i]
            row = cell_to_row[cell]
            if row < 0:
                continue
            diagonal = diagonal_slot[row]
            for phase in range(3):
                if phase == OIL:
                    rate = oil_rates[start + i]
                elif phase == WATER:
                    rate = water_rates[start + i]
                else:
                    rate = gas_rates[start + i]

                if not np.isfinite(rate):
                    continue

                outflow = direction * rate
                for pair in range(n_pairs):
                    if pairs[pair, 1] != phase:
                        continue
                    component = pairs[pair, 0]
                    if outflow < 0.0 and direction < 0.0 and component != phase:
                        continue

                    equation = component_row[component]
                    scale = inverse_reference_densities[equation]
                    xi = properties.partial_densities[row, pair]
                    out_residual[row, equation] += scale * outflow * xi
                    for slot in range(3):
                        column = 0 if slot == 0 else (water_column if slot == 1 else switch_column)
                        if column < 0:
                            continue
                        d_rate = 0.0
                        for k in range(n_connections):
                            d_total = (
                                rate_derivatives[block + (3 * i + phase) * size + 3 * k + slot]
                                + rate_derivatives_by_bhp[start + i, phase]
                                * bhp_response[start + k, slot]
                            )
                            other_row = cell_to_row[perforation_cells[start + k]]
                            if perforation_cells[start + k] == cell:
                                d_rate += d_total
                            elif other_row >= 0 and d_total != 0.0:
                                out_cross_rows[n_cross] = row * n_variables + equation
                                out_cross_columns[n_cross] = other_row * n_variables + column
                                out_cross_values[n_cross] = scale * direction * d_total * xi
                                n_cross += 1

                        for entry in range(partner_offsets[well], partner_offsets[well + 1]):
                            d_total = (
                                rate_derivatives_by_bhp[start + i, phase]
                                * partner_response[entry, slot]
                            )
                            other_row = cell_to_row[perforation_cells[partner_perforations[entry]]]
                            if other_row >= 0 and d_total != 0.0:
                                out_cross_rows[n_cross] = row * n_variables + equation
                                out_cross_columns[n_cross] = other_row * n_variables + column
                                out_cross_values[n_cross] = scale * direction * d_total * xi
                                n_cross += 1
                        out_blocks[diagonal, equation, column] += scale * direction * d_rate * xi

                    for column in range(n_variables):
                        out_blocks[diagonal, equation, column] += (
                            scale
                            * outflow
                            * properties.partial_density_derivatives[row, pair, column]
                        )
    return n_cross
