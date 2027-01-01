"""
Utilities for building well model definition objects from parsed deck records.
"""

import bisect
import functools
import itertools
import operator
import typing
import warnings

import attrs
import numpy as np

from bores.blackoil.pvt.data import get_stb_to_volume_factor
from bores.constants import c
from bores.datastructures import GridDimensions
from bores.deck.core import DeckParseError
from bores.deck.file import DeckFile
from bores.errors import NotSupportedError, ValidationError
from bores.grids.base import Grid
from bores.schedule.actions import RunSequence
from bores.schedule.base import Action, Event, Schedule, ScheduleItem
from bores.schedule.changes import list_names
from bores.schedule.events import AllOf, AnyOf, ComparisonOperator, TimeEvent, TimeWindowEvent
from bores.schedule.summary import Summary, build_summary_schedule
from bores.simulation.runspec.options.wells import (
    DECK_CONNECTION_PRESSURE_MODE,
    WellSolveOptions,
)
from bores.timestep.deck import get_tuning_at_start
from bores.timestep.targets import TimeTargets
from bores.types import FluidPhase, Integer, Number, UnitSystem
from bores.units import get_conversion_factors
from bores.wells import summary as ws
from bores.wells.base import CompletionStatus, Perforation, Well, Wells, WellStatus, WellType
from bores.wells.controls import (
    BHPLimit,
    DrawdownLimit,
    EconomicLimit,
    EconomicQuantity,
    InjectorControl,
    InjectorControlMode,
    Limit,
    ProducerControl,
    ProducerControlMode,
    RateLimit,
    RateQuantity,
    ReservedLimit,
    THPLimit,
    WellControl,
    WellControls,
    WellTargetMode,
    WorkoverAction,
)
from bores.wells.geometry.segments import MAIN_BORE, WellSegments, build_well_segments
from bores.wells.geometry.trajectory import WellLateral
from bores.wells.groups import (
    GroupControl,
    GroupControls,
    GroupInjectorControlMode,
    GroupProducerControlMode,
    WellGroup,
    WellGroups,
)
from bores.wells.mappings import (
    DIRECTION_MAP,
    ECONOMIC_MIN_RATE_QUANTITY_FIELDS,
    ECONOMIC_QUANTITY_FIELDS,
    GROUP_INJECTOR_CONTROL_MODE_MAP,
    GROUP_PRODUCER_CONTROL_MODE_MAP,
    INJECTOR_CONTROL_MODE_MAP,
    PRODUCER_CONTROL_MODE_MAP,
    WELL_STATUS_MAP,
    WELOPEN_STATUS_MAP,
    WELSPECS_PHASE_MAP,
    WELTARG_TARGET_FIELD,
    get_injector_weltarg_mode,
    get_weltarg_limit,
)
from bores.wells.runtime.compile import LimitKind
from bores.wells.schedule import (
    FRACTURE_MODES,
    ActivateCompletions,
    ActivateWells,
    ClearLimits,
    GasOilRatioThreshold,
    MultiplyConnectionFactors,
    MultiplyWellTargets,
    RateThreshold,
    SetConnectionLimits,
    SetConnectionSkins,
    SetDFactorCorrelations,
    SetGroupControl,
    SetGroupLimit,
    SetGuideRates,
    SetInjectivityMultipliers,
    SetLimits,
    SetProductivityIndex,
    SetWellControls,
    SetWellLift,
    SetWellTargets,
    UpdateWellStatuses,
    WaterCutThreshold,
    match_connection_target,
    targets_inactive_cells,
)

# NOTE: Future Self, All imports from `wells.deck` in other modules
# (mostly in the `wells.*`) should be inline. Top-level imports will cause
# circular import issues. Also, avoid doing a top-level import of `blackoil.*`
# in the `wells` module
if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel

__all__ = [
    "WELL_DEFINING_KEYWORDS",
    "WELL_DEPENDENT_KEYWORDS",
    "apply_d_factors",
    "apply_economic_limits",
    "apply_guide_rates",
    "apply_well_segments",
    "deck_defines_wells",
    "find_well_keyword_problem",
    "from_deck_gas_rate",
    "get_item_start_time",
    "is_whole_well_record",
    "load_controls_from_records",
    "load_economic_limits_from_record",
    "load_group_control_from_record",
    "load_group_controls",
    "load_group_controls_from_records",
    "load_groups",
    "load_groups_from_records",
    "load_injector_control_from_record",
    "load_producer_control_from_record",
    "load_summary_quantities",
    "load_summary_schedule",
    "load_well_controls",
    "load_well_from_records",
    "load_well_schedule",
    "load_well_segments",
    "load_well_solve_options",
    "load_wells",
    "load_wells_from_records",
    "read_well_iteration_limits",
    "replay_open_status",
    "select_current_records",
]


def connection_layers(record: typing.Mapping[str, typing.Any], *, keyword: str) -> tuple[int, int]:
    """
    Returns the first and last k layer a `WELOPEN` or `WPIMULT` record targets, with `0` meaning any.

    A record parsed from a deck carries one `k`, so both layers are that value. A record
    built in code may give a layer range as `k1` and `k2` instead.

    :param record: `WELOPEN` or `WPIMULT` record.
    :param keyword: Name of the keyword the record came from, for error messages.
    :returns: The first and last layer.
    :raises NotSupportedError: If the record selects connections by completion number
        (`c1`/`c2`), which is not supported.
    """
    if record.get("c1", 0) or record.get("c2", 0):
        raise NotSupportedError(
            f"`{keyword}` for well {record['well']!r} selects connections by completion "
            "number (items 6 and 7), which is not supported. Select them by i, j and k."
        )
    if "k" not in record and ("k1" in record or "k2" in record):
        return record.get("k1") or 0, record.get("k2") or 0
    layer = record.get("k") or 0
    return layer, layer


def is_whole_well_record(record: typing.Mapping[str, typing.Any], *, keyword: str) -> bool:
    """
    Checks whether the record names no connection, so it applies to the well as a whole.

    A `WELOPEN` record names connections as soon as one of its connection items is written, even
    as `0`, which matches any. A `WPIMULT` record names none while they are all `0`.

    :param record: A `WELOPEN` or `WPIMULT` record.
    :param keyword: Name of the keyword the record came from, for error messages.
    :returns: Whether the record names no connection, so it applies to the well as a whole.
    :raises NotSupportedError: If the record selects connections by completion number.
    """
    first_layer, last_layer = connection_layers(record, keyword=keyword)
    if keyword == "WELOPEN":
        return all(record.get(item) is None for item in ("i", "j", "k", "k1", "k2", "c1", "c2"))
    return not (record.get("i", 0) or record.get("j", 0) or first_layer or last_layer)


def replay_open_status(
    *,
    control_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None,
    welopen_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None,
    current_time: Number,
) -> CompletionStatus:
    """
    Returns a well's own open or shut flag at a point in the schedule, found by replaying every record
    that sets it, in schedule order.

    A `WCONPROD` or `WCONINJE` record sets it through its status item, and an omitted status
    means `OPEN`. A `WELOPEN` record sets it when it names no connection. At the same time,
    the `WELOPEN` is replayed last, so it has the last word, as it does in `load_well_schedule`.
    A well that nothing sets is open.

    :param control_records: The well's `WCONPROD` and `WCONINJE` records, from any point in
        the schedule.
    :param welopen_records: The well's `WELOPEN` records, from any point in the schedule.
    :param current_time: Records scheduled after this time are not replayed yet.
    :returns: The well's open or shut status as of `current_time`.
    """
    changes: list[tuple[Number, int, CompletionStatus]] = []
    for record in control_records or ():
        time = record.get("schedule_time", 0.0)
        if time <= current_time:
            changes.append((
                time,
                0,
                WELL_STATUS_MAP[str(record.get("status") or "OPEN").upper()],
            ))

    for record in welopen_records or ():
        time = record.get("schedule_time", 0.0)
        if time <= current_time and is_whole_well_record(record, keyword="WELOPEN"):
            changes.append((time, 1, WELL_STATUS_MAP[record["status"]]))

    status = CompletionStatus.OPEN
    for *_, new_status in sorted(changes, key=lambda change: change[:2]):
        status = new_status
    return status


def load_well_from_records(
    grid: Grid,
    welspecs_record: typing.Mapping[str, typing.Any],
    compdat_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    *,
    wpimult_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    welopen_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    control_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
    well_type: WellType = WellType.PRODUCER,
    current_time: Number = 0.0,
) -> Well:
    """
    Builds one well from its `WELSPECS` record and its `COMPDAT` records.

    A `COMPDAT` record that covers several layers gives one perforation in each of them, tied to
    its own grid cell. A connection in a cell that is not active is left out with a warning, and a
    `WPIMULT` or `WELOPEN` that names only such connections changes nothing. Every other
    connection is included, no matter when in the schedule it takes effect. A completion whose
    scheduled time has not been reached yet is included but marked as not yet active, so a
    workover completion added later in the schedule is already part of the
    well from the start and just needs switching on when its time comes,
    rather than being added on the fly. The well itself is marked the same
    way, based on when its `WELSPECS` record takes effect.

    Any `WELOPEN` record for the well that names connections, up to `current_time`, is
    replayed in schedule order afterwards, so a completion opened or shut later in the
    schedule without a fresh `COMPDAT` still ends up with the right status. The well's own
    open or shut flag is found separately (`replay_open_status`), from the `WELOPEN` records
    that name no connection and the status item of its `WCONPROD`/`WCONINJE` records. It does
    not change the status of any connection.

    :param grid: Grid the well's completions are resolved against.
    :param welspecs_record: The well's `WELSPECS` record.
    :param compdat_records: Every `COMPDAT` record for this well, from any
        point in the schedule.
    :param wpimult_records: Every `WPIMULT` record for this well, if any.
    :param welopen_records: Every `WELOPEN` record for this well, if any.
    :param control_records: Every `WCONPROD` or `WCONINJE` record for this well, if any. Only
        their status item is used here, for the well's open or shut flag. The controls
        themselves are loaded by `load_controls_from_records`.
    :param unit_system: The deck's unit system.
    :param well_type: Whether this well is a producer or an injector. Not
        derivable from `WELSPECS`/`COMPDAT` alone.
    :param current_time: The point on the schedule clock this well is
        being built for, in the deck's time unit. Anything scheduled at or
        before this time is marked active; anything later is marked
        pending. Defaults to zero, the start of the run.
    :returns: The constructed well.
    :raises ValidationError: If there are no `COMPDAT` records for this well, or none of its
        connections is in an active cell.
    """
    if not compdat_records:
        raise ValidationError(f"No `COMPDAT` records for well {welspecs_record['well']!r}.")

    perforation_specs = []
    dims = grid.dimensions
    if dims is None:
        raise ValidationError(
            "Cannot ascertain grid dimensions. Ensure that the provided `Grid` has `dimensions`."
        )

    if welspecs_record["inflow_equation"] != "STD":
        raise NotSupportedError(
            "Only the standard inflow equation ('STD') is currently supported."
        )

    # Records are replayed in schedule order, so a connection re-entered later is a later
    # version of the same connection.
    compdat_records = sorted(compdat_records, key=lambda r: r.get("schedule_time", 0.0))

    # A connection outside the grid is rejected here. Plain index arithmetic would put an `i`
    # past the last column onto the next row, and a `j` past the last row onto the next layer.
    connection_i = np.array([record["i"] for record in compdat_records])
    connection_j = np.array([record["j"] for record in compdat_records])
    connection_k1 = np.array([record["k1"] for record in compdat_records])
    connection_k2 = np.array([record["k2"] for record in compdat_records])
    outside = ~(
        (connection_i >= 1)
        & (connection_i <= dims.nx)
        & (connection_j >= 1)
        & (connection_j <= dims.ny)
        & (connection_k1 >= 1)
        & (connection_k2 <= dims.nz)
        & (connection_k1 <= connection_k2)
    )
    if outside.any():
        bad = int(np.flatnonzero(outside)[0])
        raise ValidationError(
            f"Well {welspecs_record['well']!r} has a `COMPDAT` connection at "
            f"i={connection_i[bad]}, j={connection_j[bad]}, k={connection_k1[bad]}-"
            f"{connection_k2[bad]}, which is not within the {dims.nx} x {dims.ny} x {dims.nz} "
            "grid (indices start at 1 and `k1` must not exceed `k2`)."
        )

    inactive: list[tuple[int, int, int]] = []
    for record in compdat_records:
        i, j = record["i"], record["j"]
        direction = record.get("direction")
        saturation_region = record.get("saturation_table") or None  # 0 should map to None too
        radius = get_connection_radius(record.get("diameter"), unit_system=unit_system)
        skin = record.get("skin", 0.0) or 0.0
        status = (
            CompletionStatus.OPEN
            if record.get("status", "OPEN") == "OPEN"
            else CompletionStatus.SHUT
        )
        # A record for a range of layers gives one connection in each layer, all with its values.
        # Minus 1, to move from 1-based to 0-based indexing used internally.
        for k in range(record["k1"], record["k2"] + 1):
            cell = int(dims.flat_index(i - 1, j - 1, k - 1))
            if not grid.is_cell_active(cell):
                inactive.append((i, j, k))
                continue
            perforation_specs.append({
                "i": i,
                "j": j,
                "k": k,
                "top_depth": grid.cell_min_xyz[cell, 2],
                "bottom_depth": grid.cell_max_xyz[cell, 2],
                "cell_index": cell,
                "skin": skin,
                "wellbore_radius": radius,
                "status": status,
                "saturation_region": saturation_region,
                "connection_factor_override": get_connection_factor_well_index(
                    record.get("connection_factor"), unit_system=unit_system
                ),
                # A deck leaves these to be worked out by writing nothing, zero or a negative number
                "permeability_thickness": positive_or_none(record.get("kh")),
                "pressure_equivalent_radius": positive_or_none(
                    record.get("pressure_equivalent_radius")
                ),
                "connection_factor_multiplier": None,
                "direction": DIRECTION_MAP.get(direction) if direction else None,
                "start_time": record.get("schedule_time", 0.0),
                "end_time": float("inf"),
            })

    if inactive:
        # Nothing can flow in or out of such a cell, so the connection is ignored
        warnings.warn(
            f"Well {welspecs_record['well']!r} has `COMPDAT` connection(s) at (i, j, k) "
            f"{', '.join(str(cell) for cell in dict.fromkeys(inactive))}, in cells that are not "
            "active, which are left out of the well.",
            stacklevel=2,
        )
    if not perforation_specs:
        raise ValidationError(
            f"Well {welspecs_record['well']!r} has no connection in an active cell. Every cell its "
            "`COMPDAT` records name is inactive."
        )

    # A `COMPDAT` for a connection the well already has replaces it, so each connection can
    # have several versions, each in effect from its own start until the next one starts.
    versions: dict[tuple[int, int, int], list[dict[str, typing.Any]]] = {}
    for spec in perforation_specs:
        versions.setdefault((spec["i"], spec["j"], spec["k"]), []).append(spec)
    for group in versions.values():
        for earlier, later in itertools.pairwise(group):
            earlier["end_time"] = later["start_time"]

    def in_effect(spec: typing.Mapping[str, typing.Any], time: Number) -> bool:
        return spec["start_time"] <= time < spec["end_time"]

    def select(
        record: typing.Mapping[str, typing.Any], *, keyword: str
    ) -> list[dict[str, typing.Any]]:
        """
        Returns the specs a `WPIMULT` or `WELOPEN` record acts on, as of its own time.

        Raises `ValidationError` if the record matches none, unless the cells it names are inactive.
        """
        time = record.get("schedule_time", 0.0)
        i, j = record.get("i") or 0, record.get("j") or 0
        k1, k2 = connection_layers(record, keyword=keyword)
        matched = [
            spec
            for spec in perforation_specs
            if in_effect(spec, time)
            and match_connection_target(
                i=i,
                j=j,
                k1=k1,
                k2=k2,
                connection_i=spec["i"],
                connection_j=spec["j"],
                connection_k1=spec["k"],
                connection_k2=spec["k"],
            )
        ]
        if not matched and not targets_inactive_cells(grid=grid, i=i, j=j, k1=k1, k2=k2):
            raise ValidationError(
                f"`{keyword}` for well {welspecs_record['well']!r} at i={i}, j={j}, "
                f"k1={k1}, k2={k2} matches no connection of the well in effect at that time."
            )
        return matched

    if wpimult_records:
        # Every `WPIMULT` up to `current_time` scales the connections in effect at its time, and
        # they accumulate: two of 0.5 on one connection leave it at 0.25. A connection that has
        # not started yet is not scaled, and re-entering a connection starts it from a fresh
        # factor. Later records are left to the schedule, which applies them at their own time.
        for record in sorted(
            (r for r in wpimult_records if r.get("schedule_time", 0.0) <= current_time),
            key=lambda r: r.get("schedule_time", 0.0),
        ):
            for spec in select(record, keyword="WPIMULT"):
                spec["connection_factor_multiplier"] = (
                    spec["connection_factor_multiplier"] or 1.0
                ) * record["multiplier"]

    if welopen_records:
        # Open/shut events that name connections, replayed in schedule order up to
        # `current_time`. Each only touches connections in effect at its time whose own
        # (i, j) column and layer the event names. An event that names
        # no connection is the well's own flag, which is found by `replay_open_status`.
        for record in sorted(
            (
                r
                for r in welopen_records
                if r.get("schedule_time", 0.0) <= current_time
                and not is_whole_well_record(r, keyword="WELOPEN")
            ),
            key=lambda r: r.get("schedule_time", 0.0),
        ):
            new_status = WELOPEN_STATUS_MAP[record["status"]]
            for spec in select(record, keyword="WELOPEN"):
                spec["status"] = new_status

    # Versions already replaced by `current_time` are history, and are left out.
    perforation_specs = [spec for spec in perforation_specs if spec["end_time"] > current_time]
    for spec in perforation_specs:
        spec["schedule_status"] = (
            WellStatus.ACTIVE if spec["start_time"] <= current_time else WellStatus.PENDING
        )

    perforations = [
        Perforation(
            top_depth=spec["top_depth"],
            bottom_depth=spec["bottom_depth"],
            cell_index=spec["cell_index"],
            skin=spec["skin"],
            wellbore_radius=spec["wellbore_radius"],
            status=spec["status"],
            saturation_region=spec["saturation_region"],
            connection_factor_override=spec["connection_factor_override"],
            connection_factor_multiplier=spec["connection_factor_multiplier"],
            permeability_thickness=spec["permeability_thickness"],
            pressure_equivalent_radius=spec["pressure_equivalent_radius"],
            direction=spec["direction"],
            schedule_status=spec["schedule_status"],
        )
        for spec in perforation_specs
    ]

    reference_depth = welspecs_record.get("reference_depth")
    # The default is the depth of the centre of the well's first connection
    first_perforation = perforations[0]
    first_depths = [
        depth
        for depth in (first_perforation.top_depth, first_perforation.bottom_depth)
        if depth is not None
    ]
    first_center_depth = (
        first_perforation.center_depth
        if first_perforation.center_depth is not None
        else sum(first_depths) / len(first_depths)
    )
    head_i, head_j = welspecs_record["i"], welspecs_record["j"]
    if not (1 <= head_i <= dims.nx and 1 <= head_j <= dims.ny):
        raise ValidationError(
            f"Well {welspecs_record['well']!r} has its `WELSPECS` head at i={head_i}, j={head_j}, "
            f"which is not within the {dims.nx} x {dims.ny} grid (indices start at 1)."
        )

    surface_location = grid.get_cell_center_at(
        head_i - 1,
        head_j - 1,
        0,  # At surface
    )[:2]
    pvt_region = welspecs_record.get("pvt_table") or None  # 0 should map to None too
    preferred_phase = (
        WELSPECS_PHASE_MAP[welspecs_record["phase"]] if welspecs_record.get("phase") else None
    )
    well_schedule_status = (
        WellStatus.ACTIVE
        if welspecs_record.get("schedule_time", 0.0) <= current_time
        else WellStatus.PENDING
    )
    return Well(
        name=welspecs_record["well"],
        well_type=well_type,
        surface_location=surface_location,
        reference_depth=reference_depth if reference_depth is not None else first_center_depth,
        perforations=tuple(perforations),
        preferred_phase=preferred_phase,
        group=welspecs_record.get("group"),
        pvt_region=pvt_region,
        unit_system=unit_system,
        open_status=replay_open_status(
            control_records=control_records,
            welopen_records=welopen_records,
            current_time=current_time,
        ),
        schedule_status=well_schedule_status,
        allows_crossflow=bool(welspecs_record.get("enable_crossflow", True)),
        drainage_radius=positive_or_none(welspecs_record.get("drainage_radius")),
        shut_in_status=WELL_STATUS_MAP[welspecs_record.get("auto_shut") or "SHUT"],
    )


def get_connection_radius(diameter: typing.Any, *, unit_system: UnitSystem) -> Number:
    """
    Returns the wellbore radius of a `COMPDAT` connection.

    A diameter that is missing, zero or negative takes the deck's default of 1 ft (0.3 m
    in METRIC), expressed in the deck's unit system.

    :param diameter: `COMPDAT` item 9 as parsed, possibly `None`.
    :param unit_system: The deck's unit system.
    :returns: The wellbore radius.
    """
    value = positive_or_none(diameter)
    if value is None:
        value = get_conversion_factors(UnitSystem.FIELD, unit_system)["length"]
    return 0.5 * value


def get_connection_factor_well_index(
    connection_factor: typing.Any, *, unit_system: UnitSystem
) -> Number | None:
    """
    Converts a `COMPDAT` connection factor into the well index the library works in.

    A deck connection factor already carries the radial-flow constant and the reservoir volume
    unit, `cP * rb/day/psi` in FIELD (`cP * rm3/day/bar` in METRIC), so that the rate is
    `CF * mobility * drawdown`. A well index in `mD*ft` is multiplied by `c.RADIAL_FLOW_CONSTANT`
    to give the rate in cubic feet, so the factor is divided by that constant, after taking barrels to
    cubic feet in FIELD. A missing, zero or negative factor means "work it out".

    :param connection_factor: `COMPDAT` item 8 as parsed, possibly `None`.
    :param unit_system: The deck's unit system.
    :returns: The well index, or `None` to work it out from the grid.
    """
    value = positive_or_none(connection_factor)
    if value is None:
        return None
    radial_flow_constant = typing.cast(
        "float", getattr(c, f"RADIAL_FLOW_CONSTANT_{unit_system.name}")
    )
    volume_factor = c.STB_TO_CUBIC_FEET if unit_system == UnitSystem.FIELD else 1.0
    return value * volume_factor / radial_flow_constant


def positive_or_none(value: typing.Any) -> Number | None:
    """
    Returns a deck value that means "work it out" when it is missing, zero or negative.

    :param value: The value as parsed, possibly `None`.
    :returns: The value as a float if it is positive, else `None` (a NaN included).
    """
    if value is None or not float(value) > 0.0:
        return None
    return float(value)


def load_well_segments(
    deck_file: DeckFile,
    wells: Wells,
    *,
    compdat_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    current_time: Number = 0.0,
) -> Wells:
    """
    Reads every `WELSEGS`/`COMPSEGS` record in `deck_file` and layers
    measured depth onto `wells`' already-built `COMPDAT` perforations.

    A well's trajectory is static, load-once geometry, the same as its
    perforations. Every `WELSEGS`/`COMPSEGS` record is applied regardless
    of its `schedule_time`, matching how `load_wells` already includes
    every `COMPDAT` record for a well no matter when it takes effect.

    :param deck_file: The deck to read from.
    :param wells: An already-built `Wells`, from `load_wells`.
    :param compdat_records: Every `COMPDAT` record in the deck. Defaults to
        `get_compdat_records(deck_file)`.
    :param current_time: The point on the schedule clock `wells` was built for, in the deck's
        time unit.
    :returns: `wells`, with every well named in a `WELSEGS` record
        updated; a well `WELSEGS` doesn't mention is returned unchanged.
    :raises ValidationError: If the deck has no grid dimensions, or the records do not fit the
        wells (see `apply_well_segments`).
    """
    welsegs_records = deck_file.get_shared("WELSEGS")
    compsegs_records = deck_file.get_shared("COMPSEGS")
    if not welsegs_records and not compsegs_records:
        return wells
    if deck_file.dimensions is None:
        raise ValidationError(
            "Deck has no `SPECGRID`/`DIMENS`; `COMPSEGS` (I, J, K) can't be resolved."
        )

    resolved_compdat_records: typing.Sequence[typing.Mapping[str, typing.Any]] = (
        compdat_records if compdat_records is not None else get_compdat_records(deck_file)
    )
    return apply_well_segments(
        wells,
        welsegs_records=welsegs_records or [],
        compsegs_records=compsegs_records or [],
        compdat_records=resolved_compdat_records,
        dimensions=deck_file.dimensions,
        current_time=current_time,
    )


def attach_perforations_to_segments(
    *,
    perforations: typing.Sequence[Perforation],
    segments: WellSegments,
    occurrences: typing.Iterable[typing.Mapping[str, typing.Any]],
    dimensions: GridDimensions,
    fixed_after: Number,
    left_out: typing.Container[int] = (),
) -> tuple[Perforation, ...]:
    """
    Gives a well's perforations their branch, measured depths and centre depth from its
    `COMPSEGS` keywords.

    The keywords are read in schedule order, each against the well's whole set of segments. A
    connection's centre depth is the one the record gives, or else follows from its segments (see
    `WellSegments.get_connection_depth`). A connection nearest to the top segment keeps the depth
    of its cell.

    :param perforations: The well's perforations, each tied to its grid cell.
    :param segments: The well's segments.
    :param occurrences: The well's `COMPSEGS` occurrences.
    :param dimensions: The deck's grid dimensions.
    :param fixed_after: Time after which a connection cannot move, in the deck's time unit.
    :param left_out: Cells of the well's connections that are not in it because the cells are not
        active. Their records are left out too.
    :returns: The perforations, in the same order.
    :raises NotSupportedError: If a connection moves after `fixed_after`, is attached to a segment
        of another branch, is given a negative depth, or covers a range of cells.
    :raises ValidationError: If a record names a branch, a segment or a connection the well does
        not have, gives no lengths or ends before it starts, or a perforation is left without a
        measured depth.
    """
    well_name = segments.well_name
    branches = {MAIN_BORE, *segments.entries}
    cells = {perforation.cell_index for perforation in perforations}
    attached: dict[Integer | None, dict[str, typing.Any]] = {}
    for occurrence in sorted(occurrences, key=lambda record: record.get("schedule_time", 0.0)):
        time = occurrence.get("schedule_time", 0.0)
        for completion in occurrence["details"]:
            i, j, k = completion["i"], completion["j"], completion["k"]
            branch = completion["branch"]
            if branch not in branches:
                raise ValidationError(
                    f"`COMPSEGS` on well {well_name!r} targets branch {branch!r}, which "
                    "`WELSEGS` never defines."
                )

            start_length, end_length = completion["start_length"], completion["end_length"]
            if start_length is None or end_length is None:
                raise ValidationError(
                    f"`COMPSEGS` on well {well_name!r}, connection ({i}, {j}, {k}), needs an "
                    "explicit `start_length`/`end_length`; deriving them from the connection's "
                    "own grid-block geometry (deck `1*`) is not supported."
                )

            if end_length < start_length:
                raise ValidationError(
                    f"`COMPSEGS` on well {well_name!r} has connection ({i}, {j}, {k}) that ends "
                    f"at {end_length} along the wellbore, before it starts at {start_length}."
                )
            if completion["end_cell_index"]:
                raise NotSupportedError(
                    f"`COMPSEGS` on well {well_name!r} gives connection ({i}, {j}, {k}) a range "
                    "of cells (item 8), which is not supported. Give each cell its own record."
                )

            inside = (
                1 <= i <= dimensions.nx and 1 <= j <= dimensions.ny and 1 <= k <= dimensions.nz
            )
            cell = int(dimensions.flat_index(i - 1, j - 1, k - 1)) if inside else None
            if cell is not None and cell in left_out:
                continue
            if cell is None or cell not in cells:
                raise ValidationError(
                    f"`COMPSEGS` on well {well_name!r} names connection ({i}, {j}, {k}), but no "
                    "`COMPDAT` connection there was found."
                )

            segment_number = completion["segment_number"] or None
            if segment_number is not None:
                segment = segments.segments.get(segment_number)
                if segment is None:
                    raise ValidationError(
                        f"`COMPSEGS` on well {well_name!r} attaches connection ({i}, {j}, {k}) to "
                        f"segment {segment_number}, which `WELSEGS` never defines."
                    )
                if segment.branch != branch:
                    raise NotSupportedError(
                        f"`COMPSEGS` on well {well_name!r} puts connection ({i}, {j}, {k}) on "
                        f"branch {branch} but attaches it to segment {segment_number}, which is "
                        f"on branch {segment.branch}. A connection must be attached to a segment "
                        "of its own branch."
                    )

            # A depth of zero is the same as none, to be worked out from the segments
            center_depth = completion["connection_center_depth"] or None
            if center_depth is None:
                center_depth = segments.get_connection_depth(
                    branch=branch,
                    measured_depth=0.5 * (start_length + end_length),
                    segment_number=segment_number,
                )
            elif center_depth < 0:
                raise NotSupportedError(
                    f"`COMPSEGS` on well {well_name!r} gives connection ({i}, {j}, {k}) a "
                    f"negative centre depth, {center_depth}, which is not supported. Give a "
                    "positive depth, or leave it out to have it worked out from the segments."
                )

            position = {
                "branch": branch,
                "center_depth": center_depth,
                "top_md": start_length,
                "bottom_md": end_length,
            }
            if time > fixed_after and attached.get(cell, position) != position:
                raise NotSupportedError(
                    f"`COMPSEGS` at time {time} moves connection ({i}, {j}, {k}) of well "
                    f"{well_name!r} along the wellbore. A connection cannot move during a run."
                )
            attached[cell] = position

    missing = sorted(cell for cell in cells if cell is not None and cell not in attached)
    if missing:
        connections = [
            tuple(index + 1 for index in dimensions.ijk_index(cell)) for cell in missing
        ]
        raise ValidationError(
            f"Well {well_name!r} has segments, but `COMPSEGS` never gave a measured depth to its "
            f"`COMPDAT` connection(s) {connections}. Every connection on a multi-segment well "
            "needs its own `COMPSEGS` entry."
        )
    return tuple(
        attrs.evolve(perforation, **attached[perforation.cell_index])
        for perforation in perforations
    )


def apply_well_segments(
    wells: Wells,
    *,
    welsegs_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    compsegs_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    compdat_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    dimensions: GridDimensions,
    current_time: Number = 0.0,
) -> Wells:
    """
    Layers measured depth onto a well's already-built `COMPDAT`
    perforations, from a `WELSEGS`/`COMPSEGS` pair.

    Every branch is read: the main bore (`branch == 1`) and its laterals, which share the
    tubing-length frame of the bore they leave, each lateral's first segment leaving the node
    of its outlet segment. `COMPDAT` still owns
    which grid cells a well connects to, `WELSEGS`/`COMPSEGS` only add
    each connection's own measured depth on top of that. A well with
    `WELSEGS` but no `COMPSEGS` only takes its reference depth from its
    segments, with a warning, and its connections stay as `COMPDAT` has them.

    Only the shape of the segment tree is used. The pressure-drop option and
    flow model of `WELSEGS`, and the diameters, roughnesses, areas and volumes
    of its segments, have no effect, as one wellbore hydraulics model serves
    the whole well, and a warning says so.

    Each `COMPSEGS` connection is matched to the perforations in its grid cell. A connection
    that a later `COMPDAT` gives again has one perforation for each version of it, and they all
    take the connection's measured depth, as re-entering a connection does not move it.

    A well's segment tree gives a measured depth to true vertical depth
    profile with no horizontal position in it (`WELSEGS` carries
    along-hole length and depth change only, not azimuth), so the
    `WellTrajectory` built here has every station's `x`/`y` at `0.0`,
    accurate for true vertical depth and inclination.

    :param wells: An already-built `Wells`, from `load_wells`.
    :param welsegs_records: Every `WELSEGS` occurrence in the deck, from
        `DeckFile.get("WELSEGS")`.
    :param compsegs_records: Every `COMPSEGS` occurrence in the deck, from
        `DeckFile.get("COMPSEGS")`.
    :param compdat_records: Every `COMPDAT` record in the deck, which tell when each well starts.
    :param dimensions: The deck's grid dimensions.
    :param current_time: The point on the schedule clock the wells were built for, in the deck's
        time unit. Everything up to it is history, so segments may change until then.
    :returns: `wells`, with every well named in `welsegs_records` updated;
        a well not named there is returned unchanged.
    :raises NotSupportedError: If a `WELSEGS` moves a segment of a well, or a `COMPSEGS` moves one
        of its connections, after the well and the run have started.
    :raises ValidationError: If the segments of a well do not form a tree (see
        `build_well_segments`), a `COMPSEGS` record names a branch `WELSEGS` does not define, or a
        `COMPSEGS` record has no explicit `start_length`/`end_length`, names a connection with no matching
        `COMPDAT` perforation, or leaves some of a well's perforations
        without a measured depth. Also if either keyword names a well the deck does not define, or
        a well has `COMPSEGS` but no `WELSEGS`.
    """
    start_times: dict[str, Number] = {}
    named_cells: dict[str, set[int]] = {}
    for record in compdat_records:
        well_name = record["well"]
        # A well that `WELSPECS` does not define was not built, and its layers were not checked
        # against the grid, so they are not read.
        if well_name not in wells.wells:
            continue
        named_cells.setdefault(well_name, set()).update(
            int(dimensions.flat_index(record["i"] - 1, record["j"] - 1, k - 1))
            for k in range(record["k1"], record["k2"] + 1)
        )
        time = record.get("schedule_time", 0.0)
        start_times[well_name] = min(start_times.get(well_name, time), time)

    headers_by_well: dict[str, list[typing.Mapping[str, typing.Any]]] = {}
    for occurrence in welsegs_records:
        headers_by_well.setdefault(occurrence["well"], []).append(occurrence)

    compsegs_by_well: dict[str, list[typing.Mapping[str, typing.Any]]] = {}
    for occurrence in compsegs_records:
        compsegs_by_well.setdefault(occurrence["well"], []).append(occurrence)

    updated_wells = dict(wells.wells)
    for keyword, named in (("WELSEGS", headers_by_well), ("COMPSEGS", compsegs_by_well)):
        for well_name in named:
            if well_name not in updated_wells:
                raise ValidationError(
                    f"`{keyword}` names well {well_name!r}, which the deck does not define."
                )
    for well_name in compsegs_by_well:
        if well_name not in headers_by_well:
            raise ValidationError(
                f"Well {well_name!r} has `COMPSEGS` but no `WELSEGS`, so it has no segments to "
                "attach its connections to."
            )
    if headers_by_well:
        warnings.warn(
            "The pressure-drop option and flow model of `WELSEGS`, and the diameter, roughness, "
            "area and volume of its segments, have no effect. The wellbore hydraulics model of "
            f"the well applies all along it. Well(s): {sorted(headers_by_well)}.",
            stacklevel=2,
        )

    without_compsegs = [name for name in headers_by_well if not compsegs_by_well.get(name)]
    if without_compsegs:
        warnings.warn(
            f"{len(without_compsegs)} well(s) have `WELSEGS` but no `COMPSEGS`, so their "
            "connections are not attached to their segments and only their reference depth is "
            f"taken from them: {list_names(without_compsegs)}.",
            stacklevel=2,
        )

    for well_name, headers in headers_by_well.items():
        well = updated_wells[well_name]
        # The path may still change at the time the well gets its first connection, but not once
        # the run or the well has started
        fixed_after = max(current_time, start_times.get(well_name, current_time))
        segments = build_well_segments(
            well_name=well_name, headers=headers, fixed_after=fixed_after
        )
        occurrences = compsegs_by_well.get(well_name)
        if not occurrences:
            updated_wells[well_name] = attrs.evolve(well, reference_depth=segments.top.depth)
            continue

        perforations = attach_perforations_to_segments(
            perforations=well.perforations,
            segments=segments,
            occurrences=occurrences,
            dimensions=dimensions,
            fixed_after=fixed_after,
            left_out=named_cells.get(well_name, set())  # type: ignore[operator]
            - {perforation.cell_index for perforation in well.perforations},
        )

        # A lateral is kept when a perforation is on it or on a lateral that leaves it
        used = {perforation.branch for perforation in perforations} - {MAIN_BORE}
        for branch in tuple(used):
            parent = segments.get_junction(branch).branch
            while parent != MAIN_BORE and parent not in used:
                used.add(parent)  # type: ignore[arg-type]
                parent = segments.get_junction(parent).branch

        well = attrs.evolve(
            well,
            # The pressure of a multi-segment well is that of its top segment's node
            reference_depth=segments.top.depth,
            perforations=perforations,
            trajectory=segments.get_trajectory(MAIN_BORE),
            laterals=tuple(
                WellLateral(
                    branch=branch,
                    parent_branch=segments.get_junction(branch).branch,
                    junction_measured_depth=segments.get_junction(branch).measured_depth,
                    trajectory=segments.get_trajectory(branch),
                )
                for branch in sorted(used)
            ),
        )
        well.validate_branches()
        updated_wells[well_name] = well

    return Wells(wells=updated_wells, unit_system=wells.unit_system)


def load_wells_from_records(
    grid: Grid,
    welspecs_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    compdat_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    *,
    wpimult_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    welopen_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    control_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
    injector_names: typing.Container[str] = (),
    current_time: Number = 0.0,
) -> Wells:
    """
    Builds a full well roster from every `WELSPECS` and `COMPDAT` record in a
    deck, no matter where in the schedule each one occurs.

    A well introduced later in the schedule, or a completion added to an
    existing well later (a workover, for example), is still built now and
    included in the roster, just marked as not yet active. This means the
    whole run's wells and completions only need building once. As the
    schedule reaches each one's time, it can be switched on in place
    instead of being added partway through the run.

    :param grid: Grid the wells' completions are resolved against.
    :param welspecs_records: Every `WELSPECS` record in the deck.
    :param compdat_records: Every `COMPDAT` record in the deck.
    :param wpimult_records: Every `WPIMULT` record in the deck, if any.
    :param welopen_records: Every `WELOPEN` record in the deck, if any.
    :param control_records: Every `WCONPROD` and `WCONINJE` record in the deck, if any. Only
        their status item is used here, for each well's open or shut flag.
    :param unit_system: The deck's unit system.
    :param injector_names: Names of wells that appear in `WCONINJE`. Every
        other well is built as a producer, since `WELSPECS` and `COMPDAT`
        alone don't say which a well is.
    :param current_time: The point on the schedule clock the roster is
        being built for, in the deck's time unit. Anything scheduled at or
        before this time is marked active; anything later is marked
        pending. Defaults to zero, the start of the run.
    :returns: Wells keyed by name, covering the well's whole life in the schedule. A well that
        `WELSPECS` names more than once is built from its last record, and a `COMPDAT` record of
        a well that `WELSPECS` does not define is ignored, with a warning.
    """
    compdat_by_well: dict[str, list[typing.Mapping[str, typing.Any]]] = {}
    wpimult_by_well: dict[str, list[typing.Mapping[str, typing.Any]]] = {}
    welopen_by_well: dict[str, list[typing.Mapping[str, typing.Any]]] = {}
    control_by_well: dict[str, list[typing.Mapping[str, typing.Any]]] = {}
    for record in compdat_records:
        compdat_by_well.setdefault(record["well"], []).append(record)

    if wpimult_records:
        for record in wpimult_records:
            wpimult_by_well.setdefault(record["well"], []).append(record)

    if welopen_records:
        for record in welopen_records:
            welopen_by_well.setdefault(record["well"], []).append(record)

    if control_records:
        for record in control_records:
            control_by_well.setdefault(record["well"], []).append(record)

    # A well that `WELSPECS` names again is the well of its last record, and is built once.
    last_welspecs = {record["well"]: record for record in welspecs_records}
    undefined = sorted(compdat_by_well.keys() - last_welspecs.keys())
    if undefined:
        warnings.warn(
            f"`COMPDAT` names {len(undefined)} well(s) that `WELSPECS` does not define, so their "
            f"connections are ignored: {list_names(undefined)}.",
            stacklevel=2,
        )

    wells = {
        record["well"]: load_well_from_records(
            grid,
            welspecs_record=record,
            compdat_records=compdat_by_well.get(record["well"], []),
            wpimult_records=wpimult_by_well.get(record["well"]),
            welopen_records=welopen_by_well.get(record["well"]),
            control_records=control_by_well.get(record["well"]),
            well_type=(
                WellType.INJECTOR if record["well"] in injector_names else WellType.PRODUCER
            ),
            unit_system=unit_system,
            current_time=current_time,
        )
        for record in last_welspecs.values()
    }
    return Wells(wells=wells)


def from_deck_gas_rate(value: Number | None, unit_system: UnitSystem) -> Number | None:
    """
    Converts a gas rate as written in the deck to the unit the rest of the code uses.

    A FIELD deck reports gas rates in Mscf/day; this codebase's internal FIELD convention is raw scf/day, dimensionally consistent with oil/water in stb/day.

    :param value: Raw gas rate value as written in the deck, or None.
    :param unit_system: The deck's unit system.
    :returns: value unchanged, except multiplied by 1000 when
        `unit_system` is FIELD. A FIELD deck reports gas
        rates in Mscf/day; this codebase's internal FIELD convention is
        raw scf/day, dimensionally consistent with oil/water in stb/day.
        Not applied for any other `unit_system`.
    """
    if value is None:
        return None
    return value * c.MSCF_TO_SCF if unit_system is UnitSystem.FIELD else value


def from_deck_reservoir_rate(value: Number | None, unit_system: UnitSystem) -> Number | None:
    """
    Converts a reservoir volume rate as written in the deck to the unit of the model.

    A FIELD deck gives it in reservoir barrels per day, and a FIELD model holds reservoir volumes
    in cubic feet. The other unit systems use one unit for both.

    :param value: Reservoir volume rate as written in the deck, or `None`.
    :param unit_system: The deck's unit system.
    :returns: The rate in the unit of the model.
    """
    if value is None:
        return None
    return value * get_stb_to_volume_factor(unit_system)


def select_current_records(
    records: typing.Sequence[typing.Mapping[str, typing.Any]],
    *,
    key: str,
    current_time: Number,
) -> dict[str, typing.Mapping[str, typing.Any]]:
    """
    Picks, for each well or group name, whichever one record from a
    keyword is actually in effect at a given point in the schedule.

    A record scheduled for later than the given time is not counted yet.
    Among the records that have already taken effect for a name, the one
    scheduled most recently wins, since it is the latest change.

    :param records: Every record for one keyword, from any point in the schedule.
    :param key: Which field on a record holds the well or group name.
    :param current_time: The point on the schedule clock to resolve records for.
    :returns: One record per name, the one currently in effect.
    """
    current: dict[str, typing.Mapping[str, typing.Any]] = {}
    current_times: dict[str, Number] = {}
    for record in records:
        schedule_time = record.get("schedule_time", 0.0)
        if schedule_time > current_time:
            continue

        name = record[key]
        if name not in current or schedule_time >= current_times[name]:
            current[name] = record
            current_times[name] = schedule_time
    return current


def is_status_only_producer_record(record: typing.Mapping[str, typing.Any]) -> bool:
    """
    Checks whether a `WCONPROD` record only changes the well's status.

    A record that shuts or stops a well and leaves the control mode defaulted, such as
    `'WELL' 'SHUT' 15* /`, sets no control: only the status takes effect and the well keeps
    whichever control it had.

    :param record: One parsed `WCONPROD` record.
    :returns: `True` if the control mode is defaulted and the status is `SHUT` or `STOP`.
    """
    return record.get("control_mode") is None and str(record.get("status") or "OPEN").upper() in {
        "SHUT",
        "STOP",
    }


PRODUCER_MODE_RATE_QUANTITY: typing.Final[dict[ProducerControlMode, RateQuantity]] = {
    ProducerControlMode.OIL_RATE: RateQuantity.OIL,
    ProducerControlMode.WATER_RATE: RateQuantity.WATER,
    ProducerControlMode.GAS_RATE: RateQuantity.GAS,
    ProducerControlMode.LIQUID_RATE: RateQuantity.LIQUID,
    ProducerControlMode.RESERVOIR_VOLUME_RATE: RateQuantity.RESERVOIR,
}
"""The rate each rate-controlled producer mode targets."""


def load_producer_control_from_record(
    record: typing.Mapping[str, typing.Any], unit_system: UnitSystem
) -> ProducerControl:
    """
    Builds a `ProducerControl` from one `WCONPROD` record.

    :param record: One parsed `WCONPROD` record.
    :param unit_system: The deck's unit system.
    :returns: Constructed `ProducerControl`, with the `WCONPROD` VFP table number and ALQ. Adds an
        implicit `BHPLimit(min_value=bhp)`
        when `bhp` is given and mode isn't `BHP`, and an implicit
        `THPLimit(min_value=thp)` when `thp` is given and mode isn't `THP`.
    """
    if record.get("control_mode") is None:
        raise ValidationError(
            f"`WCONPROD` for well {record.get('well')!r} has no control mode, which an open "
            "well needs."
        )

    mode = PRODUCER_CONTROL_MODE_MAP[record["control_mode"]]
    limits: list[Limit] = []
    bhp = record.get("bhp")
    if bhp is not None and mode is not ProducerControlMode.BHP:
        limits.append(BHPLimit(min_value=bhp, unit_system=unit_system))

    thp = record.get("thp")
    if thp is not None and mode is not ProducerControlMode.THP:
        limits.append(THPLimit(min_value=thp, unit_system=unit_system))

    rates = {
        RateQuantity.OIL: record.get("oil_rate"),
        RateQuantity.WATER: record.get("water_rate"),
        RateQuantity.GAS: from_deck_gas_rate(record.get("gas_rate"), unit_system),
        RateQuantity.LIQUID: record.get("liquid_rate"),
        RateQuantity.RESERVOIR: from_deck_reservoir_rate(
            record.get("reservoir_volume_rate"), unit_system
        ),
    }
    controlling = PRODUCER_MODE_RATE_QUANTITY.get(mode)
    target_rate = None if controlling is None else rates[controlling]

    # Every other rate in the record is a limit, whatever the control mode: a well on `ORAT`
    # with a liquid rate given moves to liquid rate control when that rate is reached.
    for quantity, value in rates.items():
        if quantity is not controlling and value is not None and value > 0.0:
            limits.append(RateLimit(quantity=quantity, max_value=value, unit_system=unit_system))

    vfp_table = record.get("vfp_table")
    return ProducerControl(
        mode=mode,
        target_rate=target_rate,
        target_bhp=bhp,
        target_thp=record.get("thp"),
        limits=tuple(limits),
        vfp_table=int(vfp_table) if vfp_table else None,
        artificial_lift_quantity=record.get("alq") or 0.0,
        unit_system=unit_system,
    )


def get_observed_rates(control: ProducerControl) -> tuple[Number, Number, Number] | None:
    """
    Gets the measured oil, water and gas rates of a history-matched producer.

    :param control: The producer's control.
    :returns: The three rates, or `None` if the control does not carry all three.
    """
    rates = (control.observed_oil_rate, control.observed_water_rate, control.observed_gas_rate)
    oil, water, gas = rates
    if oil is None or water is None or gas is None:
        return None
    return oil, water, gas


def load_history_producer_control_from_record(
    record: typing.Mapping[str, typing.Any], unit_system: UnitSystem
) -> ProducerControl:
    """
    Loads the control of a history-matched producer from one `WCONHIST` record.

    The well is held to the measured quantity the record names, and the other measured rates are
    not limits. Its only limit is a bottom hole pressure of one standard atmosphere.

    :param record: One parsed `WCONHIST` record.
    :param unit_system: The deck's unit system.
    :returns: The producer's control.
    :raises ValidationError: If the record controls the bottom hole pressure but gives none.
    """
    oil_rate = record.get("oil_rate") or 0.0
    water_rate = record.get("water_rate") or 0.0
    gas_rate = typing.cast(
        "Number", from_deck_gas_rate(record.get("gas_rate") or 0.0, unit_system)
    )
    control_mode = record["control_mode"]
    target_rate = None
    target_bhp = None
    if control_mode == "RESV":
        mode = ProducerControlMode.HISTORY_RESERVOIR_VOLUME_RATE
    else:
        mode = PRODUCER_CONTROL_MODE_MAP[control_mode]

    if control_mode == "ORAT":
        target_rate = oil_rate
    elif control_mode == "WRAT":
        target_rate = water_rate
    elif control_mode == "GRAT":
        target_rate = gas_rate
    elif control_mode == "LRAT":
        target_rate = oil_rate + water_rate
    elif control_mode == "BHP":
        target_bhp = record.get("bhp")
        if not target_bhp:
            raise ValidationError(
                f"`WCONHIST` controls well {record['well']!r} by bottom hole pressure but gives none."
            )

    if unit_system is UnitSystem.FIELD:
        minimum_bhp = c.STANDARD_PRESSURE_PSI
    elif unit_system is UnitSystem.METRIC:
        minimum_bhp = c.STANDARD_PRESSURE_BAR
    elif unit_system is UnitSystem.LAB:
        minimum_bhp = c.STANDARD_PRESSURE_ATM
    else:
        minimum_bhp = c.STANDARD_PRESSURE_PASCAL

    vfp_table = record.get("vfp_table")
    return ProducerControl(
        mode=mode,
        target_rate=target_rate,
        target_bhp=target_bhp,
        limits=(BHPLimit(min_value=minimum_bhp, unit_system=unit_system),),
        vfp_table=int(vfp_table) if vfp_table else None,
        artificial_lift_quantity=record.get("alq") or 0.0,
        observed_oil_rate=oil_rate,
        observed_water_rate=water_rate,
        observed_gas_rate=gas_rate,
        unit_system=unit_system,
    )


def get_compdat_records(deck_file: DeckFile) -> list[typing.Mapping[str, typing.Any]]:
    """
    Reads the `COMPDAT` records with the column and row of a defaulted connection filled in.

    A connection that leaves `I` or `J` defaulted lies at the location of the well's head, which
    its `WELSPECS` gives. The `WELSPECS` in force is the latest one at or before the record.

    :param deck_file: The deck to read.
    :returns: The records in file order. A record whose `I` and `J` are given is returned as read.
    """
    records = deck_file.get_shared("COMPDAT") or []
    if all(record["i"] and record["j"] for record in records):
        return list(records)

    heads: dict[str, list[tuple[Number, Integer, Integer]]] = {}
    for welspecs in deck_file.get_shared("WELSPECS") or []:
        heads.setdefault(welspecs["well"], []).append((
            welspecs.get("schedule_time", 0.0),
            welspecs["i"],
            welspecs["j"],
        ))

    resolved: list[typing.Mapping[str, typing.Any]] = []
    for record in records:
        if record["i"] and record["j"]:
            resolved.append(record)
            continue
        candidates = heads.get(record["well"], [])
        time = record.get("schedule_time", 0.0)
        in_force = [head for head in candidates if head[0] <= time] or candidates[:1]
        if not in_force:
            resolved.append(record)
            continue
        _, head_i, head_j = in_force[-1]
        resolved.append({**record, "i": record["i"] or head_i, "j": record["j"] or head_j})
    return resolved


def get_injector_records(deck_file: DeckFile) -> list[typing.Mapping[str, typing.Any]]:
    """
    Gets every injector control record of the deck, in the shape of a `WCONINJE` record.

    A `WCONINJH` record holds what an injector measured. It is read as a control that holds the
    measured rate, or, if the record controls by bottom hole pressure, the measured pressure. The
    measured pressure of a rate-controlled well is not a limit, and nor is its measured tubing
    head pressure, since an observation says what the well did, not what it may not exceed.

    :param deck_file: The parsed deck.
    :returns: The `WCONINJE` records, then the `WCONINJH` records as `WCONINJE` records.
    """
    records = list(deck_file.get_shared("WCONINJE") or [])
    for record in deck_file.get_shared("WCONINJH") or []:
        by_pressure = record["control_mode"] == "BHP"
        phase = "WATER" if record["phase"] in ("WAT", "WATER") else record["phase"]
        records.append({
            **record,
            "injector_type": phase,
            "bhp": record.get("bhp") if by_pressure else None,
            "thp": None,
        })
    return records


def load_injector_control_from_record(
    record: typing.Mapping[str, typing.Any], unit_system: UnitSystem
) -> InjectorControl:
    """
    Builds an `InjectorControl` from one `WCONINJE` record.

    :param record: One parsed `WCONINJE` record.
    :param unit_system: The deck's unit system.
    :returns: Constructed `InjectorControl`. Adds an implicit `BHPLimit(max_value=bhp)`
        when `bhp` is given and mode isn't `BHP`, an implicit
        `THPLimit(max_value=thp)` when `thp` is given and mode isn't `THP`, and a
        `RateLimit` for each of the surface and reservoir rates given that the mode does not
        hold the well to.
    """
    mode = INJECTOR_CONTROL_MODE_MAP[record["control_mode"]]
    phase = FluidPhase(record["injector_type"].lower())
    limits: list[Limit] = []
    bhp = record.get("bhp")
    if bhp is not None and mode is not InjectorControlMode.BHP:
        limits.append(BHPLimit(max_value=bhp, unit_system=unit_system))

    thp = record.get("thp")
    if thp is not None and mode is not InjectorControlMode.THP:
        limits.append(THPLimit(max_value=thp, unit_system=unit_system))

    surface_rate = record.get("rate")
    if phase is FluidPhase.GAS:
        surface_rate = from_deck_gas_rate(surface_rate, unit_system)
    reservoir_rate = from_deck_reservoir_rate(record.get("reservoir_volume_rate"), unit_system)
    rate = reservoir_rate if mode is InjectorControlMode.RESERVOIR_VOLUME_RATE else surface_rate

    # Whatever the control mode, neither rate the record gives is exceeded
    for controlling, quantity, value in (
        (InjectorControlMode.RATE, RateQuantity(phase.value), surface_rate),
        (InjectorControlMode.RESERVOIR_VOLUME_RATE, RateQuantity.RESERVOIR, reservoir_rate),
    ):
        if mode is not controlling and value is not None and value > 0.0:
            limits.append(RateLimit(quantity=quantity, max_value=value, unit_system=unit_system))

    vfp_table = record.get("vfp_table")
    return InjectorControl(
        injected_phase=phase,
        mode=mode,
        target_rate=rate,
        target_bhp=bhp,
        target_thp=record.get("thp"),
        limits=tuple(limits),
        vfp_table=int(vfp_table) if vfp_table else None,
        unit_system=unit_system,
    )


def get_minimum_rate_action(workover_action: WorkoverAction) -> WorkoverAction:
    """
    Gets what a deck does on a minimum rate.

    The workover of a `WECON` or `GECON` record is for its ratio limits. A well, or a group's
    wells, below a minimum rate are shut whatever it says, and plugged if it says so.

    :param workover_action: The record's workover action.
    :returns: The action of its minimum rate limits.
    """
    if workover_action in (
        WorkoverAction.NONE,
        WorkoverAction.CON,
        WorkoverAction.PLUS_CON,
    ):
        return WorkoverAction.WELL
    return workover_action


def load_economic_limits_from_record(
    record: typing.Mapping[str, typing.Any], unit_system: UnitSystem
) -> tuple[EconomicLimit, ...]:
    """
    Loads a well's economic limits from one `WECON` record.

    :param record: One parsed `WECON` record.
    :param unit_system: The deck's unit system.
    :returns: One economic limit per non-zero threshold present on the
        record (minimum oil rate, water cut, GOR, water-gas ratio). A
        minimum oil rate of exactly zero is treated as "no limit", matching
        the deck's own default.
    """
    workover_action = WorkoverAction(record.get("workover_action", "NONE"))
    end_run = bool(record.get("end_run", False))

    limits = []
    for quantity, field_name in ECONOMIC_MIN_RATE_QUANTITY_FIELDS.items():
        value = record.get(field_name)
        if not value:
            continue
        if quantity == EconomicQuantity.GAS_RATE:
            value = from_deck_gas_rate(value, unit_system)
        limits.append(
            EconomicLimit(
                quantity=quantity,
                min_value=value,
                workover_action=get_minimum_rate_action(workover_action),
                end_run=end_run,
                unit_system=unit_system,
            )
        )

    for quantity, field_name in ECONOMIC_QUANTITY_FIELDS.items():
        value = record.get(field_name)
        if value is None:
            continue

        # GOR (scf/stb) and water-gas ratio (stb/scf) both carry a gas
        # term. The Mscf/scf deck convention applies to that term the
        # same way it does to a standalone gas rate.
        if quantity == EconomicQuantity.GOR:
            value = from_deck_gas_rate(value, unit_system)
        elif quantity is EconomicQuantity.WATER_GAS_RATIO and unit_system is UnitSystem.FIELD:
            value /= c.MSCF_TO_SCF
        limits.append(
            EconomicLimit(
                quantity=quantity,
                max_value=value,
                workover_action=workover_action,
                end_run=end_run,
                unit_system=unit_system,
            )
        )
    return tuple(limits)


def apply_economic_limits(
    controls: WellControls,
    wecon_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    unit_system: UnitSystem,
    current_time: Number = 0.0,
) -> None:
    """
    Adds each well's economic limits onto its existing control in
    `controls`, in place, using whichever `WECON` record is in effect for
    that well at a given point in the schedule.

    If a well has more than one `WECON` record over the schedule, only the
    most recent one that has already taken effect is used. A reissue
    replaces all of that well's earlier economic limits, and a record with no limits
    withdraws them, matching how a well's other controls are reissued.

    :param controls: Well controls to update.
    :param wecon_records: Every `WECON` record in the deck.
    :param unit_system: The deck's unit system.
    :param current_time: The point on the schedule clock to resolve limits
        for, in the deck's time unit. Defaults to zero, the start of the run.
    :raises KeyError: If a record's well has no control set in `controls` yet.
    """
    current_records = select_current_records(wecon_records, key="well", current_time=current_time)
    for well_name, record in current_records.items():
        current_control = controls[well_name]
        new_limits = load_economic_limits_from_record(record, unit_system=unit_system)
        kept_limits = tuple(
            limit for limit in current_control.limits if not isinstance(limit, EconomicLimit)
        )
        controls.set(well_name, attrs.evolve(current_control, limits=kept_limits + new_limits))


def load_group_economic_limits_from_record(
    record: typing.Mapping[str, typing.Any], unit_system: UnitSystem
) -> tuple[EconomicLimit, ...]:
    """
    Loads a group's economic limits from one `GECON` record.

    Same shape as `load_economic_limits_from_record`, except `GECON`
    carries a fifth quantity `WECON` doesn't, `min_gas_rate`, and its
    workover field is named `workover_procedure`, defaulting to `NONE`
    rather than `WELL`. A group's limit is tracked but not enforced
    unless a procedure is explicitly named.

    :param record: One parsed `GECON` record.
    :param unit_system: The deck's unit system.
    :returns: One economic limit per non-zero threshold present on the
        record (minimum oil rate, minimum gas rate, water cut, GOR,
        water-gas ratio).
    """
    workover_action = WorkoverAction(record.get("workover_procedure", "NONE"))
    end_run = bool(record.get("end_run", False))

    limits = []
    for quantity, field_name in ECONOMIC_MIN_RATE_QUANTITY_FIELDS.items():
        value = record.get(field_name)
        if not value:
            continue
        if quantity == EconomicQuantity.GAS_RATE:
            value = from_deck_gas_rate(value, unit_system)
        limits.append(
            EconomicLimit(
                quantity=quantity,
                min_value=value,
                workover_action=get_minimum_rate_action(workover_action),
                end_run=end_run,
                unit_system=unit_system,
            )
        )

    for quantity, field_name in ECONOMIC_QUANTITY_FIELDS.items():
        value = record.get(field_name)
        if value is None:
            continue
        if quantity == EconomicQuantity.GOR:
            value = from_deck_gas_rate(value, unit_system)
        elif quantity is EconomicQuantity.WATER_GAS_RATIO and unit_system is UnitSystem.FIELD:
            value /= c.MSCF_TO_SCF
        limits.append(
            EconomicLimit(
                quantity=quantity,
                max_value=value,
                workover_action=workover_action,
                end_run=end_run,
                unit_system=unit_system,
            )
        )
    return tuple(limits)


def apply_group_economic_limits(
    group_controls: GroupControls,
    gecon_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    unit_system: UnitSystem,
    current_time: Number = 0.0,
) -> None:
    """
    Adds each group's economic limits onto its existing control in
    `group_controls`, in place, using whichever `GECON` record is in
    effect for that group at a given point in the schedule.

    A reissue replaces all of that group's earlier economic limits, and a record with no
    limits withdraws them, matching `apply_economic_limits`' own well-level behavior. Deciding which member well to act on when a group's limit
    is breached isn't implemented - this only loads and stores the
    limits themselves.

    :param group_controls: Group controls to update.
    :param gecon_records: Every `GECON` record in the deck.
    :param unit_system: The deck's unit system.
    :param current_time: The point on the schedule clock to resolve
        limits for, in the deck's time unit. Defaults to zero, the start
        of the run.
    :raises KeyError: If a record's group has no control set in `group_controls` yet.
    """
    current_records = select_current_records(gecon_records, key="group", current_time=current_time)
    for group_name, record in current_records.items():
        current_control = group_controls[group_name]
        new_limits = load_group_economic_limits_from_record(record, unit_system=unit_system)
        group_controls.set(group_name, attrs.evolve(current_control, limits=new_limits))


def apply_weltarg(
    control: WellControl, record: typing.Mapping[str, typing.Any], unit_system: UnitSystem
) -> WellControl:
    """
    Applies one `WELTARG` record to an already-resolved control, changing
    only its mode and the one target value the record names, leaving
    everything else (limits, efficiency factor, guide rate) as it was.

    :param control: The well's control just before this `WELTARG`.
    :param record: One parsed `WELTARG` record.
    :param unit_system: The deck's unit system, which decides how a gas rate is written.
    :returns: `control` with its mode and matching target field updated.
    :raises ValidationError: If the record's `control_mode` doesn't apply
        to `control`'s kind (e.g. an oil-rate target on an injector).
    """
    control_mode = record["control_mode"]
    if isinstance(control, InjectorControl):
        control_mode = get_injector_weltarg_mode(
            deck_mode=control_mode, injected_phase=control.injected_phase
        )

    try:
        new_mode = (
            PRODUCER_CONTROL_MODE_MAP[control_mode]
            if isinstance(control, ProducerControl)
            else INJECTOR_CONTROL_MODE_MAP[control_mode]
        )
    except KeyError:
        raise ValidationError(
            f"`WELTARG` control mode {control_mode!r} doesn't apply to a "
            f"{'producer' if isinstance(control, ProducerControl) else 'injector'}."
        ) from None

    target_field = WELTARG_TARGET_FIELD[control_mode]
    if target_field is None:
        return attrs.evolve(control, mode=new_mode)
    value = record["value"]
    sets_gas_rate = control_mode == "GRAT" or (
        control_mode == "RATE"
        and isinstance(control, InjectorControl)
        and control.injected_phase is FluidPhase.GAS
    )
    if sets_gas_rate:
        value = from_deck_gas_rate(value, unit_system)
    elif control_mode == "RESV":
        value = from_deck_reservoir_rate(value, unit_system)

    as_limit = (
        None
        if new_mode is control.mode  # type: ignore[attr-defined]
        else get_weltarg_limit(
            deck_mode=control_mode, is_injector=isinstance(control, InjectorControl)
        )
    )
    if as_limit is not None:
        # A well held to another quantity keeps its mode, and the value is the limit on this one
        kind, quantity, bound = as_limit
        return attrs.evolve(
            control,
            limits=replace_limit(control.limits, kind, quantity, bound, value, control),  # type: ignore[arg-type]
        )
    return attrs.evolve(control, mode=new_mode, **{target_field: value})


def replace_limit(
    limits: tuple[Limit, ...],
    kind: str,
    quantity: RateQuantity | None,
    bound: str,
    value: Number,
    control: WellControl,
) -> tuple[Limit, ...]:
    """
    The limits of a control with one bound of one of them set to `value`.

    :param limits: The control's limits.
    :param kind: `"bhp"`, `"thp"` or `"rate"`.
    :param quantity: The rate's quantity, `None` for a pressure.
    :param bound: `"min"` or `"max"`, which side of a pressure limit is set. A rate has a ceiling.
    :param value: The new value, in the control's unit system.
    :param control: The control, for its unit system.
    :returns: The limits with the one replaced or added, the others as they were.
    """
    kept: list[Limit] = []
    previous: Limit | None = None
    for limit in limits:
        if kind == "rate" and isinstance(limit, RateLimit) and limit.quantity is quantity:
            previous = limit
        elif kind == "bhp" and isinstance(limit, BHPLimit):
            previous = limit
        elif kind == "thp" and isinstance(limit, THPLimit):
            previous = limit
        else:
            kept.append(limit)

    if kind == "rate":
        new: Limit = RateLimit(
            quantity=typing.cast("RateQuantity", quantity),
            max_value=value,
            unit_system=control.unit_system,
        )
    else:
        bounds = {
            "min_value": getattr(previous, "min_value", None),
            "max_value": getattr(previous, "max_value", None),
        }
        bounds[f"{bound}_value"] = value
        new = (BHPLimit if kind == "bhp" else THPLimit)(**bounds, unit_system=control.unit_system)
    return (*kept, new)


def load_controls_from_records(
    wconprod_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    wconinje_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    unit_system: UnitSystem,
    weltarg_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
    current_time: Number = 0.0,
    wconhist_records: typing.Sequence[typing.Mapping[str, typing.Any]] | None = None,
) -> WellControls:
    """
    Builds well controls from every `WCONPROD`, `WCONINJE`, and `WELTARG`
    record in a deck, replayed in schedule order up to a given point in time.

    A well with more than one control record over the course of the
    schedule is changing control mode partway through the run, or in some
    cases converting between producer and injector. A `WCONPROD`/
    `WCONINJE` record replaces the well's control outright; a `WELTARG`
    record only changes the one target value (and mode) it names, leaving
    everything else about the well's current control as it was.

    :param wconprod_records: Every `WCONPROD` record in the deck.
    :param wconinje_records: Every `WCONINJE` record in the deck.
    :param unit_system: The deck's unit system.
    :param weltarg_records: Every `WELTARG` record in the deck, if any.
    :param current_time: The point on the schedule clock to resolve
        controls for, in the deck's time unit. Defaults to zero, the start
        of the run.
    :param wconhist_records: Every `WCONHIST` record in the deck, if any.
    :returns: Well controls keyed by well name, one per well that has a
        control in effect by this time.
    :raises ValidationError: If a `WELTARG` record's well has no
        `WCONPROD`/`WCONINJE` control yet at the point it takes effect.
    """
    # (schedule_time, priority, kind, record). priority orders a same-time
    # `WCONPROD`/`WCONINJE` before a `WELTARG`, so a full control restatement
    # establishes the baseline a same-timestep `WELTARG` then fine-tunes,
    # rather than the two racing in file order.
    events_by_well: dict[str, list[tuple[Number, int, str, typing.Mapping[str, typing.Any]]]] = {}
    for record in wconprod_records:
        events_by_well.setdefault(record["well"], []).append((
            record.get("schedule_time", 0.0),
            0,
            "producer",
            record,
        ))

    for record in wconhist_records or []:
        events_by_well.setdefault(record["well"], []).append((
            record.get("schedule_time", 0.0),
            0,
            "history",
            record,
        ))

    for record in wconinje_records:
        events_by_well.setdefault(record["well"], []).append((
            record.get("schedule_time", 0.0),
            0,
            "injector",
            record,
        ))
    if weltarg_records:
        for record in weltarg_records:
            events_by_well.setdefault(record["well"], []).append((
                record.get("schedule_time", 0.0),
                1,
                "target",
                record,
            ))

    controls: dict[str, WellControl] = {}
    for well_name, events in events_by_well.items():
        events.sort(key=lambda event: (event[0], event[1]))
        current_control: WellControl | None = None
        for schedule_time, _, kind, record in events:
            if schedule_time > current_time:
                continue
            if kind == "producer":
                if is_status_only_producer_record(record):
                    continue
                current_control = load_producer_control_from_record(
                    record, unit_system=unit_system
                )
            elif kind == "history":
                current_control = load_history_producer_control_from_record(
                    record, unit_system=unit_system
                )
            elif kind == "injector":
                current_control = load_injector_control_from_record(
                    record, unit_system=unit_system
                )
            else:
                if current_control is None:
                    raise ValidationError(
                        f"`WELTARG` references well {well_name!r} before it has any "
                        "`WCONPROD`/`WCONINJE` control to modify."
                    )
                current_control = apply_weltarg(current_control, record, unit_system)

        if current_control is not None:
            controls[well_name] = current_control
    return WellControls(controls=controls, unit_system=unit_system)


def load_groups_from_records(
    gruptree_records: typing.Sequence[typing.Mapping[str, typing.Any]],
) -> WellGroups:
    """
    Builds a `WellGroups` hierarchy from `GRUPTREE` records.

    :param gruptree_records: All parsed `GRUPTREE` records (`child`/`parent` fields).
    :returns: `WellGroups`.
    """
    groups = {
        record["child"]: WellGroup(name=record["child"], parent=record["parent"])
        for record in gruptree_records
    }
    return WellGroups(groups=groups)


def load_group_control_from_record(
    record: typing.Mapping[str, typing.Any],
    *,
    is_injection: bool,
    unit_system: UnitSystem,
) -> GroupControl:
    """
    Builds a `GroupControl` from one `GCONPROD`/`GCONINJE` record.

    :param record: One parsed `GCONPROD` or `GCONINJE` record.
    :param is_injection: `True` for a `GCONINJE` record, `False` for `GCONPROD`.
    :param unit_system: The deck's unit system.
    :returns: Constructed `GroupControl`.
    """
    if is_injection:
        injected_phase = (
            FluidPhase(record["injector_type"].lower()) if record.get("injector_type") else None
        )
        if record["control_mode"] == "RESV":
            target_rate = from_deck_reservoir_rate(
                record.get("reservoir_volume_rate"), unit_system
            )
        else:
            target_rate = record.get("rate")
            if injected_phase is FluidPhase.GAS:
                target_rate = from_deck_gas_rate(target_rate, unit_system)
        return GroupControl(
            mode=GROUP_INJECTOR_CONTROL_MODE_MAP[record["control_mode"]],
            target_rate=target_rate,
            injected_phase=injected_phase,
            unit_system=unit_system,
        )

    control_mode = record["control_mode"]
    if control_mode == "ORAT":
        target_rate = record.get("oil_rate")
    elif control_mode == "WRAT":
        target_rate = record.get("water_rate")
    elif control_mode == "GRAT":
        target_rate = from_deck_gas_rate(record.get("gas_rate"), unit_system)
    elif control_mode == "LRAT":
        target_rate = record.get("liquid_rate")
    elif control_mode == "RESV":
        target_rate = from_deck_reservoir_rate(record.get("reservoir_volume_rate"), unit_system)
    else:
        target_rate = None

    return GroupControl(
        mode=GROUP_PRODUCER_CONTROL_MODE_MAP[control_mode],
        target_rate=target_rate,
        unit_system=unit_system,
    )


def load_group_controls_from_records(
    gconprod_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    gconinje_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    unit_system: UnitSystem,
    current_time: Number = 0.0,
) -> GroupControls:
    """
    Builds group controls from every `GCONPROD` and `GCONINJE` record in a
    deck, resolved to whichever control is actually in effect for each
    group at a given point in the schedule.

    A group holds a production control and an injection control for each phase it is given
    targets for, and a later record replaces only the one of its own kind and phase.

    :param gconprod_records: Every `GCONPROD` record in the deck.
    :param gconinje_records: Every `GCONINJE` record in the deck.
    :param unit_system: The deck's unit system.
    :param current_time: The point on the schedule clock to resolve
        controls for, in the deck's time unit. Defaults to zero, the start
        of the run.
    :returns: Group controls keyed by group name, one per group that has a
        control in effect by this time.
    """
    candidates: list[tuple[typing.Mapping[str, typing.Any], bool]] = [
        (record, False) for record in gconprod_records
    ] + [(record, True) for record in gconinje_records]

    def get_slot(record: typing.Mapping[str, typing.Any], is_injection: bool) -> tuple[str, str]:
        phase = str(record.get("injector_type") or "") if is_injection else ""
        return record["group"], f"{int(is_injection)}{phase.upper()}"

    current: dict[tuple[str, str], tuple[typing.Mapping[str, typing.Any], bool]] = {}
    current_times: dict[tuple[str, str], Number] = {}
    for record, is_injection in candidates:
        schedule_time = record.get("schedule_time", 0.0)
        if schedule_time > current_time:
            continue
        slot = get_slot(record, is_injection)
        if slot not in current or schedule_time >= current_times[slot]:
            current[slot] = (record, is_injection)
            current_times[slot] = schedule_time

    controls = GroupControls(controls={}, unit_system=unit_system)
    for (group_name, _), (record, is_injection) in current.items():
        controls.set(
            group_name,
            load_group_control_from_record(
                record, is_injection=is_injection, unit_system=unit_system
            ),
        )
    # A control first given later in the schedule has a row from the start that holds nothing
    # until then: no production target, and no injection of its own
    loaded = set(current)
    for record, is_injection in candidates:
        slot = get_slot(record, is_injection)
        if slot in loaded:
            continue
        loaded.add(slot)
        injected_phase = (
            FluidPhase(record["injector_type"].lower())
            if is_injection and record.get("injector_type")
            else None
        )
        controls.set(
            slot[0],
            GroupControl(
                mode=GroupInjectorControlMode.FIELD
                if is_injection
                else GroupProducerControlMode.NONE,
                injected_phase=injected_phase,
                unit_system=unit_system,
            ),
        )
    return controls


def apply_guide_rates(
    controls: WellControls,
    wgrupcon_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    current_time: Number = 0.0,
) -> None:
    """
    Sets each well's guide rate on its existing control in `controls`, in
    place, using whichever `WGRUPCON` record is in effect for that well at a
    given point in the schedule.

    :param controls: Well controls to update.
    :param wgrupcon_records: Every `WGRUPCON` record in the deck.
    :param current_time: The point on the schedule clock to resolve guide
        rates for, in the deck's time unit. Defaults to zero, the start of the run.
    :raises KeyError: If a record's well has no control set in `controls` yet.
    """
    current_records = select_current_records(
        wgrupcon_records, key="well", current_time=current_time
    )
    for well_name, record in current_records.items():
        guide_rate = record.get("guide_rate")
        if guide_rate is None:
            continue
        current_control = controls[well_name]
        controls.set(well_name, attrs.evolve(current_control, guide_rate=guide_rate))


DRAWDOWN_PHASE_QUANTITY: typing.Final[dict[str, RateQuantity]] = {
    "OIL": RateQuantity.LIQUID,
    "WATER": RateQuantity.LIQUID,
    "LIQ": RateQuantity.LIQUID,
    "GAS": RateQuantity.GAS,
}
"""The rate a drawdown limit holds to, by the phase a `WELDRAW` record, or the well's preferred phase,
names. A drawdown of an oil producer is that of the liquid it makes."""


def load_drawdown_limit_from_record(
    record: typing.Mapping[str, typing.Any],
    *,
    preferred_phase: str,
    unit_system: UnitSystem,
) -> DrawdownLimit | None:
    """
    Loads a producer's drawdown limit from one `WELDRAW` record.

    :param record: One parsed `WELDRAW` record.
    :param preferred_phase: The phase `WELSPECS` gives the well, which the limit is of when the
        record names none.
    :param unit_system: The deck's unit system.
    :returns: The limit, or `None` if the record gives no drawdown, which withdraws it.
    :raises NotSupportedError: If the record asks for the largest drawdown among the well's
        connections (`GRID_BLOCKS` of `MAX`), which is not supported. `USE_LIMIT` bounds the
        well's potential, which is not computed, so it changes nothing.
    """
    if str(record.get("grid_blocks") or "AVG").upper() != "AVG":
        raise NotSupportedError(
            f"`WELDRAW` for well {record['well']!r} sets `GRID_BLOCKS` to "
            f"{record['grid_blocks']!r}, which is not supported: the drawdown is averaged over "
            "the connections."
        )

    drawdown = record.get("max_drawdown")
    if not drawdown:
        return None

    phase = str(record.get("phase") or preferred_phase).upper()
    return DrawdownLimit(
        quantity=DRAWDOWN_PHASE_QUANTITY[phase], max_value=drawdown, unit_system=unit_system
    )


def load_injection_economic_limit_from_record(
    record: typing.Mapping[str, typing.Any],
    *,
    phase: FluidPhase | None,
    unit_system: UnitSystem,
) -> EconomicLimit | None:
    """
    Loads an injector's economic limit from one `WECONINJ` record: the well is shut once its
    injection rate falls below the minimum.

    :param record: One parsed `WECONINJ` record.
    :param phase: The phase the well injects, `None` if it is not known to inject.
    :param unit_system: The deck's unit system.
    :returns: The limit, or `None` if the record gives no minimum rate, which withdraws it, or the
        well injects nothing.
    """
    value = record.get("min_rate")
    if not value or phase is None:
        return None

    if phase is FluidPhase.GAS:
        return EconomicLimit(
            quantity=EconomicQuantity.GAS_INJECTION_RATE,
            min_value=from_deck_gas_rate(value, unit_system),
            workover_action=WorkoverAction.WELL,
            unit_system=unit_system,
        )
    return EconomicLimit(
        quantity=EconomicQuantity.LIQUID_INJECTION_RATE,
        min_value=value,
        workover_action=WorkoverAction.WELL,
        unit_system=unit_system,
    )


def apply_drawdown_limits(
    controls: WellControls,
    weldraw_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    welspecs_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    unit_system: UnitSystem,
    current_time: Number = 0.0,
) -> None:
    """
    Adds each producer's drawdown limit onto its existing control in `controls`, in place, from
    the `WELDRAW` record in effect for it at a point in the schedule. A record replaces the
    well's earlier drawdown limit, and one with no drawdown withdraws it.

    :param controls: Well controls to update.
    :param weldraw_records: Every `WELDRAW` record in the deck.
    :param welspecs_records: Every `WELSPECS` record in the deck, for the preferred phases.
    :param unit_system: The deck's unit system.
    :param current_time: The point on the schedule clock to resolve limits for, in the deck's time
        unit.
    """
    phases = {record["well"]: str(record["phase"]) for record in welspecs_records}
    current = select_current_records(weldraw_records, key="well", current_time=current_time)
    for well_name, record in current.items():
        if well_name not in controls.controls:
            continue
        control = controls[well_name]
        if not isinstance(control, ProducerControl):
            continue

        limit = load_drawdown_limit_from_record(
            record, preferred_phase=phases.get(well_name, "OIL"), unit_system=unit_system
        )
        kept = tuple(item for item in control.limits if not isinstance(item, DrawdownLimit))
        controls.set(
            well_name, attrs.evolve(control, limits=kept if limit is None else (*kept, limit))
        )


def apply_injection_economic_limits(
    controls: WellControls,
    weconinj_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    wconinje_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    unit_system: UnitSystem,
    current_time: Number = 0.0,
) -> None:
    """
    Adds each injector's economic limit onto its existing control in `controls`, in place, from
    the `WECONINJ` record in effect for it at a point in the schedule. A record replaces the
    well's earlier economic limits, and one with no minimum rate withdraws them.

    :param controls: Well controls to update.
    :param weconinj_records: Every `WECONINJ` record in the deck.
    :param wconinje_records: Every `WCONINJE` record, for the phase each well injects.
    :param unit_system: The deck's unit system.
    :param current_time: The point on the schedule clock to resolve limits for, in the deck's time
        unit.
    """
    current = select_current_records(weconinj_records, key="well", current_time=current_time)
    for well_name, record in current.items():
        if well_name not in controls.controls:
            continue
        control = controls[well_name]
        if not isinstance(control, InjectorControl):
            continue

        limit = load_injection_economic_limit_from_record(
            record,
            phase=get_injected_phase_at(wconinje_records, well=well_name, time=current_time),
            unit_system=unit_system,
        )
        kept = tuple(item for item in control.limits if not isinstance(item, EconomicLimit))
        controls.set(
            well_name, attrs.evolve(control, limits=kept if limit is None else (*kept, limit))
        )


def apply_d_factors(
    wells: Wells,
    wdfac_records: typing.Sequence[typing.Mapping[str, typing.Any]],
    current_time: Number = 0.0,
) -> None:
    """
    Sets each well's non-Darcy coefficient on its existing `Well` in
    `wells`, in place, using whichever `WDFAC` record is in effect for
    that well at a given point in the schedule.

    :param wells: Wells to update.
    :param wdfac_records: Every `WDFAC` record in the deck.
    :param current_time: The point on the schedule clock to resolve
        `d_factor` for, in the deck's time unit. Defaults to zero, the
        start of the run.
    :raises KeyError: If a record's well isn't in `wells` yet.
    """
    current_records = select_current_records(wdfac_records, key="well", current_time=current_time)
    for well_name, record in current_records.items():
        d_factor = record.get("d_factor")
        if d_factor is None:
            continue
        wells[well_name] = attrs.evolve(wells[well_name], d_factor=d_factor)


WELL_DEFINING_KEYWORDS = ("WELSPECS", "COMPDAT")
"""The deck keywords that define wells. A deck has wells when it has both, and none when it has neither."""

WELL_DEPENDENT_KEYWORDS = (
    "WECONINJ",
    "WELDRAW",
    "WINJMULT",
    "WDFACCOR",
    "CECON",
    "WCONPROD",
    "WCONHIST",
    "WCONINJE",
    "WCONINJH",
    "WELTARG",
    "WELOPEN",
    "WECON",
    "WPIMULT",
    "WLIFT",
    "WGRUPCON",
    "WELSEGS",
    "COMPSEGS",
)
"""The deck keywords that act on wells by name, so are meaningless in a deck that defines none."""


def find_well_keyword_problem(deck_file: DeckFile) -> str | None:
    """
    Checks that the deck's well keywords are consistent, before any of them is read.

    A deck without wells is fine. What is not fine is a deck that defines wells only halfway
    (`WELSPECS` without `COMPDAT`, or the reverse), or that sets controls, limits or
    completions for wells it never defines.

    :param deck_file: The deck to check.
    :returns: A description of the problem, or `None` if the well keywords are consistent.
    """
    presence = deck_file.has_many(*WELL_DEFINING_KEYWORDS, *WELL_DEPENDENT_KEYWORDS)
    defining = [name for name in WELL_DEFINING_KEYWORDS if presence[name]]
    if len(defining) == 1:
        absent = next(name for name in WELL_DEFINING_KEYWORDS if name not in defining)
        return (
            f"`{defining[0]}` is present but `{absent}` is missing. A well needs both a "
            "`WELSPECS` record and at least one `COMPDAT` completion."
        )
    if not defining:
        dependent = [name for name in WELL_DEPENDENT_KEYWORDS if presence[name]]
        if dependent:
            return (
                f"{', '.join(f'`{name}`' for name in dependent)} "
                f"{'is' if len(dependent) == 1 else 'are'} present but the deck defines no wells "
                "(no `WELSPECS` or `COMPDAT`). Define the wells, or remove these keywords."
            )
    return None


def deck_defines_wells(deck_file: DeckFile) -> bool:
    """
    Checks whether the deck defines any wells.

    :param deck_file: The deck to check.
    :returns: `True` if the deck has `WELSPECS` and `COMPDAT`, `False` if it has neither.
    :raises ValidationError: If the well keywords are inconsistent (see `find_well_keyword_problem`).
    """
    problem = find_well_keyword_problem(deck_file)
    if problem is not None:
        raise ValidationError(f"Cannot load wells from the deck: {problem}")
    return deck_file.has("WELSPECS")


def load_wells(deck_file: DeckFile, grid: Grid, current_time: Number = 0.0) -> Wells:
    """
    Builds the full well roster from a parsed deck, covering every well
    and completion the deck ever defines across the whole schedule.

    :param deck_file: Parsed deck containing `WELSPECS`, `COMPDAT`, and `WCONINJE`.
    :param grid: Grid built from the same deck, used to resolve completion depths.
    :param current_time: The point on the schedule clock the roster is
        being built for, in the deck's time unit. Anything scheduled at or
        before this time is marked active; anything later is marked
        pending. Defaults to zero, the start of the run.
    :returns: Wells for every well the deck defines, at any point in the schedule.
    :raises ValidationError: If the deck has no grid dimensions, defines no wells, or defines them inconsistently.
    """
    if deck_file.dimensions is None:
        raise ValidationError(
            "Deck has no `SPECGRID`/`DIMENS`; `COMPDAT` (I, J, K) can't be resolved."
        )
    if not deck_defines_wells(deck_file):
        raise ValidationError(
            "Cannot load wells from the deck: it defines none (no `WELSPECS` or `COMPDAT`)."
        )

    welspecs = deck_file.get_shared("WELSPECS") or []
    compdat = get_compdat_records(deck_file)
    wconinje = get_injector_records(deck_file)
    wconprod = deck_file.get_shared("WCONPROD") or []
    wconhist = deck_file.get_shared("WCONHIST") or []
    wpimult = deck_file.get_shared("WPIMULT")
    welopen = deck_file.get_shared("WELOPEN")
    injector_names = {record["well"] for record in wconinje}
    wells = load_wells_from_records(
        grid=grid,
        welspecs_records=welspecs,
        compdat_records=compdat,
        wpimult_records=wpimult,
        welopen_records=welopen,
        control_records=[*wconprod, *wconhist, *wconinje],
        unit_system=deck_file.unit_system,
        injector_names=injector_names,
        current_time=current_time,
    )
    return load_well_segments(deck_file, wells, compdat_records=compdat, current_time=current_time)


def load_reserved_limits(deck_file: DeckFile) -> dict[str, tuple[ReservedLimit, ...]]:
    """
    Finds the limits each well is given at any time of the schedule, other than at the start.

    The compiled limits table is fixed when the run starts, so a limit a later `WCONPROD`,
    `WCONINJE`, `WCONHIST` or `WECON` sets must have its row from the start, empty until then:
    a `BHP` or `THP` limit by its kind, a rate or economic limit by its kind and quantity.

    :param deck_file: Parsed deck.
    :returns: The limits by well name, for the wells that have any.
    """
    unit_system = deck_file.unit_system
    found: dict[str, set[ReservedLimit]] = {}
    for keyword, load in (
        ("WCONPROD", load_producer_control_from_record),
        ("WCONHIST", load_history_producer_control_from_record),
        ("WCONINJE", load_injector_control_from_record),
    ):
        records = (
            get_injector_records(deck_file)
            if keyword == "WCONINJE"
            else deck_file.get_shared(keyword) or []
        )
        for record in records:
            if keyword == "WCONPROD" and is_status_only_producer_record(record):
                continue
            for limit in load(record, unit_system=unit_system).limits:
                if isinstance(limit, BHPLimit):
                    found.setdefault(record["well"], set()).add(LimitKind.BHP)
                elif isinstance(limit, THPLimit):
                    found.setdefault(record["well"], set()).add(LimitKind.THP)
                elif isinstance(limit, RateLimit):
                    found.setdefault(record["well"], set()).add((LimitKind.RATE, limit.quantity))

    for record in deck_file.get_shared("WECON") or []:
        for limit in load_economic_limits_from_record(record, unit_system=unit_system):
            found.setdefault(record["well"], set()).add((LimitKind.ECONOMIC, limit.quantity))

    injector_records = get_injector_records(deck_file)
    for record in deck_file.get_shared("WECONINJ") or []:
        # The limit is of the phase the well injects, which a later `WCONINJE` may change
        for phase in {
            FluidPhase(str(injector["injector_type"]).lower())
            for injector in injector_records
            if injector["well"] == record["well"]
        }:
            limit = load_injection_economic_limit_from_record(
                record, phase=phase, unit_system=unit_system
            )
            if limit is not None:
                found.setdefault(record["well"], set()).add((LimitKind.ECONOMIC, limit.quantity))

    welspecs_phases = {
        record["well"]: str(record["phase"]) for record in deck_file.get_shared("WELSPECS") or []
    }
    for record in deck_file.get_shared("WELDRAW") or []:
        limit = load_drawdown_limit_from_record(
            record,
            preferred_phase=welspecs_phases.get(record["well"], "OIL"),
            unit_system=unit_system,
        )
        if limit is not None:
            found.setdefault(record["well"], set()).add((LimitKind.DRAWDOWN, limit.quantity))

    for record in deck_file.get_shared("WELTARG") or []:
        # A `WELTARG` naming a quantity other than the well's own sets the limit on it
        weltarg_limit = get_weltarg_limit(deck_mode=record["control_mode"], is_injector=False)
        if weltarg_limit is not None:
            kind, quantity, _ = weltarg_limit
            found.setdefault(record["well"], set()).add(
                (LimitKind.RATE, quantity) if quantity is not None else LimitKind[kind.upper()]
            )

    def order(item: ReservedLimit) -> tuple[int, str]:
        if isinstance(item, tuple):
            return int(item[0]), "" if item[1] is None else item[1].value
        return int(item), ""

    return {name: tuple(sorted(limits, key=order)) for name, limits in found.items()}


def load_well_controls(deck_file: DeckFile, current_time: Number = 0.0) -> WellControls:
    """
    Builds well controls from a parsed deck, resolved to whatever is
    actually in effect for each well at a given point in the schedule.

    :param deck_file: Parsed deck containing `WCONPROD`, `WCONINJE`,
        `WELTARG`, `WECON`, and `WGRUPCON`.
    :param current_time: The point on the schedule clock to resolve
        controls for, in the deck's time unit. Defaults to zero, the start
        of the run.
    :returns: Well controls for every well that has a control in effect by this time.
    """
    controls = load_controls_from_records(
        wconprod_records=deck_file.get_shared("WCONPROD") or [],
        wconhist_records=deck_file.get_shared("WCONHIST"),
        wconinje_records=get_injector_records(deck_file),
        weltarg_records=deck_file.get_shared("WELTARG"),
        unit_system=deck_file.unit_system,
        current_time=current_time,
    )
    controls.reserved_limits = load_reserved_limits(deck_file)
    wecon = deck_file.get_shared("WECON") or []
    if wecon:
        apply_economic_limits(
            controls=controls,
            wecon_records=wecon,
            unit_system=deck_file.unit_system,
            current_time=current_time,
        )

    weconinj = deck_file.get_shared("WECONINJ") or []
    if weconinj:
        apply_injection_economic_limits(
            controls=controls,
            weconinj_records=weconinj,
            wconinje_records=get_injector_records(deck_file),
            unit_system=deck_file.unit_system,
            current_time=current_time,
        )

    weldraw = deck_file.get_shared("WELDRAW") or []
    if weldraw:
        apply_drawdown_limits(
            controls=controls,
            weldraw_records=weldraw,
            welspecs_records=deck_file.get_shared("WELSPECS") or [],
            unit_system=deck_file.unit_system,
            current_time=current_time,
        )

    wgrupcon = deck_file.get_shared("WGRUPCON") or []
    if wgrupcon:
        apply_guide_rates(controls=controls, wgrupcon_records=wgrupcon, current_time=current_time)
    return controls


def load_groups(deck_file: DeckFile) -> WellGroups:
    """
    Builds the group hierarchy from a parsed deck.

    :param deck_file: Parsed deck.
    :returns: Well groups from `GRUPTREE`.
    :raises DeckParseError: If the deck has no `GRUPTREE`.
    """
    gruptree = deck_file.get_shared("GRUPTREE")
    if not gruptree:
        raise DeckParseError("Cannot load well groups from deck. `GRUPTREE` is missing.")
    return load_groups_from_records(gruptree)


def load_group_controls(deck_file: DeckFile, current_time: Number = 0.0) -> GroupControls:
    """
    Builds group controls from a parsed deck, resolved to whatever is
    actually in effect for each group at a given point in the schedule.

    :param deck_file: Parsed deck containing `GCONPROD`, `GCONINJE`, and `GECON`.
    :param current_time: The point on the schedule clock to resolve
        controls for, in the deck's time unit. Defaults to zero, the start
        of the run.
    :returns: Group controls for every group that has a control in effect by this time.
    :raises DeckParseError: If the deck has neither `GCONPROD` nor `GCONINJE`.
    """
    gconprod = deck_file.get_shared("GCONPROD") or []
    gconinje = deck_file.get_shared("GCONINJE") or []
    gecon = deck_file.get_shared("GECON") or []
    if not gconprod and not gconinje and not gecon:
        raise DeckParseError(
            "Cannot load well group controls from deck. `GCONPROD`, `GCONINJE` and `GECON` are "
            "all missing. At least one should be present."
        )
    controls = load_group_controls_from_records(
        gconprod_records=gconprod,
        gconinje_records=gconinje,
        unit_system=deck_file.unit_system,
        current_time=current_time,
    )
    if gecon:
        # A group may have economic limits and no target of its own
        for record in gecon:
            if controls.get(record["group"]) is None:
                controls.set(
                    record["group"],
                    GroupControl(
                        mode=GroupProducerControlMode.NONE, unit_system=deck_file.unit_system
                    ),
                )
        apply_group_economic_limits(
            group_controls=controls,
            gecon_records=gecon,
            unit_system=deck_file.unit_system,
            current_time=current_time,
        )
        # Limits a later `GECON` sets get their rows now
        for record in gecon:
            group_name = record["group"]
            control = controls[group_name]
            quantities = {
                limit.quantity
                for limit in load_group_economic_limits_from_record(
                    record, unit_system=deck_file.unit_system
                )
            }
            reserved = {*control.reserved_limits, *((LimitKind.ECONOMIC, q) for q in quantities)}
            controls.set(
                group_name,
                attrs.evolve(control, reserved_limits=tuple(sorted(reserved, key=str))),
            )
    return controls


FIELD_SUMMARY_VECTORS: dict[str, type[ws.FieldRate]] = {
    "FOPR": ws.FieldOilProductionRate,
    "FWPR": ws.FieldWaterProductionRate,
    "FGPR": ws.FieldGasProductionRate,
    "FLPR": ws.FieldLiquidProductionRate,
    "FWIR": ws.FieldWaterInjectionRate,
    "FGIR": ws.FieldGasInjectionRate,
    "FOIR": ws.FieldOilInjectionRate,
    "FWCT": ws.FieldWaterCut,
    "FGOR": ws.FieldGasOilRatio,
    "FOPT": ws.FieldOilProductionTotal,
    "FWPT": ws.FieldWaterProductionTotal,
    "FGPT": ws.FieldGasProductionTotal,
    "FWIT": ws.FieldWaterInjectionTotal,
    "FGIT": ws.FieldGasInjectionTotal,
    "FOIT": ws.FieldOilInjectionTotal,
}
"""Deck mnemonic to the `bores.wells.summary` class it requests. Field-wide, no object list."""

WELL_SUMMARY_VECTORS: dict[str, type[ws.WellVector]] = {
    "WOPR": ws.WellOilProductionRate,
    "WWPR": ws.WellWaterProductionRate,
    "WGPR": ws.WellGasProductionRate,
    "WLPR": ws.WellLiquidProductionRate,
    "WWIR": ws.WellWaterInjectionRate,
    "WGIR": ws.WellGasInjectionRate,
    "WOIR": ws.WellOilInjectionRate,
    "WWCT": ws.WellWaterCut,
    "WGOR": ws.WellGasOilRatio,
    "WBHP": ws.WellBottomHolePressure,
    "WTHP": ws.WellTubingHeadPressure,
    "WOPT": ws.WellOilProductionTotal,
    "WWPT": ws.WellWaterProductionTotal,
    "WGPT": ws.WellGasProductionTotal,
    "WWIT": ws.WellWaterInjectionTotal,
    "WGIT": ws.WellGasInjectionTotal,
    "WOIT": ws.WellOilInjectionTotal,
}
"""Deck mnemonic to the `bores.wells.summary` class it requests. One instance per named well."""


def load_summary_quantities(deck_file: DeckFile) -> list[Summary["CompiledBlackOilModel"]]:
    """
    Loads every well and field summary vector the deck's `SUMMARY` section requests.

    A field vector (`FOPR`, `FWCT`, ...) takes no object list. A well vector (`WOPR`, `WBHP`, ...)
    requests one vector per listed well, or one per well the deck's `WELSPECS` mentions when it
    lists none. A listed well that `WELSPECS` does not define is warned about and not recorded, so a
    deck with no wells loads and runs.

    :param deck_file: The deck to read the `SUMMARY` section from.
    :returns: The requested vectors, field vectors first. Empty if the deck requests none.
    """
    well_names = [record["well"] for record in deck_file.get_shared("WELSPECS") or []]

    quantities: list[Summary[CompiledBlackOilModel]] = []
    undefined: dict[str, list[str]] = {}
    for mnemonic, field_summary_cls in FIELD_SUMMARY_VECTORS.items():
        if deck_file.has(mnemonic):
            quantities.append(field_summary_cls())

    for mnemonic, well_summary_cls in WELL_SUMMARY_VECTORS.items():
        requested = deck_file.get(mnemonic)
        if requested is None:
            continue

        for name in requested or well_names:
            if name in well_names:
                quantities.append(well_summary_cls(well_name=name))
            else:
                undefined.setdefault(name, []).append(mnemonic)

    if undefined:
        listed = "; ".join(f"{name}: {', '.join(found)}" for name, found in undefined.items())
        warnings.warn(
            "The summary asks for wells the deck does not define with `WELSPECS`, so these vectors "
            f"are not recorded ({listed}).",
            stacklevel=2,
        )
    return quantities


def load_summary_schedule(
    deck_file: DeckFile,
    *,
    compiled_at: Number = 0.0,
    unit_system: UnitSystem | None = None,
) -> Schedule["CompiledBlackOilModel"]:
    """
    Loads a schedule that records only the well and field rate summary vectors the deck requests.

    :param deck_file: The deck to read the `SUMMARY` section from.
    :param compiled_at: The point on the schedule clock the model was compiled at, in the deck's
        time unit. Only report times strictly after this are recorded.
    :param unit_system: The unit system the schedule's times are expressed in. Defaults to the
        deck's own.
    :returns: A `Schedule` with one item per qualifying report time. Empty if the deck requests
        none of these vectors.
    """
    return build_summary_schedule(
        load_summary_quantities(deck_file),
        deck_file=deck_file,
        compiled_at=compiled_at,
        unit_system=unit_system,
    )


def load_report_times(deck_file: DeckFile) -> TimeTargets:
    """
    Returns every report time a deck asks for, as times a time stepper must land on, so the run reports
    where the deck's `TSTEP` entries and `DATES` say it should. Combine with
    `Schedule.time_targets` for the full set a `Timer` needs.

    :param deck_file: The deck to read `TSTEP` and `DATES` from.
    :returns: The deck's report times in the deck's own time unit. The last of them is where
        the deck's schedule ends, which is the natural `simulation_time` of the run.
    """
    return TimeTargets(times=deck_file.report_times)


WLIFT_TRIGGER_QUANTITIES: dict[str, RateQuantity] = {
    "OIL": RateQuantity.OIL,
    "GAS": RateQuantity.GAS,
    "WATER": RateQuantity.WATER,
    "LIQ": RateQuantity.LIQUID,
}
"""Deck `WLIFT` trigger phase to the rate quantity its rate trigger watches."""


def get_item_start_time(item: ScheduleItem["CompiledBlackOilModel"]) -> Number:
    """
    Returns the elapsed time a schedule item first becomes live.

    :param item: A schedule item whose event is a `TimeEvent`, an interval event, or a
        `TimeWindowEvent` combined with a condition by `AllOf`.
    :returns: The event's time, or the start of its time window.
    """
    event = item.event
    if isinstance(event, AllOf):
        event = next(inner for inner in event.events if isinstance(inner, TimeWindowEvent))
    if isinstance(event, TimeWindowEvent):
        return event.start
    return event.at  # type: ignore[attr-defined]


def get_injected_phase_at(
    wconinje_records: typing.Iterable[typing.Mapping[str, typing.Any]],
    *,
    well: str,
    time: Number,
) -> FluidPhase | None:
    """
    Returns the phase a well was injecting at a point in the schedule.

    :param wconinje_records: Every `WCONINJE` record of the deck.
    :param well: The well's name.
    :param time: The point on the schedule clock, in the deck's time unit.
    :returns: The injected phase of the latest `WCONINJE` record for `well` at or before `time`, or
        `None` if there is none.
    """
    phase = None
    latest = -float("inf")
    for record in wconinje_records:
        record_time = record.get("schedule_time", 0.0)
        if record["well"] == well and latest <= record_time <= time:
            latest = record_time
            phase = FluidPhase(str(record["injector_type"]).lower())
    return phase


def load_well_schedule(
    deck_file: DeckFile,
    *,
    compiled_at: Number = 0.0,
    unit_system: UnitSystem | None = None,
) -> Schedule["CompiledBlackOilModel"]:
    """
    Builds a `Schedule[CompiledBlackOilModel]` from every well-editing
    keyword in a deck's schedule section, for events strictly after
    `compiled_at`.

    Covers every well ever mentioned anywhere in the deck, not just ones
    active at `compiled_at`. `load_wells`/`compile_well_system` already
    compiles the whole roster up front, tagging a well or completion not
    yet due as `PENDING` rather than leaving it out (see
    `compile_well_system`'s own docstring). A `WELSPECS` after
    `compiled_at` becomes an `ActivateWells` action, and a `COMPDAT` after
    `compiled_at` becomes an `ActivateCompletions` action. Both act on rows
    that already exist, and allocate no new ones. When the `COMPDAT` re-enters a
    connection the well already has, the action takes that connection's earlier
    version out of effect and puts the new one in. Nothing here reloads or
    recompiles anything.

    Every `WECON` record with `schedule_time <= compiled_at` is assumed
    already baked into the model's economic limits at compile time (see
    `apply_economic_limits`), and is skipped. A `WECON` reissue after
    `compiled_at` becomes one `SetLimits` action per quantity the record
    defines (a single record can set several at once, a max water cut
    and a max GOR together, say). `GECON` (a group's own economic
    limits) works the same way, one `SetGroupLimit` action per quantity,
    already-compiled rows only.

    A `WCONPROD`/`WCONINJE` reissue sets the well's control mode and
    targets. When its own `bhp`/`thp` item is given and the mode isn't
    that item, it also patches the well's implicit `BHPLimit`/`THPLimit`
    via an additional `SetLimits` action.

    Every `SetLimits`/`SetGroupLimit` action here can only patch a limit
    row that exists from the start of the run, since the limits table cannot grow once the run
    has started. `load_reserved_limits` gives a well a row for every rate, `BHP`, `THP` and
    economic limit any of its records names, empty until its record is due. A `WCONPROD`,
    `WCONHIST` or `WCONINJE` reissue first clears the well's `BHP`, `THP` and rate limits
    (`ClearLimits`), and a `WECON` clears its economic ones, so a limit the new record leaves out
    does not survive from an older one. A group's limit rows are not reserved.

    A `WLIFT` item with trigger conditions holds across checks, so it runs once by default.
    Advance the returned schedule with a `Firings` to count that.

    The status item of a `WCONPROD`/`WCONINJE` record, and a `WELOPEN` record that names no
    connection, set the well's own open or shut flag (`UpdateWellStatuses`). A `WELOPEN` that names
    connections sets only those connections' status. A `WCONPROD`/`WCONINJE` status of `OPEN`,
    which is also what an omitted status means, opens the well again if it was shut.

    Items that fall at the same time run in a fixed order, by the keyword they came from:
    `WELSPECS`, `WPIMULT`, `WLIFT`, `WCONPROD`, `WCONHIST`, `WCONINJE`, `WELTARG`, `WTMULT`, `WECON`, `GECON`,
    `COMPDAT` and `WELOPEN` together, `WELPI`. Records of the same keyword at the same
    time run in deck order, and so do those of `COMPDAT` and `WELOPEN` among each other. A `WELTARG` therefore fine-tunes the control a `WCONPROD` or
    `WCONINJE` at the same time sets, which is also how `load_controls_from_records` replays
    them. A `WELOPEN` comes after the `WCONPROD`/`WCONINJE` status, so it has the last word on
    whether a well is open. It acts on the connections a `COMPDAT` written above it brings into
    effect, and a `COMPDAT` written below it opens new connections after it. Apart from these two,
    the order is not the order different keywords appear in the deck.

    The schedule holds well changes only. Summary vectors are loaded separately, see
    `load_summary_quantities`.

    :param deck_file: The deck to read schedule keywords from.
    :param compiled_at: The point on the schedule clock the model this
        schedule will run against was compiled at, in the deck's time
        unit. Only events strictly after this become actions.
    :param unit_system: The unit system the schedule will run against. Every event time and every
        rate, pressure and ratio the actions carry is expressed in it. Defaults to the deck's own.
    :returns: A `Schedule[CompiledBlackOilModel]`, one rule per
        qualifying record, sorted by `schedule_time`.
    """
    deck_unit_system = deck_file.unit_system
    target_unit_system = unit_system if unit_system is not None else deck_unit_system
    factors = get_conversion_factors(deck_unit_system, target_unit_system)
    time_factor = factors["time"]
    items: list[ScheduleItem[CompiledBlackOilModel]] = []
    # A long schedule has tens of thousands of items, so the constant is read once for all of them
    make_item = functools.partial(ScheduleItem, interval_tolerance=c.SCHEDULE_INTERVAL_TOLERANCE)
    empty: list[dict[str, typing.Any]] = []

    def is_due(record: typing.Mapping[str, typing.Any]) -> bool:
        return record.get("schedule_time", 0.0) > compiled_at

    for keyword, is_injection in (("GCONPROD", False), ("GCONINJE", True)):
        for record in deck_file.get_shared(keyword) or empty:
            if not is_due(record):
                continue
            schedule_time = record["schedule_time"]
            items.append(
                make_item(
                    event=TimeEvent(at=schedule_time * time_factor),
                    action=SetGroupControl(
                        group_name=record["group"],
                        control=load_group_control_from_record(
                            record, is_injection=is_injection, unit_system=deck_unit_system
                        ).convert(target_unit_system),
                    ),
                    name=f"{keyword.lower()}:{record['group']}@{schedule_time}",
                )
            )

    for record in deck_file.get_shared("WGRUPCON") or empty:
        if not is_due(record) or record.get("guide_rate") is None:
            continue
        schedule_time = record["schedule_time"]
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetGuideRates(
                    well_names=(record["well"],), guide_rates=record["guide_rate"]
                ),
                name=f"wgrupcon:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WELSPECS") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        action = ActivateWells(well_names=(record["well"],))
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"welspecs:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WPIMULT") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        wpimult_layers = connection_layers(record, keyword="WPIMULT")
        action = MultiplyConnectionFactors(
            well_names=(record["well"],),
            multiplier=record["multiplier"],
            i=record.get("i", 0),
            j=record.get("j", 0),
            k1=wpimult_layers[0],
            k2=wpimult_layers[1],
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"wpimult:{record['well']}@{schedule_time}",
            )
        )

    # When each well's lift settings change, for the window a trigger stays live in. Built on first
    # use, since most decks have no trigger.
    lift_changes: dict[str, list[Number]] | None = None

    for record in deck_file.get_shared("WLIFT") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        well_name = record["well"]
        unsupported = [
            name
            for name, value in (
                ("`alq_shift`", record["alq_shift"]),
                ("`thp_shift`", record["thp_shift"]),
            )
            if not np.isclose(value, 1.0e20)
        ]
        if unsupported:
            raise NotSupportedError(
                f"`WLIFT` for well {well_name!r} uses {', '.join(unsupported)}, which is not "
                "supported yet."
            )

        actions: list[Action] = [
            SetWellLift(
                well_name=well_name,
                vfp_table=record["new_vfp_table"] or None,
                artificial_lift_quantity=record["new_alq"] or None,
                efficiency_factor=record["new_efficiency_factor"] or None,
            )
        ]
        if not np.isclose(record["new_thp_limit"], 0.0):
            actions.append(
                SetLimits(
                    well_names=(well_name,),
                    kinds=(LimitKind.THP,),
                    min_values=record["new_thp_limit"] * factors["pressure"],
                )
            )
        action = actions[0] if len(actions) == 1 else RunSequence(actions=actions)

        triggers: list[Event] = []
        if not np.isclose(record["trigger_limit"], 0.0):
            triggers.append(
                RateThreshold(
                    well_name=well_name,
                    quantity=WLIFT_TRIGGER_QUANTITIES[record["trigger_phase"]],
                    surface=True,
                    op=ComparisonOperator.LT,
                    threshold=record["trigger_limit"]
                    * (
                        factors["gas_surface_rate"]
                        if WLIFT_TRIGGER_QUANTITIES[record["trigger_phase"]] is RateQuantity.GAS
                        else factors["liquid_surface_rate"]
                    ),
                )
            )
        if not np.isclose(record["water_cut_limit"], 0.0):
            triggers.append(
                WaterCutThreshold(
                    well_name=well_name,
                    op=ComparisonOperator.GT,
                    threshold=record["water_cut_limit"],
                )
            )
        if not np.isclose(record["gas_oil_ratio_limit"], 0.0):
            triggers.append(
                GasOilRatioThreshold(
                    well_name=well_name,
                    op=ComparisonOperator.GT,
                    threshold=record["gas_oil_ratio_limit"] * factors["gas_oil_ratio"],
                )
            )

        event: Event
        if not triggers:
            event = TimeEvent(at=schedule_time * time_factor)
        else:
            # A trigger is live from this record until the deck next changes to the well's lift
            # settings (a later `WLIFT` or `WCONPROD` for it). The new settings persist in the
            # compiled arrays once applied, and re-applying them while the trigger holds is
            # idempotent, so no one-shot state is needed.
            if lift_changes is None:
                lift_changes = {}
                for keyword in ("WLIFT", "WCONPROD", "WCONHIST"):
                    for other in deck_file.get_shared(keyword) or empty:
                        lift_changes.setdefault(other["well"], []).append(other["schedule_time"])
                for times in lift_changes.values():
                    times.sort()
            changes = lift_changes.get(well_name, [])
            later = bisect.bisect_right(changes, schedule_time)
            event = AllOf(
                events=(
                    TimeWindowEvent(
                        start=schedule_time * time_factor,
                        end=changes[later] * time_factor if later < len(changes) else None,
                    ),
                    triggers[0] if len(triggers) == 1 else AnyOf(events=triggers),
                )
            )
        items.append(
            make_item(
                event=event,
                action=action,
                name=f"wlift:{well_name}@{schedule_time}",
            )
        )

    producer_records = [
        ("wconprod", load_producer_control_from_record, record)
        for record in deck_file.get_shared("WCONPROD") or empty
    ]
    producer_records.extend(
        ("wconhist", load_history_producer_control_from_record, record)
        for record in deck_file.get_shared("WCONHIST") or empty
    )
    # A well that takes an injection control anywhere in the deck is an injector for its whole life
    # (see `load_wells_from_records`). A deck often gives such a well a placeholder producer record
    # (a zero rate `WCONHIST`) when it defines it, which cannot apply to an injector.
    injector_names = {record["well"] for record in get_injector_records(deck_file)}
    for prefix, load_control, record in producer_records:
        if not is_due(record):
            continue
        if record["well"] in injector_names:
            continue
        schedule_time = record["schedule_time"]
        if prefix == "wconprod" and is_status_only_producer_record(record):
            items.append(
                make_item(
                    event=TimeEvent(at=schedule_time * time_factor),
                    action=UpdateWellStatuses(
                        well_names=(record["well"],),
                        status=WELL_STATUS_MAP[str(record["status"]).upper()],
                    ),
                    name=f"{prefix}-status:{record['well']}@{schedule_time}",
                )
            )
            continue
        control = load_control(record, unit_system=deck_unit_system).convert(target_unit_system)
        action = SetWellControls(
            well_names=(record["well"],),
            mode=control.mode,
            target_rate=control.target_rate,
            target_bhp=control.target_bhp,
            target_thp=control.target_thp,
            observed_rates=get_observed_rates(control),
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"{prefix}:{record['well']}@{schedule_time}",
            )
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetWellLift(
                    well_name=record["well"],
                    vfp_table=control.vfp_table or 0,
                    artificial_lift_quantity=control.artificial_lift_quantity,
                ),
                name=f"{prefix}-lift:{record['well']}@{schedule_time}",
            )
        )
        # A record states the well's control again, so limits it leaves out do not survive
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=ClearLimits(
                    well_names=(record["well"],),
                    kinds=(LimitKind.BHP, LimitKind.THP, LimitKind.RATE),
                ),
                name=f"{prefix}-clearlimits:{record['well']}@{schedule_time}",
            )
        )
        for limit in control.limits:
            if isinstance(limit, BHPLimit):
                kind = LimitKind.BHP
                limit_action = SetLimits(
                    well_names=(record["well"],),
                    kinds=(kind,),
                    min_values=limit.min_value,
                    max_values=limit.max_value,
                )
            elif isinstance(limit, THPLimit):
                kind = LimitKind.THP
                limit_action = SetLimits(
                    well_names=(record["well"],),
                    kinds=(kind,),
                    min_values=limit.min_value,
                    max_values=limit.max_value,
                )
            elif isinstance(limit, RateLimit):
                kind = LimitKind.RATE
                limit_action = SetLimits(
                    well_names=(record["well"],),
                    kinds=(kind,),
                    quantities=limit.quantity,
                    max_values=limit.max_value,
                )
            else:
                continue
            items.append(
                make_item(
                    event=TimeEvent(at=schedule_time * time_factor),
                    action=limit_action,
                    name=(
                        f"{prefix}-{kind.name.lower()}limit"
                        f"{'-' + limit.quantity.value if isinstance(limit, RateLimit) else ''}"
                        f":{record['well']}@{schedule_time}"
                    ),
                )
            )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=UpdateWellStatuses(
                    well_names=(record["well"],),
                    status=WELL_STATUS_MAP[str(record.get("status") or "OPEN").upper()],
                ),
                name=f"{prefix}-status:{record['well']}@{schedule_time}",
            )
        )

    for record in get_injector_records(deck_file) or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        control = load_injector_control_from_record(record, unit_system=deck_unit_system).convert(
            target_unit_system
        )
        action = SetWellControls(
            well_names=(record["well"],),
            mode=control.mode,
            target_rate=control.target_rate,
            target_bhp=control.target_bhp,
            target_thp=control.target_thp,
            injected_phase=control.injected_phase,
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"wconinje:{record['well']}@{schedule_time}",
            )
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetWellLift(well_name=record["well"], vfp_table=control.vfp_table or 0),
                name=f"wconinje-lift:{record['well']}@{schedule_time}",
            )
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=ClearLimits(
                    well_names=(record["well"],), kinds=(LimitKind.BHP, LimitKind.THP)
                ),
                name=f"wconinje-clearlimits:{record['well']}@{schedule_time}",
            )
        )
        for limit in control.limits:
            if isinstance(limit, BHPLimit):
                kind = LimitKind.BHP
            elif isinstance(limit, THPLimit):
                kind = LimitKind.THP
            else:
                continue
            limit_action = SetLimits(
                well_names=(record["well"],),
                kinds=(kind,),
                min_values=limit.min_value,
                max_values=limit.max_value,
            )
            items.append(
                make_item(
                    event=TimeEvent(at=schedule_time * time_factor),
                    action=limit_action,
                    name=f"wconinje-{kind.name.lower()}limit:{record['well']}@{schedule_time}",
                )
            )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=UpdateWellStatuses(
                    well_names=(record["well"],),
                    status=WELL_STATUS_MAP[str(record.get("status") or "OPEN").upper()],
                ),
                name=f"wconinje-status:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WELTARG") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        value = record.get("value")
        if value is not None and (
            record["control_mode"] == "GRAT"
            or (
                record["control_mode"] == "RATE"
                and get_injected_phase_at(
                    get_injector_records(deck_file) or empty,
                    well=record["well"],
                    time=schedule_time,
                )
                is FluidPhase.GAS
            )
        ):
            value = from_deck_gas_rate(value, deck_unit_system)
        elif record["control_mode"] == "RESV":
            value = from_deck_reservoir_rate(value, deck_unit_system)
        action = SetWellTargets(
            well_names=(record["well"],),
            control_mode=WellTargetMode(record["control_mode"]),
            value=value,
            unit_system=deck_unit_system,
        )
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"weltarg:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WTMULT") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        if record["quantity"] == "LIFT":
            warnings.warn(
                f"`WTMULT` for well {record['well']!r} multiplies the lift quantity, which is not "
                "applied.",
                stacklevel=2,
            )
            continue

        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=MultiplyWellTargets(
                    well_name=record["well"],
                    control_mode=WellTargetMode(record["quantity"]),
                    factor=record["factor"],
                ),
                name=f"wtmult:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WECON") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        # A `WECON` states all of the well's economic limits again, and one with none withdraws them
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=ClearLimits(well_names=(record["well"],), kinds=(LimitKind.ECONOMIC,)),
                name=f"wecon-clear:{record['well']}@{schedule_time}",
            )
        )
        for limit in (
            limit.convert(target_unit_system)
            for limit in load_economic_limits_from_record(record, unit_system=deck_unit_system)
        ):
            action = SetLimits(
                well_names=(record["well"],),
                kinds=(LimitKind.ECONOMIC,),
                quantities=limit.quantity,
                min_values=limit.min_value,
                max_values=limit.max_value,
                workover_actions=limit.workover_action,
                end_runs=limit.end_run,
            )
            items.append(
                make_item(
                    event=TimeEvent(at=schedule_time * time_factor),
                    action=action,
                    name=f"wecon:{record['well']}:{limit.quantity}@{schedule_time}",
                )
            )

    for record in deck_file.get_shared("GECON") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        for limit in (
            limit.convert(target_unit_system)
            for limit in load_group_economic_limits_from_record(
                record, unit_system=deck_unit_system
            )
        ):
            action = SetGroupLimit(
                group_name=record["group"],
                quantity=limit.quantity,
                min_value=limit.min_value,
                max_value=limit.max_value,
                workover_action=limit.workover_action,
                end_run=limit.end_run,
            )
            items.append(
                make_item(
                    event=TimeEvent(at=schedule_time * time_factor),
                    action=action,
                    name=f"gecon:{record['group']}:{limit.quantity}@{schedule_time}",
                )
            )

    # `COMPDAT` and `WELOPEN` of one date act in the order the deck writes them: a `WELOPEN` shuts
    # the connections there are, and a `COMPDAT` after it opens new ones
    connection_items: list[tuple[Integer, ScheduleItem]] = []
    for record in get_compdat_records(deck_file) or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        action = ActivateCompletions(
            well_names=(record["well"],),
            i=record["i"],
            j=record["j"],
            k1=record["k1"],
            k2=record["k2"],
        )
        connection_items.append((
            record["deck_position"],
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"compdat:{record['well']}@{schedule_time}",
            ),
        ))

    for record in deck_file.get_shared("WELOPEN") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        welopen_layers = connection_layers(record, keyword="WELOPEN")
        # A whole well can be stopped, which a connection cannot
        whole_well = is_whole_well_record(record, keyword="WELOPEN")
        statuses = WELL_STATUS_MAP if whole_well else WELOPEN_STATUS_MAP
        action = UpdateWellStatuses(
            well_names=(record["well"],),
            status=statuses[record["status"]],
            i=record.get("i") or 0,
            j=record.get("j") or 0,
            k1=welopen_layers[0],
            k2=welopen_layers[1],
            connections_only=not whole_well,
        )
        connection_items.append((
            record["deck_position"],
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=action,
                name=f"welopen:{record['well']}@{schedule_time}",
            ),
        ))

    items.extend(item for _, item in sorted(connection_items, key=operator.itemgetter(0)))

    for record in deck_file.get_shared("CSKIN") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        cskin_layers = connection_layers(record, keyword="CSKIN")
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetConnectionSkins(
                    well_name=record["well"],
                    skin=record["skin"],
                    i=record["i"],
                    j=record["j"],
                    k1=cskin_layers[0],
                    k2=cskin_layers[1],
                ),
                name=f"cskin:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WECONINJ") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        # A `WECONINJ` states the injector's economic limit again, and one with none withdraws it
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=ClearLimits(well_names=(record["well"],), kinds=(LimitKind.ECONOMIC,)),
                name=f"weconinj-clear:{record['well']}@{schedule_time}",
            )
        )
        injection_limit = load_injection_economic_limit_from_record(
            record,
            phase=get_injected_phase_at(
                get_injector_records(deck_file) or empty,
                well=record["well"],
                time=schedule_time,
            ),
            unit_system=deck_unit_system,
        )
        if injection_limit is None:
            continue

        injection_limit = injection_limit.convert(target_unit_system)
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetLimits(
                    well_names=(record["well"],),
                    kinds=(LimitKind.ECONOMIC,),
                    quantities=injection_limit.quantity,
                    min_values=injection_limit.min_value,
                    max_values=injection_limit.max_value,
                    workover_actions=injection_limit.workover_action,
                    end_runs=injection_limit.end_run,
                ),
                name=f"weconinj:{record['well']}@{schedule_time}",
            )
        )

    drawdown_phases = {
        record["well"]: str(record["phase"])
        for record in deck_file.get_shared("WELSPECS") or empty
    }
    for record in deck_file.get_shared("WELDRAW") or empty:
        if not is_due(record):
            continue
        schedule_time = record["schedule_time"]
        # A `WELDRAW` states the producer's drawdown limit again, and one with none withdraws it
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=ClearLimits(well_names=(record["well"],), kinds=(LimitKind.DRAWDOWN,)),
                name=f"weldraw-clear:{record['well']}@{schedule_time}",
            )
        )
        drawdown_limit = load_drawdown_limit_from_record(
            record,
            preferred_phase=drawdown_phases.get(record["well"], "OIL"),
            unit_system=deck_unit_system,
        )
        if drawdown_limit is None:
            continue

        drawdown_limit = drawdown_limit.convert(target_unit_system)
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetLimits(
                    well_names=(record["well"],),
                    kinds=(LimitKind.DRAWDOWN,),
                    quantities=drawdown_limit.quantity,
                    max_values=drawdown_limit.max_value,
                ),
                name=f"weldraw:{record['well']}@{schedule_time}",
            )
        )

    def is_applied_by_schedule(record: typing.Mapping[str, typing.Any]) -> bool:
        """
        Whether a record of a keyword that is not built into the model is applied by an item. One at
        the start of the run is, when the schedule first advances.
        """
        schedule_time = record.get("schedule_time", 0.0)
        return not (
            schedule_time < compiled_at or (schedule_time == compiled_at and compiled_at > 0.0)
        )

    for record in deck_file.get_shared("WINJMULT") or empty:
        if not is_applied_by_schedule(record):
            continue
        schedule_time = record["schedule_time"]
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetInjectivityMultipliers(
                    well_name=record["well"],
                    fracture_pressure=record["fracture_pressure"] * factors["pressure"],
                    gradient=record["multiplier_gradient"] / factors["pressure"],
                    mode=FRACTURE_MODES[str(record.get("mode") or "WREV").upper()],
                    i=record.get("i", 0),
                    j=record.get("j", 0),
                    k=record.get("k", 0),
                ),
                name=f"winjmult:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("WDFACCOR") or empty:
        if not is_applied_by_schedule(record):
            continue
        schedule_time = record["schedule_time"]
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetDFactorCorrelations(
                    well_name=record["well"], a=record["a"], b=record["b"], c=record.get("c", 0.0)
                ),
                name=f"wdfaccor:{record['well']}@{schedule_time}",
            )
        )

    for record in deck_file.get_shared("CECON") or empty:
        if not is_applied_by_schedule(record):
            continue
        schedule_time = record["schedule_time"]
        cecon_layers = connection_layers(record, keyword="CECON")
        gas_oil_ratio = from_deck_gas_rate(record.get("max_gor"), deck_unit_system)
        water_gas_ratio = record.get("max_wgr")
        if water_gas_ratio is not None and deck_unit_system is UnitSystem.FIELD:
            water_gas_ratio /= c.MSCF_TO_SCF
        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetConnectionLimits(
                    well_name=record["well"],
                    maximum_water_cut=record.get("max_water_cut"),
                    maximum_gas_oil_ratio=(
                        None if gas_oil_ratio is None else gas_oil_ratio * factors["gas_oil_ratio"]
                    ),
                    maximum_water_gas_ratio=(
                        None
                        if water_gas_ratio is None
                        else water_gas_ratio * factors["oil_gas_ratio"]
                    ),
                    workover_action=WorkoverAction(
                        str(record.get("workover_action") or "NONE").lower()
                    ),
                    i=record.get("i", 0),
                    j=record.get("j", 0),
                    k1=cecon_layers[0],
                    k2=cecon_layers[1],
                ),
                name=f"cecon:{record['well']}@{schedule_time}",
            )
        )

    # A `WELPI` measures the index from the state, so it cannot be built into the model, and one at
    # the start of the run is applied when the schedule first advances. It comes last among the
    # items of its date, so the index is of the wells as the date's other keywords leave them.
    welspecs_phases = {
        record["well"]: str(record["phase"])
        for record in deck_file.get_shared("WELSPECS") or empty
    }
    injector_names = {record["well"] for record in get_injector_records(deck_file)}
    for record in deck_file.get_shared("WELPI") or empty:
        schedule_time = record["schedule_time"]
        if schedule_time < compiled_at or (schedule_time == compiled_at and compiled_at > 0.0):
            continue

        well_name = record["well"]
        phase: FluidPhase | None = None
        if well_name in injector_names:
            phase = get_injected_phase_at(
                get_injector_records(deck_file) or empty, well=well_name, time=schedule_time
            )
        if phase is not None:
            phases = (phase,)
            surface_rate_factor = (
                factors["gas_surface_rate"]
                if phase is FluidPhase.GAS
                else factors["liquid_surface_rate"]
            )
        else:
            preferred = welspecs_phases.get(well_name, "OIL")
            phases = {
                "OIL": (FluidPhase.OIL,),
                "WATER": (FluidPhase.WATER,),
                "GAS": (FluidPhase.GAS,),
                "LIQ": (FluidPhase.OIL, FluidPhase.WATER),
            }[preferred]
            surface_rate_factor = (
                factors["gas_surface_rate"]
                if preferred == "GAS"
                else factors["liquid_surface_rate"]
            )

        index = record["productivity_index"]
        if phases == (FluidPhase.GAS,):
            index = from_deck_gas_rate(index, deck_unit_system)

        items.append(
            make_item(
                event=TimeEvent(at=schedule_time * time_factor),
                action=SetProductivityIndex(
                    well_name=well_name,
                    productivity_index=index * surface_rate_factor / factors["pressure"],  # type: ignore[operator]
                    phases=phases,
                ),
                name=f"welpi:{well_name}@{schedule_time}",
            )
        )

    items.sort(key=get_item_start_time)
    return Schedule(items=tuple(items))


def load_well_solve_options(deck_file: DeckFile) -> WellSolveOptions:
    """
    Builds the numerical settings for resolving well controls from a deck.

    - `unit_system` is the deck's.
    - `connection_pressure_mode` is `HYDROSTATIC` when the deck defines wells. Wells read from a
      deck have no wellbore model (a deck describes tubing performance with VFP tables, which
      relate BHP to THP at one depth only), so `HYDRAULIC` would fail as soon as a control is
      resolved. A deck with no wells keeps the default.
    - `maximum_well_iterations` and `maximum_well_pressure_iterations` follow `TUNING`'s `MXWSIT` and
      `MXWPIT`, but only upwards. The defaults (8 and 8) count iterations of a different
      well solver, and taking them literally would cut these searches short of converging, so a
      deck can ask for more iterations than the defaults and never fewer.

    :param deck_file: The deck to read.
    :returns: The well control spec.
    """
    defaults = WellSolveOptions(unit_system=deck_file.unit_system)
    options: dict[str, typing.Any] = {}
    if deck_defines_wells(deck_file):
        options["connection_pressure_mode"] = DECK_CONNECTION_PRESSURE_MODE

    options.update(read_well_iteration_limits(get_tuning_at_start(deck_file)))
    return attrs.evolve(defaults, **options)


def read_well_iteration_limits(
    tuning: typing.Mapping[str, typing.Any] | None,
) -> dict[str, int]:
    """
    Reads the well solve iteration limits of one `TUNING`, where they raise the defaults of
    `WellSolveOptions` (see `load_well_solve_options`).

    :param tuning: One `TUNING` occurrence's groups, or `None` for none.
    :returns: `WellSolveOptions` settings by name.
    """
    defaults = WellSolveOptions()
    iteration = (tuning or {}).get("iteration", {})
    limits: dict[str, int] = {}
    for item, attribute in (
        ("maximum_well_solution_iterations", "maximum_well_iterations"),
        ("maximum_well_pressure_iterations", "maximum_well_pressure_iterations"),
    ):
        requested = iteration.get(item)
        if requested is not None and int(requested) > getattr(defaults, attribute):
            limits[attribute] = int(requested)
    return limits
