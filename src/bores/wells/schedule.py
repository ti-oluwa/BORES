"""Well-specific `Event`/`Action` implementations, built on `bores.schedule`."""

import enum
import logging
import typing

import attrs
import numpy as np

from bores.constants import c
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.schedule.actions import RunSequence
from bores.schedule.base import Action, ScheduleContext
from bores.schedule.changes import is_logging_changes, log_change, time_label
from bores.schedule.events import ThresholdEvent
from bores.types import (
    Boolean,
    FluidPhase,
    IntArray,
    Integer,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    UnitConversionFactors,
    UnitSystem,
)
from bores.units import get_conversion_factors
from bores.wells.base import CompletionStatus, WellStatus
from bores.wells.changes import (
    CONTROL_LABELS,
    log_connection_changes,
    log_control_changes,
    log_group_control_changes,
    log_group_limit_changes,
    log_limit_changes,
    log_status_changes,
    read_connection_column,
    read_controls,
    read_group_controls,
    read_group_limit,
    read_limits,
    read_statuses,
)
from bores.wells.controls import (
    EconomicQuantity,
    InjectorControlMode,
    ProducerControlMode,
    RateQuantity,
    WellTargetMode,
    WorkoverAction,
)
from bores.wells.groups import GroupControl, GroupInjectorControlMode
from bores.wells.hydraulics.tubing_fluids import get_stb_to_volume_factor
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.mappings import (
    INJECTOR_CONTROL_MODE_MAP,
    PRODUCER_CONTROL_MODE_MAP,
    WELTARG_TARGET_FIELD,
    get_injector_weltarg_mode,
    get_weltarg_limit,
)
from bores.wells.productivity import (
    CELL_CONDITIONS_KEY,
    ConditionsReader,
    compute_productivity_index,
)
from bores.wells.runtime.compile import (
    FLUID_PHASE_TAG,
    GROUP_INJECTOR_MODE_TAG,
    GROUP_PRODUCER_MODE_TAG,
    INJECTOR_KIND,
    UNSET_INT,
    CompiledGroupControls,
    CompiledGroupLimits,
    CompiledLimits,
    CompiledPerforations,
    CompiledWellControls,
    CompiledWellSystem,
    GroupKind,
    InjectivityModeTag,
    LimitKind,
    WorkoverActionTag,
    get_well_status_tag,
)
from bores.wells.runtime.workspace import WellsWorkspace

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel
    from bores.schedule.base import Schedule
    from bores.wells.model import WellSystem


__all__ = [
    "FRACTURE_MODES",
    "RATE_ARRAYS",
    "TARGET_SETTERS",
    "ActivateCompletions",
    "ActivateWells",
    "ApplicationMode",
    "ClearLimits",
    "GasOilRatioThreshold",
    "MultiplyConnectionFactors",
    "MultiplyWellTargets",
    "OpenWells",
    "RateThreshold",
    "SetConnectionLimits",
    "SetConnectionSkins",
    "SetDFactorCorrelations",
    "SetGroupControl",
    "SetGroupLimit",
    "SetGuideRates",
    "SetInjectivityMultipliers",
    "SetLimits",
    "SetProductivityIndex",
    "SetWellControls",
    "SetWellLift",
    "SetWellTargets",
    "ShutInWells",
    "UpdateWellStatuses",
    "WaterCutThreshold",
    "WellAction",
    "as_number_or_array",
    "broadcast_or_match",
    "check_thp_references",
    "check_vfp_references",
    "expand_values",
    "get_many_matching_connection_rows",
    "get_matching_connection_rows",
    "match_connection_target",
    "resolve_group",
    "resolve_well",
    "resolve_wells",
    "targets_inactive_cells",
]


logger = logging.getLogger(__name__)

COMPLETION_MEANINGS = {0: "SHUT", 1: "OPEN"}
"""What each value of the compiled connections' open status is called in the log."""

SCHEDULE_MEANINGS = {0: "PENDING", 1: "ACTIVE"}
"""What each value of the compiled connections' schedule status is called in the log."""


def resolve_well(
    *, model: "CompiledBlackOilModel", well_name: str
) -> tuple[Integer, CompiledWellSystem]:
    """
    Finds and returns a well's row and its compiled well system within a model.

    :param model: The model to look `well_name` up in.
    :param well_name: The well to find.
    :returns: `(well_row, model.wells)`.
    :raises ValidationError: If `model.wells` is `None`.
    """
    if model.wells is None:
        raise ValidationError(f"{model!r} has no compiled wells.")
    return typing.cast(Integer, model.wells.well_row(name=well_name)), model.wells


def resolve_group(
    *, model: "CompiledBlackOilModel", group_name: str
) -> tuple[Integer, CompiledWellSystem]:
    """
    Finds a group's row and its compiled well system within a model.

    :param model: The model to look `group_name` up in.
    :param group_name: The group to find.
    :returns: `(group_row, model.wells)`.
    :raises ValidationError: If `model.wells` is `None`, or it has no `group_controls`.
    """
    if model.wells is None:
        raise ValidationError(f"{model!r} has no compiled wells.")
    if model.wells.group_controls is None:
        raise ValidationError(f"{model!r}'s compiled wells have no group controls.")
    try:
        return model.wells.group_controls.names.index(group_name), model.wells
    except ValueError:
        raise ValidationError(f"No group named {group_name!r} in this compiled system.") from None


def resolve_wells(
    *, model: "CompiledBlackOilModel", well_names: typing.Sequence[str]
) -> tuple[IntArray[OneDimension], CompiledWellSystem]:
    """
    Finds and returns several wells' rows and the shared compiled well system within a model.

    :param model: The model to look `well_names` up in.
    :param well_names: The wells to find.
    :returns: `(well_rows, model.wells)`, `well_rows` in the same order as `well_names`.
    :raises ValidationError: If `model.wells` is `None`.
    """
    if model.wells is None:
        raise ValidationError(f"{model!r} has no compiled wells.")
    well_rows = np.asarray(model.wells.well_row(name=well_names), dtype=np.intp)
    return well_rows, model.wells  # type: ignore[return-value]


BulkValue = typing.TypeVar("BulkValue")
"""One bulk action field's own value type, e.g. `CompletionStatus` or `Number`."""


def broadcast_or_match(
    value: BulkValue | tuple[BulkValue, ...], *, count: Integer, field_name: str
) -> BulkValue | tuple[BulkValue, ...]:
    """
    Accepts a bulk action field: a single value to broadcast to every
    target, or a sequence already aligned one-to-one with the targets.

    :param value: The value as given to the action.
    :param count: How many targets this field must align with, if given as a sequence.
    :param field_name: The field's own name, for a validation message.
    :returns: `value` unchanged; a sequence is only length-checked, not converted.
    :raises ValidationError: If `value` is a sequence whose length isn't `count`.
    """
    if not isinstance(value, (list, tuple, np.ndarray)):
        return value
    if len(value) != count:
        raise ValidationError(
            f"{field_name!r} was given {len(value)} value(s) for {count} target(s). Give one "
            "value to broadcast to every target, or exactly one per target."
        )
    return value


def as_number_or_array(value: Number | typing.Sequence[Number]) -> NumberOrArray[OneDimension]:
    """
    Normalizes a scalar or per-target numeric value into the array-like
    form expected by bulk numeric setters.

    :param value: A single numeric value, or a sequence of numeric values
        that has already been validated against the target count.
    :returns: The original scalar if one was provided; otherwise, the
        values converted to a NumPy array.
    """
    if isinstance(value, (list, tuple)):
        return np.asarray(value)  # type: ignore[return-value]
    return typing.cast("NumberOrArray[OneDimension]", value)


def expand_values(
    values: typing.Sequence[BulkValue] | NumberArray[OneDimension],
    *,
    counts: typing.Sequence[Integer],
) -> list[BulkValue]:
    """
    Repeats each input value according to a matching count so the
    resulting list lines up with a concatenated target array.

    :param values: One value per item in the original grouping, such as
        a `tuple`/`list` returned by a broadcast-or-match helper or a
        direct `np.ndarray` supplied by a caller.
    :param counts: How many times each corresponding value should be
        repeated, in the same order as `values`.
    :returns: A flat list where each `values[i]` is repeated
        `counts[i]` times and concatenated in order.
    """
    expanded: list[BulkValue] = []
    for value, count in zip(values, counts, strict=True):
        expanded.extend([typing.cast(BulkValue, value)] * count)
    return expanded


def match_connection_target(
    *,
    i: Integer,
    j: Integer,
    k1: Integer,
    k2: Integer,
    connection_i: Integer | IntArray[OneDimension],
    connection_j: Integer | IntArray[OneDimension],
    connection_k1: Integer | IntArray[OneDimension],
    connection_k2: Integer | IntArray[OneDimension],
) -> typing.Any:
    """
    Tells which connections a deck-style `(i, j, k1, k2)` target selects.

    A `0` for `i` or `j` matches any column. `k1` and `k2` give an inclusive layer range that
    selects every connection whose own layers overlap it. Both `0` means any layer. All indices
    are 1-based, as in a deck.

    :param i: The target's I index, or `0` for any.
    :param j: The target's J index, or `0` for any.
    :param k1: The first layer of the target's range, or `0` for any layer.
    :param k2: The last layer of the target's range, or `0` for any layer.
    :param connection_i: Each connection's I index.
    :param connection_j: Each connection's J index.
    :param connection_k1: Each connection's first layer.
    :param connection_k2: Each connection's last layer.
    :returns: Whether each connection is selected, a single boolean for a single connection.
    :raises ValidationError: If the layer range is given only in part, or is reversed.
    """
    if (k1 == 0) != (k2 == 0) or (k1 and k1 > k2):
        raise ValidationError(
            f"The layer range k1={k1}, k2={k2} is invalid. Give both as 1-based layers with "
            "`k1 <= k2`, or both as `0` for every layer."
        )

    selected = np.ones(np.shape(connection_i), dtype=bool)
    if i:
        selected &= np.asarray(connection_i) == i
    if j:
        selected &= np.asarray(connection_j) == j
    if k1:
        selected &= (np.asarray(connection_k1) <= k2) & (np.asarray(connection_k2) >= k1)
    return selected[()]


def targets_inactive_cells(
    *, grid: Grid | None, i: Integer, j: Integer, k1: Integer, k2: Integer
) -> Boolean:
    """
    Checks whether a deck-style `(i, j, k1, k2)` target names only cells that are not active.

    A deck's connections in such cells are left out of its wells, so a record that names one has
    nothing to act on, which is not a mistake in the record.

    :param grid: The grid the target is in.
    :param i: 1-based I index, or `0` for any.
    :param j: 1-based J index, or `0` for any.
    :param k1: 1-based first layer of the range, or `0` for any layer.
    :param k2: 1-based last layer of the range, or `0` for any layer.
    :returns: `True` if the target is one column of the grid, or layers of it, with no active cell.
    """
    if grid is None or grid.dimensions is None:
        return False
    dims = grid.dimensions
    first, last = (k1, k2) if k1 else (1, dims.nz)
    if not (1 <= i <= dims.nx and 1 <= j <= dims.ny and 1 <= first <= last <= dims.nz):
        return False
    return not any(
        grid.is_cell_active(dims.flat_index(i - 1, j - 1, k - 1)) for k in range(first, last + 1)
    )


def get_matching_connection_rows(
    *,
    perforations: CompiledPerforations,
    well_row: Integer,
    i: Integer,
    j: Integer,
    k1: Integer,
    k2: Integer,
    grid: Grid | None = None,
    well_name: str | None = None,
    require_match: Boolean = True,
    active_only: Boolean = False,
) -> IntArray[OneDimension]:
    """
    Selects the connections of a well that a deck-style `(i, j, k1, k2)` target names.

    `(0, 0, 0, 0)` selects every connection. Otherwise a `0` for `i` or `j` matches any
    column, and `k1`/`k2` give an inclusive layer range, which must either both be given
    or both be `0` (any layer). Indices are 1-based, as in a deck.

    :param perforations: `CompiledPerforations` for the whole system.
    :param well_row: The well's row.
    :param i: 1-based I index, or `0` for any.
    :param j: 1-based J index, or `0` for any.
    :param k1: 1-based first layer of the range, or `0` for any layer.
    :param k2: 1-based last layer of the range, or `0` for any layer.
    :param grid: Required when `(i, j, k1, k2)` targets specific connections.
    :param well_name: The well's name, for an error message.
    :param require_match: Whether a target that selects no connection is an error.
    :param active_only: Whether to leave out connections not yet in effect, such as one that
        starts later or one a later `COMPDAT` has replaced.
    :returns: The selected connection rows.
    :raises ValidationError: If connections are targeted but `grid` wasn't given, the layer
        range is incomplete or reversed, or `require_match` is set and nothing is selected.
    """
    all_rows = perforations.connection_rows(well_row=well_row)
    rows = np.arange(all_rows.start, all_rows.stop)
    if active_only:
        rows = rows[perforations.schedule_statuses[rows] == get_well_status_tag(WellStatus.ACTIVE)]
    if i == 0 and j == 0 and k1 == 0 and k2 == 0:
        return typing.cast("IntArray[OneDimension]", rows)

    if grid is None or grid.dimensions is None:
        raise ValidationError("A grid with dimensions is required to target specific connections.")

    dims = grid.dimensions
    cells = perforations.get_cell_index(row=typing.cast("IntArray[OneDimension]", rows))
    layers = cells // (dims.nx * dims.ny) + 1
    mask = match_connection_target(
        i=i,
        j=j,
        k1=k1,
        k2=k2,
        connection_i=cells % dims.nx + 1,  # type: ignore[arg-type]
        connection_j=(cells // dims.nx) % dims.ny + 1,  # type: ignore[arg-type]
        connection_k1=layers,  # type: ignore[arg-type]
        connection_k2=layers,  # type: ignore[arg-type]
    )
    selected = typing.cast("IntArray[OneDimension]", rows[mask])
    if require_match and selected.size == 0:
        raise ValidationError(
            f"Well {well_name if well_name is not None else well_row!r} has no connection "
            f"at i={i}, j={j}, k1={k1}, k2={k2}."
        )
    return selected


def get_many_matching_connection_rows(
    *,
    perforations: CompiledPerforations,
    well_rows: IntArray[OneDimension],
    i: Integer,
    j: Integer,
    k1: Integer,
    k2: Integer,
    grid: Grid | None,
    well_names: typing.Sequence[str] | None = None,
    active_only: Boolean = False,
) -> tuple[IntArray[OneDimension], list[int]]:
    """
    Selects matching connections across several wells at once.

    A well with no connection at the target simply contributes none, but it is an
    error if no well at all has one, unless the target is a cell that is not active, in which no
    well can have one.

    :param perforations: `CompiledPerforations` for the whole system.
    :param well_rows: Every well's own row.
    :param i: 1-based I index, or `0` for any.
    :param j: 1-based J index, or `0` for any.
    :param k1: 1-based first layer of the range, or `0` for any layer.
    :param k2: 1-based last layer of the range, or `0` for any layer.
    :param grid: Required when `(i, j, k1, k2)` targets specific connections.
    :param well_names: The wells' names, for an error message.
    :param active_only: Whether to leave out connections not yet in effect.
    :returns: Every well's selected rows, concatenated in `well_rows`' order, and, in the
        same order, how many rows each well contributed (to later align a per-well value
        with the concatenated rows via `expand_values`).
    :raises ValidationError: If the target is invalid, or selects no connection on any well.
    """
    rows_per_well = [
        get_matching_connection_rows(
            perforations=perforations,
            well_row=well_row,
            i=i,
            j=j,
            k1=k1,
            k2=k2,
            grid=grid,
            require_match=False,
            active_only=active_only,
        )
        for well_row in well_rows
    ]
    counts = [len(rows) for rows in rows_per_well]
    if not rows_per_well:
        return np.empty(0, dtype=np.intp), counts  # type: ignore[return-value]
    if sum(counts) == 0 and not targets_inactive_cells(grid=grid, i=i, j=j, k1=k1, k2=k2):
        raise ValidationError(
            f"None of the wells {list(well_names) if well_names is not None else ''} has a "
            f"connection at i={i}, j={j}, k1={k1}, k2={k2}."
        )
    return np.concatenate(rows_per_well), counts  # type: ignore[return-value]


LIMIT_KINDS = {"bhp": LimitKind.BHP, "thp": LimitKind.THP, "rate": LimitKind.RATE}
"""The limit kind of each `get_weltarg_limit` kind."""

TARGET_SETTERS = {
    "target_rate": lambda controls, well_row, value: controls.set_target_rate(
        well_row=well_row, value=value
    ),
    "target_bhp": lambda controls, well_row, value: controls.set_target_bhp(
        well_row=well_row, value=value
    ),
    "target_thp": lambda controls, well_row, value: controls.set_target_thp(
        well_row=well_row, value=value
    ),
}
"""Maps a `WELTARG_TARGET_FIELD` entry to the `CompiledWellControls` setter it calls."""


def check_control_mode_kind(
    *,
    controls: CompiledWellControls,
    well_rows: typing.Sequence[Integer],
    well_names: typing.Sequence[str],
    modes: typing.Sequence[ProducerControlMode | InjectorControlMode],
) -> None:
    """
    Checks that every well's control mode is one its own kind (producer or injector) can use.

    :param controls: The compiled well controls.
    :param well_rows: Each well's row.
    :param well_names: Each well's name, for the error message.
    :param modes: Each well's new control mode.
    :raises ValidationError: If a mode does not suit its well's kind. Nothing has been written.
    """
    for well_row, well_name, mode in zip(well_rows, well_names, modes, strict=True):
        is_injector = controls.well_kinds[well_row] == INJECTOR_KIND
        expected = InjectorControlMode if is_injector else ProducerControlMode
        if not isinstance(mode, expected):
            raise ValidationError(
                f"Control mode {mode!r} doesn't apply to "
                f"{'an injector' if is_injector else 'a producer'} ({well_name!r})."
            )


class ApplicationMode(enum.Enum):
    """How `SetLimits`'s well-targeting field pairs with its limit-targeting field(s)."""

    ONE_TO_ONE = "one_to_one"
    """
    Each index across `well_names` and `kinds`/`quantities` names one
    distinct target; all three must be the same length.
    """

    ALL = "all"
    """
    Every entry in `kinds`/`quantities` applies to every well in
    `well_names`, a full cross product.
    """


class WellAction(Action["CompiledBlackOilModel"]):
    """
    The base of the actions that edit the compiled wells in place. A checkpoint carries the arrays
    they write, so a run restarted from one does not need them applied again.
    """

    __slots__ = ()

    carried_by_checkpoint: typing.ClassVar[bool] = True
    """What these actions change is in the arrays of a `RunCheckpoint`."""


@attrs.frozen(kw_only=True, slots=True)
class ActivateWells(WellAction):
    """
    Brings wells online, changing their schedule status from `PENDING` to `ACTIVE`. A deck
    `WELSPECS` record that starts after the run begins loads as one of these.

    Only the wells themselves are activated. Each well's connections come online
    separately, through `ActivateCompletions`.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to activate."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Sets every named well's own schedule status to `ACTIVE`, in one bulk write.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with every named well activated.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        before = (
            read_statuses(wells=wells, well_rows=well_rows, label="schedule status")
            if is_logging_changes()
            else None
        )
        wells.set_schedule_status(well_row=well_rows, status=WellStatus.ACTIVE)
        if before is not None:
            log_status_changes(
                wells=wells,
                well_rows=well_rows,
                names=self.well_names,
                label="schedule status",
                before=before,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class UpdateWellStatuses(WellAction):
    """
    Opens or shuts wells, or specific connections on them. A deck `WELOPEN` record loads as
    one of these, and so does the status item of a `WCONPROD` or `WCONINJE` record.

    With no connection targeted (`i`, `j`, `k1` and `k2` all `0` and `connections_only` not set),
    it sets each well's own
    open or shut flag, and leaves the status of its connections as it is. A shut well
    flows nothing, and when it is opened again its connections that were open flow again.

    With connections targeted, it sets only the status of those connections, and only those
    already in effect. The well's own flag is left as it is.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    status: CompletionStatus | tuple[CompletionStatus, ...]
    """
    The new open/shut status. A single value applies to every well;
    a sequence matching `well_names` sets each well to its own status.
    """

    i: Integer = 0
    """The connection's grid I index (1-based), or `0` to target every connection on the well."""

    j: Integer = 0
    """The connection's grid J index (1-based), or `0`. Only meaningful together with `i`."""

    k1: Integer = 0
    """The starting grid K index (1-based) of the targeted layer range, or `0`."""

    k2: Integer = 0
    """The ending grid K index (1-based) of the targeted layer range, or `0`."""

    connections_only: Boolean = False
    """
    Whether the action is on connections even with `i`, `j`, `k1` and `k2` all `0`, which then
    selects every connection. A connection shut this way stays shut when its well is opened.
    """

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Sets each named well's own open or shut flag when no connection is targeted, or the
        status of the targeted connections otherwise, in one bulk write.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the wells or targeted connections patched.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        status = broadcast_or_match(self.status, count=len(self.well_names), field_name="status")
        logging_changes = is_logging_changes()
        if not (self.connections_only or self.i or self.j or self.k1 or self.k2):
            before = (
                read_statuses(wells=wells, well_rows=well_rows, label="open status")
                if logging_changes
                else None
            )
            wells.set_open_status(well_row=well_rows, status=status)
            if before is not None:
                log_status_changes(
                    wells=wells,
                    well_rows=well_rows,
                    names=self.well_names,
                    label="open status",
                    before=before,
                    context=context,
                )
            return model

        rows, counts = get_many_matching_connection_rows(
            perforations=wells.perforations,
            well_rows=well_rows,
            i=self.i,
            j=self.j,
            k1=self.k1,
            k2=self.k2,
            grid=model.reservoir.grid,
            well_names=self.well_names,
            active_only=True,
        )
        if isinstance(status, (list, tuple, np.ndarray)):
            status = expand_values(status, counts=counts)

        before_connections = (
            read_connection_column(
                perforations=wells.perforations, well_rows=well_rows, column="completion_statuses"
            )
            if logging_changes
            else None
        )
        wells.perforations.set_completion_status(row=rows, status=status)
        if before_connections is not None:
            log_connection_changes(
                perforations=wells.perforations,
                well_rows=well_rows,
                names=self.well_names,
                column="completion_statuses",
                label="connection open status",
                before=before_connections,
                meanings=COMPLETION_MEANINGS,
                grid=model.reservoir.grid,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class OpenWells(UpdateWellStatuses):
    """Opens several wells, or the targeted connections on them."""

    status: CompletionStatus = attrs.field(
        default=CompletionStatus.OPEN,
        validator=attrs.validators.in_((CompletionStatus.OPEN,)),
    )


@attrs.frozen(kw_only=True, slots=True)
class ShutInWells(UpdateWellStatuses):
    """Shuts in several wells, or the targeted connections on them."""

    status: CompletionStatus = attrs.field(
        default=CompletionStatus.SHUT,
        validator=attrs.validators.in_((CompletionStatus.SHUT,)),
    )


@attrs.frozen(kw_only=True, slots=True)
class MultiplyConnectionFactors(WellAction):
    """
    Multiplies the connection factors of wells, or of specific connections on them, all
    against the same targeted connection(s). A deck `WPIMULT` record loads as one of these.

    Only connections already in effect are scaled. One that starts later, or that a `COMPDAT`
    re-entry replaces, begins from its own factor.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    multiplier: Number | tuple[Number, ...]
    """
    The multiplier to apply. A single value applies to every well;
    a sequence matching `well_names` gives each well its own multiplier.
    """

    i: Integer = 0
    """The connection's grid I index (1-based), or `0` to target every connection on the well."""

    j: Integer = 0
    """The connection's grid J index (1-based), or `0`. Only meaningful together with `i`."""

    k1: Integer = 0
    """The starting grid K index (1-based) of the targeted layer range, or `0`."""

    k2: Integer = 0
    """The ending grid K index (1-based) of the targeted layer range, or `0`."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Multiplies the targeted connection(s)' connection factor across
        every named well, in one bulk write.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the targeted connections patched.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        multiplier = broadcast_or_match(
            self.multiplier, count=len(self.well_names), field_name="multiplier"
        )
        grid = model.reservoir.grid if (self.i or self.j or self.k1 or self.k2) else None
        rows, counts = get_many_matching_connection_rows(
            perforations=wells.perforations,
            well_rows=well_rows,
            i=self.i,
            j=self.j,
            k1=self.k1,
            k2=self.k2,
            grid=grid,
            well_names=self.well_names,
            active_only=True,
        )
        if isinstance(multiplier, (list, tuple, np.ndarray)):
            multiplier = expand_values(multiplier, counts=counts)

        before = (
            read_connection_column(
                perforations=wells.perforations, well_rows=well_rows, column="well_indices"
            )
            if is_logging_changes()
            else None
        )
        wells.perforations.multiply_well_index(row=rows, factor=as_number_or_array(multiplier))
        if before is not None:
            log_connection_changes(
                perforations=wells.perforations,
                well_rows=well_rows,
                names=self.well_names,
                column="well_indices",
                label="connection factor",
                before=before,
                meanings=None,
                grid=model.reservoir.grid,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetProductivityIndex(WellAction):
    """
    Scales the connection factors of a well, all by one factor, so that its productivity index
    becomes a given value. A deck `WELPI` record loads as one of these.

    The index is read from the state the run is at when the action fires, which is the state the
    well is first resolved with in the step that follows: the connections' mobilities, volume
    factors and ratios in their cells, and the connection factors now in effect. Only connections
    in effect are scaled, as `MultiplyConnectionFactors` does, and only the open ones count toward
    the index. A well with no flow to measure (no open connection, or cells with no mobility) is
    left as it is, with a warning.

    The action needs a run, which gives the state under `CELL_CONDITIONS_KEY` in
    `ScheduleContext.extra`.
    """

    well_name: str
    """The well to act on."""

    productivity_index: Number
    """
    The index to give the well, in surface volume per time per pressure of the model's unit
    system (gas by the volume it fills at the surface).
    """

    phases: tuple[FluidPhase, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """
    The phases a producer's index is of: one, or oil and water for a liquid index. An injector's is
    that of the phase it injects.
    """

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Finds the well's index now and scales its connection factors to the given one.

        :param model: The model to change.
        :param context: The current moment's context, which carries the reader of the cells'
            conditions and is used for the log.
        :returns: `model`, with the well's connections scaled.
        :raises ValidationError: If the context has no reader of the cells' conditions, as when the
            schedule is advanced outside a run.
        """
        read_conditions = typing.cast(
            "ConditionsReader | None", context.extra.get(CELL_CONDITIONS_KEY)
        )
        if read_conditions is None:
            raise ValidationError(
                f"The productivity index of well {self.well_name!r} can only be set in a run, "
                "which gives the schedule the conditions of the cells."
            )

        well_rows, wells = resolve_wells(model=model, well_names=(self.well_name,))
        rows, _ = get_many_matching_connection_rows(
            perforations=wells.perforations,
            well_rows=well_rows,
            i=0,
            j=0,
            k1=0,
            k2=0,
            grid=None,
            well_names=(self.well_name,),
            active_only=True,
        )
        perforations = wells.perforations
        open_rows = rows[perforations.completion_statuses[rows] == 1]
        if open_rows.size == 0:
            logger.warning(
                "Well %s has no open connection, so its productivity index is not set.",
                self.well_name,
            )
            return model

        current = compute_productivity_index(
            conditions=read_conditions(perforations.cell_indices[open_rows]),  # type: ignore[arg-type]
            well_indices=perforations.well_indices[open_rows],  # type: ignore[arg-type]
            phases=self.phases,
            is_injector=wells.controls.well_kinds[well_rows[0]] == INJECTOR_KIND,
            radial_flow_constant=getattr(c, f"RADIAL_FLOW_CONSTANT_{model.unit_system.name}"),
            stb_to_volume_factor=get_stb_to_volume_factor(model.unit_system),
        )
        if not (np.isfinite(current) and current > 0.0):
            logger.warning(
                "Well %s has no flow to measure a productivity index from, so its connection "
                "factors are not scaled to %g.",
                self.well_name,
                self.productivity_index,
            )
            return model

        before = (
            read_connection_column(
                perforations=perforations, well_rows=well_rows, column="well_indices"
            )
            if is_logging_changes()
            else None
        )
        perforations.multiply_well_index(row=rows, factor=self.productivity_index / current)
        if before is not None:
            log_connection_changes(
                perforations=perforations,
                well_rows=well_rows,
                names=(self.well_name,),
                column="well_indices",
                label=(
                    f"connection factor, for a productivity index of {self.productivity_index:g} "
                    f"in place of {current:g},"
                ),
                before=before,
                meanings=None,
                grid=model.reservoir.grid,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class MultiplyWellTargets(WellAction):
    """
    Multiplies the value a well holds for one control quantity: its target when that quantity is the
    mode it is controlled by, and otherwise its limit on that quantity. A deck `WTMULT` record loads
    as one of these.

    A quantity the well holds no value for (a mode that names none, or a limit the run has no row
    for) is left as it is, with a warning.
    """

    well_name: str
    """The well to act on."""

    control_mode: WellTargetMode
    """The quantity to multiply, as `WELTARG` names it."""

    factor: Number = attrs.field(validator=attrs.validators.gt(0.0))
    """What the value is multiplied by."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Multiplies the well's value for the quantity, which `SetWellTargets` then writes and logs.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the well's value multiplied.
        """
        well_rows, wells = resolve_wells(model=model, well_names=(self.well_name,))
        controls = wells.controls
        well_row = int(well_rows[0])
        is_injector = controls.well_kinds[well_row] == INJECTOR_KIND
        mode_map = INJECTOR_CONTROL_MODE_MAP if is_injector else PRODUCER_CONTROL_MODE_MAP
        deck_mode = self.control_mode.value
        if is_injector:
            deck_mode = get_injector_weltarg_mode(
                deck_mode=deck_mode, injected_phase=controls.get_injected_phase(well_row=well_row)
            )
        named_mode = mode_map.get(deck_mode)
        target_field = WELTARG_TARGET_FIELD[deck_mode]
        if named_mode is None or target_field is None:
            logger.warning(
                "Well %s has no %s to multiply, so the multiplier is not applied.",
                self.well_name,
                deck_mode,
            )
            return model

        current: Number | None
        if named_mode is controls.get_control_mode(well_row=well_row):
            getter = {
                "target_rate": controls.get_target_rate,
                "target_bhp": controls.get_target_bhp,
                "target_thp": controls.get_target_thp,
            }[target_field]
            current = getter(well_row=well_row)
        else:
            as_limit = get_weltarg_limit(deck_mode=deck_mode, is_injector=is_injector)
            limit_row = (
                None
                if as_limit is None
                else controls.limits.find_limit_row(
                    well_row=well_row, kind=LIMIT_KINDS[as_limit[0]], quantity=as_limit[1]
                )
            )
            if as_limit is None or limit_row is None:
                current = None
            elif as_limit[2] == "min":
                current = controls.limits.get_min_value(row=limit_row)
            else:
                current = controls.limits.get_max_value(row=limit_row)

        if current is None or not np.isfinite(current):
            logger.warning(
                "Well %s holds no value for %s, so the multiplier is not applied.",
                self.well_name,
                deck_mode,
            )
            return model

        return SetWellTargets(
            well_names=(self.well_name,),
            control_mode=self.control_mode,
            value=float(current) * self.factor,
        )(model, context)


@attrs.frozen(kw_only=True, slots=True)
class SetConnectionSkins(WellAction):
    """
    Gives the connections of a well a new skin, which changes their connection factors as the skin
    does in the Peaceman equation. A deck `CSKIN` record loads as one of these.

    Each connection in effect and named by the target takes the new skin, and its connection factor
    changes by the ratio of the resistances (the radial term plus the skin) before and after, so a
    multiplier a schedule applied before stays. A connection whose factor the deck gave has no
    resistance to change, and keeps its factor with a warning.
    """

    well_name: str
    """The well to act on."""

    skin: Number
    """The skin to give the connections."""

    i: Integer = 0
    """The connection's grid I index (1-based), or `0` to target every connection on the well."""

    j: Integer = 0
    """The connection's grid J index (1-based), or `0`. Only meaningful together with `i`."""

    k1: Integer = 0
    """The starting grid K index (1-based) of the targeted layer range, or `0`."""

    k2: Integer = 0
    """The ending grid K index (1-based) of the targeted layer range, or `0`."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Gives the targeted connections the skin and scales their connection factors to it.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the targeted connections changed.
        :raises ValidationError: If the skin leaves a connection with no pressure drop between its
            drainage radius and the wellbore.
        """
        well_rows, wells = resolve_wells(model=model, well_names=(self.well_name,))
        perforations = wells.perforations
        rows, _ = get_many_matching_connection_rows(
            perforations=perforations,
            well_rows=well_rows,
            i=self.i,
            j=self.j,
            k1=self.k1,
            k2=self.k2,
            grid=model.reservoir.grid if (self.i or self.j or self.k1 or self.k2) else None,
            well_names=(self.well_name,),
            active_only=True,
        )
        old_resistances = perforations.resistances[rows]
        has_split = np.isfinite(old_resistances)
        if not has_split.all():
            logger.warning(
                "Well %s has %d connection(s) whose connection factor the deck gave, so their "
                "skin does not change it.",
                self.well_name,
                int((~has_split).sum()),
            )
        rows = rows[has_split]
        old_resistances = old_resistances[has_split]
        new_resistances = old_resistances + (self.skin - perforations.skins[rows])
        if (new_resistances <= 0.0).any():
            raise ValidationError(
                f"A skin of {self.skin:g} leaves a connection of well {self.well_name!r} with no "
                "pressure drop between its drainage radius and the wellbore."
            )

        before = (
            read_connection_column(
                perforations=perforations, well_rows=well_rows, column="well_indices"
            )
            if is_logging_changes()
            else None
        )
        perforations.multiply_well_index(row=rows, factor=old_resistances / new_resistances)  # type: ignore[arg-type]
        perforations.resistances[rows] = new_resistances
        perforations.skins[rows] = self.skin
        if before is not None:
            log_connection_changes(
                perforations=perforations,
                well_rows=well_rows,
                names=(self.well_name,),
                column="well_indices",
                label=f"connection factor, for a skin of {self.skin:g},",
                before=before,
                meanings=None,
                grid=model.reservoir.grid,
                context=context,
            )
        return model


FRACTURE_MODES: dict[str, InjectivityModeTag] = {
    "CIRR": InjectivityModeTag.IRREVERSIBLE,
    "CREV": InjectivityModeTag.CONNECTION,
    "WREV": InjectivityModeTag.WELL,
}
"""The mode of a deck `WINJMULT` record for each of the names it gives."""


@attrs.frozen(kw_only=True, slots=True)
class SetInjectivityMultipliers(WellAction):
    """
    Makes the connection factors of an injector grow with the pressure above the pressure at
    which the formation fractures. A deck `WINJMULT` record loads as one of these.

    A connection whose pressure is above `fracture_pressure` has its connection factor multiplied
    by `1 + gradient * (pressure - fracture_pressure)`, and one at or below it is left as it is.
    In the mode `CONNECTION` the multiplier follows the connection's pressure up and down. In the
    mode `IRREVERSIBLE` it keeps the largest value the pressure has given it. In the mode `WELL` it
    follows the pressure of the well as a whole, which is taken as the mean of its connections'.
    A later record for the same connections replaces the rule and starts the multiplier again.
    """

    well_name: str
    """The well to act on."""

    fracture_pressure: Number
    """The pressure above which the connection factor grows, in the model's unit system."""

    gradient: Number
    """How much the multiplier grows for a unit of pressure above `fracture_pressure`."""

    mode: InjectivityModeTag = InjectivityModeTag.WELL
    """Whether the multiplier follows the pressure of the connection or the well, and whether it
    can fall."""

    i: Integer = 0
    """The connection's grid I index (1-based), or `0` to target every connection on the well."""

    j: Integer = 0
    """The connection's grid J index (1-based), or `0`. Only meaningful together with `i`."""

    k: Integer = 0
    """The connection's grid K index (1-based), or `0` for every layer."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Gives the targeted connections the rule, and clears the multiplier they had reached.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the targeted connections changed.
        """
        well_rows, wells = resolve_wells(model=model, well_names=(self.well_name,))
        perforations = wells.perforations
        rows, _ = get_many_matching_connection_rows(
            perforations=perforations,
            well_rows=well_rows,
            i=self.i,
            j=self.j,
            k1=self.k,
            k2=self.k,
            grid=model.reservoir.grid if (self.i or self.j or self.k) else None,
            well_names=(self.well_name,),
            active_only=True,
        )
        perforations.injectivity_modes[rows] = int(self.mode)
        perforations.injectivity_pressures[rows] = self.fracture_pressure
        perforations.injectivity_gradients[rows] = self.gradient
        perforations.injectivity_peaks[rows] = 1.0
        if is_logging_changes():
            where = "every connection" if rows.shape[0] > 1 else "one connection"
            log_change(
                subject=f"Well {self.well_name}",
                change=(
                    f"injectivity of {where} now grows by {self.gradient:g} per unit of pressure "
                    f"above {self.fracture_pressure:g} ({self.mode.name.lower()})"
                ),
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetDFactorCorrelations(WellAction):
    """
    Gives the connections of a well a non-Darcy flow coefficient from the permeability and
    porosity of their cells. A deck `WDFACCOR` record loads as one of these.

    The inertial resistance of a connection is `beta = a * K ** b * porosity ** c`, with the
    permeability `K` in square metres and `beta` in reciprocal metres. The connection's skin from
    it is `beta * density * rate * K / (2 * pi * h * wellbore radius * viscosity)`, with `h` the
    thickness of the cell, or of the connection when the deck gave its permeability thickness
    (that over the permeability of the cell), and the density, the rate and the viscosity those of the gas phase at the
    connection, so that it follows them and is added to the skin of the well's own `D` factor.

    A connection whose factor the deck gave without a permeability thickness takes the one of its
    cell for the conversion of the skin to a change of factor.
    """

    well_name: str
    """The well to act on."""

    a: Number
    """The factor of the correlation."""

    b: Number
    """The exponent of the permeability."""

    c: Number = 0.0
    """The exponent of the porosity."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Finds the coefficient of each connection that is in effect and writes it.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the connections' coefficients set.
        """
        well_rows, wells = resolve_wells(model=model, well_names=(self.well_name,))
        perforations = wells.perforations
        rows, _ = get_many_matching_connection_rows(
            perforations=perforations,
            well_rows=well_rows,
            i=0,
            j=0,
            k1=0,
            k2=0,
            grid=None,
            well_names=(self.well_name,),
            active_only=True,
        )
        reservoir = model.reservoir
        cells = perforations.cell_indices[rows]
        rock = reservoir.rock
        permeability_x = np.ravel(rock.absolute_permeability.x)[cells]
        permeability_y = np.ravel(rock.absolute_permeability.y)[cells]
        porosity = np.ravel(rock.porosity)[cells]
        thickness = np.ravel(reservoir.grid.cell_thickness)[cells]
        units = DFACTOR_UNITS[model.unit_system]
        # Permeability in millidarcies in either unit system, and the correlation is in metric
        effective_permeability = np.sqrt(permeability_x * permeability_y)
        net_to_gross = np.ravel(rock.net_to_gross)[cells]
        # A connection whose permeability thickness the deck gave is as thick as that thickness
        # makes it at the permeability of its cell, which is not always the thickness of the cell
        given = perforations.connection_conductivities[rows]
        known = ~np.isnan(given)
        thickness = np.where(known, given / effective_permeability, thickness)
        permeability = effective_permeability * MILLIDARCY_TO_SQUARE_METRE
        beta = self.a * permeability**self.b * porosity**self.c
        radius = perforations.wellbore_radii[rows] * units["length"]
        coefficient = beta * permeability / (2.0 * np.pi * thickness * units["length"] * radius)
        # The skin has the density, the rate and the viscosity of the model's units, so the
        # coefficient takes their factors to the SI units of the correlation
        perforations.d_coefficients[rows] = (
            coefficient * units["density"] * units["rate"] / units["viscosity"]
        )
        unknown = rows[~known]
        if unknown.shape[0]:
            keep = ~known
            perforations.connection_conductivities[unknown] = (
                effective_permeability[keep] * thickness[keep] * net_to_gross[keep]
            )

        if is_logging_changes():
            log_change(
                subject=f"Well {self.well_name}",
                change=(
                    f"non-Darcy coefficient from a correlation "
                    f"({self.a:g} * K^{self.b:g} * porosity^{self.c:g}) on {rows.shape[0]} "
                    "connection(s)"
                ),
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetConnectionLimits(WellAction):
    """
    Gives connections of a well economic limits of their own, and what to do when one is broken. A
    deck `CECON` record loads as one of these.

    A record states the limits of the connections it names again, so a limit it leaves out is
    withdrawn from them. The limits are judged on the connection's surface rates after a converged
    step, and only while its well is open.
    """

    well_name: str
    """The well to act on."""

    maximum_water_cut: Number | None = None
    """The largest water cut of a connection. `None` for none."""

    maximum_gas_oil_ratio: Number | None = None
    """The largest ratio of surface gas to surface oil of a connection, in the model's unit
    system. `None` for none."""

    maximum_water_gas_ratio: Number | None = None
    """The largest ratio of surface water to surface gas of a connection, in the model's unit
    system. `None` for none."""

    workover_action: WorkoverAction = WorkoverAction.NONE
    """What is done when a limit is broken: nothing but note it (`NONE`), close the connection
    (`CON`), close it and every connection below it (`PLUS_CON`) or shut the well (`WELL`)."""

    i: Integer = 0
    """The connection's grid I index (1-based), or `0` to target every connection on the well."""

    j: Integer = 0
    """The connection's grid J index (1-based), or `0`. Only meaningful together with `i`."""

    k1: Integer = 0
    """The starting grid K index (1-based) of the targeted layer range, or `0`."""

    k2: Integer = 0
    """The ending grid K index (1-based) of the targeted layer range, or `0`."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Writes the limits and the action into the targeted connections.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the targeted connections' limits set.
        """
        well_rows, wells = resolve_wells(model=model, well_names=(self.well_name,))
        perforations = wells.perforations
        rows, _ = get_many_matching_connection_rows(
            perforations=perforations,
            well_rows=well_rows,
            i=self.i,
            j=self.j,
            k1=self.k1,
            k2=self.k2,
            grid=model.reservoir.grid if (self.i or self.j or self.k1 or self.k2) else None,
            well_names=(self.well_name,),
            active_only=True,
        )
        values = (self.maximum_water_cut, self.maximum_gas_oil_ratio, self.maximum_water_gas_ratio)
        perforations.connection_limit_values[rows] = np.array([
            np.nan if value is None else value for value in values
        ])
        perforations.connection_limit_actions[rows] = int(
            WORKOVER_TAGS[self.workover_action]
            if any(value is not None for value in values)
            else UNSET_INT
        )
        if is_logging_changes():
            stated = [
                f"{label} {value:g}"
                for label, value in zip(
                    ("maximum water cut", "maximum gas-oil ratio", "maximum water-gas ratio"),
                    values,
                    strict=True,
                )
                if value is not None
            ]
            log_change(
                subject=f"Well {self.well_name}",
                change=(
                    f"limits of {rows.shape[0]} connection(s): "
                    f"{', '.join(stated) if stated else 'none'}"
                    f", on a breach {self.workover_action.value}"
                ),
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        return model


WORKOVER_TAGS: dict[WorkoverAction, WorkoverActionTag] = {
    WorkoverAction.NONE: WorkoverActionTag.NONE,
    WorkoverAction.CON: WorkoverActionTag.CON,
    WorkoverAction.PLUS_CON: WorkoverActionTag.PLUS_CON,
    WorkoverAction.WELL: WorkoverActionTag.WELL,
}
"""The tag of each action a `CECON` record can ask for."""

# TODO: Can this be moved to the `constants` API and acces from there
MILLIDARCY_TO_SQUARE_METRE = 9.869233e-16
"""The size of a millidarcy in square metres."""

# TODO: This should be built form the `constants`/`units` API at runtime so the
# user unit conversion constants are respected, or its not needed (overkill)
DFACTOR_UNITS: dict[UnitSystem, dict[str, Number]] = {
    UnitSystem.METRIC: {
        "length": 1.0,
        "density": 1.0,
        "viscosity": 1.0e-3,
        "rate": 1.0 / 86400.0,
    },
    UnitSystem.FIELD: {
        "length": 0.3048,
        "density": 16.01846337,
        "viscosity": 1.0e-3,
        "rate": 0.028316846592 / 86400.0,
    },
}
"""The size of a unit of length, density, viscosity (centipoise) and reservoir rate of each unit
system in the SI units the correlation is written in."""


@attrs.frozen(kw_only=True, slots=True)
class ActivateCompletions(WellAction):
    """
    Brings connections online, all against the same targeted connection(s). A deck `COMPDAT`
    record that starts after the run begins loads as one of these.

    A connection a well already has can be re-entered by a later `COMPDAT`. Each version of it
    then waits as `PENDING` until its own start, when this takes the version that follows the
    one in effect and puts it in effect, taking the earlier version out of effect. A re-entered
    connection therefore starts from its own definition, with no multiplier carried over.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    i: Integer = 0
    """The connection's grid I index (1-based), or `0` to target every connection on the well."""

    j: Integer = 0
    """The connection's grid J index (1-based), or `0`. Only meaningful together with `i`."""

    k1: Integer = 0
    """The starting grid K index (1-based) of the targeted layer range, or `0`."""

    k2: Integer = 0
    """The ending grid K index (1-based) of the targeted layer range, or `0`."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Sets the targeted connection(s)' schedule status to `ACTIVE`
        across every named well, in one bulk write.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the targeted connections activated.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        perforations = wells.perforations
        before = (
            read_connection_column(
                perforations=perforations, well_rows=well_rows, column="schedule_statuses"
            )
            if is_logging_changes()
            else None
        )
        active = get_well_status_tag(WellStatus.ACTIVE)
        grid = model.reservoir.grid if (self.i or self.j or self.k1 or self.k2) else None
        matched_any = False
        for well_row in well_rows:
            rows = get_matching_connection_rows(
                perforations=perforations,
                well_row=well_row,
                i=self.i,
                j=self.j,
                k1=self.k1,
                k2=self.k2,
                grid=grid,
                require_match=False,
            )
            if rows.size == 0:
                continue
            matched_any = True

            # Versions of one connection cover the same cells, so the cells identify it.
            ordinals = perforations.perforation_indices[rows]
            versions: dict[frozenset[Integer], dict[Integer, IntArray[OneDimension]]] = {}
            for ordinal in np.unique(ordinals):
                ordinal_rows = typing.cast("IntArray[OneDimension]", rows[ordinals == ordinal])
                cells = frozenset(cell for cell in perforations.get_cell_index(row=ordinal_rows))
                versions.setdefault(cells, {})[ordinal] = ordinal_rows

            for by_ordinal in versions.values():
                in_effect = [
                    ordinal
                    for ordinal, ordinal_rows in by_ordinal.items()
                    if perforations.schedule_statuses[ordinal_rows[0]] == active
                ]
                latest_in_effect = max(in_effect, default=-1)
                waiting = [
                    ordinal
                    for ordinal, ordinal_rows in by_ordinal.items()
                    if perforations.schedule_statuses[ordinal_rows[0]] != active
                    and ordinal > latest_in_effect
                ]
                if not waiting:
                    continue

                for ordinal in in_effect:
                    perforations.set_schedule_status(
                        row=by_ordinal[ordinal], status=WellStatus.PENDING
                    )
                perforations.set_schedule_status(
                    row=by_ordinal[min(waiting)], status=WellStatus.ACTIVE
                )

        if not matched_any and not targets_inactive_cells(
            grid=grid, i=self.i, j=self.j, k1=self.k1, k2=self.k2
        ):
            raise ValidationError(
                f"None of the wells {list(self.well_names)} has a connection at "
                f"i={self.i}, j={self.j}, k1={self.k1}, k2={self.k2}."
            )

        if before is not None:
            log_connection_changes(
                perforations=perforations,
                well_rows=well_rows,
                names=self.well_names,
                column="schedule_statuses",
                label="connection schedule status",
                before=before,
                meanings=SCHEDULE_MEANINGS,
                grid=model.reservoir.grid,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetWellControls(WellAction):
    """
    Changes wells' control mode and whichever targets are given. A deck `WCONPROD` or
    `WCONINJE` record loads as one of these.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    mode: (
        ProducerControlMode
        | InjectorControlMode
        | tuple[ProducerControlMode | InjectorControlMode, ...]
    )
    """
    The new control mode. Must match each well's own kind. A single
    value applies to every well; a sequence matching `well_names` gives
    each well its own mode.
    """

    target_rate: Number | tuple[Number, ...] | None = None
    """The new target rate(s), if given."""

    target_bhp: Number | tuple[Number, ...] | None = None
    """The new target BHP(s), if given."""

    target_thp: Number | tuple[Number, ...] | None = None
    """The new target THP(s), if given."""

    observed_rates: tuple[Number, Number, Number] | None = None
    """The newly measured oil, water and gas rates of a history-matched well, if given."""

    injected_phase: FluidPhase | tuple[FluidPhase, ...] | None = None
    """The new injected phase(s), if given. Only meaningful on an injector."""

    efficiency_factor: Number | tuple[Number, ...] | None = None
    """The new efficiency factor(s), if given."""

    guide_rate: Number | tuple[Number, ...] | None = None
    """The new guide rate(s), if given."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Overwrites every field given, in place, on every named well's control.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with every named well's control patched.
        :raises ValidationError: If a mode doesn't apply to its well's kind. Nothing is changed.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        controls = wells.controls
        before = (
            read_controls(controls=controls, well_rows=well_rows, labels=CONTROL_LABELS)
            if is_logging_changes()
            else None
        )
        count = len(self.well_names)
        modes = as_list(self.mode, count=count, field_name="mode")
        check_control_mode_kind(
            controls=controls,
            well_rows=typing.cast("typing.Sequence[Integer]", well_rows),
            well_names=self.well_names,
            modes=modes,
        )
        controls.set_control_mode(well_row=well_rows, mode=modes)
        if self.observed_rates is not None:
            controls.observed_rates[well_rows] = self.observed_rates

        if self.target_rate is not None:
            controls.set_target_rate(
                well_row=well_rows,
                value=as_number_or_array(
                    broadcast_or_match(self.target_rate, count=count, field_name="target_rate")
                ),
            )

        if self.target_bhp is not None:
            controls.set_target_bhp(
                well_row=well_rows,
                value=as_number_or_array(
                    broadcast_or_match(self.target_bhp, count=count, field_name="target_bhp")
                ),
            )

        if self.target_thp is not None:
            controls.set_target_thp(
                well_row=well_rows,
                value=as_number_or_array(
                    broadcast_or_match(self.target_thp, count=count, field_name="target_thp")
                ),
            )

        if self.injected_phase is not None:
            controls.set_injected_phase(
                well_row=well_rows,
                phase=broadcast_or_match(
                    self.injected_phase, count=count, field_name="injected_phase"
                ),
            )

        if self.efficiency_factor is not None:
            controls.set_efficiency_factor(
                well_row=well_rows,
                value=as_number_or_array(
                    broadcast_or_match(
                        self.efficiency_factor, count=count, field_name="efficiency_factor"
                    )
                ),
            )

        if self.guide_rate is not None:
            controls.set_guide_rate(
                well_row=well_rows,
                value=as_number_or_array(
                    broadcast_or_match(self.guide_rate, count=count, field_name="guide_rate")
                ),
            )

        if before is not None:
            log_control_changes(
                controls=controls,
                well_rows=well_rows,
                names=self.well_names,
                before=before,
                unit_system=model.unit_system,
                context=context,
            )
        return model


def get_target_conversion_factor(
    *,
    factors: UnitConversionFactors,
    target_field: str,
    deck_mode: str,
    injected_phase: FluidPhase | None,
) -> Number:
    """
    Returns the factor that converts that value.

    :param factors: Conversion factors from the unit system a value is in to the one it needs.
    :param target_field: The control field the value is for: `target_rate`, `target_bhp` or `target_thp`.
    :param deck_mode: The `WELTARG` control mode, such as `ORAT` or `RESV`.
    :param injected_phase: The phase an injector injects, or `None` for a producer.
    :returns: The factor that converts that value.
    """
    if target_field != "target_rate":
        return factors["pressure"]
    if deck_mode == "RESV":
        return factors["reservoir_rate"]
    if deck_mode == "GRAT" or (deck_mode == "RATE" and injected_phase is FluidPhase.GAS):
        return factors["gas_surface_rate"]
    return factors["liquid_surface_rate"]


@attrs.frozen(kw_only=True, slots=True)
class SetWellTargets(WellAction):
    """
    Changes wells' control mode and the one target value that mode names. A deck `WELTARG`
    record loads as one of these.

    Each well's own kind (producer or injector) picks which of `ProducerControlMode`/`InjectorControlMode`
    `control_mode` resolves to, so a mixed set of producers and injectors is fine even when
    `control_mode` is broadcast to all of them.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    control_mode: WellTargetMode | tuple[WellTargetMode, ...]
    """The mode(s) to switch to, as a `WellTargetMode`. A single value
    applies to every well; a sequence matching `well_names` gives each
    well its own mode."""

    value: Number | tuple[Number | None, ...] | None = None
    """The new value(s) for whichever field each well's own
    `control_mode` names. A single value applies to every well; a
    sequence matching `well_names` gives each well its own value.
    `None` (for a well, or for all of them) is only valid when that
    well's own `control_mode` is `GROUP`."""

    unit_system: UnitSystem | None = None
    """The unit system `value` is expressed in. It is converted to the model's own unit system when
    the action runs, so a value from a deck in one unit system works against a model in another.
    `None` means `value` is already in the model's unit system."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Sets every named well's control mode, and its named target value if it has one.

        Every well's own mode is resolved individually, since whether
        it translates to a `ProducerControlMode` or an
        `InjectorControlMode` depends on that well's own kind, but the
        actual value writes are still batched: every well needing the
        same target field (rate, BHP, or THP) is written in one bulk
        call, not one call per well.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with every named well's control patched.
        :raises ValidationError: If a well's `control_mode` doesn't
            apply to its kind, or names a target with no value given.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        controls = wells.controls
        logging_changes = is_logging_changes()
        before = (
            read_controls(controls=controls, well_rows=well_rows, labels=CONTROL_LABELS)
            if logging_changes
            else None
        )
        before_limits = (
            read_limits(limits=controls.limits, well_rows=well_rows) if logging_changes else None
        )
        count = len(self.well_names)
        control_modes = broadcast_or_match(
            self.control_mode, count=count, field_name="control_mode"
        )
        values = broadcast_or_match(self.value, count=count, field_name="value")
        per_well_mode = isinstance(control_modes, (list, tuple, np.ndarray))
        per_well_value = isinstance(values, (list, tuple, np.ndarray))

        resolved_modes: list[ProducerControlMode | InjectorControlMode] = []
        by_target_field: dict[str, list[tuple[Integer, Number]]] = {}
        limit_writes: list[tuple[str, Integer, str, RateQuantity | None, str, Number]] = []
        for index, (well_name, well_row) in enumerate(
            zip(self.well_names, well_rows, strict=True)
        ):
            one_mode = control_modes[index] if per_well_mode else control_modes
            is_injector = controls.well_kinds[well_row] == INJECTOR_KIND
            mode_map = INJECTOR_CONTROL_MODE_MAP if is_injector else PRODUCER_CONTROL_MODE_MAP
            deck_mode = one_mode.value
            if is_injector:
                deck_mode = get_injector_weltarg_mode(
                    deck_mode=deck_mode,
                    injected_phase=controls.get_injected_phase(well_row=well_row),
                )
            try:
                named_mode = mode_map[deck_mode]
            except KeyError:
                raise ValidationError(
                    f"Control mode {one_mode.name} doesn't apply to "
                    f"{'an injector' if is_injector else 'a producer'} ({well_name!r})."
                ) from None

            current_mode = controls.get_control_mode(well_row=well_row)
            as_limit = (
                None
                if named_mode is current_mode
                else get_weltarg_limit(deck_mode=deck_mode, is_injector=is_injector)
            )
            # A well held to another quantity keeps its mode, and the value is the limit on this one
            resolved_modes.append(current_mode if as_limit is not None else named_mode)

            target_field = WELTARG_TARGET_FIELD[deck_mode]
            if target_field is None:
                continue  # GROUP: only the mode changes

            value = values[index] if per_well_value else values
            if value is None:
                raise ValidationError(
                    f"Well {well_name!r} names control mode {one_mode.name}, which needs "
                    "a value, but none was given."
                )

            if self.unit_system is not None and self.unit_system != model.unit_system:
                value = float(typing.cast(Number, value)) * get_target_conversion_factor(
                    factors=get_conversion_factors(self.unit_system, model.unit_system),
                    target_field=target_field,
                    deck_mode=deck_mode,
                    injected_phase=controls.get_injected_phase(well_row=well_row)
                    if is_injector
                    else None,
                )

            if as_limit is not None:
                kind, quantity, bound = as_limit
                limit_writes.append((well_name, well_row, kind, quantity, bound, value))
            else:
                by_target_field.setdefault(target_field, []).append((well_row, value))

        # Every limit row is found before anything is written, so a limit the run has no row for
        # leaves the wells as they were
        limit_rows = find_limit_rows(
            limits=controls.limits,
            well_names=[write[0] for write in limit_writes],
            well_rows=np.asarray([write[1] for write in limit_writes], dtype=np.intp),  # type: ignore[arg-type]
            kinds=[LIMIT_KINDS[write[2]] for write in limit_writes],
            quantities=[write[3] for write in limit_writes],
        )
        controls.set_control_mode(well_row=well_rows, mode=resolved_modes)
        for row, write in zip(limit_rows, limit_writes, strict=True):
            setter = (
                controls.limits.set_min_value
                if write[4] == "min"
                else controls.limits.set_max_value
            )
            setter(row=np.asarray([row]), value=write[5])  # type: ignore[arg-type]

        for target_field, pairs in by_target_field.items():
            setter = TARGET_SETTERS[target_field]
            setter(controls, [row for row, _ in pairs], [value for _, value in pairs])

        if before is not None and before_limits is not None:
            log_control_changes(
                controls=controls,
                well_rows=well_rows,
                names=self.well_names,
                before=before,
                unit_system=model.unit_system,
                context=context,
            )
            log_limit_changes(
                limits=controls.limits,
                well_rows=well_rows,
                names=self.well_names,
                before=before_limits,
                unit_system=model.unit_system,
                context=context,
            )
        return model


def as_list(
    value: BulkValue | tuple[BulkValue, ...], *, count: Integer, field_name: str
) -> list[BulkValue]:
    """
    Turns a bulk field into an explicit per-target list.

    :param value: A single value (broadcast to every target) or a
        sequence already aligned with the targets.
    :param count: How many targets this field must align with.
    :param field_name: The field's own name, for a validation message.
    :returns: A list of length `count`.
    :raises ValidationError: If `value` is a sequence of the wrong length.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != count:
            raise ValidationError(
                f"{field_name!r} has {len(value)} value(s) but {count} target(s) were expected."
            )
        return list(value)
    return [value] * count


def find_limit_rows(
    *,
    limits: CompiledLimits,
    well_names: typing.Sequence[str],
    well_rows: IntArray[OneDimension],
    kinds: typing.Sequence[LimitKind],
    quantities: typing.Sequence[RateQuantity | EconomicQuantity | None],
) -> IntArray[OneDimension]:
    """
    Finds every `(well, kind, quantity)` target's limit row, all at once.

    :param limits: The compiled limits table to search.
    :param well_names: Each target's well name, for a validation message.
    :param well_rows: Each target's well row, positionally matched with `well_names`.
    :param kinds: Each target's limit kind, positionally matched with `well_names`.
    :param quantities: Each target's quantity, positionally matched with `well_names`.
    :returns: Each target's own limit row, in the same order.
    :raises ValidationError: If any target had no matching limit from the start of the run.
    """
    rows: list[Integer] = []
    missing: list[str] = []
    for well_name, well_row, kind, quantity in zip(
        well_names, well_rows, kinds, quantities, strict=True
    ):
        row = limits.find_limit_row(well_row=well_row, kind=kind, quantity=quantity)
        if row is None:
            missing.append(
                f"{well_name!r} ({kind!r}" + (f", {quantity!r})" if quantity is not None else ")")
            )
        else:
            rows.append(row)
    if missing:
        raise ValidationError(
            "No matching limit from the start of the run for: "
            f"{', '.join(missing)}. A limit cannot be added mid-run."
        )
    return np.asarray(rows, dtype=np.intp)  # type: ignore[return-value]


def apply_limit_values(
    *,
    limits: CompiledLimits,
    rows: IntArray[OneDimension],
    count: Integer,
    min_values: Number | tuple[Number, ...] | None,
    max_values: Number | tuple[Number, ...] | None,
    workover_actions: WorkoverAction | tuple[WorkoverAction, ...] | None,
    end_runs: Boolean | tuple[Boolean, ...] | None,
) -> None:
    """
    Overwrites every value field given, in place, on `rows`.

    Every field given is validated (via `broadcast_or_match`) before any
    of them are written, so a bad field length never leaves `rows`
    partially patched.

    :param limits: The compiled limits table to patch.
    :param rows: The limit rows to write to.
    :param count: How many targets `rows` covers, for length validation
        on any field given as a sequence.
    :param min_values: The new floor(s), if given.
    :param max_values: The new ceiling(s), if given.
    :param workover_actions: The new workover action(s), if given.
    :param end_runs: The new end-run flag(s), if given.
    """
    resolved_min = (
        None
        if min_values is None
        else broadcast_or_match(min_values, count=count, field_name="min_values")
    )
    resolved_max = (
        None
        if max_values is None
        else broadcast_or_match(max_values, count=count, field_name="max_values")
    )
    resolved_workover = (
        None
        if workover_actions is None
        else broadcast_or_match(workover_actions, count=count, field_name="workover_actions")
    )
    resolved_end_run = (
        None
        if end_runs is None
        else broadcast_or_match(end_runs, count=count, field_name="end_runs")
    )

    if resolved_min is not None:
        limits.set_min_value(row=rows, value=as_number_or_array(resolved_min))
    if resolved_max is not None:
        limits.set_max_value(row=rows, value=as_number_or_array(resolved_max))
    if resolved_workover is not None:
        limits.set_workover_action(row=rows, action=resolved_workover)
    if resolved_end_run is not None:
        limits.set_end_run(row=rows, end_run=resolved_end_run)


@attrs.frozen(kw_only=True, slots=True)
class SetLimits(WellAction):
    """
    Changes existing limits across several `(well, limit)` targets in one bulk write. A deck
    `WECON` reissue loads as one of these per quantity, and so does the BHP or THP limit
    carried by a `WCONPROD` or `WCONINJE` record.

    `mode=ONE_TO_ONE` pairs `well_names[i]` with `kinds[i]` (and
    `quantities[i]`, when given) position by position: each index names
    one distinct target, so `kinds` (and any given `quantities`) must
    have the same length as `well_names`.

    `mode=ALL` treats `kinds` (and `quantities`) as a set of limit
    specs, each applied to every well in `well_names`, a full cross
    product. `min_values`/`max_values`/`workover_actions`/`end_runs`
    then vary by spec, not by well: give one value per entry in
    `kinds`, or a single value to apply to every spec.

    In either mode, a value field left `None` is not touched on any target.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    kinds: tuple[LimitKind, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """Which limit(s) to update. Paired with `well_names` per `mode`."""

    quantities: (
        RateQuantity | EconomicQuantity | tuple[RateQuantity | EconomicQuantity | None, ...] | None
    ) = None
    """Which quantity each entry in `kinds` targets. A single value
    broadcasts to every entry; ignored for `BHP`/`THP`."""

    min_values: Number | tuple[Number, ...] | None = None
    """The new floor(s), if given."""

    max_values: Number | tuple[Number, ...] | None = None
    """The new ceiling(s), if given."""

    workover_actions: WorkoverAction | tuple[WorkoverAction, ...] | None = None
    """The new workover action(s), if given. Only meaningful for `kind=ECONOMIC`."""

    end_runs: Boolean | tuple[Boolean, ...] | None = None
    """The new end-run flag(s), if given. Only meaningful for `kind=ECONOMIC`."""

    mode: ApplicationMode = ApplicationMode.ONE_TO_ONE
    """How `well_names` pairs with `kinds`/`quantities`."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Resolves every target's limit row, then overwrites every value field given.

        Every target is resolved before any value is written, so a
        missing limit or a bad field length never leaves some targets
        patched and others not.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with every target's limit patched.
        :raises ValidationError: If `kinds`/`quantities` don't line up
            with `well_names` per `mode`, or a target has no matching
            limit from the start of the run.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        limits = wells.controls.limits
        before = read_limits(limits=limits, well_rows=well_rows) if is_logging_changes() else None
        if self.mode == ApplicationMode.ONE_TO_ONE:
            self.apply_one_to_one(limits=limits, well_rows=well_rows)
        else:
            self.apply_all(limits=limits, well_rows=well_rows)

        if before is not None:
            log_limit_changes(
                limits=limits,
                well_rows=well_rows,
                names=self.well_names,
                before=before,
                unit_system=model.unit_system,
                context=context,
            )
        return model

    def apply_one_to_one(
        self, *, limits: CompiledLimits, well_rows: IntArray[OneDimension]
    ) -> None:
        """
        Resolves and patches one `(well, kind, quantity)` target per `well_names` index.

        :param limits: The compiled limits table to patch.
        :param well_rows: Every well's own row, same order as `well_names`.
        :raises ValidationError: If `kinds` isn't the same length as
            `well_names`, or a target had no matching limit from the start of the run.
        """
        count = len(self.well_names)
        if len(self.kinds) != count:
            raise ValidationError(
                f"{type(self).__name__} in `ONE_TO_ONE` mode needs exactly {count} `kinds` (one per "
                f"well in `well_names`); got {len(self.kinds)}."
            )

        quantities = as_list(self.quantities, count=count, field_name="quantities")
        rows = find_limit_rows(
            limits=limits,
            well_names=self.well_names,
            well_rows=well_rows,
            kinds=self.kinds,
            quantities=quantities,
        )
        apply_limit_values(
            limits=limits,
            rows=rows,
            count=count,
            min_values=self.min_values,
            max_values=self.max_values,
            workover_actions=self.workover_actions,
            end_runs=self.end_runs,
        )

    def apply_all(self, *, limits: CompiledLimits, well_rows: IntArray[OneDimension]) -> None:
        """
        Resolves and patches every entry in `kinds` against every well in `well_names`.

        Every spec's rows are resolved for every well before any value
        is written, so a missing limit for one spec never leaves an
        earlier spec's wells patched while a later spec's are not.

        :param limits: The compiled limits table to patch.
        :param well_rows: Every well's own row, same order as `well_names`.
        :raises ValidationError: If a target had no matching limit from the start of the run.
        """
        count = len(self.kinds)
        quantities = as_list(self.quantities, count=count, field_name="quantities")
        min_values = (
            None
            if self.min_values is None
            else as_list(self.min_values, count=count, field_name="min_values")
        )
        max_values = (
            None
            if self.max_values is None
            else as_list(self.max_values, count=count, field_name="max_values")
        )
        workover_actions = (
            None
            if self.workover_actions is None
            else as_list(self.workover_actions, count=count, field_name="workover_actions")
        )
        end_runs = (
            None
            if self.end_runs is None
            else as_list(self.end_runs, count=count, field_name="end_runs")
        )

        rows_per_spec = [
            find_limit_rows(
                limits=limits,
                well_names=self.well_names,
                well_rows=well_rows,
                kinds=[kind] * len(well_rows),
                quantities=[quantity] * len(well_rows),
            )
            for kind, quantity in zip(self.kinds, quantities, strict=True)
        ]
        for index, rows in enumerate(rows_per_spec):
            apply_limit_values(
                limits=limits,
                rows=rows,
                count=len(well_rows),
                min_values=None if min_values is None else min_values[index],
                max_values=None if max_values is None else max_values[index],
                workover_actions=None if workover_actions is None else workover_actions[index],
                end_runs=None if end_runs is None else end_runs[index],
            )


@attrs.frozen(kw_only=True, slots=True)
class ClearLimits(WellAction):
    """
    Takes every limit of the given kinds off the named wells, in place. A limit row stays in the
    table but has no bounds, a workover action of none and does not end the run, so the kernels
    skip it. A deck record that states a well's control again, or its economic limits, loads a
    `ClearLimits` before the limits it sets, so that limits the new record leaves out do not
    survive from an older one.
    """

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    kinds: tuple[LimitKind, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The kinds of limit to clear."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Clears every limit row of the named wells that is of one of the kinds.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the limits cleared.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        limits = wells.controls.limits
        before = read_limits(limits=limits, well_rows=well_rows) if is_logging_changes() else None
        kinds = {int(kind) for kind in self.kinds}
        rows = [
            row
            for well_row in np.atleast_1d(well_rows)
            for row in limits.limit_rows(well_row=well_row)
            if int(limits.kinds[row]) in kinds
        ]
        if not rows:
            return model

        row_array = np.asarray(rows, dtype=np.intp)
        limits.set_min_value(row=row_array, value=np.nan)  # type: ignore[arg-type]
        limits.set_max_value(row=row_array, value=np.nan)  # type: ignore[arg-type]
        economic = [row for row in rows if int(limits.kinds[row]) == int(LimitKind.ECONOMIC)]
        if economic:
            economic_array = np.asarray(economic, dtype=np.intp)
            limits.set_workover_action(row=economic_array, action=WorkoverAction.NONE)  # type: ignore[arg-type]
            limits.set_end_run(row=economic_array, end_run=False)  # type: ignore[arg-type]

        if before is not None:
            log_limit_changes(
                limits=limits,
                well_rows=well_rows,
                names=self.well_names,
                before=before,
                unit_system=model.unit_system,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetGroupLimit(WellAction):
    """
    Updates one of a group's existing `GECON` limit rows in place, the
    group-level counterpart of `SetLimits`. A `GECON` reissue loads as one of these.

    Only an already-compiled limit row matching `quantity` can be patched.
    """

    group_name: str
    """The group to act on."""

    quantity: EconomicQuantity
    """Which quantity to update. A group's own limits are always `ECONOMIC`."""

    min_value: Number | None = None
    """The new floor, if given."""

    max_value: Number | None = None
    """The new ceiling, if given."""

    workover_action: WorkoverAction | None = None
    """The new workover action, if given."""

    end_run: Boolean | None = None
    """The new end-run flag, if given."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Overwrites every field given, in place, on the group's matching limit row.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the group's limit patched.
        :raises ValidationError: If the group had no matching limit from the start of the run.
        """
        group_row, wells = resolve_group(model=model, group_name=self.group_name)
        limits: CompiledGroupLimits = wells.group_controls.limits  # type: ignore[union-attr]
        row = limits.find_limit_row(group_row=group_row, quantity=self.quantity)
        if row is None:
            raise ValidationError(
                f"Group {self.group_name!r} has no `ECONOMIC` limit for {self.quantity!r} from "
                "the start of the run, and a limit cannot be added mid-run."
            )

        before = read_group_limit(limits=limits, row=row) if is_logging_changes() else None
        if self.min_value is not None:
            limits.set_min_value(row=row, value=self.min_value)
        if self.max_value is not None:
            limits.set_max_value(row=row, value=self.max_value)
        if self.workover_action is not None:
            limits.set_workover_action(row=row, action=self.workover_action)
        if self.end_run is not None:
            limits.set_end_run(row=row, end_run=self.end_run)

        if before is not None:
            log_group_limit_changes(
                group_name=self.group_name,
                quantity=self.quantity,
                before=before,
                after=read_group_limit(limits=limits, row=row),
                unit_system=model.unit_system,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetGroupControl(WellAction):
    """
    Changes a group's control mode and target, in place. A deck `GCONPROD` or `GCONINJE` after the
    start of the run loads as one of these.

    The group must have a row from the start of the run, as a group named by any `GCONPROD` or
    `GCONINJE` of the deck has, and the new mode must be of the group's own kind.
    """

    group_name: str
    """The group to act on."""

    control: GroupControl
    """The new control: its mode, target rate and, for an injection group, injected phase."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Writes the group's control mode, target rate and injected phase.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the group's control changed.
        :raises ValidationError: If the group has no row, or the mode is not of its kind.
        """
        group_row, wells = resolve_group(model=model, group_name=self.group_name)
        controls = typing.cast("CompiledGroupControls", wells.group_controls)
        control = self.control.convert(model.unit_system)
        is_injector_mode = isinstance(control.mode, GroupInjectorControlMode)
        # A group has a row for its production control and one for each injected phase
        phase_tag = (
            FLUID_PHASE_TAG[control.injected_phase]
            if is_injector_mode and control.injected_phase is not None
            else UNSET_INT
        )
        rows = [
            row
            for row, name in enumerate(controls.names)
            if name == self.group_name
            and is_injector_mode == (controls.group_kinds[row] == GroupKind.INJECTOR)
        ]
        matching = [row for row in rows if controls.injected_phases[row] == phase_tag]
        if rows:
            group_row = (matching or rows)[0]

        before = (
            read_group_controls(controls=controls, row=group_row) if is_logging_changes() else None
        )
        if not rows:
            raise ValidationError(
                f"Group {self.group_name!r} is "
                f"{'an injection' if not is_injector_mode else 'a production'} group, and "
                f"{control.mode} is a mode of the other kind."
            )

        tags = GROUP_INJECTOR_MODE_TAG if is_injector_mode else GROUP_PRODUCER_MODE_TAG
        controls.control_modes[group_row] = tags[control.mode]  # type: ignore[index]
        controls.target_rates[group_row] = (
            np.nan if control.target_rate is None else control.target_rate
        )
        if is_injector_mode:
            controls.injected_phases[group_row] = (
                UNSET_INT
                if control.injected_phase is None
                else FLUID_PHASE_TAG[control.injected_phase]
            )

        if before is not None:
            log_group_control_changes(
                group_name=self.group_name,
                before=before,
                after=read_group_controls(controls=controls, row=group_row),
                unit_system=model.unit_system,
                context=context,
            )
        return model


@attrs.frozen(kw_only=True, slots=True)
class SetGuideRates(WellAction):
    """Changes wells' guide rates, in place. A deck `WGRUPCON` after the start of the run loads as one of these."""

    well_names: tuple[str, ...] = attrs.field(
        converter=tuple, validator=attrs.validators.min_len(1)
    )
    """The wells to act on."""

    guide_rates: Number | tuple[Number, ...]
    """The new guide rate: one value for every well, or one for each."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Writes the guide rates.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the guide rates changed.
        :raises ValidationError: If a well has no row, or a number of values does not match.
        """
        well_rows, wells = resolve_wells(model=model, well_names=self.well_names)
        before = (
            read_controls(controls=wells.controls, well_rows=well_rows, labels=("guide rate",))
            if is_logging_changes()
            else None
        )
        values = as_list(self.guide_rates, count=len(self.well_names), field_name="guide_rates")
        wells.controls.set_guide_rate(well_row=well_rows, value=np.asarray(values, dtype=float))  # type: ignore[arg-type]
        if before is not None:
            log_control_changes(
                controls=wells.controls,
                well_rows=well_rows,
                names=self.well_names,
                before=before,
                unit_system=model.unit_system,
                context=context,
            )
        return model


RATE_ARRAYS: dict[tuple[RateQuantity, Boolean], str] = {
    (RateQuantity.OIL, False): "oil_rates",
    (RateQuantity.WATER, False): "water_rates",
    (RateQuantity.GAS, False): "gas_rates",
    (RateQuantity.OIL, True): "surface_oil_rates",
    (RateQuantity.WATER, True): "surface_water_rates",
    (RateQuantity.GAS, True): "surface_gas_rates",
}
"""Maps a `(quantity, surface)` pair to the `WellsWorkspace` array it reads from."""


def get_well_rate_arrays(
    *, model: "CompiledBlackOilModel", context: ScheduleContext, well_name: str, caller: str
) -> tuple[Integer, "WellsWorkspace"]:
    """
    Returns the well's row and the workspace's well arrays, for an event that reads solved rates.

    :param model: The model being scheduled against.
    :param context: The current moment's context.
    :param well_name: The well to read.
    :param caller: The reading event's name, for the error message.
    :returns: `(well_row, workspace.wells)`.
    :raises ValidationError: If `context.extra` has no `SimulationWorkspace` under `"workspace"`.
    """
    from bores.simulation.case.workspace import SimulationWorkspace

    workspace = context.extra.get("workspace")
    if not isinstance(workspace, SimulationWorkspace):
        raise ValidationError(
            f"{caller} needs key 'workspace' in `context.extra`, with a `SimulationWorkspace` "
            f"value, to read the rates of well {well_name!r}, but got {workspace!r}."
        )
    well_row, _ = resolve_well(model=model, well_name=well_name)
    return well_row, workspace.wells


@attrs.frozen(kw_only=True, slots=True)
class RateThreshold(ThresholdEvent["CompiledBlackOilModel"]):
    """Fires when a well's phase rate, from the latest solve, satisfies `op` against `threshold`."""

    well_name: str
    """The well to watch."""

    quantity: RateQuantity
    """Which rate to watch: `OIL`, `WATER`, `GAS`, or `LIQUID` (oil plus water)."""

    surface: Boolean = False
    """Surface-condition rate if `True`, reservoir-condition otherwise."""

    def get_value(self, *, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Reads the well's own current rate from the workspace.

        :param model: The model being scheduled against.
        :param context: The current moment's context.
        :returns: The well's current rate for `quantity`/`surface`.
        :raises ValidationError: If `context.extra` has no `workspace`, or if `quantity`/`surface`
            isn't supported.
        """
        well_row, wells = get_well_rate_arrays(
            model=model, context=context, well_name=self.well_name, caller=type(self).__name__
        )
        if self.quantity == RateQuantity.LIQUID:
            names = [
                RATE_ARRAYS[RateQuantity.OIL, self.surface],
                RATE_ARRAYS[RateQuantity.WATER, self.surface],
            ]
            return sum(getattr(wells, name)[well_row] for name in names)
        array_name = RATE_ARRAYS.get((self.quantity, self.surface))
        if array_name is None:
            raise ValidationError(
                f"{type(self).__name__} doesn't support `quantity={self.quantity!r}`, "
                f"surface={self.surface!r}."
            )
        return getattr(wells, array_name)[well_row]


@attrs.frozen(kw_only=True, slots=True)
class WaterCutThreshold(ThresholdEvent["CompiledBlackOilModel"]):
    """Fires when a well's surface water cut, from the latest solve, satisfies `op` against `threshold`."""

    well_name: str
    """The well to watch."""

    def get_value(self, *, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Reads the well's water cut: surface water rate over surface liquid rate.

        :param model: The model being scheduled against.
        :param context: The current moment's context.
        :returns: The water cut, `0` when the well produces no liquid.
        """
        well_row, wells = get_well_rate_arrays(
            model=model,
            context=context,
            well_name=self.well_name,
            caller=type(self).__name__,
        )
        oil_rate = wells.surface_oil_rates[well_row]
        water_rate = wells.surface_water_rates[well_row]
        liquid_rate = oil_rate + water_rate
        return water_rate / liquid_rate if liquid_rate > 0.0 else 0.0


@attrs.frozen(kw_only=True, slots=True)
class GasOilRatioThreshold(ThresholdEvent["CompiledBlackOilModel"]):
    """Fires when a well's surface gas-oil ratio, from the latest solve, satisfies `op` against `threshold`."""

    well_name: str
    """The well to watch."""

    def get_value(self, *, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Reads the well's gas-oil ratio: surface gas rate over surface oil rate.

        :param model: The model being scheduled against.
        :param context: The current moment's context.
        :returns: The gas-oil ratio, infinite for gas with no oil, `0` for neither.
        """
        well_row, wells = get_well_rate_arrays(
            model=model,
            context=context,
            well_name=self.well_name,
            caller=type(self).__name__,
        )
        oil_rate = wells.surface_oil_rates[well_row]
        gas_rate = wells.surface_gas_rates[well_row]
        if oil_rate > 0.0:
            return gas_rate / oil_rate
        return float("inf") if gas_rate > 0.0 else 0.0


@attrs.frozen(kw_only=True, slots=True)
class SetWellLift(WellAction):
    """
    Changes a well's VFP table, artificial lift quantity (ALQ) and efficiency factor.

    Each setting that is `None` is left as it is. A deck `WLIFT` record loads as one of these,
    and so do the lift items of a `WCONPROD` or `WCONINJE` reissue.
    """

    well_name: str
    """The well to act on."""

    vfp_table: Integer | None = None
    """The VFP table number to switch to, or `0` for no table. `None` keeps the current table."""

    artificial_lift_quantity: Number | None = None
    """
    The ALQ to operate at, in the units of the table's ALQ axis. Producers only. `None`
    keeps the current value.
    """

    efficiency_factor: Number | None = None
    """The well's new efficiency factor, in `(0, 1]`. `None` keeps the current value."""

    def __call__(
        self, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> "CompiledBlackOilModel":
        """
        Applies the lift settings that were given.

        :param model: The model to change.
        :param context: The current moment's context, for the log.
        :returns: `model`, with the well's lift settings patched.
        :raises ValidationError: If an ALQ is given for an injector, or a value is invalid.
        """
        well_row, wells = resolve_well(model=model, well_name=self.well_name)
        controls = wells.controls
        lift_labels = ("VFP table", "artificial lift quantity", "efficiency factor")
        well_rows = np.asarray([well_row], dtype=np.intp)
        before = (
            read_controls(controls=controls, well_rows=well_rows, labels=lift_labels)  # type: ignore[arg-type]
            if is_logging_changes()
            else None
        )
        if (
            self.artificial_lift_quantity is not None
            and controls.well_kinds[well_row] == INJECTOR_KIND
        ):
            raise ValidationError(
                f"{type(self).__name__}: well {self.well_name!r} is an injector, which has no "
                "artificial lift quantity."
            )
        if self.artificial_lift_quantity is not None and not (
            np.isfinite(self.artificial_lift_quantity) and self.artificial_lift_quantity >= 0.0
        ):
            raise ValidationError(
                f"{type(self).__name__}: the artificial lift quantity must be finite and "
                f"non-negative; got {self.artificial_lift_quantity}."
            )
        if self.vfp_table is not None and self.vfp_table < 0:
            raise ValidationError(
                f"{type(self).__name__}: the VFP table number must be `0` (no table) or "
                f"positive; got {self.vfp_table}."
            )
        if self.efficiency_factor is not None and not (0.0 < self.efficiency_factor <= 1.0):
            raise ValidationError(
                f"{type(self).__name__}: the efficiency factor must be in (0, 1]; got "
                f"{self.efficiency_factor}."
            )

        if self.vfp_table is not None:
            controls.set_vfp_table_number(
                well_row=well_row, value=UNSET_INT if self.vfp_table == 0 else self.vfp_table
            )
        if self.artificial_lift_quantity is not None:
            controls.set_artificial_lift_quantity(
                well_row=well_row, value=self.artificial_lift_quantity
            )
        if self.efficiency_factor is not None:
            controls.set_efficiency_factor(well_row=well_row, value=self.efficiency_factor)

        if before is not None:
            log_control_changes(
                controls=controls,
                well_rows=well_rows,  # type: ignore[arg-type]
                names=(self.well_name,),
                before=before,
                unit_system=model.unit_system,
                context=context,
            )
        return model


def iter_actions(action: Action) -> typing.Iterator[Action]:
    """
    Yields every action an action consists of, looking inside any `RunSequence`.

    :param action: An action, which may be a `RunSequence` of others.
    :returns: Every action it consists of, looking inside any `RunSequence`.
    """
    if isinstance(action, RunSequence):
        for inner in action.actions:
            yield from iter_actions(inner)
    else:
        yield action


def check_vfp_references(*, well_system: "WellSystem", schedule: "Schedule | None" = None) -> None:
    """
    Checks, before a run, that every VFP table number a well uses exists.

    A well uses a table number from its own control and from every `SetWellLift` in the
    schedule that names it. Wells whose tubing performance is not a collection of VFP tables
    are skipped, since they never look a table up. A table number is looked up among the
    producer or the injector tables, according to the well's kind.

    :param well_system: The wells, their controls and their tubing performance.
    :param schedule: The run's schedule, if it has one.
    :raises ValidationError: Listing every table number that is not found, with where it comes from.
    """
    references: dict[str, list[tuple[Integer, str]]] = {name: [] for name in well_system.wells}
    for name in references:
        control = well_system.well_controls.get(name)
        number = getattr(control, "vfp_table", None)
        if number:
            references[name].append((number, "its initial control"))

    if schedule is not None:
        for item in schedule.items:
            for action in iter_actions(item.action):
                if (
                    isinstance(action, SetWellLift)
                    and action.vfp_table
                    and action.well_name in references
                ):
                    references[action.well_name].append((
                        action.vfp_table,
                        f"schedule item {item.name!r}",
                    ))

    missing = []
    for name, numbers in references.items():
        tubing_performance = well_system.get_tubing_performance(name)
        if not isinstance(tubing_performance, VFPTables):
            continue

        well = well_system.wells[name]
        tables = tubing_performance.injectors if well.is_injector else tubing_performance.producers
        kind = "injector" if well.is_injector else "producer"
        missing.extend(
            f"well {name!r} ({kind}) uses VFP table {number} from {source}"
            for number, source in numbers
            if number not in tables
        )
    if missing:
        raise ValidationError(
            "These VFP tables are not defined for the wells that use them: "
            + "; ".join(missing)
            + "."
        )


def check_thp_references(*, well_system: "WellSystem", schedule: "Schedule | None" = None) -> None:
    """
    Checks, before a run, that every well a schedule puts under a tubing head pressure control, or
    gives a tubing head pressure limit, has a way to find a tubing head pressure.

    A well has one if its tubing performance is a wellbore model or a collection of VFP tables.
    Whether a collection holds the table the well names is `check_vfp_references`'s concern.

    :param well_system: The wells, their controls and their tubing performance.
    :param schedule: The run's schedule, if it has one.
    :raises ValidationError: Listing every well that is asked for a tubing head pressure and has
        no tubing performance, with where the ask comes from.
    """
    if schedule is None:
        return

    asks: list[tuple[str, str]] = []
    for item in schedule.items:
        for action in iter_actions(item.action):
            if isinstance(action, SetWellControls):
                modes = as_list(action.mode, count=len(action.well_names), field_name="mode")
                asks.extend(
                    (name, f"schedule item {item.name!r} (control)")
                    for name, mode in zip(action.well_names, modes, strict=True)
                    if mode in (ProducerControlMode.THP, InjectorControlMode.THP)
                )
            elif isinstance(action, SetLimits):
                has_value = action.min_values is not None or action.max_values is not None
                if has_value and LimitKind.THP in action.kinds:
                    asks.extend(
                        (name, f"schedule item {item.name!r} (limit)")
                        for name in action.well_names
                    )

    missing = [
        f"well {name!r} is asked for a tubing head pressure by {source}"
        for name, source in asks
        if name in well_system.wells and well_system.get_tubing_performance(name) is None
    ]
    if missing:
        raise ValidationError(
            "These wells have neither a `WellBoreModel` nor VFP tables to find a tubing head "
            "pressure with: " + "; ".join(missing) + "."
        )
