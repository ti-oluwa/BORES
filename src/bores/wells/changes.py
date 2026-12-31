"""
Readers and loggers for the debug log of the changes that schedule actions make to wells and groups.

An action reads what it will change before it changes it, only if `is_logging_changes()`, and logs
what differs afterwards, with the values before and after. See `bores.schedule.changes`.
"""

import collections
import typing

import numpy as np

from bores.grids.base import Grid
from bores.schedule.base import ScheduleContext
from bores.schedule.changes import (
    MAX_NAMES_LISTED,
    FieldChange,
    QuantityKind,
    describe_change,
    log_changed_targets,
    log_target_changes,
    time_label,
    unit_label,
)
from bores.types import FluidPhase, IntArray, Integer, NumberArray, OneDimension, UnitSystem
from bores.wells.controls import (
    EconomicQuantity,
    InjectorControlMode,
    ProducerControlMode,
    RateQuantity,
)
from bores.wells.runtime.compile import (
    FLUID_PHASE_FROM_TAG,
    UNSET_INT,
    CompiledGroupControls,
    CompiledGroupLimits,
    CompiledLimits,
    CompiledPerforations,
    CompiledWellControls,
    CompiledWellSystem,
    GroupInjectorControlModeTag,
    GroupKind,
    GroupProducerControlModeTag,
    LimitKind,
)

__all__ = [
    "CONTROL_LABELS",
    "log_connection_changes",
    "log_control_changes",
    "log_group_control_changes",
    "log_group_limit_changes",
    "log_limit_changes",
    "log_status_changes",
    "read_connection_column",
    "read_controls",
    "read_group_controls",
    "read_group_limit",
    "read_limits",
    "read_statuses",
]

CONTROL_LABELS: tuple[str, ...] = (
    "control",
    "target rate",
    "target BHP",
    "target THP",
    "injected phase",
    "efficiency factor",
    "guide rate",
    "VFP table",
    "artificial lift quantity",
)
"""Every field of a well's control that the log can state, by its label."""

RESERVOIR_RATE_MODES = frozenset({
    ProducerControlMode.RESERVOIR_VOLUME_RATE,
    ProducerControlMode.HISTORY_RESERVOIR_VOLUME_RATE,
    InjectorControlMode.RESERVOIR_VOLUME_RATE,
})
"""The control modes whose target rate is a reservoir volume rate."""

Column = IntArray[OneDimension] | NumberArray[OneDimension]
"""One column of the compiled connections, for the connections of one well."""

PRESSURE_LABELS = frozenset({"target BHP", "target THP"})
"""The labels of the fields that are pressures."""


def to_list(values: object) -> list[object]:
    """
    :param values: An array or a list.
    :returns: The values as a list of Python values.
    """
    return values.tolist() if isinstance(values, np.ndarray) else list(values)  # type: ignore[call-overload]


def read_controls(
    *,
    controls: CompiledWellControls,
    well_rows: IntArray[OneDimension],
    labels: typing.Iterable[str],
) -> dict[str, list[typing.Any]]:
    """
    Reads fields of the controls of wells, for the log.

    :param controls: The compiled controls.
    :param well_rows: The wells' rows.
    :param labels: The fields to read, from `CONTROL_LABELS`.
    :returns: Each field's value for each well, a field that is unset as `None`.
    """
    values: dict[str, list[typing.Any]] = {}
    for label in labels:
        if label == "control":
            values[label] = list(controls.get_control_mode(well_row=well_rows))
        elif label == "target rate":
            values[label] = to_list(controls.get_target_rate(well_row=well_rows))
        elif label == "target BHP":
            values[label] = to_list(controls.get_target_bhp(well_row=well_rows))
        elif label == "target THP":
            values[label] = to_list(controls.get_target_thp(well_row=well_rows))
        elif label == "injected phase":
            values[label] = list(controls.get_injected_phase(well_row=well_rows))
        elif label == "efficiency factor":
            values[label] = to_list(controls.get_efficiency_factor(well_row=well_rows))
        elif label == "guide rate":
            values[label] = to_list(controls.get_guide_rate(well_row=well_rows))
        elif label == "VFP table":
            values[label] = [
                None if number == UNSET_INT else number
                for number in to_list(controls.get_vfp_table_number(well_row=well_rows))
            ]
        elif label == "artificial lift quantity":
            values[label] = to_list(controls.get_artificial_lift_quantity(well_row=well_rows))
    return values


def get_rate_unit(
    *,
    mode: ProducerControlMode | InjectorControlMode,
    phase: FluidPhase | None,
    unit_system: UnitSystem,
) -> str:
    """
    :param mode: A well's control mode.
    :param phase: The phase it injects, `None` for a producer.
    :param unit_system: The model's unit system.
    :returns: The unit of the well's target rate, which the mode and the phase decide.
    """
    if mode in RESERVOIR_RATE_MODES:
        kind = QuantityKind.RESERVOIR_RATE
    elif mode is ProducerControlMode.GAS_RATE or (
        mode is InjectorControlMode.RATE and phase is FluidPhase.GAS
    ):
        kind = QuantityKind.GAS_RATE
    else:
        kind = QuantityKind.LIQUID_RATE
    return unit_label(quantity=kind, unit_system=unit_system)


def log_control_changes(
    *,
    controls: CompiledWellControls,
    well_rows: IntArray[OneDimension],
    names: typing.Sequence[str],
    before: dict[str, list[object]],
    unit_system: UnitSystem,
    context: ScheduleContext,
) -> None:
    """
    Logs how the fields read before differ from what they are now.

    :param controls: The compiled controls, after the change.
    :param well_rows: The wells' rows.
    :param names: The wells' names.
    :param before: What `read_controls` returned before the change.
    :param unit_system: The model's unit system.
    :param context: The moment the action fired, for the time.
    """
    after = read_controls(controls=controls, well_rows=well_rows, labels=before)
    pressure = unit_label(quantity=QuantityKind.PRESSURE, unit_system=unit_system)
    rate_units = [
        get_rate_unit(mode=mode, phase=phase, unit_system=unit_system)  # type: ignore[arg-type]
        for mode, phase in zip(
            controls.get_control_mode(well_row=well_rows),
            controls.get_injected_phase(well_row=well_rows),
            strict=True,
        )
    ]
    fields = {
        label: FieldChange(
            before=before[label],
            after=after[label],
            unit=pressure
            if label in PRESSURE_LABELS
            else (rate_units if label == "target rate" else ""),
        )
        for label in before
    }
    log_target_changes(
        kind="Well",
        names=names,
        fields=fields,
        time=context.time,
        time_unit=time_label(context.unit_system),
    )


def read_statuses(
    *, wells: CompiledWellSystem, well_rows: IntArray[OneDimension], label: str
) -> list[object]:
    """
    Reads the statuses of wells.

    :param wells: The compiled wells.
    :param well_rows: The wells' rows.
    :param label: `"open status"` or `"schedule status"`.
    :returns: The status of each well.
    """
    if label == "open status":
        return list(wells.get_open_status(well_row=well_rows))
    return list(wells.get_schedule_status(well_row=well_rows))


def log_status_changes(
    *,
    wells: CompiledWellSystem,
    well_rows: IntArray[OneDimension],
    names: typing.Sequence[str],
    label: str,
    before: list[object],
    context: ScheduleContext,
) -> None:
    """
    Logs the wells whose status is not what it was.

    :param wells: The compiled wells, after the change.
    :param well_rows: The wells' rows.
    :param names: The wells' names.
    :param label: `"open status"` or `"schedule status"`.
    :param before: What `read_statuses` returned before the change.
    :param context: The moment the action fired, for the time.
    """
    log_target_changes(
        kind="Well",
        names=names,
        fields={
            label: FieldChange(
                before=before, after=read_statuses(wells=wells, well_rows=well_rows, label=label)
            )
        },
        time=context.time,
        time_unit=time_label(context.unit_system),
    )


def read_connection_column(
    *, perforations: CompiledPerforations, well_rows: IntArray[OneDimension], column: str
) -> list[Column]:
    """
    Copies one column of the connections of each well.

    :param perforations: The compiled perforations.
    :param well_rows: The wells' rows.
    :param column: The name of the column, such as `"completion_statuses"` or `"well_indices"`.
    :returns: The column's copy for each well's connections, in the order of the wells.
    """
    data = getattr(perforations, column)
    columns = []
    for well_row in well_rows:
        rows = perforations.connection_rows(well_row=int(well_row))
        columns.append(data[rows.start : rows.stop].copy())
    return columns


def describe_cells(*, cells: typing.Sequence[Integer], grid: Grid) -> str:
    """
    :param cells: Flat cell indices.
    :param grid: The grid, which turns them into positions.
    :returns: The first `MAX_NAMES_LISTED` as 1-based `(i,j,k)`, with `...` if there are more,
        or as the flat index where the grid cannot say.
    """
    shown = []
    for cell in cells[:MAX_NAMES_LISTED]:
        try:
            i, j, k = grid.ijk_index(int(cell))
            shown.append(f"({i + 1},{j + 1},{k + 1})")
        except Exception:
            shown.append(str(int(cell)))
    return ", ".join(shown) + (", ..." if len(cells) > MAX_NAMES_LISTED else "")


def log_connection_changes(
    *,
    perforations: CompiledPerforations,
    well_rows: IntArray[OneDimension],
    names: typing.Sequence[str],
    column: str,
    label: str,
    before: list[Column],
    meanings: dict[int, str] | None,
    grid: Grid,
    context: ScheduleContext,
) -> None:
    """
    Logs, for each well, how many of its connections changed and from what to what.

    :param perforations: The compiled perforations, after the change.
    :param well_rows: The wells' rows.
    :param names: The wells' names.
    :param column: The column that changed, as `read_connection_column` takes it.
    :param label: What the column is called in the log, such as `"open status"`.
    :param before: What `read_connection_column` returned before the change.
    :param meanings: What each value of a status column means, such as `{1: "OPEN", 0: "SHUT"}`.
        `None` for a column of numbers, whose change is stated as the factor and the total.
    :param grid: The grid, to name the cells.
    :param context: The moment the action fired, for the time.
    """
    after = read_connection_column(perforations=perforations, well_rows=well_rows, column=column)
    changed: list[tuple[str, list[str]]] = []
    for name, well_row, old, new in zip(names, well_rows, before, after, strict=True):
        differs = (old != new).nonzero()[0]
        if differs.size == 0:
            continue

        offset = perforations.connection_rows(well_row=int(well_row)).start
        cells = perforations.cell_indices[differs + offset].tolist()
        if meanings is None:
            description = (
                f"{label} total {float(old[differs].sum()):g} -> {float(new[differs].sum()):g} "
                f"over {differs.size} connection(s) (cells {describe_cells(cells=cells, grid=grid)})"
            )
        else:
            transitions = collections.Counter(
                (meanings[int(a)], meanings[int(b)])
                for a, b in zip(old[differs], new[differs], strict=True)
            )
            moved = ", ".join(f"{count} {a} -> {b}" for (a, b), count in transitions.items())
            description = f"{label} {moved} (cells {describe_cells(cells=cells, grid=grid)})"
        changed.append((name, [description]))

    log_changed_targets(
        kind="Well",
        changed=changed,
        time=context.time,
        time_unit=time_label(context.unit_system),
    )


def limit_unit(
    *, kind: LimitKind, quantity: RateQuantity | EconomicQuantity | None, unit_system: UnitSystem
) -> str:
    """
    :param kind: The kind of a limit.
    :param quantity: Its quantity, if it has one.
    :param unit_system: The model's unit system.
    :returns: The unit of the limit's values, empty where they are ratios or have none.
    """
    if kind in (LimitKind.BHP, LimitKind.THP, LimitKind.DRAWDOWN):
        return unit_label(quantity=QuantityKind.PRESSURE, unit_system=unit_system)

    if quantity in (
        RateQuantity.OIL,
        RateQuantity.WATER,
        EconomicQuantity.OIL_RATE,
        EconomicQuantity.LIQUID_INJECTION_RATE,
    ):
        return unit_label(quantity=QuantityKind.LIQUID_RATE, unit_system=unit_system)

    if quantity in (
        RateQuantity.GAS,
        EconomicQuantity.GAS_RATE,
        EconomicQuantity.GAS_INJECTION_RATE,
    ):
        return unit_label(quantity=QuantityKind.GAS_RATE, unit_system=unit_system)
    return ""


def read_limits(
    *, limits: CompiledLimits, well_rows: IntArray[OneDimension]
) -> dict[int, tuple[object, ...]]:
    """
    Reads the limits of wells.

    :param limits: The compiled limits.
    :param well_rows: The wells' rows.
    :returns: For each limit row of each well, its floor, ceiling, workover action and end-run
        flag, the floor and ceiling `None` where unset.
    """
    values: dict[int, tuple[object, ...]] = {}
    for well_row in well_rows:
        for row in limits.limit_rows(well_row=int(well_row)):
            values[row] = (
                limits.get_min_value(row=row),
                limits.get_max_value(row=row),
                limits.get_workover_action(row=row),
                limits.get_end_run(row=row),
            )
    return values


def log_limit_changes(
    *,
    limits: CompiledLimits,
    well_rows: IntArray[OneDimension],
    names: typing.Sequence[str],
    before: dict[int, tuple[object, ...]],
    unit_system: UnitSystem,
    context: ScheduleContext,
) -> None:
    """
    Logs how each limit of the wells that was read before differs from what it is now.

    :param limits: The compiled limits, after the change.
    :param well_rows: The wells' rows.
    :param names: The wells' names.
    :param before: What `read_limits` returned before the change.
    :param unit_system: The model's unit system.
    :param context: The moment the action fired, for the time.
    """
    after = read_limits(limits=limits, well_rows=well_rows)
    labels = ("floor", "ceiling", "workover action", "end run")
    changed: list[tuple[str, list[str]]] = []
    for name, well_row in zip(names, well_rows, strict=True):
        for row in limits.limit_rows(well_row=int(well_row)):
            kind = limits.get_kind(row=row)
            quantity = limits.get_quantity(row=row)
            unit = limit_unit(kind=kind, quantity=quantity, unit_system=unit_system)
            parts = [
                part
                for label, old, new in zip(labels, before[row], after[row], strict=True)
                if (part := describe_change(label=label, before=old, after=new, unit=unit))
            ]
            if parts:
                limit_name = kind.name if quantity is None else f"{kind.name} {quantity.name}"
                changed.append((f"{name} {limit_name} limit", parts))

    log_changed_targets(
        kind="Well",
        changed=changed,
        time=context.time,
        time_unit=time_label(context.unit_system),
    )


def read_group_limit(*, limits: CompiledGroupLimits, row: Integer) -> tuple[object, ...]:
    """
    Reads one limit of a group.

    :param limits: The compiled group limits.
    :param row: The limit's row.
    :returns: Its floor, ceiling, workover action tag and end-run flag, `None` where unset.
    """
    minimum = limits.min_values[row]
    maximum = limits.max_values[row]
    return (
        None if minimum != minimum else minimum,
        None if maximum != maximum else maximum,
        int(limits.workover_actions[row]),
        bool(limits.end_run_flags[row]),
    )


def log_group_limit_changes(
    *,
    group_name: str,
    quantity: EconomicQuantity,
    before: tuple[object, ...],
    after: tuple[object, ...],
    unit_system: UnitSystem,
    context: ScheduleContext,
) -> None:
    """
    Logs how a limit of a group differs from what it was.

    :param group_name: The group's name.
    :param quantity: The limit's quantity.
    :param before: What `read_group_limit` returned before the change.
    :param after: What it returns now.
    :param unit_system: The model's unit system.
    :param context: The moment the action fired, for the time.
    """
    unit = limit_unit(kind=LimitKind.ECONOMIC, quantity=quantity, unit_system=unit_system)
    labels = ("floor", "ceiling", "workover action", "end run")
    log_changed_targets(
        kind="Group",
        changed=[
            (
                f"{group_name} {quantity.name} limit",
                [
                    part
                    for label, old, new in zip(labels, before, after, strict=True)
                    if (part := describe_change(label=label, before=old, after=new, unit=unit))
                ],
            )
        ],
        time=context.time,
        time_unit=time_label(context.unit_system),
    )


def read_group_controls(*, controls: CompiledGroupControls, row: Integer) -> tuple[object, ...]:
    """
    Reads the control of one group.

    :param controls: The compiled group controls.
    :param row: The group's row.
    :returns: Its mode, target rate (`None` if unset) and injected phase (`None` if unset).
    """
    tags = (
        GroupInjectorControlModeTag
        if controls.group_kinds[row] == GroupKind.INJECTOR
        else GroupProducerControlModeTag
    )
    rate = controls.target_rates[row]
    phase = int(controls.injected_phases[row])
    return (
        tags(int(controls.control_modes[row])).name,
        None if rate != rate else rate,
        None if phase == UNSET_INT else FLUID_PHASE_FROM_TAG[phase],  # type: ignore[arg-type]
    )


def log_group_control_changes(
    *,
    group_name: str,
    before: tuple[object, ...],
    after: tuple[object, ...],
    unit_system: UnitSystem,
    context: ScheduleContext,
) -> None:
    """
    Logs how the control of a group differs from what it was.

    :param group_name: The group's name.
    :param before: What `read_group_controls` returned before the change.
    :param after: What it returns now.
    :param unit_system: The model's unit system.
    :param context: The moment the action fired, for the time.
    """
    mode = str(after[0])
    rate_unit = unit_label(
        quantity=QuantityKind.GAS_RATE if "GAS" in mode else QuantityKind.LIQUID_RATE,
        unit_system=unit_system,
    )
    labels = ("control", "target rate", "injected phase")
    units = ("", rate_unit, "")
    log_changed_targets(
        kind="Group",
        changed=[
            (
                group_name,
                [
                    part
                    for label, old, new, unit in zip(labels, before, after, units, strict=True)
                    if (part := describe_change(label=label, before=old, after=new, unit=unit))
                ],
            )
        ],
        time=context.time,
        time_unit=time_label(context.unit_system),
    )
