"""
The debug log of what a run changed: one `DEBUG` line for each change a schedule action, an economic
limit or a group limit made to the wells, the reservoir or the run, with the values before and
after, the time and what triggered it.

Every action calls one `log_*` function of this module, behind one `is_logging_changes()` check, so
that nothing is read, copied or formatted while the logger is above `DEBUG`.
"""

import collections.abc
import contextvars
import enum
import logging
import math
import typing

from bores.logs import log_event
from bores.types import Boolean, Integer, Number, UnitSystem
from bores.units import TIME_UNIT_PER_UNIT_SYSTEM

__all__ = [
    "MAX_NAMES_LISTED",
    "FieldChange",
    "QuantityKind",
    "describe_change",
    "format_value",
    "is_logging_changes",
    "list_names",
    "log_change",
    "log_changed_targets",
    "log_target_changes",
    "reset_trigger",
    "set_trigger",
    "time_label",
    "unit_label",
]

logger = logging.getLogger(__name__)

MAX_NAMES_LISTED: Integer = 3
"""How many wells, groups, cells or pairs of regions a line of this log names before it says `...`."""

trigger: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "bores_change_trigger", default=None
)
"""The name of the schedule item whose action is running, set only while the log is on."""


class QuantityKind(enum.Enum):
    """The kinds of quantity whose unit a line of this log states."""

    PRESSURE = "pressure"
    """A pressure."""

    LIQUID_RATE = "liquid_rate"
    """A surface rate of oil or water."""

    GAS_RATE = "gas_rate"
    """A surface rate of gas."""

    RESERVOIR_RATE = "reservoir_rate"
    """A reservoir volume rate."""


UNIT_LABELS: dict[UnitSystem, dict[QuantityKind, str]] = {
    UnitSystem.FIELD: {
        QuantityKind.PRESSURE: "psia",
        QuantityKind.LIQUID_RATE: "STB/d",
        QuantityKind.GAS_RATE: "scf/d",
        QuantityKind.RESERVOIR_RATE: "ft3/d",
    },
    UnitSystem.METRIC: {
        QuantityKind.PRESSURE: "bar",
        QuantityKind.LIQUID_RATE: "Sm3/d",
        QuantityKind.GAS_RATE: "Sm3/d",
        QuantityKind.RESERVOIR_RATE: "m3/d",
    },
    UnitSystem.LAB: {
        QuantityKind.PRESSURE: "atm",
        QuantityKind.LIQUID_RATE: "scc/hr",
        QuantityKind.GAS_RATE: "scc/hr",
        QuantityKind.RESERVOIR_RATE: "cc/hr",
    },
    UnitSystem.SI: {
        QuantityKind.PRESSURE: "Pa",
        QuantityKind.LIQUID_RATE: "m3/s",
        QuantityKind.GAS_RATE: "m3/s",
        QuantityKind.RESERVOIR_RATE: "m3/s",
    },
}
"""The label of each kind of quantity in the unit a model of each unit system holds it in."""

TIME_LABELS: dict[str, str] = {"days": "d", "hours": "hr", "seconds": "s"}
"""The short label of each time unit a unit system's clock runs in."""


class FieldChange(typing.NamedTuple):
    """One field of a set of targets, as it was before and as it is after an action."""

    before: typing.Sequence[object]
    """The value of the field for each target before, in the order of the targets."""

    after: typing.Sequence[object]
    """The value of the field for each target after, in the order of the targets."""

    unit: str | typing.Sequence[str] = ""
    """The unit of the values: one for all of them, or one for each target."""


def is_logging_changes() -> Boolean:
    """
    :returns: Whether this log is on (`DEBUG`), which a caller asks once before it reads any value
        it would only log.
    """
    return logger.isEnabledFor(logging.DEBUG)


def unit_label(*, quantity: QuantityKind, unit_system: UnitSystem) -> str:
    """
    :param quantity: The kind of quantity.
    :param unit_system: The unit system the model holds the quantity in.
    :returns: The label of its unit, such as `"psia"`.
    """
    return UNIT_LABELS[unit_system][quantity]


def set_trigger(name: str) -> contextvars.Token[str | None]:
    """
    Records which schedule item is firing, so that the lines its action logs name it.

    :param name: The name of the schedule item.
    :returns: The token to give `reset_trigger`.
    """
    return trigger.set(name)


def reset_trigger(token: contextvars.Token[str | None]) -> None:
    """
    Forgets the schedule item that was firing.

    :param token: What `set_trigger` returned.
    """
    trigger.reset(token)


def list_names(names: typing.Sequence[str]) -> str:
    """
    :param names: The names of wells, groups or anything else.
    :returns: The first `MAX_NAMES_LISTED` of them, followed by `...` if there are more.
    """
    shown = ", ".join(names[:MAX_NAMES_LISTED])
    return f"{shown}, ..." if len(names) > MAX_NAMES_LISTED else shown


def format_value(value: object, unit: str = "") -> str:
    """
    :param value: A number, a name, an enumeration member, a flag or `None`.
    :param unit: The unit to follow a number with.
    :returns: The value as a line of the log shows it: `none` for `None` and for NaN, an
        enumeration member by its name, a number in `%g` form with its unit.
    """
    if value is None:
        return "none"
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) or hasattr(value, "item"):
        number = float(value)  # type: ignore[arg-type]
        if math.isnan(number):
            return "none"
        return f"{number:g} {unit}".rstrip()
    return str(value)


def has_changed(before: object, after: object) -> Boolean:
    """
    :param before: A value before.
    :param after: The value after.
    :returns: Whether they differ, two NaN or two `None` counting as equal.
    """
    if before is None or after is None:
        return before is not after

    try:
        if math.isnan(before) and math.isnan(after):  # type: ignore[arg-type]
            return False
    except TypeError:
        pass
    return before != after


def describe_change(*, label: str, before: object, after: object, unit: str = "") -> str | None:
    """
    :param label: The name of the field.
    :param before: Its value before.
    :param after: Its value after.
    :param unit: The unit of the values.
    :returns: Such as `"target rate 500 STB/d -> 1000 STB/d"`, or `None` if it did not change.
    """
    if not has_changed(before, after):
        return None
    return f"{label} {format_value(before, unit)} -> {format_value(after, unit)}"


def log_change(
    *, subject: str, change: str, time: Number, time_unit: str, cause: str | None = None
) -> None:
    """
    Logs one change at `DEBUG`: what it was done to, what changed, when, and what triggered it.

    :param subject: What changed, such as `"Well PROD"`.
    :param change: What happened to it, such as `"control BHP -> ORAT"`.
    :param time: The simulation time of the change.
    :param time_unit: The label of the unit of `time`.
    :param cause: What triggered the change, such as `"an economic limit (WCUT 0.91 > 0.9)"`. The
        schedule item that is firing if not given and one is.
    """
    if not logger.isEnabledFor(logging.DEBUG):
        return

    if cause is None:
        item = trigger.get()
        cause = None if item is None else f"schedule item {item!r}"
    log_event(
        logger,
        logging.DEBUG,
        "run_change",
        "%s %s%s at t=%g %s.",
        subject,
        change,
        "" if cause is None else f" by {cause}",
        time,
        time_unit,
        subject=subject,
        change=change,
        time=time,
        time_unit=time_unit,
        cause=cause,
    )


def time_label(unit_system: UnitSystem) -> str:
    """
    :param unit_system: The unit system a schedule runs in.
    :returns: The short label of its time unit.
    """
    return TIME_LABELS[TIME_UNIT_PER_UNIT_SYSTEM[unit_system]]


def log_target_changes(
    *,
    kind: str,
    names: typing.Sequence[str],
    fields: collections.abc.Mapping[str, FieldChange],
    time: Number,
    time_unit: str,
    cause: str | None = None,
) -> None:
    """
    Logs the fields that differ between before and after, for each of a set of targets. A target
    with no field changed has no line. Up to `MAX_NAMES_LISTED` targets get a line each, with
    each field that changed from its value before to its value after. More than that get one
    line, with the count, the first names, the fields and the first target's values.

    :param kind: What the targets are, such as `"Well"` or `"Group"`.
    :param names: The name of each target.
    :param fields: For each field, by its label, its values before and after, one for each
        target.
    :param time: The simulation time of the change.
    :param time_unit: The label of the unit of `time`.
    :param cause: What triggered the change, if it was not a schedule item.
    """
    changed: list[tuple[str, list[str]]] = []
    for index, name in enumerate(names):
        parts: list[str] = []
        for label, change in fields.items():
            unit = change.unit if isinstance(change.unit, str) else change.unit[index]
            part = describe_change(
                label=label,
                before=change.before[index],
                after=change.after[index],
                unit=unit,
            )
            if part is not None:
                parts.append(part)
        if parts:
            changed.append((name, parts))

    log_changed_targets(
        kind=kind,
        changed=changed,
        time=time,
        time_unit=time_unit,
        cause=cause,
    )


def log_changed_targets(
    *,
    kind: str,
    changed: typing.Sequence[tuple[str, typing.Sequence[str]]],
    time: Number,
    time_unit: str,
    cause: str | None = None,
) -> None:
    """
    Logs targets whose changes are already described: a line each up to `MAX_NAMES_LISTED`, and
    one line with the count, the first names and the first target's changes for more.

    :param kind: What the targets are, such as `"Well"`.
    :param changed: The name of each target that changed with the description of each of its
        changes. Nothing is logged for none.
    :param time: The simulation time of the change.
    :param time_unit: The label of the unit of `time`.
    :param cause: What triggered the change, if it was not a schedule item.
    """
    changed = [target for target in changed if target[1]]
    if not changed:
        return

    if len(changed) <= MAX_NAMES_LISTED:
        for name, parts in changed:
            log_change(
                subject=f"{kind} {name}",
                change="; ".join(parts),
                time=time,
                time_unit=time_unit,
                cause=cause,
            )
        return

    first_name, first_parts = changed[0]
    log_change(
        subject=f"{len(changed)} {kind.lower()}s ({list_names([name for name, _ in changed])})",
        change=f"changed; for {first_name}: {'; '.join(first_parts)}",
        time=time,
        time_unit=time_unit,
        cause=cause,
    )
