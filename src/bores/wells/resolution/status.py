"""
The outcome codes of resolving and differentiating a well, and what each one means.

Compiled code cannot raise inside a parallel loop: an exception there loses the rest of the
thread's wells. A kernel instead returns one of the integer codes below and writes the numbers
that explain it into a row of `failure_details`. After the pass, `raise_well_failures` turns the
failed rows into the exception and message a one-well-at-a-time solve gives.

This module imports only `numpy` and `bores.errors`, so every kernel module can import it.
"""

import typing

import numpy as np

from bores.errors import BORESError, ValidationError, WellConvergenceError

__all__ = [
    "FAILURES",
    "FIRST_FAILURE_CODE",
    "Failure",
    "format_failure",
    "is_failure",
    "make_failure_error",
    "raise_well_failures",
]

NOT_ATTEMPTED = 0
"""A well the pass did not take: pending, or without a control."""

RESOLVED = 1
"""A well that was resolved."""

SHUT = 2
"""A well that is shut, or has no flowing connection: it flows nothing."""

FIRST_FAILURE_CODE = 10
"""The lowest code that is a failure. Every code below it is an outcome."""

NOT_CONVERGED = 10
"""The connection pressures and rates did not settle."""

BRACKET_NOT_FINITE = 11
"""The pressures to search between are not finite."""

OUTSIDE_VFP_TABLE = 20
"""The bottom-hole pressure does not rise with the tubing head pressure at the well's rates."""

TOO_FEW_THPS = 21
"""The VFP table has a single tubing head pressure, so none can be found from a bottom-hole one."""

MISSING_VFP_TABLE = 22
"""The well names a VFP table that is not there."""

MISSING_TUBING = 30
"""A tubing head pressure is needed, and the well has neither a wellbore model nor a VFP table."""

MISSING_SURFACE_SAMPLE = 31
"""A hydraulics correlation needs the fluids at surface conditions, and none was given."""

MISSING_COLUMN_DENSITY = 32
"""Nothing flows, and nothing gives the density of the column."""

MISSING_SURFACE_DENSITY = 33
"""The surface sample has no density of a phase that flows."""

MISSING_SURFACE_VISCOSITY = 34
"""The surface sample has no viscosity of a phase that flows."""

MISSING_SURFACE_TENSION = 35
"""The surface sample has no surface tension, which a two-phase correlation needs."""

INVALID_TUBING_DIAMETER = 36
"""The inner diameter of the tubing is not positive."""

NO_SATURATION = 37
"""The saturations at a connection sum to zero, so there is no fluid to weigh."""

VISCOSITY_OVERFLOW = 38
"""The viscosity mixture of a correlation overflowed."""

UNKNOWN_CORRELATION = 39
"""The well has a wellbore model whose correlation is not one this build knows."""

NON_FINITE_INPUT = 40
"""A pressure, mobility or gas ratio at a connection is not finite."""

INVALID_VOLUME_FACTOR = 41
"""A formation volume factor at a connection is not finite, or not positive."""

NON_FINITE_RATE = 42
"""A rate of the well is not finite."""

NON_FINITE_PRESSURE = 43
"""A pressure of the well is not finite."""

NON_FINITE_DERIVATIVE = 44
"""A derivative of the well's rates is not finite."""

SINGULAR_SYSTEM = 45
"""The system that gives the derivatives of the well's rates is singular."""

UNKNOWN_CONTROL_MODE = 50
"""The control mode of the well is not one for its kind."""

UNKNOWN_LIMIT_KIND = 51
"""A limit of the well is of a kind that is not known."""

GROUP_NOT_ALLOCATED = 52
"""The well is under group control and its group gave it no target."""

CONNECTION_COUNT_MISMATCH = 53
"""The connections a pass was given for the well are not the connections that flow."""

INVALID_GUIDE_RATES = 60
"""No member of the group has a positive guide rate to share its target by."""

UNEXPECTED_FAILURE = 90
"""A kernel raised where it should not have. It costs the well its solve, and no other."""

STATUS_DTYPE = np.int16
"""The type of a status code."""

NOTICE_RATE_TARGET_MISSED = 1
"""Notice bit: the well did not reach its rate target."""

NOTICE_THP_TARGET_MISSED = 2
"""Notice bit: the well did not reach its tubing head pressure target."""

NOTICE_TABLE_EXTRAPOLATED = 4
"""Notice bit: a VFP table was looked up outside its axes at the well's final rates."""

NOTICE_THP_UNAVAILABLE = 8
"""Notice bit: a tubing head pressure that is only reported could not be found, and is `NaN`."""

DETAIL_COLUMNS = 6
"""How many numbers a failure keeps about itself."""

DETAIL_PRESSURE = 0
"""Detail column: the reference pressure of the solve that failed."""

DETAIL_PREVIOUS_RATE = 1
"""Detail column: the total rate of the iteration before the last."""

DETAIL_LAST_RATE = 2
"""Detail column: the total rate of the last iteration."""

DETAIL_TOLERANCE = 3
"""Detail column: the relative tolerance the solve ran under."""

DETAIL_ITERATIONS = 4
"""Detail column: the iteration limit the solve ran under."""

DETAIL_VALUE = 5
"""Detail column: the value that made a guard fail, when it has one."""

DETAIL_VFP_FLOW = 0
"""Detail column of `OUTSIDE_VFP_TABLE`: the flow rate looked up."""

DETAIL_VFP_WATER_FRACTION = 1
"""Detail column of `OUTSIDE_VFP_TABLE`: the water fraction looked up."""

DETAIL_VFP_GAS_FRACTION = 2
"""Detail column of `OUTSIDE_VFP_TABLE`: the gas fraction looked up."""

DETAIL_VFP_LIFT = 4
"""Detail column of `OUTSIDE_VFP_TABLE`: the artificial lift quantity looked up."""

DETAIL_VFP_TABLE = 5
"""Detail column of `OUTSIDE_VFP_TABLE`: the number of the table."""

MAXIMUM_LISTED_FAILURES = 10
"""How many further failures a message names before it only counts them."""


class Failure(typing.NamedTuple):
    """What a failure code means: the exception it is raised as, and its message."""

    name: str
    """The code's name, for a list of several failures."""

    exception: type[BORESError]
    """The exception class it is raised as."""

    template: str
    """The message, with the names of the details it is filled with in braces."""

    retries: bool
    """Whether the well is solved again at the relaxed tolerance."""


FAILURES: typing.Mapping[int, Failure] = {
    NOT_CONVERGED: Failure(
        name="NOT_CONVERGED",
        exception=WellConvergenceError,
        template=(
            "The connection pressures and rates did not converge in {iterations} iterations at "
            "a reference pressure of {pressure}: on the last iteration the total rate went from "
            "{previous_rate} to {last_rate}, against a relative tolerance of {tolerance}. A "
            "rate high enough that friction or head takes the connection pressures past "
            "reservoir pressure can cause this."
        ),
        retries=True,
    ),
    BRACKET_NOT_FINITE: Failure(
        name="BRACKET_NOT_FINITE",
        exception=WellConvergenceError,
        template=(
            "The pressures to search for the well's bottom-hole pressure between are not finite."
        ),
        retries=False,
    ),
    OUTSIDE_VFP_TABLE: Failure(
        name="OUTSIDE_VFP_TABLE",
        exception=ValidationError,
        template=(
            "VFP table {table}: BHP does not increase strictly with THP at flow rate {flow}, "
            "water fraction {water_fraction}, gas fraction {gas_fraction} and artificial lift "
            "quantity {lift}, so a THP can't be found from a BHP."
        ),
        retries=False,
    ),
    TOO_FEW_THPS: Failure(
        name="TOO_FEW_THPS",
        exception=ValidationError,
        template=("VFP table {table} has a single THP point, so a THP can't be found from a BHP."),
        retries=False,
    ),
    MISSING_VFP_TABLE: Failure(
        name="MISSING_VFP_TABLE",
        exception=ValidationError,
        template="The well names VFP table {table}, which is not there.",
        retries=False,
    ),
    MISSING_TUBING: Failure(
        name="MISSING_TUBING",
        exception=ValidationError,
        template="This well has no `WellBoreModel` or VFP table to find a tubing head pressure with.",
        retries=False,
    ),
    MISSING_SURFACE_SAMPLE: Failure(
        name="MISSING_SURFACE_SAMPLE",
        exception=ValidationError,
        template="A hydraulics correlation needs `surface_sample` to find a tubing head pressure.",
        retries=False,
    ),
    MISSING_COLUMN_DENSITY: Failure(
        name="MISSING_COLUMN_DENSITY",
        exception=ValidationError,
        template=(
            "Nothing flows in the well and its tubing has no known density, so the weight of its "
            "column can't be found."
        ),
        retries=False,
    ),
    MISSING_SURFACE_DENSITY: Failure(
        name="MISSING_SURFACE_DENSITY",
        exception=ValidationError,
        template="Surface mixture density computation needs `density` or `densities`",
        retries=False,
    ),
    MISSING_SURFACE_VISCOSITY: Failure(
        name="MISSING_SURFACE_VISCOSITY",
        exception=ValidationError,
        template="The surface sample has no viscosity of a phase that flows.",
        retries=False,
    ),
    MISSING_SURFACE_TENSION: Failure(
        name="MISSING_SURFACE_TENSION",
        exception=ValidationError,
        template="The surface sample has no surface tension, which a two-phase wellbore model needs.",
        retries=False,
    ),
    INVALID_TUBING_DIAMETER: Failure(
        name="INVALID_TUBING_DIAMETER",
        exception=ValidationError,
        template="`tubing_inner_diameter` must be positive",
        retries=False,
    ),
    NO_SATURATION: Failure(
        name="NO_SATURATION",
        exception=ValidationError,
        template="`saturations` sums to zero; cannot derive a static density",
        retries=False,
    ),
    VISCOSITY_OVERFLOW: Failure(
        name="VISCOSITY_OVERFLOW",
        exception=WellConvergenceError,
        template="The viscosity mixture of the wellbore model overflowed.",
        retries=False,
    ),
    UNKNOWN_CORRELATION: Failure(
        name="UNKNOWN_CORRELATION",
        exception=ValidationError,
        template="Unknown wellbore model: the well's correlation is not one this build knows.",
        retries=False,
    ),
    NON_FINITE_INPUT: Failure(
        name="NON_FINITE_INPUT",
        exception=WellConvergenceError,
        template=(
            "A pressure, mobility or gas ratio at one of the well's connections is not finite."
        ),
        retries=False,
    ),
    INVALID_VOLUME_FACTOR: Failure(
        name="INVALID_VOLUME_FACTOR",
        exception=WellConvergenceError,
        template=(
            "A formation volume factor at one of the well's connections is not finite and "
            "positive."
        ),
        retries=False,
    ),
    NON_FINITE_RATE: Failure(
        name="NON_FINITE_RATE",
        exception=WellConvergenceError,
        template="A rate of the well is not finite.",
        retries=False,
    ),
    NON_FINITE_PRESSURE: Failure(
        name="NON_FINITE_PRESSURE",
        exception=WellConvergenceError,
        template="A pressure of the well is not finite.",
        retries=False,
    ),
    NON_FINITE_DERIVATIVE: Failure(
        name="NON_FINITE_DERIVATIVE",
        exception=WellConvergenceError,
        template="the derivatives of its connection rates are not finite.",
        retries=False,
    ),
    SINGULAR_SYSTEM: Failure(
        name="SINGULAR_SYSTEM",
        exception=WellConvergenceError,
        template="the derivatives of its connection rates are not finite.",
        retries=False,
    ),
    UNKNOWN_CONTROL_MODE: Failure(
        name="UNKNOWN_CONTROL_MODE",
        exception=ValidationError,
        template="The control mode {value} is not one of this kind of well's control modes.",
        retries=False,
    ),
    UNKNOWN_LIMIT_KIND: Failure(
        name="UNKNOWN_LIMIT_KIND",
        exception=ValidationError,
        template="Unknown `LimitKind`: {value}.",
        retries=False,
    ),
    GROUP_NOT_ALLOCATED: Failure(
        name="GROUP_NOT_ALLOCATED",
        exception=ValidationError,
        template=(
            "The well is under `GRUP` control. Resolve group allocation "
            "(wells.resolution.groups.allocation) into a concrete rate/BHP target before "
            "resolving it."
        ),
        retries=False,
    ),
    CONNECTION_COUNT_MISMATCH: Failure(
        name="CONNECTION_COUNT_MISMATCH",
        exception=ValidationError,
        template=(
            "The well has {value} flowing connections, which do not match the connections it "
            "was given. These must match 1:1."
        ),
        retries=False,
    ),
    INVALID_GUIDE_RATES: Failure(
        name="INVALID_GUIDE_RATES",
        exception=ValidationError,
        template="No member of the group has a positive guide rate to share its target by.",
        retries=False,
    ),
    UNEXPECTED_FAILURE: Failure(
        name="UNEXPECTED_FAILURE",
        exception=WellConvergenceError,
        template="The solve of the well failed unexpectedly.",
        retries=False,
    ),
}
"""The meaning of each failure code."""


def is_failure(*, code: int) -> bool:
    """
    Whether a status code is a failure, and not an outcome.

    :param code: A status code.
    :returns: `True` for every code but `NOT_ATTEMPTED`, `RESOLVED` and `SHUT`.
    """
    return code in FAILURES


def format_failure(*, code: int, details: typing.Sequence[float] | None = None) -> str:
    """
    Writes the message of a failure code, with the numbers its row of details holds.

    :param code: A failure code of `FAILURES`.
    :param details: The row of `failure_details` of the well, `None` for a code that needs none.
    :returns: The message.
    """
    failure = FAILURES[code]
    row = list(details) if details is not None else [0.0] * DETAIL_COLUMNS
    values = {
        "pressure": row[DETAIL_PRESSURE],
        "previous_rate": row[DETAIL_PREVIOUS_RATE],
        "last_rate": row[DETAIL_LAST_RATE],
        "tolerance": row[DETAIL_TOLERANCE],
        "iterations": int(row[DETAIL_ITERATIONS]),
        "value": row[DETAIL_VALUE],
    }
    if code == OUTSIDE_VFP_TABLE:
        values.update(
            flow=row[DETAIL_VFP_FLOW],
            water_fraction=row[DETAIL_VFP_WATER_FRACTION],
            gas_fraction=row[DETAIL_VFP_GAS_FRACTION],
            lift=row[DETAIL_VFP_LIFT],
            table=int(row[DETAIL_VFP_TABLE]),
        )
    elif code in (TOO_FEW_THPS, MISSING_VFP_TABLE):
        values["table"] = int(row[DETAIL_VFP_TABLE])
    elif code in (UNKNOWN_CONTROL_MODE, UNKNOWN_LIMIT_KIND, CONNECTION_COUNT_MISMATCH):
        values["value"] = int(row[DETAIL_VALUE])
    return failure.template.format(**values)


def make_failure_error(
    *, code: int, details: typing.Sequence[float] | None = None, prefix: str = ""
) -> BORESError:
    """
    Builds the exception of a failure code, as the reference path and `raise_well_failures` both
    raise it.

    :param code: A failure code of `FAILURES`.
    :param details: The row of `failure_details` of the well.
    :param prefix: What the message starts with, which names the well.
    :returns: The exception, of the class `FAILURES` gives the code.
    """
    return FAILURES[code].exception(prefix + format_failure(code=code, details=details))


def raise_well_failures(
    *,
    statuses: typing.Sequence[int] | np.ndarray,
    rows: typing.Sequence[int] | np.ndarray,
    details: np.ndarray,
    describe: typing.Callable[[int], str],
) -> None:
    """
    Raises the first failure among the wells of a pass, naming the others.

    The first is the first of `rows`, whatever order the threads finished in. One failure gives
    exactly the message a one-well solve gives. Several add a last sentence that lists the others
    by name and code, `MAXIMUM_LISTED_FAILURES` at most, then a count.

    :param statuses: Per well, the status code of the pass.
    :param rows: The wells to look at, in the order the first failure is chosen in.
    :param details: Shape `(n_wells, DETAIL_COLUMNS)`, the numbers each failure kept.
    :param describe: Given a well's row, the text that starts its message: its name and the
        control it was resolved under, ending in `": "`.
    :raises BORESError: The exception of the first failure, of the class its code gives.
    """
    failed = [int(row) for row in rows if int(statuses[int(row)]) in FAILURES]
    if not failed:
        return

    first = failed[0]
    code = int(statuses[first])
    message = describe(first) + format_failure(code=code, details=details[first])
    others = failed[1:]
    if others:
        listed = ", ".join(
            f"{describe(row).split(':')[0]} ({FAILURES[int(statuses[row])].name})"
            for row in others[:MAXIMUM_LISTED_FAILURES]
        )
        if len(others) > MAXIMUM_LISTED_FAILURES:
            listed += f", and {len(others) - MAXIMUM_LISTED_FAILURES} more"
        message += f" {len(others)} other well(s) failed too: {listed}."
    raise FAILURES[code].exception(message)
