"""
The time and work of a run: the phases a solve is timed in, the counters, the totals, and the
setting that turns profiling on.

A solve attempt writes its readings into one preallocated list of integers (`new_profile`),
indexed by the constants below: nanoseconds for a phase, a count for a counter. The run adds the
list to `RunProfile.accepted` or, when the attempt was cut, to `RunProfile.wasted` (`add_attempt`),
so the totals are two lists of the same length however long the run is. Nothing is allocated,
formatted or logged to record a reading: a reading is a `time.perf_counter_ns()` call at a
boundary between two phases, and the nanoseconds between two readings are added to the phase that
ended. This module imports nothing from the solvers or the simulation.
"""

import os
import typing

import attrs

from bores.errors import ValidationError
from bores.types import Boolean, Integer, Number
from bores.utils import TABLE_WIDTH

__all__ = [
    "ASSEMBLY",
    "ATTEMPTS",
    "CONTROL",
    "CONVERGENCE",
    "COUNTER_NAMES",
    "DIRECT_SOLVES",
    "LINEARIZATIONS",
    "LINEAR_ITERATIONS",
    "LINEAR_PRODUCTS",
    "LINEAR_SETUP",
    "LINEAR_SOLVE",
    "NANOSECONDS",
    "NEWTON_ITERATIONS",
    "NUMBER_OF_ENTRIES",
    "NUMBER_OF_PHASES",
    "NUMBER_OF_SOLVER_PHASES",
    "OUTPUT",
    "PHASE_LABELS",
    "PRECONDITIONER_APPLICATIONS",
    "PROFILE_ENVIRONMENT_VARIABLE",
    "SCHEDULE",
    "STEP_BOUNDARY",
    "SWITCHES",
    "UPDATE",
    "WELLS",
    "RunProfile",
    "add_attempt",
    "default_profile",
    "new_profile",
    "parse_profile_flag",
]

ASSEMBLY = 0
"""Evaluating the properties of the cells at the iterate, and assembling the accumulation and flow
terms of the residual and Jacobian from them, with the boundary conditions and the quiescent
source. The evaluation of the properties is part of it, as it is not timed apart."""

WELLS = 1
"""Resolving the wells at the iterate and adding their terms to the residual and Jacobian."""

CONVERGENCE = 2
"""Measuring the residual against the tolerances, and judging the iteration (stagnation,
relaxation, the release of held upwind directions)."""

LINEAR_SETUP = 3
"""Building the block matrix of the linear system from the Jacobian, with its scaling. The
preconditioner is factored inside the compiled solve and is part of `LINEAR_SOLVE`."""

LINEAR_SOLVE = 4
"""Factoring the preconditioner and iterating the linear system to its tolerance, with the check of
the solution against the residual, and the unscaling of the solution."""

UPDATE = 5
"""Applying the solution of the linear system to the unknowns, with the limits on the update and
the switches of primary variable."""

STEP_BOUNDARY = 6
"""What a step does once outside its iterations: recording the state it starts from, evaluating the
start when needed, and committing the accepted state or restoring the step's start."""

NUMBER_OF_SOLVER_PHASES = 7
"""The phases the solver times, which are the first in the list. A step report carries these."""

CONTROL = 7
"""The run loop's decisions on a step: proposing its size, accepting or cutting it through the
timer, and keeping the totals."""

SCHEDULE = 8
"""Advancing the schedule: the actions and the summary vectors recorded after a step."""

OUTPUT = 9
"""Building the step report and the states, evaluating the metrics and telling the observers.
The time the caller holds the run between two yields is not the run's, so it is left out."""

NUMBER_OF_PHASES = 10
"""The phases that are timed. A run's wall time not in any is untimed."""

LINEARIZATIONS = NUMBER_OF_PHASES
"""Assemblies of the residual and Jacobian."""

NEWTON_ITERATIONS = NUMBER_OF_PHASES + 1
"""Newton iterations, each of which solved a linear system."""

LINEAR_ITERATIONS = NUMBER_OF_PHASES + 2
"""Krylov iterations of every attempt at every linear solve, those that failed included. A
restarted solver counts its steps, not its cycles. See `KrylovResult.iterations` for the work of
one."""

SWITCHES = NUMBER_OF_PHASES + 3
"""Cells that changed their primary variable."""

ATTEMPTS = NUMBER_OF_PHASES + 4
"""Solve attempts: the accepted steps in `RunProfile.accepted`, the cut attempts in
`RunProfile.wasted`."""

LINEAR_PRODUCTS = NUMBER_OF_PHASES + 5
"""Products of a linear system with a vector made by the compiled solvers."""

PRECONDITIONER_APPLICATIONS = NUMBER_OF_PHASES + 6
"""Applications of a preconditioner, those that build the correction of a low-rank term
included."""

DIRECT_SOLVES = NUMBER_OF_PHASES + 7
"""Linear systems solved by a sparse factorization, as the only solver or after every iterative
attempt failed."""

NUMBER_OF_ENTRIES = NUMBER_OF_PHASES + 8
"""The length of a profile: the phases, then the counters."""

NANOSECONDS = 1e-9
"""Seconds in a nanosecond."""


def new_profile() -> list[Integer]:
    """
    A profile with every phase and counter at zero.

    :returns: A list of `NUMBER_OF_ENTRIES` zeros: the phases in nanoseconds, then the counters.
    """
    return [0] * NUMBER_OF_ENTRIES


def add_attempt(*, total: list[Integer], profile: typing.Sequence[Integer]) -> None:
    """
    Adds the profile of one solve attempt to a total.

    :param total: The sum so far, as `new_profile` makes it. It is added to in place.
    :param profile: The attempt's profile.
    """
    for index in range(NUMBER_OF_SOLVER_PHASES):
        total[index] += profile[index]
    for index in range(NUMBER_OF_PHASES, NUMBER_OF_ENTRIES):
        total[index] += profile[index]
    total[ATTEMPTS] += 1


PHASE_LABELS: tuple[str, ...] = (
    "Assembly",
    "Well resolution",
    "Convergence check",
    "Linear setup",
    "Linear solve",
    "Variable update",
    "Step start and end",
    "Timestep control",
    "Schedule",
    "Output and observers",
)
"""The name of each phase, in the order of the phases."""

COUNTER_NAMES: tuple[str, ...] = (
    "linearizations",
    "newton_iterations",
    "linear_iterations",
    "switches",
    "attempts",
    "linear_products",
    "preconditioner_applications",
    "direct_solves",
)
"""The name of each counter, in order after the phases."""

PROFILE_ENVIRONMENT_VARIABLE = "BORES_PROFILE"
"""The environment variable that sets whether runs are profiled when neither the run nor its spec
says. It reads `1`, `true`, `on`, `yes` or `0`, `false`, `off`, `no`, in any case."""

PROFILE_TRUE_WORDS = frozenset({"1", "true", "on", "yes"})
"""The values of `PROFILE_ENVIRONMENT_VARIABLE` that turn profiling on."""

PROFILE_FALSE_WORDS = frozenset({"0", "false", "off", "no"})
"""The values of `PROFILE_ENVIRONMENT_VARIABLE` that turn profiling off."""


@attrs.define(slots=True)
class RunProfile:
    """
    The time and work of a run, summed over its attempts.

    Every list is indexed by the constants of this module. Time is held in nanoseconds, and
    `seconds` and `wasted_seconds` give it in seconds.
    """

    accepted: list[Integer] = attrs.field(factory=new_profile)
    """The sum of the profiles of the accepted attempts, and of the loop's own phases."""

    wasted: list[Integer] = attrs.field(factory=new_profile)
    """The sum of the profiles of the attempts that were cut: work whose result was discarded."""

    setup_seconds: Number = 0.0
    """Seconds spent before the first step: validating the case and building the workspaces."""

    def add_attempt(self, *, profile: typing.Sequence[Integer], accepted: Boolean) -> None:
        """
        Adds the profile of one solve attempt to the accepted or the wasted totals.

        :param profile: The attempt's profile, as `new_profile` made it.
        :param accepted: Whether the attempt was accepted. A cut attempt is wasted work.
        """
        add_attempt(total=self.accepted if accepted else self.wasted, profile=profile)

    def add_time(self, *, phase: Integer, nanoseconds: Integer) -> None:
        """
        Adds time to a phase of the accepted totals.

        :param phase: The phase, one of the constants of this module.
        :param nanoseconds: The time to add.
        """
        self.accepted[phase] += nanoseconds

    def seconds(self, index: Integer) -> Number:
        """
        The time of a phase over the whole run, wasted time included.

        :param index: The phase.
        :returns: Seconds.
        """
        return (self.accepted[index] + self.wasted[index]) * NANOSECONDS

    def wasted_seconds(self, index: Integer) -> Number:
        """
        The time of a phase that went into attempts that were cut.

        :param index: The phase.
        :returns: Seconds.
        """
        return self.wasted[index] * NANOSECONDS

    def count(self, index: Integer) -> Integer:
        """
        A counter over the whole run, wasted work included.

        :param index: The counter, one of `LINEARIZATIONS` to `ATTEMPTS`.
        :returns: The count.
        """
        return self.accepted[index] + self.wasted[index]

    def timed_seconds(self) -> Number:
        """The sum of the time of every phase."""
        return sum(self.accepted[:NUMBER_OF_PHASES]) * NANOSECONDS + (
            sum(self.wasted[:NUMBER_OF_PHASES]) * NANOSECONDS
        )

    def untimed_seconds(self, *, wall_time: Number) -> Number:
        """
        The part of the wall time that is in no phase.

        :param wall_time: The run's wall time in seconds.
        :returns: Seconds, never negative.
        """
        return max(wall_time - self.timed_seconds(), 0.0)

    def as_dict(self, *, wall_time: Number) -> dict[str, Number]:
        """
        The totals as plain numbers.

        :param wall_time: The run's wall time in seconds.
        :returns: Seconds of each phase (`"<label> seconds"` in `PHASE_LABELS` order, lower case
            with underscores) with its wasted part (`"<label> wasted seconds"`), the counters and
            their wasted parts, `setup_seconds`, `untimed_seconds` and `wall_time`.
        """
        values: dict[str, Number] = {}
        for index, label in enumerate(PHASE_LABELS):
            key = label.lower().replace(" ", "_")
            values[f"{key}_seconds"] = self.seconds(index)
            values[f"{key}_wasted_seconds"] = self.wasted_seconds(index)

        for offset, name in enumerate(COUNTER_NAMES):
            index = NUMBER_OF_PHASES + offset
            values[name] = self.count(index)
            values[f"{name}_wasted"] = self.wasted[index]

        values["setup_seconds"] = self.setup_seconds
        values["untimed_seconds"] = self.untimed_seconds(wall_time=wall_time)
        values["wall_time"] = wall_time
        return values

    def describe_rows(self, *, wall_time: Number) -> list[tuple[str, str, str, str]]:
        """
        The lines of `describe` as cells.

        :param wall_time: The run's wall time in seconds.
        :returns: One row for each phase, then the part of the wall time in no phase, the run, the
            setup, the counters and the steps. A row is its label, its time or count, its share of
            the run and its wasted share, with an empty cell where it has none.
        """
        from bores.utils import format_duration

        total = max(wall_time, self.timed_seconds())

        def share(part: Number, whole: Number) -> str:
            return f"{100.0 * part / whole:.1f}%" if whole > 0.0 else "-"

        rows: list[tuple[str, str, str, str]] = []
        for index, label in enumerate(PHASE_LABELS):
            seconds = self.seconds(index)
            rows.append((
                label,
                format_duration(seconds),
                share(seconds, total),
                share(self.wasted_seconds(index), seconds),
            ))

        untimed = max(total - self.timed_seconds(), 0.0)
        rows.append(("Other", format_duration(untimed), share(untimed, total), ""))
        rows.append(("Run", format_duration(total), share(total, total), ""))
        rows.append(("Setup", format_duration(self.setup_seconds), "", ""))
        for offset, label in enumerate((
            "Linearizations",
            "Newton iterations",
            "Linear iterations",
            "Variable switches",
        )):
            index = NUMBER_OF_PHASES + offset
            count = self.count(index)
            rows.append((label, f"{count}", "", share(self.wasted[index], count)))

        for label, index in (
            ("Matrix products", LINEAR_PRODUCTS),
            ("Preconditioner uses", PRECONDITIONER_APPLICATIONS),
            ("Direct solves", DIRECT_SOLVES),
        ):
            count = self.count(index)
            rows.append((label, f"{count}", "", share(self.wasted[index], count)))

        attempts = self.count(ATTEMPTS)
        rows.append((
            "Steps",
            f"{self.accepted[ATTEMPTS]}",
            "",
            share(self.wasted[ATTEMPTS], attempts),
        ))
        return rows

    def describe(
        self, *, wall_time: Number, table: Boolean = False, table_width: Integer = TABLE_WIDTH
    ) -> str:
        """
        A text block of where the time went and how much work was done.

        Each phase is a line with its seconds, its share of the wall time and the share of it that
        went into cut attempts, then the part of the wall time in no phase and the counters.

        :param wall_time: The run's wall time in seconds.
        :param table: Draw the block as a table with a header row, rather than as aligned text.
        :param table_width: Columns the table is drawn within, if `table` is set.
        :returns: The block, without a trailing newline.
        """
        rows = self.describe_rows(wall_time=wall_time)
        if table:
            from bores.utils import render_table

            return render_table(
                title="Where the run's time went",
                columns=("", "time or count", "of run", "wasted"),
                rows=rows,
                right_aligned=(1, 2, 3),
                width=table_width,
            )

        lines = [f"{'':<24}{'time':>10}{'of run':>9}{'wasted':>9}"]
        lines.extend(
            f"{label:<24}{time:>10}{of_run:>9}{wasted:>9}".rstrip()
            for label, time, of_run, wasted in rows
        )
        return "\n".join(lines)


def parse_profile_flag(value: str) -> Boolean:
    """
    Reads the value of `PROFILE_ENVIRONMENT_VARIABLE`.

    :param value: The text, in any case and with or without surrounding blanks.
    :returns: Whether profiling is on.
    :raises ValidationError: If the text is none of `PROFILE_TRUE_WORDS` and `PROFILE_FALSE_WORDS`.
    """
    word = value.strip().lower()
    if word in PROFILE_TRUE_WORDS:
        return True
    if word in PROFILE_FALSE_WORDS:
        return False
    raise ValidationError(
        f"The environment variable {PROFILE_ENVIRONMENT_VARIABLE} is {value!r}, which is not a "
        f"switch. Use one of {sorted(PROFILE_TRUE_WORDS)} to profile runs or "
        f"{sorted(PROFILE_FALSE_WORDS)} to not."
    )


def default_profile() -> Boolean:
    """
    Whether runs are profiled unless a spec or a run says otherwise.

    :returns: What `PROFILE_ENVIRONMENT_VARIABLE` says, `True` when it is not set.
    :raises ValidationError: If it is set to something that is not a switch.
    """
    value = os.environ.get(PROFILE_ENVIRONMENT_VARIABLE)
    return True if value is None else parse_profile_flag(value)
