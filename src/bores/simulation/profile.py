"""
The run's profile: the totals of the time and work a run spent, the names they are shown under,
and the setting that turns profiling on.

The solver writes its readings into a list (`bores.solvers.profile`); `RunProfile` keeps the sum of
those lists for the accepted attempts and for the cut ones, and describes them.
"""

import os
import typing

import attrs

from bores.errors import ValidationError
from bores.solvers.profile import (
    ATTEMPTS,
    NANOSECONDS,
    NUMBER_OF_PHASES,
    add_attempt,
    new_profile,
)
from bores.types import Boolean, Integer, Number

__all__ = [
    "COUNTER_NAMES",
    "PHASE_LABELS",
    "PROFILE_ENVIRONMENT_VARIABLE",
    "RunProfile",
    "default_profile",
    "parse_profile_flag",
]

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

    def describe(self, *, wall_time: Number) -> str:
        """
        A text block of where the time went and how much work was done.

        Each phase is a line with its seconds, its share of the wall time and the share of it that
        went into cut attempts, then the part of the wall time in no phase and the counters.

        :param wall_time: The run's wall time in seconds.
        :returns: The block, without a trailing newline.
        """
        from bores.logs.utils import format_duration

        total = max(wall_time, self.timed_seconds())
        lines = [
            f"{'':<24}{'time':>10}{'of run':>9}{'wasted':>9}",
        ]

        def share(part: Number, whole: Number) -> str:
            return f"{100.0 * part / whole:.1f}%" if whole > 0.0 else "-"

        for index, label in enumerate(PHASE_LABELS):
            seconds = self.seconds(index)
            lines.append(
                f"{label:<24}{format_duration(seconds):>10}"
                f"{share(seconds, total):>9}{share(self.wasted_seconds(index), seconds):>9}"
            )
        untimed = max(total - self.timed_seconds(), 0.0)
        lines.append(f"{'Other':<24}{format_duration(untimed):>10}{share(untimed, total):>9}")
        lines.append(f"{'Run':<24}{format_duration(total):>10}{share(total, total):>9}")
        lines.append(f"{'Setup':<24}{format_duration(self.setup_seconds):>10}")
        for offset, label in enumerate((
            "Linearizations",
            "Newton iterations",
            "Linear iterations",
            "Variable switches",
        )):
            index = NUMBER_OF_PHASES + offset
            count = self.count(index)
            lines.append(f"{label:<24}{count:>10}{'':>9}{share(self.wasted[index], count):>9}")
        attempts = self.count(ATTEMPTS)
        lines.append(
            f"{'Steps':<24}{self.accepted[ATTEMPTS]:>10}"
            f"{'':>9}{share(self.wasted[ATTEMPTS], attempts):>9}"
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
