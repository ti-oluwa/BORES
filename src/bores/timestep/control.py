"""
Simulation timestep controller with smart and adaptive time stepping.

Method: the step size aims at fractions of the pressure, saturation and material balance limits and
of a CFL number, grows by at most a fixed factor per accepted step (less for a while after a
rejection), and is nudged up or down by how many Newton iterations the last step needed against a
target. The Newton-iteration target, the growth damping and the cooldown after a rejection are
heuristics of BORES (common practice, no single source cited).
"""

import datetime
import logging
import math
import typing
from collections import deque

import attrs
from typing_extensions import Self, TypedDict

from bores.constants import c
from bores.errors import TimingError, ValidationError
from bores.timestep.targets import (
    PeriodicTarget,
    TimeTargets,
    TimeTargetSource,
    build_time_targets,
)
from bores.types import Boolean, Integer, Number, UnitConversionTable, UnitSystem
from bores.units import get_conversion_factors
from bores.updates import update
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = [
    "AGGRESSIVE_BACKOFF_FACTOR",
    "BACKOFF_FACTOR",
    "CFL_SAFETY_MARGIN",
    "COMFORTABLE_UTILIZATION",
    "FAILURE_CEILING_LOOSENING",
    "FAILURE_CEILING_MARGIN",
    "FAILURE_MEMORY_WINDOW",
    "FAST_GROWTH_LIMIT",
    "FAST_GROWTH_RECOVERY_STEPS",
    "FAST_GROWTH_STRETCH",
    "GROWTH_COOLDOWN_STEPS",
    "MAXIMUM_CFL",
    "MAXIMUM_GROWTH_PER_STEP",
    "MAXIMUM_REJECTIONS",
    "METRICS_HISTORY_SIZE",
    "NEWTON_GROWTH_DAMPING",
    "NEWTON_ITERATION_TARGET",
    "POST_FAILURE_GROWTH_LIMIT",
    "RETUNABLE_SETTINGS",
    "STEP_SIZE_HOLD_BAND",
    "STEP_SIZE_SMOOTHING",
    "TARGET_STRETCH",
    "TARGET_UTILIZATION",
    "StepMetrics",
    "Time",
    "Timer",
    "TimerState",
]

logger = logging.getLogger(__name__)

MAXIMUM_CFL: Number = 0.9
"""CFL number a step aims to stay under."""
CFL_SAFETY_MARGIN: Number = 0.95
"""Fraction of the CFL limit the step size aims for."""
BACKOFF_FACTOR: Number = 0.5
"""Factor the step size is multiplied by after a rejection that gives no specific signal."""
AGGRESSIVE_BACKOFF_FACTOR: Number = 0.25
"""Factor the step size is multiplied by after repeated consecutive rejections."""
MAXIMUM_REJECTIONS: Integer = 10
"""Consecutive rejections allowed before the run stops."""
GROWTH_COOLDOWN_STEPS: Integer = 5
"""Accepted steps needed after a rejection before growth beyond the post-failure limit is allowed."""
MAXIMUM_GROWTH_PER_STEP: Number = 1.3
"""Largest growth factor of the step size per accepted step."""
POST_FAILURE_GROWTH_LIMIT: Number = 1.1
"""Largest growth factor of the step size per accepted step during the cooldown after a rejection."""
STEP_SIZE_SMOOTHING: Number = 0.5
"""
Share of an allowed increase in step size that is taken at once: 1.0 takes all of it (no
smoothing), and the smaller it is the more slowly the size grows. Zero is refused.
"""
TARGET_UTILIZATION: Number = 0.8
"""Fraction of a saturation, pressure or material balance limit the step size aims for."""
COMFORTABLE_UTILIZATION: Number = 0.5
"""Utilization of every limit below which the solver counts as comfortable."""
STEP_SIZE_HOLD_BAND: Number = 0.9
"""Fraction of the current size above which a smaller proposed size is ignored."""
TARGET_STRETCH: Number = 0.1
"""How far a step may stretch above the proposed size to land on a time target."""
METRICS_HISTORY_SIZE: Integer = 10
"""Recent steps whose metrics are kept."""
FAILURE_MEMORY_WINDOW: Integer = 5
"""Recent rejected step sizes that are kept."""
FAILURE_CEILING_MARGIN: Number = 0.95
"""Fraction of a rejected step size that the next sizes are held under."""
FAILURE_CEILING_LOOSENING: Number = 1.15
"""Factor the held rejected size is raised by with every accepted step."""
NEWTON_ITERATION_TARGET: Integer = 8
"""Newton iterations a step should take."""
NEWTON_GROWTH_DAMPING: Number = 3.2
"""How strongly a step that took fewer Newton iterations than the target lets the next one grow."""
FAST_GROWTH_LIMIT: Number = 3.0
"""Largest growth factor per step while no step has been rejected recently."""
FAST_GROWTH_STRETCH: Number = 0.25
"""How far a step may stretch to land on a time target while no step has been rejected recently."""
FAST_GROWTH_RECOVERY_STEPS: Integer = 10
"""Accepted steps needed after a rejection before fast growth is allowed again."""


def Time(
    *,
    milliseconds: Number = 0,
    seconds: Number = 0,
    minutes: Number = 0,
    hours: Number = 0,
    days: Number = 0,
    weeks: Number = 0,
    months: Number = 0,
    years: Number = 0,
    unit_system: UnitSystem | None = UnitSystem.FIELD,
    table: UnitConversionTable | None = None,
) -> Number:
    """
    Expresses time components as a total in the requested unit system's
    native time unit.

    :param milliseconds: Number of milliseconds.
    :param seconds: Number of seconds.
    :param minutes: Number of minutes.
    :param hours: Number of hours.
    :param days: Number of days.
    :param weeks: Number of weeks.
    :param months: Number of months.
    :param years: Number of years.
    :param unit_system: Target `UnitSystem` to express the total in (day for
        FIELD and METRIC, hour for LAB, second for SI). Defaults to FIELD, the
        same default as `Timer`, so `Time(days=5)` is 5 for a default `Timer`.
        `None` returns the total in seconds, unconverted.
    :param table: Optional custom conversion table; `None` uses the default.
    :return: Total time, in `unit_system`'s native time unit, or in seconds
        if `unit_system` is `None`.
    """
    days_per_year = c.DAYS_PER_YEAR
    total_days = (
        days
        + weeks * c.DAYS_PER_WEEK
        + years * days_per_year
        + months * (days_per_year / c.MONTHS_PER_YEAR)
    )
    total_seconds = (
        total_days * c.SECONDS_PER_DAY
        + hours * c.SECONDS_PER_HOUR
        + minutes * c.SECONDS_PER_MINUTE
        + seconds
        + milliseconds / 1000.0
    )
    if unit_system is None:
        return total_seconds

    factors = get_conversion_factors(UnitSystem.SI, unit_system, table=table)
    return scale(total_seconds, factors["time"])


class StepMetricsDict(TypedDict):
    """Dictionary representation of step metrics."""

    step: Integer
    step_size: Number
    cfl: Number | None
    newton_iterations: Integer | None
    success: bool


class TimerState(TypedDict):
    """Complete state of a timer instance for serialization."""

    initial_step_size: Number
    maximum_step_size: Number
    minimum_step_size: Number
    simulation_time: Number
    unit_system: str
    maximum_cfl: Number
    cfl_safety_margin: Number
    ramp_up_factor: Number | None
    backoff_factor: Number
    aggressive_backoff_factor: Number
    maximum_steps: Integer | None
    maximum_absolute_oil_mbe: Number | None
    maximum_absolute_water_mbe: Number | None
    maximum_absolute_gas_mbe: Number | None
    maximum_total_absolute_mbe: Number | None
    maximum_relative_oil_mbe: Number | None
    maximum_relative_water_mbe: Number | None
    maximum_relative_gas_mbe: Number | None
    maximum_total_relative_mbe: Number | None
    use_mbe_for_step_size: bool
    maximum_rejections: Integer
    maximum_growth_per_step: Number
    post_failure_growth_limit: Number
    step_size_smoothing: Number
    growth_cooldown_steps: Integer
    failure_memory_window: Integer
    metrics_history_size: Integer
    target_utilization: Number
    target_stretch: Number
    enforce_constant_step_size: bool
    newton_iteration_target: Integer
    newton_growth_damping: Number
    fast_growth_limit: Number
    fast_growth_stretch: Number
    fast_growth_recovery_steps: Integer
    full_first_interval: bool
    elapsed_time: Number
    step: Integer
    step_size: Number
    next_step_size: Number
    last_step_failed: bool
    rejection_count: Integer
    steps_since_last_failure: Integer
    has_failed: bool
    recent_metrics: list[StepMetricsDict]
    failed_step_sizes: list[Number]
    last_successful_step_size: Number
    failure_ceiling: Number | None


TIMER_SETTING_NAMES: tuple[str, ...] = (
    "maximum_cfl",
    "cfl_safety_margin",
    "ramp_up_factor",
    "backoff_factor",
    "aggressive_backoff_factor",
    "maximum_steps",
    "maximum_absolute_oil_mbe",
    "maximum_absolute_water_mbe",
    "maximum_absolute_gas_mbe",
    "maximum_total_absolute_mbe",
    "maximum_relative_oil_mbe",
    "maximum_relative_water_mbe",
    "maximum_relative_gas_mbe",
    "maximum_total_relative_mbe",
    "use_mbe_for_step_size",
    "maximum_rejections",
    "maximum_growth_per_step",
    "post_failure_growth_limit",
    "step_size_smoothing",
    "growth_cooldown_steps",
    "failure_memory_window",
    "metrics_history_size",
    "target_utilization",
    "target_stretch",
    "enforce_constant_step_size",
    "newton_iteration_target",
    "newton_growth_damping",
    "fast_growth_limit",
    "fast_growth_stretch",
    "fast_growth_recovery_steps",
    "full_first_interval",
)
"""Names of the `Timer` settings that `dump_state` and `load_state` save and restore as they are."""


@attrs.frozen(slots=True)
class StepMetrics:
    """Metrics for a single time step."""

    step: Integer
    """The 1-indexed step count this metric belongs to."""

    step_size: Number
    """The step size attempted, in the owning `Timer`'s `unit_system` native time unit."""

    cfl: Number | None = None
    """Maximum CFL number encountered during the step, if tracked."""

    newton_iterations: Integer | None = None
    """Number of Newton iterations taken by the transport solver, if tracked."""

    success: bool = True
    """Whether the step was accepted."""


def compute_utilization(actual: Number | None, limit: Number | None) -> Number | None:
    """Returns actual/limit, or None if either is None/zero."""
    if actual is None or limit is None or limit <= 0.0:
        return None
    return actual / limit


def compute_newton_growth(
    newton_iterations: Integer, *, target: Integer, damping: Number, limit: Number
) -> Number:
    """
    Returns the factor the next step may grow by, from the Newton iterations the last one took.

    At or below the target the factor is `1 + damping * (target - n) / target`, no more than
    `limit`. Above it, the factor is `target / n`, which is below 1.

    :param newton_iterations: Newton iterations the step took.
    :param target: Newton iterations a step should take.
    :param damping: How strongly iterations under the target let the size grow.
    :param limit: Largest factor returned.
    :returns: The growth factor.
    """
    if newton_iterations > target:
        return target / newton_iterations
    return min(1.0 + damping * (target - newton_iterations) / target, limit)


def check_same_source(old: TimeTargetSource, new: TimeTargetSource) -> bool:
    """Checks whether two time target sources are the same object, or equal plain values."""
    if old is new:
        return True
    if isinstance(old, (list, tuple)) and isinstance(new, (list, tuple)):
        return len(old) == len(new) and all(
            check_same_source(a, b) for a, b in zip(old, new, strict=True)
        )
    value_types = (int, float, str, datetime.datetime, TimeTargets, PeriodicTarget)
    return isinstance(old, value_types) and type(old) is type(new) and old == new


RETUNABLE_SETTINGS: tuple[str, ...] = (
    "initial_step_size",
    "maximum_step_size",
    "minimum_step_size",
    "maximum_growth_per_step",
    "post_failure_growth_limit",
    "fast_growth_limit",
    "backoff_factor",
    "aggressive_backoff_factor",
    "maximum_total_relative_mbe",
)
"""The `Timer` settings `Timer.retune` can change during a run."""


@attrs.mutable(kw_only=True, slots=True)
class Timer:
    """
    Simulation time manager for smart and adaptive time stepping.

    The timer proposes each step's size, lands exactly on every time in `time_targets` (event
    times, report times and dates), and adapts the size to how hard the solver found the
    previous steps. Every signal the solver reports (CFL, saturation change, pressure change,
    Newton iterations, material balance error) gives the largest step it would tolerate. The
    smallest of those wins, a step that is too large is cut straight away, and growth is
    limited so that the step size recovers gradually.

    While no step has been rejected recently (see `growth_is_fast`) and the solver reports its
    Newton iterations, the size instead follows them: it grows by up to `fast_growth_limit` after
    an easy step and shrinks after a hard one, so a run reaches its working step size within a few
    steps. After a rejection the gradual growth above applies until `fast_growth_recovery_steps`
    good steps have passed.
    """

    initial_step_size: Number
    """Initial time step size, in `unit_system`'s native time unit."""

    maximum_step_size: Number
    """Maximum allowable time step size, in `unit_system`'s native time unit."""

    minimum_step_size: Number
    """Minimum allowable time step size, in `unit_system`'s native time unit."""

    simulation_time: Number
    """Total simulation time, in `unit_system`'s native time unit."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """
    Unit system the timer's time-valued fields are expressed in.

    Determines the native time unit every step-size and elapsed/simulation
    time field is read and written in: day for FIELD and METRIC, hour for
    LAB, second for SI. Use `convert(target)` to produce a rescaled copy.
    """

    time_targets: TimeTargets = attrs.field(factory=TimeTargets)
    """
    Times the timer must land on exactly, in `unit_system`'s native time unit. Fill it from the
    schedule and the deck's report times before the run starts. These are not saved by
    `dump_state`, since they are rebuilt from the schedule when a run is restarted.
    """

    maximum_cfl: Number = MAXIMUM_CFL
    """
    CFL limit (max CFL number) for time step adjustments. The implicit solver does not report a
    CFL number, so `run` never feeds it; it is for drivers that pass `maximum_cfl_encountered`.
    """

    ramp_up_factor: Number | None = None
    """
    Largest growth factor per step while the solver is comfortable (every utilization below 50%
    and `growth_cooldown_steps` clean steps behind it). `None` uses `maximum_growth_per_step`.
    Set it above `maximum_growth_per_step` to recover faster through easy stretches of a run.
    """

    backoff_factor: Number = BACKOFF_FACTOR
    """
    Default factor by which to reduce time step size on failed steps.

    Only used when there is not enough information to intelligently determine a
    suitable backoff factor.
    """

    aggressive_backoff_factor: Number = AGGRESSIVE_BACKOFF_FACTOR
    """Factor by which to aggressively reduce time step size on failed steps."""

    maximum_steps: Integer | None = None
    """Maximum number of time steps to run for."""

    # Adaptive parameters
    growth_cooldown_steps: Integer = GROWTH_COOLDOWN_STEPS
    """
    Number of clean steps required after a rejection before growth beyond
    `post_failure_growth_limit` per step is allowed.
    """

    maximum_growth_per_step: Number = MAXIMUM_GROWTH_PER_STEP
    """Maximum multiplicative growth allowed per step (e.g., 1.3 = 30% max growth)."""

    post_failure_growth_limit: Number = POST_FAILURE_GROWTH_LIMIT
    """
    Largest growth factor per step in the `growth_cooldown_steps` steps after a rejection. `1`
    holds the step size there. `maximum_growth_per_step` applies too when it is smaller.
    """

    cfl_safety_margin: Number = CFL_SAFETY_MARGIN
    """Fraction of the CFL limit the step size aims for. See `maximum_cfl`."""

    target_utilization: Number = TARGET_UTILIZATION
    """
    Fraction of a saturation, pressure or material balance limit the step size aims for. A step
    that used less than this lets the step size grow, and one that used more than about 90% of
    the limit shrinks it.
    """

    step_size_smoothing: Number = STEP_SIZE_SMOOTHING
    """
    How much of an allowed increase in step size is taken at once, from 0 (exclusive) to 1. The
    default is `STEP_SIZE_SMOOTHING` (0.5): half of every allowed increase is taken.

    A larger value smooths less: 1.0 means no smoothing, and a value near 0 makes the size grow
    very slowly. Zero is refused. To make growth steadier, lower it; raising it does the opposite.

    Only growth is smoothed. A reduction is always applied in full, so that the timer never
    delays a cut the solver needs. Set to 1.0 to take every allowed increase immediately.
    """

    target_stretch: Number = TARGET_STRETCH
    """
    How far above the proposed size a step may stretch to land on the next time target instead
    of splitting the distance into more steps (0.1 allows 10%). Never exceeds `maximum_step_size`.
    """

    newton_iteration_target: Integer = NEWTON_ITERATION_TARGET
    """
    Newton iterations a step should take. A step that took fewer lets the next one grow, and one
    that took more shrinks it.
    """

    newton_growth_damping: Number = NEWTON_GROWTH_DAMPING
    """How strongly a step under `newton_iteration_target` lets the next one grow, before `fast_growth_limit`."""

    fast_growth_limit: Number = FAST_GROWTH_LIMIT
    """Largest growth factor per step while no step has been rejected recently."""

    fast_growth_stretch: Number = FAST_GROWTH_STRETCH
    """
    How far above the proposed size a step may stretch to land on a time target while no step has
    been rejected recently. The larger of this and `target_stretch` applies.
    """

    fast_growth_recovery_steps: Integer = FAST_GROWTH_RECOVERY_STEPS
    """Accepted steps needed after a rejection before fast growth is allowed again."""

    full_first_interval: Boolean = False
    """
    Whether the first step tries to reach the first time target in one go, up to `maximum_step_size`.
    It is cut like any other step if it fails.
    """

    enforce_constant_step_size: Boolean = False
    """
    Only matters when `initial_step_size`, `maximum_step_size` and `minimum_step_size` are equal.
    By default a constant step is shortened where needed to land on a time target, and a warning
    says so once. Set to `True` to keep every step exactly constant and let events fire at the first
    step boundary after their time. The final step still ends exactly at `simulation_time`.
    """

    metrics_history_size: Integer = METRICS_HISTORY_SIZE
    """Number of recent steps to track for performance analysis."""

    failure_memory_window: Integer = FAILURE_MEMORY_WINDOW
    """Number of recent failures to remember for adaptive behavior."""

    # MBE-based step control
    maximum_absolute_oil_mbe: Number | None = None
    """Absolute oil MBE threshold, in `unit_system`'s native volume unit. `run` takes it as a fraction of the total pore volume of the model."""

    maximum_absolute_water_mbe: Number | None = None
    """Absolute water MBE threshold, in `unit_system`'s native volume unit. `run` takes it as a fraction of the total pore volume of the model."""

    maximum_absolute_gas_mbe: Number | None = None
    """Absolute gas MBE threshold, in `unit_system`'s native volume unit. `run` takes it as a fraction of the total pore volume of the model."""

    maximum_total_absolute_mbe: Number | None = None
    """Total absolute MBE threshold, in `unit_system`'s native volume unit. `run` takes it as a fraction of the total pore volume of the model."""

    maximum_relative_oil_mbe: Number | None = None
    """Relative oil MBE threshold (fraction, e.g. 0.01 = 1%). Reject step if exceeded."""

    maximum_relative_water_mbe: Number | None = None
    """Relative water MBE threshold (fraction). Reject step if exceeded."""

    maximum_relative_gas_mbe: Number | None = None
    """Relative gas MBE threshold (fraction). Reject step if exceeded."""

    maximum_total_relative_mbe: Number | None = None
    """Total relative MBE threshold (fraction). Reject step if exceeded."""

    use_mbe_for_step_size: Boolean = False
    """
    If True, the relative MBE of an accepted step also limits and grows the step size, like the
    saturation and pressure signals. When False (default), the relative limits only tighten
    Newton's mass balance tolerance (`run` takes the smallest of the two), so no step above them
    is accepted.
    """

    # Runtime state
    elapsed_time: Number = attrs.field(init=False, default=0.0)
    """Current simulation time, in `unit_system`'s native time unit (sum of all accepted steps)."""

    step_size: Number = attrs.field(init=False, default=0.0)
    """The time step size used for the most recently accepted step, in `unit_system`'s native time unit."""

    next_step_size: Number = attrs.field(init=False, default=0.0)
    """
    The step size the solver can currently sustain, in `unit_system`'s native time unit. The size
    actually proposed for the next step is this, shortened if needed to land on a time target.
    """

    step: Integer = attrs.field(init=False, default=0)
    """Number of accepted time steps completed so far."""

    last_step_failed: bool = attrs.field(init=False, default=False)
    """Whether the most recent step attempt was rejected."""

    maximum_rejections: Integer = MAXIMUM_REJECTIONS
    """Maximum number of consecutive time step rejections allowed."""

    rejection_warning_fraction: Number = attrs.field(
        factory=lambda: c.TIMER_REJECTION_WARNING_FRACTION
    )
    """
    Fraction of the allowed consecutive rejections at which a warning is logged. Loaded from the
    constants when the timer is made.
    """

    rejection_count: Integer = attrs.field(init=False, default=0)
    """Count of consecutive time step rejections."""

    steps_since_last_failure: Integer = attrs.field(init=False, default=0)
    """Number of successful steps since the last failure."""

    has_failed: bool = attrs.field(init=False, default=False)
    """Whether any step has been rejected so far."""

    use_constant_step_size: bool = attrs.field(init=False, default=False)
    """Whether to use a constant time step size (init == max == min)."""

    last_successful_step_size: Number = attrs.field(init=False, default=0.0)
    """The step size used in the most recently accepted step, in `unit_system`'s native time unit."""

    failure_ceiling: Number | None = attrs.field(init=False, default=None)
    """
    The most recently rejected step size, in `unit_system`'s native time unit, while it still
    limits growth. It loosens with every accepted step and is dropped once it no longer matters.
    """

    # Performance tracking
    recent_metrics: deque[StepMetrics] = attrs.field(init=False)
    """Recent step performance metrics (bounded deque, newest at right)."""

    failed_step_sizes: deque[Number] = attrs.field(init=False)
    """Recent failed step sizes, in `unit_system`'s native time unit."""

    _cfl_window: deque[Number] = attrs.field(init=False)
    """Sliding window of the last N successful CFL values (N = metrics_history_size)."""

    _newton_window: deque[int] = attrs.field(init=False)
    """Sliding window of the last N successful Newton iteration counts."""

    _constant_step_warned: bool = attrs.field(init=False, default=False)
    _target_sources: tuple[TimeTargetSource, ...] | None = attrs.field(init=False, default=None)
    """What `update_time_targets` last built `time_targets` from, to spot when it has changed."""

    _target_start_date: datetime.datetime | None = attrs.field(init=False, default=None)

    def __attrs_post_init__(self) -> None:
        self.validate()
        self.next_step_size = self.initial_step_size
        self.step_size = self.initial_step_size
        self.last_successful_step_size = self.initial_step_size
        self.steps_since_last_failure = self.growth_cooldown_steps
        self.use_constant_step_size = (
            self.initial_step_size == self.maximum_step_size
            and self.initial_step_size == self.minimum_step_size
        )
        self.recent_metrics = deque(maxlen=int(self.metrics_history_size))
        self.failed_step_sizes = deque(maxlen=int(self.failure_memory_window))
        self._cfl_window = deque(maxlen=int(self.metrics_history_size))
        self._newton_window = deque(maxlen=int(self.metrics_history_size))

    def retune(self, settings: typing.Mapping[str, Number], /) -> None:
        """
        Changes some of the timer's settings part-way through a run.

        The run's progress is kept. The step the timer has planned next is brought inside the new
        limits (and under the new `initial_step_size` if one is given, which from now on means the
        longest the next step may be), and a remembered failure ceiling that the new maximum
        step size has passed is dropped. If the new settings are not usable together, nothing is
        changed.

        :param settings: New values by setting name. Only `RETUNABLE_SETTINGS` may be given.
        :raises ValidationError: If a setting cannot be changed this way, or the settings do not
            hold together (a minimum step above the maximum, a backoff factor outside 0 to 1, ...).
        """
        unknown = sorted(set(settings) - set(RETUNABLE_SETTINGS))
        if unknown:
            raise ValidationError(
                f"These settings cannot be changed during a run: {unknown}. "
                f"The ones that can: {sorted(RETUNABLE_SETTINGS)}."
            )

        names = {*settings, "initial_step_size"}
        previous = {name: getattr(self, name) for name in names}
        for name, value in settings.items():
            setattr(self, name, value)

        # The initial step only bounds the first step, so it follows the limits rather than
        # blocking a change of them
        self.initial_step_size = min(
            max(self.initial_step_size, self.minimum_step_size), self.maximum_step_size
        )
        try:
            self.validate()
        except ValidationError:
            for name, value in previous.items():
                setattr(self, name, value)
            raise

        if "initial_step_size" in settings:
            self.next_step_size = min(self.next_step_size, self.initial_step_size)

        self.next_step_size = min(
            max(self.next_step_size, self.minimum_step_size), self.maximum_step_size
        )
        if self.failure_ceiling is not None and self.failure_ceiling >= self.maximum_step_size:
            self.failure_ceiling = None
        self.use_constant_step_size = (
            self.initial_step_size == self.maximum_step_size
            and self.initial_step_size == self.minimum_step_size
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that the configuration is usable.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If any setting is out of range or inconsistent with another.
        """
        if not self.simulation_time > 0:
            report.error(source=self, message="`simulation_time` must be positive")
        if not 0 < self.minimum_step_size <= self.initial_step_size <= self.maximum_step_size:
            report.error(
                source=self,
                message="step sizes must satisfy `0 < minimum_step_size <= initial_step_size <= "
                "maximum_step_size`",
            )
        if not 0 < self.backoff_factor < 1:
            report.error(
                source=self, message="`backoff_factor` must be between 0 and 1, exclusive"
            )
        if not 0 < self.aggressive_backoff_factor <= self.backoff_factor:
            report.error(
                source=self,
                message="`aggressive_backoff_factor` must be positive and no larger than `backoff_factor`",
            )
        if not 0 < self.step_size_smoothing <= 1:
            report.error(
                source=self, message="`step_size_smoothing` must be above 0 and at most 1"
            )
        if not self.maximum_growth_per_step > 1:
            report.error(source=self, message="`maximum_growth_per_step` must be above 1")
        if not self.post_failure_growth_limit >= 1:
            report.error(source=self, message="`post_failure_growth_limit` must be at least 1")
        if self.ramp_up_factor is not None and not self.ramp_up_factor > 1:
            report.error(source=self, message="`ramp_up_factor` must be above 1 when given")
        if not self.maximum_cfl > 0:
            report.error(source=self, message="`maximum_cfl` must be positive")
        if not 0 < self.cfl_safety_margin <= 1:
            report.error(source=self, message="`cfl_safety_margin` must be above 0 and at most 1")
        if not 0 < self.target_utilization < 0.9:
            report.error(source=self, message="`target_utilization` must be above 0 and below 0.9")
        if self.target_stretch < 0:
            report.error(source=self, message="`target_stretch` cannot be negative")
        if self.maximum_rejections < 1:
            report.error(source=self, message="`maximum_rejections` must be at least 1")
        if self.growth_cooldown_steps < 0:
            report.error(source=self, message="`growth_cooldown_steps` cannot be negative")
        if self.newton_iteration_target < 1:
            report.error(source=self, message="`newton_iteration_target` must be at least 1")
        if self.newton_growth_damping < 0:
            report.error(source=self, message="`newton_growth_damping` cannot be negative")
        if not self.fast_growth_limit > 1:
            report.error(source=self, message="`fast_growth_limit` must be above 1")
        if self.fast_growth_stretch < 0:
            report.error(source=self, message="`fast_growth_stretch` cannot be negative")
        if self.fast_growth_recovery_steps < 0:
            report.error(source=self, message="`fast_growth_recovery_steps` cannot be negative")
        if self.metrics_history_size < 1 or self.failure_memory_window < 1:
            report.error(
                source=self,
                message="`metrics_history_size` and `failure_memory_window` must be at least 1",
            )

    @property
    def growth_is_fast(self) -> Boolean:
        """
        Returns `True` while the size may follow the Newton iterations: no step has been rejected
        yet, or `fast_growth_recovery_steps` good steps have passed since the last rejection.
        """
        return (
            not self.has_failed or self.steps_since_last_failure >= self.fast_growth_recovery_steps
        )

    @property
    def time_tolerance(self) -> Number:
        """
        Returns how close two times must be to count as the same, in `unit_system`'s native time unit.
        Scaled to the length of the run so it stays above floating point error.
        """
        return 1e-9 * max(self.simulation_time, 1.0)

    @property
    def next_step(self) -> int:
        """Returns the next time step count (1-indexed)."""
        return self.step + 1

    def done(self) -> Boolean:
        """Returns `True` once the simulation has reached its end criteria."""
        if self.elapsed_time >= self.simulation_time - self.time_tolerance:
            return True
        return self.maximum_steps is not None and self.step >= self.maximum_steps

    @property
    def time_remaining(self) -> Number:
        """Returns remaining simulation time, in `unit_system`'s native time unit."""
        remaining = self.simulation_time - self.elapsed_time
        return 0.0 if remaining <= self.time_tolerance else remaining

    @property
    def is_last_step(self) -> Boolean:
        """Returns `True` if the latest accepted step completed the simulation."""
        return self.done()

    @property
    def next_target_time(self) -> Number:
        """
        Returns the next time the clock must land on. The earliest time target after the current time,
        or `simulation_time` if that comes first. A constant step size with
        `enforce_constant_step_size` ignores `time_targets`.
        """
        if self.use_constant_step_size and self.enforce_constant_step_size:
            return self.simulation_time

        target = self.time_targets.next_after(self.elapsed_time, tolerance=self.time_tolerance)
        if target is None or target > self.simulation_time:
            return self.simulation_time
        return target

    @property
    def average_cfl(self) -> Number | None:
        """Returns average CFL over the recent window, or None if no data."""
        if not self._cfl_window:
            return None
        return sum(self._cfl_window) / len(self._cfl_window)

    @property
    def average_newton_iterations(self) -> Number | None:
        """Returns average Newton iterations over the recent window, or None if no data."""
        if not self._newton_window:
            return None
        return sum(self._newton_window) / len(self._newton_window)

    def compute_performance_factor(self) -> Number:
        """
        Derives a multiplicative adjustment factor from recent solver trends.

        Returns a value in (0.5, 1.0]. Values below 1.0 indicate the solver
        is under stress and growth should be dampened.
        """
        factor = 1.0

        average_cfl = self.average_cfl
        if average_cfl is not None and len(self._cfl_window) >= 3:
            if average_cfl > 0.75 * self.maximum_cfl:
                factor *= 0.95
            cfl_list = list(self._cfl_window)
            if len(cfl_list) >= 4:
                trend = cfl_list[-1] - cfl_list[0]
                if trend > 0.15:
                    factor *= 0.90

        average_newton_iterations = self.average_newton_iterations
        if average_newton_iterations is not None and len(self._newton_window) >= 3:
            if average_newton_iterations > 8:
                factor *= 0.85
            recent_newton_iterations = list(self._newton_window)[-3:]
            if len(recent_newton_iterations) == 3 and all(
                iteration_count > 10 for iteration_count in recent_newton_iterations
            ):
                factor *= 0.75

        return max(factor, 0.5)

    def check_mbe_violations(
        self,
        absolute_oil_mbe: Number | None = None,
        absolute_water_mbe: Number | None = None,
        absolute_gas_mbe: Number | None = None,
        total_absolute_mbe: Number | None = None,
        relative_oil_mbe: Number | None = None,
        relative_water_mbe: Number | None = None,
        relative_gas_mbe: Number | None = None,
        total_relative_mbe: Number | None = None,
    ) -> tuple[bool, list[str]]:
        """
        Checks if any MBE limits are violated. Errors are compared by magnitude, so a
        negative error counts the same as a positive one.

        :return: `(any_violated, message_list)`.
        """
        mbe_checks: list[tuple[Number | None, Number | None, str]] = [
            (absolute_oil_mbe, self.maximum_absolute_oil_mbe, "abs oil MBE"),
            (absolute_water_mbe, self.maximum_absolute_water_mbe, "abs water MBE"),
            (absolute_gas_mbe, self.maximum_absolute_gas_mbe, "abs gas MBE"),
            (total_absolute_mbe, self.maximum_total_absolute_mbe, "total abs MBE"),
            (relative_oil_mbe, self.maximum_relative_oil_mbe, "rel oil MBE"),
            (relative_water_mbe, self.maximum_relative_water_mbe, "rel water MBE"),
            (relative_gas_mbe, self.maximum_relative_gas_mbe, "rel gas MBE"),
            (total_relative_mbe, self.maximum_total_relative_mbe, "total rel MBE"),
        ]
        messages = []
        for actual, limit, label in mbe_checks:
            if limit is None or actual is None:
                continue
            if abs(actual) > limit:
                messages.append(f"{label}: |{abs(actual):.3e}| > {limit:.3e}")
        return bool(messages), messages

    def propose_step_size(self) -> Number:
        """
        Proposes the next time step size without updating any internal state.

        The proposal is the size the solver can currently sustain, shortened so the clock lands
        exactly on the next time target (or on `simulation_time`). A step may stretch up to
        `target_stretch` above the sustainable size to reach a target that is just out of reach
        (`fast_growth_stretch` if that is larger, while growth is fast and no failed size is
        held), but never beyond `maximum_step_size`. With `full_first_interval`, the first step
        is sustainable up to the first target. When the target is between one and two steps
        away the distance is halved, so no tiny leftover step is left behind. A step that
        lands on a target may be smaller than `minimum_step_size`.

        :return: Proposed time step size, in `unit_system`'s native time unit.
        """
        constant = self.use_constant_step_size
        dt = self.initial_step_size if constant else self.next_step_size
        horizon = self.next_target_time
        distance = horizon - self.elapsed_time
        if distance <= 0.0:
            return dt

        stretch = 0.0
        if not constant:
            stretch = self.target_stretch
            if self.growth_is_fast and self.failure_ceiling is None:
                stretch = max(stretch, self.fast_growth_stretch)
            if self.full_first_interval and self.step == 0 and not self.has_failed:
                dt = max(dt, min(distance, self.maximum_step_size))

        if distance <= dt * (1.0 + stretch):
            proposed = distance
        elif distance < 2.0 * dt:
            proposed = distance / 2.0
        else:
            proposed = dt

        if proposed > self.maximum_step_size * (1.0 + 1e-9):
            proposed = distance / math.ceil(distance / self.maximum_step_size - 1e-9)

        if constant and horizon < self.simulation_time and proposed < dt * (1.0 - 1e-9):
            if not self._constant_step_warned:
                self._constant_step_warned = True
                logger.warning(
                    "The constant step size is being shortened to land on time targets such as "
                    "event times and report times. Set `enforce_constant_step_size=True` to keep "
                    "every step constant instead."
                )

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Proposing time step of size %.6e for step %d at elapsed time %.4f "
                "(sustainable %.6e, next target %.6f)",
                proposed,
                self.next_step,
                self.elapsed_time,
                dt,
                horizon,
            )
        return proposed

    def reject_step(
        self,
        step_size: Number,
        *,
        maximum_cfl_encountered: Number | None = None,
        cfl_threshold: Number | None = None,
        newton_iterations: Integer | None = None,
        maximum_saturation_change: Number | None = None,
        maximum_allowed_saturation_change: Number | None = None,
        maximum_pressure_change: Number | None = None,
        maximum_allowed_pressure_change: Number | None = None,
        absolute_oil_mbe: Number | None = None,
        absolute_water_mbe: Number | None = None,
        absolute_gas_mbe: Number | None = None,
        total_absolute_mbe: Number | None = None,
        relative_oil_mbe: Number | None = None,
        relative_water_mbe: Number | None = None,
        relative_gas_mbe: Number | None = None,
        total_relative_mbe: Number | None = None,
        aggressive: Boolean = False,
    ) -> Number:
        """
        Registers a rejected time step and computes a smaller step size from the specific failure
        criteria encountered.

        Each diagnostic argument gives a proportional backoff factor and the most conservative
        one is applied to the step that failed (not to the size proposed before it, which a
        time target may have shortened). When the result would fall below the last known good
        size and the failure is not severe (backoff factor of 0.5 or more), it is held at 90% of
        that size so the timer does not over-cut.

        :param step_size: The step size that was rejected, in `unit_system`'s
            native time unit.
        :param aggressive: When True, the final factor is additionally capped
            by `aggressive_backoff_factor`. Intended for use after repeated
            consecutive rejections.
        :param maximum_cfl_encountered: Maximum CFL number observed during the
            attempted step.
        :param cfl_threshold: The CFL threshold that was active during the step.
            Falls back to `maximum_cfl` when None.
        :param newton_iterations: Number of Newton iterations attempted before
            the transport solve failed or was deemed too expensive.
        :param maximum_saturation_change: Maximum phase saturation change
            encountered during the attempted step (fraction, 0-1).
        :param maximum_allowed_saturation_change: The configured saturation
            change limit that was violated.
        :param maximum_pressure_change: Maximum absolute pressure change
            encountered during the attempted step, in the run's pressure unit.
        :param maximum_allowed_pressure_change: The configured pressure change
            limit that was violated, in the run's pressure unit.
        :param absolute_oil_mbe: Absolute oil material balance error.
        :param absolute_water_mbe: Absolute water material balance error.
        :param absolute_gas_mbe: Absolute gas material balance error,
            including dissolved gas contribution.
        :param total_absolute_mbe: Sum of all absolute phase MBEs.
        :param relative_oil_mbe: Oil MBE as a fraction of the previous-step oil
            pore volume.
        :param relative_water_mbe: Water MBE as a fraction of the previous-step
            water pore volume.
        :param relative_gas_mbe: Gas MBE as a fraction of the previous-step gas
            pore volume equivalent.
        :param total_relative_mbe: Total MBE as a fraction of the previous-step
            total pore volume.
        :return: The new sustainable time step size, in `unit_system`'s native
            time unit.
        :raises TimingError: If the number of consecutive rejections has reached
            `maximum_rejections`, if the step that failed was already at
            `minimum_step_size`, or if the step size is constant and so cannot be reduced.
        """
        if self.use_constant_step_size:
            raise TimingError(
                f"The step of size {step_size} was rejected, but the step size is constant "
                "and cannot be reduced. Allow a range between `minimum_step_size` and "
                "`maximum_step_size` to let the timer recover from rejected steps."
            )

        if self.rejection_count >= self.maximum_rejections:
            raise TimingError("Maximum number of consecutive time step rejections exceeded")

        if (
            self.minimum_step_size * (1.0 - 1e-9)
            <= step_size
            <= self.minimum_step_size * (1.0 + 1e-9)
        ):
            raise TimingError(
                f"The step of size {step_size} was rejected, but it is already at the minimum "
                f"step size {self.minimum_step_size}. Retrying it would fail the same way."
            )

        rejection_threshold = int(self.rejection_warning_fraction * self.maximum_rejections)
        if rejection_threshold <= self.rejection_count < self.maximum_rejections:
            logger.warning(
                "Time step rejection count (%d) is approaching maximum allowed (%d).",
                self.rejection_count,
                self.maximum_rejections,
            )

        self.failed_step_sizes.append(step_size)
        self.recent_metrics.append(
            StepMetrics(
                step=self.next_step,
                step_size=step_size,
                cfl=maximum_cfl_encountered,
                newton_iterations=newton_iterations,
                success=False,
            )
        )

        factor = self.compute_backoff_factor(
            maximum_cfl_encountered=maximum_cfl_encountered,
            cfl_threshold=cfl_threshold,
            newton_iterations=newton_iterations,
            maximum_saturation_change=maximum_saturation_change,
            maximum_allowed_saturation_change=maximum_allowed_saturation_change,
            maximum_pressure_change=maximum_pressure_change,
            maximum_allowed_pressure_change=maximum_allowed_pressure_change,
            absolute_oil_mbe=absolute_oil_mbe,
            absolute_water_mbe=absolute_water_mbe,
            absolute_gas_mbe=absolute_gas_mbe,
            total_absolute_mbe=total_absolute_mbe,
            relative_oil_mbe=relative_oil_mbe,
            relative_water_mbe=relative_water_mbe,
            relative_gas_mbe=relative_gas_mbe,
            total_relative_mbe=total_relative_mbe,
            aggressive=aggressive,
        )
        new_step_size = step_size * factor

        if (
            self.last_successful_step_size > 0.0
            and step_size > self.last_successful_step_size
            and factor >= 0.5
            and new_step_size < self.last_successful_step_size
        ):
            new_step_size = max(new_step_size, self.last_successful_step_size * 0.90)

        # A step below the minimum was shortened to land on a target and can be cut further
        if step_size >= self.minimum_step_size and new_step_size < self.minimum_step_size:
            logger.warning(
                "Step size %.6e would be below minimum %.6e. Clamping to minimum.",
                new_step_size,
                self.minimum_step_size,
            )
            new_step_size = self.minimum_step_size

        if self.full_first_interval and self.step == 0 and not self.has_failed:
            # The first step was longer than the size planned, so the cut is of that step
            self.next_step_size = max(self.next_step_size, step_size)

        self.next_step_size = min(self.next_step_size, new_step_size)
        self.failure_ceiling = step_size
        self.last_step_failed = True
        self.rejection_count += 1
        self.steps_since_last_failure = 0
        self.has_failed = True

        logger.debug(
            "Step size %.6e rejected (step %d, elapsed %.4f). Backoff factor: %.3f -> new size: %.6e",
            step_size,
            self.next_step,
            self.elapsed_time,
            factor,
            self.next_step_size,
        )
        return self.next_step_size

    def get_retry_size(self, *, failed_size: Number, proposed_size: Number) -> Number:
        """
        Returns the size to retry a refused step with: the proposal, but not below the minimum
        step size unless the step that failed was already below it (a step shortened to land on
        a time target), in which case it is cut from that step.

        :param failed_size: The step size that was refused.
        :param proposed_size: The smaller size the caller proposes for the retry.
        :returns: The size to retry with.
        """
        if failed_size <= self.minimum_step_size:
            return proposed_size
        return max(proposed_size, self.minimum_step_size)

    def compute_backoff_factor(
        self,
        *,
        maximum_cfl_encountered: Number | None = None,
        cfl_threshold: Number | None = None,
        newton_iterations: Integer | None = None,
        maximum_saturation_change: Number | None = None,
        maximum_allowed_saturation_change: Number | None = None,
        maximum_pressure_change: Number | None = None,
        maximum_allowed_pressure_change: Number | None = None,
        absolute_oil_mbe: Number | None = None,
        absolute_water_mbe: Number | None = None,
        absolute_gas_mbe: Number | None = None,
        total_absolute_mbe: Number | None = None,
        relative_oil_mbe: Number | None = None,
        relative_water_mbe: Number | None = None,
        relative_gas_mbe: Number | None = None,
        total_relative_mbe: Number | None = None,
        aggressive: Boolean = False,
    ) -> Number:
        """
        Computes the most conservative (smallest) backoff factor from all
        failure signals. Returns a value in (0, 1].
        """
        factors: list[Number] = []

        # CFL
        cfl_limit = (
            cfl_threshold
            if (cfl_threshold is not None and cfl_threshold > 0)
            else self.maximum_cfl
        )
        if maximum_cfl_encountered is not None and maximum_cfl_encountered > cfl_limit:
            ratio = maximum_cfl_encountered / cfl_limit
            if ratio > 2.0:
                factors.append(0.30)
            elif ratio > 1.5:
                factors.append(0.50)
            else:
                factors.append(max((cfl_limit * 0.90) / maximum_cfl_encountered, 0.60))

        # Saturation change
        saturation_utilization = compute_utilization(
            actual=maximum_saturation_change, limit=maximum_allowed_saturation_change
        )
        if saturation_utilization is not None and saturation_utilization > 1.0:
            if saturation_utilization > 3.0:
                factors.append(0.25)
            elif saturation_utilization > 2.0:
                factors.append(0.40)
            else:
                factors.append(max(1.0 / saturation_utilization, 0.50))

        # Pressure change
        pressure_utilization = compute_utilization(
            actual=maximum_pressure_change, limit=maximum_allowed_pressure_change
        )
        if pressure_utilization is not None and pressure_utilization > 1.0:
            if pressure_utilization > 3.0:
                factors.append(0.25)
            elif pressure_utilization > 2.0:
                factors.append(0.40)
            else:
                factors.append(max(1.0 / pressure_utilization, 0.50))

        # Newton iterations
        if newton_iterations is not None:
            if newton_iterations > 20:
                factors.append(0.30)
            elif newton_iterations > 15:
                factors.append(0.50)
            elif newton_iterations > 10:
                factors.append(0.70)

        # MBE violations
        mbe_pairs = [
            (absolute_oil_mbe, self.maximum_absolute_oil_mbe),
            (absolute_water_mbe, self.maximum_absolute_water_mbe),
            (absolute_gas_mbe, self.maximum_absolute_gas_mbe),
            (total_absolute_mbe, self.maximum_total_absolute_mbe),
            (relative_oil_mbe, self.maximum_relative_oil_mbe),
            (relative_water_mbe, self.maximum_relative_water_mbe),
            (relative_gas_mbe, self.maximum_relative_gas_mbe),
            (total_relative_mbe, self.maximum_total_relative_mbe),
        ]
        for actual, limit in mbe_pairs:
            utilization = compute_utilization(actual, limit)
            if utilization is not None and utilization > 1.0:
                if utilization > 3.0:
                    factors.append(0.40)
                elif utilization > 1.5:
                    factors.append(0.60)
                else:
                    factors.append(max(0.90 / utilization, 0.70))

        if factors:
            final = min(factors)
            if aggressive:
                final = min(final, self.aggressive_backoff_factor)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Backoff factor: %.3f (from %d criteria)", final, len(factors))
            return final

        # Fallback when no diagnostic information is available
        return self.aggressive_backoff_factor if aggressive else self.backoff_factor

    def is_acceptable(
        self,
        *,
        maximum_cfl_encountered: Number | None = None,
        cfl_threshold: Number | None = None,
        maximum_saturation_change: Number | None = None,
        maximum_allowed_saturation_change: Number | None = None,
        maximum_pressure_change: Number | None = None,
        maximum_allowed_pressure_change: Number | None = None,
        absolute_oil_mbe: Number | None = None,
        absolute_water_mbe: Number | None = None,
        absolute_gas_mbe: Number | None = None,
        total_absolute_mbe: Number | None = None,
        relative_oil_mbe: Number | None = None,
        relative_water_mbe: Number | None = None,
        relative_gas_mbe: Number | None = None,
        total_relative_mbe: Number | None = None,
        **kwargs: typing.Any,
    ) -> tuple[bool, str]:
        """
        Determines whether a completed time step meets all acceptance criteria.

        Each argument is checked against its corresponding configured limit.
        The first violated criterion causes an immediate `(False, message)`
        return; subsequent criteria are not evaluated. When all criteria pass
        `(True, 'Step acceptable')` is returned.

        This is for drivers that judge a step before committing it. `run` does not call it: a step
        is committed once it converges, so `run` refuses a step inside `solve_timestep` instead
        (the pressure and saturation limits) and tightens Newton for the balance limits.

        :param maximum_cfl_encountered: Maximum CFL number observed during the
            step. Checked against `cfl_threshold` (or `maximum_cfl` when
            `cfl_threshold` is `None`).
        :param cfl_threshold: The CFL threshold that was active during the step.
        :param maximum_saturation_change: Maximum phase saturation change
            encountered (fraction, 0-1).
        :param maximum_allowed_saturation_change: Configured saturation change
            limit. Both this and `maximum_saturation_change` must be non-`None`
            for the check to be active.
        :param maximum_pressure_change: Maximum absolute pressure change
            encountered (psi).
        :param maximum_allowed_pressure_change: Configured pressure change limit
            (psi). Both this and `maximum_pressure_change` must be non-`None`
            for the check to be active.
        :param absolute_oil_mbe: Absolute oil MBE (res ft³) to check against
            `maximum_absolute_oil_mbe`.
        :param absolute_water_mbe: Absolute water MBE (res ft³) to check against
            `maximum_absolute_water_mbe`.
        :param absolute_gas_mbe: Absolute gas MBE (res ft³) to check against
            `maximum_absolute_gas_mbe`.
        :param total_absolute_mbe: Total absolute MBE (res ft³) to check against
            `maximum_total_absolute_mbe`.
        :param relative_oil_mbe: Relative oil MBE fraction to check against
            `maximum_relative_oil_mbe`.
        :param relative_water_mbe: Relative water MBE fraction to check against
            `maximum_relative_water_mbe`.
        :param relative_gas_mbe: Relative gas MBE fraction to check against
            `maximum_relative_gas_mbe`.
        :param total_relative_mbe: Total relative MBE fraction to check against
            `maximum_total_relative_mbe`.
        :param kwargs: Additional keyword arguments forwarded from
            `StepResult.timer_context`; silently ignored.
        :return: Tuple of `(acceptable, message)`. `acceptable` is `True`
            when the step passes all checks. `message` describes the first
            violated criterion, or `'Step acceptable'` on success.
        """
        cfl_limit = cfl_threshold if cfl_threshold is not None else self.maximum_cfl
        if maximum_cfl_encountered is not None and maximum_cfl_encountered > cfl_limit:
            return (
                False,
                f"Maximum CFL ({cfl_limit}) violated. Encountered: {maximum_cfl_encountered}",
            )

        saturation_utilization = compute_utilization(
            actual=maximum_saturation_change, limit=maximum_allowed_saturation_change
        )
        if saturation_utilization is not None and saturation_utilization > 1.0:
            return (
                False,
                f"Maximum allowed saturation change ({maximum_allowed_saturation_change}) violated. "
                f"Encountered: {maximum_saturation_change}",
            )

        pressure_utilization = compute_utilization(
            actual=maximum_pressure_change, limit=maximum_allowed_pressure_change
        )
        if pressure_utilization is not None and pressure_utilization > 1.0:
            return (
                False,
                f"Maximum allowed pressure change ({maximum_allowed_pressure_change}) violated. "
                f"Encountered: {maximum_pressure_change}",
            )

        mbe_violated, mbe_messages = self.check_mbe_violations(
            absolute_oil_mbe=absolute_oil_mbe,
            absolute_water_mbe=absolute_water_mbe,
            absolute_gas_mbe=absolute_gas_mbe,
            total_absolute_mbe=total_absolute_mbe,
            relative_oil_mbe=relative_oil_mbe,
            relative_water_mbe=relative_water_mbe,
            relative_gas_mbe=relative_gas_mbe,
            total_relative_mbe=total_relative_mbe,
        )
        if mbe_violated:
            return False, "MBE limits violated: " + "; ".join(mbe_messages)

        return True, "Step acceptable"

    def add_time_targets(
        self, *sources: TimeTargetSource, start_date: datetime.datetime | None = None
    ) -> None:
        """
        Adds more times the timer must land on, to the ones it already has.

        :param sources: Anything `build_time_targets` accepts: a schedule, a deck file, elapsed
            times in `unit_system`'s native time unit, dates, `PeriodicTarget` or `TimeTargets`.
        :param start_date: The simulation's start date, needed for dates and for `DateEvent`.
        """
        self.time_targets = self.time_targets | build_time_targets(
            *sources, start_date=start_date, unit_system=self.unit_system
        )

    def update_time_targets(
        self, *sources: TimeTargetSource, start_date: datetime.datetime | None = None
    ) -> Boolean:
        """
        Makes the timer's time targets match `sources`, rebuilding them only if `sources` is not
        the same as in the previous call. Call it before every step of a run: a schedule is
        immutable, so editing one produces a new object, and passing that object is all it takes
        for added events to be landed on and removed events to stop being landed on.

        This replaces any targets the timer had, whether set directly or from an earlier call.
        A source counts as unchanged if it is the very same object, or an equal number or date.

        :param sources: Anything `build_time_targets` accepts.
        :param start_date: The simulation's start date, needed for dates and for `DateEvent`.
        :returns: `True` if the targets were rebuilt, `False` if nothing had changed.
        """
        previous = self._target_sources
        if (
            previous is not None
            and self._target_start_date == start_date
            and len(previous) == len(sources)
            and all(
                check_same_source(old, new) for old, new in zip(previous, sources, strict=True)
            )
        ):
            return False

        self.time_targets = build_time_targets(
            *sources, start_date=start_date, unit_system=self.unit_system
        )
        self._target_sources = sources
        self._target_start_date = start_date
        return True

    def snap_time(self, time: Number) -> Number:
        """
        Moves a time that landed within `time_tolerance` of a time target, or of
        `simulation_time`, onto it exactly, so an event at that time is never missed by
        floating point error.

        :param time: A clock value that may have landed just beside a target.
        :return: The target it landed on, or `time` itself if it landed on none.
        """
        tolerance = self.time_tolerance
        if abs(time - self.simulation_time) <= tolerance:
            return self.simulation_time
        if self.use_constant_step_size and self.enforce_constant_step_size:
            return time

        snapped = self.time_targets.snap(time, tolerance=tolerance)
        if snapped is None:
            return time
        return min(snapped, self.simulation_time)

    def accept_step(
        self,
        step_size: Number,
        *,
        maximum_cfl_encountered: Number | None = None,
        cfl_threshold: Number | None = None,
        newton_iterations: Integer | None = None,
        maximum_saturation_change: Number | None = None,
        maximum_allowed_saturation_change: Number | None = None,
        maximum_pressure_change: Number | None = None,
        maximum_allowed_pressure_change: Number | None = None,
        absolute_oil_mbe: Number | None = None,
        absolute_water_mbe: Number | None = None,
        absolute_gas_mbe: Number | None = None,
        total_absolute_mbe: Number | None = None,
        relative_oil_mbe: Number | None = None,
        relative_water_mbe: Number | None = None,
        relative_gas_mbe: Number | None = None,
        total_relative_mbe: Number | None = None,
    ) -> Number:
        """
        Registers an accepted time step and work out the step size the solver can sustain next.

        The CFL, saturation, pressure and material balance diagnostics each give the largest
        step the solver would tolerate, found by scaling the step just taken by how far the
        measurement sat from its target. That holds for a step that was shortened to land on a
        time target too. Newton iteration counts and recent trends adjust the sustainable size
        directly. The smallest result is the proposal. A proposal below the current size is
        adopted at once, apart from a small band (90% to 100% of the current size) where the
        size is held to avoid jitter. A proposal above the current size is limited by
        `maximum_growth_per_step` (or `ramp_up_factor` while comfortable), by recent failures,
        and by `step_size_smoothing`.

        While `growth_is_fast` and `newton_iterations` is given, none of that applies. The size is
        the step taken times `compute_newton_growth` (limited by `fast_growth_limit`, or
        `ramp_up_factor` when given), at least the current size if the step was shortened to
        land on a time target and was not hard, and no more than the step taken times what any
        stress signal allows. Recent failures still hold it under the failed size.

        :param step_size: The time step size that was just accepted, in
            `unit_system`'s native time unit.
        :param maximum_cfl_encountered: Maximum CFL number observed during the step.
        :param cfl_threshold: The CFL threshold that was active during the step.
            Falls back to `maximum_cfl` when `None`.
        :param newton_iterations: Number of Newton iterations taken by the
            transport solver. While growth is fast, the count sets the growth against
            `newton_iteration_target`. Otherwise counts above 10 reduce the step size, and counts
            below 4 allow growth when nothing else reports.
        :param maximum_saturation_change: Maximum phase saturation change
            encountered during the step (fraction, 0-1).
        :param maximum_allowed_saturation_change: Configured saturation change
            limit used to compute the utilization ratio.
        :param maximum_pressure_change: Maximum absolute pressure change
            encountered during the step, in the run's pressure unit.
        :param maximum_allowed_pressure_change: Configured pressure change limit
            used to compute the utilization ratio.
        :param absolute_oil_mbe: Absolute oil material balance error.
            Only used when `use_mbe_for_step_size` is `True`.
        :param absolute_water_mbe: Absolute water material balance error.
            Only used when `use_mbe_for_step_size` is `True`.
        :param absolute_gas_mbe: Absolute gas material balance error,
            including dissolved gas. Only used when `use_mbe_for_step_size`
            is `True`.
        :param total_absolute_mbe: Sum of all absolute phase MBEs.
            Only used when `use_mbe_for_step_size` is `True`.
        :param relative_oil_mbe: Oil MBE as a fraction of the previous-step oil
            pore volume. Only used when `use_mbe_for_step_size` is `True`.
        :param relative_water_mbe: Water MBE as a fraction of the previous-step
            water pore volume. Only used when `use_mbe_for_step_size` is `True`.
        :param relative_gas_mbe: Gas MBE as a fraction of the previous-step gas
            pore volume equivalent. Only used when `use_mbe_for_step_size`
            is `True`.
        :param total_relative_mbe: Total MBE as a fraction of the previous-step
            total pore volume. Only used when `use_mbe_for_step_size` is `True`.
        :return: The step size the solver can sustain next, in `unit_system`'s native
            time unit. Use `propose_step_size` for the size to actually take.
        :raises TimingError: If `step_size` exceeds the remaining simulation time,
            which indicates a bug in the calling time-stepping logic.
        """
        if step_size > self.time_remaining + self.time_tolerance:
            raise TimingError(
                f"Step size {step_size} exceeds remaining time {self.time_remaining}."
            )

        sustainable = (
            self.initial_step_size if self.use_constant_step_size else self.next_step_size
        )

        self.elapsed_time = self.snap_time(self.elapsed_time + step_size)
        self.step_size = step_size
        self.last_successful_step_size = step_size
        self.step += 1
        self.steps_since_last_failure += 1

        self.recent_metrics.append(
            StepMetrics(
                step=self.step,
                step_size=step_size,
                cfl=maximum_cfl_encountered,
                newton_iterations=newton_iterations,
                success=True,
            )
        )
        if maximum_cfl_encountered is not None and maximum_cfl_encountered > 0.0:
            self._cfl_window.append(maximum_cfl_encountered)
        if newton_iterations is not None and newton_iterations > 0:
            self._newton_window.append(int(newton_iterations))

        self.last_step_failed = False
        self.rejection_count = 0

        if self.use_constant_step_size:
            return self.initial_step_size

        # Each stress signal (CFL, saturation, pressure, MBE) grows with the step size, so a
        # step of any length says how large a step the solver can sustain: the step taken scaled
        # by how far the signal sat from its target. That stays valid for a step that was
        # shortened to land on a time target.
        stress_ratios: list[Number] = []
        utilizations: list[Number] = []

        cfl_limit = cfl_threshold if cfl_threshold is not None else self.maximum_cfl
        if maximum_cfl_encountered is not None and maximum_cfl_encountered > 0.0:
            stress_ratios.append(cfl_limit * self.cfl_safety_margin / maximum_cfl_encountered)
            utilizations.append(maximum_cfl_encountered / cfl_limit)

        signals: list[tuple[Number | None, Number | None]] = [
            (maximum_saturation_change, maximum_allowed_saturation_change),
            (maximum_pressure_change, maximum_allowed_pressure_change),
        ]
        if self.use_mbe_for_step_size:
            signals.extend([
                (absolute_oil_mbe, self.maximum_absolute_oil_mbe),
                (absolute_water_mbe, self.maximum_absolute_water_mbe),
                (absolute_gas_mbe, self.maximum_absolute_gas_mbe),
                (total_absolute_mbe, self.maximum_total_absolute_mbe),
                (relative_oil_mbe, self.maximum_relative_oil_mbe),
                (relative_water_mbe, self.maximum_relative_water_mbe),
                (relative_gas_mbe, self.maximum_relative_gas_mbe),
                (total_relative_mbe, self.maximum_total_relative_mbe),
            ])

        for actual, limit in signals:
            utilization = compute_utilization(
                None if actual is None else abs(float(actual)), limit
            )
            if utilization is not None and utilization > 0.0:
                stress_ratios.append(self.target_utilization / utilization)
                utilizations.append(utilization)

        clipped = step_size < sustainable * (1.0 - 1e-9)
        if newton_iterations is not None and newton_iterations > 0 and self.growth_is_fast:
            growth = compute_newton_growth(
                newton_iterations,
                target=self.newton_iteration_target,
                damping=self.newton_growth_damping,
                limit=(
                    self.fast_growth_limit if self.ramp_up_factor is None else self.ramp_up_factor
                ),
            )
            next_size = step_size * growth
            if clipped and growth >= 1.0:
                next_size = max(next_size, sustainable)

            for ratio in stress_ratios:
                next_size = min(next_size, step_size * ratio)
            proposal = next_size
        else:
            next_size, proposal = self.grow_gradually(
                step_size,
                sustainable=sustainable,
                clipped=clipped,
                newton_iterations=newton_iterations,
                stress_ratios=stress_ratios,
                utilizations=utilizations,
            )

        if self.failure_ceiling is not None:
            if self.failure_ceiling >= self.maximum_step_size:
                self.failure_ceiling = None
            else:
                next_size = min(next_size, FAILURE_CEILING_MARGIN * self.failure_ceiling)
                self.failure_ceiling *= FAILURE_CEILING_LOOSENING

        self.next_step_size = min(max(next_size, self.minimum_step_size), self.maximum_step_size)

        logger.debug(
            "Step %.6e accepted (step %d, elapsed %.4f). Sustainable next: %.6e (ratio %.3f)",
            step_size,
            self.step,
            self.elapsed_time,
            self.next_step_size,
            proposal / sustainable if sustainable else 1.0,
        )
        return self.next_step_size

    def grow_gradually(
        self,
        step_size: Number,
        *,
        sustainable: Number,
        clipped: Boolean,
        newton_iterations: Integer | None,
        stress_ratios: list[Number],
        utilizations: list[Number],
    ) -> tuple[Number, Number]:
        """
        Works out the next sustainable size by the gradual rules `accept_step` follows when
        growth is not fast: growth limited by `maximum_growth_per_step`, a cooldown after a
        failure and smoothing.

        :param step_size: The step just accepted.
        :param sustainable: The size the solver could sustain before that step.
        :param clipped: Whether that step was shortened below `sustainable`.
        :param newton_iterations: Newton iterations the step took, if reported.
        :param stress_ratios: How much larger the step could have been for each stress signal.
        :param utilizations: How much of its limit each stress signal used.
        :returns: The next size before the failure ceiling and the limits, and the size the
            signals proposed before growth was limited.
        """
        # Newton iteration counts and the recent trend do not scale with the step taken, so
        # they adjust the sustainable size directly.
        sustainable_ratios: list[Number] = []
        newton_is_easy = False
        if newton_iterations is not None:
            if newton_iterations > 10:
                sustainable_ratios.append(max(0.5, 10.0 / newton_iterations))
            elif newton_iterations < 4 and self.steps_since_last_failure >= 3:
                newton_is_easy = True

        if newton_is_easy and not stress_ratios and not clipped:
            sustainable_ratios.append(1.2)

        performance_factor = self.compute_performance_factor()
        if performance_factor < 1.0:
            sustainable_ratios.append(performance_factor)

        candidates: list[Number] = []
        if stress_ratios:
            candidates.append(step_size * min(stress_ratios))
        if sustainable_ratios:
            candidates.append(sustainable * min(sustainable_ratios))

        proposal = min(candidates) if candidates else sustainable
        if STEP_SIZE_HOLD_BAND * sustainable <= proposal < sustainable:
            proposal = sustainable

        if proposal <= sustainable:
            next_size = proposal
        else:
            cleared = self.steps_since_last_failure >= self.growth_cooldown_steps
            comfortable = (
                max(utilizations) < COMFORTABLE_UTILIZATION if utilizations else newton_is_easy
            )
            if not cleared:
                growth_cap = min(self.maximum_growth_per_step, self.post_failure_growth_limit)
            elif comfortable and self.ramp_up_factor is not None:
                growth_cap = self.ramp_up_factor
            else:
                growth_cap = self.maximum_growth_per_step

            allowed = min(proposal, sustainable * growth_cap)
            next_size = sustainable + self.step_size_smoothing * (allowed - sustainable)
        return next_size, proposal

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `Timer` with every time-valued field rescaled to `target`.

        Step sizes, simulation/elapsed time, time targets and step-size history are rescaled
        from `unit_system`'s native time unit to `target`'s, and the absolute material balance
        thresholds from its native volume unit to `target`'s. Every other field carries over.

        :param target: Desired `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the default.
        :returns: New `Timer` in `target`'s units, with accrued runtime state preserved and rescaled.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        time_factor = factors["time"]
        volume_factor = factors["volume"]

        converted = attrs.evolve(
            self,
            initial_step_size=scale(self.initial_step_size, time_factor),
            maximum_step_size=scale(self.maximum_step_size, time_factor),
            minimum_step_size=scale(self.minimum_step_size, time_factor),
            simulation_time=scale(self.simulation_time, time_factor),
            time_targets=self.time_targets.scaled(time_factor),
            maximum_absolute_oil_mbe=scale(self.maximum_absolute_oil_mbe, volume_factor),  # type: ignore[arg-type]
            maximum_absolute_water_mbe=scale(self.maximum_absolute_water_mbe, volume_factor),  # type: ignore[arg-type]
            maximum_absolute_gas_mbe=scale(self.maximum_absolute_gas_mbe, volume_factor),  # type: ignore[arg-type]
            maximum_total_absolute_mbe=scale(self.maximum_total_absolute_mbe, volume_factor),  # type: ignore[arg-type]
            unit_system=target,
        )

        converted.elapsed_time = scale(self.elapsed_time, time_factor)
        converted.step_size = scale(self.step_size, time_factor)
        converted.next_step_size = scale(self.next_step_size, time_factor)
        converted.step = self.step
        converted.last_step_failed = self.last_step_failed
        converted.rejection_count = self.rejection_count
        converted.steps_since_last_failure = self.steps_since_last_failure
        converted.has_failed = self.has_failed
        converted.last_successful_step_size = scale(self.last_successful_step_size, time_factor)
        converted.failure_ceiling = scale(self.failure_ceiling, time_factor)
        converted._constant_step_warned = self._constant_step_warned
        converted.recent_metrics = deque(
            (
                attrs.evolve(metrics, step_size=scale(metrics.step_size, time_factor))
                for metrics in self.recent_metrics
            ),
            maxlen=int(self.metrics_history_size),
        )
        converted.failed_step_sizes = deque(
            (scale(failed_size, time_factor) for failed_size in self.failed_step_sizes),
            maxlen=int(self.failure_memory_window),
        )
        converted._cfl_window = deque(self._cfl_window, maxlen=int(self.metrics_history_size))
        converted._newton_window = deque(
            self._newton_window, maxlen=int(self.metrics_history_size)
        )
        return converted

    def dump_state(self) -> TimerState:
        """
        Serializes the current timer state to a dictionary. `time_targets` are not included,
        since they are rebuilt from the schedule and the deck when a run is restarted.
        """
        return {
            "initial_step_size": self.initial_step_size,
            "maximum_step_size": self.maximum_step_size,
            "minimum_step_size": self.minimum_step_size,
            "simulation_time": self.simulation_time,
            "unit_system": self.unit_system.value,
            **{name: getattr(self, name) for name in TIMER_SETTING_NAMES},  # type: ignore[typeddict-item]
            "elapsed_time": self.elapsed_time,
            "step": self.step,
            "step_size": self.step_size,
            "next_step_size": self.next_step_size,
            "last_step_failed": self.last_step_failed,
            "rejection_count": self.rejection_count,
            "steps_since_last_failure": self.steps_since_last_failure,
            "has_failed": self.has_failed,
            "last_successful_step_size": self.last_successful_step_size,
            "failure_ceiling": self.failure_ceiling,
            "recent_metrics": [
                typing.cast(StepMetricsDict, attrs.asdict(metrics))
                for metrics in self.recent_metrics
            ],
            "failed_step_sizes": list(self.failed_step_sizes),
        }  # type: ignore[return-value]

    @classmethod
    def load_state(cls, state: TimerState, *, time_targets: TimeTargets | None = None) -> Self:
        """
        Reconstructs a timer from a previously saved state dictionary. Settings missing
        from `state` take the class defaults.

        :param state: A dictionary from `dump_state`.
        :param time_targets: The times the restarted run must land on. Rebuild them from the
            schedule and the deck, since they are not part of the saved state.
        :raises ValidationError: If a required key is missing.
        """
        required_keys = {
            "initial_step_size",
            "maximum_step_size",
            "minimum_step_size",
            "simulation_time",
            "elapsed_time",
            "step",
            "step_size",
        }
        missing = required_keys - set(state.keys())
        if missing:
            raise ValidationError(f"Timer state missing required keys: {missing}")

        params: dict[str, typing.Any] = {
            name: state[name]  # type: ignore[literal-required]
            for name in (
                "initial_step_size",
                "maximum_step_size",
                "minimum_step_size",
                "simulation_time",
                *TIMER_SETTING_NAMES,
            )
            if name in state
        }
        params["unit_system"] = UnitSystem(state.get("unit_system", UnitSystem.FIELD.value))
        if time_targets is not None:
            params["time_targets"] = time_targets
        timer = cls(**params)

        timer.elapsed_time = state.get("elapsed_time", 0.0)
        timer.step = state.get("step", 0)
        timer.step_size = state.get("step_size", 0.0)
        timer.next_step_size = state.get("next_step_size", state["step_size"])
        timer.last_step_failed = state.get("last_step_failed", False)
        timer.rejection_count = state.get("rejection_count", 0)
        timer.steps_since_last_failure = state.get(
            "steps_since_last_failure", timer.growth_cooldown_steps
        )
        timer.has_failed = state.get("has_failed", bool(state.get("failed_step_sizes")))
        timer.last_successful_step_size = state.get(
            "last_successful_step_size", state["step_size"]
        )
        timer.failure_ceiling = state.get("failure_ceiling")

        recent_metrics = deque(
            [StepMetrics(**metrics) for metrics in state.get("recent_metrics", [])],
            maxlen=int(timer.metrics_history_size),
        )
        timer.recent_metrics = recent_metrics
        timer.failed_step_sizes = deque(
            state.get("failed_step_sizes", []), maxlen=int(timer.failure_memory_window)
        )

        for metrics in recent_metrics:
            if metrics.success:
                if metrics.cfl is not None and metrics.cfl > 0.0:
                    timer._cfl_window.append(metrics.cfl)
                if metrics.newton_iterations is not None and metrics.newton_iterations > 0:
                    timer._newton_window.append(int(metrics.newton_iterations))

        logger.debug(
            "Timer state loaded: step %d, elapsed %.4f, step_size %.6e",
            timer.step,
            timer.elapsed_time,
            timer.step_size,
        )
        return timer

    def update(self, **changes: typing.Any) -> Self:
        """
        Returns a copy with the fields given changed, each as a new value or a function of the
        current one. See `bores.update`.

        The copy is a fresh timer: its configuration is kept, and its elapsed time, step count
        and failure memory start over. To tune a running timer, use `retune`.

        :param changes: The fields to change, by name.
        :returns: The new object, or this one if nothing changes.
        :raises ValidationError: If a name is not a field that can be updated, or the result is
            not valid.
        """
        return update(self, **changes)
