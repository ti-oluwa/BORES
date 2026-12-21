"""
User-defined metrics of a run, recorded once per accepted step.

A `Metric` is a name and a function of the `MetricContext` of the step that returns a number.
Pass metrics to `run(case, metrics=[...])` or `observe(case, metrics=[...])`: they are evaluated once
per accepted step and handed to every observer in `StepReport.metrics`, where the history table, the
log, the progress bar and the live panel show them. Memory metrics are built in (`process_rss`,
`peak_rss`).

```python
@metric(name="water_cut_wells", unit="")
def my_metric(context: MetricContext) -> float:
    return context.report.average_pressure * 2


for update in observe(case, metrics=[my_metric, process_rss]):
    ...
```
"""

from __future__ import annotations

import os
import sys
import typing
import warnings

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.simulation.observers import RunInfo, StepReport

__all__ = [
    "Metric",
    "MetricContext",
    "MetricRecorder",
    "count_bytes",
    "metric",
    "peak_rss",
    "process_rss",
    "render_metrics",
]

MAXIMUM_CONSECUTIVE_FAILURES = 3
"""Failures in a row after which a metric is dropped from the run."""


class MetricContext(typing.NamedTuple):
    """What a metric is given. It is read-only: do not modify or keep what it holds."""

    report: StepReport
    """The accepted step."""

    info: RunInfo
    """What the run is about."""

    state: typing.Callable[[], typing.Any]
    """Builds the `BlackOilModelState` at the end of the step. It costs a copy of every array, so
    call it only if the metric needs the fields."""


@attrs.frozen
class Metric:
    """A number recorded at the end of accepted steps."""

    name: str = attrs.field(validator=attrs.validators.min_len(1))
    """Name of the metric, the column of the history table. Unique within a run."""

    compute: typing.Callable[[MetricContext], Number | None]
    """Returns the value for the step, or `None` for no value at this step."""

    unit: str = ""
    """Unit the value is shown with."""

    format: str = "{:.4g}"
    """Format of the value in the log and the panel."""

    every: Integer = attrs.field(default=1, validator=attrs.validators.ge(1))
    """Evaluated at every this many accepted steps."""

    def render(self, value: Number) -> str:
        """The value as shown, with its unit."""
        text = self.format.format(value)
        return f"{text} {self.unit}" if self.unit else text


def metric(
    *, name: str, unit: str = "", format: str = "{:.4g}", every: Integer = 1
) -> typing.Callable[[typing.Callable[[MetricContext], Number | None]], Metric]:
    """
    Decorator that turns a function of the `MetricContext` into a `Metric`.

    :param name: Name of the metric.
    :param unit: Unit the value is shown with.
    :param format: Format of the value.
    :param every: Evaluated at every this many accepted steps.
    :returns: The decorator.
    """

    def decorate(compute: typing.Callable[[MetricContext], Number | None]) -> Metric:
        return Metric(name=name, compute=compute, unit=unit, format=format, every=every)

    return decorate


def read_process_rss() -> Number | None:
    """Resident memory of this process in MiB, `None` where it cannot be read."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        pass
    try:
        with open("/proc/self/statm") as file:
            pages = int(file.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, IndexError):
        return None


def read_peak_rss() -> Number | None:
    """Largest resident memory this process has had, in MiB, `None` where it cannot be read."""
    try:
        import resource
    except ImportError:
        return None

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, KiB elsewhere
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


process_rss = Metric(
    name="process_rss", compute=lambda context: read_process_rss(), unit="MiB", format="{:,.0f}"
)
"""Resident memory of the process."""

peak_rss = Metric(
    name="peak_rss", compute=lambda context: read_peak_rss(), unit="MiB", format="{:,.0f}"
)
"""Largest resident memory the process has had."""


def count_bytes(obj: object, *, _seen: set[int] | None = None) -> int:
    """
    The bytes of the arrays held by `obj`, looking through attrs classes, tuples, lists and dicts.
    An array that is reachable twice, or a view of one already counted, is counted once.

    :param obj: A workspace or any container of arrays.
    :returns: The total `nbytes`.
    """
    seen = set() if _seen is None else _seen
    if id(obj) in seen:
        return 0

    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        base = obj.base if isinstance(obj.base, np.ndarray) else obj
        if base is not obj:
            return count_bytes(base, _seen=seen)
        return int(obj.nbytes)

    if isinstance(obj, (str, bytes, int, float, bool)) or obj is None:
        return 0
    if isinstance(obj, dict):
        return sum(count_bytes(value, _seen=seen) for value in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(count_bytes(value, _seen=seen) for value in obj)

    if attrs.has(type(obj)):
        return sum(
            count_bytes(getattr(obj, field.name), _seen=seen) for field in attrs.fields(type(obj))
        )
    return 0


class MetricRecorder:
    """Evaluates the metrics of a run, isolating a metric that fails from the run."""

    def __init__(self, metrics: typing.Sequence[Metric]) -> None:
        names = [one.name for one in metrics]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValidationError(
                f"Metric names must be unique, repeated: {', '.join(duplicates)}"
            )
        self.metrics = tuple(metrics)
        self.failures: dict[str, int] = dict.fromkeys(names, 0)
        self.dropped: set[str] = set()

    def evaluate(self, context: MetricContext) -> dict[str, Number]:
        """
        The metrics due at this step. A metric that raises is warned about once, recorded as `NaN`
        and dropped after `MAXIMUM_CONSECUTIVE_FAILURES` failures in a row. One that returns
        `None` is left out of the result.

        :param context: The accepted step.
        :returns: Value by name.
        """
        values: dict[str, Number] = {}
        for one in self.metrics:
            if one.name in self.dropped or context.report.step % one.every:
                continue
            try:
                value = one.compute(context)
            except Exception as error:
                self.failures[one.name] += 1
                if self.failures[one.name] == 1:
                    warnings.warn(
                        f"Metric {one.name!r} failed and is recorded as NaN: "
                        f"{type(error).__name__}: {error}",
                        stacklevel=2,
                    )

                if self.failures[one.name] >= MAXIMUM_CONSECUTIVE_FAILURES:
                    self.dropped.add(one.name)
                values[one.name] = float("nan")
                continue

            self.failures[one.name] = 0
            if value is not None:
                values[one.name] = value
        return values


def render_metrics(metrics: typing.Sequence[Metric], values: typing.Mapping[str, Number]) -> str:
    """
    The values as `name=value unit` pairs, for a log line.

    :param metrics: The metrics of the run, which know their format and unit.
    :param values: Value by name, as in `StepReport.metrics`.
    :returns: The text, empty for no values.
    """
    by_name = {one.name: one for one in metrics}
    return " ".join(
        f"{name}={by_name[name].render(value) if name in by_name else value}"
        for name, value in values.items()
    )
