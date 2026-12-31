"""
User-defined calculations recorded at selected accepted steps.

A `Metric` gives a calculation a name and optionally a display unit, number format, and evaluation
interval. Its function receives a `MetricContext` with information about the run and the accepted
step. Use `context.report` for values already in the step report; `context.state()` builds the full
model state on demand and copies its arrays.

Pass metrics to `bores.run(case, metrics=[...])` or `case.run(metrics=[...])`. By default, each
metric is evaluated after every accepted step; set `every` to evaluate it less often. Rejected
steps do not produce metrics. A value of `None` omits that metric for the step.

Values are added to `StepReport.metrics`. `HistoryObserver.steps_table()` includes them as columns;
the log, progress bar, and live panel display them when those observers are enabled. Built-in
metrics, all read from the step report so they cost nothing: `process_rss` and `peak_rss` (process
memory in MiB), `maximum_cnv`, `maximum_mass_balance_error`, `pressure_spread`,
`seconds_per_newton_iteration` and `minimum_bottom_hole_pressure`. `DEFAULT_METRICS` is all of
them.

```python
import bores
from bores.simulation.monitoring import MetricContext


@bores.metric(name="mean_pressure", every=5)
def mean_pressure(context: MetricContext) -> float:
    return context.report.average_pressure


history = bores.HistoryObserver()
for _ in bores.run(
    case,
    metrics=[mean_pressure, bores.process_rss],
    observers=[history],
    display="panel",
):
    pass

history.steps_table()
```
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import subprocess
import sys
import typing

import attrs
import numpy as np

from bores.constants import c
from bores.errors import ValidationError
from bores.types import Integer, Number

logger = logging.getLogger(__name__)

if typing.TYPE_CHECKING:
    from bores.simulation.monitoring.reports import RunInfo, StepReport

__all__ = [
    "DEFAULT_METRICS",
    "Metric",
    "MetricContext",
    "MetricRecorder",
    "count_bytes",
    "maximum_cnv",
    "maximum_mass_balance_error",
    "metric",
    "minimum_bottom_hole_pressure",
    "peak_rss",
    "pressure_spread",
    "process_rss",
    "render_metrics",
    "seconds_per_newton_iteration",
]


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

    def __call__(self, context: MetricContext) -> Number | None:
        """
        Evaluate the metric for the step.

        :param context: The accepted step.
        :returns: The value, or `None` for no value at this step.
        """
        return self.compute(context)

    def __reduce__(self) -> tuple[typing.Callable[..., Metric], tuple[typing.Any, ...]]:
        """
        Pickles the function by its module and name. Under `@metric` that name holds the `Metric`,
        not the function, which a plain pickle refuses, so the function is then found through it.
        """
        settings = (self.name, self.unit, self.format, self.every)
        module = getattr(self.compute, "__module__", None)
        qualified_name = getattr(self.compute, "__qualname__", None)
        if module is not None and qualified_name is not None:
            try:
                named = find_by_name(module=module, qualified_name=qualified_name)
            except (ImportError, AttributeError):
                named = None
            if isinstance(named, Metric) and named.compute is self.compute:
                return load_decorated_metric, (module, qualified_name, *settings)
        return Metric, (self.name, self.compute, *settings[1:])


def find_by_name(*, module: str, qualified_name: str) -> typing.Any:
    """
    Imports a module and looks up what a dotted name in it holds.

    :param module: Name of the module.
    :param qualified_name: The `__qualname__` of what to find.
    :returns: What the name holds.
    :raises ImportError: If the module cannot be imported.
    :raises AttributeError: If it has no such name, as for a function made inside another.
    """
    return functools.reduce(getattr, qualified_name.split("."), importlib.import_module(module))


def load_decorated_metric(
    module: str, qualified_name: str, name: str, unit: str, format: str, every: Integer
) -> Metric:
    """
    Rebuilds a pickled metric whose function was decorated with `@metric`.

    :param module: Module the function is in.
    :param qualified_name: The function's name, which holds the decorated `Metric`.
    :param name: Name of the metric.
    :param unit: Unit the value is shown with.
    :param format: Format of the value.
    :param every: Evaluated at every this many accepted steps.
    :returns: The metric.
    """
    decorated = find_by_name(module=module, qualified_name=qualified_name)
    return Metric(name=name, compute=decorated.compute, unit=unit, format=format, every=every)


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


_process: tuple[int, typing.Any] | None = None
"""The `psutil.Process` of this process and the id it was made for, kept since making one costs
three times what a reading does. A forked child has another id and gets its own."""


def read_linux_rss() -> Number | None:
    """
    Reads the resident memory of this process from the Linux `statm` file.

    :returns: MiB, `None` where the file is not there or is not read.
    """
    try:
        with open("/proc/self/statm") as file:
            pages = int(file.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def read_ps_rss() -> Number | None:
    """
    Reads the resident memory of this process by asking `ps`, as macOS and other Unix systems
    without `/proc` allow.

    :returns: MiB, `None` where `ps` is not there or does not answer in kilobytes.
    """
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=True,
        )
        return int(result.stdout.split()[0]) / 2**10
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def read_windows_rss() -> Number | None:
    """
    Reads the working set of this process through the `GetProcessMemoryInfo` call of the Windows
    API, which needs nothing installed.

    :returns: MiB, `None` where the call is not there or fails.
    """
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = (
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            )

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        windll = ctypes.windll  # type: ignore[attr-defined]
        get_current_process = windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_memory_info = windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        )
        if not get_memory_info(get_current_process(), ctypes.byref(counters), counters.cb):
            return None
        return counters.WorkingSetSize / 2**20
    except (ImportError, OSError, AttributeError, ValueError):
        return None


def read_process_rss() -> Number | None:
    """
    Resident memory of this process in MiB, `None` where it cannot be read.

    `psutil` is used where it is installed, on any system. Without it Linux reads `/proc`, macOS
    and other Unix systems ask `ps`, and Windows calls its API through `ctypes`.

    :returns: MiB, or `None`.
    """
    global _process
    try:
        import psutil

        if _process is None or _process[0] != os.getpid():
            _process = (os.getpid(), psutil.Process())
        return _process[1].memory_info().rss / 2**20
    except ImportError:
        pass
    except Exception:
        # A process that psutil cannot read is read the other ways
        pass

    if sys.platform.startswith("linux"):
        return read_linux_rss()
    if sys.platform == "win32":
        return read_windows_rss()
    return read_ps_rss()


PROCESS_STATUS_FILE = "/proc/self/status"
"""
File where Linux keeps the memory peak of the process (`VmHWM`). A fact of the system, so it is
fixed on purpose.
"""


def read_status_peak() -> Number | None:
    """
    Reads the memory peak that Linux keeps for this process. Unlike `ru_maxrss` it starts again
    when the process is replaced by a new program, so a worker that was spawned from a large parent
    does not inherit the parent's peak.

    :returns: Largest resident memory in MiB, `None` where the file or the line is not there.
    """
    try:
        with open(PROCESS_STATUS_FILE) as file:
            for line in file:
                if line.startswith("VmHWM:"):
                    # `VmHWM:     13472 kB`
                    return int(line.split()[1]) / 2**10
    except (OSError, ValueError, IndexError):
        pass
    return None


def read_peak_rss() -> Number | None:
    """Largest resident memory this process has had, in MiB, `None` where it cannot be read."""
    peak = read_status_peak()
    if peak is not None:
        return peak

    try:
        import resource
    except ImportError:
        # Windows has no `resource`, but keeps the peak itself
        try:
            import psutil

            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        except ImportError:
            return None
        return None if peak is None else peak / 2**20

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, KiB elsewhere
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def get_maximum_cnv(context: MetricContext) -> Number | None:
    """Largest convergence measure (CNV) of the step's last Newton iteration."""
    return max(context.report.cnv) if context.report.cnv else None


def get_maximum_mass_balance_error(context: MetricContext) -> Number | None:
    """Largest absolute mass balance error of the step, over the components."""
    balance = context.report.mass_balance
    return max(abs(value) for value in balance) if balance else None


def get_seconds_per_newton_iteration(context: MetricContext) -> Number | None:
    """Wall time of the step, its cuts included, per Newton iteration."""
    iterations = context.report.newton_iterations
    return context.report.wall_time / iterations if iterations > 0 else None


def get_minimum_bottom_hole_pressure(context: MetricContext) -> Number | None:
    """Lowest bottom-hole pressure of the wells that are flowing, `None` if none is."""
    pressures = [
        well.bottom_hole_pressure
        for well in context.report.wells
        if np.isfinite(well.bottom_hole_pressure)
    ]
    return min(pressures) if pressures else None


def get_process_rss(context: MetricContext) -> Number | None:
    """Resident memory of this process in MiB, `None` where it cannot be read."""
    return read_process_rss()


def get_peak_rss(context: MetricContext) -> Number | None:
    """Largest resident memory this process has had, in MiB, `None` where it cannot be read."""
    return read_peak_rss()


def get_pressure_spread(context: MetricContext) -> Number | None:
    """Highest cell pressure less the lowest."""
    return context.report.maximum_pressure - context.report.minimum_pressure


process_rss = Metric(
    name="process RSS",
    compute=get_process_rss,
    unit="MiB",
    format="{:,.0f}",
)
"""Resident memory of the process."""

peak_rss = Metric(
    name="peak RSS",
    compute=get_peak_rss,
    unit="MiB",
    format="{:,.0f}",
)
"""Largest resident memory the process has had."""

maximum_cnv = Metric(name="max CNV", compute=get_maximum_cnv, format="{:.3e}")
"""Largest convergence measure (CNV) of the step: how far the worst cell is from converged."""

maximum_mass_balance_error = Metric(
    name="max mass balance error", compute=get_maximum_mass_balance_error, format="{:.3e}"
)
"""Largest absolute mass balance error of the step over the components."""

pressure_spread = Metric(
    name="pressure spread",
    compute=get_pressure_spread,
)
"""Highest cell pressure less the lowest, in the pressure unit of the case."""

seconds_per_newton_iteration = Metric(
    name="s per Newton iteration",
    compute=get_seconds_per_newton_iteration,
    unit="s",
    format="{:.3g}",
)
"""Wall time of the step per Newton iteration: what an iteration costs, as the run goes on."""

minimum_bottom_hole_pressure = Metric(
    name="min BHP", compute=get_minimum_bottom_hole_pressure, format="{:,.1f}"
)
"""Lowest bottom-hole pressure of the flowing wells."""

DEFAULT_METRICS = (
    maximum_cnv,
    maximum_mass_balance_error,
    pressure_spread,
    seconds_per_newton_iteration,
    minimum_bottom_hole_pressure,
    process_rss,
)
"""Built-in metrics."""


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


def to_number(value: typing.Any) -> Number | None:
    """
    Makes a plain Python number of what a metric returned, which any process can read and any file
    can hold.

    :param value: A number of any kind, or an array with one entry. `None` stays `None`.
    :returns: An `int` for a whole-number or boolean type, else a `float`.
    :raises TypeError: If it is no number.
    :raises ValueError: If it is text that is no number.
    """
    if value is None:
        return None
    if isinstance(value, (int, np.integer, np.bool_)):
        return int(value)
    return float(value)


class MetricRecorder:
    """Evaluates the metrics of a run, isolating a metric that fails from the run."""

    def __init__(
        self, metrics: typing.Sequence[Metric], maximum_consecutive_failures: Integer | None = None
    ) -> None:
        """
        Initialize a recorder for the supplied metrics.

        :param metrics: The metrics of the run, with unique names.
        :param maximum_consecutive_failures: Failures in a row after which a metric is dropped
            from the run. Defaults to `c.METRIC_MAXIMUM_CONSECUTIVE_FAILURES`.
        :raises ValidationError: If a metric name is repeated.
        """
        names = [one.name for one in metrics]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValidationError(
                f"Metric names must be unique, repeated: {', '.join(duplicates)}"
            )
        self.metrics = tuple(metrics)
        self.maximum_consecutive_failures: Integer = (
            c.METRIC_MAXIMUM_CONSECUTIVE_FAILURES
            if maximum_consecutive_failures is None
            else maximum_consecutive_failures
        )
        """Failures in a row after which a metric is dropped from the run."""
        self.failures: dict[str, int] = dict.fromkeys(names, 0)
        self.dropped: set[str] = set()

    def evaluate(self, context: MetricContext) -> dict[str, Number]:
        """
        The metrics due at this step. A metric that raises or gives no number is warned about once, recorded as `NaN`
        and dropped after `maximum_consecutive_failures` failures in a row. One that returns
        `None` is left out of the result.

        :param context: The accepted step.
        :returns: Value by name.
        """
        values: dict[str, Number] = {}
        for metric in self.metrics:
            if metric.name in self.dropped or context.report.step % metric.every:
                continue
            try:
                value = to_number(metric.compute(context))
            except Exception as error:
                self.failures[metric.name] += 1
                if self.failures[metric.name] == 1:
                    logger.warning(
                        "Metric %r failed and is recorded as NaN: %s: %s",
                        metric.name,
                        type(error).__name__,
                        error,
                    )

                if self.failures[metric.name] >= self.maximum_consecutive_failures:
                    self.dropped.add(metric.name)
                values[metric.name] = float("nan")
                continue

            self.failures[metric.name] = 0
            if value is not None:
                values[metric.name] = value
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
