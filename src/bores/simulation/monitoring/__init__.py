"""
Watching a run: what each step did, as data, and ready-made ways to look at it.

The run loop (`bores.simulation.case.run`) reports to *observers* (`RunObserver`). It never draws
anything itself, so a headless run, a notebook, a terminal and a test all watch the same events. A
report is frozen data (numbers, tuples, names), so an observer can keep it, send it elsewhere or
write it out. An observer is a subclass of `RunObserver`, or any object with one or more of its
hooks.

Ready-made observers: `HistoryObserver` keeps every report and turns them into tables,
`LogObserver` writes a line per step, `ProgressObserver` is a progress bar over the simulated time
and `LivePanelObserver` is a live terminal panel with the solver's health and the wells.

A `Metric` is a quantity you define yourself. It is calculated from each step and recorded with the
reports. An ensemble is watched through an `EnsembleObserver`, which builds on this package.
"""

from bores.simulation.monitoring.displays import (
    Display,
    LogObserver,
    ProgressObserver,
    build_display_observer,
)
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import DEFAULT_METRICS, Metric, MetricContext, metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.panel import PANEL_SECTIONS, LivePanelObserver, PanelSection
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport, WellReport

__all__ = [
    "DEFAULT_METRICS",
    "PANEL_SECTIONS",
    "Display",
    "HistoryObserver",
    "LivePanelObserver",
    "LogObserver",
    "Metric",
    "MetricContext",
    "PanelSection",
    "ProgressObserver",
    "RejectionReport",
    "RunInfo",
    "RunObserver",
    "StepReport",
    "WellReport",
    "build_display_observer",
    "metric",
]
