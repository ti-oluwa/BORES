"""
**BORES**: a fully implicit black-oil reservoir simulator for Python.

Load a deck, run it step by step, and stream every state to disk as it is born.

@author - Daniel T. Afolayan (ti-oluwa)
"""

from .deck import DeckFile as DeckFile
from .logs import configure_logging as configure_logging
from .simulation.case import SimulationCase as SimulationCase
from .simulation.case import load_case as load_case
from .simulation.metrics import DEFAULT_METRICS as DEFAULT_METRICS
from .simulation.metrics import Metric as Metric
from .simulation.metrics import metric as metric
from .simulation.metrics import peak_rss as peak_rss
from .simulation.metrics import process_rss as process_rss
from .simulation.observers import HistoryObserver as HistoryObserver
from .simulation.observers import LogObserver as LogObserver
from .simulation.observers import RunObserver as RunObserver
from .simulation.options import NewtonOptions as NewtonOptions
from .simulation.run import run as run
from .simulation.run import running as running
from .simulation.run import states_of as states_of
from .simulation.run import stop as stop
from .types import UnitSystem as UnitSystem

__all__ = [
    "DEFAULT_METRICS",
    "DeckFile",
    "HistoryObserver",
    "LogObserver",
    "Metric",
    "NewtonOptions",
    "RunObserver",
    "SimulationCase",
    "UnitSystem",
    "__version__",
    "configure_logging",
    "load_case",
    "metric",
    "peak_rss",
    "process_rss",
    "run",
    "running",
    "states_of",
    "stop",
]

__version__ = "0.1.0"
