"""
**BORES**: Black-Oil Reservoir Simulation Framework.

@author - Daniel T. Afolayan (ti-oluwa)
"""

from .deck import DeckFile as DeckFile
from .logs import configure_logging as configure_logging
from .simulation.case import SimulationCase as SimulationCase
from .simulation.case import load_case as load_case
from .simulation.control import RunGroup as RunGroup
from .simulation.control import RunHandle as RunHandle
from .simulation.control import RunStatus as RunStatus
from .simulation.control import active_runs as active_runs
from .simulation.control import is_running as is_running
from .simulation.control import stop as stop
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
from .simulation.run import states_of as states_of
from .types import UnitSystem as UnitSystem
from .updates import update as update

__all__ = [
    "DEFAULT_METRICS",
    "DeckFile",
    "HistoryObserver",
    "LogObserver",
    "Metric",
    "NewtonOptions",
    "RunGroup",
    "RunHandle",
    "RunObserver",
    "RunStatus",
    "SimulationCase",
    "UnitSystem",
    "__version__",
    "active_runs",
    "configure_logging",
    "is_running",
    "load_case",
    "metric",
    "peak_rss",
    "process_rss",
    "run",
    "states_of",
    "stop",
    "update",
]

__version__ = "0.1.0"
