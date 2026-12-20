"""
**BORES**

3D 3-Phase Black-Oil Reservoir Simulation Framework.

@Author - Daniel T. Afolayan (ti-oluwa)
"""

# A deliberately short list. Everything here is already imported by `bores.simulation.run`, so these
# names add nothing to the import time; anything else is imported from its own module.
from .deck import DeckFile as DeckFile
from .simulation.case import SimulationCase as SimulationCase
from .simulation.case import load_case as load_case
from .simulation.metrics import Metric as Metric
from .simulation.metrics import metric as metric
from .simulation.metrics import peak_rss as peak_rss
from .simulation.metrics import process_rss as process_rss
from .simulation.observers import HistoryObserver as HistoryObserver
from .simulation.observers import LogObserver as LogObserver
from .simulation.observers import RunObserver as RunObserver
from .simulation.observers import observe as observe
from .simulation.options import NewtonOptions as NewtonOptions
from .simulation.run import run as run
from .simulation.run import running as running
from .simulation.run import stop as stop
from .types import UnitSystem as UnitSystem
from .wells.hydraulics.homogeneous import homogeneous_wellbore as homogeneous_wellbore

__all__ = [
    "DeckFile",
    "HistoryObserver",
    "LogObserver",
    "Metric",
    "NewtonOptions",
    "RunObserver",
    "SimulationCase",
    "UnitSystem",
    "homogeneous_wellbore",
    "load_case",
    "metric",
    "observe",
    "peak_rss",
    "process_rss",
    "run",
    "running",
    "stop",
]

# import logging
# import os

# from .analyses import *
# from .boundary_conditions import *
# from .config import *
# from .constants import *
# from .datastructures import *
# from .errors import *
# from .factories import *
# from .fluids import *
# from .fractures import *
# from .grids import *
# from .models import *
# from .precision import *
# from .rock_fluid import *
# from .serialization import *
# from .serialization import register_ndarray_serializers
# from .simulate import *
# from .solvers import *
# from .states import *
# from .stores import *
# from .streams import *
# from .tables import *
# from .timing import *
# from .types import *
# from .utils import *
# from .validation import *
# from .visualization import *
# from .wells import *

# logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:  %(message)s")
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)

# # Use custom ndarray serializer if `BORES_SAVE_RAW_NDARRAY != True`
# if os.getenv("BORES_SAVE_RAW_NDARRAY", "f").lower() not in (
#     "t",
#     "y",
#     "yes",
#     "true",
#     "1",
# ):
#     register_ndarray_serializers()

# use_64bit_precision()

# __version__ = "0.1.0"
