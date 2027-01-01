"""
The text reports of a run: the run report and the step table (`.PRT`), the well table, the material
balance, the convergence log (`.DBG`) and the message log (`.MSG`).

An `OutputPlan` lists the formats in `reports`. The numbers come from the step reports the run
gives its observers, and the messages from the log of the run, which a plan listens to without
changing the logging the application has set up.
"""

from .formats import BalanceReport as BalanceReport
from .formats import ConvergenceLog as ConvergenceLog
from .formats import MessageLog as MessageLog
from .formats import ReportFormat as ReportFormat
from .formats import RunReport as RunReport
from .formats import StepTable as StepTable
from .formats import WellTable as WellTable
from .observer import ReportObserver as ReportObserver
from .periods import ReportStepTable as ReportStepTable
from .sinks import CappedFileSink as CappedFileSink
