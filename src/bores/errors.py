import typing

from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.simulation.case.results import RunSummary
    from bores.simulation.ensemble.results.base import EnsembleSummary

__all__ = [
    "ActionError",
    "BORESError",
    "CompilationError",
    "ComputationError",
    "DeserializationError",
    "EnsembleError",
    "EventError",
    "FileLockError",
    "MemoryLimitError",
    "ModelCompilationError",
    "PreconditionerError",
    "ScheduleError",
    "SerializableError",
    "SerializationError",
    "SimulationCaseError",
    "SimulationError",
    "SolverError",
    "StopSimulation",
    "StorageError",
    "StreamError",
    "SummaryError",
    "TimingError",
    "UnsafeDataError",
    "ValidationError",
    "WellConvergenceError",
]


class BORESError(Exception):
    """Base class for all BORES-related errors."""

    pass


class ValidationError(BORESError, ValueError):
    """Raised when input data fails validation checks."""

    pass


class NotSupportedError(BORESError, NotImplementedError):
    """Raised when a specific feature is currently unsupported"""

    pass


# Solver Errors
class PreconditionerError(BORESError):
    """Raised when there is an error related to preconditioners."""

    pass


class SolverError(BORESError):
    """Raised when a solver fails to solve the given matrix system either due to convergence or other issues."""

    pass


class WellConvergenceError(SolverError):
    """Raised when a well's connection pressures and rates don't settle within the iteration limit."""

    pass


class ComputationError(BORESError):
    """Raised when there is an error during numerical computations."""

    pass


# Simulation Errors
class SimulationError(BORESError):
    """Base class for simulation-related errors."""

    pass


class SimulationCaseError(SimulationError):
    """
    Raised when a `SimulationCase` cannot be loaded, is not valid, or fails while it runs. What
    broke a run is the `__cause__`.
    """

    def __init__(self, message: str, *, summary: "RunSummary | None" = None) -> None:
        """
        :param message: What is wrong with the case, or what ended its run.
        :param summary: What the run did until it failed. `None` if the case was not running.
        """
        super().__init__(message)
        self.summary = summary


class MemoryLimitError(SimulationCaseError):
    """
    Raised when a run needs more memory than its limit allows: before it starts, when the estimate
    of what it allocates is over the limit, or while it runs, when the process holds more than the
    limit. The message names the figures and what to change.
    """

    def __init__(
        self,
        message: str,
        *,
        summary: "RunSummary | None" = None,
        step: Integer | None = None,
        time: Number | None = None,
    ) -> None:
        """
        :param message: The estimate or the use, the limit, what is available and what to change.
        :param summary: What the run did until it was stopped. `None` if it had not started.
        :param step: The accepted step the run had reached, `None` if the run had not started.
        :param time: The simulation time in days the run had reached, `None` if it had not started.
        """
        super().__init__(message, summary=summary)
        self.step = step
        """The accepted step the run had reached, `None` if the run had not started."""

        self.time = time
        """The simulation time in days the run had reached, `None` if it had not started."""


class CaseLoadError(SimulationCaseError):
    """Raised when a `SimulationCase` fails to load from a file or other source."""

    pass


class CaseValidationError(SimulationCaseError, ValidationError):
    """Raised when a `SimulationCase` fails validation checks."""

    pass


class TimingError(SimulationError):
    """Raised when there is an error related to simulation timing."""

    pass


class EnsembleError(SimulationError):
    """
    Raised when members of an ensemble failed: more of them than its `maximum_failures`, or any when
    `EnsembleSummary.raise_for_failures` is called.
    """

    def __init__(self, message: str, *, summary: "EnsembleSummary | None" = None) -> None:
        """
        :param message: Which members failed.
        :param summary: What the ensemble did, with the result of every member that ended.
        """
        super().__init__(message)
        self.summary = summary


class StopSimulation(Exception):
    """Raised to signal that the simulation should stop gracefully."""

    pass


class StreamError(SimulationError):
    """Raised when there is an error related to streaming operations."""

    pass


# Serialization Errors
class SerializableError(BORESError):
    """Raised for errors related to the `Serializable` API."""

    pass


class SerializationError(SerializableError):
    """Raised for errors related to serialization of objects."""

    pass


class DeserializationError(SerializableError):
    """Raised for errors related to deserialization of objects."""

    pass


# Storage Errors
class StorageError(BORESError):
    """Raised when there is an error related to data storage operations."""

    pass


class UnsafeDataError(StorageError):
    """
    Raised when a file asks for something BORES does not do for a file: a codec that runs code, a
    reference to another file, or more memory than the limits allow. It is not a `ValueError` or an
    `OSError`, so no handler takes it for a damaged file.
    """


class UnsafePathError(StorageError):
    """
    Raised when a path leads out of the directory it belongs to, or through a symbolic link where
    none is expected. It is not a `ValueError` or an `OSError`, so no handler takes it for a damaged
    file and runs the member again, which deletes files.
    """


class OutputFormatError(StorageError):
    """
    Raised when a result file (a record file such as a summary, restart or grid file) is damaged,
    or is not of the format it is read as: a block that does not end where it began, a type that
    does not exist, a count that is negative, or text where a number belongs. A file that is only
    cut off at its end is not an error: its whole records are served.
    """


class FileLockError(BORESError, TimeoutError):
    """
    Raised when a `FileLock` is still held by another holder after the time it may wait. It is a
    `TimeoutError` too, so code that waits for a lock can catch that.
    """

    def __init__(self, message: str, *, holder: Integer | None = None) -> None:
        """
        :param message: What was locked, and who holds it.
        :param holder: The process id of the holder, `None` if it is not known.
        """
        super().__init__(message)
        self.holder = holder
        """The process id of the holder, `None` if it is not known."""


class LocalLocksError(BORESError):
    """
    Raised when a `FileLock` was asked to refuse a file system whose locks keep out only the
    processes of this machine (NFS mounted with `nolock` or `local_lock`, SMB with `nobrl`,
    sshfs), since two machines could then hold it at once.
    """


# Gridding Errors
class GridError(BORESError):
    """
    Base exception for all grid-related errors.
    """


class InvalidGridError(GridError, ValidationError):
    """
    Raised when a grid definition is invalid.
    """


class InvalidPointArrayError(InvalidGridError):
    """
    Raised when the point coordinate array is invalid.
    """


class InvalidCellConnectivityError(InvalidGridError):
    """
    Raised when cell connectivity is invalid.
    """


class InvalidFaceConnectivityError(InvalidGridError):
    """
    Raised when face connectivity is invalid.
    """


class InvalidGeometryError(InvalidGridError):
    """
    Raised when derived geometry is inconsistent.
    """


class InvalidVolumeError(InvalidGeometryError):
    """
    Raised when one or more cells have invalid volumes.
    """


class InvalidFaceAreaError(InvalidGeometryError):
    """
    Raised when one or more faces have invalid areas.
    """


class InvalidNormalVectorError(InvalidGeometryError):
    """
    Raised when one or more face normals are invalid.
    """


class CellNotFoundError(GridError):
    """
    Raised when a requested cell does not exist.
    """


class FaceNotFoundError(GridError):
    """
    Raised when a requested face does not exist.
    """


class PointNotFoundError(GridError):
    """
    Raised when a requested point does not exist.
    """


class GridIOError(GridError):
    """
    Base exception for grid import/export failures.
    """


class GridImportError(GridIOError):
    """
    Raised when a grid cannot be imported.
    """


class GridExportError(GridIOError):
    """
    Raised when a grid cannot be exported.
    """


class UnsupportedGridFormatError(GridIOError):
    """
    Raised when a grid format is unsupported.
    """


# Compilation Errors
class CompilationError(BORESError):
    """Base class for errors raised while compiling a rich model into its compiled form."""

    pass


class ModelCompilationError(CompilationError):
    """Raised when a `BlackOilModel` fails to compile."""

    pass


# Schedule Errors
class ScheduleError(BORESError):
    """Base class for errors raised while building or applying a schedule."""

    pass


class EventError(ScheduleError):
    """Raised when an event fails to evaluate."""

    pass


class ActionError(ScheduleError):
    """Raised when an action fails to apply."""

    pass


class SummaryError(ScheduleError):
    """Raised when a summary quantity fails to evaluate or record."""

    pass
