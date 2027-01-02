"""A run's state between two accepted steps, kept so another run can start from it."""

import typing

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.schedule.summary import SummaryReport
from bores.serde.stores.base import StoreSerializable
from bores.timestep.control import TimerState
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.solvers.workspace import SolverWorkspace

__all__ = [
    "CHECKPOINT_EXCLUDED_CACHE_SUFFIX",
    "CHECKPOINT_EXCLUDED_FIELDS",
    "RunCheckpoint",
    "apply_workspace_arrays",
    "collect_workspace_arrays",
]

CHECKPOINT_EXCLUDED_FIELDS: tuple[str, ...] = (
    "phase_system",
    "topology",
    "static",
    "system",
    "linear_cache",
)
"""
The fields of the solver workspace a checkpoint leaves out: what a run builds from the case and
never changes (`phase_system`, `topology`, `static`), the linear system, which every assembly
fills again, and the cache of the linear solver, which only holds work that can be done again.
"""

CHECKPOINT_EXCLUDED_CACHE_SUFFIX = "_cache"
"""
The ending of the names of fields, anywhere in the workspace, that hold what the solver builds
again when it first needs it (`matrix_cache`, `plan_cache`, `pvt_cache`, `satfunc_cache`). A
checkpoint leaves them out because a run may not have built them yet, and the first evaluation
after a restart fills them from the unknowns.
"""


@attrs.define(kw_only=True)
class RunCheckpoint(StoreSerializable):
    """
    What a run holds after an accepted step, in memory. `run_case(case, restart=checkpoint)` of the
    same case continues from it and, in double precision on the same machine, gives the results the
    uninterrupted run would have. Take one from `RunSummary.capture_checkpoint()` while the run is
    between two items it yielded.

    It keeps the summary vectors recorded so far (`summary`, with what the vectors remember from
    one call to the next in `summary_memory`), so a restarted run's report equals the uninterrupted
    run's. `save`/`to_file` and `read`/`from_file` write and read it through the serde stores
    (`.json`, and `.h5` or `.zarr` with their extras), which write atomically and refuse a file
    that declares an unsafe array with `UnsafeDataError`.

    A restart does not replay the schedule: what its actions did to the compiled wells (every
    action of `bores.wells.schedule` edits only those arrays, `RecordSummary` only the report,
    `RetuneTimer` only the timer) is in `arrays`, `summary` and `timer`. An action a user writes
    that edits something else, such as the reservoir model, is not carried (its
    `carried_by_checkpoint` is not `True`): the checkpoint lists such items in `firings_uncarried`
    and a run restarted from it warns, and the edit has to be applied again by the restarted case. What an observer collected (`HistoryObserver`, metrics) is the
    observer's own: pass the same one to the restarted run to continue it.
    """

    arrays: dict[str, np.ndarray]
    """Every array of the solver workspace that the run writes, by its path in the workspace."""

    timer: TimerState
    """The timer, as `Timer.dump_state` gives it."""

    firings_counts: dict[str, int]
    """How many times each limited schedule item has fired."""

    firings_last_times: dict[str, Number]
    """The time each limited schedule item last fired at."""

    firings_applied: Integer
    """How many times an item that may edit the model has fired."""

    firings_uncarried: dict[str, str]
    """The schedule items that fired an action this checkpoint does not carry, with its type. A
    run restarted from it warns, since what those actions edited is not in the restarted model."""

    previous_time: Number | None
    """The time the schedule was last advanced to."""

    previous_time_step: Integer | None
    """The timer's step when the schedule was last advanced."""

    steps: Integer
    """Accepted steps so far."""

    rejections: Integer
    """Steps cut and retried so far."""

    newton_iterations: Integer
    """Newton iterations over the accepted steps so far."""

    cumulative_mass_balance_error: tuple[Number, ...]
    """The run summary's cumulative mass balance error."""

    maximum_mass_balance_error: Number
    """The run summary's largest step mass balance error."""

    time: Number
    """The simulation time reached."""

    summary: SummaryReport
    """The summary vectors recorded so far."""

    summary_memory: dict[str, dict[str, Number]]
    """What the summary vectors remember from one call to the next, which `summary` does not dump."""

    disabled: str = ""
    """What the run left out (`RunSpec.disabled`), as text. A restart must leave out the same."""


def walk_arrays(value: object, path: str, found: dict[str, np.ndarray], seen: set[int]) -> None:
    """
    Collects the arrays reachable from `value` through named tuples, attrs classes, dictionaries,
    lists and tuples. A path is the names and indices that lead to the array.

    :param value: Where to look.
    :param path: The path of `value`.
    :param found: Receives the arrays by path. An array reached twice is kept under its first path.
    :param seen: The ids of the objects already visited.
    """
    if id(value) in seen:
        return
    if isinstance(value, np.ndarray):
        seen.add(id(value))
        found[path] = value
        return

    if isinstance(value, dict):
        seen.add(id(value))
        for key, item in value.items():
            walk_arrays(item, f"{path}[{key!r}]", found, seen)
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        seen.add(id(value))
        for name in value._fields:  # type: ignore[attr-defined]
            if name.endswith(CHECKPOINT_EXCLUDED_CACHE_SUFFIX):
                continue
            walk_arrays(getattr(value, name), f"{path}.{name}", found, seen)
    elif isinstance(value, (list, tuple)):
        seen.add(id(value))
        for index, item in enumerate(value):
            walk_arrays(item, f"{path}[{index}]", found, seen)
    elif attrs.has(type(value)):
        seen.add(id(value))
        for field in attrs.fields(type(value)):
            if field.name.endswith(CHECKPOINT_EXCLUDED_CACHE_SUFFIX):
                continue
            walk_arrays(getattr(value, field.name), f"{path}.{field.name}", found, seen)


def collect_workspace_arrays(*, workspace: "SolverWorkspace") -> dict[str, np.ndarray]:
    """
    Lists the arrays of a solver workspace that a run can write.

    :param workspace: The solver workspace.
    :returns: The live arrays by path, without `CHECKPOINT_EXCLUDED_FIELDS`.
    """
    found: dict[str, np.ndarray] = {}
    seen: set[int] = set()
    for name in workspace._fields:
        if name not in CHECKPOINT_EXCLUDED_FIELDS and not name.endswith(
            CHECKPOINT_EXCLUDED_CACHE_SUFFIX
        ):
            walk_arrays(getattr(workspace, name), name, found, seen)
    return found


def apply_workspace_arrays(
    *, workspace: "SolverWorkspace", arrays: typing.Mapping[str, np.ndarray]
) -> None:
    """
    Writes the saved arrays of a checkpoint into a workspace built from the same case.

    :param workspace: A fresh workspace of the case the checkpoint was taken from.
    :param arrays: The checkpoint's `arrays`.
    :raises ValidationError: If the workspace has other arrays than the checkpoint, or an array of
        another shape or type, which means the checkpoint is of another case.
    """
    live = collect_workspace_arrays(workspace=workspace)
    if live.keys() != arrays.keys():
        different = sorted(set(live) ^ set(arrays))[:5]
        raise ValidationError(
            f"The checkpoint is not of this case: the arrays {different} are in only one of them."
        )

    for path, saved in arrays.items():
        target = live[path]
        if target.shape != saved.shape or target.dtype != saved.dtype:
            raise ValidationError(
                f"The checkpoint is not of this case: {path!r} is {saved.dtype}{saved.shape} in "
                f"it and {target.dtype}{target.shape} here."
            )
        if target.flags.writeable:
            np.copyto(target, saved)
