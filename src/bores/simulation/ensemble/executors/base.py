"""
What an executor is given and gives back: the job of a member, its events, and the `Executor` itself.

**What a worker process has to do.** It receives a `MemberJob` and an attempt number, both
picklable, makes an `AttemptHandle`, and sends on every event of
`execute_member(job=..., attempt=..., handle=...)`:

1. one `MemberStarted`, unless the case could not be built or the member was stopped first;
2. any number of `MemberProgressed`, of which the last holds the last accepted step;
3. when states are written, a `MemberStatesSaved` each time more of them can be read, and
4. one `MemberEnded`, always last.

The events are small. The summary vectors and the step history go to files in `MemberJob.directory`
and never travel. A stop request calls `AttemptHandle.stop(reason)`. A worker that dies sends no
`MemberEnded`, so the executor makes one, with `FailureKind.CRASHED` or `OUT_OF_MEMORY`. An event of
an attempt that is over is ignored.

A member that is launched `is_gated` does everything but its first solve, and waits for `release`
there. It is how the members are set up while the pilot compiles the kernels.
"""

import typing
from pathlib import Path

import attrs

from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import MESSAGE_CAUSES, PROGRESS_INTERVAL
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.observers import MemberProgress
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.results.files import ResultFiles
from bores.simulation.ensemble.results.states import StateOutput
from bores.simulation.ensemble.scheduler import MemberState, WorkerPool
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RunInfo
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.types import Boolean, Integer, Number

if typing.TYPE_CHECKING:
    from bores.outputs.run import OutputPlan

__all__ = [
    "Executor",
    "MemberEnded",
    "MemberEvent",
    "MemberJob",
    "MemberObserverFactory",
    "MemberProgressed",
    "MemberStarted",
    "MemberStatesSaved",
]

MemberObserverFactory: typing.TypeAlias = typing.Callable[[str], typing.Sequence[RunObserver]]
"""Given a member's id, makes the observers of its run, in the process the member runs in."""


@attrs.frozen(kw_only=True, eq=False)
class MemberJob:
    """Everything it takes to run one member, in any process."""

    member_id: str
    """Id of the member."""

    run_id: str
    """Id of its run, `"<ensemble name>/<member id>"`."""

    member: Member
    """The member, which builds its case."""

    directory: Path
    """Directory for its files."""

    lock: Path | None = None
    """File whose lock is held while the member writes to `directory`, `None` for a directory that
    no other process can know of."""

    lock_timeout: Number = 0
    """Seconds to wait for a worker of a run that was killed to let go of the lock."""

    memory_limit: Integer | None = None
    """The most resident memory in bytes the process that runs the member may hold, its share of the
    ensemble's budget, `None` for what the case's run spec says alone."""

    history: Boolean = False
    """Whether to write every step."""

    progress_interval: Number = PROGRESS_INTERVAL
    """Seconds between two progress events, at least."""

    files: ResultFiles = attrs.field(default=ResultFiles())
    """The names of the files in `directory`."""

    message_causes: Integer = MESSAGE_CAUSES
    """Errors of a chain of causes a failure message takes in, at most."""

    metrics: tuple[Metric, ...] = ()
    """Metrics of the run."""

    newton_options: NewtonOptions | None = None
    """Newton options that take the place of the case's."""

    member_observers: MemberObserverFactory | None = None
    """Makes the run's own observers."""

    validate: Boolean = True
    """Whether to validate the case before it runs."""

    profile: Boolean | None = None
    """Whether the run is profiled, `None` for what its spec says."""

    states: StateOutput | None = None
    """The model states to write, `None` for none."""

    case_files: "OutputPlan | None" = None
    """The plan of the result files to write into `directory`, `None` for none."""


@attrs.frozen(kw_only=True)
class MemberStarted:
    """A member's case is built and its run starts."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    info: RunInfo
    """What the run is about, without its metrics, which the receiver has."""


@attrs.frozen(kw_only=True)
class MemberProgressed:
    """A member took steps."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    progress: MemberProgress
    """Its latest step."""

    memory: Integer | None = None
    """Bytes of resident memory its process has, `None` where that cannot be read."""

    time: Number = 0.0
    """Simulation time it has reached, in the model's time unit as `RunSummary.time` has it."""


@attrs.frozen(kw_only=True)
class MemberEnded:
    """An attempt at a member is over."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    status: MemberState
    """`FINISHED`, `STOPPED` or `FAILED`. The scheduler decides what becomes of a failure."""

    summary: RunSummary | None = None
    """What the run did, without its report, `None` if it never started."""

    failure: MemberFailure | None = None
    """Why it failed."""

    reason: str | None = None
    """Why it stopped."""

    wall_time: Number = 0.0
    """Seconds it took, building the case included."""

    warnings: tuple[str, ...] = ()
    """What is not as it should be though the run went on."""

    peak_memory: Integer | None = None
    """Most resident memory seen in its process, in bytes."""

    state_count: Integer = 0
    """States of the member that were written, and can be read."""

    state_failures: Integer = 0
    """Writes of a state that failed."""


@attrs.frozen(kw_only=True)
class MemberStatesSaved:
    """More states of a member are written and can be read."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    count: Integer
    """States of the member written so far, in all."""

    failures: Integer = 0
    """Writes of a state that failed so far."""


MemberEvent: typing.TypeAlias = MemberStarted | MemberProgressed | MemberStatesSaved | MemberEnded
"""What an executor hears from a running member."""


class Executor(WorkerPool, typing.Protocol):
    """
    What runs the members. The scheduler gives it the commands of a `WorkerPool`, and the loop of
    the ensemble asks it for the events they lead to.

    All methods but `wake` are called by the one thread that iterates over the ensemble. See the
    module docstring for what the events of a member have to be.
    """

    worker_count: Integer
    """Members it runs at once."""

    thread_count: Integer | None
    """Threads each member may use, `None` if it leaves them alone."""

    memory_budget: Integer | None
    """Bytes the running members may use together, `None` for no limit."""

    uses_pilot: Boolean
    """Whether one member is best run alone first, to fill the kernel cache."""

    def plan_for(self, *, members: typing.Sequence[Member]) -> None:
        """
        Plan for the members that are to run, which are fewer than the ensemble has when it goes on
        from earlier results. Called once, before `worker_count` and the other plans are read.
        """
        ...

    def guard(self) -> typing.ContextManager[None]:
        """
        Held while the ensemble's own code runs, and never while the caller's does. An executor
        that has to end its members in order when the user interrupts them does so here.
        """
        ...

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        """Take the jobs of every member that may be launched, by member id. Called once."""
        ...

    def wait(self, *, timeout: Number | None) -> typing.Sequence[MemberEvent]:
        """
        Return the events that have come in, waiting for one if there is none. It may return
        none, and does after `timeout` seconds (`None` for no limit) or when `wake` is called.
        """
        ...

    def wake(self) -> None:
        """Make a `wait` return, the next one if none is going. Called from any thread."""
        ...

    def close(self) -> typing.Sequence[MemberEvent]:
        """
        End every member that still runs, let go of everything and return the last events. The
        members have been asked to stop before. May be called twice.
        """
        ...
