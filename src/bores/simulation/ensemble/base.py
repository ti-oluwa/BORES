"""What an ensemble is: its members, how to run them, and the defaults of its settings."""

import collections
import typing
from uuid import uuid4

import attrs

from bores.errors import ValidationError
from bores.simulation.ensemble.members import Member, build_members, check_id
from bores.simulation.ensemble.resources.planning import (
    DEFAULT_MEMORY_FRACTION,
    MEMORY_PER_CELL,
    SERIAL_ROW_LIMIT,
    WORKER_MEMORY_FLOOR,
)
from bores.simulation.ensemble.results.files import EnsembleOutput
from bores.simulation.ensemble.scheduler import SchedulerOptions
from bores.types import Boolean, Integer, Number

__all__ = ["Ensemble", "ExecutorName"]

PROGRESS_INTERVAL = 0.25
"""Default of `Ensemble.progress_interval`: seconds between two progress reports of a member."""

MEMORY_TOLERANCE = 1.25
"""Default of `Ensemble.memory_tolerance`: how far a member may go over the memory assumed for it
before the measurement counts instead."""

GROWTH_LIMIT = 1.25
"""Default of `Ensemble.growth_limit`: how far a worker's memory may stay above that after its first
member before it is replaced. A reused worker was measured to grow 1-2%."""

LOW_MEMORY = WORKER_MEMORY_FLOOR
"""Default of `Ensemble.low_memory`: free bytes below which a crash is put down to the memory. A
worker that loads its kernels needs about this much."""

EXIT_TIMEOUT = 5.0
"""Default of `Ensemble.exit_timeout`: seconds a worker with no work has to exit. It takes less than
one."""

MESSAGE_CAUSES = 5
"""Default of `Ensemble.message_causes`: errors of a chain of causes a failure message takes in, at
most."""

ExecutorName: typing.TypeAlias = typing.Literal["serial", "process"]
"""What runs the members: this process, one after another, or worker processes."""


def _in_unit_interval(instance: typing.Any, attribute: typing.Any, value: Number) -> None:
    """Validates a field that has to be more than 0 and at most 1."""
    if not 0 < value <= 1:
        raise ValidationError(f"`{attribute.name}` must be in (0, 1], but is {value}.")


def _at_least(
    minimum: Number, *, exclusive: Boolean = False
) -> typing.Callable[[typing.Any, typing.Any, Number], None]:
    """Makes a validator for a field that has to be at least (or, if exclusive, above) `minimum`."""

    def validate(instance: typing.Any, attribute: typing.Any, value: Number) -> None:
        if value < minimum or (exclusive and value == minimum):
            relation = "more than" if exclusive else "at least"
            raise ValidationError(
                f"`{attribute.name}` must be {relation} {minimum}, but is {value}."
            )

    return validate


@attrs.frozen(eq=False)
class Ensemble:
    """
    Several cases to run as one, and how to run them. Pass it to `bores.run`.

    A failed member does not stop the others or raise, unless `maximum_failures` says so.
    """

    members: tuple[Member, ...] = attrs.field(converter=build_members)
    """The members, made from any `MemberSource`. They start in this order, by priority."""

    name: str = attrs.field(factory=lambda: uuid4().hex[:8], kw_only=True)
    """Name of the ensemble. A member's run id is `"<name>/<member id>"`. Random if not given."""

    executor: ExecutorName = attrs.field(default="serial", kw_only=True)
    """
    `"serial"` runs the members in this process, one after another. `"process"` runs several at
    once, each in a worker process. A script that uses it needs `if __name__ == "__main__":` around
    what it runs, and members given as a function need a module-level one.
    """

    worker_count: Integer | None = attrs.field(default=None, kw_only=True)
    """Worker processes at once, chosen from the cores and the memory if not given. The serial
    executor runs one member at a time whatever it is."""

    thread_count: Integer | None = attrs.field(default=None, kw_only=True)
    """Threads for each worker, a share of the cores if not given. If only this is given, there are
    as many workers as leave each its threads. The serial executor leaves the threads as they are."""

    memory_budget: Integer | None = attrs.field(default=None, kw_only=True)
    """Bytes for all workers, a share of what is free if not given."""

    maximum_failures: Integer | None = attrs.field(default=None, kw_only=True)
    """Failed members to put up with. One more stops the rest and `run` raises `EnsembleError`: `0`
    stops at the first failure. `None` never gives up."""

    member_timeout: Number | None = attrs.field(default=None, kw_only=True)
    """Seconds a member may take from its first step (see `SchedulerOptions.timeout_from_first_step`).
    One that takes longer is stopped and counts as failed. `None` for no limit."""

    scheduler_options: SchedulerOptions = attrs.field(factory=SchedulerOptions, kw_only=True)
    """Retries and the other policies. Its `maximum_failures` and `timeout` give way to the two
    fields above when those are set, and its `worker_count` and `memory_budget` always do."""

    output: EnsembleOutput = attrs.field(factory=EnsembleOutput, kw_only=True)
    """What to write to disk, and where."""

    progress_interval: Number = attrs.field(
        default=PROGRESS_INTERVAL, kw_only=True, validator=attrs.validators.ge(0)
    )
    """Seconds between two progress reports of a member, at least. The steps in between are only
    seen by member observers and the history. `0` reports every step, except that with worker
    processes a loop that is slower than the members gets only the latest."""

    memory_tolerance: Number = attrs.field(
        default=MEMORY_TOLERANCE, kw_only=True, validator=_at_least(1.0)
    )
    """How many times the memory assumed for a member it may use before the measurement takes the
    place of the assumption. At least `1`."""

    message_causes: Integer = attrs.field(
        default=MESSAGE_CAUSES, kw_only=True, validator=_at_least(1)
    )
    """Errors of a chain of causes a failure message takes in, at most. At least `1`."""

    worker_memory_floor: Integer = attrs.field(
        default=WORKER_MEMORY_FLOOR, kw_only=True, validator=_at_least(0, exclusive=True)
    )
    """Bytes a member is assumed to need besides its workspace: those of a worker that holds no case.
    More than `0`."""

    memory_per_cell: Integer = attrs.field(
        default=MEMORY_PER_CELL, kw_only=True, validator=_at_least(0)
    )
    """Workspace bytes a member is assumed to need for each active cell. At least `0`."""

    serial_row_limit: Integer = attrs.field(
        default=SERIAL_ROW_LIMIT, kw_only=True, validator=_at_least(0)
    )
    """Worker processes only: cells up to which every member gets one thread, since more would sit
    idle. At least `0`."""

    memory_fraction: Number = attrs.field(
        default=DEFAULT_MEMORY_FRACTION, kw_only=True, validator=_in_unit_interval
    )
    """Worker processes only: share of the available memory the workers may use, if `memory_budget`
    is not given. More than `0` and at most `1`."""

    growth_limit: Number = attrs.field(
        default=GROWTH_LIMIT, kw_only=True, validator=_at_least(1.0)
    )
    """Worker processes only: a worker whose memory stays more than this many times above that after
    its first member is replaced after the member. At least `1`."""

    low_memory: Integer = attrs.field(default=LOW_MEMORY, kw_only=True, validator=_at_least(0))
    """Worker processes only: bytes of free memory below which the end of a worker by a kill, an
    abort or a segmentation fault is put down to the memory. At least `0`."""

    exit_timeout: Number = attrs.field(
        default=EXIT_TIMEOUT, kw_only=True, validator=_at_least(0, exclusive=True)
    )
    """Worker processes only: seconds a worker with no work has to exit before it is killed. More
    than `0`."""

    def __attrs_post_init__(self) -> None:
        check_id(value=self.name, what="The ensemble name")
        if not self.members:
            raise ValidationError("An ensemble needs at least one member.")
        if self.executor not in typing.get_args(ExecutorName):
            raise ValidationError(
                f"`executor` must be one of {list(typing.get_args(ExecutorName))}, but is "
                f"{self.executor!r}."
            )

        # File systems that ignore case would put two such members in one directory
        counts = collections.Counter(member_id.casefold() for member_id in self.member_ids)
        repeated = [name for name in self.member_ids if counts[name.casefold()] > 1]
        if repeated:
            raise ValidationError(f"Member ids must be unique, repeated: {', '.join(repeated)}")

    @property
    def planned_memory_per_cell(self) -> Integer:
        """Bytes a member is planned to need for each active cell: `memory_per_cell` and, if its
        states are written, the memory of the states a member holds while it writes them."""
        states = self.output.states
        return self.memory_per_cell + (0 if states is None else states.memory_per_cell)

    @property
    def member_ids(self) -> tuple[str, ...]:
        """Ids of the members, in order."""
        return tuple(str(member.id) for member in self.members)
