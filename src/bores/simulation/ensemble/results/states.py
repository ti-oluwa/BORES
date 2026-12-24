"""
The model states of an ensemble's members: choosing which to keep, writing them where the member
runs, and reading them back.

A member writes every state it keeps to one store of its own, `members/<id>/states.zarr` (or
`.h5`), one entry for each state, with the step and the time of the state as the entry's metadata.
A store has one writer, the member, and any number of readers, so a state can be read while the
member goes on to write the next. A state that was being written when the member was killed has no
entry, so no reader sees it.
"""

import logging
import pickle
import shutil
import typing
from pathlib import Path

import attrs
import numpy as np
import numpy.typing as npt

from bores.blackoil.state import BlackOilModelState
from bores.errors import StorageError, StreamError, ValidationError
from bores.serde.stores.base import DataStore, EntryMeta
from bores.serde.stores.factory import STORE_EXTENSIONS, open_store
from bores.serde.stream import DEFAULT_MAX_BATCH_MEMORY_MB, DataStream
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.results import YieldStates
from bores.simulation.monitoring.metrics import count_bytes
from bores.types import Boolean, Integer, Number

__all__ = [
    "MemberStates",
    "StateOutput",
    "StateWriteError",
    "StateWriter",
    "estimate_state_bytes",
    "get_states_file",
]

logger = logging.getLogger(__name__)

STATES_FILE = "states"
"""Default of `EnsembleOutput.states_file`: the name of a member's store of states, without the
extension that the format gives it."""

StateFormat: typing.TypeAlias = typing.Literal["zarr", "hdf5"]
"""How a member stores its states."""

STATE_FORMATS: tuple[str, ...] = typing.get_args(StateFormat)
"""The values of `StateFormat`."""

WriteErrorMode: typing.TypeAlias = typing.Literal["raise", "stop", "ignore"]
"""What a member does when a state cannot be written."""

WRITE_ERROR_MODES: tuple[str, ...] = typing.get_args(WriteErrorMode)
"""The values of `WriteErrorMode`."""

DEFAULT_STATE_FORMAT: StateFormat = "zarr"
"""Default of `StateOutput.format`. Zarr readers need no lock and a killed writer leaves nothing a
reader can see."""

DEFAULT_ON_WRITE_ERROR: WriteErrorMode = "raise"
"""Default of `StateOutput.on_write_error`."""

DEFAULT_STATE_BATCH_SIZE: Integer = 1
"""Default of `StateOutput.batch_size`: a state is written as soon as it is made, so the member
holds no more than the one."""

DEFAULT_STATE_QUEUE_SIZE: Integer = 2
"""Default of `StateOutput.max_queue_size`: states that may wait for the background thread. With the
one being made and the one being written, a member holds four states at most."""

DEFAULT_STATE_QUEUE_MEMORY_MB: Number = 256.0
"""Default of `StateOutput.max_queue_memory_usage`, in MB."""

DEFAULT_STATE_BATCH_MEMORY_MB: Number | None = DEFAULT_MAX_BATCH_MEMORY_MB
"""Default of `StateOutput.max_batch_memory_usage`, in MB."""

DEFAULT_STATE_QUEUE_TIMEOUT: Number = 1.0
"""Default of `StateOutput.queue_timeout`, in seconds."""

DEFAULT_STATE_THREAD_NAME = "state-writer"
"""Default of `StateOutput.io_thread_name`."""

DEFAULT_STATE_FREE_SPACE: Integer = 256 * 1024 * 1024
"""Default of `StateOutput.minimum_free_space`: bytes that stay free on the disk of the results
directory after a state is written."""

STATES_ALIVE_EXTRA = 2
"""States a member holds besides those of the queue: the one being made and the one being written."""

STATE_BYTES_PER_CELL = 336
"""Bytes of the arrays of one state for each active cell, in double precision."""


def get_states_file(*, stem: str, format: StateFormat) -> str:
    """
    :param stem: The name of the store without its extension, `EnsembleOutput.states_file`.
    :param format: How the states are stored.
    :returns: The name of the store's file or directory in a member's directory.
    """
    extension = next(extension for extension, name in STORE_EXTENSIONS.items() if name == format)
    return f"{stem}{extension}"


def get_checkpoints_file(*, stem: str, format: StateFormat) -> str:
    """
    :param stem: The name of the store of states without its extension.
    :param format: How the checkpoints are stored.
    :returns: The name of the store of the member's checkpoints.
    """
    return get_states_file(stem=f"{stem}.checkpoints", format=format)


class StateWriteError(StorageError):
    """A state of a member could not be written."""


def _check_picklable(*, name: str, value: typing.Any) -> None:
    """Checks that a setting can be sent to a worker process."""
    try:
        pickle.dumps(value)
    except Exception as error:
        raise ValidationError(
            f"`{name}` of the states an ensemble writes must be picklable, as it runs in the "
            "worker process of each member. Use a function defined at the top level of a module, "
            f"not a lambda or a local function: {type(error).__name__}: {error}"
        ) from error


def _convert_select(value: YieldStates) -> YieldStates:
    """Makes a collection of steps a `frozenset` and a `numpy` bool a bool."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, bool) or callable(value):
        return value
    try:
        return frozenset(int(step) for step in value)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "`select` must be a bool, a collection of step numbers or a function of the step's "
            f"report, but is {value!r}."
        ) from error


def _convert_dtype(value: npt.DTypeLike | None) -> np.dtype | None:
    """Makes a dtype of what names one."""
    if value is None:
        return None
    try:
        return np.dtype(value)
    except TypeError as error:
        raise ValidationError(f"`dtype` is not a dtype: {value!r}.") from error


@attrs.frozen(kw_only=True)
class StateOutput:
    """
    Which model states of every member to keep, and how to write them.

    The states are the ones `run` yields for a single case with `yield_states`, written to a store
    of the member's own in the results directory, in the process that runs the member. Many of the
    settings are those of `DataStream`, which does the writing, and mean the same. A function that
    is given has to be picklable, as it runs in the worker process.
    """

    select: YieldStates = attrs.field(default=True, converter=_convert_select)
    """
    Which states the member's run makes: `True` for the initial state, every `output_frequency`-th
    accepted step, the report times and the end, a collection of accepted step numbers (0 for the
    initial state), or a function of the accepted step's `StepReport`. The last state of a run that
    ends early is always made.
    """

    save: Boolean | typing.Callable[[BlackOilModelState], Boolean] = True
    """
    Whether to write a state that was made, or a function of the state that says: only the states
    that meet a criterion are written. `DataStream.save`.
    """

    format: StateFormat = DEFAULT_STATE_FORMAT
    """How to store the states, `"zarr"` or `"hdf5"`."""

    format_options: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """Keyword arguments of the store of `format`, such as the compressor."""

    dtype: np.dtype | None = attrs.field(default=None, converter=_convert_dtype)
    """
    The floating point dtype to write the arrays of the states in, `None` for that of the run: its
    states are in the case's `output_dtype`, which is the `get_dtype()` of the process the member
    runs in unless the case sets it. A dtype that is given can only lower the precision of a state
    that is made, never recover what was lost.
    """

    on_write_error: WriteErrorMode = DEFAULT_ON_WRITE_ERROR
    """
    What a member does when a state cannot be written, as for a full disk. `"raise"` fails the
    member with `FailureKind.STORAGE`, `"stop"` stops the member, and `"ignore"` goes on, counting
    the failure in `MemberProgress.state_failures` and in the member's warnings. In each case the
    states written before stay readable.
    """

    minimum_free_space: Integer = DEFAULT_STATE_FREE_SPACE
    """Bytes that have to stay free on the disk of the results directory after a state is written.
    A state that would leave less is a failed write, and is not started."""

    batch_size: Integer = DEFAULT_STATE_BATCH_SIZE
    """States to collect before they are written. `DataStream.batch_size`."""

    validator: typing.Callable[[BlackOilModelState], BlackOilModelState] | None = None
    """A function applied to each state before it is written, which may return a changed one or
    raise to refuse the write. `DataStream.validator`."""

    meta: typing.Callable[[BlackOilModelState], dict[str, typing.Any]] | None = None
    """A function that returns values to store with each state, besides its `step` and `time`, which
    always are. `DataStream.meta`."""

    checkpoint_interval: Integer | None = None
    """Written states between two checkpoints, `None` for none. `DataStream.checkpoint_interval`."""

    checkpoint_store: StateFormat | None = None
    """The format of the member's store of checkpoints, `states.checkpoints.<extension>` beside its
    store of states, `format` if `checkpoint_interval` is set and this is not."""

    raise_on_checkpoint_error: Boolean = False
    """Whether a checkpoint that cannot be written is an error of the write. `DataStream`'s own."""

    max_batch_memory_usage: Number | None = DEFAULT_STATE_BATCH_MEMORY_MB
    """Memory, in MB, a batch may hold before it is written. `DataStream.max_batch_memory_usage`."""

    background_io: Boolean = True
    """Whether a thread writes the states while the run goes on. `DataStream.background_io`."""

    max_queue_size: Integer = DEFAULT_STATE_QUEUE_SIZE
    """Batches that may wait for the thread. `DataStream.max_queue_size`."""

    max_queue_memory_usage: Number | None = DEFAULT_STATE_QUEUE_MEMORY_MB
    """Memory, in MB, the batches waiting for the thread may hold. `DataStream.max_queue_memory_usage`."""

    queue_timeout: Number = DEFAULT_STATE_QUEUE_TIMEOUT
    """Seconds a wait for the queue lasts before the thread's health is checked.
    `DataStream.queue_timeout`."""

    io_thread_name: str = DEFAULT_STATE_THREAD_NAME
    """Name of the thread that writes. `DataStream.io_thread_name`."""

    def __attrs_post_init__(self) -> None:
        if self.format not in STATE_FORMATS:
            raise ValidationError(
                f"`format` must be one of {list(STATE_FORMATS)}, not {self.format!r}."
            )
        if self.on_write_error not in WRITE_ERROR_MODES:
            raise ValidationError(
                f"`on_write_error` must be one of {list(WRITE_ERROR_MODES)}, not "
                f"{self.on_write_error!r}."
            )
        if self.dtype is not None and self.dtype.kind != "f":
            raise ValidationError(f"`dtype` must be a floating point type, not {self.dtype}.")
        if self.minimum_free_space < 0:
            raise ValidationError("`minimum_free_space` cannot be negative.")
        if self.batch_size < 1:
            raise ValidationError("`batch_size` must be at least 1.")
        if self.checkpoint_store is not None and self.checkpoint_store not in STATE_FORMATS:
            raise ValidationError(
                f"`checkpoint_store` must be one of {list(STATE_FORMATS)}, not "
                f"{self.checkpoint_store!r}."
            )
        if self.checkpoint_interval is not None and self.checkpoint_interval < 1:
            raise ValidationError("`checkpoint_interval` must be at least 1.")
        if self.checkpoint_store is not None and self.checkpoint_interval is None:
            raise ValidationError("`checkpoint_store` needs a `checkpoint_interval`.")

        for name in ("select", "save", "validator", "meta"):
            value = getattr(self, name)
            if callable(value):
                _check_picklable(name=name, value=value)
        _check_picklable(name="format_options", value=dict(self.format_options))
        for store_format in {self.format, self.checkpoint_format}:
            if store_format is None:
                continue
            try:
                # The store does nothing until it is written to, so this only checks the options
                open_store(
                    get_states_file(stem=STATES_FILE, format=store_format), **self.format_options
                )
            except Exception as error:
                raise ValidationError(
                    f"`format_options` do not fit the {store_format} store: "
                    f"{type(error).__name__}: {error}"
                ) from error

    @property
    def checkpoint_format(self) -> StateFormat | None:
        """How the checkpoints are stored, `None` if there are none."""
        if self.checkpoint_interval is None:
            return None
        return self.checkpoint_store or self.format

    @property
    def states_alive(self) -> Integer:
        """Most states a member holds at once because of the writing: those of the batch and of the
        queue, the one being made and the one being written."""
        return self.batch_size + max(self.max_queue_size, 0) + STATES_ALIVE_EXTRA

    @property
    def memory_per_cell(self) -> Integer:
        """Bytes of memory for each active cell the writing needs, for the memory planned for a
        member."""
        itemsize = 8 if self.dtype is None else self.dtype.itemsize
        return int(self.states_alive * STATE_BYTES_PER_CELL * itemsize // 8)

    def build_stores(self, *, directory: Path, stem: str) -> tuple[DataStore, DataStore | None]:
        """
        Makes the stores a member writes to. Nothing is created on disk until a state is written.

        :param directory: The member's directory.
        :param stem: The name of the store without its extension.
        :returns: The store of the states, and the store of the checkpoints or `None`.
        """
        options = dict(self.format_options)
        if self.format == "hdf5":
            options.setdefault("minimum_free_space", self.minimum_free_space)
        store = open_store(directory / get_states_file(stem=stem, format=self.format), **options)
        checkpoints = None
        if self.checkpoint_format is not None:
            checkpoint_options = dict(self.format_options)
            if self.checkpoint_format == "hdf5":
                checkpoint_options.setdefault("minimum_free_space", self.minimum_free_space)
            checkpoints = open_store(
                directory / get_checkpoints_file(stem=stem, format=self.checkpoint_format),
                **checkpoint_options,
            )
        return store, checkpoints


def estimate_state_bytes(*, case: SimulationCase, dtype: np.dtype | None) -> Integer:
    """
    Estimates, from below, the bytes of one state of a case before it is written.

    :param case: The case.
    :param dtype: The dtype the states are written in, `None` for the case's `output_dtype`.
    :returns: The bytes of the arrays of the initial state, as if they were in that dtype.
    """
    target = np.dtype(case.output_dtype) if dtype is None else dtype
    return int(count_bytes(case.initial_state) * target.itemsize // 8)


def as_state_output(value: StateOutput | YieldStates | None) -> StateOutput | None:
    """
    Makes what `EnsembleOutput.states` is given a `StateOutput`.

    :param value: `None` or `False` for no states, `True`, a collection of steps or a function for
        those states with the other settings at their defaults, or a `StateOutput`.
    :returns: The `StateOutput`, `None` for no states.
    """
    if value is None or value is False or (isinstance(value, np.bool_) and not value):
        return None
    if isinstance(value, StateOutput):
        return value
    return StateOutput(select=value)


def _cast_floats(value: typing.Any, *, dtype: np.dtype) -> typing.Any:
    """
    Gives every floating point array in `value` the dtype, copying only what changes.

    :param value: An attrs object, a container, or an array.
    :param dtype: The floating point dtype.
    :returns: `value` itself if nothing in it changes.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f" and value.dtype != dtype:
            return value.astype(dtype)
        return value
    if attrs.has(type(value)):
        changes: dict[str, typing.Any] = {}
        for field in attrs.fields(type(value)):
            if not field.init:
                continue
            current = getattr(value, field.name)
            cast = _cast_floats(current, dtype=dtype)
            if cast is not current:
                changes[getattr(field, "alias", field.name)] = cast
        return attrs.evolve(value, **changes) if changes else value
    if isinstance(value, dict):
        cast_items = {key: _cast_floats(item, dtype=dtype) for key, item in value.items()}
        if all(cast_items[key] is item for key, item in value.items()):
            return value
        return cast_items
    if isinstance(value, (tuple, list)):
        cast_list = [_cast_floats(item, dtype=dtype) for item in value]
        if all(new is old for new, old in zip(cast_list, value, strict=True)):
            return value
        if hasattr(value, "_fields"):
            return type(value)(*cast_list)
        return type(value)(cast_list)
    return value


class StateWriter:
    """
    Writes the states of one member, in the member's process.

    It holds one `DataStream` on the member's store, with a background thread if `background_io`
    is set, and hands each state to it with `write`. Nothing it does stops the member by itself: a
    failure is dealt with as `StateOutput.on_write_error` says. Call `close` when the run is over.
    """

    def __init__(self, *, output: StateOutput, directory: Path, stem: str = STATES_FILE) -> None:
        """
        :param output: What to write and how.
        :param directory: The member's directory, which exists.
        :param stem: The name of the store without its extension.
        """
        self.output = output
        self.directory = directory
        self.path = directory / get_states_file(stem=stem, format=output.format)
        """The member's store of states."""
        self._stem = stem
        self._stream: DataStream[BlackOilModelState] | None = None
        self._committed = 0
        """States the streams that are closed have written."""
        self._announced = 0
        self.failure_count = 0
        """Writes that failed."""
        self.last_error: str | None = None
        """What the last failure said."""
        self.stop_reason: str | None = None
        """Why the member is to be stopped, once a write has failed and `on_write_error` is `"stop"`."""
        self._is_failed = False

    @property
    def saved_count(self) -> Integer:
        """States written to the store, which a reader can read."""
        stream = self._stream
        return self._committed + (0 if stream is None else stream.saved_count)

    def take_new_count(self) -> Integer | None:
        """
        :returns: The number of states written, if it is not what it was at the last call.
        """
        count = self.saved_count
        if count == self._announced:
            return None
        self._announced = count
        return count

    def describe_failures(self) -> str | None:
        """
        :returns: A sentence about the writes that failed, `None` if none did.
        """
        if not self.failure_count:
            return None
        return (
            f"{self.failure_count} state writes failed, and the states they held are not in "
            f"{self.path.name}. The last: {self.last_error}"
        )

    def _make_meta(self) -> typing.Callable[[BlackOilModelState], dict[str, typing.Any]]:
        extra = self.output.meta

        def meta(state: BlackOilModelState) -> dict[str, typing.Any]:
            values = dict(extra(state)) if extra is not None else {}
            values["step"] = int(state.step)
            values["time"] = float(state.time)
            return values

        return meta

    def _open_stream(self) -> DataStream[BlackOilModelState]:
        output = self.output
        store, checkpoints = output.build_stores(directory=self.directory, stem=self._stem)
        return DataStream(
            BlackOilModelState,
            store=store,
            batch_size=output.batch_size,
            validator=output.validator,
            meta=self._make_meta(),
            save=output.save,
            checkpoint_store=checkpoints,
            checkpoint_interval=output.checkpoint_interval,
            max_batch_memory_usage=output.max_batch_memory_usage,
            raise_on_checkpoint_error=output.raise_on_checkpoint_error,
            background_io=output.background_io,
            max_queue_size=output.max_queue_size,
            max_queue_memory_usage=output.max_queue_memory_usage,
            io_thread_name=output.io_thread_name,
            queue_timeout=output.queue_timeout,
        )

    def _check_space(self, *, state: BlackOilModelState) -> None:
        """
        :raises StateWriteError: If writing the state would leave the disk with less than the
            minimum free space.
        """
        needed = count_bytes(state)
        free = shutil.disk_usage(self.directory).free
        if free < needed + self.output.minimum_free_space:
            raise StateWriteError(
                f"There are {free} bytes free on the disk of {self.directory}, and a state of "
                f"{needed} bytes would leave less than the {self.output.minimum_free_space} that "
                "must stay free."
            )

    def _drop_stream(self) -> None:
        """Lets go of the stream, which a failure has made of no use, keeping what it wrote."""
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.close()
        except Exception as error:
            logger.debug("The stream of %s was closed after a failure: %s", self.path, error)
        self._committed += stream.saved_count

    def _handle_failure(self, error: Exception) -> StateWriteError:
        """
        Counts a failed write and does what `on_write_error` says, except raise.

        :param error: What failed.
        :returns: The error to raise for `"raise"`, as a `StateWriteError`.
        """
        if isinstance(error, StateWriteError):
            wrapped = error
        else:
            wrapped = StateWriteError(
                f"A state could not be written to {self.path}: {type(error).__name__}: {error}"
            )
            wrapped.__cause__ = error

        self.failure_count += 1
        self.last_error = str(wrapped)
        logger.error("%s", wrapped)
        mode = self.output.on_write_error
        if mode == "stop":
            self._is_failed = True
            self.stop_reason = f"A state could not be written: {self.last_error}"
        elif mode == "raise":
            self._is_failed = True
        else:
            self._drop_stream()
        return wrapped

    def write(self, *, state: BlackOilModelState) -> None:
        """
        Hands a state over to be written. The state is held by the stream until it is written, so
        the caller must not change it, and should let go of it.

        :param state: The state.
        :raises StateWriteError: If it could not be written and `on_write_error` is `"raise"`. With
            `"stop"` no state is written from then on, and `stop_reason` says why.
        """
        if self._is_failed:
            return
        for attempt in (1, 2):
            try:
                if self.output.dtype is not None:
                    state = _cast_floats(state, dtype=self.output.dtype)

                self._check_space(state=state)
                if self._stream is None:
                    self._stream = self._open_stream()
                self._stream.put(state)
                return
            except Exception as error:
                wrapped = self._handle_failure(error)
                mode = self.output.on_write_error
                if mode == "raise":
                    raise wrapped from error
                # A stream that failed in its thread is replaced, and the state tried once more
                if mode == "stop" or attempt == 2 or not isinstance(error, StreamError):
                    return

    def close(self) -> StateWriteError | None:
        """
        Writes what is left and ends the thread. Never raises.

        :returns: The error of a write that failed while closing, if `on_write_error` is `"raise"`
            and the member has not failed on it already. With `"stop"` and `"ignore"` it is counted.
        """
        stream, self._stream = self._stream, None
        if stream is None:
            return None

        already_failed = self._is_failed
        try:
            stream.close()
        except Exception as error:
            self._committed += stream.saved_count
            if already_failed and self.output.on_write_error == "raise":
                return None

            wrapped = self._handle_failure(error)
            return wrapped if self.output.on_write_error == "raise" else None
        self._committed += stream.saved_count
        return None


@attrs.frozen(kw_only=True, eq=False)
class MemberStates:
    """
    The states a member wrote, which can be read while it still writes.

    It holds a path and nothing is read until a method is called, so it is cheap to make and to
    send. `stream` gives the states as a `DataStream`, which has `until`, `while_`, `replay`,
    `checkpoints`, `last` and `progress`.
    """

    path: Path
    """The member's store of states."""

    checkpoints: Path | None = None
    """The member's store of checkpoints, if it has one."""

    def _open(self) -> DataStore:
        """
        :returns: The store, for reading.
        :raises ValidationError: If it is not there.
        """
        if not self.path.exists():
            raise ValidationError(
                f"There are no states at {self.path}. The member wrote none, or they were deleted."
            )
        return open_store(self.path)

    @property
    def exists(self) -> Boolean:
        """Whether the store is there."""
        return self.path.exists()

    @property
    def records(self) -> tuple[EntryMeta, ...]:
        """The states written so far in the order written, without reading them: each has its
        position, `idx`, and `meta` with its `step` and `time`."""
        return tuple(self._open().entries())

    @property
    def count(self) -> Integer:
        """The states written so far."""
        return int(self._open().count())

    @property
    def steps(self) -> tuple[Integer, ...]:
        """The accepted step of each state written, in the order written."""
        return tuple(int(record.meta["step"]) for record in self.records)

    @property
    def times(self) -> tuple[Number, ...]:
        """The time of each state written, in the model's time unit."""
        return tuple(float(record.meta["time"]) for record in self.records)

    def load(
        self,
        *,
        step: Integer | None = None,
        time: Number | None = None,
        tolerance: Number | None = None,
    ) -> BlackOilModelState:
        """
        Reads one state.

        :param step: The accepted step number of the state.
        :param time: The time to look for, in the model's time unit: the state nearest to it is read.
        :param tolerance: How far the time of the state may be from `time`, `None` for any.
        :returns: The state.
        :raises ValidationError: If not exactly one of `step` and `time` is given, or no state
            matches, or the store is not there.
        """
        if (step is None) == (time is None):
            raise ValidationError("Give either `step` or `time`.")

        store = self._open()
        records = store.entries()
        if step is not None:
            matches = [record for record in records if int(record.meta["step"]) == step]
            if not matches:
                saved = [int(record.meta["step"]) for record in records]
                raise ValidationError(
                    f"No state was written at step {step}. Steps written: {saved}."
                )
            chosen = matches[-1]
        else:
            if not records:
                raise ValidationError("No state was written.")

            assert time is not None
            chosen = min(records, key=lambda record: abs(float(record.meta["time"]) - time))
            if tolerance is not None and abs(float(chosen.meta["time"]) - time) > tolerance:
                raise ValidationError(
                    f"No state was written within {tolerance} of time {time}: the nearest is at "
                    f"{chosen.meta['time']}."
                )
        return next(iter(store.load(BlackOilModelState, indices=[chosen.idx])))

    def load_latest(self) -> BlackOilModelState:
        """
        :returns: The state written last.
        :raises ValidationError: If none was written or the store is not there.
        """
        store = self._open()
        last = store.max_index()
        if last is None:
            raise ValidationError("No state was written.")
        return next(iter(store.load(BlackOilModelState, indices=[last])))

    def _read(
        self, *, records: typing.Sequence[EntryMeta]
    ) -> typing.Generator[BlackOilModelState, None, None]:
        """Reads the entries of a snapshot of the index one at a time, as `load` reads one."""
        store = self._open()
        for record in records:
            yield next(iter(store.load(BlackOilModelState, indices=[record.idx])))

    def __iter__(self) -> typing.Iterator[BlackOilModelState]:
        """
        Reads the states one at a time, in the order of their steps, so that only one is in memory.
        It goes over the states written when the iteration starts: a member that still writes does
        not change what one pass sees. A state that is damaged or gone raises as `load` does.

        :returns: An iterator of the states.
        :raises ValidationError: If the store is not there.
        """
        records = sorted(self.records, key=lambda record: (int(record.meta["step"]), record.idx))
        return self._read(records=records)

    def iterate(self, *, steps: typing.Collection[Integer]) -> typing.Iterator[BlackOilModelState]:
        """
        Reads the states of some steps, as iterating over the handle reads all of them.

        :param steps: The steps to read. One that was not written is left out.
        :returns: An iterator of the states in the order of their steps.
        :raises ValidationError: If the store is not there.
        """
        wanted = frozenset(int(step) for step in steps)
        records = sorted(
            (record for record in self.records if int(record.meta["step"]) in wanted),
            key=lambda record: (int(record.meta["step"]), record.idx),
        )
        return self._read(records=records)

    def stream(self) -> DataStream[BlackOilModelState]:
        """
        Gives the written states as a `DataStream` that can only be read: `until`, `while_`,
        `replay`, `last` and `progress` work as on any stream, and `checkpoints` if the member kept
        checkpoints.

        :returns: The stream.
        :raises ValidationError: If the store is not there.
        """
        store = self._open()
        checkpoints = (
            open_store(self.checkpoints)
            if self.checkpoints is not None and self.checkpoints.exists()
            else None
        )
        return DataStream(BlackOilModelState, store=store, checkpoint_store=checkpoints)
