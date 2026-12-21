"""
Logging for BORES: standard `logging` loggers, routed by name or tag to pluggable sinks.

BORES logs through the standard library, so any handler a user already has works, and a library
that is not configured prints nothing. `configure_logging` is the one call that turns it on and
decides where each part of the log goes:

```python
import bores
from bores.logs import FileSink, StderrSink, configure_logging

configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": FileSink("wells.log"),  # by logger name (fnmatch)
        "tag:well:INJ-1": FileSink("injector.log"),  # by tag
        "*": StderrSink(),
    },
)
```

**Channels and tags.** The logger name is the channel (`bores.wells.resolution`, `bores.solvers.newton`),
and every record also carries tags: its channel prefixes (`wells`, `wells.resolution`), tags a call site
adds with `tagged(...)` and tags a block adds with `log_tags(...)`. A `"tag:<name>"` route matches any
record that carries the tag, wherever it came from.

**Context.** `log_context(step=..., time=...)` fills fields that every record inside the block
carries (the run loop sets the step and the time, so a line from deep in a solve says when it
happened) without passing them down.

**Cost.** A disabled record costs one cached level check. Log at the granularity of a step, a
well, a solve, never of a cell, never inside a kernel, and guard anything costly to build with
`logger.isEnabledFor(...)`. `timed` and `warn_once` are free when their level is off. Sinks run in
the thread that logs, unless `background=True` hands them to one writer thread, so a slow disk
does not stall a run.

**Levels.** `ERROR` a run or a step cannot continue; `WARNING` the result is affected or a fallback
was taken; `INFO` once per run or per event a user wants to know about (a well shut in, a run
ending); `DEBUG` once per step or per solve, for diagnosing.
"""

import atexit
import collections
import contextlib
import contextvars
import fnmatch
import json
import logging
import logging.handlers
import os
import pathlib
import queue
import sys
import threading
import time as clock
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping

__all__ = [
    "CallbackSink",
    "FileSink",
    "JsonFormatter",
    "LogSink",
    "MemorySink",
    "RouteMatch",
    "SinksSpec",
    "StderrSink",
    "StdoutSink",
    "TextFormatter",
    "configure_logging",
    "get_log_context",
    "log_context",
    "log_tags",
    "reset_log_fields",
    "reset_warn_once",
    "set_log_fields",
    "shutdown_logging",
    "tagged",
    "timed",
    "warn_once",
]

LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
"""The names of the levels."""

ROOT_LOGGER_NAME = "bores"
"""Name of the logger every BORES logger descends from."""

HANDLER_NAME = "bores.logs"
"""Name of the handler `configure_logging` installs, so a second call replaces it."""

logging.getLogger(ROOT_LOGGER_NAME).addHandler(logging.NullHandler())

_NO_FIELDS: Mapping[str, typing.Any] = types.MappingProxyType({})
_context: contextvars.ContextVar[Mapping[str, typing.Any]] = contextvars.ContextVar(
    "bores_log_context",
    default=_NO_FIELDS,
)
_context_tags: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "bores_log_tags", default=frozenset()
)


# --------------------------------------------------------------------------------------------
# Context and tags
# --------------------------------------------------------------------------------------------


def get_log_context() -> Mapping[str, typing.Any]:
    """
    Returns the fields every record logged now carries.

    :returns: The fields set by the enclosing `log_context` blocks.
    """
    return _context.get()


@contextlib.contextmanager
def log_context(**fields: typing.Any) -> Iterator[None]:
    """
    Adds fields to every record logged inside the block, in this thread or task.

    :param fields: Name and value of each field. Inner blocks add to, and may override, outer ones.
    """
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def set_log_fields(**fields: typing.Any) -> contextvars.Token[Mapping[str, typing.Any]]:
    """
    Sets fields on the current context without a block, for a loop that updates them every step.

    Cheaper than entering a `log_context` per iteration. The fields last until the context ends
    or they are set again.

    :param fields: Name and value of each field.
    :returns: A token for `reset_log_fields`, which puts the context back as it was.
    """
    return _context.set({**_context.get(), **fields})


def reset_log_fields(token: contextvars.Token[Mapping[str, typing.Any]]) -> None:
    """
    Puts the context back as it was before the `set_log_fields` that gave `token`.

    :param token: The token. If it belongs to another context (a generator closed elsewhere) the
        context is cleared instead.
    """
    try:
        _context.reset(token)
    except ValueError:
        _context.set(_NO_FIELDS)


@contextlib.contextmanager
def log_tags(*tags: str) -> Iterator[None]:
    """
    Tags every record logged inside the block, in this thread or task.

    :param tags: The tags, for example `"well:INJ-1"`.
    """
    token = _context_tags.set(_context_tags.get() | frozenset(tags))
    try:
        yield
    finally:
        _context_tags.reset(token)


class TaggedLogger(logging.LoggerAdapter):  # type: ignore[type-arg]
    """A logger whose every record carries extra tags and fields."""

    def process(self, msg: typing.Any, kwargs: typing.Any) -> tuple[typing.Any, typing.Any]:
        extra = dict(kwargs.get("extra") or {})
        extra["tags"] = frozenset(extra.get("tags", ())) | self.extra["tags"]  # type: ignore[index]
        extra["fields"] = {**self.extra["fields"], **extra.get("fields", {})}  # type: ignore[index]
        kwargs["extra"] = extra
        return msg, kwargs


def tagged(
    logger: logging.Logger, *tags: str, **fields: typing.Any
) -> "logging.LoggerAdapter[logging.Logger]":
    """
    Returns a logger whose records carry `tags` and `fields`.

    :param logger: The logger to wrap.
    :param tags: Tags to add, for example `"well:INJ-1"`.
    :param fields: Fields to add to each record (`well="INJ-1"` shows as `well=INJ-1`).
    :returns: The wrapped logger, used like `logger`.
    """
    return TaggedLogger(logger, {"tags": frozenset(tags), "fields": fields})


class ContextFilter(logging.Filter):
    """
    Stamps a record with the context, tags and channel tags in the thread that logs it.

    It runs on the logger, before a record is handed to a background writer, so the context is
    the one of the caller.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        fields = _context.get()
        own = getattr(record, "fields", None)
        record.fields = {**fields, **own} if own else fields  # type: ignore[attr-defined]
        explicit = getattr(record, "tags", None)
        tags = _context_tags.get()
        if explicit:
            tags = tags | frozenset(explicit)
        record.tags = tags | channel_tags(record.name)  # type: ignore[attr-defined]
        return True


_CHANNEL_TAGS: dict[str, frozenset[str]] = {}


def channel_tags(name: str) -> frozenset[str]:
    """
    Returns the tags a logger name implies: each prefix below `bores`, so `bores.wells.resolution`
    is tagged `wells` and `wells.resolution`.

    :param name: The logger name.
    :returns: The tags.
    """
    found = _CHANNEL_TAGS.get(name)
    if found is None:
        parts = name.split(".")
        if parts and parts[0] == ROOT_LOGGER_NAME:
            parts = parts[1:]
        found = frozenset(".".join(parts[: index + 1]) for index in range(len(parts)))
        _CHANNEL_TAGS[name] = found
    return found


# --------------------------------------------------------------------------------------------
# Formatters
# --------------------------------------------------------------------------------------------


def _format_fields(fields: Mapping[str, typing.Any]) -> str:
    return " ".join(
        f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
        for key, value in fields.items()
    )


class TextFormatter(logging.Formatter):
    """`12:03:41.512 WARNING wells.resolution [step=12 time=3.5] message`."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        stamp = clock.localtime(record.created)
        return f"{clock.strftime('%H:%M:%S', stamp)}.{int(record.msecs):03d}"

    def format(self, record: logging.LogRecord) -> str:
        channel = record.name.removeprefix(f"{ROOT_LOGGER_NAME}.")
        fields = getattr(record, "fields", None)
        context = f" [{_format_fields(fields)}]" if fields else ""
        line = f"{self.formatTime(record)} {record.levelname:<7} {channel}{context} {record.getMessage()}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the channel, tags and fields as keys, for log tools."""

    def format(self, record: logging.LogRecord) -> str:
        # The record's own keys come last, so a field called `time` or `level` cannot replace them
        entry: dict[str, typing.Any] = {
            **getattr(record, "fields", {}),
            "timestamp": record.created,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "tags": sorted(getattr(record, "tags", ())),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


# --------------------------------------------------------------------------------------------
# Sinks
# --------------------------------------------------------------------------------------------


@typing.runtime_checkable
class LogSink(typing.Protocol):
    """
    A destination for formatted log lines. Implement `write` to send the log anywhere.

    A sink may set a `format` attribute, `"text"` or `"json"`, to choose how its lines are
    formatted. Without one it takes the format given to `configure_logging`.
    """

    def write(self, line: str) -> None:
        """Writes one formatted record."""
        ...

    def flush(self) -> None:
        """Flushes buffered output. May do nothing."""
        ...

    def close(self) -> None:
        """Releases what the sink holds. May do nothing."""
        ...


class StreamSink:
    """A sink that writes to a text stream."""

    __slots__ = ("format", "stream")

    def __init__(self, stream: typing.TextIO, *, format: str | None = None) -> None:
        """
        :param stream: The stream to write to. It is flushed, never closed.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.stream = stream
        self.format = format

    def write(self, line: str) -> None:
        self.stream.write(line + "\n")

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self.stream.flush()

    def close(self) -> None:
        self.flush()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class StderrSink(StreamSink):
    """Writes to `sys.stderr`, looked up when it writes so a redirected stderr is honoured."""

    def __init__(self, *, format: str | None = None) -> None:
        self.format = format

    @property
    def stream(self) -> typing.TextIO:  # type: ignore[override]
        return sys.stderr


class StdoutSink(StreamSink):
    """Writes to `sys.stdout`, looked up when it writes so a redirected stdout is honoured."""

    def __init__(self, *, format: str | None = None) -> None:
        self.format = format

    @property
    def stream(self) -> typing.TextIO:  # type: ignore[override]
        return sys.stdout


class FileSink:
    """
    A sink that appends to a file, opened on the first line and rotated by size.

    Lines are buffered and flushed when a record of `flush_level` or above arrives, when the
    buffer is asked to flush, and at exit, so debug output is not one disk write per line.
    """

    __slots__ = (
        "_file",
        "_flush_level",
        "_size",
        "backups",
        "encoding",
        "format",
        "maximum_bytes",
        "mode",
        "path",
    )

    def __init__(
        self,
        path: str | pathlib.Path,
        *,
        mode: str = "a",
        encoding: str = "utf-8",
        maximum_bytes: int | None = None,
        backups: int = 3,
        format: str | None = None,
    ) -> None:
        """
        :param path: The file. Its folder is made on the first line.
        :param mode: `"a"` appends across runs, `"w"` starts the file over each run.
        :param encoding: Text encoding.
        :param maximum_bytes: Size at which the file is rotated to `path.1`, `path.2`, ...
            `None` never rotates.
        :param backups: How many rotated files are kept.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.path = pathlib.Path(path)
        self.mode = mode
        self.encoding = encoding
        self.maximum_bytes = maximum_bytes
        self.backups = backups
        self.format = format
        self._file: typing.IO[str] | None = None
        self._size = 0
        self._flush_level = logging.WARNING

    def _open(self) -> typing.IO[str]:
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, self.mode, encoding=self.encoding)
            self._size = self._file.tell()
        return self._file

    def _rotate(self) -> None:
        self.close()
        for index in range(self.backups, 0, -1):
            source = (
                self.path if index == 1 else self.path.with_name(f"{self.path.name}.{index - 1}")
            )
            if source.exists():
                source.replace(self.path.with_name(f"{self.path.name}.{index}"))
        self.mode = "w" if self.backups == 0 else "a"

    def write(self, line: str) -> None:
        if self.maximum_bytes is not None and self._size >= self.maximum_bytes:
            self._rotate()
        handle = self._open()
        handle.write(line + "\n")
        self._size += len(line) + 1

    def flush(self) -> None:
        if self._file is not None:
            with contextlib.suppress(Exception):
                self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            with contextlib.suppress(Exception):
                self._file.close()
            self._file = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self.path)!r})"


class MemorySink:
    """
    A sink that keeps the last lines in memory, for a bug report, a test or a log panel.

    It is a ring: when `capacity` lines are held the oldest is dropped.
    """

    __slots__ = ("format", "lines")

    def __init__(self, *, capacity: int = 1000, format: str | None = None) -> None:
        """
        :param capacity: How many lines to keep.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.lines: collections.deque[str] = collections.deque(maxlen=capacity)
        self.format = format

    def write(self, line: str) -> None:
        self.lines.append(line)

    def flush(self) -> None:
        return

    def close(self) -> None:
        return

    def text(self) -> str:
        """
        Returns the held lines.

        :returns: The lines, one per line.
        """
        return "\n".join(self.lines)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self.lines)} lines)"


class CallbackSink:
    """A sink that hands each formatted line to a function."""

    __slots__ = ("callback", "format")

    def __init__(self, callback: Callable[[str], object], *, format: str | None = None) -> None:
        """
        :param callback: Called with every formatted line.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.callback = callback
        self.format = format

    def write(self, line: str) -> None:
        self.callback(line)

    def flush(self) -> None:
        return

    def close(self) -> None:
        return

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.callback!r})"


def resolve_sink(spec: typing.Any) -> LogSink:
    """
    Turns what a user passes into a sink.

    :param spec: A sink (kept), a sink class (built with no arguments), `None` or `"stderr"`,
        `"stdout"`, a path (a `FileSink`) or a callable taking a line (a `CallbackSink`).
    :returns: The sink.
    """
    if spec is None:
        return StderrSink()
    if isinstance(spec, LogSink):
        return spec
    if isinstance(spec, type):
        return spec()
    if isinstance(spec, str) and spec.lower() in ("stderr", "console"):
        return StderrSink()
    if isinstance(spec, str) and spec.lower() == "stdout":
        return StdoutSink()
    if isinstance(spec, (str, os.PathLike)):
        return FileSink(os.fspath(spec))
    if callable(spec):
        return CallbackSink(spec)
    raise TypeError(f"{spec!r} is not a log sink.")


# --------------------------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------------------------

RouteMatch = str | Callable[[logging.LogRecord], bool]
"""
Which records a route takes: a logger-name pattern (`"bores.wells*"`, `fnmatch` style, `"*"` for
all), `"tag:<name>"` for records that carry a tag (`"tag:well:INJ-1"`), `"level:<NAME>"` for
records of at least that level (`"level:ERROR"`), or a function of the record.
"""

SinksSpec = typing.Any
"""A sink, a list of them, or a `{match: sink or list of sinks}` mapping (see `RouteMatch`)."""


def build_matcher(match: RouteMatch) -> Callable[[logging.LogRecord], bool]:
    """
    Turns a route's match into a function of a record.

    :param match: The match.
    :returns: A function that says whether the route takes the record.
    """
    if callable(match):
        return match
    if match == "*":
        return lambda record: True
    if match.startswith("tag:"):
        tag = match[4:]
        return lambda record: tag in getattr(record, "tags", ())
    if match.startswith("level:"):
        number = LEVELS.get(match[6:].upper())
        if number is None:
            raise ValueError(f"{match!r} does not name a level.")
        return lambda record: record.levelno >= number
    return lambda record: fnmatch.fnmatchcase(record.name, match)


class SinkHandler(logging.Handler):
    """
    Formats each record once per format in use and writes it to the sinks whose route takes it.

    A record that no route takes is dropped. Every sink failure is swallowed and reported once,
    so a full disk or a closed pipe cannot stop a run.
    """

    def __init__(
        self,
        routes: list[tuple[Callable[[logging.LogRecord], bool], LogSink]],
        *,
        format: str = "text",
        level: int = logging.NOTSET,
    ) -> None:
        super().__init__(level=level)
        self.name = HANDLER_NAME
        self.routes = routes
        self.formatters: dict[str, logging.Formatter] = {
            "text": TextFormatter(),
            "json": JsonFormatter(),
        }
        self.default_format = format
        self._reported: set[int] = set()

    @property
    def sinks(self) -> list[LogSink]:
        """Every distinct sink, across routes."""
        seen: list[LogSink] = []
        for _, sink in self.routes:
            if not any(sink is other for other in seen):
                seen.append(sink)
        return seen

    def emit(self, record: logging.LogRecord) -> None:
        lines: dict[str, str] = {}
        for matches, sink in self.routes:
            try:
                if not matches(record):
                    continue
                kind = getattr(sink, "format", None) or self.default_format
                line = lines.get(kind)
                if line is None:
                    line = lines[kind] = self.formatters[kind].format(record)
                sink.write(line)
                if record.levelno >= logging.WARNING and isinstance(sink, FileSink):
                    sink.flush()
            except Exception as exc:
                if id(sink) not in self._reported:
                    self._reported.add(id(sink))
                    print(f"bores.logs: sink {sink!r} failed: {exc!r}", file=sys.stderr)

    def flush(self) -> None:
        for sink in self.sinks:
            with contextlib.suppress(Exception):
                sink.flush()

    def close(self) -> None:
        for sink in self.sinks:
            with contextlib.suppress(Exception):
                sink.close()
        super().close()


def build_routes(
    sinks: SinksSpec,
) -> list[tuple[Callable[[logging.LogRecord], bool], LogSink]]:
    """
    Turns the `sinks` of `configure_logging` into routes.

    :param sinks: See `SinksSpec`. `None` is one `StderrSink`.
    :returns: Each route's matching function and sink.
    """
    routes: list[tuple[Callable[[logging.LogRecord], bool], LogSink]] = []
    if isinstance(sinks, Mapping):
        for match, target in sinks.items():
            matcher = build_matcher(match)
            targets = (
                list(target)
                if isinstance(target, Iterable)
                and not isinstance(target, (str, os.PathLike))
                and not isinstance(target, LogSink)
                else [target]
            )
            routes.extend((matcher, resolve_sink(item)) for item in targets)
        return routes
    items = (
        list(sinks)
        if isinstance(sinks, Iterable)
        and not isinstance(sinks, (str, os.PathLike))
        and not isinstance(sinks, LogSink)
        else [sinks]
    )
    everything = build_matcher("*")
    return [(everything, resolve_sink(item)) for item in items]


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------

_listener: logging.handlers.QueueListener | None = None
_lock = threading.Lock()


def shutdown_logging() -> None:
    """
    Removes the handler `configure_logging` installed, flushes and closes its sinks, and stops the
    background writer. It runs at exit, so a file sink is flushed even if the run raised.
    """
    global _listener
    with _lock:
        logger = logging.getLogger(ROOT_LOGGER_NAME)
        listener, _listener = _listener, None
        if listener is not None:
            listener.stop()
        for handler in list(logger.handlers):
            if handler.name in (HANDLER_NAME, f"{HANDLER_NAME}.queue"):
                logger.removeHandler(handler)
                if handler.name == HANDLER_NAME:
                    handler.close()


atexit.register(shutdown_logging)


def configure_logging(
    *,
    sinks: SinksSpec = None,
    level: int | str | None = None,
    format: typing.Literal["text", "json"] = "text",
    background: bool = False,
    propagate: bool = False,
    queue_size: int = 10_000,
) -> SinkHandler:
    """
    Sends the log of every `bores` logger to `sinks`, replacing an earlier call.

    :param sinks: One sink, a list of sinks, or a `{match: sink(s)}` mapping that sends only the
        records a match takes to its sinks (see `RouteMatch`). A sink is a `LogSink`, a path (a
        `FileSink`), `"stderr"`, `"stdout"` or a function of a line. `None` writes to stderr.
    :param level: Level of the `bores` logger, by name or number. `None` keeps the level it has.
    :param format: How a line is formatted for a sink that does not choose: `"text"` or `"json"`.
    :param background: Whether the sinks are written by one thread, off a bounded queue, so that a
        slow sink does not slow the run. Records past `queue_size` are dropped, never waited for.
    :param propagate: Whether records also reach the root logger's handlers. Off by default, so
        output does not appear twice when the application has configured the root logger.
    :param queue_size: Records the background queue holds.
    :returns: The handler that was installed.
    """
    global _listener
    shutdown_logging()
    handler = SinkHandler(build_routes(sinks), format=format)
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    with _lock:
        if level is not None:
            logger.setLevel(level.upper() if isinstance(level, str) else level)
        elif logger.level == logging.NOTSET:
            logger.setLevel(logging.INFO)
        logger.propagate = propagate
        if background:
            records: queue.Queue[logging.LogRecord] = queue.Queue(maxsize=queue_size)
            front = DroppingQueueHandler(records)
            front.name = f"{HANDLER_NAME}.queue"
            front.addFilter(ContextFilter())
            listener = logging.handlers.QueueListener(records, handler, respect_handler_level=True)
            listener.start()
            _listener = listener
            logger.addHandler(front)
        else:
            # A filter on a logger sees only the records logged on it, not its children's, so the
            # one that stamps the context sits on the handler, which runs in the caller's thread
            handler.addFilter(ContextFilter())
            logger.addHandler(handler)
    return handler


class DroppingQueueHandler(logging.handlers.QueueHandler):
    """A queue handler that drops a record when the queue is full instead of waiting."""

    def enqueue(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(queue.Full):
            self.queue.put_nowait(record)

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        # The stock one formats the message here, and the writer needs the record as it is
        return record


def configure_from_environment() -> SinkHandler | None:
    """
    Configures logging from `BORES_LOG` (a level) and `BORES_LOG_FILE` (a path), if either is set.

    :returns: The handler, or `None` if neither is set.
    """
    level = os.environ.get("BORES_LOG")
    path = os.environ.get("BORES_LOG_FILE")
    if not level and not path:
        return None
    return configure_logging(
        level=(level or "INFO").upper(),
        sinks=FileSink(path) if path else None,
        format="json" if os.environ.get("BORES_LOG_FORMAT", "").lower() == "json" else "text",
    )


# --------------------------------------------------------------------------------------------
# Helpers for call sites
# --------------------------------------------------------------------------------------------

_warned: set[tuple[str, str]] = set()


def warn_once(logger: logging.Logger, key: str, message: str, *args: typing.Any) -> bool:
    """
    Logs a warning the first time `key` is seen for this logger, and nothing after.

    For a condition that holds for a whole run (a fallback, a clamp) and would otherwise repeat
    every step.

    :param logger: The logger.
    :param key: What identifies the condition.
    :param message: The message, with `%` placeholders for `args`.
    :param args: Values for the placeholders.
    :returns: Whether it was logged.
    """
    token = (logger.name, key)
    if token in _warned:
        return False
    _warned.add(token)
    logger.warning(message, *args, stacklevel=2)
    return True


def reset_warn_once() -> None:
    """Forgets every `warn_once` key, so each warns again. A run calls it when it starts."""
    _warned.clear()


class _Timer:
    """The block `timed` returns when its level is on."""

    __slots__ = ("label", "level", "logger", "start")

    def __init__(self, logger: logging.Logger, label: str, level: int) -> None:
        self.logger = logger
        self.label = label
        self.level = level
        self.start = 0.0

    def __enter__(self) -> "_Timer":
        self.start = clock.perf_counter()
        return self

    def __exit__(self, *exc: typing.Any) -> None:
        elapsed: float = clock.perf_counter() - self.start
        self.logger.log(self.level, "%s took %.3f s", self.label, elapsed, stacklevel=2)


class _NoTimer:
    """The block `timed` returns when its level is off: it does nothing."""

    __slots__ = ()

    def __enter__(self) -> "_NoTimer":
        return self

    def __exit__(self, *exc: typing.Any) -> None:
        return


_NO_TIMER = _NoTimer()


def timed(
    logger: logging.Logger, label: str, *, level: int = logging.DEBUG
) -> "_Timer | _NoTimer":
    """
    Logs how long a block took, if `level` is on for `logger`, and costs one level check if not.

    :param logger: The logger.
    :param label: What the block does, for the line `"<label> took 0.123 s"`.
    :param level: The level to log at.
    :returns: The block to enter with `with`.
    """
    if logger.isEnabledFor(level):
        return _Timer(logger, label, level)
    return _NO_TIMER


configure_from_environment()
