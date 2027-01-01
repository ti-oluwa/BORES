"""Destinations for log events: streams, files, memory, a function."""

import collections
import contextlib
import errno
import logging
import os
import sys
import typing
from collections.abc import Callable

from bores.errors import UnsafePathError
from bores.files.names import to_path
from bores.logs.events import LogEvent
from bores.types import PathOrStr


@typing.runtime_checkable
class LogSink(typing.Protocol):
    """A destination for log events. Implement `write` to send the log anywhere."""

    def write(self, event: LogEvent) -> None:
        """Writes one event."""
        ...

    def flush(self) -> None:
        """Flushes buffered output. May do nothing."""
        ...

    def close(self) -> None:
        """Releases what the sink holds. May do nothing."""
        ...


class LineSink:
    """
    The base of a sink that wants text: implement `write_line`.

    `format` is `"text"`, `"json"` or `None` for the format given to `configure_logging`.
    """

    format: str | None = None

    def write(self, event: LogEvent) -> None:
        self.write_line(event.line(self.format))

    def write_line(self, line: str) -> None:
        """Writes one formatted line."""
        raise NotImplementedError

    def flush(self) -> None:
        return

    def close(self) -> None:
        return


def supports_color(stream: typing.TextIO) -> bool:
    """
    Says whether a stream shows ANSI colours: a terminal that is not `dumb`, unless `NO_COLOR` is
    set, and any stream if `FORCE_COLOR` is set (the conventions of no-color.org and force-color).

    :param stream: The stream.
    :returns: Whether to colour what is written to it.
    """
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM") == "dumb":
        return False
    # A live display redirects `sys.stderr` to a proxy that cannot say it is a terminal
    stream = getattr(stream, "rich_proxied_file", None) or stream
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


class StreamSink(LineSink):
    """A sink that writes to a text stream, which it flushes and never closes."""

    def __init__(self, stream: typing.TextIO, *, format: str | None = None) -> None:
        """
        :param stream: The stream to write to.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.stream = stream
        self.format = format

    def write(self, event: LogEvent) -> None:
        kind = self.format or event.default_format
        if kind == "text" and supports_color(self.stream):
            kind = "color"
        self.write_line(event.line(kind))

    def write_line(self, line: str) -> None:
        self.stream.write(line + "\n")

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self.stream.flush()

    def close(self) -> None:
        self.flush()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class StderrSink(StreamSink):
    """Writes to `sys.stderr`, looked up when it writes, so a stream a notebook swaps is honoured."""

    def __init__(self, *, format: str | None = None) -> None:
        self.format = format

    @property
    def stream(self) -> typing.TextIO:  # type: ignore[override]
        return sys.stderr


class StdoutSink(StreamSink):
    """Writes to `sys.stdout`, looked up when it writes, so a stream a notebook swaps is honoured."""

    def __init__(self, *, format: str | None = None) -> None:
        self.format = format

    @property
    def stream(self) -> typing.TextIO:  # type: ignore[override]
        return sys.stdout


class FileSink(LineSink):
    """
    A sink that appends to a file, opened on the first line and rotated by size.

    Lines are buffered and flushed when a record of warning level or above arrives, when asked to
    flush, and at exit, so debug output is not one disk write per line. Not safe for several
    processes writing the same file: give each its own.
    """

    def __init__(
        self,
        path: PathOrStr,
        *,
        mode: str = "a",
        encoding: str = "utf-8",
        errors: str = "strict",
        maximum_bytes: int | None = None,
        backups: int = 3,
        format: str | None = None,
    ) -> None:
        """
        :param path: The file. Its folder is made on the first line.
        :param mode: `"a"` appends across runs, `"w"` starts the file over each run.
        :param encoding: Text encoding.
        :param errors: What to do with text the encoding cannot hold, as for `open`.
        :param maximum_bytes: Size at which the file is rotated to `path.1`, `path.2`, ...
            `None` never rotates.
        :param backups: How many rotated files are kept.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.path = to_path(path)
        self.mode = mode
        self.encoding = encoding
        self.errors = errors
        self.maximum_bytes = maximum_bytes
        self.backups = backups
        self.format = format
        self._file: typing.IO[str] | None = None
        self._size = 0

    def _open(self) -> typing.IO[str]:
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self._open_without_following_links()
            self._size = self._file.tell()
        return self._file

    def _open_without_following_links(self) -> typing.IO[str]:
        """
        Opens the file for appending or for starting over, as `mode` says. A link in the place of
        the file is refused, since a log in a directory others can write to (such as `/tmp`) could
        be pointed at a file of the user's and add lines to it.

        :raises UnsafePathError: If the path is a symbolic link.
        """
        flags = (
            os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        )
        flags |= os.O_APPEND if self.mode == "a" else os.O_TRUNC
        try:
            descriptor = os.open(self.path, flags, 0o666)
        except OSError as error:
            if error.errno == errno.ELOOP or self.path.is_symlink():
                raise UnsafePathError(
                    f"The log file {self.path} is a symbolic link, which a file sink does not "
                    "follow. Remove it or log to another file."
                ) from error
            raise
        return os.fdopen(
            descriptor,
            "a" if self.mode == "a" else "w",
            encoding=self.encoding,
            errors=self.errors,
        )

    def _rotate(self) -> None:
        self.close()
        for index in range(self.backups, 0, -1):
            source = (
                self.path if index == 1 else self.path.with_name(f"{self.path.name}.{index - 1}")
            )
            if source.exists():
                source.replace(self.path.with_name(f"{self.path.name}.{index}"))
        self.mode = "w" if self.backups == 0 else "a"

    def write(self, event: LogEvent) -> None:
        super().write(event)
        if event.record.levelno >= logging.WARNING:
            self.flush()

    def write_line(self, line: str) -> None:
        if self.maximum_bytes is not None and self._size >= self.maximum_bytes:
            self._rotate()
        self._open().write(line + "\n")
        self._size += len(line.encode(self.encoding, self.errors)) + 1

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


class MemorySink(LineSink):
    """
    A sink that keeps the last lines in memory, for a bug report, a test or a log panel.

    It is a ring: when `capacity` lines are held the oldest is dropped.
    """

    def __init__(self, *, capacity: int = 1000, format: str | None = None) -> None:
        """
        :param capacity: How many lines to keep.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.lines: collections.deque[str] = collections.deque(maxlen=capacity)
        self.format = format

    def write_line(self, line: str) -> None:
        self.lines.append(line)

    def text(self) -> str:
        """
        Returns the held lines.

        :returns: The lines, one per line.
        """
        return "\n".join(self.lines)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self.lines)} lines)"


class CallbackSink(LineSink):
    """A sink that hands each formatted line to a function."""

    def __init__(
        self, callback: Callable[[str], typing.Any], *, format: str | None = None
    ) -> None:
        """
        :param callback: Called with every formatted line.
        :param format: `"text"`, `"json"`, or `None` for the format of `configure_logging`.
        """
        self.callback = callback
        self.format = format

    def write_line(self, line: str) -> None:
        self.callback(line)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.callback!r})"


def resolve_sink(spec: typing.Any) -> LogSink:
    """
    Turns what a user passes into a sink.

    :param spec: A sink (kept), a sink class (built with no arguments), `None` or `"stderr"`,
        `"stdout"`, `"loguru"` (a `LoguruSink`, which needs the `loguru` extra), a path (a
        `FileSink`) or a function of a line (a `CallbackSink`).
    :returns: The sink.
    :raises ImportError: For `"loguru"` when loguru is not installed.
    """
    if spec is None:
        return StderrSink()
    if isinstance(spec, LogSink):
        return spec
    if isinstance(spec, type):
        return spec()
    if isinstance(spec, str):
        name = spec.lower()
        if name in ("stderr", "console"):
            return StderrSink()
        if name == "stdout":
            return StdoutSink()
        if name == "loguru":
            from bores.logs.integrations.loguru import LoguruSink

            return LoguruSink()

    if isinstance(spec, (str, os.PathLike)):
        return FileSink(spec)
    if callable(spec):
        return CallbackSink(spec)
    raise TypeError(f"{spec!r} is not a log sink.")
