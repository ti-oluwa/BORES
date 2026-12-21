"""Which sinks take which records, and the handler that writes them."""

import contextlib
import fnmatch
import logging
import os
import sys
import typing
from collections.abc import Callable, Iterable, Mapping

from bores.logs.context import _NO_FIELDS, HANDLER_NAME, LEVELS
from bores.logs.events import JsonFormatter, LogEvent, TextFormatter
from bores.logs.sinks import LogSink, resolve_sink

RouteMatch = str | Callable[[logging.LogRecord], bool]
"""
Which records a route takes: a logger-name glob (`"bores.wells*"`, `"*"` for all), a field glob
(`"well=INJ-*"`), a level (`"level>=WARNING"`), or a function of the record.
"""

SinksSpec = typing.Any
"""A sink, a list of them, or a `{match: sink or list of sinks}` mapping (see `RouteMatch`)."""

Route = tuple[Callable[[logging.LogRecord], bool], LogSink]


def build_matcher(match: RouteMatch) -> Callable[[logging.LogRecord], bool]:
    """
    Turns a route's match into a function of a record.

    :param match: The match.
    :returns: A function that says whether the route takes the record.
    :raises ValueError: If a level is not the name of one.
    """
    if callable(match):
        return match
    if match == "*":
        return lambda record: True

    if match.startswith("level>="):
        number = LEVELS.get(match[7:].strip().upper())
        if number is None:
            raise ValueError(f"{match!r} does not name a level.")
        return lambda record: record.levelno >= number

    key, equals, pattern = match.partition("=")
    if equals and key.isidentifier():
        return lambda record: fnmatch.fnmatchcase(
            str(getattr(record, "fields", _NO_FIELDS).get(key, "")), pattern
        )
    return lambda record: fnmatch.fnmatchcase(record.name, match)


def _is_many(value: typing.Any) -> bool:
    return (
        isinstance(value, Iterable)
        and not isinstance(value, (str, os.PathLike))
        and not isinstance(value, LogSink)
    )


def build_routes(sinks: SinksSpec) -> list[Route]:
    """
    Turns the `sinks` of `configure_logging` into routes.

    :param sinks: See `SinksSpec`. `None` is one `StderrSink`.
    :returns: Each route's matching function and sink.
    """
    if isinstance(sinks, Mapping):
        routes: list[Route] = []
        for match, target in sinks.items():
            matcher = build_matcher(match)
            routes.extend(
                (matcher, resolve_sink(item))
                for item in (target if _is_many(target) else [target])
            )
        return routes
    everything = build_matcher("*")
    return [(everything, resolve_sink(item)) for item in (sinks if _is_many(sinks) else [sinks])]


class SinkHandler(logging.Handler):
    """
    Builds a `LogEvent` for each record and writes it to the sinks whose route takes it.

    A record that no route takes is dropped. Every sink failure is swallowed and reported once,
    so a full disk or a closed pipe cannot stop a run.
    """

    def __init__(
        self, routes: list[Route], *, format: str = "text", level: int = logging.NOTSET
    ) -> None:
        super().__init__(level=level)
        self.name = HANDLER_NAME
        self.routes = routes
        self.formatters: dict[str, logging.Formatter] = {
            "text": TextFormatter(),
            "color": TextFormatter(color=True),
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
        event: LogEvent | None = None
        for matches, sink in self.routes:
            try:
                if not matches(record):
                    continue
                if event is None:
                    event = LogEvent(record, self.formatters, self.default_format)
                sink.write(event)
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
