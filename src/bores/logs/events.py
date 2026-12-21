"""What a sink receives: a record with its fields, and the formatters of a line."""

import datetime
import json
import logging
import time as clock
import typing
from collections.abc import Mapping

from bores.logs.context import _NO_FIELDS, JSON_SCHEMA_VERSION, ROOT_LOGGER_NAME


def _format_fields(fields: Mapping[str, typing.Any]) -> str:
    return " ".join(
        f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
        for key, value in fields.items()
    )


class TextFormatter(logging.Formatter):
    """`12:03:41.512 WARNING wells.resolution [step=12 time_days=3.5] message`."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        stamp = clock.localtime(record.created)
        return f"{clock.strftime('%H:%M:%S', stamp)}.{int(record.msecs):03d}"

    def format(self, record: logging.LogRecord) -> str:
        channel = record.name.removeprefix(f"{ROOT_LOGGER_NAME}.")
        fields = getattr(record, "fields", None)
        context = f" [{_format_fields(fields)}]" if fields else ""
        line = (
            f"{self.formatTime(record)} {record.levelname:<7} {channel}{context} "
            f"{record.getMessage()}"
        )
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        elif record.exc_text:
            line += "\n" + record.exc_text
        return line


class JsonFormatter(logging.Formatter):
    """
    One JSON object per line, in a stable schema (`JSON_SCHEMA_VERSION`).

    `{"schema": 1, "ts": ISO-8601 UTC, "level", "logger", "event", "msg", "fields": {...},
    "process", "thread", "exc"}`. User fields live under `fields`, so none can replace a key of the
    schema. `event` is `null` for a record that is not a named event, and `exc` is present only
    with an exception.
    """

    def format(self, record: logging.LogRecord) -> str:
        stamp = datetime.datetime.fromtimestamp(record.created, tz=datetime.timezone.utc)
        entry: dict[str, typing.Any] = {
            "schema": JSON_SCHEMA_VERSION,
            "ts": stamp.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None),
            "msg": record.getMessage(),
            "fields": dict(getattr(record, "fields", {})),
            "process": record.process,
            "thread": record.thread,
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        elif record.exc_text:
            entry["exc"] = record.exc_text
        return json.dumps(entry, default=str)


class LogEvent:
    """
    A record on its way to a sink, with its fields and its lines formatted once per format.

    A sink that wants structure reads `record`, `fields` and `event`; one that wants text calls
    `line`.
    """

    __slots__ = ("_formatters", "_lines", "default_format", "event", "fields", "record")

    def __init__(
        self,
        record: logging.LogRecord,
        formatters: Mapping[str, logging.Formatter],
        default_format: str,
    ) -> None:
        self.record = record
        """The standard record."""
        self.fields: Mapping[str, typing.Any] = getattr(record, "fields", _NO_FIELDS)
        """The fields of the record: its context and its own."""
        self.event: str | None = getattr(record, "event", None)
        """The stable name of the event, or `None`."""
        self.default_format = default_format
        """The format of `configure_logging`, for a sink that does not choose one."""
        self._formatters = formatters
        self._lines: dict[str, str] = {}

    def line(self, kind: str | None = None) -> str:
        """
        Returns the record as a line.

        :param kind: `"text"` or `"json"`. `None` is the format of `configure_logging`.
        :returns: The line, formatted the first time it is asked for.
        """
        kind = kind or self.default_format
        found = self._lines.get(kind)
        if found is None:
            found = self._lines[kind] = self._formatters[kind].format(self.record)
        return found
