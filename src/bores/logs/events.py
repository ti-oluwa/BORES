"""Log events a sink receives. An event is a record with its fields, and the formatters of a line."""

import datetime
import json
import logging
import time as clock
import typing
from collections.abc import Mapping

from bores.logs.context import _NO_FIELDS, JSON_SCHEMA_VERSION, ROOT_LOGGER_NAME
from bores.logs.utils import escape_control_characters

RESET = "\x1b[0m"
DIM = "\x1b[2m"
LEVEL_STYLES: dict[int, str] = {
    logging.DEBUG: "\x1b[2;36m",
    logging.INFO: "\x1b[32m",
    logging.WARNING: "\x1b[1;33m",
    logging.ERROR: "\x1b[1;31m",
    logging.CRITICAL: "\x1b[1;97;41m",
}
"""ANSI style of each level's name."""
CHANNEL_STYLE = "\x1b[34m"
"""ANSI style of the channel (the logger's name below `bores`)."""

CHANNEL_WIDTH = 18
"""Width the channel is padded to, so the messages line up. A longer one pushes its message right."""


class TextFormatter(logging.Formatter):
    """
    The default line: a dim time, the level, the channel, the message, then the fields.

    ```
    12:03:41.512  INFO     simulation.case.run  Run ended: 9 steps, 1 cut, 31 Newton iterations.
    12:03:41.518  WARNING  solvers.wells       Well INJ-1 shut in by an economic limit.  step=9 elapsed_time_days=41.5 well=INJ-1
    ```

    With `color` the time and the field names are dim, the level is coloured by its severity and
    the channel is blue. The lines of a message that has several, or of a traceback, are indented
    under its first, so a record stays one block in a long log.
    """

    def __init__(self, *, color: bool = False) -> None:
        super().__init__()
        self.color = color

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        stamp = clock.localtime(record.created)
        return f"{clock.strftime('%H:%M:%S', stamp)}.{int(record.msecs):03d}"

    def format_fields(self, fields: Mapping[str, typing.Any]) -> str:
        """
        Returns the fields as `name=value`, in the order they were set.

        :param fields: The fields.
        :returns: The text, with the names dim if the formatter colours.
        """
        parts = []
        for key, value in fields.items():
            text = f"{value:g}" if isinstance(value, float) else str(value)
            key = escape_control_characters(str(key), keep_line_feeds=False)
            text = escape_control_characters(text, keep_line_feeds=False)
            parts.append(f"{DIM}{key}={RESET}{text}" if self.color else f"{key}={text}")
        return " ".join(parts)

    def format(self, record: logging.LogRecord) -> str:
        channel = record.name.removeprefix(f"{ROOT_LOGGER_NAME}.")
        stamp, level = self.formatTime(record), record.levelname
        channel = f"{channel:<{CHANNEL_WIDTH}}"
        if self.color:
            stamp = f"{DIM}{stamp}{RESET}"
            level = f"{LEVEL_STYLES.get(record.levelno, '')}{level:<8}{RESET}"
            channel = f"{CHANNEL_STYLE}{channel}{RESET}"
        else:
            level = f"{level:<8}"

        message = escape_control_characters(record.getMessage())
        fields = getattr(record, "fields", None)
        if fields:
            message += f"  {self.format_fields(fields)}"
        if record.exc_info:
            message += "\n" + escape_control_characters(self.formatException(record.exc_info))
        elif record.exc_text:
            message += "\n" + escape_control_characters(record.exc_text)

        first, *rest = message.split("\n")
        indent = " " * (12 + 2 + 8 + 1 + CHANNEL_WIDTH + 1)
        return "\n".join([
            f"{stamp}  {level} {channel} {first}",
            *(indent + line for line in rest),
        ])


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
