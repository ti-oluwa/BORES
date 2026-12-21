"""Fields that records carry. The context of a block, a bound logger, a named event."""

import contextlib
import contextvars
import logging
import types
import typing
from collections.abc import Iterator, Mapping

JSON_SCHEMA_VERSION = 1
"""Version of the keys of a JSON line, raised when one changes meaning."""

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

_NO_FIELDS: Mapping[str, typing.Any] = types.MappingProxyType({})
_context: contextvars.ContextVar[Mapping[str, typing.Any]] = contextvars.ContextVar(
    "bores_log_context",
    default=_NO_FIELDS,
)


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

    :param fields: Name and value of each field. Inner blocks add to,
        and may override, outer ones.
    """
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def set_log_fields(**fields: typing.Any) -> contextvars.Token[Mapping[str, typing.Any]]:
    """
    Sets fields on the current context without a block, for a loop that
    updates them every step.

    Cheaper than entering a `log_context` per iteration.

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


class BoundLogger(logging.LoggerAdapter):  # type: ignore[type-arg]
    """A logger whose every record carries extra fields."""

    def process(self, msg: typing.Any, kwargs: typing.Any) -> tuple[typing.Any, typing.Any]:
        extra = dict(kwargs.get("extra") or {})
        extra["fields"] = {**self.extra["fields"], **extra.get("fields", {})}  # type: ignore[index]
        kwargs["extra"] = extra
        return msg, kwargs


def bind(logger: logging.Logger, **fields: typing.Any) -> "logging.LoggerAdapter[logging.Logger]":
    """
    Returns a logger whose records carry `fields`.

    :param logger: The logger to wrap.
    :param fields: Fields to add to each record (`well="INJ-1"`). A route 
        can match on them (`"well=INJ-*"`).
    :returns: The wrapped logger, used like `logger`.
    """
    return BoundLogger(logger, {"fields": fields})


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    *args: typing.Any,
    **fields: typing.Any,
) -> None:
    """
    Logs a named event: human text for people, a stable `event` and data fields for machines.

    Costs one level check when `level` is off. The fields are built by the caller, so a costly one
    belongs behind `logger.isEnabledFor`.

    :param logger: The logger.
    :param level: The level.
    :param event: The event's stable name, in `snake_case`.
    :param message: The text, with `%` placeholders for `args`.
    :param args: Values for the placeholders.
    :param fields: The event's data, with a unit suffix where one is ambiguous (`time_days`).
    """
    if logger.isEnabledFor(level):
        logger.log(level, message, *args, extra={"event": event, "fields": fields}, stacklevel=2)


class ContextFilter(logging.Filter):
    """
    Stamps a record with the fields of the context and of its logger, and an `event` if it has none.

    The sink handler has one. Attach it to a handler of your own, so that records which reach it
    (with `propagate=True`) carry the same fields. It never changes how a record is created.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        fields = _context.get()
        own = getattr(record, "fields", None)
        record.fields = {**fields, **own} if own else fields  # type: ignore[attr-defined]
        if not hasattr(record, "event"):
            record.event = None  # type: ignore[attr-defined]
        return True
