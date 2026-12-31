"""Sinks that listen to the log for a while, beside whatever logging an application has set up."""

import contextlib
import logging
import threading
from collections.abc import Callable, Iterator

import attrs

from bores.logs.context import LEVELS, ROOT_LOGGER_NAME, ContextFilter
from bores.logs.routing import RouteMatch, SinkHandler, SinksSpec, build_matcher, build_routes

__all__ = ["SinkAttachment", "attach_sinks"]

_lock = threading.Lock()
_open: "list[SinkAttachment]" = []
"""The attachments that are open, which the lowering of the level is shared by."""

_original_level = logging.NOTSET
"""The level the `bores` logger had when the first attachment opened."""

_original_effective = logging.INFO
"""The level that was in force then, which is what the handlers already there are held at."""

_held_handlers: list[tuple[logging.Handler, int]] = []
"""The handlers whose level was raised for the length of the attachments, with the level they
had, so that what they print does not change."""


def _as_level(level: int | str) -> int:
    if isinstance(level, str):
        number = LEVELS.get(level.upper())
        if number is None:
            raise ValueError(f"{level!r} does not name a level.")
        return number
    return level


def narrow_route(
    narrow: Callable[[logging.LogRecord], bool], take: Callable[[logging.LogRecord], bool]
) -> Callable[[logging.LogRecord], bool]:
    """Makes a route take only the records that `narrow` takes too."""

    def takes(record: logging.LogRecord) -> bool:
        return narrow(record) and take(record)

    return takes


def _handlers_that_see(logger: logging.Logger) -> Iterator[logging.Handler]:
    """Gives every handler a record of `logger` reaches: its own and, while it propagates, its
    ancestors'."""
    current: logging.Logger | None = logger
    while current is not None:
        yield from current.handlers
        if not current.propagate:
            break
        current = current.parent


@attrs.define(slots=True)
class SinkAttachment:
    """
    Sinks that are attached to the `bores` log, and detached later: `open` and `close`, or the
    `attach_sinks` context manager for a block.

    The handlers already on the log keep what they show. While the first attachment is open the
    `bores` logger is lowered to the attachment's level, so that its records exist, and each
    handler that was there is held at the level the logger had, so that a console does not fill up
    with the debug records of a log file. Attachments nest and share the lowering, and the last to
    close restores it.
    """

    sinks: SinksSpec
    """Where the records go: a sink, a list of sinks, or a `{match: sink}` mapping, as
    `configure_logging` takes."""

    level: int = attrs.field(default=logging.DEBUG, converter=_as_level)
    """The lowest level of record the sinks are given."""

    match: RouteMatch | None = None
    """Which records are given to the sinks, `None` for all. A record of one run is told by its
    `run_id` field: `"run_id=<id>"`."""

    handler: SinkHandler | None = attrs.field(default=None, init=False, repr=False)
    """The handler this attachment added, `None` while it is not open."""

    def open(self) -> None:
        """Attaches the sinks. Does nothing if they are attached already."""
        global _original_level, _original_effective
        if self.handler is not None:
            return

        routes = build_routes(self.sinks)
        if self.match is not None:
            narrow = build_matcher(self.match)
            routes = [(narrow_route(narrow, take), sink) for take, sink in routes]

        handler = SinkHandler(routes)
        handler.name = f"{ROOT_LOGGER_NAME}.attached"
        handler.setLevel(self.level)
        handler.addFilter(ContextFilter())
        logger = logging.getLogger(ROOT_LOGGER_NAME)
        with _lock:
            if not _open:
                _original_level = logger.level
                _original_effective = logger.getEffectiveLevel()
                _held_handlers.clear()
                for other in _handlers_that_see(logger):
                    if other.level < _original_effective:
                        _held_handlers.append((other, other.level))
                        other.setLevel(_original_effective)

            _open.append(self)
            logger.addHandler(handler)
            self.handler = handler
            _set_logger_level(logger)

    def close(self) -> None:
        """Detaches the sinks and closes them. Does nothing if they are not attached."""
        handler, self.handler = self.handler, None
        if handler is None:
            return

        logger = logging.getLogger(ROOT_LOGGER_NAME)
        with _lock:
            logger.removeHandler(handler)
            _open[:] = [other for other in _open if other is not self]
            _set_logger_level(logger)
            if not _open:
                for held, level in _held_handlers:
                    held.setLevel(level)
                _held_handlers.clear()
        with contextlib.suppress(Exception):
            handler.flush()
            handler.close()


def _set_logger_level(logger: logging.Logger) -> None:
    """Sets the level of the `bores` logger to the lowest any open attachment asks for, or to the
    level it had before any."""
    wanted = min((attached.level for attached in _open), default=None)
    if wanted is not None and wanted < _original_effective:
        logger.setLevel(wanted)
    else:
        logger.setLevel(_original_level)


@contextlib.contextmanager
def attach_sinks(
    *,
    sinks: SinksSpec,
    level: int | str = logging.DEBUG,
    match: RouteMatch | None = None,
) -> Iterator[SinkAttachment]:
    """
    Gives sinks the log of `bores` for the length of a block, without touching the logging that is
    set up. `configure_logging` replaces the handler a program has, which is wrong for a run that
    only wants its own files.

    :param sinks: One sink, a list, or a `{match: sink}` mapping.
    :param level: The lowest level of record the sinks get. The `bores` logger is lowered to it for
        the block if it is higher, and the handlers already there keep the level they had.
    :param match: Narrows the records the sinks get, such as `"run_id=abc"`.
    :returns: The attachment, which is closed when the block ends.
    """
    attachment = SinkAttachment(sinks=sinks, level=level, match=match)
    attachment.open()
    try:
        yield attachment
    finally:
        attachment.close()
