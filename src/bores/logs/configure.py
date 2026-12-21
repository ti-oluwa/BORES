"""`configure_logging` and `shutdown_logging`, the only functions that change the logging of the application."""

import atexit
import logging
import logging.handlers
import os
import queue
import sys
import threading
import typing

from bores.logs.background import BlockingStopListener, DroppingQueueHandler
from bores.logs.context import HANDLER_NAME, ROOT_LOGGER_NAME, ContextFilter
from bores.logs.routing import SinkHandler, SinksSpec, build_routes

# An unconfigured library prints nothing, not even a warning through the last-resort handler
logging.getLogger(ROOT_LOGGER_NAME).addHandler(logging.NullHandler())

_listener: logging.handlers.QueueListener | None = None
_saved: tuple[int, bool] | None = None
_front: DroppingQueueHandler | None = None
_lock = threading.Lock()
_exit_hook_registered = False


def shutdown_logging() -> None:
    """
    Removes the handler `configure_logging` installed, flushes and closes its sinks and stops the
    background writer, reporting the records a full queue dropped. It runs at exit once logging has
    been configured.
    """
    global _listener, _front, _saved
    with _lock:
        logger = logging.getLogger(ROOT_LOGGER_NAME)
        if _saved is not None:
            logger.setLevel(_saved[0])
            logger.propagate = _saved[1]
            _saved = None

        listener, _listener = _listener, None
        front, _front = _front, None
        if listener is not None:
            listener.stop()

        if front is not None and front.dropped:
            print(
                f"bores.logs: {front.dropped} records were dropped by a full queue.",
                file=sys.stderr,
            )
        for handler in list(logger.handlers):
            if handler.name in (HANDLER_NAME, f"{HANDLER_NAME}.queue"):
                logger.removeHandler(handler)
                if handler.name == HANDLER_NAME:
                    handler.close()


def configure_logging(
    *,
    sinks: SinksSpec = None,
    level: int | str | None = None,
    format: typing.Literal["text", "json"] | None = None,
    background: bool = False,
    propagate: bool = False,
    queue_size: int = 10_000,
    from_environment: bool = False,
) -> SinkHandler:
    """
    Sends the log of every `bores` logger to `sinks`, replacing an earlier call.

    :param sinks: One sink, a list of sinks, or a `{match: sink(s)}` mapping that sends only the
        records a match takes to its sinks (see `RouteMatch`). A sink is a `LogSink`, a path (a
        `FileSink`), `"stderr"`, `"stdout"`, `"loguru"` or a function of a line. `None` writes to
        stderr.
    :param level: Level of the `bores` logger, by name or number. `None` keeps the level it has,
        or `INFO` if it has none.
    :param format: How a line is formatted for a sink that does not choose: `"text"` (the default)
        or `"json"`.
    :param background: Whether the sinks are written by one thread, off a bounded queue, so that a
        slow sink does not slow the run. Records past `queue_size` are dropped, never waited for,
        and the count is reported when logging shuts down.
    :param propagate: Whether records also reach the root logger's handlers. Off by default, so
        output does not appear twice when the application has configured the root logger.
    :param queue_size: Records the background queue holds.
    :param from_environment: Whether to fill what the call leaves out from `BORES_LOG` (level),
        `BORES_LOG_FILE` (a path for `sinks`) and `BORES_LOG_FORMAT`. Nothing reads the
        environment unless this is set.
    :returns: The handler that was installed.
    """
    global _listener, _front, _saved, _exit_hook_registered
    if from_environment:
        level = level if level is not None else os.environ.get("BORES_LOG") or None
        format = format or typing.cast(
            "typing.Literal['text', 'json'] | None", os.environ.get("BORES_LOG_FORMAT") or None
        )
        if sinks is None and os.environ.get("BORES_LOG_FILE"):
            sinks = os.environ["BORES_LOG_FILE"]

    shutdown_logging()
    handler = SinkHandler(build_routes(sinks), format=format or "text")
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    with _lock:
        _saved = (logger.level, logger.propagate)
        if level is not None:
            logger.setLevel(level.upper() if isinstance(level, str) else level)
        elif logger.level == logging.NOTSET:
            logger.setLevel(logging.INFO)

        logger.propagate = propagate
        if background:
            records: queue.Queue[logging.LogRecord] = queue.Queue(maxsize=queue_size)
            front = DroppingQueueHandler(records)
            front.name = f"{HANDLER_NAME}.queue"
            # The filter runs on the handler the logger calls, which is in the caller's thread
            front.addFilter(ContextFilter())
            listener = BlockingStopListener(records, handler, respect_handler_level=True)
            listener.start()
            _listener, _front = listener, front
            logger.addHandler(front)
        else:
            handler.addFilter(ContextFilter())
            logger.addHandler(handler)

        if not _exit_hook_registered:
            _exit_hook_registered = True
            atexit.register(shutdown_logging)
    return handler
