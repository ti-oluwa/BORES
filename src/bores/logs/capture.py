"""Collects the warnings given while something runs, and lets them be shown as they would be."""

import contextlib
import logging
import threading
import typing
import warnings

__all__ = ["capture_messages"]

MAXIMUM_MESSAGES = 200
"""The most messages kept, beyond which the rest are only counted."""

MAXIMUM_CHARACTERS = 4000
"""The most characters kept of one message."""


class MessageHandler(logging.Handler):
    """Keeps the messages of the log records of one thread."""

    def __init__(self, *, keep: typing.Callable[[str], None]) -> None:
        super().__init__(level=logging.WARNING)
        self.keep = keep
        """Takes each message."""

        self.thread = threading.get_ident()
        """The thread whose records are taken."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread:
            self.keep(f"{record.levelname} {record.getMessage()}")


@contextlib.contextmanager
def capture_messages() -> typing.Iterator[list[str]]:
    """
    Collects the Python warnings and the `bores` log records at `WARNING` and above that this
    thread gives while the block runs. Each is still shown as it would have been. A warning that
    the filters of `warnings` hide is not given at all, so it is not collected.

    :returns: The messages, in the order they were given, filled in as the block runs. At the end
        of the block a line counts the ones past the most that are kept.
    """
    messages: list[str] = []
    left_out = 0

    def keep(text: str) -> None:
        nonlocal left_out
        if len(messages) < MAXIMUM_MESSAGES:
            messages.append(text[:MAXIMUM_CHARACTERS])
        else:
            left_out += 1

    handler = MessageHandler(keep=keep)
    logger = logging.getLogger("bores")
    logger.addHandler(handler)
    thread = threading.get_ident()
    show = warnings.showwarning

    def show_and_keep(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: typing.TextIO | None = None,
        line: str | None = None,
    ) -> None:
        if threading.get_ident() == thread:
            keep(f"WARNING {message}")
        show(message, category, filename, lineno, file, line)

    warnings.showwarning = show_and_keep
    try:
        yield messages
    finally:
        warnings.showwarning = show
        logger.removeHandler(handler)
        if left_out:
            messages.append(f"and {left_out} more messages")
