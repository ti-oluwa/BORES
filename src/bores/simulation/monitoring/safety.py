"""What the live panels of a run and of an ensemble share so that a display never breaks the run."""

from __future__ import annotations

import functools
import logging
import typing

from bores.logs.utils import escape_control_characters, warn_once
from bores.types import Boolean, Integer

if typing.TYPE_CHECKING:
    from rich.console import Console
    from rich.live import Live

__all__ = [
    "NOTE_LIMIT",
    "cut_note",
    "is_interactive",
    "never_raises",
    "render_safely",
    "start_live",
    "stop_live",
    "write_line",
]

NOTE_LIMIT = 110
"""Most characters of a failure, a reason or a name that a panel shows."""

Hook = typing.TypeVar("Hook", bound=typing.Callable[..., None])
"""A hook of an observer, which returns nothing."""


def cut_note(text: str | None, *, limit: Integer = NOTE_LIMIT) -> str:
    """
    Makes a message, a name or a title that comes from a case or a file fit one line of a panel.

    :param text: The text, `None` for none.
    :param limit: Most characters of the result, at least 1.
    :returns: The text on one line with its control characters escaped, cut to `limit` characters
        with an ellipsis.
    """
    if not text:
        return ""
    limit = max(1, int(limit))
    text = escape_control_characters(" ".join(str(text).split()))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def never_raises(*, logger: logging.Logger, subject: str) -> typing.Callable[[Hook], Hook]:
    """
    Makes a decorator for the hooks of a panel, so that whatever a hook raises is logged once and
    goes no further: an observer that raises is dropped from the run, and a display is not worth
    that. Only an `Exception` is caught, so an interrupt goes through.

    :param logger: Where the failure is logged, once for each hook.
    :param subject: What failed, such as `"live panel"`, for the message.
    :returns: The decorator.
    """

    def decorate(hook: Hook) -> Hook:
        @functools.wraps(hook)
        def guarded(self: typing.Any, *arguments: typing.Any) -> None:
            try:
                hook(self, *arguments)
            except Exception as error:
                warn_once(
                    logger,
                    hook.__name__,
                    "The %s failed in %s (%r) and goes on without it.",
                    subject,
                    hook.__name__,
                    error,
                )

        return typing.cast(Hook, guarded)

    return decorate


def render_safely(
    *,
    build: typing.Callable[[], typing.Any],
    fallback: typing.Callable[[], str],
    logger: logging.Logger,
    subject: str,
) -> typing.Any:
    """
    Builds what a live display draws, from its own thread, without raising.

    :param build: Builds the `rich` renderable.
    :param fallback: Says where the run is in one line, if `build` fails.
    :param logger: Where the failure is logged, once.
    :param subject: What failed, such as `"live panel"`, for the message.
    :returns: The renderable. If it cannot be built, a line of text, and if not that, a bare title.
    """
    from rich.text import Text

    try:
        return build()
    except Exception as error:
        warn_once(logger, "render", "The %s cannot be drawn (%r).", subject, error)
        try:
            return Text(cut_note(fallback()))
        except Exception:
            return Text("BORES")


def is_interactive(console: Console) -> Boolean:
    """
    Tells whether a console updates in place.

    :param console: The console.
    :returns: Whether it is a terminal or a notebook. Where it is neither, a panel writes lines.
    """
    return bool(console.is_terminal) or bool(console.is_jupyter)


def write_line(*, console: Console, text: str, logger: logging.Logger, subject: str) -> None:
    """
    Writes a line to a console, for output that is no terminal. A failure is logged once.

    :param console: The console.
    :param text: The line. Its control characters are escaped, and it is not cut or wrapped.
    :param logger: Where a failure is logged, once.
    :param subject: What failed, such as `"live panel"`, for the message.
    """
    try:
        from rich.text import Text

        console.print(Text(escape_control_characters(text, keep_line_feeds=False)), soft_wrap=True)
    except Exception as error:
        warn_once(logger, "line", "The %s cannot write a line (%r).", subject, error)


def start_live(
    *,
    console: Console,
    get_renderable: typing.Callable[[], typing.Any],
    refresh_per_second: float,
    logger: logging.Logger,
    subject: str,
) -> Live | None:
    """
    Starts a `rich` live display that draws `get_renderable` from its own thread.

    :param console: The console to draw to.
    :param get_renderable: Builds what is drawn, at most `refresh_per_second` times a second.
    :param refresh_per_second: The most times a second it is drawn.
    :param logger: Where a failure is logged, once.
    :param subject: What failed, such as `"live panel"`, for the message.
    :returns: The display, or `None` if it cannot start (another display of the console is
        running, say), which is logged once.
    """
    live = None
    try:
        from rich.live import Live

        live = Live(
            console=console,
            get_renderable=get_renderable,
            refresh_per_second=refresh_per_second,
            transient=False,
        )
        live.start()
        return live
    except Exception as error:
        warn_once(
            logger,
            "start",
            "The %s cannot start its display (%r) and draws nothing.",
            subject,
            error,
        )
        if live is not None:
            stop_live(live=live, logger=logger, subject=subject)
        return None


def stop_live(*, live: Live, logger: logging.Logger, subject: str) -> None:
    """
    Stops a live display, which draws its last frame and gives the terminal back. A failure is
    logged once.

    :param live: The display.
    :param logger: Where a failure is logged, once.
    :param subject: What failed, such as `"live panel"`, for the message.
    """
    try:
        live.stop()
    except Exception as error:
        warn_once(logger, "stop", "The %s cannot stop (%r).", subject, error)
