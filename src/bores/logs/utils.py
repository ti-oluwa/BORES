"""Helpers for call sites: a warning once per run, a timed block, a readable duration."""

import contextvars
import logging
import re
import time as clock
import typing

from bores.types import Boolean, Number

_warned: contextvars.ContextVar[set[tuple[str, str]] | None] = contextvars.ContextVar(
    "bores_warned", default=None
)
"""The keys `warn_once` has seen in this context, `None` until the context first warns."""


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")
"""Characters that move the cursor, start an escape sequence or end a line: C0 except the line feed
and the tab, DEL, C1 and the Unicode line and paragraph separators."""

_CONTROL_CHARACTERS_AND_LINE_FEEDS = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029]")
"""`_CONTROL_CHARACTERS` and the line feed."""


def escape_control_characters(text: str, *, keep_line_feeds: Boolean = True) -> str:
    """
    Writes the characters of a text that a terminal or a log reader acts on as `\\xNN` or
    `\\uNNNN`. Text that comes from a file (a well's name, a deck's title, an error message) can
    hold a carriage return that hides what came before it, an escape sequence that changes the
    terminal, or a line break that starts a line the program never wrote.

    :param text: The text.
    :param keep_line_feeds: Whether to leave the line feed as it is, as in a message of several
        lines. A field is one line, so it escapes them.
    :returns: The text, which is `text` itself if it has none of them.
    """
    pattern = _CONTROL_CHARACTERS if keep_line_feeds else _CONTROL_CHARACTERS_AND_LINE_FEEDS

    def escape(match: re.Match[str]) -> str:
        code = ord(match.group())
        return f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}"

    return pattern.sub(escape, text)


def format_duration(seconds: Number) -> str:  # TODO: Move to the top-level utils.py module
    """
    Writes a duration in the unit that suits its size: `850 µs`, `312 ms`, `4.25 s`, `2m 03s`,
    `1h 02m 03s` or `2d 03h 04m`.

    Milliseconds keep three significant digits, seconds two decimals, and from a minute up the
    parts are whole units, so the text never claims more precision than a wall clock has.

    :param seconds: The duration in seconds. Negative or NaN reads as zero.
    :returns: The text.
    """
    seconds = float(seconds)
    if not seconds > 0.0:
        return "0 µs"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1.0:
        milliseconds = seconds * 1e3
        if round(milliseconds, 0) >= 1000.0:
            return "1.00 s"
        digits = 0 if milliseconds >= 100.0 else 1 if milliseconds >= 10.0 else 2
        return f"{milliseconds:.{digits}f} ms"
    if round(seconds, 2) < 60.0:
        return f"{seconds:.2f} s"

    total = round(seconds)
    days, remainder = divmod(total, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, whole_seconds = divmod(remainder, 60)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours:
        return f"{hours}h {minutes:02d}m {whole_seconds:02d}s"
    return f"{minutes}m {whole_seconds:02d}s"


def warn_once(logger: logging.Logger, key: str, message: str, *args: typing.Any) -> bool:
    """
    Logs a warning the first time `key` is seen for this logger, and nothing after.

    For a condition that holds for a whole run (a fallback, a clamp) and would otherwise repeat
    every step. The keys belong to the current context, which a run enters for each step it
    computes, so a run warns again on its own and runs that interleave do not reset each other.

    :param logger: The logger.
    :param key: What identifies the condition.
    :param message: The message, with `%` placeholders for `args`.
    :param args: Values for the placeholders.
    :returns: Whether it was logged.
    """
    warned = _warned.get()
    if warned is None:
        warned = set()
        _warned.set(warned)
    token = (logger.name, key)
    if token in warned:
        return False

    warned.add(token)
    logger.warning(message, *args, stacklevel=2)
    return True


def reset_warn_once() -> None:
    """Forgets every `warn_once` key of the current context, so each warns again."""
    _warned.set(set())


def new_warn_once_scope() -> set[tuple[str, str]]:
    """
    Makes an empty set of `warn_once` keys that a run keeps for its whole life.

    :returns: The keys, to give `enter_warn_once_scope` each time the run computes.
    """
    return set()


def enter_warn_once_scope(
    keys: set[tuple[str, str]],
) -> contextvars.Token[set[tuple[str, str]] | None]:
    """
    Makes `keys` the `warn_once` keys of the current context, until `leave_warn_once_scope`.

    :param keys: What `new_warn_once_scope` gave.
    :returns: The token for `leave_warn_once_scope`.
    """
    return _warned.set(keys)


def leave_warn_once_scope(token: contextvars.Token[set[tuple[str, str]] | None]) -> None:
    """
    Puts the `warn_once` keys back as they were before the `enter_warn_once_scope` that gave
    `token`.

    :param token: The token. If it belongs to another context (a generator closed elsewhere) the
        keys of the current context are dropped instead.
    """
    try:
        _warned.reset(token)
    except ValueError:
        _warned.set(None)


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
        elapsed = clock.perf_counter() - self.start
        self.logger.log(
            self.level, "%s took %s", self.label, format_duration(elapsed), stacklevel=2
        )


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
    :param label: What the block does, for the line `"<label> took 123 ms"`.
    :param level: The level to log at.
    :returns: The block to enter with `with`.
    """
    if logger.isEnabledFor(level):
        return _Timer(logger, label, level)
    return _NO_TIMER
