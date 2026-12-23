"""Helpers for call sites: a warning once per run, a timed block, a readable duration."""

import logging
import time as clock
import typing

from bores.types import Number

_warned: set[tuple[str, str]] = set()


def format_duration(seconds: Number) -> str:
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
    every step. A run forgets the keys when it starts, so each run warns again.

    :param logger: The logger.
    :param key: What identifies the condition.
    :param message: The message, with `%` placeholders for `args`.
    :param args: Values for the placeholders.
    :returns: Whether it was logged.
    """
    token = (logger.name, key)
    if token in _warned:
        return False

    _warned.add(token)
    logger.warning(message, *args, stacklevel=2)
    return True


def reset_warn_once() -> None:
    """Forgets every `warn_once` key, so each warns again. A run calls it when it starts."""
    _warned.clear()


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
