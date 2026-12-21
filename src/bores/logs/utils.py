"""Helpers for call sites: a warning once per run, a timed block."""

import logging
import time as clock
import typing

_warned: set[tuple[str, str]] = set()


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
        self.logger.log(self.level, "%s took %.3f s", self.label, elapsed, stacklevel=2)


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
    :param label: What the block does, for the line `"<label> took 0.123 s"`.
    :param level: The level to log at.
    :returns: The block to enter with `with`.
    """
    if logger.isEnabledFor(level):
        return _Timer(logger, label, level)
    return _NO_TIMER
