"""
Ctrl-C and SIGTERM handling while an ensemble runs worker processes.

`InterruptWatch` turns them into an orderly end of the ensemble, and `hold_interrupts` keeps Ctrl-C
from a worker that is still starting.

Windows has no SIGTERM from outside. What a console or another process can send there, besides
Ctrl-C, is Ctrl-Break, which Python knows as SIGBREAK and which is treated as SIGTERM is elsewhere.
Closing the console window cannot be put off: Windows ends every process in it.
"""

import contextlib
import ctypes
import signal
import sys
import threading
import types
import typing

from bores.types import Number

__all__ = ["InterruptWatch", "hold_interrupts", "limit_wait"]

SIGNAL_EXIT_BASE = 128
"""What a shell adds to the number of a signal to report a process it ended. It is a convention, so
it is fixed on purpose."""

SIGNAL_CHECK_INTERVAL = 0.5
"""Seconds a wait lasts at most on Windows, see `limit_wait`. It only decides how soon a Ctrl-Break is
noticed, so it is not a setting."""


def limit_wait(*, timeout: Number | None, platform: str = sys.platform) -> float | None:
    """
    Cuts a wait short enough for Python to run its signal handlers in time.

    On POSIX a signal interrupts a wait. On Windows only a Ctrl-C from the console does. A Ctrl-Break,
    and the interrupt of a notebook, are only noted, and their handler runs when the wait is over,
    which without a limit is when a worker next has something to say.

    :param timeout: Seconds to wait at most, `None` for no limit.
    :param platform: `sys.platform` of the machine.
    :returns: The seconds to wait.
    """
    if platform != "win32":
        return None if timeout is None else float(timeout)
    return SIGNAL_CHECK_INTERVAL if timeout is None else min(float(timeout), SIGNAL_CHECK_INTERVAL)


@contextlib.contextmanager
def hold_interrupts(*, platform: str = sys.platform) -> typing.Iterator[None]:
    """
    Keeps Ctrl-C from a process started in the block, until the process says that it ignores it.

    On POSIX the new process inherits the blocked signal, and a press during the block reaches this
    one right after. On Windows it inherits that Ctrl-C is ignored, for good, and such a press is
    lost. There, a process that was started with Ctrl-C ignored hears it again afterwards, since
    Windows does not say whether it was. Nothing holds off a Ctrl-Break.

    :param platform: `sys.platform` of the machine.
    :returns: A context manager.
    """
    if platform == "win32":
        kernel = typing.cast(typing.Any, ctypes).windll.kernel32
        kernel.SetConsoleCtrlHandler(None, True)
        try:
            yield
        finally:
            kernel.SetConsoleCtrlHandler(None, False)
        return

    # The first start of a process also starts this helper, which unblocks the signal again
    from multiprocessing import resource_tracker

    resource_tracker.ensure_running()
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


INSISTING_COUNT = 3
"""The signal that raises where it comes. The first ends the ensemble in order and the second does not
wait for its members, so whoever sends another one faces something that hangs. It is what a user
learns by heart, so it is fixed on purpose."""


class InterruptWatch:
    """
    Counts the times the user or the system asks this process to end, instead of ending at once. The
    third time it does end at once, for code that hangs and never gets to look at the count.

    `guard` puts it in place. Python lets only the main thread do that, so elsewhere it does
    nothing. A SIGINT that is ignored stays so, and a SIGTERM or SIGBREAK handler of the caller's is
    kept.
    """

    def __init__(self, *, wake: typing.Callable[[], None]) -> None:
        """
        :param wake: Called at every signal, to end a wait.
        """
        self.count = 0
        """Signals so far."""
        self._wake = wake
        self._exception: BaseException | None = None

    @contextlib.contextmanager
    def guard(self) -> typing.Iterator[None]:
        """
        Counts signals while the block runs, then puts the earlier handlers back. If one came and
        nobody has been told, it raises at the end.

        :returns: A context manager.
        :raises KeyboardInterrupt: After a Ctrl-C, and in the middle of the block at the third.
        :raises SystemExit: After a SIGTERM or SIGBREAK, likewise.
        """
        earlier: dict[int, typing.Any] = {}
        if threading.current_thread() is threading.main_thread():
            if signal.getsignal(signal.SIGINT) not in (signal.SIG_IGN, None):
                earlier[signal.SIGINT] = signal.signal(signal.SIGINT, self._on_signal)
            # Windows has a SIGTERM that nothing but this process can send, so this is harmless.
            # Only Windows has a SIGBREAK
            for number in (signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
                if number is not None and signal.getsignal(number) is signal.SIG_DFL:
                    earlier[number] = signal.signal(number, self._on_signal)
        try:
            yield
        finally:
            for number, handler in earlier.items():
                signal.signal(number, handler)
        self.raise_pending()

    def raise_pending(self) -> None:
        """
        Raises for the first signal, once.

        :raises KeyboardInterrupt: If it was a Ctrl-C.
        :raises SystemExit: If it was a SIGTERM or SIGBREAK.
        """
        exception, self._exception = self._exception, None
        if exception is not None:
            raise exception

    def _on_signal(self, number: int, frame: types.FrameType | None) -> None:
        self.count += 1
        exception = (
            KeyboardInterrupt()
            if number == signal.SIGINT
            else SystemExit(SIGNAL_EXIT_BASE + int(number))
        )
        if self.count >= INSISTING_COUNT:
            self._exception = None
            raise exception
        if self.count == 1:
            self._exception = exception
        self._wake()
