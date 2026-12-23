"""
Ctrl-C and SIGTERM while an ensemble runs worker processes.

`InterruptWatch` turns them into an orderly end of the ensemble, and `hold_interrupts` keeps Ctrl-C
from a worker that is still starting.
"""

import contextlib
import signal
import sys
import threading
import types
import typing

__all__ = ["InterruptWatch", "hold_interrupts"]

TERMINATED_EXIT_CODE = 128 + int(signal.SIGTERM)
"""Exit code after a SIGTERM, as a shell reports it. It is a convention, so it is fixed on purpose."""


@contextlib.contextmanager
def hold_interrupts() -> typing.Iterator[None]:
    """
    Keeps Ctrl-C from a process started in the block, until the process says that it ignores it.

    On POSIX the new process inherits the blocked signal, and a press during the block reaches this
    one right after. On Windows it inherits that Ctrl-C is ignored, and such a press is lost (not
    tested).

    :returns: A context manager.
    """
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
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


class InterruptWatch:
    """
    Counts the times the user or the system asks this process to end, instead of ending at once.

    `guard` puts it in place. Python lets only the main thread do that, so elsewhere it does
    nothing. A SIGINT that is ignored stays so, and a SIGTERM handler of the caller's is kept.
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
        :raises KeyboardInterrupt: After a Ctrl-C.
        :raises SystemExit: After a SIGTERM.
        """
        earlier: dict[int, typing.Any] = {}
        if threading.current_thread() is threading.main_thread():
            if signal.getsignal(signal.SIGINT) not in (signal.SIG_IGN, None):
                earlier[signal.SIGINT] = signal.signal(signal.SIGINT, self._on_signal)
            # Windows has a SIGTERM that nothing but this process can send, so this is harmless
            if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
                earlier[signal.SIGTERM] = signal.signal(signal.SIGTERM, self._on_signal)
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
        :raises SystemExit: If it was a SIGTERM.
        """
        exception, self._exception = self._exception, None
        if exception is not None:
            raise exception

    def _on_signal(self, number: int, frame: types.FrameType | None) -> None:
        self.count += 1
        if self.count == 1:
            self._exception = (
                SystemExit(TERMINATED_EXIT_CODE)
                if number == signal.SIGTERM
                else KeyboardInterrupt()
            )
        self._wake()
