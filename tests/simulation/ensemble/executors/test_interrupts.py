"""Tests for `bores.simulation.ensemble.executors.interrupts`."""

import os
import signal

import pytest

from bores.simulation.ensemble.executors.interrupts import InterruptWatch, hold_interrupts
from bores.types import Integer
from tests.simulation.ensemble.executors.factories import posix_only


@posix_only
class TestInterruptWatch:
    """While it guards, a signal is noted and raises only where that is safe."""

    @pytest.mark.parametrize(
        ("number", "exception"),
        [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)],
    )
    def test_it_raises_at_the_end_and_puts_the_handler_back(
        self, number: signal.Signals, exception: type[BaseException]
    ) -> None:
        woken: list[Integer] = []
        watch = InterruptWatch(wake=lambda: woken.append(1))
        earlier = signal.getsignal(number)
        reached = False
        with pytest.raises(exception), watch.guard():
            signal.raise_signal(number)
            signal.raise_signal(number)
            reached = True
        assert reached
        assert (watch.count, len(woken)) == (2, 2)
        assert signal.getsignal(number) is earlier
        with watch.guard():
            pass

    def test_an_ignored_signal_and_a_handler_of_the_caller_are_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        heard: list[int] = []
        before = (
            signal.signal(signal.SIGINT, signal.SIG_IGN),
            signal.signal(signal.SIGTERM, lambda number, frame: heard.append(number)),
        )
        try:
            watch = InterruptWatch(wake=lambda: None)
            with watch.guard():
                signal.raise_signal(signal.SIGINT)
                signal.raise_signal(signal.SIGTERM)
        finally:
            signal.signal(signal.SIGINT, before[0])
            signal.signal(signal.SIGTERM, before[1])
        assert watch.count == 0
        assert heard == [signal.SIGTERM]


@posix_only
class TestHoldInterrupts:
    def test_a_press_in_the_block_comes_after_it(self) -> None:
        reached = False
        with pytest.raises(KeyboardInterrupt), hold_interrupts():
            os.kill(os.getpid(), signal.SIGINT)
            reached = True
        assert reached
        assert signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, ())
