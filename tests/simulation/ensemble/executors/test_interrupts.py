"""Tests for `bores.simulation.ensemble.executors.interrupts`."""

import ctypes
import os
import signal
import types

import pytest

from bores.simulation.ensemble.executors.interrupts import (
    SIGNAL_CHECK_INTERVAL,
    InterruptWatch,
    hold_interrupts,
    limit_wait,
)
from bores.types import Integer, Number
from tests.simulation.ensemble.executors.factories import posix_only


class TestLimitWait:
    """Windows notes a Ctrl-Break during a wait and acts on it afterwards, so no wait is long."""

    @pytest.mark.parametrize(
        ("platform", "timeout", "expected"),
        [
            ("linux", None, None),
            ("darwin", 100, 100.0),
            ("win32", None, SIGNAL_CHECK_INTERVAL),
            ("win32", 100, SIGNAL_CHECK_INTERVAL),
            ("win32", 0, 0.0),
        ],
    )
    def test_only_windows_waits_in_short_turns(
        self, platform: str, timeout: Number | None, expected: Number | None
    ) -> None:
        assert limit_wait(timeout=timeout, platform=platform) == expected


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

    def test_the_third_signal_raises_at_once_out_of_whatever_hangs(self) -> None:
        watch = InterruptWatch(wake=lambda: None)
        reached = 0
        with pytest.raises(KeyboardInterrupt), watch.guard():
            for _ in range(5):
                signal.raise_signal(signal.SIGINT)
                reached += 1
        assert reached == 2
        # It has been told of, so it does not raise again
        with watch.guard():
            pass

    def test_ctrl_break_ends_the_ensemble_as_sigterm_does(
        self, ctrl_break: signal.Signals
    ) -> None:
        watch = InterruptWatch(wake=lambda: None)
        with pytest.raises(SystemExit) as raised, watch.guard():
            signal.raise_signal(ctrl_break)
        assert raised.value.code == 128 + ctrl_break
        assert signal.getsignal(ctrl_break) is signal.SIG_DFL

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


class TestHoldInterruptsOnWindows:
    def test_a_process_started_in_the_block_inherits_that_ctrl_c_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[object, bool]] = []
        kernel = types.SimpleNamespace(
            SetConsoleCtrlHandler=lambda handler, ignore: calls.append((handler, ignore))
        )
        monkeypatch.setattr(
            ctypes, "windll", types.SimpleNamespace(kernel32=kernel), raising=False
        )
        with pytest.raises(OSError, match="no process"), hold_interrupts(platform="win32"):
            assert calls == [(None, True)]
            raise OSError("no process")
        assert calls == [(None, True), (None, False)]


@posix_only
class TestHoldInterrupts:
    def test_a_press_in_the_block_comes_after_it(self) -> None:
        reached = False
        with pytest.raises(KeyboardInterrupt), hold_interrupts():
            os.kill(os.getpid(), signal.SIGINT)
            reached = True
        assert reached
        assert signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, ())
