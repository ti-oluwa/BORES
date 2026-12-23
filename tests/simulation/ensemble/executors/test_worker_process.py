"""Tests for `bores.simulation.ensemble.executors.worker_process`."""

import signal

import pytest

from bores.simulation.ensemble.base import LOW_MEMORY
from bores.simulation.ensemble.executors.worker_process import classify_exit, exceeds_baseline
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.scheduler import FailureKind
from bores.types import Integer
from tests.simulation.ensemble.executors.factories import PLENTY


class TestClassifyExit:
    """A death that a lack of memory can cause counts as one only when there was little."""

    @pytest.mark.parametrize("exit_code", [-9, -6, -11])
    @pytest.mark.parametrize(
        ("memory", "kind"),
        [
            (100 * MEBIBYTE, FailureKind.OUT_OF_MEMORY),
            (-5, FailureKind.OUT_OF_MEMORY),
            (PLENTY, FailureKind.CRASHED),
        ],
    )
    def test_a_kill_an_abort_and_a_segfault_depend_on_the_memory(
        self, exit_code: Integer, memory: Integer, kind: FailureKind
    ) -> None:
        found, message = classify_exit(
            exit_code=exit_code, memory_available=memory, platform="linux"
        )
        assert found is kind
        assert signal.Signals(-exit_code).name in message

    @pytest.mark.parametrize("exit_code", [0, 3, -15, -120, None])
    def test_other_exits_are_crashes_whatever_the_memory(self, exit_code: Integer | None) -> None:
        kind, message = classify_exit(exit_code=exit_code, memory_available=0, platform="linux")
        assert kind is FailureKind.CRASHED
        assert str(exit_code) in message

    @pytest.mark.parametrize(
        ("exit_code", "memory", "kind"),
        [
            (0xC0000017, PLENTY, FailureKind.OUT_OF_MEMORY),
            (0xC0000005, 0, FailureKind.OUT_OF_MEMORY),
            (0xC0000005, PLENTY, FailureKind.CRASHED),
            (1, 0, FailureKind.CRASHED),
        ],
    )
    def test_windows_has_codes_of_its_own(
        self, exit_code: Integer, memory: Integer, kind: FailureKind
    ) -> None:
        found, _ = classify_exit(exit_code=exit_code, memory_available=memory, platform="win32")
        assert found is kind


class TestLowMemory:
    @pytest.mark.parametrize(
        ("low_memory", "kind"),
        [(1000, FailureKind.OUT_OF_MEMORY), (10, FailureKind.CRASHED)],
    )
    def test_the_level_decides_when_a_kill_is_put_down_to_memory(
        self, low_memory: Integer, kind: FailureKind
    ) -> None:
        found, _ = classify_exit(
            exit_code=-9, memory_available=100, platform="linux", low_memory=low_memory
        )
        assert found is kind

    def test_it_defaults_to_the_constant(self) -> None:
        below, above = LOW_MEMORY - 1, LOW_MEMORY
        assert classify_exit(exit_code=-9, memory_available=below, platform="linux")[0] is (
            FailureKind.OUT_OF_MEMORY
        )
        assert classify_exit(exit_code=-9, memory_available=above, platform="linux")[0] is (
            FailureKind.CRASHED
        )


class TestExceedsBaseline:
    @pytest.mark.parametrize(
        ("growth_limit", "expected"), [(2.0, False), (1.1, True)], ids=["loose", "tight"]
    )
    def test_the_limit_is_a_setting(self, growth_limit: float, expected: bool) -> None:
        found = exceeds_baseline(memory=150, baseline=100, growth_limit=growth_limit)
        assert found is expected

    @pytest.mark.parametrize(
        ("memory", "baseline", "expected"),
        [(900, None, False), (125, 100, False), (126, 100, True), (50, 100, False)],
    )
    def test_a_quarter_above_the_level_after_the_first_member_is_too_much(
        self, memory: Integer, baseline: Integer | None, expected: bool
    ) -> None:
        assert exceeds_baseline(memory=memory, baseline=baseline) is expected
