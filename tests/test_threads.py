"""Tests for `bores.threads`."""

import numba
import pytest

import bores.threads as threads
from bores.threads import (
    choose_thread_count,
    count_physical_cores,
    get_default_thread_count,
    get_physical_core_count,
    parse_cpu_list,
)


def siblings_of_four_cores(cpu: int) -> str:
    """The sibling list of a machine with four cores of two threads, CPU `n` and `n + 4` sharing."""
    return f"{cpu % 4},{cpu % 4 + 4}"


class TestParseCpuList:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("3", {3}),
            ("0,4", {0, 4}),
            ("0-1", {0, 1}),
            ("0-1,6\n", {0, 1, 6}),
        ],
    )
    def test_it_reads_numbers_and_ranges(self, text: str, expected: set[int]) -> None:
        assert parse_cpu_list(text) == expected

    def test_it_rejects_text_that_is_not_a_list(self) -> None:
        with pytest.raises(ValueError):
            parse_cpu_list("all")


class TestCountPhysicalCores:
    def test_siblings_count_once(self) -> None:
        count = count_physical_cores(cpus=range(8), read_siblings=siblings_of_four_cores)
        assert count == 4

    def test_only_the_cpus_the_process_may_use_count(self) -> None:
        count = count_physical_cores(cpus=[0, 4, 1], read_siblings=siblings_of_four_cores)
        assert count == 2

    def test_cpus_without_siblings_each_are_a_core(self) -> None:
        count = count_physical_cores(cpus=range(6), read_siblings=str)
        assert count == 6


class TestGetPhysicalCoreCount:
    @pytest.fixture(autouse=True)
    def fresh(self) -> None:
        get_physical_core_count.cache_clear()
        yield
        get_physical_core_count.cache_clear()

    @pytest.mark.parametrize(("logical", "expected"), [(8, 4), (3, 1), (1, 1)])
    def test_it_is_half_the_logical_cpus_where_the_topology_is_unknown(
        self, monkeypatch: pytest.MonkeyPatch, logical: int, expected: int
    ) -> None:
        def unknown(_: int) -> set[int]:
            raise OSError("no topology")

        monkeypatch.setattr(threads.os, "sched_getaffinity", unknown, raising=False)
        monkeypatch.setattr(threads.os, "cpu_count", lambda: logical)
        assert get_physical_core_count() == expected

    @pytest.mark.parametrize(
        ("platform", "reader"),
        [("darwin", "count_macos_physical_cores"), ("win32", "count_windows_physical_cores")],
    )
    def test_other_systems_ask_their_own_api(
        self, monkeypatch: pytest.MonkeyPatch, platform: str, reader: str
    ) -> None:
        monkeypatch.setattr(threads.sys, "platform", platform)
        monkeypatch.setattr(threads.os, "cpu_count", lambda: 16)
        monkeypatch.setattr(threads, reader, lambda: 6)
        assert get_physical_core_count() == 6

    def test_a_system_that_cannot_say_has_half_the_logical_cpus(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(threads.sys, "platform", "win32")
        monkeypatch.setattr(threads.os, "cpu_count", lambda: 16)
        monkeypatch.setattr(threads, "count_windows_physical_cores", lambda: None)
        assert get_physical_core_count() == 8

    def test_it_is_worked_out_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[int] = []

        def counting(*, cpus: object, read_siblings: object) -> int:
            calls.append(1)
            return 2

        monkeypatch.setattr(threads, "count_physical_cores", counting)
        assert get_physical_core_count() == get_physical_core_count()
        assert len(calls) == 1


class TestChooseThreadCount:
    @pytest.fixture(autouse=True)
    def machine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A pool of eight threads on four cores."""
        monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 8)
        monkeypatch.setattr(threads, "get_physical_core_count", lambda: 4)
        monkeypatch.delenv("NUMBA_NUM_THREADS", raising=False)

    def test_the_whole_pool_is_cut_to_the_physical_cores(self) -> None:
        assert choose_thread_count(current=8) == 4

    def test_the_default_is_never_more_than_the_pool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 2)
        assert get_default_thread_count() == 2
        assert choose_thread_count(current=2) == 2

    def test_a_count_set_with_numba_stays(self) -> None:
        assert choose_thread_count(current=6) == 6

    def test_a_count_set_in_the_environment_stays(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NUMBA_NUM_THREADS", "8")
        assert choose_thread_count(current=8) == 8
