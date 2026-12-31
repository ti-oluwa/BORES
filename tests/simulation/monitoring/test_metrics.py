"""Tests for `bores.simulation.monitoring.metrics`: user metrics recorded at every accepted step."""

import logging
import pickle
import sys
import threading
import types
import typing
from pathlib import Path

import attrs
import numpy as np
import psutil
import pytest

import bores.simulation.monitoring.metrics as metrics
from bores.errors import ValidationError
from bores.simulation.monitoring.displays import LogObserver
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import (
    DEFAULT_METRICS,
    Metric,
    MetricRecorder,
    count_bytes,
    maximum_cnv,
    maximum_mass_balance_error,
    metric,
    peak_rss,
    pressure_spread,
    process_rss,
    read_peak_rss,
    render_metrics,
    seconds_per_newton_iteration,
)
from bores.types import Number
from tests.solvers.factories import make_fresh_case


@metric(name="double_pressure", unit="psi")
def double_pressure(context) -> float:
    return 2.0 * context.report.average_pressure


def compute_plain(context) -> float:
    return 1.0


class Decorated:
    @metric(name="half_pressure")
    def half_pressure(context: typing.Any) -> float:  # type: ignore[misc]
        return 0.5 * context.report.average_pressure


def run_with_metrics(metrics: list[Metric], *observers) -> HistoryObserver:
    history = HistoryObserver()
    case, _, _ = make_fresh_case(name="three_phase")
    list(case.run(observers=[history, *observers], metrics=metrics))
    return history


@pytest.mark.integration
class TestDefaultMetrics:
    """The built-in metrics are read from the step report and are recorded at every step."""

    def test_each_is_a_column_that_agrees_with_the_step_report(self) -> None:
        history = run_with_metrics([*DEFAULT_METRICS])
        table = history.steps_table()
        reports = history.steps
        assert reports is not None
        np.testing.assert_allclose(
            table[pressure_spread.name],
            np.asarray([report.maximum_pressure - report.minimum_pressure for report in reports]),
        )
        np.testing.assert_allclose(
            table[maximum_cnv.name], np.asarray([max(r.cnv) for r in reports])
        )
        np.testing.assert_allclose(
            table[maximum_mass_balance_error.name],
            np.asarray([max(abs(v) for v in r.mass_balance) for r in reports]),
        )
        np.testing.assert_allclose(
            table[seconds_per_newton_iteration.name],
            np.asarray([r.wall_time / r.newton_iterations for r in reports]),
        )

    def test_a_step_without_newton_iterations_gives_no_cost_per_iteration(self) -> None:
        context: typing.Any = type("Context", (), {})()
        context.report = type("Report", (), {"newton_iterations": 0, "wall_time": 1.0})()
        assert seconds_per_newton_iteration(context) is None


class TestPickling:
    """A metric pickles, so it can be sent to another process."""

    @pytest.mark.parametrize("metric_", DEFAULT_METRICS, ids=lambda item: item.name)
    def test_a_built_in_metric_comes_back_equal(self, metric_: Metric) -> None:
        assert pickle.loads(pickle.dumps(metric_, protocol=5)) == metric_

    @pytest.mark.parametrize(
        "metric_",
        [
            double_pressure,
            Decorated.half_pressure,
            attrs.evolve(double_pressure, name="renamed", every=7, format="{:.1f}"),
            Metric(name="plain", compute=compute_plain, unit="bar", every=2),
        ],
        ids=["decorated", "decorated in a class", "changed after decorating", "plain function"],
    )
    def test_a_user_metric_of_a_module_comes_back_equal(self, metric_: Metric) -> None:
        assert pickle.loads(pickle.dumps(metric_, protocol=5)) == metric_

    def test_a_metric_whose_function_no_module_holds_is_refused(self) -> None:
        local = metric(name="local")(lambda context: 1.0)
        with pytest.raises((pickle.PicklingError, AttributeError), match="lambda"):
            pickle.dumps(local)


@pytest.mark.integration
class TestMetricsOfARun:
    def test_a_user_metric_is_a_column_of_the_steps_table(self) -> None:
        history = run_with_metrics([double_pressure])
        table = history.steps_table()
        np.testing.assert_allclose(
            table["double_pressure"], 2.0 * table["average_pressure"], rtol=1e-12
        )

    def test_a_metric_with_every_is_recorded_on_those_steps_only(self) -> None:
        third = Metric(name="third", compute=lambda context: 1.0, every=3)
        table = run_with_metrics([third]).steps_table()
        recorded = table["third"].notna()
        assert recorded.sum() >= 1
        assert list(table.loc[recorded, "step"] % 3) == [0] * int(recorded.sum())

    def test_a_metric_that_raises_does_not_stop_the_run(self, caplog) -> None:
        def broken(context) -> float:
            raise RuntimeError("no value")

        with caplog.at_level(logging.WARNING):
            history = run_with_metrics([Metric(name="broken", compute=broken), double_pressure])
        assert "Metric 'broken' failed" in caplog.text
        table = history.steps_table()
        assert history.summary is not None
        assert len(table) == history.summary.steps
        assert bool(table["broken"].isna().all()) or table["broken"].count() <= 3
        assert bool(table["double_pressure"].notna().all())

    def test_the_log_line_carries_name_value_and_unit(self, caplog) -> None:
        with caplog.at_level(logging.INFO):
            run_with_metrics([double_pressure], LogObserver())
        assert any("double_pressure=" in line and " psi" in line for line in caplog.messages)

    def test_the_memory_metrics_are_positive_and_the_peak_is_not_below_the_current(self) -> None:
        table = run_with_metrics([process_rss, peak_rss]).steps_table()
        if "process RSS" not in table:
            pytest.skip("memory cannot be read here")
        assert (table["process RSS"] > 0).all()
        assert (table["peak RSS"] >= table["process RSS"] * 0.99).all()

    def test_the_peak_comes_from_the_system_where_there_is_no_resource_module(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # As on Windows
        monkeypatch.setattr(metrics, "PROCESS_STATUS_FILE", "/nonexistent/status")
        monkeypatch.setitem(sys.modules, "resource", None)
        memory = types.SimpleNamespace(rss=1, peak_wset=3 * 2**20)
        monkeypatch.setattr(
            psutil, "Process", lambda: types.SimpleNamespace(memory_info=lambda: memory)
        )
        assert read_peak_rss() == 3.0
        del memory.peak_wset
        assert read_peak_rss() is None

    def test_the_peak_is_the_one_the_status_file_gives_before_the_inherited_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # `ru_maxrss` survives the start of a worker from a large parent, `VmHWM` does not
        status = tmp_path / "status"
        status.write_text("Name:\tpython\nVmPeak:\t 9999 kB\nVmHWM:\t   13312 kB\nVmRSS:\t 1 kB\n")
        monkeypatch.setattr(metrics, "PROCESS_STATUS_FILE", str(status))
        assert read_peak_rss() == 13.0

    def test_the_memory_is_read_without_psutil_by_the_system_of_the_process(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expected = psutil.Process().memory_info().rss / 2**20
        monkeypatch.setitem(sys.modules, "psutil", None)
        assert metrics.read_process_rss() == pytest.approx(expected, rel=0.3)

    @pytest.mark.skipif(sys.platform != "linux", reason="needs a system with `ps`")
    def test_ps_and_the_proc_file_agree_on_the_resident_memory(self) -> None:
        assert metrics.read_ps_rss() == pytest.approx(metrics.read_linux_rss(), rel=0.3)

    def test_the_run_info_has_the_bytes_of_the_solver_workspace(self) -> None:
        history = run_with_metrics([])
        assert history.info is not None and history.info.workspace_bytes > 0


class TestMetricRecorder:
    def test_a_metric_that_fails_three_times_in_a_row_is_dropped(self, caplog) -> None:
        calls = []

        def broken(context) -> float:
            calls.append(1)
            raise RuntimeError("no")

        recorder = MetricRecorder(
            [Metric(name="broken", compute=broken)], maximum_consecutive_failures=3
        )
        context = type("C", (), {"report": type("R", (), {"step": 1})()})()
        with caplog.at_level(logging.WARNING):
            results = [recorder.evaluate(context) for _ in range(5)]  # type: ignore[arg-type]
        assert len(caplog.records) == 1
        assert len(calls) == 3
        assert np.isnan(results[0]["broken"]) and results[4] == {}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(np.float32(0.5), 0.5), (np.array(2.0), 2.0), (np.int64(3), 3), (4, 4), (True, 1)],
    )
    def test_a_value_is_a_plain_number_that_can_be_sent_and_written(
        self, value: typing.Any, expected: Number
    ) -> None:
        recorder = MetricRecorder([Metric(name="one", compute=lambda context: value)])
        context = type("C", (), {"report": type("R", (), {"step": 1})()})()
        found = recorder.evaluate(context)["one"]  # type: ignore[arg-type]
        assert (found, type(found)) == (expected, type(expected))

    def test_what_is_no_number_is_a_failure_of_the_metric(self, caplog) -> None:
        recorder = MetricRecorder([Metric(name="one", compute=lambda context: threading.Lock())])  # type: ignore[arg-type,return-value]
        context = type("C", (), {"report": type("R", (), {"step": 1})()})()
        with caplog.at_level(logging.WARNING):
            assert np.isnan(recorder.evaluate(context)["one"])  # type: ignore[arg-type]
        assert "Metric 'one' failed" in caplog.text

    def test_repeated_names_are_refused(self) -> None:
        one = Metric(name="same", compute=lambda context: 1.0)
        with pytest.raises(ValidationError, match="same"):
            MetricRecorder([one, one])

    def test_a_value_is_rendered_with_its_format_and_unit(self) -> None:
        one = Metric(name="mem", compute=lambda context: 1.0, unit="MiB", format="{:,.0f}")
        assert render_metrics([one], {"mem": 12345.6}) == "mem=12,346 MiB"


class TestCountBytes:
    def test_it_sums_arrays_once_through_containers_and_views(self) -> None:
        @attrs.define
        class Holder:
            first: np.ndarray
            others: tuple

        base = np.zeros(10)
        holder = Holder(first=base, others=(np.zeros(5, dtype=np.float32), base[:4], {"k": base}))
        assert count_bytes(holder) == 80 + 20
