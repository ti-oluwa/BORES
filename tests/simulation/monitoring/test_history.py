"""Tests for `bores.simulation.monitoring.history`."""

import numpy as np
import pytest

from bores.simulation.monitoring.history import HistoryObserver
from tests.simulation.monitoring.factories import run_with
from tests.solvers.factories import make_fresh_case


@pytest.mark.integration
class TestHistoryObserver:
    def test_the_history_matches_what_the_run_did(self) -> None:
        history = HistoryObserver()
        _, summary = run_with(history)
        assert len(history.steps) == summary.steps
        assert len(history.rejections) == summary.rejections
        assert history.summary is summary
        assert sum(step.newton_iterations for step in history.steps) == summary.newton_iterations
        times = [step.time for step in history.steps]
        assert times == sorted(times)
        assert history.info is not None and history.info.components == ("oil", "water", "gas")

    def test_times_are_in_days_whatever_the_unit_the_timer_counts_in(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        generator = case.run(observers=[history])
        for _ in generator:
            pass
        timer = case.runspec.timer
        assert timer is not None
        # SPE1 is a FIELD deck, whose timer counts in days
        assert history.info is not None
        assert history.info.simulation_time == pytest.approx(timer.simulation_time)
        assert history.steps[-1].time == pytest.approx(timer.simulation_time)
        assert sum(step.step_size for step in history.steps) == pytest.approx(
            timer.simulation_time
        )

    def test_the_summary_the_schedule_recorded_comes_with_the_run(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        history = HistoryObserver()
        generator = case.run(observers=[history])
        for _ in generator:
            pass
        assert history.summary is not None
        assert history.summary.report is case.summary
        table = history.summary_table(keys=["FOPR", "WBHP:PROD"])
        assert {"FOPR", "WBHP:PROD"} <= set(table.columns)
        assert len(table) > 0
        # SPE1 holds its producer at 20000 STB/day, which the last step's well report agrees with
        last = history.steps[-1].wells
        producer = next(well for well in last if well.name == "PROD")
        assert producer.oil_rate == pytest.approx(table["FOPR"].iloc[-1], rel=1e-3)
        assert producer.cumulative_oil > 0.0

    def test_the_summary_is_not_ready_before_the_run_ends(self) -> None:
        with pytest.raises(ValueError, match="not ended"):
            HistoryObserver().summary_table()

    def test_the_reports_are_physical_and_the_tables_hold_them(self) -> None:
        history = HistoryObserver()
        run_with(history)
        table = history.steps_table()
        assert len(table) == len(history.steps)
        assert (table["minimum_pressure"] <= table["average_pressure"]).all()
        assert (table["average_pressure"] <= table["maximum_pressure"]).all()
        assert np.isfinite(table[["cnv_oil", "cnv_water", "cnv_gas"]].to_numpy()).all()
        assert (table["wall_time"] > 0).all()
        assert "steps to day" in history.describe()
