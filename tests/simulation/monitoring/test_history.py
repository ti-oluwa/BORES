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
        wells = history.wells_table()
        producer = wells[(wells["name"] == "PROD") & (wells["step"] == wells["step"].max())].iloc[
            0
        ]
        assert producer["oil_rate"] == pytest.approx(table["FOPR"].iloc[-1], rel=1e-3)
        assert producer["cumulative_oil"] > 0.0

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


def make_step(*, step: int, worst_cell: int | None, wells: tuple = (), **metrics: float):
    from bores.simulation.monitoring.reports import StepReport

    return StepReport(
        step=step,
        time=float(step) * 2.0,
        step_size=2.0,
        cuts=step % 2,
        newton_iterations=3 + step,
        switches=0,
        maximum_pressure_change=1.5,
        maximum_saturation_change=0.01,
        cnv=(1e-4 * step, 2e-4 * step),
        mass_balance=(1e-6 * step, 2e-6 * step),
        worst_cell=worst_cell,
        average_pressure=3000.0,
        minimum_pressure=2900.0,
        maximum_pressure=3100.0,
        wall_time=0.5,
        wells=wells,
        metrics=metrics,
    )


def make_history(*, steps=(), rejections=()) -> HistoryObserver:
    from bores.simulation.monitoring.metrics import Metric
    from bores.simulation.monitoring.reports import RunInfo

    history = HistoryObserver()
    history.on_run_start(
        RunInfo(
            simulation_time=10.0,
            n_cells=4,
            n_active_cells=4,
            components=("oil", "water"),
            precision="float64",
            metrics=(Metric(name="load", compute=lambda context: 1.0),),
        )
    )
    for report in steps:
        history.on_step_accepted(report)
    for report in rejections:
        history.on_step_rejected(report)
    return history


class TestStepsTableColumns:
    """The columns of the steps table are the same whatever the run did."""

    def test_every_value_of_a_step_is_in_its_row(self) -> None:
        history = make_history(
            steps=[make_step(step=1, worst_cell=7, load=5.0), make_step(step=2, worst_cell=None)]
        )
        table = history.steps_table()
        assert list(table.columns) == [
            "step",
            "time",
            "step_size",
            "cuts",
            "newton_iterations",
            "switches",
            "maximum_pressure_change",
            "maximum_saturation_change",
            "average_pressure",
            "minimum_pressure",
            "maximum_pressure",
            "wall_time",
            "worst_cell",
            "cnv_oil",
            "mass_balance_oil",
            "cnv_water",
            "mass_balance_water",
            "load",
        ]
        assert table["step"].tolist() == [1, 2]
        assert table["time"].tolist() == [2.0, 4.0]
        assert table["newton_iterations"].tolist() == [4, 5]
        assert table["cnv_water"].tolist() == pytest.approx([2e-4, 4e-4])
        assert table["mass_balance_oil"].tolist() == pytest.approx([1e-6, 2e-6])
        assert table["load"].iloc[0] == 5.0 and np.isnan(table["load"].iloc[1])

    def test_a_step_without_a_worst_cell_does_not_turn_the_integers_into_floats(self) -> None:
        table = make_history(
            steps=[make_step(step=1, worst_cell=7), make_step(step=2, worst_cell=None)]
        ).steps_table()
        assert str(table["worst_cell"].dtype) == "Int64"
        assert table["worst_cell"].tolist()[0] == 7 and table["worst_cell"].isna().tolist() == [
            False,
            True,
        ]
        assert str(table["step"].dtype) == "int64"

    def test_a_run_with_no_step_has_the_columns_and_their_types(self) -> None:
        full = make_history(steps=[make_step(step=1, worst_cell=7)]).steps_table()
        empty = make_history().steps_table()
        assert len(empty) == 0
        assert list(empty.columns) == [*full.columns[:-1], "load"] and empty.dtypes.drop(
            "worst_cell"
        ).equals(full.dtypes.drop("worst_cell"))


class TestRejectionsTableColumns:
    """The table of cut steps has one column for each component's error, not a tuple."""

    def test_the_error_is_split_by_component(self) -> None:
        from bores.simulation.monitoring.reports import RejectionReport

        cut = RejectionReport(
            step=3,
            time=4.0,
            step_size=2.0,
            next_step_size=1.0,
            reason="MAX_ITERATIONS",
            newton_iterations=12,
            cnv=(0.5, 0.25),
            worst_cell=None,
        )
        table = make_history(rejections=[cut]).rejections_table()
        assert list(table.columns) == [
            "step",
            "time",
            "step_size",
            "next_step_size",
            "reason",
            "newton_iterations",
            "worst_cell",
            "cnv_oil",
            "cnv_water",
        ]
        row = table.iloc[0]
        assert (row["step"], row["reason"], row["cnv_water"]) == (3, "MAX_ITERATIONS", 0.25)
        assert table["worst_cell"].isna().tolist() == [True]

    def test_a_run_without_a_cut_has_the_columns(self) -> None:
        table = make_history().rejections_table()
        assert len(table) == 0 and "cnv_oil" in table.columns and "reason" in table.columns


class TestWellsTableColumns:
    """The wells table has a row for each well at each step, and its columns without any."""

    def test_the_wells_of_a_step_follow_each_other_in_the_order_of_the_report(self) -> None:
        from bores.simulation.monitoring.reports import WellReport

        def well(name: str, rate: float, *, is_injector: bool = False) -> WellReport:
            return WellReport(
                name=name,
                bottom_hole_pressure=2000.0,
                oil_rate=rate,
                water_rate=1.0,
                gas_rate=2.0,
                cumulative_oil=rate * 2.0,
                cumulative_water=3.0,
                cumulative_gas=4.0,
                is_injector=is_injector,
            )

        history = make_history(
            steps=[
                make_step(
                    step=1, worst_cell=1, wells=(well("P", 10.0), well("I", 0.0, is_injector=True))
                ),
                make_step(
                    step=2, worst_cell=1, wells=(well("P", 20.0), well("I", 0.0, is_injector=True))
                ),
            ]
        )
        table = history.wells_table()
        assert table["step"].tolist() == [1, 1, 2, 2]
        assert table["name"].tolist() == ["P", "I", "P", "I"]
        assert table["oil_rate"].tolist() == [10.0, 0.0, 20.0, 0.0]
        assert table["cumulative_oil"].tolist() == [20.0, 0.0, 40.0, 0.0]
        assert table["is_injector"].tolist() == [False, True, False, True]
        assert table["time"].tolist() == [2.0, 2.0, 4.0, 4.0]

    def test_a_run_without_wells_has_the_columns(self) -> None:
        table = make_history(steps=[make_step(step=1, worst_cell=1)]).wells_table()
        assert len(table) == 0
        assert list(table.columns) == [
            "step",
            "time",
            "name",
            "bottom_hole_pressure",
            "oil_rate",
            "water_rate",
            "gas_rate",
            "cumulative_oil",
            "cumulative_water",
            "cumulative_gas",
            "is_injector",
        ]


class TestWellsKeptAsColumns:
    """The wells of every step are numbers in arrays, not an object for each well and step."""

    def test_a_long_run_of_many_wells_costs_a_fraction_of_the_reports(self) -> None:
        import tracemalloc

        from bores.simulation.monitoring.reports import WellReport

        names = [f"W{index}" for index in range(100)]
        wells = tuple(
            WellReport(
                name=name,
                bottom_hole_pressure=2000.0 + index,
                oil_rate=1.5 * index,
                water_rate=2.0,
                gas_rate=3.0,
                cumulative_oil=4.0 * index,
                cumulative_water=5.0,
                cumulative_gas=6.0,
            )
            for index, name in enumerate(names)
        )
        history = make_history()
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        for step in range(1, 301):
            history.on_step_accepted(make_step(step=step, worst_cell=1, wells=wells))
        kept = tracemalloc.get_traced_memory()[0] - before
        tracemalloc.stop()
        per_well_and_step = kept / (300 * len(names))
        # A frozen report of eight fields held by a tuple costs about 250 bytes
        assert per_well_and_step < 120
        assert len(history.wells_table()) == 300 * len(names)
        # The reports still hand out their wells, rebuilt from the columns
        assert history.steps[7].wells == wells
        assert history.steps[-1].wells[3].name == "W3"
