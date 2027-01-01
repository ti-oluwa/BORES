"""The report by report step: headings, cut lines, well events and the tables of the wells."""

import datetime

import attrs

from bores.outputs.reports.periods import ReportStepTable
from bores.simulation.monitoring.reports import (
    RejectionReport,
    RunInfo,
    StepReport,
    WellReport,
)


def make_step(*, step: int, time: float, wells: tuple[WellReport, ...] = ()) -> StepReport:
    return StepReport(
        step=step,
        time=time,
        step_size=5.0,
        cuts=0,
        newton_iterations=3,
        switches=0,
        maximum_pressure_change=10.0,
        maximum_saturation_change=0.1,
        cnv=(1e-4,),
        mass_balance=(1e-9,),
        worst_cell=None,
        average_pressure=4000.0,
        minimum_pressure=3900.0,
        maximum_pressure=4100.0,
        wall_time=0.1,
        wells=wells,
    )


def make_well(*, name: str = "PROD", is_open: bool = True, control: str = "ORAT") -> WellReport:
    return WellReport(
        name=name,
        bottom_hole_pressure=3000.0,
        oil_rate=100.0,
        water_rate=10.0,
        gas_rate=1.0,
        cumulative_oil=1.0e5,
        cumulative_water=1.0e4,
        cumulative_gas=2.0,
        control=control,
        is_open=is_open,
    )


def start_table() -> tuple[ReportStepTable, list[str]]:
    table = ReportStepTable()
    written: list[str] = []
    info = RunInfo(
        simulation_time=20.0,
        n_cells=100,
        n_active_cells=100,
        components=("oil", "water"),
        dimensions=(5, 5, 4),
        report_times=(10.0, 20.0),
        unit_system="field",
        pressure_unit="PSIA",
    )
    table.start(
        info=info,
        start_date=datetime.datetime(2020, 1, 1),
        write=written.append,
        resumed_at=None,
        appended=False,
    )
    return table, written


class TestTheStepsOfAReportStep:
    def test_each_report_step_has_its_own_heading_and_wells(self) -> None:
        table, written = start_table()
        for step, time in enumerate((5.0, 10.0, 20.0), start=1):
            table.step(
                report=make_step(step=step, time=time, wells=(make_well(),)),
                write=written.append,
            )
        table.finish(summary=None, error=None, write=written.append)
        text = "\n".join(written)

        assert text.count("REPORT 1   to") == 1
        assert text.count("REPORT 2   to") == 1
        assert text.index("WELLS at day 10") < text.index("REPORT 2")
        assert "WELLS at day 20" in text

    def test_a_run_that_ends_within_a_report_step_shows_its_wells_once(self) -> None:
        table, written = start_table()
        table.step(report=make_step(step=1, time=5.0, wells=(make_well(),)), write=written.append)
        table.finish(summary=None, error=None, write=written.append)

        assert "\n".join(written).count("WELLS at day 5") == 1

    def test_a_cut_step_names_its_worst_cell_as_the_deck_does(self) -> None:
        table, written = start_table()
        table.reject(
            report=RejectionReport(
                step=1,
                time=0.0,
                step_size=10.0,
                next_step_size=5.0,
                reason="no convergence\nFAKE LINE",
                newton_iterations=12,
                cnv=(1.0,),
                worst_cell=31,
            ),
            write=written.append,
        )

        line = written[-1]
        assert "cut at day 0" in line and "worst cell (2,2,2)" in line
        assert "\n" not in line


class TestWellEvents:
    def test_wells_that_shut_or_change_control_are_listed(self) -> None:
        table, written = start_table()
        changes = [
            (2.0, make_well(control="ORAT")),
            (4.0, make_well(control="BHP")),
            (10.0, attrs.evolve(make_well(control="BHP"), is_open=False)),
        ]
        for step, (time, well) in enumerate(changes, start=1):
            table.step(report=make_step(step=step, time=time, wells=(well,)), write=written.append)
        table.finish(summary=None, error=None, write=written.append)
        text = "\n".join(written)

        assert "day 4  PROD: control ORAT to BHP" in text
        assert "day 10  PROD: shut" in text

    def test_a_well_name_cannot_write_a_line_of_its_own(self) -> None:
        table, written = start_table()
        table.step(
            report=make_step(step=1, time=10.0, wells=(make_well(name="P\nRUN END"),)),
            write=written.append,
        )
        table.finish(summary=None, error=None, write=written.append)

        assert not any(line.startswith("RUN END") for line in "\n".join(written).splitlines())
