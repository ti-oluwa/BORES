"""Tests for `bores.outputs.reports`: the text files a run writes."""

import datetime
import logging
import threading
from pathlib import Path

import pytest

from bores.errors import FileLockError, ValidationError
from bores.logs import MemorySink, attach_sinks
from bores.logs.events import LogEvent
from bores.outputs.naming import OutputFile
from bores.outputs.reports import (
    BalanceReport,
    CappedFileSink,
    ConvergenceLog,
    MessageLog,
    ReportObserver,
    RunReport,
    StepTable,
    WellTable,
)
from bores.outputs.reports.header import BANNER, format_time
from bores.outputs.reports.tables import format_cell, format_step_header, format_well_rows
from bores.outputs.run import OutputPlan, RunOutputs
from bores.simulation.control import RunHandle
from bores.simulation.monitoring.reports import RejectionReport, WellReport
from bores.simulation.run import run
from bores.types import UnitSystem
from tests.simulation.factories import build_case

pytestmark = pytest.mark.integration

ALL_REPORTS = (
    RunReport(),
    StepTable(),
    WellTable(every=2),
    BalanceReport(),
    ConvergenceLog(),
    MessageLog(),
)


class TestReportsOfARun:
    @pytest.fixture(scope="class")
    def written(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, int, int]:
        directory = tmp_path_factory.mktemp("reports")
        before = logging.getLogger("bores").getEffectiveLevel()
        updates = list(
            run(
                build_case(days=10.0),
                outputs=OutputPlan(directory=directory, reports=ALL_REPORTS),
            )
        )
        return directory, updates[-1].steps, before

    def test_the_step_table_has_a_line_for_every_step(self, written) -> None:
        directory, steps, _ = written
        lines = (directory / "CASE.PRT").read_text().splitlines()
        rows = [line for line in lines if line[:6].strip().isdigit() and "-" in line[24:36]]
        assert len(rows) == steps

    def test_the_end_of_the_run_and_its_balance_are_in_the_run_report(self, written) -> None:
        directory, _, _ = written
        text = (directory / "CASE.PRT").read_text()
        assert "COMPLETED" in text
        assert "MATERIAL BALANCE" in text
        assert "WELLS AT STEP" in text

    def test_the_log_files_hold_what_the_run_logged(self, written) -> None:
        directory, _, _ = written
        assert "Run ended" in (directory / "CASE.MSG").read_text()
        assert "ATTEMPT 1" in (directory / "CASE.DBG").read_text()

    def test_the_run_is_told_by_report_step_with_its_profile_last(self, tmp_path: Path) -> None:
        list(run(build_case(days=10.0), outputs=OutputPlan(directory=tmp_path, name="CASE")))
        directory = tmp_path
        text = (directory / "CASE.PRT").read_text()
        assert "REPORT 1" in text and "WELLS at day" in text
        assert text.index("RUN END") < text.index("\nPROFILE\n")

    def test_an_attempt_has_a_row_for_each_iteration_under_the_components(self, written) -> None:
        directory, steps, _ = written
        text = (directory / "CASE.DBG").read_text()
        lines = text.splitlines()
        headings = [line for line in lines if line.lstrip().startswith("IT ")]
        rows = [line for line in lines if line[:4].strip().isdigit()]

        assert text.count("ATTEMPT 1 ") == steps
        assert all("MB(O)" in line and "CNV(W)" in line for line in headings)
        assert len(rows) >= len(headings)

    def test_the_level_of_the_log_is_back_where_it_was(self, written) -> None:
        _, _, before = written
        assert logging.getLogger("bores").getEffectiveLevel() == before


class TestReportHeader:
    @pytest.fixture(scope="class")
    def directory(self, tmp_path_factory: pytest.TempPathFactory) -> Path:
        directory = tmp_path_factory.mktemp("header")
        list(
            run(
                build_case(days=2.0),
                outputs=OutputPlan(directory=directory, reports=ALL_REPORTS),
            )
        )
        return directory

    @pytest.mark.parametrize("extension", ["PRT", "DBG", "MSG"])
    def test_each_report_has_one_banner_and_one_footer(
        self, directory: Path, extension: str
    ) -> None:
        text = (directory / f"CASE.{extension}").read_text()
        assert text.startswith(BANNER.strip("\n"))
        assert text.count("Black-Oil Reservoir Simulation Framework") == 1
        assert text.count("End of report") == 1
        assert "Program              BORES " in text

    def test_a_value_the_system_cannot_give_is_left_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*args: object, **kwargs: object) -> None:
            raise OSError("not here")

        monkeypatch.setattr("platform.node", refuse)
        monkeypatch.setattr("psutil.cpu_count", refuse)

        list(
            run(
                build_case(days=2.0),
                outputs=OutputPlan(directory=tmp_path, reports=(RunReport(),)),
            )
        )

        text = (tmp_path / "CASE.PRT").read_text()
        assert "Machine" not in text
        assert "Cores" not in text
        assert "COMPLETED" in text


class TestFormatTime:
    @pytest.mark.parametrize(
        "zone, expected",
        [
            (datetime.timezone(datetime.timedelta(hours=1), "WAT"), "UTC+01:00 (WAT)"),
            (datetime.timezone(datetime.timedelta(hours=-3), "-03"), "UTC-03:00"),
        ],
    )
    def test_the_offset_is_given_and_a_name_where_there_is_one(
        self, zone: datetime.timezone, expected: str
    ) -> None:
        moment = datetime.datetime(2027, 1, 2, 3, 4, 5, tzinfo=zone)
        assert format_time(moment) == f"2027-01-02 03:04:05 {expected}"


class TestMessagesInTheRunReport:
    def test_a_warning_is_shown_in_full_with_its_later_lines_indented(self) -> None:
        report = RunReport()
        written: list[str] = []
        record = logging.LogRecord(
            "bores.deck", logging.WARNING, "", 0, "first line\nRUN END", None, None
        )
        report.event(
            event=LogEvent(record, formatters={}, default_format="text"), write=written.append
        )
        report.finish(summary=None, error=None, write=written.append)
        lines = "\n".join(written).splitlines()

        assert "  first line" in lines
        assert "      RUN END" in lines
        assert lines.count("RUN END") == 1
        assert "  By kind: deck 1" in lines


class TestTheConvergenceLog:
    def test_a_cut_reason_cannot_write_a_line_of_its_own(self) -> None:
        log = ConvergenceLog()
        written: list[str] = []
        log.reject(
            report=RejectionReport(
                step=1,
                time=0.0,
                step_size=1.0,
                next_step_size=0.5,
                reason="bad\nSTEP 9",
                newton_iterations=3,
                cnv=(1.0,),
                worst_cell=None,
            ),
            write=written.append,
        )
        assert "\n" not in written[-1]


class TestAttachedSinks:
    def test_debug_records_reach_the_sink_while_a_handler_that_was_there_keeps_its_level(
        self,
    ) -> None:
        logger = logging.getLogger("bores")
        old_level = logger.level
        logger.setLevel(logging.WARNING)
        kept = MemorySink()
        from bores.logs import configure_logging, shutdown_logging

        try:
            configure_logging(sinks=kept, level="WARNING")
            sink = MemorySink()
            with attach_sinks(sinks=sink, level="DEBUG"):
                logging.getLogger("bores.test").debug("deep detail")
                logging.getLogger("bores.test").warning("loud")
            logging.getLogger("bores.test").debug("after")
            assert "deep detail" in sink.text()
            assert "deep detail" not in kept.text()
            assert "loud" in kept.text()
            assert "after" not in sink.text()
            assert logger.level == logging.WARNING
        finally:
            shutdown_logging()
            logger.setLevel(old_level)

    def test_a_sink_with_a_match_takes_only_the_records_it_names(self) -> None:
        sink = MemorySink()
        with attach_sinks(sinks=sink, level="INFO", match="bores.here*"):
            logging.getLogger("bores.here.deep").info("mine")
            logging.getLogger("bores.elsewhere").info("not mine")
        assert "mine" in sink.text()
        assert "not mine" not in sink.text()

    def test_nested_attachments_restore_the_level_when_the_last_closes(self) -> None:
        logger = logging.getLogger("bores")
        before = logger.level
        with attach_sinks(sinks=MemorySink(), level="DEBUG"):
            with attach_sinks(sinks=MemorySink(), level="INFO"):
                assert logger.isEnabledFor(logging.DEBUG)
            assert logger.isEnabledFor(logging.DEBUG)
        assert logger.level == before


class TestCappedFileSink:
    def test_a_table_stops_at_its_limit_with_one_line_that_says_so_and_still_takes_the_end(
        self, tmp_path: Path
    ) -> None:
        sink = CappedFileSink(tmp_path / "A.PRT", maximum_bytes=50)
        for number in range(20):
            sink.write_line(f"line number {number}")
        sink.write_last("the end")
        sink.close()
        lines = (tmp_path / "A.PRT").read_text().splitlines()
        assert sink.stopped
        assert lines[-1] == "the end"
        assert sum("limit" in line for line in lines) == 1
        assert len(lines) < 10

    def test_the_limit_counts_the_bytes_written_not_the_characters(self, tmp_path: Path) -> None:
        sink = CappedFileSink(tmp_path / "A.PRT", maximum_bytes=100)
        for _ in range(20):
            sink.write_line("é" * 10)
        sink.close()
        # A line is 20 bytes and a newline, so five lines take the file past 100 bytes where
        # counting characters would have let ten through
        lines = (tmp_path / "A.PRT").read_text(encoding="utf-8").splitlines()
        assert sink.stopped
        assert sum(line == "é" * 10 for line in lines) == 5

    def test_a_log_keeps_the_newest_lines_when_it_rotates(self, tmp_path: Path) -> None:
        sink = CappedFileSink(tmp_path / "A.DBG", maximum_bytes=60, rotate=True)
        for number in range(30):
            sink.write_line(f"line number {number}")
        sink.close()
        assert "line number 29" in (tmp_path / "A.DBG").read_text()
        assert (tmp_path / "A.DBG.1").exists()


class TestAReportThatCannotBeWritten:
    def test_the_run_goes_on_and_the_failure_is_kept(self, tmp_path: Path) -> None:
        (tmp_path / "CASE.PRT").mkdir()
        updates = list(
            run(
                build_case(days=5.0),
                outputs=OutputPlan(directory=tmp_path, reports=(StepTable(),), overwrite=True),
            )
        )
        assert updates[-1].steps > 0
        assert any(error.target.endswith("CASE.PRT") for error in updates[-1].output_errors)


def make_well(
    *, name: str, gas_rate: float = 1.0, cumulative_gas: float = 2.0, injector: bool = False
) -> WellReport:
    """Reports a well with round numbers, so a column that is too narrow shows."""
    return WellReport(
        name=name,
        bottom_hole_pressure=3000.0,
        oil_rate=100.0,
        water_rate=10.0,
        gas_rate=gas_rate,
        cumulative_oil=1.0e5,
        cumulative_water=1.0e4,
        cumulative_gas=cumulative_gas,
        is_injector=injector,
    )


class TestColumnsOfTheWellTable:
    @pytest.mark.parametrize(
        ("value", "width"), [(1.0, 12), (1.234e9, 14), (3.5e14, 16), (-1.0e-3, 12), (1e100, 14)]
    )
    def test_a_number_never_runs_into_the_next_column(self, value: float, width: int) -> None:
        cell = format_cell(value=value, width=width, decimals=3)
        assert len(cell) == width
        assert cell.startswith(" ")

    def test_every_line_splits_on_blanks_into_its_cells_whatever_the_size_of_the_numbers(
        self,
    ) -> None:
        wells = [
            make_well(name="PRODUCER-LONG-1", gas_rate=1.234e9, cumulative_gas=3.5e14),
            make_well(name="PRODUCER-LONG-2"),
        ]
        text = format_well_rows(wells=wells, time=5.0, step=3, unit_system=UnitSystem.FIELD)
        lines = text.splitlines()
        assert [len(line.split()) for line in lines[3:5]] == [8, 8]
        assert [line.split()[0] for line in lines[3:5]] == ["PRODUCER-LONG-1", "PRODUCER-LONG-2"]

    @pytest.mark.parametrize(
        ("unit_system", "labels"),
        [
            (UnitSystem.FIELD, ["PSIA", "STB/DAY", "STB/DAY", "MSCF/DAY", "STB", "STB", "MSCF"]),
            (UnitSystem.METRIC, ["BARSA", "SM3/DAY", "SM3/DAY", "SM3/DAY", "SM3", "SM3", "SM3"]),
        ],
    )
    def test_a_line_under_the_headings_gives_the_unit_of_each_column(
        self, unit_system: UnitSystem, labels: list[str]
    ) -> None:
        text = format_well_rows(
            wells=[make_well(name="PROD")], time=1.0, step=1, unit_system=unit_system
        )
        assert text.splitlines()[2].split() == labels

    def test_the_values_are_those_of_the_summary_file_in_field_units(self) -> None:
        text = format_well_rows(
            wells=[make_well(name="PROD", gas_rate=2000.0)],
            time=1.0,
            step=1,
            unit_system=UnitSystem.FIELD,
        )
        assert float(text.splitlines()[3].split()[4]) == pytest.approx(2.0)

    def test_the_heading_of_the_step_table_gives_the_unit_of_the_pressures(self) -> None:
        heading = format_step_header(pressure_unit="psi")
        for name in ("MIN PRESSURE", "AVG PRESSURE", "MAX PRESSURE"):
            assert f"{name} (psi)" in heading
        assert "(psi)" not in format_step_header()

    def test_the_step_size_is_headed_in_full(self) -> None:
        assert "STEP SIZE(DAYS)" in format_step_header()


class TestReportLimits:
    """The plan, or the observer that writes for it, says when a report rotates and flushes."""

    def test_a_table_stops_at_the_limit_of_the_plan(self, tmp_path: Path) -> None:
        plan = OutputPlan(directory=tmp_path, table_maximum_bytes=200, reports=(StepTable(),))
        list(run(build_case(days=10.0), outputs=plan))
        assert "reached its limit of 200 bytes" in (tmp_path / "CASE.PRT").read_text()

    def test_a_report_named_as_rotated_keeps_the_newest_lines(self, tmp_path: Path) -> None:
        plan = OutputPlan(
            directory=tmp_path,
            rotated_reports=(OutputFile.PRT,),
            log_maximum_bytes=500,
            reports=(StepTable(),),
        )
        list(run(build_case(days=10.0), outputs=plan))
        assert (tmp_path / "CASE.PRT.1").exists()

    @pytest.mark.parametrize("keyword", [False, True], ids=["plan", "observer"])
    def test_the_files_are_flushed_after_the_steps_asked_for(
        self, tmp_path: Path, keyword: bool
    ) -> None:
        plan = OutputPlan(
            directory=tmp_path, flush_interval=1e9, report_flush_every=1 if keyword else 2
        )
        outputs = RunOutputs(plan=plan)
        observer = ReportObserver(outputs=outputs, flush_every=2 if keyword else None)
        observer.writer(OutputFile.PRT)("a line")
        observer.flush_if_due()
        assert (tmp_path / "CASE.PRT").read_text() == ""
        observer.flush_if_due()
        assert (tmp_path / "CASE.PRT").read_text() == "a line\n"
        observer.on_run_end(None, None)
        outputs.release()

    @pytest.mark.parametrize(
        "limit", ["log_maximum_bytes", "table_maximum_bytes", "report_flush_every"]
    )
    def test_a_limit_below_one_is_refused(self, tmp_path: Path, limit: str) -> None:
        with pytest.raises(ValidationError, match=limit):
            OutputPlan(directory=tmp_path, **{limit: 0})


class TestAReportOnAFullDisk:
    def test_a_sink_raises_when_the_system_refuses_what_it_holds(self, tmp_path: Path) -> None:
        sink = CappedFileSink("/dev/full")
        sink.write_line("a line")
        with pytest.raises(OSError):
            sink.flush()
        with pytest.raises(OSError):
            sink.close()
        sink.close()

    def test_the_run_finishes_and_names_the_report_file_that_could_not_be_written(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "CASE.PRT").symlink_to("/dev/full")
        updates = list(
            run(
                build_case(days=5.0),
                outputs=OutputPlan(
                    directory=tmp_path, reports=(RunReport(), StepTable()), overwrite=True
                ),
            )
        )
        assert updates[-1].steps > 0
        assert any(error.target.endswith("CASE.PRT") for error in updates[-1].output_errors)
        assert (tmp_path / "CASE.UNSMRY").stat().st_size > 0


class TestReportsThatAreWrittenAsTheRunGoes:
    def test_the_header_is_in_the_file_after_the_first_step(self, tmp_path: Path) -> None:
        stepper = run(
            build_case(days=5.0),
            outputs=OutputPlan(directory=tmp_path, reports=(RunReport(), StepTable())),
            yield_states=False,
        )
        try:
            next(stepper)
            assert "Solver workspace" in (tmp_path / "CASE.PRT").read_text()
        finally:
            stepper.close()


class TestReportsOfAContinuedRun:
    def test_the_files_gain_a_line_that_says_where_the_run_continues_and_keep_one_header(
        self, tmp_path: Path
    ) -> None:
        plan = OutputPlan(directory=tmp_path, reports=(RunReport(), StepTable()))
        handle = RunHandle()
        checkpoint = None
        for item in run(build_case(days=10.0), outputs=plan, yield_states=False, handle=handle):
            if item.steps == 3:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                handle.stop("the user")
        assert checkpoint is not None
        list(run(build_case(days=10.0), outputs=plan, restart=checkpoint, yield_states=False))
        text = (tmp_path / "CASE.PRT").read_text()
        assert text.count("Solver workspace") == 1
        assert text.count(f"RUN CONTINUED from step {checkpoint.steps}") == 1
        assert text.index("RUN CONTINUED") < text.rindex("COMPLETED")


class TestFilesAreHeldUntilTheReportsEnd:
    def test_no_other_run_can_take_the_files_while_the_end_of_the_run_is_written(
        self, tmp_path: Path
    ) -> None:
        taken: list[str] = []

        class TriesToTakeThem(RunReport):
            def finish(self, *, summary, error, write) -> None:  # type: ignore[no-untyped-def]
                try:
                    RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True))
                except FileLockError:
                    taken.append("refused")
                super().finish(summary=summary, error=error, write=write)

        plan = OutputPlan(directory=tmp_path, reports=(TriesToTakeThem(),))
        list(run(build_case(days=3.0), outputs=plan, yield_states=False))
        assert taken == ["refused"]
        RunOutputs(plan=OutputPlan(directory=tmp_path, overwrite=True)).release()


class TestRunsInOneProcess:
    def test_two_runs_at_once_keep_their_messages_apart(self, tmp_path: Path) -> None:
        errors: list[BaseException] = []

        def go(name: str) -> None:
            try:
                list(
                    run(
                        build_case(days=5.0),
                        outputs=OutputPlan(
                            directory=tmp_path, name=name, reports=(RunReport(), MessageLog())
                        ),
                    )
                )
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=go, kwargs={"name": name}) for name in ("ONE", "TWO")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors
        one = (tmp_path / "ONE.MSG").read_text()
        two = (tmp_path / "TWO.MSG").read_text()
        assert one.count("Run ended") == 1
        assert two.count("Run ended") == 1


class TestTextFromOutsideTheProgram:
    """A title, a path or an error cannot write lines of a report, nor act on a terminal."""

    def test_a_title_with_line_feeds_and_escapes_stays_one_line(self, tmp_path: Path) -> None:
        title = "x\n  Status               FAILED\x1b[2J"
        case = build_case(days=3.0).update(title=title)
        list(run(case, outputs=OutputPlan(directory=tmp_path, name="CASE")))
        text = (tmp_path / "CASE.PRT").read_text()
        assert "\x1b" not in text
        assert [line for line in text.splitlines() if line.startswith("  Status ")] == [
            "  Status               COMPLETED"
        ]

    def test_an_error_with_a_line_feed_stays_one_line(self) -> None:
        report, lines = RunReport(), []
        report.finish(summary=None, error=ValueError("no\nmore\x07"), write=lines.append)
        assert "FAILED (ValueError: no\\x0amore\\x07)" in lines[0]

    def test_bytes_that_are_not_text_do_not_lose_the_line(self, tmp_path: Path) -> None:
        sink = CappedFileSink(tmp_path / "CASE.PRT")
        sink.write_line("deck \udcff")
        sink.close()
        assert (tmp_path / "CASE.PRT").read_text() == "deck \\udcff\n"
