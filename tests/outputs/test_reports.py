"""Tests for `bores.outputs.reports`: the text files a run writes."""

import logging
import threading
from pathlib import Path

import pytest

from bores.logs import MemorySink, attach_sinks
from bores.outputs.reports import (
    BalanceReport,
    CappedFileSink,
    ConvergenceLog,
    MessageLog,
    RunReport,
    StepTable,
    WellTable,
)
from bores.outputs.run import OutputPlan
from bores.simulation.run import run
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
        assert "Newton iteration" in (directory / "CASE.DBG").read_text()

    def test_the_level_of_the_log_is_back_where_it_was(self, written) -> None:
        _, _, before = written
        assert logging.getLogger("bores").getEffectiveLevel() == before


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
