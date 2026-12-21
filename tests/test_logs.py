"""Routing, tags, context and the helpers of `bores.logs`."""

import json
import logging
import threading

import pytest

from bores import logs
from bores.logs import MemorySink


@pytest.fixture(autouse=True)
def reset_logging():
    logger = logging.getLogger("bores")
    level, propagate = logger.level, logger.propagate
    logs.reset_warn_once()
    yield
    logs.shutdown_logging()
    logger.setLevel(level)
    logger.propagate = propagate


def get(name: str) -> logging.Logger:
    return logging.getLogger(f"bores.{name}")


class TestRouting:
    def test_a_record_goes_only_to_the_routes_that_take_it(self) -> None:
        wells, everything = MemorySink(), MemorySink()
        logs.configure_logging(sinks={"bores.wells*": wells, "*": everything}, level="DEBUG")
        get("wells.resolution").info("a well")
        get("solvers.newton").info("a solve")
        assert [line.endswith("a well") for line in wells.lines] == [True]
        assert len(everything.lines) == 2

    def test_a_tag_route_takes_records_from_any_logger(self) -> None:
        tagged_sink, rest = MemorySink(), MemorySink()
        logs.configure_logging(sinks={"tag:well:INJ": tagged_sink, "*": rest}, level="DEBUG")
        logs.tagged(get("solvers.newton"), "well:INJ").info("from the solver")
        with logs.log_tags("well:INJ"):
            get("timestep.control").info("from the timer")
        get("timestep.control").info("untagged")
        assert len(tagged_sink.lines) == 2 and len(rest.lines) == 3

    def test_the_channel_of_a_logger_is_a_tag(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks={"tag:wells": sink}, level="DEBUG")
        get("wells.hydraulics.vfp").info("in the wells package")
        get("solvers.newton").info("elsewhere")
        assert len(sink.lines) == 1

    def test_a_level_route_takes_records_of_at_least_that_level(self) -> None:
        errors = MemorySink()
        logs.configure_logging(sinks={"level:WARNING": errors}, level="DEBUG")
        get("a").info("quiet")
        get("a").warning("loud")
        assert len(errors.lines) == 1

    def test_a_function_can_be_a_route(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks={lambda record: "keep" in record.getMessage(): sink})
        get("a").info("keep me")
        get("a").info("drop me")
        assert len(sink.lines) == 1

    def test_a_failing_sink_does_not_stop_the_others_or_the_caller(self, capsys) -> None:
        def explode(line: str) -> None:
            raise OSError("disk full")

        sink = MemorySink()
        logs.configure_logging(sinks=[explode, sink])
        get("a").info("one")
        get("a").info("two")
        assert len(sink.lines) == 2
        assert capsys.readouterr().err.count("failed") == 1


class TestContext:
    def test_a_record_carries_the_fields_of_the_enclosing_blocks(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink, level="DEBUG")
        with logs.log_context(step=4):
            with logs.log_context(time=2.5):
                get("a").info("inside")
        get("a").info("outside")
        assert "[step=4 time=2.5]" in sink.lines[0]
        assert "[" not in sink.lines[1]

    def test_the_context_is_the_callers_in_a_background_writer(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink, background=True)
        with logs.log_context(step=9):
            get("a").info("queued")
        logs.shutdown_logging()
        assert "step=9" in sink.lines[0]

    def test_a_thread_does_not_see_the_context_of_another(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink)
        worker = threading.Thread(target=lambda: get("a").info("other thread"))
        with logs.log_context(step=1):
            worker.start()
            worker.join()
        assert "step=1" not in sink.lines[0]


class TestFormats:
    def test_json_lines_keep_reserved_keys_over_fields(self) -> None:
        sink = MemorySink(format="json")
        logs.configure_logging(sinks=sink)
        with logs.log_context(level="mine", step=2):
            logs.tagged(get("wells"), "well:A", well="A").warning("hello %s", "there")
        entry = json.loads(sink.lines[0])
        assert entry["level"] == "WARNING" and entry["message"] == "hello there"
        assert entry["step"] == 2 and entry["well"] == "A"
        assert "well:A" in entry["tags"] and "wells" in entry["tags"]

    def test_a_sink_can_choose_a_format_other_than_the_default(self) -> None:
        text, structured = MemorySink(), MemorySink(format="json")
        logs.configure_logging(sinks=[text, structured], format="text")
        get("a").info("x")
        assert not text.lines[0].startswith("{") and structured.lines[0].startswith("{")


class TestFileSink:
    def test_it_rotates_by_size_and_keeps_the_backups(self, tmp_path) -> None:
        sink = logs.FileSink(tmp_path / "run.log", maximum_bytes=100, backups=2)
        for index in range(30):
            sink.write(f"line number {index:03d}")
        sink.close()
        names = sorted(path.name for path in tmp_path.iterdir())
        assert names == ["run.log", "run.log.1", "run.log.2"]

    def test_it_makes_its_folder_on_the_first_line_only(self, tmp_path) -> None:
        sink = logs.FileSink(tmp_path / "deep" / "run.log")
        assert not (tmp_path / "deep").exists()
        sink.write("hello")
        sink.close()
        assert (tmp_path / "deep" / "run.log").read_text() == "hello\n"


class TestHelpers:
    def test_warn_once_warns_once_per_key(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink)
        results = [logs.warn_once(get("a"), "k", "careful") for _ in range(3)]
        logs.warn_once(get("a"), "other", "careful")
        assert results == [True, False, False] and len(sink.lines) == 2

    def test_timed_logs_only_when_its_level_is_on(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink, level="INFO")
        with logs.timed(get("a"), "quiet"):
            pass
        get("a").setLevel(logging.DEBUG)
        try:
            with logs.timed(get("a"), "loud"):
                pass
        finally:
            get("a").setLevel(logging.NOTSET)
        assert len(sink.lines) == 1 and "loud took" in sink.lines[0]

    def test_an_unconfigured_library_prints_nothing(self, capsys) -> None:
        logs.shutdown_logging()
        get("a").warning("nobody asked")
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == ""
