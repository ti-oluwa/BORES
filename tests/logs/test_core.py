"""Routing, fields, formats, sinks and configuration of `bores.logs`."""

import json
import logging
import subprocess
import sys
import threading

import pytest

from bores import logs
from bores.errors import UnsafePathError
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

    def test_a_field_route_takes_records_from_any_logger(self) -> None:
        injector, rest = MemorySink(), MemorySink()
        logs.configure_logging(sinks={"well=INJ-*": injector, "*": rest}, level="DEBUG")
        logs.bind(get("solvers.newton"), well="INJ-1").info("from the solver")
        with logs.log_context(well="INJ-2"):
            get("timestep.control").info("from the timer")
        logs.bind(get("wells"), well="PROD-1").info("another well")
        get("timestep.control").info("no well")
        assert len(injector.lines) == 2 and len(rest.lines) == 4

    def test_a_level_route_takes_records_of_at_least_that_level(self) -> None:
        errors = MemorySink()
        logs.configure_logging(sinks={"level>=WARNING": errors}, level="DEBUG")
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

    def test_a_sink_receives_the_fields_and_the_event_not_only_text(self) -> None:
        received: list[logs.LogEvent] = []

        class Collector:
            def write(self, event: logs.LogEvent) -> None:
                received.append(event)

            def flush(self) -> None:
                return

            def close(self) -> None:
                return

        logs.configure_logging(sinks=Collector())
        with logs.log_context(step=3):
            logs.log_event(get("a"), logging.INFO, "thing_happened", "x=%d", 5, size=7)
        assert received[0].event == "thing_happened"
        assert dict(received[0].fields) == {"step": 3, "size": 7}


class TestContext:
    def test_a_record_carries_the_fields_of_the_enclosing_blocks(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink, level="DEBUG")
        with logs.log_context(step=4):
            with logs.log_context(elapsed_time_days=2.5):
                get("a").info("inside")
        get("a").info("outside")
        assert "step=4 elapsed_time_days=2.5" in sink.lines[0]
        assert "step=" not in sink.lines[1]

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


class TestBackground:
    def test_a_message_is_frozen_before_the_arguments_change(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink, background=True)
        values = [1, 2]
        get("a").info("values %s", values)
        values.append(3)
        logs.shutdown_logging()
        assert sink.lines[0].endswith("values [1, 2]")

    def test_the_records_a_full_queue_drops_are_counted_and_reported(self, capsys) -> None:
        blocker = threading.Event()

        def slow(line: str) -> None:
            blocker.wait(timeout=5)

        logs.configure_logging(sinks=slow, background=True, queue_size=2)
        for index in range(50):
            get("a").info("line %d", index)
        blocker.set()
        logs.shutdown_logging()
        assert "records were dropped" in capsys.readouterr().err


class TestFormats:
    def test_json_lines_keep_a_stable_schema_with_user_fields_nested(self) -> None:
        sink = MemorySink(format="json")
        logs.configure_logging(sinks=sink)
        with logs.log_context(message="mine", level="mine", step=2):
            logs.log_event(
                get("wells"), logging.WARNING, "well_shut", "hello %s", "there", well="A"
            )
        entry = json.loads(sink.lines[0])
        assert list(entry) == [
            "schema",
            "ts",
            "level",
            "logger",
            "event",
            "msg",
            "fields",
            "process",
            "thread",
        ]
        assert entry["schema"] == 1 and entry["level"] == "WARNING"
        assert entry["event"] == "well_shut" and entry["msg"] == "hello there"
        assert entry["fields"] == {"message": "mine", "level": "mine", "step": 2, "well": "A"}
        assert entry["ts"].endswith("+00:00")

    def test_a_record_that_is_not_an_event_has_a_null_event(self) -> None:
        sink = MemorySink(format="json")
        logs.configure_logging(sinks=sink)
        get("a").info("plain")
        assert json.loads(sink.lines[0])["event"] is None

    def test_a_sink_can_choose_a_format_other_than_the_default(self) -> None:
        text, structured = MemorySink(), MemorySink(format="json")
        logs.configure_logging(sinks=[text, structured], format="text")
        get("a").info("x")
        assert not text.lines[0].startswith("{") and structured.lines[0].startswith("{")


class TestTextFormatterEscapes:
    """A line of the text log is one line the program wrote, whatever a deck or a file put in it."""

    @pytest.mark.parametrize("where", ["message", "field", "field name", "traceback"])
    @pytest.mark.parametrize("character", ["\r", "\x1b", "\x85", "\u2028"])
    def test_a_control_character_is_written_out(self, where: str, character: str) -> None:
        sink = MemorySink(format="text")
        logs.configure_logging(sinks=sink)
        text = f"before{character}after"
        if where == "message":
            get("a").warning("%s", text)
        elif where == "field":
            logs.log_event(get("a"), logging.WARNING, "x", "message", well=text)
        elif where == "field name":
            logs.log_event(get("a"), logging.WARNING, "x", "message", **{text: 1})
        else:
            try:
                raise ValueError(text)
            except ValueError:
                get("a").exception("failed")
        (line,) = ["\n".join(sink.lines)]
        assert character not in line
        assert "before" in line and "after" in line

    def test_a_line_feed_in_a_field_does_not_start_a_line(self) -> None:
        sink = MemorySink(format="text")
        logs.configure_logging(sinks=sink)
        logs.log_event(get("a"), logging.WARNING, "x", "message", well="P1\n12:00:00  INFO  run")
        assert len("\n".join(sink.lines).splitlines()) == 1


class TestFileSink:
    def test_it_rotates_by_size_and_keeps_the_backups(self, tmp_path) -> None:
        sink = logs.FileSink(tmp_path / "run.log", maximum_bytes=100, backups=2)
        for index in range(30):
            sink.write_line(f"line number {index:03d}")
        sink.close()
        names = sorted(path.name for path in tmp_path.iterdir())
        assert names == ["run.log", "run.log.1", "run.log.2"]

    @pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
    @pytest.mark.parametrize("mode", ["a", "w"])
    def test_a_path_that_is_a_link_is_refused_and_its_target_is_left_alone(
        self, tmp_path, mode: str
    ) -> None:
        victim = tmp_path / "victim.txt"
        victim.write_text("keep")
        (tmp_path / "run.log").symlink_to(victim)
        sink = logs.FileSink(tmp_path / "run.log", mode=mode)
        with pytest.raises(UnsafePathError, match="symbolic link"):
            sink.write_line("hello")
        assert victim.read_text() == "keep"

    def test_it_makes_its_folder_on_the_first_line_only(self, tmp_path) -> None:
        sink = logs.FileSink(tmp_path / "deep" / "run.log")
        assert not (tmp_path / "deep").exists()
        sink.write_line("hello")
        sink.close()
        assert (tmp_path / "deep" / "run.log").read_text() == "hello\n"


class TestHelpers:
    def test_warn_once_warns_once_per_key_until_a_run_resets_it(self) -> None:
        sink = MemorySink()
        logs.configure_logging(sinks=sink)
        results = [logs.warn_once(get("a"), "k", "careful") for _ in range(3)]
        logs.warn_once(get("a"), "other", "careful")
        logs.reset_warn_once()
        again = logs.warn_once(get("a"), "k", "careful")
        assert results == [True, False, False] and again and len(sink.lines) == 3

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


class TestLibraryEtiquette:
    def test_shutting_down_puts_back_the_level_and_propagation_it_found(self) -> None:
        logger = logging.getLogger("bores")
        logger.setLevel(logging.WARNING)
        logger.propagate = True
        logs.configure_logging(sinks=MemorySink(), level="DEBUG", propagate=False)
        assert logger.level == logging.DEBUG and not logger.propagate
        logs.shutdown_logging()
        assert logger.level == logging.WARNING and logger.propagate

    def test_importing_bores_installs_nothing_and_reads_no_environment(self) -> None:
        code = (
            "import logging, bores;"
            "handlers = [type(h).__name__ for h in logging.getLogger('bores').handlers];"
            "print(handlers, logging.getLogger('bores').level)"
        )
        environment = {"BORES_LOG": "DEBUG", "BORES_LOG_FILE": "/nonexistent/x.log", "PATH": ""}
        result = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True, env=environment
        )
        assert result.stdout.strip() == "['NullHandler'] 0", result.stderr

    def test_the_environment_is_read_only_when_asked(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("BORES_LOG", "DEBUG")
        monkeypatch.setenv("BORES_LOG_FILE", str(tmp_path / "env.log"))
        logs.configure_logging(from_environment=True)
        get("a").debug("from the environment")
        logs.shutdown_logging()
        assert "from the environment" in (tmp_path / "env.log").read_text()

    def test_a_handler_of_the_applications_own_can_carry_the_fields(self) -> None:
        sink = MemorySink()
        handler = logging.Handler()
        handler.emit = lambda record: sink.write_line(logs.JsonFormatter().format(record))  # type: ignore[method-assign]
        handler.addFilter(logs.ContextFilter())
        logger = get("etiquette")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            with logs.log_context(step=5):
                logger.info("to the app's handler")
        finally:
            logger.removeHandler(handler)
        assert json.loads(sink.lines[0])["fields"] == {"step": 5}


class TestTextFormat:
    def make_record(self, level: int = logging.INFO, **fields) -> logging.LogRecord:
        record = logging.LogRecord(
            "bores.wells.resolution", level, "f.py", 1, "hello %s", ("there",), None
        )
        record.fields = fields
        return record

    def test_a_plain_line_has_time_level_channel_message_then_fields(self) -> None:
        line = logs.TextFormatter().format(self.make_record(step=3, elapsed_time_days=1.5))
        assert (
            line[8] == "."
            and "INFO     wells.resolution   hello there  step=3 elapsed_time_days=1.5" in line
        )
        assert "\x1b" not in line

    def test_a_coloured_line_colours_the_level_by_severity(self) -> None:
        formatter = logs.TextFormatter(color=True)
        info = formatter.format(self.make_record(logging.INFO))
        error = formatter.format(self.make_record(logging.ERROR))
        assert "\x1b[32mINFO" in info and "\x1b[1;31mERROR" in error

    def test_the_lines_of_a_multiline_message_are_indented_under_the_first(self) -> None:
        record = self.make_record()
        record.msg, record.args = "first\nsecond", None
        first, second = logs.TextFormatter().format(record).split("\n")
        assert second.endswith("second") and second.index("second") == first.index("first")

    @pytest.mark.parametrize(
        ("environment", "tty", "expected"),
        [
            ({}, True, True),
            ({}, False, False),
            ({"NO_COLOR": "1"}, True, False),
            ({"FORCE_COLOR": "1"}, False, True),
            ({"TERM": "dumb"}, True, False),
        ],
    )
    def test_colour_follows_the_terminal_and_the_conventional_variables(
        self, monkeypatch, environment: dict[str, str], tty: bool, expected: bool
    ) -> None:
        for name in ("NO_COLOR", "FORCE_COLOR", "TERM"):
            monkeypatch.delenv(name, raising=False)
        for name, value in environment.items():
            monkeypatch.setenv(name, value)

        class Stream:
            def isatty(self) -> bool:
                return tty

        assert logs.sinks.supports_color(Stream()) is expected  # type: ignore[arg-type]

    def test_a_stream_a_live_display_wraps_is_judged_by_the_stream_it_wraps(
        self, monkeypatch
    ) -> None:
        for name in ("NO_COLOR", "FORCE_COLOR", "TERM"):
            monkeypatch.delenv(name, raising=False)

        class Terminal:
            def isatty(self) -> bool:
                return True

        class Proxy:
            rich_proxied_file = Terminal()

            def isatty(self) -> bool:
                return False

        assert logs.sinks.supports_color(Proxy()) is True  # type: ignore[arg-type]
