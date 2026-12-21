"""The loguru sink, which is an optional extra."""

import logging
import subprocess
import sys

import pytest

from bores import logs


class TestLoguruIsNotImportedByDefault:
    def test_importing_bores_and_configuring_does_not_import_loguru(self) -> None:
        code = (
            "import sys, bores; from bores import logs; logs.configure_logging(); "
            "print('loguru' in sys.modules)"
        )
        result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        assert result.stdout.strip() == "False", result.stderr


class TestLoguruSink:
    @pytest.fixture
    def captured(self):
        loguru = pytest.importorskip("loguru")
        messages: list[dict] = []
        identifier = loguru.logger.add(
            lambda message: messages.append(message.record), level="DEBUG", format="{message}"
        )
        yield messages
        loguru.logger.remove(identifier)
        logs.shutdown_logging()

    def test_an_event_arrives_with_its_level_fields_and_event_name(self, captured) -> None:
        logs.configure_logging(sinks="loguru", level="DEBUG")
        logs.log_event(
            logging.getLogger("bores.wells"),
            logging.WARNING,
            "well_shut",
            "Well %s shut",
            "A",
            well="A",
        )
        record = captured[0]
        assert record["level"].name == "WARNING" and record["message"] == "Well A shut"
        assert record["extra"]["well"] == "A" and record["extra"]["bores_event"] == "well_shut"
        assert record["extra"]["bores_logger"] == "bores.wells"

    def test_braces_in_a_message_are_not_formatted(self, captured) -> None:
        logs.configure_logging(sinks="loguru", level="DEBUG")
        logging.getLogger("bores.a").info("the set {1, 2} and {name}")
        assert captured[0]["message"] == "the set {1, 2} and {name}"
