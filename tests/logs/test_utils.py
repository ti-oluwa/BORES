"""The call-site helpers of `bores.logs`: durations and timed blocks."""

import logging

import pytest

from bores.logs import (
    enter_warn_once_scope,
    format_duration,
    leave_warn_once_scope,
    new_warn_once_scope,
    timed,
    warn_once,
)
from bores.logs.utils import escape_control_characters


class TestFormatDuration:
    """A duration is written in the unit that suits its size."""

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.0, "0 µs"),
            (-1.0, "0 µs"),
            (float("nan"), "0 µs"),
            (0.000_850, "850 µs"),
            (0.001_234, "1.23 ms"),
            (0.0125, "12.5 ms"),
            (0.3125, "312 ms"),
            (3.482, "3.48 s"),
            (59.994, "59.99 s"),
            (75.9, "1m 16s"),
            (3723.0, "1h 02m 03s"),
            (90_061.0, "1d 01h 01m"),
        ],
    )
    def test_unit_follows_the_size(self, seconds: float, expected: str) -> None:
        assert format_duration(seconds) == expected

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.999_9, "1.00 s"),
            (59.996, "1m 00s"),
            (3599.7, "1h 00m 00s"),
            (86_399.6, "1d 00h 00m"),
        ],
    )
    def test_a_value_that_rounds_up_carries_into_the_next_unit(
        self, seconds: float, expected: str
    ) -> None:
        assert format_duration(seconds) == expected


class TestTimed:
    """A timed block logs how long it took, in a readable unit."""

    def test_the_line_names_the_block_and_its_duration(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        logger = logging.getLogger("bores.tests.timed")
        with caplog.at_level(logging.DEBUG, logger=logger.name), timed(logger, "assembly"):
            pass
        (message,) = [record.getMessage() for record in caplog.records]
        assert message.startswith("assembly took ")
        assert message.endswith(("µs", "ms", " s"))


class TestWarnOnceScopes:
    """Runs that interleave keep their own `warn_once` keys."""

    def test_a_scope_warns_each_key_once_and_another_scope_warns_again(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        logger = logging.getLogger("bores.tests.scopes")
        first, second = new_warn_once_scope(), new_warn_once_scope()
        outcome = []
        with caplog.at_level(logging.WARNING, logger=logger.name):
            for keys in (first, second, first, second):
                token = enter_warn_once_scope(keys)
                try:
                    outcome.append(warn_once(logger, "fallback", "careful"))
                finally:
                    leave_warn_once_scope(token)
        assert outcome == [True, True, False, False]
        assert len(caplog.records) == 2

    def test_leaving_a_scope_puts_back_the_keys_of_the_context_it_entered_from(self) -> None:
        logger = logging.getLogger("bores.tests.scopes_outer")
        warn_once(logger, "outer", "careful")
        token = enter_warn_once_scope(new_warn_once_scope())
        assert warn_once(logger, "outer", "careful")
        leave_warn_once_scope(token)
        assert not warn_once(logger, "outer", "careful")

    def test_a_thread_keeps_keys_apart_from_the_thread_that_started_it(self) -> None:
        import threading

        logger = logging.getLogger("bores.tests.scopes_thread")
        warn_once(logger, "key", "careful")
        seen: list[bool] = []
        thread = threading.Thread(target=lambda: seen.append(warn_once(logger, "key", "careful")))
        thread.start()
        thread.join()
        assert seen == [True]


class TestEscapeControlCharacters:
    """Text from a file cannot move the cursor, change the terminal or start a line of its own."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Well P1\r12:00 forged", "Well P1\\x0d12:00 forged"),
            ("a\x1b[2Kb", "a\\x1b[2Kb"),
            ("a\x85b", "a\\x85b"),
            ("a\u2028b\u2029c", "a\\u2028b\\u2029c"),
            ("a\x7fb\x00c", "a\\x7fb\\x00c"),
            ("tab\there\nand a second line", "tab\there\nand a second line"),
            ("plain µ text", "plain µ text"),
        ],
    )
    def test_the_characters_a_terminal_acts_on_are_written_out(
        self, text: str, expected: str
    ) -> None:
        assert escape_control_characters(text) == expected

    def test_a_field_escapes_the_line_feed_too(self) -> None:
        assert escape_control_characters("a\nb", keep_line_feeds=False) == "a\\x0ab"
