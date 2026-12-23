"""The call-site helpers of `bores.logs`: durations and timed blocks."""

import logging

import pytest

from bores.logs import format_duration, timed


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
