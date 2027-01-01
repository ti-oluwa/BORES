"""Collecting the warnings given while something runs."""

import logging
import warnings

import pytest

from bores.logs.capture import MAXIMUM_CHARACTERS, MAXIMUM_MESSAGES, capture_messages


class TestCaptureMessages:
    def test_log_records_and_python_warnings_are_kept_and_still_given(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with pytest.warns(UserWarning, match="python"), capture_messages() as messages:
            logging.getLogger("bores.deck").warning("from the log")
            warnings.warn("from python", stacklevel=1)

        assert messages == ["WARNING from the log", "WARNING from python"]
        assert "from the log" in caplog.text

    def test_the_count_and_length_of_messages_are_bounded(self) -> None:
        with capture_messages() as messages:
            for _ in range(MAXIMUM_MESSAGES + 5):
                logging.getLogger("bores").warning("x" * (2 * MAXIMUM_CHARACTERS))

        assert len(messages) == MAXIMUM_MESSAGES + 1
        assert len(messages[0]) == MAXIMUM_CHARACTERS
        assert messages[-1] == "and 5 more messages"

    def test_nothing_is_kept_after_the_block(self) -> None:
        with capture_messages() as messages:
            pass
        logging.getLogger("bores").warning("later")

        assert messages == []
