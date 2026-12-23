"""Tests for `bores.simulation.ensemble.results.history`."""

import errno
import io
import typing
from pathlib import Path

import pytest

import bores.simulation.ensemble.results.history as history_module
from bores.simulation.ensemble.results.files import EnsembleOutput
from tests.simulation.ensemble.factories import make_ensemble
from tests.simulation.factories import drain


class FullDisk(io.TextIOWrapper):
    """A file that has room for a few lines only."""

    room = 3

    def write(self, text: str) -> int:
        self.room -= 1
        if self.room < 0:
            raise OSError(errno.ENOSPC, "no space left")
        return super().write(text)


@pytest.mark.integration
class TestHistoryWriter:
    def test_a_full_disk_ends_the_history_and_the_result_says_where(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def open_full(path: Path, mode: str = "r", **options: typing.Any) -> typing.IO[str]:
            if mode == "r":
                return open(path, mode, **options)
            return FullDisk(open(path, "wb", buffering=0), write_through=True)

        monkeypatch.setattr(history_module, "open", open_full, raising=False)
        output = EnsembleOutput(directory=tmp_path, history=True, resume=True)
        for resumed in (False, True):
            _, summary = drain(make_ensemble("a", output=output))
            result = summary.results["a"]
            assert result.resumed is resumed
            (warning,) = result.warnings
            assert "ends at step 2" in warning and "no space left" in warning
            assert [report.step for report in result.load_history().steps] == [1, 2]
        assert "ends at step 2" in summary.as_dataframe()["message"][0]
