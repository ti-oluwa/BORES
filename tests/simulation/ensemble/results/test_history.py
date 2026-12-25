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
        def open_full(path: Path, **options: typing.Any) -> typing.IO[str]:
            return FullDisk(open(path, "wb", buffering=0), write_through=True)

        monkeypatch.setattr(history_module, "open_new_text_file", open_full)
        output = EnsembleOutput(directory=tmp_path, history=True, resume=True)
        for resumed in (False, True):
            _, summary = drain(make_ensemble("a", output=output))
            result = summary.results["a"]
            assert result.resumed is resumed
            (warning,) = result.warnings
            assert "ends at step 2" in warning and "no space left" in warning
            assert [report.step for report in result.load_history().steps] == [1, 2]
        assert "ends at step 2" in summary.as_dataframe()["message"][0]


class TestReadHistory:
    """A history file is read line by line, and a line that is not to be trusted is refused."""

    def test_a_line_over_the_limit_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "history.jsonl"
        path.write_text('{"kind": "info", "padding": "' + "x" * 1_000 + '"}\n')
        monkeypatch.setattr(history_module, "MAXIMUM_HISTORY_LINE_BYTES", 100)
        with pytest.raises(ValueError, match="line over"):
            history_module.read_history(path=path, metrics=())

    def test_a_line_nested_too_deeply_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "history.jsonl"
        path.write_text("[" * 100_000 + "]" * 100_000 + "\n")
        with pytest.raises(ValueError, match="nested too deeply"):
            history_module.read_history(path=path, metrics=())
