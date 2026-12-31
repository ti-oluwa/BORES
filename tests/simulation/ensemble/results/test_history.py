"""Tests for `bores.simulation.ensemble.results.history`."""

import errno
import io
import types
import typing
from pathlib import Path

import attrs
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


@attrs.define
class Line:
    step: int = 0


class TestHistorySpace:
    """A history ends, as a full disk ends it, when the disk is nearly full."""

    @staticmethod
    def make_writer(path: Path) -> history_module.HistoryWriter:
        writer = history_module.HistoryWriter(path=path)
        writer.file = open(path, "w", encoding="utf-8")
        return writer

    def test_a_disk_with_too_little_room_ends_the_file_with_a_full_disk_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            history_module.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=1024)
        )
        writer = self.make_writer(tmp_path / "history.jsonl")
        writer.write(kind="info", report=types.SimpleNamespace())  # type: ignore[arg-type]
        assert isinstance(writer.error, OSError) and writer.error.errno == errno.ENOSPC
        assert writer.file is None
        assert "must stay free" in (writer.describe_error() or "")

    def test_the_space_is_looked_at_once_in_a_while(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        looks: list[Path] = []

        def disk_usage(path: Path) -> types.SimpleNamespace:
            looks.append(path)
            return types.SimpleNamespace(free=10**12)

        monkeypatch.setattr(history_module.shutil, "disk_usage", disk_usage)
        writer = self.make_writer(tmp_path / "history.jsonl")
        for _ in range(history_module.HISTORY_SPACE_CHECK_LINES + 1):
            writer.write(kind="step", report=Line())  # type: ignore[arg-type]
        assert len(looks) == 2


@pytest.mark.integration
class TestCaseFilesOfMembers:
    def test_each_member_writes_the_plan_into_its_own_directory(self, tmp_path: Path) -> None:
        from bores.outputs.run import OutputPlan

        plan = OutputPlan(directory=tmp_path / "unused", name="RUN", grid=False, initial=False)
        output = EnsembleOutput(directory=tmp_path / "results", case_files=plan)
        _, summary = drain(make_ensemble("a", "b", output=output))
        assert sorted(summary.results) == ["a", "b"]
        for member in ("a", "b"):
            directory = tmp_path / "results" / "members" / member
            assert (directory / "RUN.UNSMRY").exists()
            assert (directory / "RUN.PRT").exists()
        assert not (tmp_path / "unused").exists()
