"""Tests for `bores.outputs.naming`."""

from pathlib import Path

import pytest

from bores.errors import ValidationError
from bores.outputs.naming import CaseFiles, OutputFile, SeparateFile, to_file_text


class TestCaseFiles:
    """The files of a case are named from one base name."""

    @pytest.mark.parametrize("name", ["CASE", "CASE.UNSMRY", "CASE.FSMSPEC", "CASE.S0003"])
    def test_the_base_name_is_taken_from_any_file_of_the_case(self, name: str) -> None:
        assert CaseFiles.from_path(Path("run") / name) == CaseFiles(
            directory=Path("run"), name="CASE"
        )

    def test_extensions_follow_the_kind_and_the_text_form(self, tmp_path: Path) -> None:
        files = CaseFiles(directory=tmp_path, name="CASE")
        assert files.path(OutputFile.UNSMRY).name == "CASE.UNSMRY"
        assert files.path(OutputFile.UNSMRY, formatted=True).name == "CASE.FUNSMRY"
        assert files.step_path(SeparateFile.RESTART, step=12).name == "CASE.X0012"
        assert files.step_path(SeparateFile.SUMMARY, step=1, formatted=True).name == "CASE.A0001"
        with pytest.raises(ValidationError, match="no text form"):
            files.path(OutputFile.ESMRY, formatted=True)

    def test_the_separate_files_that_exist_are_found_in_order_of_their_step(
        self, tmp_path: Path
    ) -> None:
        for step in ("0002", "0001", "0010"):
            (tmp_path / f"CASE.S{step}").write_bytes(b"")
        (tmp_path / "OTHER.S0001").write_bytes(b"")
        found = CaseFiles(directory=tmp_path, name="CASE").separate_steps(SeparateFile.SUMMARY)
        assert [step for step, _ in found] == [1, 2, 10]


class TestFileText:
    """A name goes into a file as printable ASCII."""

    @pytest.mark.parametrize(
        ("name", "text"),
        [
            ("PROD-1", "PROD-1"),
            ("PUÑO-1", "PUNO-1"),
            ("ÉTÉ", "ETE"),
            ("WELL\u4e2d", "WELL?"),
            ("A\tB", "A?B"),
        ],
    )
    def test_a_name_loses_its_marks_and_what_has_no_ascii_letter_becomes_a_question_mark(
        self, name: str, text: str
    ) -> None:
        assert to_file_text(name) == text
