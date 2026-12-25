"""Tests for `bores.simulation.ensemble.results.files`."""

import os
from pathlib import Path

import pytest

from bores.simulation.ensemble.results.files import read_json


class TestReadJson:
    """A JSON file of a results directory is read only if it is a regular file of a sane size."""

    def test_a_file_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text('{"a": [1, 2]}')
        assert read_json(path=path, maximum_bytes=100) == {"a": [1, 2]}

    def test_a_missing_file_is_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_json(path=tmp_path / "a.json", maximum_bytes=100)

    def test_a_file_over_the_limit_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text('["' + "x" * 100 + '"]')
        with pytest.raises(ValueError, match="over the"):
            read_json(path=path, maximum_bytes=50)

    def test_a_file_nested_too_deeply_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        path.write_text("[" * 100_000 + "]" * 100_000)
        with pytest.raises(ValueError, match="nested too deeply"):
            read_json(path=path, maximum_bytes=10**6)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_pipe_is_refused_and_not_waited_for(self, tmp_path: Path) -> None:
        path = tmp_path / "a.json"
        os.mkfifo(path)
        with pytest.raises(ValueError, match="not a regular file"):
            read_json(path=path, maximum_bytes=100)
