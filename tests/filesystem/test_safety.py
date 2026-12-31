"""Tests for `bores.filesystem.safety`."""

import os
import sys
from pathlib import Path

import pytest

from bores.errors import UnsafePathError, ValidationError
from bores.filesystem.safety import (
    check_name,
    join_below,
    open_binary_file_for_update,
    open_new_binary_file,
    open_new_text_file,
)

needs_links = pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")


class TestCheckName:
    """A name is one path component, free of what a log, a terminal or a glob pattern acts on."""

    @pytest.mark.parametrize("name", ["a", "summary.json", "run 1", "état", "a.b.c", ".hidden"])
    def test_a_file_name_is_accepted(self, name: str) -> None:
        assert check_name(name, what="name") == name

    @pytest.mark.parametrize(
        "name",
        [
            "",
            ".",
            "..",
            "a/b",
            "a\\b",
            "a\x00b",
            "a\nb",
            "a\rb",
            "a\x1bb",
            "a\x85b",
            "a\u2028b",
            "run[1]",
            "run]",
            "x" * 256,
            "é" * 128,
            None,
            3,
        ],
    )
    def test_a_name_that_is_not_one_component_is_refused(self, name: object) -> None:
        with pytest.raises(ValidationError, match="name"):
            check_name(name, what="name")


@needs_links
class TestJoinBelow:
    """A path below a directory is made only through real directories."""

    def test_missing_components_are_fine(self, tmp_path: Path) -> None:
        assert join_below(tmp_path, "members", "a", "x") == tmp_path / "members" / "a" / "x"

    @pytest.mark.parametrize("depth", [1, 2])
    def test_a_link_on_the_way_is_refused(self, tmp_path: Path, depth: int) -> None:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        root = tmp_path / "root"
        (root / "members").mkdir(parents=True)
        if depth == 1:
            (root / "members").rmdir()
            (root / "members").symlink_to(elsewhere)
        else:
            (root / "members" / "a").symlink_to(elsewhere)
        with pytest.raises(UnsafePathError, match="symbolic link"):
            join_below(root, "members", "a")

    def test_a_dangling_link_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "a").symlink_to(tmp_path / "nowhere")
        with pytest.raises(UnsafePathError):
            join_below(tmp_path, "a")

    def test_the_root_may_be_a_link(self, tmp_path: Path) -> None:
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)
        assert join_below(link, "members") == link / "members"

    def test_a_name_that_is_not_a_name_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            join_below(tmp_path, "..")

    def test_the_refusal_is_not_taken_for_a_damaged_file(self) -> None:
        assert not issubclass(UnsafePathError, (ValueError, OSError))


class TestOpenNewFile:
    """A file is made, never an existing one or what a link points to."""

    def test_a_new_file_is_written(self, tmp_path: Path) -> None:
        with open_new_text_file(tmp_path / "a.txt", encoding="utf-8") as file:
            file.write("hello")
        assert (tmp_path / "a.txt").read_text() == "hello"

    def test_an_existing_file_is_refused_and_left_alone(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("keep")
        with pytest.raises(FileExistsError):
            open_new_binary_file(tmp_path / "a.txt")
        assert (tmp_path / "a.txt").read_text() == "keep"

    @needs_links
    @pytest.mark.parametrize("target", ["file", "nowhere"])
    def test_a_link_is_refused_and_its_target_is_not_made_or_changed(
        self, tmp_path: Path, target: str
    ) -> None:
        victim = tmp_path / target
        if target == "file":
            victim.write_text("keep")
        (tmp_path / "a.txt").symlink_to(victim)
        with pytest.raises(OSError):
            open_new_binary_file(tmp_path / "a.txt")
        assert (victim.read_text() == "keep") if target == "file" else not victim.exists()

    def test_the_file_follows_the_umask(self, tmp_path: Path) -> None:
        if sys.platform == "win32":
            pytest.skip("Windows has no modes")
        previous = os.umask(0o022)
        try:
            open_new_binary_file(tmp_path / "a.txt").close()
        finally:
            os.umask(previous)
        assert (tmp_path / "a.txt").stat().st_mode & 0o777 == 0o644


class TestOpenBinaryFileForUpdate:
    """A file is kept as it is, made if it is not there, and never reached through a link."""

    def test_an_existing_file_keeps_its_content_and_can_be_cut(self, tmp_path: Path) -> None:
        (tmp_path / "a.bin").write_bytes(b"abcdef")
        with open_binary_file_for_update(tmp_path / "a.bin") as file:
            assert file.read(2) == b"ab"
            file.truncate(3)
        assert (tmp_path / "a.bin").read_bytes() == b"abc"

    def test_a_missing_file_is_made(self, tmp_path: Path) -> None:
        open_binary_file_for_update(tmp_path / "a.bin").close()
        assert (tmp_path / "a.bin").read_bytes() == b""

    @needs_links
    def test_a_link_is_refused_and_its_target_is_left_alone(self, tmp_path: Path) -> None:
        (tmp_path / "target").write_bytes(b"keep")
        (tmp_path / "a.bin").symlink_to(tmp_path / "target")
        with pytest.raises(OSError):
            open_binary_file_for_update(tmp_path / "a.bin")
        assert (tmp_path / "target").read_bytes() == b"keep"
