"""Tests for `bores.filesystem.mounts`."""

from pathlib import Path

import pytest

from bores.filesystem import mounts
from bores.filesystem.mounts import (
    Mount,
    find_mount,
    get_local_locks_reason,
    has_local_locks_only,
)

ROOT = Mount(mountpoint="/", fstype="ext4", options=("rw",))


def make_mount(fstype: str, *options: str, point: str = "/data") -> Mount:
    return Mount(mountpoint=point, fstype=fstype, options=tuple(options))


class TestFindMount:
    """A path belongs to the mount with the longest mount point above it."""

    def test_the_longest_mount_point_wins(self) -> None:
        inner = make_mount("nfs4", point="/data/share")
        outer = make_mount("ext4", point="/data")
        assert find_mount(Path("/data/share/a/b.json"), mounts=[ROOT, outer, inner]) is inner
        assert find_mount(Path("/data/other"), mounts=[ROOT, outer, inner]) is outer

    def test_a_mount_point_that_only_shares_a_prefix_does_not_hold_the_path(self) -> None:
        assert find_mount(Path("/database/a"), mounts=[ROOT, make_mount("nfs4")]) is ROOT

    def test_the_last_of_two_mounts_on_one_point_covers_the_first(self) -> None:
        first = make_mount("ext4")
        second = make_mount("nfs4", "nolock")
        assert find_mount(Path("/data/a"), mounts=[ROOT, first, second]) is second

    def test_a_link_is_followed(self, tmp_path: Path) -> None:
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "link").symlink_to(real)
        inner = make_mount("cifs", point=str(real))
        assert find_mount(tmp_path / "link" / "a", mounts=[ROOT, inner]) is inner


class TestLocalLocks:
    """Which mounts take `flock` and keep it on this machine."""

    @pytest.mark.parametrize(
        ("mount", "named"),
        [
            (make_mount("nfs", "rw", "vers=3", "nolock"), "nolock"),
            (make_mount("nfs4", "rw", "local_lock=flock"), "local_lock=flock"),
            (make_mount("nfs4", "rw", "local_lock=all"), "local_lock=all"),
            (make_mount("cifs", "rw", "nobrl"), "nobrl"),
            (make_mount("smb3", "rw", "nobrl"), "nobrl"),
            (make_mount("fuse.sshfs", "rw"), "sshfs"),
        ],
    )
    def test_a_mount_that_keeps_its_locks_is_named(
        self, mount: Mount, named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        point = make_mount(mount.fstype, *mount.options, point=str(tmp_path))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [ROOT, point])
        reason = get_local_locks_reason(tmp_path / "data.json")
        assert reason is not None
        assert named in reason
        assert str(tmp_path) in reason
        assert has_local_locks_only(tmp_path / "data.json")

    @pytest.mark.parametrize(
        "mount",
        [
            make_mount("nfs4", "rw", "vers=4.2"),
            make_mount("nfs", "rw", "vers=3", "local_lock=none"),
            make_mount("cifs", "rw", "vers=3.1.1"),
            make_mount("ext4", "rw"),
            make_mount("fuse.somethingelse", "rw"),
        ],
    )
    def test_a_mount_that_passes_locks_on_or_is_not_known_is_not_reported(
        self, mount: Mount, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        point = make_mount(mount.fstype, *mount.options, point=str(tmp_path))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [ROOT, point])
        assert not has_local_locks_only(tmp_path / "data.json")

    def test_windows_is_never_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        point = make_mount("cifs", "nobrl", point=str(tmp_path))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [point])
        assert not has_local_locks_only(tmp_path / "a", platform="win32")

    def test_mounts_that_cannot_be_listed_report_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail() -> list[Mount]:
            raise OSError("no /proc")

        monkeypatch.setattr(mounts, "list_mounts", fail)
        assert not has_local_locks_only(tmp_path / "a")
