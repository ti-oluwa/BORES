"""Tests for `bores.files.locks`."""

import errno
import importlib
import os
import subprocess
import sys
import textwrap
import threading
import types
import typing
from pathlib import Path

import pytest

from bores.errors import FileLockError, LocalLocksError, UnsafePathError
from bores.files.locks import FileLock

ROOT = Path(__file__).parents[1]

HOLDER = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from bores.files.locks import FileLock

    lock = FileLock(path=Path(sys.argv[1])).acquire()
    print("ready", flush=True)
    sys.stdin.readline()
    """
)


def start_holder(path: Path) -> subprocess.Popen[str]:
    """A process that holds the lock on `path` until its input is closed."""
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=ROOT,
    )
    assert typing.cast(typing.IO[str], holder.stdout).readline().strip() == "ready"
    return holder


def stop_holder(holder: subprocess.Popen[str]) -> None:
    """Kills the process, which is how a crash looks to the lock."""
    holder.kill()
    holder.wait()


def patch_msvcrt(monkeypatch: pytest.MonkeyPatch, module: typing.Any) -> None:
    """Makes `importlib.import_module("msvcrt")` give `module`."""
    find = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *rest: module if name == "msvcrt" else find(name, *rest),
    )


class TestAnotherProcessHoldsTheLock:
    """A lock held by a process of its own is refused, with that process named."""

    @pytest.mark.parametrize("wait", [0, 0.05])
    def test_it_is_refused_with_the_process_id_of_the_holder(
        self, tmp_path: Path, wait: float
    ) -> None:
        path = tmp_path / "locks" / "a.lock"
        holder = start_holder(path)
        try:
            lock = FileLock(path=path)
            with pytest.raises(FileLockError, match=f"process {holder.pid}") as raised:
                lock.acquire(wait=wait)
            assert raised.value.holder == holder.pid
            assert lock.holder == holder.pid
            assert not lock.is_held
        finally:
            stop_holder(holder)

    def test_it_is_a_timeout_error_too(self, tmp_path: Path) -> None:
        holder = start_holder(tmp_path / "a.lock")
        try:
            with pytest.raises(TimeoutError):
                FileLock(path=tmp_path / "a.lock").acquire()
        finally:
            stop_holder(holder)

    def test_a_killed_holder_does_not_block_the_next(self, tmp_path: Path) -> None:
        path = tmp_path / "a.lock"
        stop_holder(start_holder(path))
        assert FileLock(path=path).acquire().is_held

    def test_it_waits_until_the_holder_lets_go(self, tmp_path: Path) -> None:
        path = tmp_path / "a.lock"
        holder = start_holder(path)
        releaser = threading.Timer(0.2, lambda: stop_holder(holder))
        releaser.start()
        try:
            assert FileLock(path=path).acquire(wait=30).is_held
        finally:
            releaser.join()


class TestOneProcessHoldsTheLock:
    """Locks of one process keep each other out, whichever thread or object holds them."""

    def test_a_second_lock_of_the_path_is_refused_until_the_first_is_released(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "a.lock"
        first = FileLock(path=path).acquire()
        with pytest.raises(FileLockError, match="process"):
            FileLock(path=path).acquire(wait=0.01)
        first.release()
        assert FileLock(path=path).acquire().is_held

    def test_a_lock_is_not_acquired_twice_by_the_same_object(self, tmp_path: Path) -> None:
        lock = FileLock(path=tmp_path / "a.lock").acquire()
        with pytest.raises(FileLockError, match="already held"):
            lock.acquire()
        assert lock.is_held

    def test_threads_hold_it_one_at_a_time(self, tmp_path: Path) -> None:
        path = tmp_path / "a.lock"
        inside = 0
        most_inside = 0
        guard = threading.Lock()
        errors: list[BaseException] = []

        def work() -> None:
            nonlocal inside, most_inside
            try:
                for _ in range(20):
                    with FileLock(path=path, wait=60):
                        with guard:
                            inside += 1
                            most_inside = max(most_inside, inside)
                        with guard:
                            inside -= 1
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert errors == []
        assert most_inside == 1

    def test_threads_sharing_one_object_cannot_both_hold_it(self, tmp_path: Path) -> None:
        lock = FileLock(path=tmp_path / "a.lock")
        results: list[bool] = []
        barrier = threading.Barrier(4)

        def take() -> None:
            barrier.wait()
            try:
                lock.acquire()
                results.append(True)
            except FileLockError:
                results.append(False)

        threads = [threading.Thread(target=take) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert sorted(results) == [False, False, False, True]


class TestReleasing:
    """Letting go, and what is left of the lock file."""

    def test_release_is_idempotent_and_needs_no_acquire(self, tmp_path: Path) -> None:
        lock = FileLock(path=tmp_path / "a.lock")
        lock.release()
        lock.acquire()
        lock.release()
        lock.release()
        assert not lock.is_held

    def test_the_lock_file_stays_and_names_the_holder(self, tmp_path: Path) -> None:
        path = tmp_path / "deep" / "a.lock"
        lock = FileLock(path=path).acquire()
        assert lock.holder == os.getpid()
        lock.release()
        assert path.exists()
        assert FileLock(path=path).acquire().is_held

    def test_the_context_manager_releases_on_error(self, tmp_path: Path) -> None:
        lock = FileLock(path=tmp_path / "a.lock")
        with pytest.raises(RuntimeError):
            with lock:
                assert lock.is_held
                raise RuntimeError("boom")
        assert not lock.is_held
        assert FileLock(path=tmp_path / "a.lock").acquire().is_held

    def test_a_holder_is_not_known_before_anyone_held_it(self, tmp_path: Path) -> None:
        assert FileLock(path=tmp_path / "missing.lock").holder is None


class TestWindows:
    """The lock as it is taken on Windows, with a stand-in for its `msvcrt`. Never run on Windows."""

    def test_a_file_system_without_locks_is_warned_about(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def refuse(descriptor: int, mode: int, count: int) -> None:
            raise OSError(errno.ENOSYS, "no locks here")

        patch_msvcrt(monkeypatch, types.SimpleNamespace(LK_NBLCK=2, locking=refuse))
        lock = FileLock(path=tmp_path / "a.lock", platform="win32").acquire()
        assert lock.is_held
        assert "no locks here" in caplog.text

    @pytest.mark.parametrize("refusals", [0, 2])
    def test_it_is_asked_again_while_another_holds_it(
        self, refusals: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[int] = []

        def lock(descriptor: int, mode: int, count: int) -> None:
            asked.append(count)
            if len(asked) <= refusals:
                raise OSError(errno.EACCES, "in use")

        patch_msvcrt(monkeypatch, types.SimpleNamespace(LK_NBLCK=2, locking=lock))
        FileLock(path=tmp_path / "a.lock", platform="win32").acquire(wait=60).release()
        assert len(asked) == refusals + 1


class TestHolderIsReadAfterTheLockedByte:
    """The holder is read from its offset with an unbuffered file, as a locked byte cannot be read."""

    def test_the_process_id_is_found_with_a_host_name_after_it(self, tmp_path: Path) -> None:
        path = tmp_path / "a.lock"
        lock = FileLock(path=path).acquire()
        assert path.read_bytes()[:1] == b"\x00"
        assert path.read_bytes()[1:].decode().startswith(f"{os.getpid()}@")
        assert lock.holder == os.getpid()
        assert lock.holder_host is not None

    def test_the_bytes_before_the_offset_are_never_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "a.lock"
        FileLock(path=path).acquire().release()
        positions: list[int] = []
        real_open = open

        def spy(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            file = real_open(*args, **kwargs)
            read = file.read

            def read_from_offset(*size: typing.Any) -> typing.Any:
                positions.append(file.tell())
                return read(*size)

            file.read = read_from_offset
            return file

        monkeypatch.setattr("builtins.open", spy)
        assert FileLock(path=path).holder == os.getpid()
        assert positions == [1]

    def test_a_holder_on_another_host_is_named_with_it(self, tmp_path: Path) -> None:
        path = tmp_path / "a.lock"
        holder = start_holder(path)
        try:
            raw = path.read_bytes()
            path.write_bytes(raw[:1] + f"{holder.pid}@other-host".encode())
            with pytest.raises(FileLockError, match="on other-host"):
                FileLock(path=path).acquire()
        finally:
            stop_holder(holder)


class TestUnknownLockErrors:
    """Only the answers of a file system without locks let the lock go on, with a warning."""

    @pytest.mark.parametrize("code", [errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL])
    def test_a_file_system_without_locks_is_warned_about(
        self,
        code: int,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import fcntl

        def refuse(descriptor: int, operation: int) -> None:
            raise OSError(code, "no locks here")

        monkeypatch.setattr(fcntl, "flock", refuse)
        assert FileLock(path=tmp_path / "a.lock").acquire().is_held
        assert "cannot be locked" in caplog.text

    @pytest.mark.parametrize("code", [0, None, errno.EIO, errno.ENOENT])
    def test_any_other_error_is_raised_and_nothing_is_held(
        self, code: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import fcntl

        def fail(descriptor: int, operation: int) -> None:
            raise OSError() if code is None else OSError(code, "odd")

        monkeypatch.setattr(fcntl, "flock", fail)
        lock = FileLock(path=tmp_path / "a.lock")
        with pytest.raises(OSError):
            lock.acquire()
        assert not lock.is_held


class TestFileSystemWhereLocksStayOnOneMachine:
    """A lock that keeps out only this machine is warned about, or refused when asked."""

    @staticmethod
    def make_local_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from bores.files import mounts

        point = mounts.Mount(mountpoint=str(tmp_path), fstype="nfs", options=("nolock",))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [point])

    def test_it_warns_once_for_each_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        self.make_local_only(monkeypatch, tmp_path)
        for _ in range(3):
            lock = FileLock(path=tmp_path / "a.lock").acquire()
            assert lock.is_held
            lock.release()
        assert caplog.text.count("cannot keep other machines out") == 1
        assert "nolock" in caplog.text

    def test_it_is_refused_when_asked_and_holds_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.make_local_only(monkeypatch, tmp_path)
        lock = FileLock(path=tmp_path / "a.lock", refuse_local_locks=True)
        with pytest.raises(LocalLocksError, match="nolock"):
            lock.acquire()
        assert not lock.is_held
        monkeypatch.undo()
        assert FileLock(path=tmp_path / "a.lock").acquire().is_held

    def test_a_server_without_a_lock_service_counts_as_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import fcntl

        def refuse(descriptor: int, operation: int) -> None:
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(fcntl, "flock", refuse)
        with pytest.raises(LocalLocksError, match="No locks available"):
            FileLock(path=tmp_path / "a.lock", refuse_local_locks=True).acquire()


needs_links = pytest.mark.skipif(sys.platform == "win32", reason="needs links")


class TestLockFileThatIsNotOne:
    """A path that holds something other than a lock file is refused, and what it holds is left alone."""

    VICTIM = b"important contents, not a lock"

    @pytest.fixture
    def victim(self, tmp_path: Path) -> Path:
        path = tmp_path / "victim.txt"
        path.write_bytes(self.VICTIM)
        return path

    @needs_links
    @pytest.mark.parametrize("kind", ["symlink", "dangling", "hard link", "directory", "large"])
    def test_it_is_refused_and_the_target_is_unchanged(
        self, tmp_path: Path, victim: Path, kind: str
    ) -> None:
        lock_path = tmp_path / "ensemble.lock"
        if kind == "symlink":
            lock_path.symlink_to(victim)
        elif kind == "dangling":
            lock_path.symlink_to(tmp_path / "nowhere")
        elif kind == "hard link":
            os.link(victim, lock_path)
        elif kind == "directory":
            lock_path.mkdir()
        else:
            lock_path.write_bytes(b"x" * 5000)
        with pytest.raises(UnsafePathError, match="not a lock file"):
            FileLock(path=lock_path).acquire()
        assert victim.read_bytes() == self.VICTIM
        assert not (tmp_path / "nowhere").exists()

    def test_the_refusal_is_not_taken_for_a_damaged_file(self) -> None:
        assert not issubclass(UnsafePathError, (ValueError, OSError))

    def test_a_lock_file_an_earlier_holder_left_is_taken(self, tmp_path: Path) -> None:
        FileLock(path=tmp_path / "a.lock").acquire().release()
        lock = FileLock(path=tmp_path / "a.lock").acquire()
        assert lock.holder == os.getpid()

    def test_a_holder_is_shown_with_only_the_characters_of_a_host_name(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "a.lock"
        path.write_bytes(b"\x00" + b"12@evil\x1b[2Khost\n-name")
        assert FileLock(path=path).holder_host == "evil2Khost-name"


class TestRemovingTheLockFile:
    """A lock made to remove its file leaves none, and still keeps everyone else out."""

    def test_release_removes_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "a.lock"
        with FileLock(path=path, remove=True):
            assert path.exists()
        assert not path.exists()
        assert FileLock(path=path).acquire().is_held

    def test_the_file_is_kept_where_other_machines_can_mount_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.files import mounts

        point = mounts.Mount(mountpoint=str(tmp_path), fstype="nfs4", options=("rw",))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [point])
        FileLock(path=tmp_path / "a.lock", remove=True).acquire().release()
        assert (tmp_path / "a.lock").exists()

    def test_the_file_is_kept_where_the_file_system_has_no_locks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import fcntl

        def refuse(descriptor: int, operation: int) -> None:
            raise OSError(errno.ENOSYS, "no locks here")

        monkeypatch.setattr(fcntl, "flock", refuse)
        FileLock(path=tmp_path / "a.lock", remove=True).acquire().release()
        assert (tmp_path / "a.lock").exists()

    @needs_links
    def test_threads_hold_it_one_at_a_time_as_it_is_removed_and_made_again(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "a.lock"
        inside = 0
        most_inside = 0
        guard = threading.Lock()
        errors: list[BaseException] = []

        def work() -> None:
            nonlocal inside, most_inside
            try:
                for _ in range(100):
                    with FileLock(path=path, wait=60, remove=True):
                        with guard:
                            inside += 1
                            most_inside = max(most_inside, inside)
                        with guard:
                            inside -= 1
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert errors == []
        assert most_inside == 1
        assert not path.exists()

    @needs_links
    def test_a_file_removed_as_it_is_opened_is_opened_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "a.lock"
        real_open = os.open
        removed: list[bool] = []

        def open_and_remove(target: typing.Any, *args: typing.Any) -> int:
            descriptor = real_open(target, *args)
            if Path(target) == path and not removed:
                removed.append(True)
                path.unlink()
            return descriptor

        monkeypatch.setattr(os, "open", open_and_remove)
        lock = FileLock(path=path).acquire()
        assert removed
        assert path.exists()
        with pytest.raises(FileLockError):
            FileLock(path=path).acquire()
        lock.release()
