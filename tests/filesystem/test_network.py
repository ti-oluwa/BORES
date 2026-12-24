"""
Tests of the locks and stores on real network file systems. They need mounts and a second machine,
so they run only when `BORES_NETWORK_DIRECTORIES` is set. `scripts/docker/network/run.sh` sets
everything up. See `tests/README.md`.

`BORES_NETWORK_DIRECTORIES` is a comma separated list of `<directory>:<shared|local>`: a directory
on a network file system, and whether its locks reach other machines (`shared`) or stay on the
machine (`local`, such as NFS with `nolock` or SMB with `nobrl`). `BORES_NETWORK_PEER` is the
command that runs another command on the second machine (`ssh client2`). Without it the second
process runs on this machine, which tests the lock but not the network.
"""

import os
import shlex
import subprocess
import sys
import textwrap
import typing
import uuid
from pathlib import Path

import pytest

from bores.errors import FileLockError, ValidationError
from bores.filesystem.locks import FileLock
from bores.filesystem.mounts import has_local_locks_only
from bores.serde.stores.factory import open_store
from bores.simulation.ensemble.results.files import EnsembleOutput
from tests.serde.factories import Sample, make_sample
from tests.simulation.ensemble.factories import make_ensemble

pytestmark = pytest.mark.network

ROOT = Path(__file__).parents[2]


def get_directories(*, kind: str) -> list[Path]:
    """The directories of the environment variable with the given kind of locks."""
    found = []
    for entry in os.environ.get("BORES_NETWORK_DIRECTORIES", "").split(","):
        if entry.strip():
            directory, _, entry_kind = entry.strip().rpartition(":")
            if entry_kind == kind:
                found.append(Path(directory))
    return found


SHARED = get_directories(kind="shared")
LOCAL = get_directories(kind="local")

HOLDER = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from bores.filesystem.locks import FileLock

    lock = FileLock(path=Path(sys.argv[1])).acquire()
    print("ready", flush=True)
    sys.stdin.readline()
    """
)

APPENDER = textwrap.dedent(
    """
    import sys
    from bores.serde.stores.factory import open_store
    from tests.serde.factories import make_sample

    store = open_store(sys.argv[1])
    for step in range(int(sys.argv[2])):
        store.append(make_sample(step=step))
    """
)


def start_on_peer(code: str, *arguments: str) -> subprocess.Popen[str]:
    """Starts a Python program on the other machine, or on this one if there is none."""
    command = [sys.executable, "-c", code, *arguments]
    peer = os.environ.get("BORES_NETWORK_PEER")
    if peer:
        remote = f"cd {shlex.quote(str(ROOT))} && uv run --frozen python -c {shlex.quote(code)} "
        command = [*shlex.split(peer), remote + shlex.join(arguments)]
    return subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT
    )


def make_directory(parent: Path) -> Path:
    """A new directory on the mount, which the test removes with its content."""
    directory = parent / f"bores-{uuid.uuid4().hex[:8]}"
    directory.mkdir()
    return directory


@pytest.fixture
def scratch(request: pytest.FixtureRequest) -> typing.Generator[Path, None, None]:
    directory = make_directory(request.param)
    yield directory
    import shutil

    shutil.rmtree(directory, ignore_errors=True)


class TestMountsAreRecognised:
    """The mount options that keep locks on one machine are found on the real mounts."""

    @pytest.mark.parametrize("directory", LOCAL)
    def test_a_local_lock_mount_is_found(self, directory: Path) -> None:
        assert has_local_locks_only(directory / "a")

    @pytest.mark.parametrize("directory", SHARED)
    def test_a_shared_lock_mount_is_not_reported(self, directory: Path) -> None:
        assert not has_local_locks_only(directory / "a")


@pytest.mark.parametrize("scratch", SHARED, indirect=True)
class TestLocksReachTheOtherMachine:
    """A lock held on one machine keeps the other out."""

    def test_the_lock_of_the_other_machine_is_refused_and_named(self, scratch: Path) -> None:
        holder = start_on_peer(HOLDER, str(scratch / "a.lock"))
        try:
            assert typing.cast(typing.IO[str], holder.stdout).readline().strip() == "ready"
            with pytest.raises(FileLockError):
                FileLock(path=scratch / "a.lock").acquire(wait=0)
        finally:
            holder.kill()
            holder.wait()
        assert FileLock(path=scratch / "a.lock").acquire(wait=30).is_held


@pytest.mark.parametrize("scratch", SHARED, indirect=True)
class TestStoresOfTwoMachines:
    """Appends of both machines to one store take turns, and none is lost."""

    @pytest.mark.parametrize("extension", [".json", ".h5", ".zarr"])
    def test_no_entry_is_lost(self, scratch: Path, extension: str) -> None:
        path = scratch / f"data{extension}"
        peer = start_on_peer(APPENDER, str(path), "25")
        for step in range(25):
            open_store(path).append(make_sample(step=step))
        peer.wait(timeout=600)
        assert open_store(path).count() == 50
        assert len(list(open_store(path).load(Sample))) == 50


@pytest.mark.parametrize("scratch", LOCAL, indirect=True)
class TestResultsDirectoryOnALocalLockMount:
    """Two machines could both hold the directory, so it is refused."""

    def test_the_ensemble_is_refused_and_the_mount_named(self, scratch: Path) -> None:
        from tests.simulation.factories import drain

        with pytest.raises(ValidationError, match="cannot be shared by machines"):
            drain(make_ensemble("a", output=EnsembleOutput(directory=scratch / "results")))
