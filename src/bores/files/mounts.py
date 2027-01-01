"""
Where a file system keeps its locks on one machine.

A lock only keeps out other machines if the file system passes it on to the server. NFS mounted
with `nolock` or `local_lock`, SMB with `nobrl` and sshfs take `flock` without error and keep out
processes of this machine only, so two machines write the same store at once and destroy each
other's data (two writers of 25 appends each kept 26 of 50 entries in a JSON store on NFS v3 with
`nolock`, 1 of 50 in Zarr, with no error for JSON). NFS 4, NFS 3 with its lock service and SMB with
its defaults pass locks on.

Only what is known to be local is reported: a mount this module does not know is taken to keep its
locks, and when the mounts cannot be listed nothing is reported at all.
"""

import functools
import os
import sys
import typing
from pathlib import Path

__all__ = [
    "Mount",
    "find_mount",
    "get_local_locks_reason",
    "has_local_locks_only",
    "is_on_network",
    "is_on_smb",
    "list_mounts",
]


class Mount(typing.NamedTuple):
    """A mounted file system."""

    mountpoint: str
    """The directory it is mounted on."""

    fstype: str
    """Its type, as the system names it (`nfs4`, `cifs`, `fuse.sshfs`)."""

    options: tuple[str, ...]
    """The options it was mounted with (`nolock`, `local_lock=flock`)."""


NFS_TYPES = frozenset({"nfs", "nfs4"})
"""Types of NFS mounts on Linux and macOS."""

SMB_TYPES = frozenset({"cifs", "smb3"})
"""Types of SMB mounts on Linux."""

SSHFS_TYPES = frozenset({"fuse.sshfs", "sshfs"})
"""Types of sshfs mounts: sshfs takes `flock` and keeps it on the machine."""

NETWORK_TYPES = (
    NFS_TYPES
    | SMB_TYPES
    | SSHFS_TYPES
    | frozenset({
        "smbfs",
        "afpfs",
        "webdav",
        "9p",
        "afs",
        "ceph",
        "fuse.ceph",
        "fuse.glusterfs",
        "glusterfs",
        "lustre",
        "gpfs",
        "beegfs",
    })
)
"""Types of file systems that more than one machine can mount, as Linux and macOS name them."""

LOCAL_NFS_OPTIONS = frozenset({
    "nolock",
    "nolocks",
    "locallocks",
    "local_lock=flock",
    "local_lock=all",
})
"""NFS options that keep locks on the machine (`nolock` and `local_lock` on Linux, `nolocks` and
`locallocks` on macOS). Facts of the NFS clients."""

LOCAL_SMB_OPTIONS = frozenset({"nobrl"})
"""SMB option that keeps byte-range locks, and so `flock`, on the machine."""


def list_mounts() -> list[Mount]:
    """
    Lists the mounted file systems, or nothing if the system cannot say.

    :returns: The mounts, in the order the system lists them.
    """
    try:
        import psutil

        partitions = psutil.disk_partitions(all=True)
    except Exception:
        return []
    return [
        Mount(
            mountpoint=partition.mountpoint,
            fstype=partition.fstype,
            options=tuple(option for option in partition.opts.split(",") if option),
        )
        for partition in partitions
    ]


def find_mount(path: Path, *, mounts: typing.Sequence[Mount] | None = None) -> Mount | None:
    """
    Finds the mount that holds a path: the one with the longest mount point that contains the path
    after links are followed. Of two mounts on one point the last wins, as it covers the first.

    :param path: A file or directory, which need not exist.
    :param mounts: The mounts. `None` lists them.
    :returns: The mount, `None` if there is none that holds the path.
    """
    mounts = list_mounts() if mounts is None else mounts
    target = os.path.realpath(path)
    best: Mount | None = None
    for mount in mounts:
        point = mount.mountpoint
        if target != point and not target.startswith(point.rstrip(os.sep) + os.sep):
            continue
        if best is None or len(point) >= len(best.mountpoint):
            best = mount
    return best


def _describe(mount: Mount) -> str | None:
    """Why the locks of a mount stay on the machine, `None` if they do not or it is not known."""
    options = set(mount.options)
    if mount.fstype in NFS_TYPES:
        found = sorted(options & LOCAL_NFS_OPTIONS)
        if found:
            return f"NFS mounted with {', '.join(found)}"
    elif mount.fstype in SMB_TYPES:
        found = sorted(options & LOCAL_SMB_OPTIONS)
        if found:
            return f"SMB mounted with {', '.join(found)}"
    elif mount.fstype in SSHFS_TYPES:
        return "sshfs"
    return None


@functools.lru_cache(maxsize=256)
def _get_directory_reason(directory: str) -> str | None:
    """The answer of `get_local_locks_reason` for a directory, kept since it lists the mounts."""
    mount = find_mount(Path(directory))
    if mount is None:
        return None
    reason = _describe(mount)
    if reason is None:
        return None
    return f"{directory} is on {mount.mountpoint} ({reason})"


def get_local_locks_reason(path: Path, *, platform: str = sys.platform) -> str | None:
    """
    Says why the locks on a path keep out only this machine.

    Windows has no such mount: its network drives pass byte-range locks to the server, so nothing
    is reported there. Where the mounts cannot be listed nothing is reported either.

    :param path: A file or directory, which need not exist.
    :param platform: `sys.platform` of the machine.
    :returns: A phrase naming the mount and its type or option, `None` if the locks are shared or
        not known to be local. The answer is kept for each directory.
    """
    if platform == "win32":
        return None
    try:
        return _get_directory_reason(os.path.dirname(os.path.realpath(path)))
    except Exception:
        return None


def has_local_locks_only(path: Path, *, platform: str = sys.platform) -> bool:
    """
    Whether locks on a path keep out only processes of this machine.

    :param path: A file or directory, which need not exist.
    :param platform: `sys.platform` of the machine.
    """
    return get_local_locks_reason(path, platform=platform) is not None


def is_on_smb(path: Path, *, platform: str = sys.platform) -> bool:
    """
    Whether a path is on an SMB mount. Like Windows, an SMB server refuses to rename a directory
    that has a file open (a Zarr `dump` failed with `PermissionError` while one chunk was open), so
    the code that retries on Windows retries there too.

    :param path: A file or directory, which need not exist.
    :param platform: `sys.platform` of the machine.
    """
    if platform == "win32":
        return False
    try:
        mount = find_mount(Path(os.path.dirname(os.path.realpath(path))))
    except Exception:
        return False
    return mount is not None and mount.fstype in SMB_TYPES


def is_on_network(path: Path, *, platform: str = sys.platform) -> bool:
    """
    Whether a path is on a file system that other machines can mount, whether or not its locks
    reach them. On Windows that is a UNC path or a mapped network drive.

    :param path: A file or directory, which need not exist.
    :param platform: `sys.platform` of the machine.
    :returns: `False` also where the system cannot say.
    """
    try:
        target = os.path.realpath(path)
        if platform == "win32":
            if target.startswith("\\\\"):
                return True
            import ctypes

            drive = os.path.splitdrive(target)[0]
            kernel32: typing.Any = ctypes.windll.kernel32  # type: ignore[attr-defined]
            # 4 is `DRIVE_REMOTE`
            return kernel32.GetDriveTypeW(drive + "\\") == 4
        mount = find_mount(Path(os.path.dirname(target)))
    except Exception:
        return False
    return mount is not None and mount.fstype in NETWORK_TYPES
