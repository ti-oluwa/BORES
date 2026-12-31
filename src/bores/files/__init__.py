"""
Writing files safely and locking them across processes.

`files` has the atomic write, the sync of a file or directory, and the retry of an operation that
Windows refuses while another process holds the file. `locks` has `FileLock`, an exclusive lock of
a file that the operating system releases when its holder dies. Neither knows anything of
reservoirs, so the stores in `bores.serde` and the ensemble in `bores.simulation` both use them.
"""
