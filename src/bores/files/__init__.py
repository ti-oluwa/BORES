"""
Writing files safely and locking them across processes.

A run that is killed halfway through a write must not leave a broken file behind, and two
processes must not write one file at once. `operations` has the atomic write, the sync of a file
or directory, and the retry of an operation that Windows refuses while another process holds the
file. `locks` has `FileLock`, an exclusive lock that the operating system releases when its holder
dies. `names` and `safety` check names and paths before anything is opened. None of it knows
anything of reservoirs, so the stores in `bores.serde` and the ensemble in `bores.simulation` both
use it.

```python
import tempfile
from pathlib import Path

from bores.files.locks import FileLock
from bores.files.operations import atomic_write

with tempfile.TemporaryDirectory() as folder:
    with FileLock(path=Path(folder) / "results.lock"):
        with atomic_write(Path(folder) / "results.txt", mode="w") as file:
            file.write("done")
```
"""
