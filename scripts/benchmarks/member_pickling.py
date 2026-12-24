"""
What it costs to send many members built from one large case to worker processes, one pickle each.

A member made with `case.update(...)` shares its arrays with the case in memory, but each member
is pickled on its own, so the grid, the rock and the model are written again for every one. This
measures the size and the time of that, and of reading it back, for 50 to 200 members of one case
the size of Norne (about 45,000 cells), made from a five-spot deck of that size so that no data
files are needed. Run it from the repository root with
`uv run python scripts/benchmarks/member_pickling.py`. Pass a number of cells per side as the first
argument for another size (211 gives 44,521 cells).

The result decides whether a base that is sent once per worker is worth building: it is if sending
costs more than about 5% of the run of a small member, or about a second a member.
"""

import io
import pickle
import sys
import time
import warnings

from bores.simulation.ensemble.members import Member
from tests.factories import build_five_spot_text
from tests.solvers.factories import DECKS, make_tiny_case

COUNTS = (50, 100, 200)
SAMPLES = 5
"""Members actually pickled to measure the time of one. The total is that times the count."""


class Counter(io.RawIOBase):
    """A file that only counts what is written, so that 200 members take no disk."""

    def __init__(self) -> None:
        self.size = 0

    def writable(self) -> bool:
        return True

    def write(self, data: bytes | bytearray | memoryview) -> int:
        self.size += memoryview(data).nbytes
        return memoryview(data).nbytes


def main() -> None:
    warnings.simplefilter("ignore")
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 211
    DECKS["_benchmark"] = lambda: build_five_spot_text(size=size, layers=1)
    started = time.perf_counter()
    case, _, _ = make_tiny_case.__wrapped__(name="_benchmark")
    cells = case.model.reservoir.n_cells
    print(f"case of {cells} cells built in {time.perf_counter() - started:.1f} s")

    members = [
        Member(id=f"m{index}", case=case.update(title=f"m{index}")) for index in range(max(COUNTS))
    ]
    dumps: list[float] = []
    loads: list[float] = []
    sizes: list[int] = []
    for member in members[:SAMPLES]:
        counter = Counter()
        started = time.perf_counter()
        pickle.dump(member, counter, protocol=pickle.HIGHEST_PROTOCOL)  # type: ignore[arg-type]
        dumps.append(time.perf_counter() - started)
        sizes.append(counter.size)
        content = pickle.dumps(member, protocol=pickle.HIGHEST_PROTOCOL)
        started = time.perf_counter()
        pickle.loads(content)
        loads.append(time.perf_counter() - started)
        del content

    dump, load, megabytes = min(dumps), min(loads), max(sizes) / 2**20
    print(f"one member: {megabytes:.1f} MiB, {dump:.2f} s to pickle, {load:.2f} s to read")
    print(f"{'members':>8} {'total size':>12} {'pickling':>10} {'reading':>10} {'per member':>11}")
    for count in COUNTS:
        print(
            f"{count:>8} {count * megabytes / 1024:>9.1f} GiB {count * dump:>8.0f} s "
            f"{count * load:>8.0f} s {dump + load:>9.2f} s"
        )


if __name__ == "__main__":
    main()
