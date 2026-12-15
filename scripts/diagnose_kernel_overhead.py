"""
Finds out whether the fixed cost of the compiled well resolution kernel is paid once per call or
once per well.

Run from the repository root:

    python scripts/diagnose_kernel_overhead.py
    python scripts/diagnose_kernel_overhead.py --threads 1,8 --wells 1,16,100,400,1600

It resolves wells that are all under BHP control with uniform connection pressure, which is the
cheapest well there is, and times only the compiled kernel for several numbers of wells, thread
counts and chunk sizes. A chunk size of 0 gives every thread one equal block of wells, and a
chunk size of 1 lets a thread that finishes early take one more well at a time.

Read each column against the number of wells:

- A time that barely changes between 1 well and 1600 wells is a cost paid once per call.
- A time that grows in proportion to the wells, more steeply with more threads, is a cost paid
  once per well.
- Compare the columns for chunk size 0 and chunk size 1 to see what dynamic scheduling costs.

The second table divides the processor time of all threads by the wall time, which is how many
threads were busy on average. With 8 threads, a value near 1 means the threads took turns, as when
they wait for a lock, and a value near 8 means they all ran at once, so a slow kernel is slow
because each thread is slow.

To see whether the threading layer matters, run it once for each layer numba has, for instance
`NUMBA_THREADING_LAYER=omp python scripts/diagnose_kernel_overhead.py`, and again with
`workqueue` and `tbb`.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import attrs
import numba
import numpy as np
from benchmark_well_resolution import build_fluids, build_system  # type: ignore[import-not-found]

from bores.precision import with_precision
from bores.wells.resolution import compiled
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells

CONNECTIONS = 10


class KernelClock:
    """Times the compiled kernel by the clock on the wall and by the processor time of all threads."""

    def __init__(self):
        self.original = compiled.resolve_wells_kernel
        self.wall = 0.0
        self.cpu = 0.0

    def __enter__(self):
        def timed(**kwargs):
            wall, cpu = time.perf_counter(), time.process_time()
            self.original(**kwargs)
            self.wall += time.perf_counter() - wall
            self.cpu += time.process_time() - cpu

        compiled.resolve_wells_kernel = timed
        return self

    def __exit__(self, *exc):
        compiled.resolve_wells_kernel = self.original


def kernel_time(*, n_wells, chunk_size, repeat):
    """Returns the best wall time of the kernel for one pass and the processor time of that pass."""
    system, workspace = build_system(n_wells=n_wells, n_connections=CONNECTIONS)
    fluids = build_fluids(n_connections=CONNECTIONS)
    spec = attrs.evolve(
        WellControlSpec(connection_pressure_mode=ConnectionPressureMode.UNIFORM_BHP),
        parallel_chunk_size=chunk_size,
    )

    def run():
        resolve_wells(
            compiled_system=system,
            workspace=workspace,
            spec=spec,
            get_tubing_performance=lambda row: None,
            get_connection_fluids=lambda row: fluids,
        )

    run()
    best = (float("inf"), 0.0)
    for _ in range(repeat):
        with KernelClock() as clock:
            run()
        best = min(best, (clock.wall, clock.cpu))
    return best


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--wells", default="1,16,100,400,1600", help="Comma separated")
    parser.add_argument("--threads", default=None, help="Comma separated, e.g. 1,4,8")
    parser.add_argument("--repeat", type=int, default=15)
    arguments = parser.parse_args()
    maximum = numba.get_num_threads()
    thread_counts = (
        [int(value) for value in arguments.threads.split(",")]
        if arguments.threads
        else sorted({1, 4, maximum})
    )
    thread_counts = [count for count in thread_counts if count <= maximum]
    well_counts = [int(value) for value in arguments.wells.split(",")]

    with with_precision(np.float32):
        print("warming up (the first compiled call compiles, which takes a minute or two)...")
        numba.set_num_threads(maximum)
        kernel_time(n_wells=20, chunk_size=1, repeat=1)
        threading_layer = numba.threading_layer()  # type: ignore[attr-defined]
        print(f"\nkernel ms, wells under BHP control, threading layer {threading_layer}")
        columns = [(count, chunk) for count in thread_counts for chunk in (0, 1)]
        print(f"{'wells':>7}" + "".join(f"{count:>3}t c{chunk}" for count, chunk in columns))
        cpu_rows = []
        for n_wells in well_counts:
            row = f"{n_wells:>7}"
            cpu_row = f"{n_wells:>7}"
            for count, chunk in columns:
                numba.set_num_threads(count)
                wall, cpu = kernel_time(n_wells=n_wells, chunk_size=chunk, repeat=arguments.repeat)
                row += f"{wall * 1e3:>9.2f}"
                cpu_row += f"{cpu / wall:>9.2f}"
            print(row)
            cpu_rows.append(cpu_row)
        print(
            "\nprocessor time divided by wall time, which is how many threads were busy on average"
        )
        print(f"{'wells':>7}" + "".join(f"{count:>3}t c{chunk}" for count, chunk in columns))
        print("\n".join(cpu_rows))


if __name__ == "__main__":
    main()
