"""
Runs the compiled well resolution kernel in a loop for a while, so a profiler has something steady
to look at.

Run from the repository root, and put the profiler in front of it. On Linux, with `perf`:

    perf stat -e context-switches,cpu-migrations,page-faults \\
        python scripts/stress_kernel.py --threads 8 --seconds 10
    perf record -g -F 499 -o /tmp/kernel.perf \\
        python scripts/stress_kernel.py --threads 8 --seconds 10
    perf report -i /tmp/kernel.perf --stdio --no-children | head -80

and to count what the operating system is asked to do, by kind of call:

    strace -f -c -o /tmp/kernel.strace \\
        python scripts/stress_kernel.py --threads 8 --seconds 5
    head -20 /tmp/kernel.strace

`perf` usually needs `sudo sysctl kernel.perf_event_paranoid=1` first, or to be run with `sudo`.
Run each with `--threads 1` as well. What matters is what appears only with several threads. A lot
of `futex` calls, or time in functions with `lock`, `mutex`, `wait` or `spin` in the name, means the
threads are waiting for each other, and the callers in the `perf` report say what they wait on.
Time in `malloc`, `free` or `arena` names points at the memory allocator, and in `PyGILState` or
`PyEval` names at the Python interpreter lock.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numba
import numpy as np
from benchmark_well_resolution import build_fluids, build_system  # type: ignore[import-not-found]

from bores.precision import with_precision
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--wells", type=int, default=1600)
    parser.add_argument("--connections", type=int, default=10)
    parser.add_argument("--threads", type=int, default=numba.get_num_threads())
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--case", choices=("uniform", "beggs"), default="uniform")
    arguments = parser.parse_args()

    if arguments.case == "uniform":
        mode, tubing = ConnectionPressureMode.UNIFORM_BHP, None
    else:
        mode = ConnectionPressureMode.HYDRAULIC
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)

    with with_precision(np.float32):
        system, workspace = build_system(
            n_wells=arguments.wells, n_connections=arguments.connections
        )
        fluids = build_fluids(n_connections=arguments.connections)
        spec = WellControlSpec(connection_pressure_mode=mode)

        def run():
            resolve_wells(
                compiled_system=system,
                workspace=workspace,
                spec=spec,
                get_tubing_performance=lambda row: tubing,
                get_connection_fluids=lambda row: fluids,
            )

        numba.set_num_threads(numba.get_num_threads())
        run()
        numba.set_num_threads(arguments.threads)
        threading_layer = numba.threading_layer()  # type: ignore[attr-defined]
        print(
            f"{arguments.wells} wells, {arguments.threads} threads, {arguments.case}, "
            f"threading layer {threading_layer}, for {arguments.seconds:g} s"
        )
        passes = 0
        start = time.perf_counter()
        while time.perf_counter() - start < arguments.seconds:
            run()
            passes += 1
        elapsed = time.perf_counter() - start
        print(f"{passes} passes, {passes / elapsed:.1f} passes per second")


if __name__ == "__main__":
    main()
