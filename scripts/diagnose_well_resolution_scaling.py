"""
Explains why the compiled well resolution does or does not speed up with more threads.

Run from the repository root:

    python scripts/diagnose_well_resolution_scaling.py
    python scripts/diagnose_well_resolution_scaling.py --wells 800 --threads 1,2,4,8

It prints three tables:

1. The whole pass at each thread count, split into the compiled kernel and everything else
   around it (the "glue", which runs on one thread). If the kernel shrinks with threads but the
   whole pass does not, the glue is the limit.
2. The kernel alone at each thread count, for systems of wells that are all under BHP control,
   all under oil rate control and all under THP control. If the cheap BHP wells scale but the THP
   wells do not, the cost is in what the costlier solves do, such as allocating memory.
3. The whole pass with static and dynamic scheduling of wells across threads.

Setting NUMBA_NRT_STATS=1 also prints how many heap allocations the kernel makes per well.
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
from benchmark_well_resolution import (  # type: ignore[import-not-found]
    build_fluids,
    build_system,
    run,
)

from bores.precision import with_precision
from bores.wells.compile import ProducerControlModeTag
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.resolution import compiled
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec


class KernelTimer:
    """Wraps the compiled kernel so the time spent inside it can be read afterwards."""

    def __init__(self):
        self.original = compiled.resolve_wells_kernel
        self.elapsed = 0.0

    def __enter__(self):
        def timed(**kwargs):
            start = time.perf_counter()
            self.original(**kwargs)
            self.elapsed += time.perf_counter() - start

        compiled.resolve_wells_kernel = timed
        return self

    def __exit__(self, *exc):
        compiled.resolve_wells_kernel = self.original


def configure(system, *, kind, rate, thp):
    """Puts every well under one kind of control, or a third each for `mixed`."""
    count = len(system.names)
    modes = system.controls.control_modes
    if kind == "bhp":
        modes[:] = ProducerControlModeTag.BHP
    elif kind == "rate":
        modes[:] = ProducerControlModeTag.OIL_RATE
        system.controls.target_rates[:] = 0.7 * rate
    elif kind == "thp":
        modes[:] = ProducerControlModeTag.THP
        system.controls.target_thps[:] = thp
    else:
        third = count // 3
        modes[:] = ProducerControlModeTag.BHP
        modes[third : 2 * third] = ProducerControlModeTag.OIL_RATE
        system.controls.target_rates[third : 2 * third] = 0.7 * rate
        modes[2 * third :] = ProducerControlModeTag.THP
        system.controls.target_thps[2 * third :] = thp


def measure(system, workspace, spec, tubing, fluids, *, repeat):
    """Returns the best whole pass and the kernel time of that same pass, in seconds."""
    run(system, workspace, spec, tubing, fluids)
    best = (float("inf"), 0.0)
    for _ in range(repeat):
        with KernelTimer() as timer:
            start = time.perf_counter()
            run(system, workspace, spec, tubing, fluids)
            total = time.perf_counter() - start
        best = min(best, (total, timer.elapsed))
    return best


def count_allocations(system, workspace, spec, tubing, fluids):
    """Counts the heap allocations the kernel makes in one pass, if numba is counting them."""
    from numba.core.runtime import rtsys  # type: ignore[attr-defined]

    original = compiled.resolve_wells_kernel
    counted = {}

    def wrapper(**kwargs):
        before = rtsys.get_allocation_stats()
        original(**kwargs)
        counted["allocations"] = rtsys.get_allocation_stats().alloc - before.alloc

    compiled.resolve_wells_kernel = wrapper
    try:
        run(system, workspace, spec, tubing, fluids)
    finally:
        compiled.resolve_wells_kernel = original
    return counted.get("allocations")


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--wells", type=int, default=400)
    parser.add_argument("--connections", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--threads", default=None, help="Comma separated, e.g. 1,2,4,8")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    arguments = parser.parse_args()

    maximum = numba.get_num_threads()
    thread_counts = (
        [int(value) for value in arguments.threads.split(",")]
        if arguments.threads
        else sorted({1, 2, 4, maximum} | ({8} if maximum >= 8 else set()))
    )
    thread_counts = [count for count in thread_counts if count <= maximum]

    with with_precision(np.dtype(arguments.precision).type):
        system, workspace = build_system(
            n_wells=arguments.wells, n_connections=arguments.connections
        )
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        fluids = build_fluids(n_connections=arguments.connections)
        spec = WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HYDRAULIC)
        run(system, workspace, attrs.evolve(spec, use_compiled_resolution=False), tubing, fluids)
        rate, thp = float(workspace.surface_oil_rates[0]), float(workspace.thps[0])
        numba.set_num_threads(maximum)
        configure(system, kind="mixed", rate=rate, thp=thp)
        print("warming up (the first compiled call compiles, which takes a minute or two)...")
        run(system, workspace, spec, tubing, fluids)

        threading_layer = numba.threading_layer()  # type: ignore[attr-defined]
        print(
            f"\n{arguments.wells} wells x {arguments.connections} connections, "
            f"{os.cpu_count()} logical cpus, numba threads {maximum}, "
            f"threading layer {threading_layer}"
        )

        print("\n1. Whole pass, a third of the wells each under BHP, oil rate and THP control")
        print(f"{'threads':>8}{'total ms':>10}{'kernel ms':>11}{'glue ms':>9}{'kernel x':>10}")
        base_kernel = None
        for count in thread_counts:
            numba.set_num_threads(count)
            total, kernel = measure(
                system, workspace, spec, tubing, fluids, repeat=arguments.repeat
            )
            base_kernel = base_kernel or kernel
            print(
                f"{count:>8}{total * 1e3:>10.2f}{kernel * 1e3:>11.2f}"
                f"{(total - kernel) * 1e3:>9.2f}{base_kernel / kernel:>10.2f}"
            )

        print("\n2. The kernel alone, every well under one kind of control")
        header = "".join(f"{count:>6}t ms" for count in thread_counts)
        print(f"{'control':>10}{header}{'speedup at max':>16}")
        for kind in ("bhp", "rate", "thp"):
            configure(system, kind=kind, rate=rate, thp=thp)
            times = []
            for count in thread_counts:
                numba.set_num_threads(count)
                times.append(
                    measure(system, workspace, spec, tubing, fluids, repeat=arguments.repeat)[1]
                )
            row = "".join(f"{value * 1e3:>9.2f}" for value in times)
            print(f"{kind:>10}{row}{times[0] / times[-1]:>16.2f}")

        configure(system, kind="mixed", rate=rate, thp=thp)
        numba.set_num_threads(thread_counts[-1])
        print(f"\n3. Scheduling at {thread_counts[-1]} threads, the mixed system")
        print(f"{'chunk':>8}{'total ms':>10}{'kernel ms':>11}")
        for chunk in (0, 1, 4):
            candidate = attrs.evolve(spec, parallel_chunk_size=chunk)
            total, kernel = measure(
                system, workspace, candidate, tubing, fluids, repeat=arguments.repeat
            )
            label = "static" if chunk == 0 else str(chunk)
            print(f"{label:>8}{total * 1e3:>10.2f}{kernel * 1e3:>11.2f}")

        if os.environ.get("NUMBA_NRT_STATS") == "1":
            allocations = count_allocations(system, workspace, spec, tubing, fluids)
            print(
                f"\nHeap allocations in the kernel: {allocations} "
                f"({allocations / arguments.wells:.0f} per well)"
            )
        else:
            print("\nSet NUMBA_NRT_STATS=1 to also count heap allocations per well.")


if __name__ == "__main__":
    main()
