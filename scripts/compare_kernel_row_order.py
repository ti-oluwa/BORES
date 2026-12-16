"""
Compares the order in which the compiled well resolution kernel hands wells to threads, in one run.

Run from the repository root:

    python scripts/compare_kernel_row_order.py
    python scripts/compare_kernel_row_order.py --wells 400,1600 --threads 1,4,8

With static scheduling every thread gets one block of consecutive wells from the order the kernel
is given. This script times two orders against each other, in the same process, taking turns:

- natural: the wells in the order they are stored, so each thread works on wells that sit next to
  each other in the per-connection arrays
- dealt: the wells dealt out from costliest to cheapest, one to each block in turn, which is what
  the kernel does now. For wells that cost the same this gives neighbouring wells to different
  threads, so threads write to the same cache lines.

Next to each time are the page faults and context switches the whole process made per pass, which
show whether the time goes to the operating system. A ratio above 1 means the natural order is
faster. Never compare numbers from different runs.
"""

import argparse
import os
import sys
import time

try:
    import resource
except ImportError:  # Not available on Windows.
    resource = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numba
import numpy as np
from benchmark_well_resolution import build_fluids, build_system  # type: ignore[import-not-found]

from bores.precision import with_precision
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.resolution import compiled
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells

CONNECTIONS = 10


def natural_order(*, rows, relative_costs, thread_count, chunk_size):
    """Returns the rows in the order the wells are stored."""
    return np.sort(rows)


class Variants:
    """Swaps the order the compiled pass uses, and times the kernel."""

    def __init__(self):
        self.dealt = compiled.order_wells_for_threads
        self.chosen = self.dealt
        self.kernel = compiled.resolve_wells_kernel
        self.wall = 0.0
        self.faults = 0
        self.switches = 0

    def __enter__(self):
        def timed(**kwargs):
            before = resource.getrusage(resource.RUSAGE_SELF) if resource else None
            start = time.perf_counter()
            self.kernel(**kwargs)
            self.wall += time.perf_counter() - start
            if before is not None and resource is not None:
                after = resource.getrusage(resource.RUSAGE_SELF)
                self.faults += after.ru_minflt - before.ru_minflt
                self.switches += (after.ru_nvcsw - before.ru_nvcsw) + (
                    after.ru_nivcsw - before.ru_nivcsw
                )

        compiled.resolve_wells_kernel = timed
        return self

    def __exit__(self, *exc):
        compiled.resolve_wells_kernel = self.kernel
        compiled.order_wells_for_threads = self.dealt

    def time(self, order, run):
        """Returns the wall time, page faults and context switches of one pass with `order`."""
        compiled.order_wells_for_threads = order
        self.wall, self.faults, self.switches = 0.0, 0, 0
        run()
        return self.wall, self.faults, self.switches


def compare(*, n_wells, mode, tubing, repeat):
    """Returns the best natural and dealt results, each a wall time, faults and switches."""
    system, workspace = build_system(n_wells=n_wells, n_connections=CONNECTIONS)
    fluids = build_fluids(n_connections=CONNECTIONS)
    spec = WellControlSpec(connection_pressure_mode=mode, parallel_chunk_size=0)

    def run():
        resolve_wells(
            compiled_system=system,
            workspace=workspace,
            spec=spec,
            get_tubing_performance=lambda row: tubing,
            get_connection_fluids=lambda row: fluids,
        )

    with Variants() as variants:
        for order in (natural_order, variants.dealt):
            variants.time(order, run)
        best = {"natural": (float("inf"), 0, 0), "dealt": (float("inf"), 0, 0)}
        for round_index in range(repeat):
            orders = (
                (("natural", natural_order), ("dealt", variants.dealt))
                if round_index % 2 == 0
                else (("dealt", variants.dealt), ("natural", natural_order))
            )
            for name, order in orders:
                result = variants.time(order, run)
                best[name] = min(best[name], result)
    return best["natural"], best["dealt"]


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--wells", default="400,1600", help="Comma separated")
    parser.add_argument("--threads", default=None, help="Comma separated, e.g. 1,4,8")
    parser.add_argument("--repeat", type=int, default=20)
    arguments = parser.parse_args()
    maximum = numba.get_num_threads()
    thread_counts = (
        [int(value) for value in arguments.threads.split(",")]
        if arguments.threads
        else sorted({1, 4, maximum})
    )
    thread_counts = [count for count in thread_counts if count <= maximum]
    well_counts = [int(value) for value in arguments.wells.split(",")]

    cases: list[tuple[str, ConnectionPressureMode, WellBoreModel | None]] = [
        ("uniform pressure", ConnectionPressureMode.UNIFORM_BHP, None),
        (
            "beggs and brill",
            ConnectionPressureMode.HYDRAULIC,
            beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
        ),
    ]
    with with_precision(np.float32):
        print("warming up (the first compiled call compiles, which takes a minute or two)...")
        numba.set_num_threads(maximum)
        compare(n_wells=20, mode=ConnectionPressureMode.UNIFORM_BHP, tubing=None, repeat=1)
        threading_layer = numba.threading_layer()  # type: ignore[attr-defined]
        print(f"\nkernel ms, wells under BHP control, threading layer {threading_layer}")
        print(
            f"{'case':<18}{'wells':>6}{'threads':>8}{'natural':>9}{'dealt':>8}{'ratio':>7}"
            f"{'faults n/d':>14}{'switches n/d':>15}"
        )
        for name, mode, tubing in cases:
            for n_wells in well_counts:
                for count in thread_counts:
                    numba.set_num_threads(count)
                    natural, dealt = compare(
                        n_wells=n_wells, mode=mode, tubing=tubing, repeat=arguments.repeat
                    )
                    print(
                        f"{name:<18}{n_wells:>6}{count:>8}{natural[0] * 1e3:>9.2f}"
                        f"{dealt[0] * 1e3:>8.2f}{dealt[0] / natural[0]:>7.2f}"
                        f"{f'{natural[1]}/{dealt[1]}':>14}{f'{natural[2]}/{dealt[2]}':>15}"
                    )


if __name__ == "__main__":
    main()
