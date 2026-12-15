"""
Compares the compiled well resolution kernel with and without reference counts on the arrays it
loops over, in one run, so that nothing outside the code can explain a difference.

Run from the repository root:

    python scripts/compare_kernel_array_views.py
    python scripts/compare_kernel_array_views.py --wells 400,1600 --threads 1,4,8

The kernel entry point hands every array to the parallel loop as a view with no reference count.
This script times that entry point against calling the parallel loop directly with the ordinary
arrays, which have reference counts. Both run the same compiled loop. The two variants take turns
within each case, and the table shows the best time of each, so a change of power mode, battery,
temperature or other work running at the time affects both alike. Never compare these numbers with
numbers from another run, because those can differ by half for reasons that have nothing to do
with the code.

A ratio above 1 means the views are faster.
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
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.resolution import compiled
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells

CONNECTIONS = 10


class Variants:
    """Swaps which function the compiled pass calls, and times it."""

    def __init__(self):
        self.with_views = compiled.resolve_wells_kernel
        self.plain = compiled.resolve_wells_across_threads
        self.elapsed = 0.0
        self.chosen = self.with_views

    def __enter__(self):
        def timed(**kwargs):
            start = time.perf_counter()
            self.chosen(**kwargs)
            self.elapsed += time.perf_counter() - start

        compiled.resolve_wells_kernel = timed
        return self

    def __exit__(self, *exc):
        compiled.resolve_wells_kernel = self.with_views

    def time(self, variant, run):
        """Returns how long the kernel took for one pass using `variant`, in seconds."""
        self.chosen = variant
        self.elapsed = 0.0
        run()
        return self.elapsed


def compare(*, n_wells, mode, tubing, repeat):
    """Returns the best times of the plain arrays and of the views, in seconds."""
    system, workspace = build_system(n_wells=n_wells, n_connections=CONNECTIONS)
    fluids = build_fluids(n_connections=CONNECTIONS)
    spec = WellControlSpec(connection_pressure_mode=mode)

    def run():
        resolve_wells(
            compiled_system=system,
            workspace=workspace,
            spec=spec,
            get_tubing_performance=lambda row: tubing,
            get_connection_fluids=lambda row: fluids,
        )

    with Variants() as variants:
        for variant in (variants.plain, variants.with_views):
            variants.time(variant, run)
        plain = views = float("inf")
        for round_index in range(repeat):
            # Alternate which goes first so that neither always gets the warmer machine.
            order = (
                (variants.plain, variants.with_views)
                if round_index % 2 == 0
                else (variants.with_views, variants.plain)
            )
            for variant in order:
                elapsed = variants.time(variant, run)
                if variant is variants.plain:
                    plain = min(plain, elapsed)
                else:
                    views = min(views, elapsed)
    return plain, views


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
        print(f"{'case':<18}{'wells':>7}{'threads':>9}{'plain':>9}{'views':>9}{'plain/views':>13}")
        for name, mode, tubing in cases:
            for n_wells in well_counts:
                for count in thread_counts:
                    numba.set_num_threads(count)
                    plain, views = compare(
                        n_wells=n_wells, mode=mode, tubing=tubing, repeat=arguments.repeat
                    )
                    print(
                        f"{name:<18}{n_wells:>7}{count:>9}{plain * 1e3:>9.2f}{views * 1e3:>9.2f}"
                        f"{plain / views:>13.2f}"
                    )


if __name__ == "__main__":
    main()
