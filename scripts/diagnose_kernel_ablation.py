"""
Finds which part of the compiled well resolution kernel stops it speeding up with threads.

Run from the repository root:

    python scripts/diagnose_kernel_ablation.py
    python scripts/diagnose_kernel_ablation.py --wells 800 --threads 1,4,8

Every case resolves wells that are all under BHP control and times only the compiled kernel, at
each thread count, then prints how much faster the most threads are than one. The cases change
one thing at a time:

- the connection pressure model: no wellbore model with uniform pressure, no wellbore model with
  hydrostatic pressure, and each of the five hydraulics correlations
- how many connections each well has
- whether a surface sample is given, which makes the kernel report a tubing head pressure

Compare the rows. If wells with no wellbore model speed up but wells with a correlation do not,
what stops them is in the wellbore calculation. If nothing speeds up, it is in what the kernel
does around the solve.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numba
import numpy as np
from benchmark_well_resolution import build_fluids, build_system  # type: ignore[import-not-found]
from diagnose_well_resolution_scaling import KernelTimer  # type: ignore[import-not-found]

from bores.precision import with_precision
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.gray import gray_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.hydraulics.woldesemayat_ghajar import woldesemayat_ghajar_wellbore
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells
from tests.wells.test_well_derivatives import SURFACE  # type: ignore[import-not-found]

CORRELATIONS = {
    "homogeneous": homogeneous_wellbore,
    "beggs and brill": beggs_and_brill_wellbore,
    "hagedorn and brown": hagedorn_brown_wellbore,
    "gray": gray_wellbore,
    "woldesemayat and ghajar": woldesemayat_ghajar_wellbore,
}


def kernel_time(*, n_wells, n_connections, mode, tubing, with_sample, repeat):
    """Returns the best time the kernel takes for one pass, in seconds."""
    system, workspace = build_system(n_wells=n_wells, n_connections=n_connections)
    fluids = build_fluids(n_connections=n_connections)
    spec = WellControlSpec(connection_pressure_mode=mode)

    def run():
        resolve_wells(
            compiled_system=system,
            workspace=workspace,
            spec=spec,
            get_tubing_performance=lambda row: tubing,
            get_connection_fluids=lambda row: fluids,
            get_surface_sample=(lambda row: SURFACE) if with_sample else None,
        )

    run()
    best = float("inf")
    for _ in range(repeat):
        with KernelTimer() as timer:
            run()
        best = min(best, timer.elapsed)
    return best


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--wells", type=int, default=400)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--threads", default=None, help="Comma separated, e.g. 1,4,8")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    arguments = parser.parse_args()
    maximum = numba.get_num_threads()
    thread_counts = (
        [int(value) for value in arguments.threads.split(",")]
        if arguments.threads
        else sorted({1, 4, maximum})
    )
    thread_counts = [count for count in thread_counts if count <= maximum]

    beggs = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
    cases: list[tuple[str, int, ConnectionPressureMode, WellBoreModel | None, bool]] = [
        ("uniform pressure, no wellbore", 10, ConnectionPressureMode.UNIFORM_BHP, None, False),
        ("hydrostatic pressure, no wellbore", 10, ConnectionPressureMode.HYDROSTATIC, None, False),
    ]
    for name, factory in CORRELATIONS.items():
        cases.append((
            name,
            10,
            ConnectionPressureMode.HYDRAULIC,
            factory(tubing_inner_diameter=0.25),
            False,
        ))
    for connections in (3, 30):
        cases.append((
            f"beggs and brill, {connections} connections",
            connections,
            ConnectionPressureMode.HYDRAULIC,
            beggs,
            False,
        ))
    cases.append((
        "beggs and brill, with surface sample",
        10,
        ConnectionPressureMode.HYDRAULIC,
        beggs,
        True,
    ))

    with with_precision(np.dtype(arguments.precision).type):
        print("warming up (the first compiled call compiles, which takes a minute or two)...")
        numba.set_num_threads(maximum)
        kernel_time(
            n_wells=20,
            n_connections=10,
            mode=ConnectionPressureMode.UNIFORM_BHP,
            tubing=None,
            with_sample=False,
            repeat=1,
        )
        threading_layer = numba.threading_layer()  # type: ignore[attr-defined]
        print(
            f"\n{arguments.wells} wells under BHP control, {os.cpu_count()} logical cpus, "
            f"threading layer {threading_layer}"
        )
        header = "".join(f"{count:>6}t ms" for count in thread_counts)
        print(f"\n{'case':<40}{header}{'speedup at max':>16}")
        for name, connections, mode, tubing, with_sample in cases:
            times = []
            for count in thread_counts:
                numba.set_num_threads(count)
                times.append(
                    kernel_time(
                        n_wells=arguments.wells,
                        n_connections=connections,
                        mode=mode,
                        tubing=tubing,
                        with_sample=with_sample,
                        repeat=arguments.repeat,
                    )
                )
            row = "".join(f"{value * 1e3:>9.2f}" for value in times)
            print(f"{name:<40}{row}{times[0] / times[-1]:>16.2f}")


if __name__ == "__main__":
    main()
