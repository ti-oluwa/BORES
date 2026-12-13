"""
Finds what stops a numba parallel loop from speeding up with more threads on this machine.

It times five small parallel loops that each isolate one mechanism, at each thread count, and
needs nothing from the rest of the repository except `bores.wells.resolution.unowned`:

    python scripts/diagnose_numba_scaling.py
    python scripts/diagnose_numba_scaling.py --threads 1,2,4,8

1. arithmetic: nothing but arithmetic. This is the baseline. If it does not speed up with threads,
   the machine or its scheduling is the limit and no change to the code can fix it.
2. allocation: every iteration allocates and drops many small arrays.
3. shared slices: every iteration slices arrays that all threads share and passes the slices through
   many function calls.
4. unowned slices: the same, with slices that have no reference count.
5. adjacent writes: every iteration writes to its own few numbers, which sit next to the numbers
   other iterations write to, against the same writes spread a cache line apart.

A speedup near the thread count is good. Compare each row with the arithmetic row.
"""

import argparse
import collections
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numba
import numpy as np

from bores.wells.resolution.unowned import unowned_slice

ITERATIONS = 4000
WIDTH = 10

Workspace = collections.namedtuple("Workspace", ["first", "second", "third"])


@numba.njit(inline="never")
def combine(workspace, index):
    return (
        workspace.first[index] * workspace.second[index]
        + workspace.third[index]
        + math.sqrt(workspace.first[index] + 1.0)
    )


@numba.njit(parallel=True)
def arithmetic(out, repeats):
    for k in numba.prange(len(out)):
        total = 0.0
        for j in range(repeats):
            total += math.sin(k + j) * 0.5
        out[k] = total


@numba.njit(parallel=True)
def allocation(out, allocations, repeats):
    for k in numba.prange(len(out)):
        total = 0.0
        for j in range(allocations):
            scratch = np.empty(8)
            scratch[0] = k
            scratch[1] = j
            total += scratch[0] + scratch[1]
        for j in range(repeats):
            total += math.sin(k + j) * 0.5
        out[k] = total


@numba.njit(parallel=True)
def shared_slices(first, second, third, out, calls):
    for k in numba.prange(len(out)):
        start = k * 10
        workspace = (
            first[start : start + 10],
            second[start : start + 10],
            third[start : start + 10],
        )
        view = Workspace(workspace[0], workspace[1], workspace[2])
        total = 0.0
        for j in range(calls):
            total += combine(view, j % 10)
        out[k] = total


@numba.njit(parallel=True)
def unowned_slices(first, second, third, out, calls):
    for k in numba.prange(len(out)):
        start = k * 10
        view = Workspace(
            unowned_slice(array=first, start=start, stop=start + 10),
            unowned_slice(array=second, start=start, stop=start + 10),
            unowned_slice(array=third, start=start, stop=start + 10),
        )
        total = 0.0
        for j in range(calls):
            total += combine(view, j % 10)
        out[k] = total


@numba.njit(parallel=True)
def adjacent_writes(buffer, stride, writes):
    for k in numba.prange(buffer.shape[0] // stride):
        base = k * stride
        for j in range(writes):
            for i in range(10):
                buffer[base + i] = buffer[base + i] * 0.999 + j


def best_time(function, repeat, *arguments):
    function(*arguments)
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        function(*arguments)
        best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--threads", default=None, help="Comma separated, e.g. 1,2,4,8")
    parser.add_argument("--repeat", type=int, default=7)
    arguments = parser.parse_args()
    maximum = numba.get_num_threads()
    thread_counts = (
        [int(value) for value in arguments.threads.split(",")]
        if arguments.threads
        else sorted({1, 2, 4, maximum} | ({8} if maximum >= 8 else set()))
    )
    thread_counts = [count for count in thread_counts if count <= maximum]

    rng = np.random.default_rng(0)
    first, second, third = (rng.random(ITERATIONS * WIDTH) for _ in range(3))
    out = np.zeros(ITERATIONS)
    packed = np.zeros(ITERATIONS * 10)
    padded = np.zeros(ITERATIONS * 16)
    arithmetic(out, 10)
    threading_layer = numba.threading_layer()  # type: ignore[attr-defined]
    print(
        f"{os.cpu_count()} logical cpus, numba threads {maximum}, "
        f"threading layer {threading_layer}"
    )

    experiments = {
        "arithmetic": lambda: best_time(arithmetic, arguments.repeat, out, 4000),
        "allocation (150 per iteration)": lambda: best_time(
            allocation, arguments.repeat, out, 150, 1500
        ),
        "shared slices": lambda: best_time(
            shared_slices, arguments.repeat, first, second, third, out, 6000
        ),
        "unowned slices": lambda: best_time(
            unowned_slices, arguments.repeat, first, second, third, out, 6000
        ),
        "adjacent writes (packed)": lambda: best_time(
            adjacent_writes, arguments.repeat, packed, 10, 2000
        ),
        "adjacent writes (padded)": lambda: best_time(
            adjacent_writes, arguments.repeat, padded, 16, 2000
        ),
    }
    header = "".join(f"{count:>5}t ms" for count in thread_counts)
    print(f"\n{'experiment':<34}{header}{'speedup at max':>16}")
    for name, measure in experiments.items():
        times = []
        for count in thread_counts:
            numba.set_num_threads(count)
            times.append(measure())
        row = "".join(f"{value * 1e3:>8.1f}" for value in times)
        print(f"{name:<34}{row}{times[0] / times[-1]:>16.2f}")


if __name__ == "__main__":
    main()
