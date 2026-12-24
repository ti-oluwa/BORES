"""
What it costs a member to write its model states: the time of each state in the run's own thread and
the most resident memory the process reaches, with the states off, only made, and written.

A member makes a state every few steps and hands it to a `StateWriter`, which writes it from a
thread of its own. Each mode runs in a fresh process, so that the peak memory is its own. The state
is synthetic, of the size of Norne (113,344 cells, 17 arrays of them, 15.4 MB in double precision),
so no data files are needed. Run it from the repository root with
`uv run python scripts/benchmarks/member_states.py`. Pass a number of cells as the first argument for
another size and a number of states as the second.

Target: the time spent in the run's thread, which is what slows the run, is under 5% of the time of
a step of a case of this size.
"""

import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import attrs
import numpy as np

CELLS = 113_344
STATES = 30
MODES = ("off", "make", "zarr", "zarr-inline", "hdf5")
"""`off` makes no state, `make` makes and drops it, the others also write it."""


def scale_state(*, cells: int):
    """A state of the given size, made from the one of a small case: its arrays tiled."""
    from bores.simulation.case.run import run_case
    from tests.simulation.factories import build_case

    state = next(iter(run_case(build_case(), yield_states=True))).state
    reservoir = state.reservoir
    changes = {}
    rng = np.random.default_rng(1)
    for field in attrs.fields(type(reservoir)):
        value = getattr(reservoir, field.name)
        if isinstance(value, np.ndarray) and value.size == 300:
            ramp = np.linspace(0.5, 1.5, cells) * value.mean()
            changes[field.name] = ramp * (1 + 1e-3 * rng.standard_normal(cells))
    return attrs.evolve(state, reservoir=attrs.evolve(reservoir, **changes), wells=None)


def make_next(state, *, step: int):
    """Another state as a step makes one: new arrays, the same shape."""
    reservoir = state.reservoir
    changes = {
        field.name: getattr(reservoir, field.name) * (1 + 1e-6 * step)
        for field in attrs.fields(type(reservoir))
        if isinstance(getattr(reservoir, field.name), np.ndarray)
        and getattr(reservoir, field.name).size == state.reservoir.pressure.size
    }
    return attrs.evolve(state, reservoir=attrs.evolve(reservoir, **changes), step=step)


def run_mode(*, mode: str, cells: int, count: int) -> dict[str, float]:
    """Runs one mode in this process and measures it."""
    from bores.simulation.ensemble.results.states import StateOutput, StateWriter

    base = scale_state(cells=cells)
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    directory = Path(tempfile.mkdtemp(prefix="bores-states-"))
    writer = None
    if mode in ("zarr", "zarr-inline", "hdf5"):
        output = StateOutput(
            format="hdf5" if mode == "hdf5" else "zarr", background_io=mode != "zarr-inline"
        )
        writer = StateWriter(output=output, directory=directory)

    waited = 0.0
    started = time.perf_counter()
    for step in range(count if mode != "off" else 0):
        state = make_next(base, step=step)
        began = time.perf_counter()
        if writer is not None:
            writer.write(state=state)
        waited += time.perf_counter() - began
        del state
    if writer is not None:
        writer.close()
    total = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    return {
        "baseline_mib": baseline,
        "peak_mib": peak,
        "write_wait_ms": 1000 * waited / count,
        "total_ms": 1000 * total / count,
        "disk_mib": size / 2**20 / count,
    }


def main() -> None:
    """Runs each mode in a process of its own and prints a table."""
    arguments = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    cells = int(arguments[0]) if arguments else CELLS
    count = int(arguments[1]) if len(arguments) > 1 else STATES
    if "--child" in sys.argv:
        print(json.dumps(run_mode(mode=sys.argv[-1], cells=cells, count=count)))
        return

    print(f"{cells} cells, {count} states per mode")
    print(
        f"{'mode':<12}{'peak MiB':>10}{'above off':>11}{'wait ms/state':>15}{'disk MiB/state':>16}"
    )
    off_peak = None
    for mode in MODES:
        result = subprocess.run(
            [sys.executable, __file__, str(cells), str(count), "--child", mode],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(result.stdout.strip().splitlines()[-1])
        off_peak = data["peak_mib"] if off_peak is None else off_peak
        print(
            f"{mode:<12}{data['peak_mib']:>10.0f}{data['peak_mib'] - off_peak:>11.0f}"
            f"{data['write_wait_ms']:>15.1f}{data['disk_mib']:>16.2f}"
        )


if __name__ == "__main__":
    main()
