"""
What the linear solves of a run cost on the SPE decks and on synthetic layered models: the share of
the run in the linear solve, the iterations of each solve, the Newton iterations, the cut steps, the
wall time and the peak memory. Run it from the repository root with

    uv run python scripts/benchmarks/linear_solve.py --preconditioner block_ilu0

`--large` adds the 100,800-cell case, `--cases` picks cases by name, `--options` is a JSON object
of `NewtonOptions` fields that replace the deck's own (`'{"linear_options": {"gmres": {"restart": 40}}}'`).
A case runs with the Newton options its deck sets (`TUNING`, such as `LITMAX`) and the fields given on the
command line on top of them. The `direct` column counts the solves that fell through to the sparse LU.
Each case runs in its own process so that its peak memory is its own, and stops at its time limit.
"""

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

SPE_DECKS = {
    "spe1": "data/spe1/SPE1CASE1.DATA",
    "spe3": "data/spe3/SPE3CASE1.DATA",
    "spe9": "data/spe9/SPE9_CP.DATA",
}
"""The deck of each case that comes from one."""

SYNTHETIC_SHAPES = {
    "synthetic_30k": (40, 38, 20),
    "synthetic_100k": (60, 60, 28),
}
"""The cells in `x`, `y` and `z` of each synthetic case: 30,400 and 100,800 cells."""

TIME_LIMITS = {
    "spe1": 120.0,
    "spe3": 120.0,
    "spe9": 300.0,
    "synthetic_30k": 300.0,
    "synthetic_100k": 300.0,
}
"""The seconds of wall time after which each case is stopped."""

SYNTHETIC_DAYS = 720
"""The days a synthetic case is scheduled for."""

PRODUCER_COUNT = 5
"""Producers of a synthetic case, each open through every layer."""

PERMEABILITY_DEVIATION = 2.0
"""The standard deviation of the logarithm of the permeability of a synthetic case."""


def build_synthetic_deck(*, shape: tuple[int, int, int], seed: int = 0) -> str:
    """
    The text of a layered model with the fluids of the first SPE case: log-normal permeability, a
    vertical to horizontal ratio of 0.1, five producers and two gas injectors, each open through
    every layer.

    :param shape: The cells in `x`, `y` and `z`.
    :param seed: The seed of the permeability.
    :returns: The deck.
    """
    nx, ny, nz = shape
    cells = nx * ny * nz
    generator = np.random.default_rng(seed)
    permeability = 100.0 * np.exp(PERMEABILITY_DEVIATION * generator.standard_normal(cells))
    horizontal = " ".join(f"{value:.3f}" for value in permeability)
    vertical = " ".join(f"{0.1 * value:.4f}" for value in permeability)
    base = (ROOT / "data/spe1/SPE1CASE1.DATA").read_text()
    head, _, rest = base.partition("GRID")
    _, _, props = rest.partition("PROPS")
    props, _, _ = props.partition("SUMMARY")
    producers = [
        (nx - 2, ny - 2),
        (nx // 2, ny - 2),
        (nx - 2, ny // 2),
        (nx // 2, ny // 2),
        (nx - 2, 1),
    ][:PRODUCER_COUNT]
    injectors = [(1, 1), (1, ny - 2)]
    welspecs = "\n".join(f"'P{k}' 'G1' {i} {j} 8400 'OIL' /" for k, (i, j) in enumerate(producers))
    welspecs += "\n" + "\n".join(
        f"'I{k}' 'G1' {i} {j} 8335 'GAS' /" for k, (i, j) in enumerate(injectors)
    )
    compdat = "\n".join(
        f"'P{k}' {i} {j} 1 {nz} 'OPEN' 1* 1* 0.5 /" for k, (i, j) in enumerate(producers)
    )
    compdat += "\n" + "\n".join(
        f"'I{k}' {i} {j} 1 {nz} 'OPEN' 1* 1* 0.5 /" for k, (i, j) in enumerate(injectors)
    )
    wconprod = "\n".join(
        f"'P{k}' 'OPEN' 'ORAT' {20000 // PRODUCER_COUNT} 4* 1000 /" for k in range(len(producers))
    )
    wconinje = "\n".join(
        f"'I{k}' 'GAS' 'OPEN' 'RATE' 50000 1* 9014 /" for k in range(len(injectors))
    )
    head = head.replace("DIMENS\n   10 10 3 /", f"DIMENS\n   {nx} {ny} {nz} /")
    head = head.replace("WELLDIMS\n   2 1 1 2 /", "WELLDIMS\n   10 100 1 10 /")
    layer = 100.0 / nz
    return (
        head
        + f"""GRID
INIT
DX
   {cells}*1000 /
DY
   {cells}*1000 /
DZ
   {cells}*{layer:.4f} /
TOPS
   {nx * ny}*8325 /
PORO
   {cells}*0.3 /
PERMX
{horizontal} /
PERMY
{horizontal} /
PERMZ
{vertical} /
PROPS"""
        + props
        + f"""SCHEDULE
DRSDT
 0 /
WELSPECS
{welspecs}
/
COMPDAT
{compdat}
/
WCONPROD
{wconprod}
/
WCONINJE
{wconinje}
/
TSTEP
   {SYNTHETIC_DAYS // 30}*30 /
END
"""
    )


def run_case(*, name: str, options: dict[str, object]) -> dict[str, object]:
    """
    Runs one case in this process.

    :param name: The case, a key of `SPE_DECKS` or `SYNTHETIC_SHAPES`.
    :param options: The keyword arguments of `NewtonOptions` to set.
    :returns: The measurements.
    """
    import attrs

    import bores.solvers.linear.system as linear_system
    from bores.deck import DeckFile
    from bores.profiling import (
        ASSEMBLY,
        LINEAR_ITERATIONS,
        LINEAR_SETUP,
        LINEAR_SOLVE,
        NEWTON_ITERATIONS,
        WELLS,
    )
    from bores.simulation.case.base import SimulationCase
    from bores.simulation.control import RunHandle
    from bores.types import UnitSystem

    warnings.simplefilter("ignore")
    if name in SPE_DECKS:
        path = ROOT / SPE_DECKS[name]
    else:
        directory = Path(tempfile.mkdtemp(prefix="bores_linear_"))
        path = directory / f"{name}.DATA"
        path.write_text(build_synthetic_deck(shape=SYNTHETIC_SHAPES[name]))

    case = SimulationCase.from_deck(
        DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD),
        temperature=200.0,
    )
    handle = RunHandle()
    limit = TIME_LIMITS[name]
    started = time.perf_counter()

    import bores.simulation.case.run as case_run

    original = case_run.solve_timestep

    def watched(*, workspace, **arguments):  # type: ignore[no-untyped-def]
        if time.perf_counter() - started > limit:
            handle.stop(reason="time limit")
        return original(workspace=workspace, **arguments)

    case_run.solve_timestep = watched
    direct_solves = [0]
    solve_directly = linear_system.solve_directly

    def counted(**arguments):  # type: ignore[no-untyped-def]
        direct_solves[0] += 1
        return solve_directly(**arguments)

    linear_system.solve_directly = counted
    summary = None
    for item in case.run(
        yield_states=False,
        newton_options=attrs.evolve(case.runspec.newton_options, **options),  # type: ignore[arg-type]
        profile=True,
        handle=handle,
    ):
        summary = item
    wall = time.perf_counter() - started
    assert summary is not None and summary.profile is not None
    profile = summary.profile
    linear = profile.seconds(LINEAR_SETUP) + profile.seconds(LINEAR_SOLVE)
    newton = profile.count(NEWTON_ITERATIONS)
    return {
        "case": name,
        "steps": summary.steps,
        "cut_steps": summary.rejections,
        "newton": newton,
        "linear_iterations_per_newton": profile.count(LINEAR_ITERATIONS) / max(newton, 1),
        "linear_share": linear / wall if wall > 0 else 0.0,
        "linear_seconds": linear,
        "assembly_seconds": profile.seconds(ASSEMBLY),
        "wells_seconds": profile.seconds(WELLS),
        "wall_seconds": wall,
        "direct_solves": direct_solves[0],
        "time_reached": summary.time,
        "stopped": summary.stop_reason,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preconditioner", default=None)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--options", default=None)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    arguments = parser.parse_args()

    options: dict[str, object] = {}
    if arguments.preconditioner is not None:
        options["linear_preconditioner"] = arguments.preconditioner
    if arguments.solver is not None:
        options["linear_solver"] = arguments.solver
    if arguments.options is not None:
        options.update(json.loads(arguments.options))

    if arguments.worker is not None:
        print(
            "RESULT " + json.dumps(run_case(name=arguments.worker, options=options), default=str)
        )
        return

    names = arguments.cases or [*SPE_DECKS, "synthetic_30k"]
    if arguments.large and "synthetic_100k" not in names:
        names.append("synthetic_100k")
    header = (
        f"{'case':>15} {'steps':>6} {'cut':>4} {'newton':>7} {'lin/newt':>9} {'lin share':>10} "
        f"{'direct':>7} {'lin s':>8} {'wall s':>8} {'rss MB':>7}"
    )
    print(header)
    for name in names:
        command = [sys.executable, __file__, "--worker", name]
        if arguments.preconditioner is not None:
            command += ["--preconditioner", arguments.preconditioner]
        if arguments.solver is not None:
            command += ["--solver", arguments.solver]
        if arguments.options is not None:
            command += ["--options", arguments.options]
        done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, check=False)
        line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT ")), None)
        if line is None:
            print(f"{name:>15} FAILED\n{done.stderr[-2000:]}")
            continue
        r = json.loads(line[len("RESULT ") :])
        print(
            f"{name:>15} {r['steps']:6d} {r['cut_steps']:4d} {r['newton']:7d} "
            f"{r['linear_iterations_per_newton']:9.2f} {100 * r['linear_share']:9.1f}% "
            f"{r['direct_solves']:7d} {r['linear_seconds']:8.1f} {r['wall_seconds']:8.1f} "
            f"{r['peak_rss_mb']:7.0f}"
            + (f"  [{r['stopped']} at day {r['time_reached']:.0f}]" if r["stopped"] else "")
        )


if __name__ == "__main__":
    main()
