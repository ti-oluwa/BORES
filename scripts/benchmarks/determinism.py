"""
Whether the compiled linear solve gives the same bits on any number of threads. It saves the
systems a deck's Newton iterations assemble, solves each with BiCGSTAB and the CPR preconditioner
(both smoothers) in separate processes at several thread counts, and compares a hash of every
solution vector, iteration count and status code. Run it from the repository root with

    uv run python scripts/benchmarks/determinism.py capture --case spe3
    uv run python scripts/benchmarks/determinism.py check --case spe3

`capture` writes `systems/<case>.npz` in the directory given by `--directory`. `check` runs the
solves at one thread, two threads and every thread the machine has, one process at a time, and
exits with 1 if any hash differs.
"""

import argparse
import hashlib
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DECKS = {
    "spe1": "data/spe1/SPE1CASE1.DATA",
    "spe3": "data/spe3/SPE3CASE1.DATA",
    "spe9": "data/spe9/SPE9_CP.DATA",
}
"""The deck of each case."""

SAVED_SOLVES = (5, 40, 120, 200)
"""Which linear solves of a run are saved, counted from one."""

SMOOTHERS = ("gauss_seidel", "jacobi")
"""The smoothers of the multigrid in the preconditioner."""

PRECONDITIONERS = ("cpr", "block_ilu0")
"""The preconditioners the systems are solved with."""

TOLERANCE = 1e-6
"""The relative residual of each solve."""


def capture(*, case: str, directory: Path) -> None:
    """
    Runs a deck and saves the blocks and right-hand side of some of its linear solves.

    :param case: A key of `DECKS`.
    :param directory: Where `<case>.npz` is written.
    """
    import bores.solvers.newton.newton as newton
    from bores.deck import DeckFile
    from bores.simulation.case.base import SimulationCase
    from bores.solvers.linear.system import build_blocked_system
    from bores.types import UnitSystem

    saved: dict[str, np.ndarray] = {}
    calls = [0]
    original = newton.solve_linear_system

    def watched(*, workspace, **arguments):
        calls[0] += 1
        if calls[0] in SAVED_SOLVES:
            blocked, _ = build_blocked_system(workspace=workspace, aquifers=True)
            tag = f"s{calls[0]}"
            saved[f"{tag}_indptr"] = np.array(blocked.indptr, dtype=np.int32)
            saved[f"{tag}_indices"] = np.array(blocked.indices, dtype=np.int32)
            saved[f"{tag}_values"] = np.array(blocked.data, dtype=np.float64)
            saved[f"{tag}_rhs"] = -np.array(workspace.system.residual, dtype=np.float64).ravel()
        return original(workspace=workspace, **arguments)

    newton.solve_linear_system = watched
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case_object = SimulationCase.from_deck(
            DeckFile(DECKS[case], encoding="utf-8", unit_system=UnitSystem.FIELD),
            temperature=200.0,
        )
    for _ in case_object.run(yield_states=False):
        if calls[0] >= max(SAVED_SOLVES):
            break
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / f"{case}.npz", **saved)
    print(f"saved {len(saved) // 4} systems of {case}")


def solve(*, case: str, directory: Path) -> None:
    """
    Solves the saved systems and prints one line per solve with the hash of what came out.

    :param case: A key of `DECKS`.
    :param directory: Where `<case>.npz` was written.
    """
    import numba

    from bores.solvers.linear import status
    from bores.solvers.linear.border import build_empty_border
    from bores.solvers.linear.krylov.dispatch import DEFAULT_PARAMETERS, krylov_solve
    from bores.solvers.linear.preconditioners.amg import get_amg_parameters
    from bores.solvers.linear.preconditioners.data import get_preconditioner_parameters
    from bores.solvers.linear.preconditioners.dispatch import setup_preconditioner
    from bores.solvers.linear.workspace import build_linear_workspace

    data = np.load(directory / f"{case}.npz")
    tags = sorted({key.split("_")[0] for key in data.files}, key=lambda tag: int(tag[1:]))
    for tag in tags:
        indptr, indices = data[f"{tag}_indptr"], data[f"{tag}_indices"]
        values, rhs = data[f"{tag}_values"], data[f"{tag}_rhs"]
        workspace = build_linear_workspace(indptr=indptr, indices=indices, size=values.shape[1])
        matrix = workspace.get_matrix(values=values)
        for name in PRECONDITIONERS:
            for smoother in SMOOTHERS if name == "cpr" else ("gauss_seidel",):
                result = setup_preconditioner(
                    workspace=workspace,
                    matrix=matrix,
                    name=name,
                    parameters=get_preconditioner_parameters(
                        amg=get_amg_parameters(smoother=smoother)
                    ),
                )
                krylov = krylov_solve(
                    workspace=workspace,
                    matrix=matrix,
                    data=result.data,
                    border=build_empty_border(),
                    rhs=rhs,
                    solver="bicgstab",
                    tolerance=TOLERANCE,
                    maximum_iterations=200,
                    parameters=DEFAULT_PARAMETERS["bicgstab"],
                )
                digest = hashlib.sha256(np.ascontiguousarray(krylov.solution).tobytes())
                print(
                    f"{tag} {name} {smoother} threads={numba.get_num_threads()} "
                    f"setup={result.code} status={krylov.code} iterations={krylov.iterations} "
                    f"residual={krylov.residual!r} hash={digest.hexdigest()[:24]}"
                )
    del status


def check(*, case: str, directory: Path) -> int:
    """
    Runs `solve` in a process for each thread count and compares what they print.

    :param case: A key of `DECKS`.
    :param directory: Where `<case>.npz` was written.
    :returns: 0 if every thread count printed the same, else 1.
    """
    maximum = os.cpu_count() or 1
    counts = sorted({1, 2, maximum})
    outputs: dict[int, list[str]] = {}
    for count in counts:
        environment = {**os.environ, "NUMBA_NUM_THREADS": str(count)}
        process = subprocess.run(
            [sys.executable, __file__, "solve", "--case", case, "--directory", str(directory)],
            capture_output=True,
            text=True,
            env=environment,
            cwd=ROOT,
        )
        if process.returncode != 0:
            print(process.stderr)
            return 1
        outputs[count] = [
            line.split(" threads=")[0] + " " + line.split(" setup=")[1]
            for line in process.stdout.splitlines()
        ]
    reference = outputs[counts[0]]
    different = 0
    for count in counts[1:]:
        for first, other in zip(reference, outputs[count], strict=True):
            if first != other:
                different += 1
                print(f"threads {counts[0]} vs {count}:\n  {first}\n  {other}")
    print(f"{case}: {len(reference)} solves at threads {counts}, {different} differ")
    return 1 if different else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "solve", "check"))
    parser.add_argument("--case", required=True, choices=sorted(DECKS))
    parser.add_argument("--directory", type=Path, default=ROOT / "results" / "systems")
    arguments = parser.parse_args()
    if arguments.mode == "capture":
        capture(case=arguments.case, directory=arguments.directory)
    elif arguments.mode == "solve":
        solve(case=arguments.case, directory=arguments.directory)
    else:
        sys.exit(check(case=arguments.case, directory=arguments.directory))


if __name__ == "__main__":
    main()
