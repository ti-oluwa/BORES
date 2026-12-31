"""
Compares linear solvers and preconditioners on the same Jacobian systems, so that the comparison is
not disturbed by different Newton paths. Run it from the repository root.

    uv run python scripts/benchmarks/linear_systems.py capture --case spe9 --solves 100 200 \\
        --out /tmp/systems
    uv run python scripts/benchmarks/linear_systems.py compare /tmp/systems/spe9_*.npz \\
        --solvers bicgstab gmres --preconditioners cpr block_ilu0 --tolerance 1e-4
    uv run python scripts/benchmarks/linear_systems.py sequence /tmp/systems/spe9_*.npz \\
        --solver bicgstab --preconditioner cpr

`capture` runs a case and saves the chosen solves (`--solves`) or a consecutive range of them
(`--first`, `--count`) as `.npz` files outside the repository. `compare` solves each file from a
zero start with every solver and preconditioner pair and reports the iterations, the time to set the
preconditioner up and to apply it once, the time of the solve, the memory held, the true relative
residual and the outcome. `sequence` solves consecutive systems in one workspace, so that what a
solver or preconditioner keeps from one system to the next is measured.

The cases are the decks of `CASES` and the layered synthetic models of `SYNTHETIC_SHAPES`. Norne is
slow to load. SPE10 model 2 is not in `data/`, the 100,800-cell synthetic model stands in for it.
"""

import argparse
import importlib.util
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

CASES: dict[str, tuple[str, str, float]] = {
    "spe1": ("data/spe1/SPE1CASE1.DATA", "FIELD", 200.0),
    "spe3": ("data/spe3/SPE3CASE1.DATA", "FIELD", 200.0),
    "spe9": ("data/spe9/SPE9_CP.DATA", "FIELD", 200.0),
    "spe10m1": ("data/spe10model1/SPE10_MODEL1.DATA", "FIELD", 200.0),
    "norne": ("data/norne/NORNE_ATW2013.DATA", "METRIC", 98.0),
}
"""The deck, unit system and temperature of each case that comes from a deck."""

SYNTHETIC_SHAPES: dict[str, tuple[int, int, int]] = {
    "synthetic_4k": (20, 20, 10),
    "synthetic_11k": (30, 30, 12),
    "synthetic_30k": (40, 38, 20),
    "synthetic_100k": (60, 60, 28),
}
"""The cells in `x`, `y` and `z` of each synthetic case."""


def load_benchmark_module() -> object:
    """
    Loads the run benchmark beside this file, for its synthetic deck.

    :returns: The module.
    """
    path = Path(__file__).with_name("linear_solve.py")
    specification = importlib.util.spec_from_file_location("linear_solve_benchmark", path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def load_case(*, name: str) -> object:
    """
    Loads a case.

    :param name: A key of `CASES` or `SYNTHETIC_SHAPES`.
    :returns: The simulation case.
    """
    from bores.deck import DeckFile
    from bores.simulation.case.base import SimulationCase
    from bores.types import UnitSystem

    if name in SYNTHETIC_SHAPES:
        directory = Path(tempfile.mkdtemp(prefix="bores_systems_"))
        path = directory / f"{name}.DATA"
        path.write_text(load_benchmark_module().build_synthetic_deck(shape=SYNTHETIC_SHAPES[name]))  # type: ignore[attr-defined]
        unit_system, temperature = "FIELD", 200.0
    else:
        relative, unit_system, temperature = CASES[name]
        path = ROOT / relative

    return SimulationCase.from_deck(
        DeckFile(str(path), encoding="latin-1", unit_system=UnitSystem[unit_system]),
        temperature=temperature,
        title=name,
        strictness="low",
    )


def capture(*, arguments: argparse.Namespace) -> None:
    """
    Runs a case and saves chosen linear systems.

    :param arguments: The parsed command line.
    """
    import attrs

    import bores.solvers.linear.system as linear_system
    from bores.simulation.control import RunHandle

    wanted = set(arguments.solves or ())
    if arguments.first is not None:
        wanted.update(range(arguments.first, arguments.first + arguments.count))

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    handle = RunHandle()
    solved = [0]
    strengths: list[np.ndarray | None] = [None]
    totals = {"setup": 0.0, "solve": 0.0, "iterations": 0}
    original_solve = linear_system.krylov_solve
    original_setup = linear_system.setup_preconditioner
    started = time.perf_counter()

    def setup(**keywords):  # type: ignore[no-untyped-def]
        if keywords.get("strengths") is not None:
            strengths[0] = keywords["strengths"]
        begun = time.perf_counter()
        result = original_setup(**keywords)
        totals["setup"] += time.perf_counter() - begun
        return result

    def solve(**keywords):  # type: ignore[no-untyped-def]
        solved[0] += 1
        begun = time.perf_counter()
        result = original_solve(**keywords)
        totals["solve"] += time.perf_counter() - begun
        totals["iterations"] += result.iterations
        if solved[0] in wanted:
            matrix = keywords["matrix"]
            saved = {
                "indptr": matrix.indptr,
                "indices": matrix.indices,
                "values": matrix.values,
                "rhs": keywords["rhs"],
                "tolerance": keywords["tolerance"],
                "iterations": result.iterations,
            }
            if strengths[0] is not None and strengths[0].shape[0] == matrix.indices.shape[0]:
                saved["strengths"] = strengths[0]
            np.savez(out / f"{arguments.case}_{solved[0]:05d}.npz", **saved)
            print(
                f"saved solve {solved[0]}: {matrix.indptr.shape[0] - 1} rows, "
                f"{matrix.indices.shape[0]} blocks, {result.iterations} iterations",
                flush=True,
            )
        last = max(wanted) if wanted else 0
        if solved[0] >= max(last, arguments.stop_after or 0) or (
            time.perf_counter() - started > arguments.time_limit
        ):
            handle.stop(reason="enough")
        return result

    linear_system.krylov_solve = solve
    linear_system.setup_preconditioner = setup
    case = load_case(name=arguments.case)
    options = {}
    if arguments.preconditioner is not None:
        options["linear_preconditioner"] = arguments.preconditioner
    if arguments.tolerance is not None:
        options["linear_tolerance"] = arguments.tolerance
    print(f"loaded in {time.perf_counter() - started:.1f} s", flush=True)
    started = time.perf_counter()
    summary = None
    for item in case.run(  # type: ignore[attr-defined]
        yield_states=False,
        profile=True,
        handle=handle,
        newton_options=attrs.evolve(case.runspec.newton_options, **options),  # type: ignore[attr-defined]
    ):
        summary = item

    assert summary is not None
    print(
        f"wall {time.perf_counter() - started:.1f} s, steps {summary.steps}, "
        f"newton {summary.newton_iterations}, time {summary.time:.1f}, solves {solved[0]}, "
        f"setup {totals['setup']:.1f} s, krylov {totals['solve']:.1f} s, "
        f"iterations {totals['iterations']}"
    )


class System:
    """A saved system with a workspace of its pattern."""

    def __init__(self, *, path: Path, workspace: object = None) -> None:
        from bores.solvers.linear.workspace import build_linear_workspace

        data = np.load(path)
        self.name = path.stem
        self.indptr = data["indptr"]
        self.indices = data["indices"]
        self.values = np.ascontiguousarray(data["values"])
        self.rhs = np.ascontiguousarray(data["rhs"])
        self.tolerance = float(data["tolerance"])
        self.strengths = data["strengths"] if "strengths" in data.files else None
        size = self.values.shape[1]
        if workspace is None or not workspace.matches(indptr=self.indptr, indices=self.indices):  # type: ignore[attr-defined]
            workspace = build_linear_workspace(indptr=self.indptr, indices=self.indices, size=size)
        self.workspace = workspace
        self.matrix = workspace.get_matrix(values=self.values)  # type: ignore[attr-defined]


def count_bytes(*, workspace: object) -> int:
    """
    The bytes of every array the workspace holds.

    :param workspace: The linear workspace.
    :returns: The total.
    """
    total = 0
    for array in (*workspace.vectors.values(), *workspace.arrays.values()):  # type: ignore[attr-defined]
        total += array.nbytes
    for hierarchy in workspace.hierarchies.values():  # type: ignore[attr-defined]
        total += sum(field.nbytes for field in hierarchy if isinstance(field, np.ndarray))
    return total


def set_up(*, system: System, name: str) -> object:
    """
    Sets a preconditioner up for a system, with the default options.

    :param system: The system.
    :param name: The preconditioner.
    :returns: The setup result.
    """
    from bores.simulation.runspec.options.linear import LinearOptionSet, make_kernel_parameters
    from bores.solvers.linear.preconditioners.dispatch import setup_preconditioner

    parameters = make_kernel_parameters(LinearOptionSet(), pressure_index=0)
    return setup_preconditioner(
        workspace=system.workspace,  # type: ignore[arg-type]
        matrix=system.matrix,
        name=name,
        parameters=parameters.get_preconditioner(name),
        strengths=system.strengths if name in ("cpr", "amg") else None,
    )


def solve(
    *, system: System, data: object, solver: str, tolerance: float, maximum_iterations: int = 200
) -> object:
    """
    Solves a system from a zero start.

    :param system: The system.
    :param data: The preconditioner.
    :param solver: The Krylov solver.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations.
    :returns: The result.
    """
    from bores.simulation.runspec.options.linear import LinearOptionSet, make_kernel_parameters
    from bores.solvers.linear.border import EMPTY_BORDER
    from bores.solvers.linear.krylov.dispatch import krylov_solve

    parameters = make_kernel_parameters(LinearOptionSet(), pressure_index=0)
    return krylov_solve(
        workspace=system.workspace,  # type: ignore[arg-type]
        matrix=system.matrix,
        data=data,  # type: ignore[arg-type]
        border=EMPTY_BORDER,
        rhs=system.rhs,
        solver=solver,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        parameters=parameters.get_solver(solver),
    )


def time_application(*, system: System, data: object) -> float:
    """
    The median time of one application of a preconditioner.

    :param system: The system.
    :param data: The preconditioner.
    :returns: Milliseconds.
    """
    from bores.solvers.linear.border import EMPTY_BORDER
    from bores.solvers.linear.preconditioners.dispatch import apply_preconditioner_to

    out = np.empty_like(system.rhs)
    times = []
    for _ in range(9):
        begun = time.perf_counter()
        apply_preconditioner_to(
            workspace=system.workspace,  # type: ignore[arg-type]
            matrix=system.matrix,
            data=data,  # type: ignore[arg-type]
            border=EMPTY_BORDER,
            rhs=system.rhs,
            out=out,
        )
        times.append(time.perf_counter() - begun)
    return 1e3 * float(np.median(times))


def true_residual(*, system: System, solution: np.ndarray) -> float:
    """
    The relative residual of a solution, by SciPy.

    :param system: The system.
    :param solution: The solution.
    :returns: `|b - A x| / |b|`.
    """
    import scipy.sparse as sparse

    size = system.values.shape[1]
    n = (system.indptr.shape[0] - 1) * size
    matrix = sparse.bsr_array((system.values, system.indices, system.indptr), shape=(n, n))
    return float(np.linalg.norm(system.rhs - matrix @ solution) / np.linalg.norm(system.rhs))


def compare(*, arguments: argparse.Namespace) -> None:
    """
    Solves each saved system with every solver and preconditioner pair.

    :param arguments: The parsed command line.
    """
    print(
        f"{'system':22s} {'precond':>11s} {'solver':>9s} {'its':>5s} {'prods':>5s} {'applies':>7s} {'setup ms':>9s} "
        f"{'apply ms':>9s} {'solve ms':>9s} {'total ms':>9s} {'MB':>6s} {'residual':>9s} code"
    )
    for path in sorted(arguments.files):
        for preconditioner in arguments.preconditioners:
            for solver in arguments.solvers:
                system = System(path=Path(path))
                tolerance = arguments.tolerance or system.tolerance
                set_up(system=system, name=preconditioner)
                setup_times = []
                for _ in range(3):
                    begun = time.perf_counter()
                    setup = set_up(system=system, name=preconditioner)
                    setup_times.append(time.perf_counter() - begun)
                setup_ms = 1e3 * float(np.median(setup_times))
                apply_ms = time_application(system=system, data=setup.data)  # type: ignore[attr-defined]
                solve(system=system, data=setup.data, solver=solver, tolerance=tolerance)  # type: ignore[attr-defined]
                solve_times = []
                for _ in range(3):
                    begun = time.perf_counter()
                    result = solve(
                        system=system,
                        data=setup.data,  # type: ignore[attr-defined]
                        solver=solver,
                        tolerance=tolerance,
                    )
                    solve_times.append(time.perf_counter() - begun)
                solve_ms = 1e3 * float(np.median(solve_times))
                residual = true_residual(system=system, solution=result.solution)  # type: ignore[attr-defined]
                print(
                    f"{system.name:22s} {preconditioner:>11s} {solver:>9s} "
                    f"{result.iterations:5d} {result.products:5d} {result.applications:7d} "  # type: ignore[attr-defined]
                    f"{setup_ms:9.2f} {apply_ms:9.3f} {solve_ms:9.2f} "  # type: ignore[attr-defined]
                    f"{setup_ms + solve_ms:9.2f} "
                    f"{count_bytes(workspace=system.workspace) / 1e6:6.1f} "
                    f"{residual:9.1e} {result.code}",  # type: ignore[attr-defined]
                    flush=True,
                )


def sequence(*, arguments: argparse.Namespace) -> None:
    """
    Solves consecutive systems in one workspace.

    :param arguments: The parsed command line.
    """
    workspace = None
    total_iterations, total_time, failures = 0, 0.0, 0
    for path in sorted(arguments.files):
        system = System(path=Path(path), workspace=workspace)
        workspace = system.workspace
        tolerance = arguments.tolerance or system.tolerance
        begun = time.perf_counter()
        setup = set_up(system=system, name=arguments.preconditioner)
        result = solve(
            system=system,
            data=setup.data,  # type: ignore[attr-defined]
            solver=arguments.solver,
            tolerance=tolerance,
        )
        elapsed = time.perf_counter() - begun
        total_iterations += result.iterations  # type: ignore[attr-defined]
        total_time += elapsed
        failures += int(result.code != 0)  # type: ignore[attr-defined]
        print(
            f"{system.name:22s} its {result.iterations:4d} ms {1e3 * elapsed:8.2f} "  # type: ignore[attr-defined]
            f"code {result.code}"  # type: ignore[attr-defined]
        )
    print(f"total iterations {total_iterations}, ms {1e3 * total_time:.1f}, failures {failures}")


def main() -> None:
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    capturing = commands.add_parser("capture")
    capturing.add_argument("--case", required=True, choices=[*CASES, *SYNTHETIC_SHAPES])
    capturing.add_argument("--solves", type=int, nargs="*", default=None)
    capturing.add_argument("--first", type=int, default=None)
    capturing.add_argument("--count", type=int, default=16)
    capturing.add_argument("--stop-after", type=int, default=None)
    capturing.add_argument("--time-limit", type=float, default=600.0)
    capturing.add_argument("--preconditioner", default=None)
    capturing.add_argument("--tolerance", type=float, default=None)
    capturing.add_argument("--out", required=True)

    comparing = commands.add_parser("compare")
    comparing.add_argument("files", nargs="+")
    comparing.add_argument("--solvers", nargs="+", default=["bicgstab", "gmres"])
    comparing.add_argument("--preconditioners", nargs="+", default=["cpr", "block_ilu0"])
    comparing.add_argument("--tolerance", type=float, default=None)

    sequencing = commands.add_parser("sequence")
    sequencing.add_argument("files", nargs="+")
    sequencing.add_argument("--solver", default="bicgstab")
    sequencing.add_argument("--preconditioner", default="cpr")
    sequencing.add_argument("--tolerance", type=float, default=None)

    arguments = parser.parse_args()
    {"capture": capture, "compare": compare, "sequence": sequence}[arguments.command](
        arguments=arguments
    )


if __name__ == "__main__":
    main()
