"""
Where the time of a run goes as the grid grows: the assembly of the system, the linear solve and
the rest. Run it from the repository root with `uv run python scripts/benchmarks/step_cost.py`.
"""

import time
import warnings

import numpy as np

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.linear.system import solve_linear_system
from bores.solvers.unknowns.update import update_variables
from bores.solvers.workspace import build_solver_workspace
from tests.solvers.factories import DECKS, make_tiny_case

REPEATS = 5


def measure(*, size: int, layers: int, solver: str) -> dict[str, float]:
    from tests.factories import build_five_spot_text

    DECKS["_benchmark"] = lambda: build_five_spot_text(size=size, layers=layers)
    case, simulation_workspace, _ = make_tiny_case.__wrapped__(name="_benchmark")
    workspace = build_solver_workspace(case=case, simulation_workspace=simulation_workspace)
    options = NewtonOptions(linear_solver=solver)
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=1.0, time=1.0)
    solve_linear_system(workspace=workspace, newton_options=options)
    timings = {"assemble": [], "solve": [], "update": []}
    for _ in range(REPEATS):
        started = time.perf_counter()
        assemble_system(workspace=workspace, time_step_size=1.0, time=1.0)
        middle = time.perf_counter()
        solve_linear_system(workspace=workspace, newton_options=options)
        solved = time.perf_counter()
        update_variables(workspace=workspace, relaxation=1.0, newton_options=options)
        finished = time.perf_counter()
        timings["assemble"].append(middle - started)
        timings["solve"].append(solved - middle)
        timings["update"].append(finished - solved)
    result = {name: float(np.median(values)) for name, values in timings.items()}
    result["rows"] = float(workspace.state.x.shape[0])
    return result


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    print(f"{'solver':>8} {'rows':>8} {'assemble s':>11} {'solve s':>9} {'update s':>9}")
    for solver in ("direct", "bicgstab"):
        for size, layers in ((10, 3), (20, 5), (40, 5), (60, 8)):
            row = measure(size=size, layers=layers, solver=solver)
            print(
                f"{solver:>8} {row['rows']:8.0f} {row['assemble']:11.4f} "
                f"{row['solve']:9.4f} {row['update']:9.4f}"
            )
