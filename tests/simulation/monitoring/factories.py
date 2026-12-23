"""Runs shared by the tests of the observers."""

from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RunInfo
from tests.solvers.factories import make_fresh_case


def run_with(*observers: RunObserver, name: str = "three_phase") -> tuple[list, object]:
    case, _, _ = make_fresh_case(name=name)
    generator = case.run(yield_states=True, observers=observers)
    updates = list(generator)
    return [update.state for update in updates], updates[-1].summary


def make_info() -> RunInfo:
    return RunInfo(
        simulation_time=10.0,
        n_cells=1,
        n_active_cells=1,
        components=("oil",),
        precision="float64",
    )
