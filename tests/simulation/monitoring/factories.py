"""Runs shared by the tests of the observers."""

from bores.simulation.monitoring.observers import RunObserver
from tests.solvers.factories import make_fresh_case


def run_with(*observers: RunObserver, name: str = "three_phase") -> tuple[list, object]:
    case, _, _ = make_fresh_case(name=name)
    generator = case.run(yield_states=True, observers=observers)
    updates = list(generator)
    return [update.state for update in updates], updates[-1].summary
