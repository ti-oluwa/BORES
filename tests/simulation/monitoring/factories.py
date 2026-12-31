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
    )


def make_step(*, step: int, worst_cell: int | None, wells: tuple = (), **metrics: float):
    from bores.simulation.monitoring.reports import StepReport

    return StepReport(
        step=step,
        time=float(step) * 2.0,
        step_size=2.0,
        cuts=step % 2,
        newton_iterations=3 + step,
        switches=0,
        maximum_pressure_change=1.5,
        maximum_saturation_change=0.01,
        cnv=(1e-4 * step, 2e-4 * step),
        mass_balance=(1e-6 * step, 2e-6 * step),
        worst_cell=worst_cell,
        average_pressure=3000.0,
        minimum_pressure=2900.0,
        maximum_pressure=3100.0,
        wall_time=0.5,
        wells=wells,
        metrics=metrics,
    )
