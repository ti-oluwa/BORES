"""What is simulated: a `SimulationCase`, loading one from a deck, its workspace and running it."""

from bores.simulation.case.base import SimulationCase
from bores.simulation.case.deck import load_case, load_summary_schedule
from bores.simulation.case.run import run_case
from bores.simulation.case.workspace import SimulationWorkspace, build_simulation_workspace

__all__ = [
    "SimulationCase",
    "SimulationWorkspace",
    "build_simulation_workspace",
    "load_case",
    "load_summary_schedule",
    "run_case",
]
