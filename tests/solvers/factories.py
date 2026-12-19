"""Small cases for the solver tests, built once and shared."""

import functools
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np

from bores.deck import DeckFile
from bores.simulation.case import SimulationCase
from bores.simulation.workspace import SimulationWorkspace, build_simulation_workspace
from bores.solvers.workspace import SolverWorkspace, build_solver_workspace
from bores.types import UnitSystem
from tests.factories import (
    CO2STORE_GAS_WATER_DECK,
    DEAD_OIL_WATER_DECK,
    SPE1_DECK,
    SPE3_DECK,
    build_gas_water_text,
)


def without_drsdt(text: str) -> str:
    """
    A deck without its `DRSDT` record, which the solver refuses until it applies the limit.
    SPE1 sets it to zero, so that its dissolved gas ratio cannot rise.
    """
    return re.sub(r"^DRSDT\s*\n\s*0\s*/\s*$", "", text, flags=re.M)


def build_dissolved_gas_in_water_text() -> str:
    """
    The OPM CO2 storage deck without vaporized water, which the solver does not support, and with
    a gas-water contact at mid-depth, which the equilibration needs and the deck leaves at zero.
    """
    text = CO2STORE_GAS_WATER_DECK.read_text()
    text = re.sub(r"^VAPWAT\s*$", "", text, flags=re.M)
    return text.replace(" 0 200 0 0 0 0 0 0 0 /", " 0 200 50 0 0 0 0 0 0 /")


DECKS = {
    "dead_oil_water": lambda: DEAD_OIL_WATER_DECK,
    "three_phase": lambda: without_drsdt(SPE1_DECK.read_text()),
    "gas_water": lambda: without_drsdt(build_gas_water_text()),
    "wet_gas": SPE3_DECK.read_text,
    "dissolved_gas_in_water": build_dissolved_gas_in_water_text,
}


@functools.cache
def make_tiny_case(*, name: str) -> tuple[SimulationCase, SimulationWorkspace, SolverWorkspace]:
    """
    Builds a small case from a bundled deck: the case, its simulation workspace and its solver
    workspace. Cached per name, so callers must not mutate what they get back.

    :param name: `"dead_oil_water"` (two phases, nothing switches), `"three_phase"` (SPE1:
        live oil with free gas capable of switching) or `"gas_water"` (SPE1 turned gas-water).
    :returns: `(case, simulation_workspace, solver_workspace)`.
    """
    path = Path(tempfile.mkdtemp()) / f"{name}.DATA"
    path.write_text(DECKS[name]())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(
            DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD), temperature=200.0
        )
        model = case.model
        simulation_workspace = build_simulation_workspace(
            reservoir=model.reservoir,
            regions=model.reservoir.regions,
            fluid=model.fluid,
            initial_state=case.initial_state,
            n_wells=0,
            n_connections=0,
            runspec=case.runspec,
            dtype=np.float64,
        )
        solver_workspace = build_solver_workspace(
            case=case, simulation_workspace=simulation_workspace
        )
    return case, simulation_workspace, solver_workspace
