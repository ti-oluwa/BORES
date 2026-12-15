"""`ReservoirState.validate` covers every array of the state, not just the primary unknowns."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.simulation.case import SimulationCase

SPE1_DECK = Path(__file__).resolve().parents[2] / "data" / "SPE1CASE1.DATA"

ARRAYS = [
    "vaporized_oil_gas_ratio",
    "gas_dew_point_pressure",
    "gas_solubility_in_water",
    "water_bubble_point_pressure",
    "oil_mass",
    "water_mass",
    "free_gas_mass",
    "dissolved_gas_mass_in_oil",
    "dissolved_gas_mass_in_water",
    "vaporized_oil_mass_in_gas",
]


@pytest.fixture(scope="module")
def state():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(
            DeckFile(str(SPE1_DECK), encoding="utf-8"), temperature=200.0
        )
    return case.initial_state


def test_a_state_built_from_a_deck_is_valid(state):
    state.validate()


@pytest.mark.parametrize("name", ARRAYS)
def test_a_non_finite_value_is_rejected(state, name):
    broken = np.array(getattr(state, name), copy=True)
    broken[0] = np.nan
    with pytest.raises(ValidationError, match=name):
        state.evolve(**{name: broken}).validate()


@pytest.mark.parametrize("name", ARRAYS)
def test_a_negative_value_is_rejected(state, name):
    broken = np.array(getattr(state, name), copy=True)
    broken[0] = -1.0
    with pytest.raises(ValidationError, match=f"{name}.*negative"):
        state.evolve(**{name: broken}).validate()
