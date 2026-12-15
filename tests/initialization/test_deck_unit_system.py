"""Explicit arrays read from a deck are in the deck's units, so they must match the reservoir's."""

import warnings
from pathlib import Path

import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.initialization import initialize_reservoir_state
from bores.simulation.case import SimulationCase
from bores.types import UnitSystem

SPE1_DECK = Path(__file__).resolve().parents[2] / "data" / "SPE1CASE1.DATA"


@pytest.fixture(scope="module")
def deck_with_pressure(tmp_path_factory):
    text = SPE1_DECK.read_text().replace("EQUIL\n", "PRESSURE\n 300*4000 /\nEQUIL\n", 1)
    path = tmp_path_factory.mktemp("units") / "pressure.DATA"
    path.write_text(text)
    return DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)


@pytest.fixture(scope="module")
def case(deck_with_pressure):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(deck_with_pressure, temperature=200.0)


def test_a_deck_pressure_array_is_rejected_for_a_reservoir_in_other_units(
    case, deck_with_pressure
):
    model = case.model
    metric = UnitSystem.METRIC
    with pytest.raises(ValidationError, match=r"PRESSURE.*wrong units"):
        initialize_reservoir_state(
            reservoir=model.reservoir.convert(metric),
            pvt=model.fluid.pvt.convert(metric),
            temperature=case.initial_state.convert(metric).temperature,
            deck_file=deck_with_pressure,
        )


def test_a_deck_pressure_array_is_used_when_the_units_match(case, deck_with_pressure):
    model = case.model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = initialize_reservoir_state(
            reservoir=model.reservoir,
            pvt=model.fluid.pvt,
            temperature=case.initial_state.temperature,
            deck_file=deck_with_pressure,
        )
    assert float(state.pressure.min()) == pytest.approx(4000.0)


@pytest.fixture(scope="module")
def deck_with_gas_ratios(tmp_path_factory):
    text = SPE1_DECK.read_text().replace("EQUIL\n", "RS\n 300*1.1 /\nRSW\n 300*0.0 /\nEQUIL\n", 1)
    path = tmp_path_factory.mktemp("units") / "ratios.DATA"
    path.write_text(text)
    return DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)


def test_a_field_deck_rs_in_mscf_per_stb_is_read_as_scf_per_stb(case, deck_with_gas_ratios):
    model = case.model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = initialize_reservoir_state(
            reservoir=model.reservoir,
            pvt=model.fluid.pvt,
            temperature=case.initial_state.temperature,
            deck_file=deck_with_gas_ratios,
        )
    assert float(state.solution_gor.min()) == pytest.approx(1100.0)
    assert float(state.solution_gor.max()) == pytest.approx(1100.0)


def test_rs_passed_directly_is_taken_to_be_in_scf_per_stb(case, deck_with_gas_ratios):
    model = case.model
    explicit = case.initial_state.solution_gor * 0.0 + 900.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = initialize_reservoir_state(
            reservoir=model.reservoir,
            pvt=model.fluid.pvt,
            temperature=case.initial_state.temperature,
            deck_file=deck_with_gas_ratios,
            solution_gor=explicit,
        )
    assert float(state.solution_gor.min()) == pytest.approx(900.0)
