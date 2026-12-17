"""Tests for `bores.blackoil.pressure`."""

import warnings

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.simulation.case import SimulationCase
from tests.factories import build_gas_water_text


@pytest.fixture(scope="module")
def gas_water_case(tmp_path_factory) -> SimulationCase:
    path = tmp_path_factory.mktemp("deck") / "gaswater.DATA"
    path.write_text(build_gas_water_text(), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)


class TestGasWaterInitialState:
    def test_oil_arrays_are_all_zero(self, gas_water_case):
        state = gas_water_case.initial_state
        for name in (
            "oil_saturation",
            "solution_gor",
            "vaporized_oil_gas_ratio",
            "gas_dew_point_pressure",
            "oil_bubble_point_pressure",
            "oil_mass",
            "dissolved_gas_mass_in_oil",
            "vaporized_oil_mass_in_gas",
        ):
            assert not np.any(np.asarray(getattr(state, name))), name

    def test_water_and_gas_fill_the_pore_space(self, gas_water_case):
        state = gas_water_case.initial_state
        np.testing.assert_allclose(state.water_saturation + state.gas_saturation, 1.0)

    def test_the_workspace_builds_with_finite_fluxes_and_a_water_reference(self, gas_water_case):
        transmissibilities = gas_water_case.workspace.transmissibilities
        for name in ("water_transmissibility", "gas_transmissibility", "total_transmissibility"):
            assert np.all(np.isfinite(getattr(transmissibilities, name))), name
        assert not np.any(transmissibilities.oil_transmissibility)
