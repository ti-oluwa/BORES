"""A model with gas and water and no oil, loaded from a deck: its initial state and its workspace."""

import warnings

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.initialization import initialize_reservoir_state
from bores.simulation.case import SimulationCase
from bores.types import FluidPhase
from tests.factories import SPE1_DECK, build_gas_water_text, make_phases

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def gas_water_case(tmp_path_factory) -> SimulationCase:
    path = tmp_path_factory.mktemp("deck") / "gaswater.DATA"
    path.write_text(build_gas_water_text(), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)


class TestReferencePhase:
    def test_a_model_with_oil_refers_to_oil(self):
        assert make_phases(oil=True, water=True, gas=True).reference_phase == FluidPhase.OIL
        assert make_phases(oil=True, water=True, gas=False).reference_phase == FluidPhase.OIL

    def test_a_model_without_oil_refers_to_water(self):
        assert make_phases(oil=False, water=True, gas=True).reference_phase == FluidPhase.WATER
        assert make_phases(oil=False, water=True, gas=False).reference_phase == FluidPhase.WATER


class TestAbsentOilIsEnforced:
    def initialize(self, gas_water_case, **arrays):
        model = gas_water_case.model
        state = gas_water_case.initial_state
        return initialize_reservoir_state(
            reservoir=model.reservoir,
            pvt=model.fluid.pvt,
            temperature=state.temperature,
            phases=gas_water_case.runspec.phases,
            **arrays,
        )

    @pytest.fixture
    def explicit(self, gas_water_case):
        state = gas_water_case.initial_state
        return dict(
            pressure=state.pressure,
            water_saturation=state.water_saturation,
            gas_saturation=state.gas_saturation,
        )

    def test_explicit_dissolved_gas_in_oil_is_rejected(self, gas_water_case, explicit):
        solution_gor = np.full_like(explicit["pressure"], 100.0)
        with pytest.raises(ValidationError, match="solution_gor"):
            self.initialize(gas_water_case, solution_gor=solution_gor, **explicit)

    def test_explicit_vaporized_oil_is_rejected(self, gas_water_case, explicit):
        vaporized = np.full_like(explicit["pressure"], 1.0e-3)
        with pytest.raises(ValidationError, match="vaporized_oil_gas_ratio"):
            self.initialize(gas_water_case, vaporized_oil_gas_ratio=vaporized, **explicit)

    def test_explicit_pressure_and_saturations_need_no_equilibration_and_no_warning(
        self, gas_water_case, explicit
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            state = self.initialize(gas_water_case, **explicit)
        np.testing.assert_array_equal(state.pressure, explicit["pressure"])
        assert not np.any(state.oil_bubble_point_pressure)

    def test_equilibration_is_skipped_when_nothing_needs_it(
        self, gas_water_case, explicit, monkeypatch
    ):
        import bores.initialization as initialization

        def fail(*args, **kwargs):
            raise AssertionError("equilibration ran")

        monkeypatch.setattr(initialization, "initialize_equilibrium_arrays", fail)
        self.initialize(gas_water_case, **explicit)


def test_a_deck_without_salinity_builds_its_workspace():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(DeckFile(SPE1_DECK, encoding="utf-8"), temperature=200.0)
    assert case.salinity is None
    assert case.workspace is not None
