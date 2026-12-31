import typing
import warnings
from typing import NoReturn

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.initialization import initialize_reservoir_state
from bores.reservoir.state import ReservoirState
from bores.simulation.case.base import SimulationCase
from bores.types import FloatArray, OneDimension
from tests.factories import SPE1_DECK, build_gas_water_text


@pytest.fixture(scope="module")
def gas_water_case(tmp_path_factory: pytest.TempPathFactory) -> SimulationCase:
    path = tmp_path_factory.mktemp("deck") / "gaswater.DATA"
    path.write_text(build_gas_water_text(), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)


class TestAbsentOilIsEnforced:
    def initialize(
        self, gas_water_case: SimulationCase, **arrays: FloatArray[OneDimension]
    ) -> ReservoirState | None:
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
    def explicit(self, gas_water_case: SimulationCase) -> dict[str, FloatArray[OneDimension]]:
        state = gas_water_case.initial_state
        return dict(
            pressure=state.pressure,
            water_saturation=state.water_saturation,
            gas_saturation=state.gas_saturation,
        )

    def test_explicit_dissolved_gas_in_oil_is_rejected(
        self, gas_water_case: SimulationCase, explicit: dict[str, FloatArray[OneDimension]]
    ) -> None:
        solution_gor = np.full_like(explicit["pressure"], 100.0)
        with pytest.raises(ValidationError, match="solution_gor"):
            self.initialize(gas_water_case, solution_gor=solution_gor, **explicit)

    def test_explicit_vaporized_oil_is_rejected(
        self, gas_water_case: SimulationCase, explicit: dict[str, FloatArray[OneDimension]]
    ) -> None:
        vaporized = np.full_like(explicit["pressure"], 1.0e-3)
        with pytest.raises(ValidationError, match="vaporized_oil_gas_ratio"):
            self.initialize(gas_water_case, vaporized_oil_gas_ratio=vaporized, **explicit)

    def test_explicit_pressure_and_saturations_need_no_equilibration_and_no_warning(
        self, gas_water_case: SimulationCase, explicit: dict[str, FloatArray[OneDimension]]
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            state = self.initialize(gas_water_case, **explicit)
        np.testing.assert_array_equal(state.pressure, explicit["pressure"])
        assert not np.any(state.oil_bubble_point_pressure)

    def test_the_gas_saturation_is_what_the_water_leaves(
        self, gas_water_case: SimulationCase, explicit: dict[str, FloatArray[OneDimension]]
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            state = self.initialize(
                gas_water_case,
                pressure=explicit["pressure"],
                water_saturation=explicit["water_saturation"],
            )
        np.testing.assert_allclose(state.gas_saturation, 1.0 - explicit["water_saturation"])

    def test_a_missing_saturation_without_equilibration_data_is_named(
        self, gas_water_case: SimulationCase, explicit: dict[str, FloatArray[OneDimension]]
    ) -> None:
        with pytest.raises(
            ValidationError,
            match="water and gas model is not covered: `water_saturation`, `gas_saturation` are",
        ):
            self.initialize(gas_water_case, pressure=explicit["pressure"])

    def test_equilibration_is_skipped_when_nothing_needs_it(
        self,
        gas_water_case: SimulationCase,
        explicit: dict[str, FloatArray[OneDimension]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import bores.initialization as initialization

        def fail(*args: typing.Any, **kwargs: typing.Any) -> NoReturn:
            raise AssertionError("equilibration ran")

        monkeypatch.setattr(initialization, "initialize_equilibrium_arrays", fail)
        self.initialize(gas_water_case, **explicit)


def test_a_deck_without_salinity_builds_its_workspace() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(DeckFile(SPE1_DECK, encoding="utf-8"), temperature=200.0)
    assert case.salinity is None
    assert case.workspace is not None


class TestGasWaterInitialState:
    def test_oil_arrays_are_all_zero(self, gas_water_case: SimulationCase) -> None:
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

    def test_water_and_gas_fill_the_pore_space(self, gas_water_case: SimulationCase) -> None:
        state = gas_water_case.initial_state
        np.testing.assert_allclose(state.water_saturation + state.gas_saturation, 1.0)

    def test_the_workspace_builds_with_finite_fluxes_and_a_water_reference(
        self, gas_water_case: SimulationCase
    ) -> None:
        transmissibilities = gas_water_case.build_workspace(diagnostics=True).transmissibilities
        for name in ("water_transmissibility", "gas_transmissibility", "total_transmissibility"):
            assert np.all(np.isfinite(getattr(transmissibilities, name))), name
        assert not np.any(transmissibilities.oil_transmissibility)
