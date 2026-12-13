"""A model with gas and water and no oil: its pressures, its initial state and its workspace."""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from bores.blackoil.caches.transmissibility import compute_phase_pressures
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.initialization import initialize_reservoir_state
from bores.simulation.case import SimulationCase
from bores.types import FluidPhase, Phases

SPE1_DECK = Path(__file__).resolve().parents[2] / "data" / "SPE1CASE1.DATA"


def make_phases(*, oil: bool, water: bool, gas: bool) -> Phases:
    return Phases(
        oil=oil,
        water=water,
        gas=gas,
        dissolved_gas_in_oil=False,
        vaporized_oil=False,
        dissolved_gas_in_water=False,
        vaporized_water=False,
        co2_storage=False,
    )


def build_gas_water_text() -> str:
    """SPE1 with its oil-water and gas-oil tables turned into gas-water ones."""
    text = SPE1_DECK.read_text(encoding="utf-8")
    text = re.sub(r"^OIL\s*\n", "", text, flags=re.M)
    text = re.sub(r"^DISGAS\s*\n", "", text, flags=re.M)

    def block(name: str):
        found = re.search(rf"^{name}\s*\n(.*?)/\s*\n", text, flags=re.M | re.S)
        assert found is not None
        return found

    def rows(found):
        lines = (line.split("--")[0].strip().rstrip("/") for line in found.group(1).splitlines())
        return [line.split() for line in lines if line]

    swof, sgof = block("SWOF"), block("SGOF")
    water_table = "SWFN\n" + "\n".join(f"{r[0]} {r[1]} {r[3]}" for r in rows(swof)) + " /\n"
    gas_table = "SGFN\n" + "\n".join(f"{r[0]} {r[1]} {r[3]}" for r in rows(sgof)) + " /\n"
    text = text.replace(swof.group(0), water_table).replace(sgof.group(0), gas_table)
    text = re.sub(r"^PVTO\s*\n.*?\n/\s*\n", "", text, flags=re.M | re.S)
    text = re.sub(r"^RSVD\s*\n.*?/\s*\n", "", text, flags=re.M | re.S)
    text, count = re.subn(
        r"8400\s+4800\s+8450\s+0\s+8300\s+0\s+1 0 0 /", "8400 4800 8450 0 8450 0 0 0 0 /", text
    )
    assert count == 1
    return text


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


class TestComputePhasePressures:
    pressure = np.array([100.0, 200.0, 300.0])
    pcow = np.array([1.0, 2.0, 3.0])
    pcgo = np.array([10.0, 20.0, 30.0])
    pcgw = np.array([5.0, 6.0, 7.0])

    def compute(self, reference_phase, *, capillary=True):
        return compute_phase_pressures(
            pressure=self.pressure,
            reference_phase=reference_phase,
            oil_water_capillary_pressure=self.pcow,
            gas_oil_capillary_pressure=self.pcgo,
            gas_water_capillary_pressure=self.pcgw,
            capillary_effects_enabled=capillary,
        )

    def test_an_oil_reference_subtracts_pcow_and_adds_pcgo(self):
        water, oil, gas = self.compute(FluidPhase.OIL)
        np.testing.assert_array_equal(water, self.pressure - self.pcow)
        np.testing.assert_array_equal(oil, self.pressure)
        np.testing.assert_array_equal(gas, self.pressure + self.pcgo)

    def test_a_water_reference_adds_pcgw_to_gas_only(self):
        water, oil, gas = self.compute(FluidPhase.WATER)
        np.testing.assert_array_equal(water, self.pressure)
        np.testing.assert_array_equal(oil, self.pressure)
        np.testing.assert_array_equal(gas, self.pressure + self.pcgw)

    @pytest.mark.parametrize("reference_phase", [FluidPhase.OIL, FluidPhase.WATER])
    def test_without_capillary_effects_all_phases_share_the_pressure(self, reference_phase):
        for phase_pressure in self.compute(reference_phase, capillary=False):
            np.testing.assert_array_equal(phase_pressure, self.pressure)

    def test_gas_cannot_be_the_reference(self):
        with pytest.raises(ValueError, match="oil or water"):
            self.compute(FluidPhase.GAS)

    def test_the_reference_pressure_is_not_modified(self):
        before = self.pressure.copy()
        self.compute(FluidPhase.OIL)
        self.compute(FluidPhase.WATER)
        np.testing.assert_array_equal(self.pressure, before)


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
