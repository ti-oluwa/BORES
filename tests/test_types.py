"""Tests for `bores.types`."""

from bores.types import FluidPhase
from tests.factories import make_phases


class TestReferencePhase:
    def test_a_model_with_oil_refers_to_oil(self) -> None:
        assert make_phases(oil=True, water=True, gas=True).reference_phase == FluidPhase.OIL
        assert make_phases(oil=True, water=True, gas=False).reference_phase == FluidPhase.OIL

    def test_a_model_without_oil_refers_to_water(self) -> None:
        assert make_phases(oil=False, water=True, gas=True).reference_phase == FluidPhase.WATER
        assert make_phases(oil=False, water=True, gas=False).reference_phase == FluidPhase.WATER
