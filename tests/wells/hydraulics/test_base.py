"""Tests for `bores.wells.hydraulics.base`."""

import pytest

from bores.types import UnitSystem

WELLBORE_FACTORIES = [
    ("homogeneous", "homogeneous_wellbore"),
    ("beggs_and_brill", "beggs_and_brill_wellbore"),
    ("hagedorn_brown", "hagedorn_brown_wellbore"),
    ("gray", "gray_wellbore"),
    ("woldesemayat_ghajar", "woldesemayat_ghajar_wellbore"),
]


class TestWellboreOptions:
    """Wellbore options hold only numbers."""

    @pytest.mark.parametrize("module, factory", WELLBORE_FACTORIES)
    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_wellbore_unit_system_survives_the_numeric_tag_and_conversion(
        self, module: str, factory: str, unit_system: UnitSystem
    ) -> None:
        import importlib

        make = getattr(importlib.import_module(f"bores.wells.hydraulics.{module}"), factory)
        model = make(tubing_inner_diameter=0.25, unit_system=unit_system)
        assert model.options.unit_system == unit_system
        converted = model.convert(UnitSystem.METRIC)
        assert converted.options.unit_system == UnitSystem.METRIC
