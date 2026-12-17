"""Tests for `bores.blackoil.satfunc.capillary_pressure.models.leverett_j`."""

import pytest

import bores.units as units
from bores.blackoil.satfunc.capillary_pressure.models.leverett_j import (
    LeverettJCapillaryPressureTable,
    convert_dyne_per_cm_to_pressure_unit,
)
from bores.types import UnitSystem


class TestLeverettJConvert:
    """`LeverettJCapillaryPressureTable.convert` follows its unit system."""

    def test_leverett_j_follows_its_unit_system_without_rebuilding_the_table(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        table = LeverettJCapillaryPressureTable().convert(UnitSystem.METRIC)
        assert table.dyne_per_cm_to_pressure_unit == convert_dyne_per_cm_to_pressure_unit(
            UnitSystem.METRIC
        )
        builds = []
        original = units.build_unit_conversion_table
        monkeypatch.setattr(
            units,
            "build_unit_conversion_table",
            lambda *a, **k: builds.append(1) or original(*a, **k),
        )
        table.dyne_per_cm_to_pressure_unit  # noqa: B018
        assert not builds
