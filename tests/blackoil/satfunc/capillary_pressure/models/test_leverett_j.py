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


class TestLeverettJAcrossUnitSystems:
    """The same rock and fluids give the same capillary pressure whatever the unit system."""

    @pytest.mark.parametrize("target", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_converted_table_gives_the_same_pressure_in_the_target_pressure_unit(
        self, target: UnitSystem
    ) -> None:
        import numpy as np

        from bores.types import Wettability

        endpoints = dict(
            irreducible_water_saturation=np.array([0.2]),
            residual_oil_saturation_water=np.array([0.2]),
            residual_oil_saturation_gas=np.array([0.1]),
            residual_gas_saturation=np.array([0.05]),
        )
        field = LeverettJCapillaryPressureTable(
            wettability=Wettability.WATER_WET, permeability=150.0, porosity=0.22
        )
        sw, so, sg = np.array([0.4]), np.array([0.6]), np.array([0.0])
        in_field = field.evaluate(sw, so, sg, **endpoints)["oil_water"]
        in_target = field.convert(target).evaluate(sw, so, sg, **endpoints)["oil_water"]
        factor = units.get_conversion_factors(UnitSystem.FIELD, target)["pressure"]
        assert in_target == pytest.approx(in_field * factor, rel=1e-9)
