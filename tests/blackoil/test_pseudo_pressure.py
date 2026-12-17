"""Tests for `bores.blackoil.pseudo_pressure`."""

import numpy as np

from bores.blackoil.pseudo_pressure import PseudoPressureTable
from bores.types import UnitSystem
from bores.units import get_conversion_factors

FIELD_TO_METRIC = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)


class TestPseudoPressureTableConvert:
    """`PseudoPressureTable.convert` scales pressures and pseudo-pressures separately."""

    def test_pseudo_pressure_table_scales_pressures_and_pseudo_pressures_separately(self) -> None:
        pressures = np.linspace(500.0, 5000.0, 20)
        table = PseudoPressureTable(
            pressures=pressures,
            pseudo_pressures=pressures**2 / 0.02,
            reference_pressure=500.0,
            unit_system=UnitSystem.FIELD,
        )
        converted = table.convert(UnitSystem.METRIC)
        factors = FIELD_TO_METRIC
        assert np.allclose(converted.pressures, pressures * factors["pressure"])
        assert np.isclose(converted.reference_pressure, 500.0 * factors["pressure"])
        assert np.allclose(
            converted.pseudo_pressures,
            table.pseudo_pressures * factors["pressure"] ** 2 / factors["viscosity"],
        )
