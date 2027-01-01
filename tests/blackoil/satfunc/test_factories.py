"""Tests for `bores.blackoil.satfunc.factories`."""

import numpy as np
import pytest

from bores.blackoil.satfunc.factories import build_satfunc_from_tables
from bores.errors import ValidationError

WATER_OIL = {
    "water_saturation": [0.2, 0.5, 1.0],
    "water_relperm": [0.0, 0.2, 1.0],
    "oil_water_relperm": [1.0, 0.3, 0.0],
}
GAS_OIL = {
    "gas_saturation": [0.0, 0.4, 0.8],
    "gas_relperm": [0.0, 0.3, 1.0],
    "oil_gas_relperm": [1.0, 0.2, 0.0],
}


class TestSatFuncFromTables:
    """Saturation functions made from the columns of their curves."""

    @pytest.mark.parametrize("columns", [WATER_OIL, {**WATER_OIL, **GAS_OIL}])
    def test_two_and_three_phase_curves_are_built(self, columns: dict) -> None:
        satfunc = build_satfunc_from_tables(**columns)
        assert satfunc.tables[1].capillary_pressure is None

    def test_capillary_pressure_of_one_pair_gives_the_other_none(self) -> None:
        satfunc = build_satfunc_from_tables(
            **WATER_OIL, **GAS_OIL, water_capillary_pressure=[5.0, 1.0, 0.0]
        )
        capillary = satfunc.tables[1].capillary_pressure
        assert capillary is not None
        np.testing.assert_array_equal(capillary.gas_oil_table.capillary_pressure, 0.0)

    def test_a_gas_curve_on_its_own_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="together"):
            build_satfunc_from_tables(**WATER_OIL, gas_saturation=[0.0, 0.5])
