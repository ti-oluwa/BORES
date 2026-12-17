"""Tests for `bores.wells.base`."""

import numpy as np

from bores.types import UnitSystem
from bores.units import get_conversion_factors
from bores.wells.base import Well, WellType
from bores.wells.factories import make_perforation

FIELD_TO_METRIC = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)


class TestWellConvert:
    """`Well.convert` converts connection factor overrides and the D-factor."""

    def test_well_converts_connection_factor_override_and_d_factor(self) -> None:
        perforation = make_perforation(1000.0, 1050.0, connection_factor_override=10.0)
        well = Well(
            name="P1",
            well_type=WellType.PRODUCER,
            surface_location=(100.0, 200.0),
            reference_depth=1000.0,
            perforations=(perforation,),
            d_factor=2.0e-3,
        )
        converted = well.convert(UnitSystem.METRIC)
        factors = FIELD_TO_METRIC
        assert np.isclose(
            converted.perforations[0].connection_factor_override,
            10.0 * factors["permeability"] * factors["length"],
        )
        assert np.isclose(converted.d_factor, 2.0e-3 / factors["gas_surface_rate"])
        back = converted.convert(UnitSystem.FIELD)
        assert np.isclose(back.d_factor, 2.0e-3)
        assert np.isclose(back.perforations[0].connection_factor_override, 10.0)
