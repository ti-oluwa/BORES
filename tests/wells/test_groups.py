"""Tests for `bores.wells.groups`."""

import numpy as np

from bores.types import UnitSystem
from bores.units import get_conversion_factors
from bores.wells.controls import EconomicLimit, EconomicQuantity
from bores.wells.groups import GroupControl, GroupProducerControlMode

FIELD_TO_METRIC = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)


class TestGroupControlConvert:
    """`GroupControl.convert` converts its economic limits."""

    def test_group_control_converts_its_economic_limits_even_without_a_target_rate(self) -> None:
        limit = EconomicLimit(quantity=EconomicQuantity.OIL_RATE, min_value=100.0)
        for control in (
            GroupControl(
                mode=GroupProducerControlMode.OIL_RATE, target_rate=5000.0, limits=(limit,)
            ),
            GroupControl(mode=GroupProducerControlMode.NONE, limits=(limit,)),
        ):
            converted = control.convert(UnitSystem.METRIC)
            assert converted.unit_system == UnitSystem.METRIC
            assert converted.limits[0].unit_system == UnitSystem.METRIC
            assert np.isclose(
                converted.limits[0].min_value, 100.0 * FIELD_TO_METRIC["liquid_surface_rate"]
            )
