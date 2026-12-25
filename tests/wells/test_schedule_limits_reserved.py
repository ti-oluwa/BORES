"""Tests for the limit rows a schedule fills in after the run starts."""

import numpy as np

from bores.types import UnitSystem
from bores.wells.controls import BHPLimit, EconomicQuantity, RateQuantity, WellControls
from bores.wells.runtime.compile import (
    ECONOMIC_QUANTITY_TAG,
    RATE_QUANTITY_TAG,
    LimitColumns,
    LimitKind,
)


class TestReservedLimitRows:
    def test_a_reserved_kind_the_well_lacks_gets_an_inert_row(self) -> None:
        columns = LimitColumns()
        columns.extend((), reserved=(LimitKind.BHP,))
        assert columns.offsets == [0, 1]
        assert columns.kinds == [LimitKind.BHP]
        assert np.isnan(columns.min_values[0]) and np.isnan(columns.max_values[0])

    def test_a_kind_the_well_already_has_is_not_added_twice(self) -> None:
        columns = LimitColumns()
        columns.extend(
            (BHPLimit(min_value=100.0, unit_system=UnitSystem.FIELD),),
            reserved=(LimitKind.BHP, LimitKind.THP),
        )
        assert columns.kinds == [LimitKind.BHP, LimitKind.THP]
        assert columns.min_values[0] == 100.0
        assert np.isnan(columns.min_values[1])

    def test_conversion_keeps_the_reserved_kinds(self) -> None:
        controls = WellControls(
            controls={}, unit_system=UnitSystem.FIELD, reserved_limits={"A": (LimitKind.BHP,)}
        )
        assert controls.convert(UnitSystem.SI).reserved_limits == {"A": (LimitKind.BHP,)}

    def test_a_rate_and_an_economic_limit_are_reserved_by_their_quantity(self) -> None:
        columns = LimitColumns()
        columns.extend(
            (),
            reserved=(
                (LimitKind.RATE, RateQuantity.LIQUID),
                (LimitKind.ECONOMIC, EconomicQuantity.WATER_CUT),
            ),
        )
        assert columns.kinds == [LimitKind.RATE, LimitKind.ECONOMIC]
        assert columns.quantities == [
            RATE_QUANTITY_TAG[RateQuantity.LIQUID],
            ECONOMIC_QUANTITY_TAG[EconomicQuantity.WATER_CUT],
        ]
        assert np.isnan(columns.max_values).all()
        assert columns.end_run_flags == [0, 0]
