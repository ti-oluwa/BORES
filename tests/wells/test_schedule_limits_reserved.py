"""Tests for the limit rows a schedule fills in after the run starts."""

import numpy as np

from bores.types import UnitSystem
from bores.wells.controls import BHPLimit, WellControls
from bores.wells.runtime.compile import LimitColumns, LimitKind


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
