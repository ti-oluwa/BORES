"""`MultiplyWellTargets` (`WTMULT`)."""

import pytest

from bores.schedule.base import ScheduleContext
from bores.types import UnitSystem
from bores.wells.controls import ProducerControlMode, WellTargetMode
from bores.wells.runtime.compile import LimitKind
from bores.wells.schedule import MultiplyWellTargets, SetWellControls
from tests.schedule.test_changes import build_case

pytestmark = pytest.mark.integration


def multiply(mode: WellTargetMode, factor: float, well: str = "PROD") -> tuple[float, float]:
    """The well's target rate and the floor of its BHP limit, after the multiplication."""
    case = build_case()
    context = ScheduleContext(time=1.0, unit_system=UnitSystem.FIELD)
    SetWellControls(well_names=(well,), mode=ProducerControlMode.OIL_RATE, target_rate=4000.0)(
        case.model, context
    )
    MultiplyWellTargets(well_name=well, control_mode=mode, factor=factor)(case.model, context)
    controls = case.model.wells.controls  # type: ignore[union-attr]
    row = case.model.wells.well_row(name=well)  # type: ignore[union-attr]
    limit_row = controls.limits.find_limit_row(well_row=row, kind=LimitKind.BHP, quantity=None)
    return float(controls.get_target_rate(well_row=row)), float(
        controls.limits.get_min_value(row=limit_row)
    )


class TestMultiplyWellTargets:
    def test_the_target_of_the_mode_the_well_is_controlled_by_is_multiplied(self) -> None:
        before, _ = multiply(WellTargetMode.OIL_RATE, 1.0)
        after, _ = multiply(WellTargetMode.OIL_RATE, 0.5)
        assert before == 4000.0
        assert after == pytest.approx(2000.0)

    def test_the_limit_on_another_quantity_is_multiplied_and_the_mode_kept(self) -> None:
        rate_before, floor_before = multiply(WellTargetMode.BHP, 1.0)
        rate_after, floor_after = multiply(WellTargetMode.BHP, 2.0)
        assert rate_after == rate_before
        assert floor_after == pytest.approx(2.0 * floor_before)

    def test_a_value_the_well_does_not_hold_is_left_as_it_is(self) -> None:
        before = multiply(WellTargetMode.THP, 1.0)
        assert multiply(WellTargetMode.THP, 3.0) == before
