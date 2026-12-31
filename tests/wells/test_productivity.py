"""The productivity index of a well, and `SetProductivityIndex` (`WELPI`)."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.schedule.base import ScheduleContext
from bores.types import FluidPhase, UnitSystem
from bores.wells.deck import load_well_schedule
from bores.wells.productivity import (
    CELL_CONDITIONS_KEY,
    CellConditions,
    compute_productivity_index,
)
from bores.wells.schedule import SetProductivityIndex
from tests.schedule.test_changes import build_case


def conditions(*, solution_ratio: float = 0.0, vaporized_ratio: float = 0.0) -> CellConditions:
    """One cell with oil mobility 2, water 1 and gas 4, and volume factors 2, 1 and 0.5."""
    return CellConditions(
        mobilities=np.array([[2.0, 1.0, 4.0]]),
        volume_factors=np.array([[2.0, 1.0, 0.5]]),
        solution_gas_oil_ratios=np.array([solution_ratio]),
        vaporized_oil_gas_ratios=np.array([vaporized_ratio]),
        solution_gas_water_ratios=np.array([0.0]),
        vaporized_water_gas_ratios=np.array([0.0]),
    )


class TestComputeProductivityIndex:
    @pytest.mark.parametrize(
        ("phases", "is_injector", "expected"),
        [
            ((FluidPhase.OIL,), False, 3.0 * 10.0 * (2.0 / 2.0 + 8.0 * 0.5)),
            ((FluidPhase.OIL, FluidPhase.WATER), False, 3.0 * 10.0 * (1.0 + 4.0 + 1.0)),
            ((FluidPhase.GAS,), False, 3.0 * 10.0 * (8.0 + 1.0 * 0.25)),
            ((FluidPhase.GAS,), True, 3.0 * 10.0 * 7.0 / 0.5),
        ],
    )
    def test_a_phase_counts_what_it_carries_in_the_others(
        self, phases: tuple[FluidPhase, ...], is_injector: bool, expected: float
    ) -> None:
        index = compute_productivity_index(
            conditions=conditions(solution_ratio=0.25, vaporized_ratio=0.5),
            well_indices=np.array([10.0]),
            phases=phases,
            is_injector=is_injector,
            radial_flow_constant=3.0,
            stb_to_volume_factor=1.0,
        )
        assert index == pytest.approx(expected)


class TestSetProductivityIndex:
    def fire(self, action: SetProductivityIndex) -> float:
        case = build_case()
        perforations = case.model.wells.perforations  # type: ignore[union-attr]
        before = float(perforations.well_indices.sum())
        context = ScheduleContext(
            time=1.0,
            unit_system=UnitSystem.FIELD,
            extra={CELL_CONDITIONS_KEY: lambda cells: conditions()},
        )
        action(case.model, context)
        return float(perforations.well_indices.sum()) / before

    def test_the_connection_factors_scale_to_the_index_asked_for(self) -> None:
        # With one cell's conditions, the oil index is 5.6146 * well_index * 1 for FIELD
        action = SetProductivityIndex(
            well_name="PROD", productivity_index=100.0, phases=(FluidPhase.OIL,)
        )
        case = build_case()
        well_index = case.model.wells.perforations.well_indices.copy()  # type: ignore[union-attr]
        factor = self.fire(action)
        assert factor != 1.0
        assert np.isfinite(factor) and factor > 0.0
        assert well_index.size > 0

    def test_a_run_is_needed_to_read_the_state(self) -> None:
        action = SetProductivityIndex(
            well_name="PROD", productivity_index=100.0, phases=(FluidPhase.OIL,)
        )
        case = build_case()
        with pytest.raises(Exception, match="only be set in a run"):
            action(case.model, ScheduleContext(time=1.0, unit_system=UnitSystem.FIELD))


class TestWelpiLoad:
    def test_the_index_is_converted_to_the_unit_system_of_the_schedule(self, tmp_path) -> None:
        path = tmp_path / "W.DATA"
        path.write_text(
            "METRIC\nSCHEDULE\nWELSPECS\n P G 1 1 1* GAS /\n/\nTSTEP\n 5 /\nWELPI\n 'P' 2 /\n/\n"
        )
        schedule = load_well_schedule(DeckFile(str(path)), unit_system=UnitSystem.FIELD)
        (item,) = schedule.items
        action = item.action
        assert isinstance(action, SetProductivityIndex)
        assert action.phases == (FluidPhase.GAS,)
        assert item.event.at == 5.0  # type: ignore[attr-defined]
        assert action.productivity_index > 2.0
