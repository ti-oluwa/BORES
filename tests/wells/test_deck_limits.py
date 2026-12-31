"""The limits that `WECONINJ` and `WELDRAW` load as."""

import pytest

from bores.errors import NotSupportedError
from bores.types import FluidPhase, UnitSystem
from bores.wells.controls import EconomicQuantity, RateQuantity, WorkoverAction
from bores.wells.deck import (
    load_drawdown_limit_from_record,
    load_injection_economic_limit_from_record,
)


class TestInjectionEconomicLimit:
    @pytest.mark.parametrize(
        ("phase", "quantity"),
        [
            (FluidPhase.WATER, EconomicQuantity.LIQUID_INJECTION_RATE),
            (FluidPhase.OIL, EconomicQuantity.LIQUID_INJECTION_RATE),
            (FluidPhase.GAS, EconomicQuantity.GAS_INJECTION_RATE),
        ],
    )
    def test_the_limit_is_on_the_rate_of_the_phase_the_well_injects_and_shuts_the_well(
        self, phase: FluidPhase, quantity: EconomicQuantity
    ) -> None:
        limit = load_injection_economic_limit_from_record(
            {"well": "I", "min_rate": 500.0}, phase=phase, unit_system=UnitSystem.METRIC
        )
        assert limit is not None
        assert limit.quantity is quantity
        assert limit.min_value == 500.0
        assert limit.workover_action is WorkoverAction.WELL

    def test_a_record_with_no_rate_or_a_well_that_injects_nothing_has_no_limit(self) -> None:
        for record, phase in (
            ({"well": "I"}, FluidPhase.WATER),
            ({"well": "I", "min_rate": 5.0}, None),
        ):
            assert (
                load_injection_economic_limit_from_record(
                    record, phase=phase, unit_system=UnitSystem.METRIC
                )
                is None
            )


class TestDrawdownLimit:
    @pytest.mark.parametrize(
        ("preferred", "phase", "quantity"),
        [
            ("OIL", None, RateQuantity.LIQUID),
            ("GAS", None, RateQuantity.GAS),
            ("OIL", "GAS", RateQuantity.GAS),
            ("GAS", "LIQ", RateQuantity.LIQUID),
        ],
    )
    def test_the_phase_is_the_one_named_and_the_preferred_one_where_none_is(
        self, preferred: str, phase: str | None, quantity: RateQuantity
    ) -> None:
        limit = load_drawdown_limit_from_record(
            {
                "well": "P",
                "max_drawdown": 20.0,
                "phase": phase,
                "use_limit": False,
                "grid_blocks": "AVG",
            },
            preferred_phase=preferred,
            unit_system=UnitSystem.METRIC,
        )
        assert limit is not None
        assert limit.quantity is quantity
        assert limit.max_value == 20.0

    def test_a_limit_that_bounds_the_potential_too_is_the_same_ceiling_on_the_rate(self) -> None:
        limit = load_drawdown_limit_from_record(
            {"well": "P", "max_drawdown": 20.0, "use_limit": True},
            preferred_phase="OIL",
            unit_system=UnitSystem.METRIC,
        )
        assert limit is not None
        assert limit.max_value == 20.0

    def test_the_largest_drawdown_among_the_connections_is_refused(self) -> None:
        with pytest.raises(NotSupportedError, match="GRID_BLOCKS"):
            load_drawdown_limit_from_record(
                {"well": "P", "max_drawdown": 20.0, "grid_blocks": "MAX"},
                preferred_phase="OIL",
                unit_system=UnitSystem.METRIC,
            )

    def test_a_record_with_no_drawdown_withdraws_the_limit(self) -> None:
        assert (
            load_drawdown_limit_from_record(
                {"well": "P", "use_limit": False, "grid_blocks": "AVG"},
                preferred_phase="OIL",
                unit_system=UnitSystem.METRIC,
            )
            is None
        )
