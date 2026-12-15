"""Gas quantities in a FIELD deck are in Mscf, which the rest of the code holds as scf."""

import pytest

from bores.types import FluidPhase, UnitSystem
from bores.wells.controls import (
    EconomicQuantity,
    InjectorControl,
    InjectorControlMode,
    ProducerControl,
    ProducerControlMode,
)
from bores.wells.deck import (
    apply_weltarg,
    load_group_control_from_record,
    load_group_economic_limits_from_record,
)

FIELD = UnitSystem.FIELD
METRIC = UnitSystem.METRIC


class TestGroupTargets:
    def test_a_group_gas_production_target_is_converted(self):
        record = {"control_mode": "GRAT", "gas_rate": 5000.0}
        assert load_group_control_from_record(
            record, is_injection=False, unit_system=FIELD
        ).target_rate == pytest.approx(5.0e6)
        assert load_group_control_from_record(
            record, is_injection=False, unit_system=METRIC
        ).target_rate == pytest.approx(5000.0)

    def test_other_group_production_targets_are_not_converted(self):
        record = {"control_mode": "ORAT", "oil_rate": 5000.0}
        control = load_group_control_from_record(record, is_injection=False, unit_system=FIELD)
        assert control.target_rate == pytest.approx(5000.0)

    @pytest.mark.parametrize(("injector_type", "expected"), [("GAS", 5.0e6), ("WATER", 5000.0)])
    def test_only_a_gas_injection_target_is_converted(self, injector_type, expected):
        record = {"control_mode": "RATE", "rate": 5000.0, "injector_type": injector_type}
        control = load_group_control_from_record(record, is_injection=True, unit_system=FIELD)
        assert control.target_rate == pytest.approx(expected)


class TestGroupEconomicLimits:
    def test_a_minimum_gas_rate_is_converted(self):
        record = {"min_gas_rate": 2000.0, "min_oil_rate": 100.0}
        limits = {
            limit.quantity: limit.min_value
            for limit in load_group_economic_limits_from_record(record, FIELD)
        }
        assert limits[EconomicQuantity.GAS_RATE] == pytest.approx(2.0e6)
        assert limits[EconomicQuantity.OIL_RATE] == pytest.approx(100.0)

    def test_a_minimum_gas_rate_is_unchanged_in_metric(self):
        limits = load_group_economic_limits_from_record({"min_gas_rate": 2000.0}, METRIC)
        assert limits[0].min_value == pytest.approx(2000.0)


class TestWeltarg:
    def producer(self, mode=ProducerControlMode.OIL_RATE):
        return ProducerControl(mode=mode, target_rate=1.0, unit_system=FIELD)

    def injector(self, phase):
        return InjectorControl(
            injected_phase=phase, mode=InjectorControlMode.RATE, target_rate=1.0, unit_system=FIELD
        )

    def test_a_gas_rate_target_is_converted(self):
        control = apply_weltarg(self.producer(), {"control_mode": "GRAT", "value": 3000.0}, FIELD)
        assert control.target_rate == pytest.approx(3.0e6)

    def test_an_oil_rate_target_is_not_converted(self):
        control = apply_weltarg(self.producer(), {"control_mode": "ORAT", "value": 3000.0}, FIELD)
        assert control.target_rate == pytest.approx(3000.0)

    def test_a_gas_injector_rate_is_converted_and_a_water_injector_rate_is_not(self):
        record = {"control_mode": "RATE", "value": 3000.0}
        gas = apply_weltarg(self.injector(FluidPhase.GAS), record, FIELD)
        water = apply_weltarg(self.injector(FluidPhase.WATER), record, FIELD)
        assert gas.target_rate == pytest.approx(3.0e6)
        assert water.target_rate == pytest.approx(3000.0)

    def test_a_pressure_target_is_not_converted(self):
        control = apply_weltarg(self.producer(), {"control_mode": "BHP", "value": 1500.0}, FIELD)
        assert control.target_bhp == pytest.approx(1500.0)
