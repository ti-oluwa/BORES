"""Tests for `bores.outputs.units`: the numbers a result file holds, checked by hand."""

import pytest

from bores.constants import Constants, ConstantsContext
from bores.outputs.units import (
    FileQuantity,
    from_file_factor,
    infer_unit_system,
    to_file_factor,
    unit_code,
    unit_label,
)
from bores.types import Number, UnitSystem

STB_IN_CUBIC_FEET = 5.614583333333333
"""Cubic feet in a stock-tank barrel: 42 US gallons of 231 cubic inches."""


class TestFieldUnits:
    """A `FIELD` model counts what it produces in barrels and what is in place in cubic feet."""

    @pytest.mark.parametrize(
        ("quantity", "label", "factor"),
        [
            (FileQuantity.LIQUID_RATE, "STB/DAY", 1.0),
            (FileQuantity.LIQUID_VOLUME, "STB", 1.0),
            (FileQuantity.IN_PLACE_LIQUID_VOLUME, "STB", 1 / STB_IN_CUBIC_FEET),
            (FileQuantity.RESERVOIR_VOLUME, "RB", 1 / STB_IN_CUBIC_FEET),
            (FileQuantity.GAS_RATE, "MSCF/DAY", 1e-3),
            (FileQuantity.GAS_VOLUME, "MSCF", 1e-3),
            (FileQuantity.GAS_OIL_RATIO, "MSCF/STB", 1e-3),
            (FileQuantity.SOLUTION_GAS_OIL_RATIO, "MSCF/STB", 1e-3),
            (FileQuantity.OIL_GAS_RATIO, "STB/MSCF", 1e3),
            (FileQuantity.PRESSURE, "PSIA", 1.0),
            (FileQuantity.TIME, "DAYS", 1.0),
            (FileQuantity.FRACTION, "", 1.0),
        ],
    )
    def test_each_quantity_has_its_label_and_factor(
        self, quantity: FileQuantity, label: str, factor: Number
    ) -> None:
        assert unit_label(quantity=quantity, unit_system=UnitSystem.FIELD) == label
        assert to_file_factor(quantity=quantity, unit_system=UnitSystem.FIELD) == pytest.approx(
            factor, rel=1e-9
        )


class TestOtherSystems:
    """Metric and lab models are in their file's units, and an SI model is written as metric."""

    @pytest.mark.parametrize(
        ("unit_system", "quantity", "label", "factor"),
        [
            (UnitSystem.METRIC, FileQuantity.LIQUID_RATE, "SM3/DAY", 1.0),
            (UnitSystem.LAB, FileQuantity.LIQUID_RATE, "SCC/HR", 1.0),
            (UnitSystem.LAB, FileQuantity.PRESSURE, "ATMA", 1.0),
            (UnitSystem.SI, FileQuantity.PRESSURE, "BARSA", 1e-5),
            (UnitSystem.SI, FileQuantity.TIME, "DAYS", 1 / 86400),
            (UnitSystem.SI, FileQuantity.LIQUID_RATE, "SM3/DAY", 86400.0),
        ],
    )
    def test_labels_and_factors(
        self, unit_system: UnitSystem, quantity: FileQuantity, label: str, factor: Number
    ) -> None:
        assert unit_label(quantity=quantity, unit_system=unit_system) == label
        assert to_file_factor(quantity=quantity, unit_system=unit_system) == pytest.approx(factor)

    def test_a_si_model_states_the_code_of_metric(self) -> None:
        assert unit_code(UnitSystem.SI) == unit_code(UnitSystem.METRIC) == 1

    @pytest.mark.parametrize("quantity", [q for q in FileQuantity])
    def test_writing_and_reading_back_gives_the_same_value(self, quantity: FileQuantity) -> None:
        for system in (UnitSystem.FIELD, UnitSystem.METRIC, UnitSystem.LAB):
            there = to_file_factor(quantity=quantity, unit_system=system)
            back = from_file_factor(quantity=quantity, file_system=system, unit_system=system)
            assert there * back == pytest.approx(1.0)

    def test_labels_decide_the_unit_system_of_a_file_that_does_not_state_it(self) -> None:
        labels = [(FileQuantity.PRESSURE, "PSIA"), (FileQuantity.TIME, "DAYS")]
        assert infer_unit_system(labels=labels) is UnitSystem.FIELD
        assert infer_unit_system(labels=[(FileQuantity.TIME, "DAYS")]) is UnitSystem.METRIC


class TestConstantsInForce:
    """The factors are those of the constants in force, not of the defaults."""

    def test_a_changed_context_changes_the_factor(self) -> None:
        before = to_file_factor(
            quantity=FileQuantity.IN_PLACE_LIQUID_VOLUME, unit_system=UnitSystem.FIELD
        )
        with ConstantsContext(Constants({"FEET_TO_METERS": 0.5, "BARRELS_TO_CUBIC_METER": 0.2})):
            during = to_file_factor(
                quantity=FileQuantity.IN_PLACE_LIQUID_VOLUME, unit_system=UnitSystem.FIELD
            )
            back = from_file_factor(
                quantity=FileQuantity.IN_PLACE_LIQUID_VOLUME,
                file_system=UnitSystem.FIELD,
                unit_system=UnitSystem.FIELD,
            )
        assert during == pytest.approx(0.125 / 0.2)
        assert during != before
        assert during * back == pytest.approx(1.0)
