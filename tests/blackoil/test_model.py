"""Tests for `bores.blackoil.model`."""

import attrs
import pytest

from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.model import BlackOilModel
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.reservoir.model import Reservoir
from bores.simulation.case.deck import load_case
from bores.types import UnitSystem
from bores.validation import ValidationReport

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def parts() -> tuple[Reservoir, BlackOil]:
    case = load_case(
        DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    return case.model.reservoir, case.model.fluid


@pytest.fixture(scope="module")
def model(parts: tuple[Reservoir, BlackOil]) -> BlackOilModel:
    reservoir, fluid = parts
    return BlackOilModel(reservoir=reservoir, fluid=fluid)


class TestUnitSystem:
    """Every component of the model is held in one unit system."""

    def test_the_unit_system_is_that_of_the_components(self, model: BlackOilModel) -> None:
        assert model.unit_system is UnitSystem.FIELD

    def test_components_in_different_unit_systems_need_one_to_be_named(
        self, parts: tuple[Reservoir, BlackOil]
    ) -> None:
        reservoir, fluid = parts
        with pytest.raises(ValidationError, match="must share the same unit system"):
            BlackOilModel(reservoir=reservoir.convert(UnitSystem.METRIC), fluid=fluid)

    def test_naming_a_unit_system_converts_every_component(
        self, parts: tuple[Reservoir, BlackOil]
    ) -> None:
        reservoir, fluid = parts
        model = BlackOilModel(reservoir=reservoir, fluid=fluid, unit_system=UnitSystem.METRIC)
        assert model.unit_system is UnitSystem.METRIC
        assert model.reservoir.unit_system is UnitSystem.METRIC
        assert model.fluid.unit_system is UnitSystem.METRIC

    def test_converting_to_its_own_unit_system_returns_the_model(
        self, model: BlackOilModel
    ) -> None:
        assert model.convert(UnitSystem.FIELD) is model

    def test_converting_gives_a_model_in_the_new_unit_system(self, model: BlackOilModel) -> None:
        converted = model.convert(UnitSystem.METRIC)
        assert converted.unit_system is UnitSystem.METRIC
        assert converted.reservoir.unit_system is UnitSystem.METRIC
        assert converted.fluid.unit_system is UnitSystem.METRIC
        assert model.unit_system is UnitSystem.FIELD

    def test_wells_and_boundary_conditions_are_none_when_not_given(
        self, model: BlackOilModel
    ) -> None:
        assert model.wells is None
        assert model.boundary_conditions is None

    def test_the_repr_says_what_the_model_has(self, model: BlackOilModel) -> None:
        text = repr(model)
        assert "has_wells=False" in text
        assert "has_boundary_conditions=False" in text
        assert "'field'" in text


class TestValidate:
    """The components are valid and fit together."""

    def test_a_model_of_valid_components_has_no_errors(self, model: BlackOilModel) -> None:
        report = model.validate(ValidationReport())
        assert not report.errors

    @pytest.mark.parametrize("name", ["pvt_region", "saturation_region"])
    def test_a_cell_in_a_region_without_a_table_is_an_error(
        self, parts: tuple[Reservoir, BlackOil], name: str
    ) -> None:
        reservoir, fluid = parts
        assert reservoir.regions is not None
        numbers = getattr(reservoir.regions, name)
        assert numbers is not None
        changed = numbers.copy()
        changed[0] = 42
        bad = type(reservoir)(
            grid=reservoir.grid,
            rock=reservoir.rock,
            regions=attrs.evolve(reservoir.regions, **{name: changed}),
        )
        report = BlackOilModel(reservoir=bad, fluid=fluid).validate(ValidationReport())
        assert any(name in issue.message and "42" in issue.message for issue in report.errors)

    def test_an_error_is_raised_when_no_report_is_given(
        self, parts: tuple[Reservoir, BlackOil]
    ) -> None:
        reservoir, fluid = parts
        assert reservoir.regions is not None and reservoir.regions.pvt_region is not None
        changed = reservoir.regions.pvt_region.copy()
        changed[0] = 42
        bad = type(reservoir)(
            grid=reservoir.grid,
            rock=reservoir.rock,
            regions=attrs.evolve(reservoir.regions, pvt_region=changed),
        )
        with pytest.raises(ValidationError, match="42"):
            BlackOilModel(reservoir=bad, fluid=fluid).validate()
