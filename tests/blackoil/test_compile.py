"""Tests for `bores.blackoil.compile`."""

import pytest

from bores.blackoil.compile import CompiledBlackOilModel, compile_model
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


class TestCompileModel:
    """A model with nothing to compile keeps its reservoir and fluid and has no wells or boundaries."""

    def test_the_reservoir_and_fluid_are_carried_over(self, model: BlackOilModel) -> None:
        compiled = compile_model(model)
        assert isinstance(compiled, CompiledBlackOilModel)
        assert compiled.reservoir is model.reservoir
        assert compiled.fluid is model.fluid
        assert compiled.unit_system is model.unit_system

    def test_without_wells_or_boundary_conditions_there_is_nothing_compiled_for_them(
        self, model: BlackOilModel
    ) -> None:
        compiled = compile_model(model)
        assert compiled.wells is None
        assert compiled.boundary_conditions is None

    def test_a_model_that_does_not_validate_is_not_compiled(
        self, parts: tuple[Reservoir, BlackOil]
    ) -> None:
        reservoir, fluid = parts
        converted = BlackOilModel(reservoir=reservoir, fluid=fluid)
        assert converted.reservoir.regions is not None
        import attrs

        numbers = converted.reservoir.regions.pvt_region
        assert numbers is not None
        changed = numbers.copy()
        changed[0] = 42
        bad = BlackOilModel(
            reservoir=type(reservoir)(
                grid=reservoir.grid,
                rock=reservoir.rock,
                regions=attrs.evolve(reservoir.regions, pvt_region=changed),
            ),
            fluid=fluid,
        )
        with pytest.raises(ValidationError):
            compile_model(bad)

    def test_it_keeps_the_unit_system_of_a_converted_model(self, model: BlackOilModel) -> None:
        compiled = compile_model(model.convert(UnitSystem.METRIC))
        assert compiled.unit_system is UnitSystem.METRIC


class TestCompiledModelValidate:
    """The compiled model validates its reservoir and fluid."""

    def test_a_compiled_model_of_valid_parts_has_no_errors(self, model: BlackOilModel) -> None:
        report = compile_model(model).validate(ValidationReport())
        assert not report.errors
