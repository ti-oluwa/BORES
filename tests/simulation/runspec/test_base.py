"""Tests for the unit-aware defaults and conversions of the run settings."""

import typing

import pytest

from bores.errors import CaseValidationError, ValidationError
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.newton import (
    LINEAR_TOLERANCE,
    LINEAR_TOLERANCE_THREE_DIMENSIONS,
    StepLimitOptions,
)
from bores.simulation.runspec.options.physics import PhaseOptions, PhysicsOptions
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import UnitSystem
from bores.units import get_conversion_factors, get_minimum_valid_pressure
from bores.validation import ValidationReport
from tests.solvers.factories import make_tiny_case

ALL_SYSTEMS = list(UnitSystem)


class TestPressureDefaultsFollowTheUnitSystem:
    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_lowest_valid_pressure_is_the_field_one_in_the_systems_unit(
        self, unit_system: UnitSystem
    ) -> None:
        factor = get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
        assert get_minimum_valid_pressure(unit_system) == pytest.approx(14.5 * factor)

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_producer_floor_default_is_the_lowest_valid_pressure(
        self, unit_system: UnitSystem
    ) -> None:
        spec = WellSolveOptions(unit_system=unit_system)
        assert spec.producer_bhp_floor == pytest.approx(get_minimum_valid_pressure(unit_system))

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_a_converted_floor_equals_the_default_of_the_target(
        self, unit_system: UnitSystem
    ) -> None:
        converted = WellSolveOptions().convert(unit_system)
        assert converted.producer_bhp_floor == pytest.approx(
            WellSolveOptions(unit_system=unit_system).producer_bhp_floor
        )

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_step_pressure_limit_default_is_a_thousand_psi_in_the_systems_unit(
        self, unit_system: UnitSystem
    ) -> None:
        factor = get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
        spec = RunSpec(unit_system=unit_system)
        assert spec.step_limit_options.maximum_pressure_change == pytest.approx(1000.0 * factor)


class TestLimitsOnTheRiseOfRatiosConvert:
    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_a_rate_of_rise_is_converted_with_the_ratio_and_the_time(
        self, unit_system: UnitSystem
    ) -> None:
        factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
        spec = RunSpec(
            physics_options=PhysicsOptions(
                maximum_solution_gor_increase_rate=100.0,
                maximum_vaporized_oil_gas_ratio_increase_rate=0.002,
            )
        ).convert(unit_system)
        assert spec.physics_options.maximum_solution_gor_increase_rate == pytest.approx(
            100.0 * factors["gas_oil_ratio"] / factors["time"]
        )
        assert spec.physics_options.maximum_vaporized_oil_gas_ratio_increase_rate == pytest.approx(
            0.002 * factors["oil_gas_ratio"] / factors["time"]
        )

    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_converting_there_and_back_gives_the_limits_again(
        self, unit_system: UnitSystem
    ) -> None:
        spec = RunSpec(
            physics_options=PhysicsOptions(
                maximum_solution_gor_increase_rate=100.0,
                maximum_vaporized_oil_gas_ratio_increase_rate=0.002,
            )
        )
        back = spec.convert(unit_system).convert(UnitSystem.FIELD).physics_options
        assert back.maximum_solution_gor_increase_rate == pytest.approx(100.0)
        assert back.maximum_vaporized_oil_gas_ratio_increase_rate == pytest.approx(0.002)


INFINITY = float("inf")


class TestStepLimitOptionsValidate:
    @pytest.mark.parametrize("name", ["maximum_pressure_change", "maximum_saturation_change"])
    def test_an_infinite_limit_is_refused_by_its_name_and_value(self, name: str) -> None:
        with pytest.raises(ValidationError, match=rf"`{name}`.*inf"):
            StepLimitOptions(**{name: INFINITY}).validate()

    @pytest.mark.parametrize(("value", "count"), [(0.0, 0), (0.2, 0), (1.0, 1), (5.0, 1)])
    def test_a_saturation_limit_that_limits_nothing_is_warned_about(
        self, value: float, count: int
    ) -> None:
        report = ValidationReport()
        StepLimitOptions(maximum_saturation_change=value).validate(report=report)
        assert (len(report.warnings), report.passed) == (count, True)


class TestPhysicsOptionsValidate:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("miscibility", "todd-longstaff"),
            ("minimum_pore_volume", INFINITY),
            ("maximum_solution_gor_increase_rate", INFINITY),
            ("maximum_vaporized_oil_gas_ratio_increase_rate", INFINITY),
            ("well_index_regime_constant", INFINITY),
            ("well_index_regime_constant", float("nan")),
        ],
    )
    def test_what_the_solver_cannot_take_is_refused_by_its_name_and_value(
        self, name: str, value: typing.Any
    ) -> None:
        with pytest.raises(ValidationError, match=rf"`{name}`.*{value}"):
            PhysicsOptions(**{name: value}).validate()

    @pytest.mark.parametrize(("rate", "count"), [(None, 1), (0.1, 0)])
    def test_choosing_the_cells_of_a_limit_that_is_not_set_is_warned_about(
        self, rate: float | None, count: int
    ) -> None:
        report = ValidationReport()
        PhysicsOptions(
            solution_gor_limit_applies_to_all_cells=False,
            maximum_solution_gor_increase_rate=rate,
        ).validate(report=report)
        assert (len(report.warnings), report.passed) == (count, True)


class TestPhaseOptionsValidate:
    @pytest.mark.parametrize(
        "name",
        [
            "phase_appearance_tolerance",
            "oil_presence_saturation",
            "gas_presence_saturation",
            "pressure_consistency_tolerance",
        ],
    )
    @pytest.mark.parametrize("value", [1.0, INFINITY])
    def test_a_threshold_nothing_can_pass_is_refused_by_its_name_and_value(
        self, name: str, value: float
    ) -> None:
        with pytest.raises(ValidationError, match=rf"`{name}`.*{value}"):
            PhaseOptions(**{name: value}).validate()


class TestRunSpecValidate:
    """A run spec checks all it holds, and a case checks its run spec."""

    def test_the_defaults_have_nothing_wrong(self) -> None:
        report = ValidationReport()
        RunSpec().validate(report=report)
        assert report.issues == []

    @pytest.mark.parametrize(
        ("name", "options"),
        [
            ("step_limit_options", StepLimitOptions(maximum_pressure_change=INFINITY)),
            ("physics_options", PhysicsOptions(minimum_pore_volume=INFINITY)),
            ("phase_options", PhaseOptions(phase_appearance_tolerance=1.0)),
        ],
    )
    def test_a_case_with_a_bad_option_is_refused(self, name: str, options: typing.Any) -> None:
        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        case = case.update(runspec=lambda runspec: runspec.update(**{name: options}))
        with pytest.raises(CaseValidationError, match=type(options).__name__):
            case.validate()

    def test_a_well_control_in_other_units_is_refused(self) -> None:
        runspec = RunSpec(
            unit_system=UnitSystem.METRIC,
            well_solve=WellSolveOptions(unit_system=UnitSystem.FIELD),
        )
        with pytest.raises(ValidationError, match=r"well control.*unit system"):
            runspec.validate()

    def test_a_bad_well_control_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="parallel_chunk_size"):
            RunSpec(well_solve=WellSolveOptions(parallel_chunk_size=-1)).validate()


class TestDefaultWellControl:
    """The well control of a run spec made by hand is in the units of the run spec."""

    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_the_floor_and_the_flow_constant_are_in_the_units_of_the_run(
        self, unit_system: UnitSystem
    ) -> None:
        well_solve = RunSpec(unit_system=unit_system).well_solve
        assert (well_solve.producer_bhp_floor, well_solve.radial_flow_constant) == (
            get_minimum_valid_pressure(unit_system),
            WellSolveOptions(unit_system=unit_system).radial_flow_constant,
        )


class TestDeckDefaults:
    """A case built by hand gets a deck's settings by asking for them."""

    def test_the_settings_a_deck_applies_are_set(self) -> None:
        runspec = RunSpec.deck_defaults(grid_dimensions=(10, 10, 3))
        assert runspec.physics_options.well_index_regime_constant == 0.0
        assert runspec.well_solve.connection_pressure_mode is ConnectionPressureMode.HYDROSTATIC
        assert runspec.newton_options.linear_tolerance == LINEAR_TOLERANCE_THREE_DIMENSIONS

    @pytest.mark.parametrize("dimensions", [None, (100, 1, 20)])
    def test_the_linear_solve_is_loosened_for_a_3d_grid_only(
        self, dimensions: tuple[int, int, int] | None
    ) -> None:
        runspec = RunSpec.deck_defaults(grid_dimensions=dimensions)
        assert runspec.newton_options.linear_tolerance == LINEAR_TOLERANCE

    def test_a_mapping_changes_settings_and_keeps_the_rest_of_the_preset(self) -> None:
        runspec = RunSpec.deck_defaults(
            physics_options={"maximum_solution_gor_increase_rate": 0.0},
            well_solve={"connection_pressure_mode": "uniform_bhp"},
        )
        assert runspec.physics_options.maximum_solution_gor_increase_rate == 0.0
        assert runspec.physics_options.well_index_regime_constant == 0.0
        assert runspec.well_solve.connection_pressure_mode is ConnectionPressureMode.UNIFORM_BHP

    def test_a_whole_group_replaces_the_preset(self) -> None:
        runspec = RunSpec.deck_defaults(physics_options=PhysicsOptions())
        assert runspec.physics_options.well_index_regime_constant is None

    @pytest.mark.parametrize("unit_system", ALL_SYSTEMS)
    def test_the_well_solve_is_in_the_unit_system_of_the_run(
        self, unit_system: UnitSystem
    ) -> None:
        runspec = RunSpec.deck_defaults(unit_system=unit_system)
        assert runspec.well_solve.unit_system == unit_system

    def test_an_unknown_setting_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="PhysicsOptions"):
            RunSpec.deck_defaults(physics_options={"gravity": False})


@pytest.mark.integration
class TestWellsWithoutATubingModel:
    """A hydraulic column needs a tubing model, which a case says before it is run."""

    def test_validate_names_the_well_and_the_fix(self) -> None:
        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        hydraulic = case.update(
            runspec=lambda runspec: runspec.update(well_solve=WellSolveOptions())
        )
        with pytest.raises(CaseValidationError, match="deck_defaults"):
            hydraulic.validate()
