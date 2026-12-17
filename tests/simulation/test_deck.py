"""Tests for `bores.simulation.deck`: loading run settings from a deck."""

import warnings

import attrs
import numpy as np
import pytest

from bores import correlations
from bores.blackoil.pvt.regions import PVT, pvt_requirements
from bores.blackoil.pvt.static import load_density_records
from bores.constants import c
from bores.deck import DeckFile
from bores.deck.dimensions import DeckDimensionWarning, check_deck_dimensions, warn_deck_dimensions
from bores.deck.keywords.schedule import TUNING
from bores.deck.phases import DeckPhases, read_deck_phases
from bores.errors import ActionError, ValidationError
from bores.grids.base import Grid
from bores.initialization import (
    initial_state_needs_equilibration,
    warn_on_inconsistent_phase_state,
)
from bores.reservoir.rock.model import Rock
from bores.schedule.base import ScheduleContext
from bores.simulation.deck import load_run_spec
from bores.simulation.options import (
    MessageLimits,
    NewtonOptions,
    OutputOptions,
    PhaseOptions,
    PhysicsOptions,
    SolverOptions,
    StepLimitOptions,
    get_scheduled_at_start,
    load_dissolution_limits,
    load_equilibration_options,
    load_minimum_pore_volume,
    load_model_dimensions,
    load_output_options,
    load_saturation_options,
)
from bores.simulation.spec import RunSpec
from bores.timestep.control import Timer
from bores.timestep.deck import (
    TUNING_DEFAULTS,
    get_tuning_at_start,
    load_timer,
    load_timer_schedule,
)
from bores.timestep.schedule import TIMER_CONTEXT_KEY, RetuneTimer
from bores.types import Number, Phases, UnitSystem
from bores.units import get_conversion_factors
from bores.wells.deck import load_well_control_spec
from bores.wells.resolution.spec import ConnectionPressureMode
from tests.factories import SPE1_DECK

HEAD = "METRIC\nSPECGRID\n 2 2 1 1 F /\n"

FIELD_HEAD = "FIELD\nSPECGRID\n 2 2 1 1 F /\n"


def deck(body: str = "", head: str = HEAD) -> DeckFile:
    return DeckFile(head + body)


def make_timer() -> Timer:
    return Timer(
        initial_step_size=1.0,
        maximum_step_size=30.0,
        minimum_step_size=0.1,
        simulation_time=100.0,
        unit_system=UnitSystem.METRIC,
    )


GROUPS = {
    "solver_options": SolverOptions,
    "newton_options": NewtonOptions,
    "step_limit_options": StepLimitOptions,
    "physics_options": PhysicsOptions,
    "phase_options": PhaseOptions,
    "output_options": OutputOptions,
}

HEAD_output_and_dissolution_options = "FIELD\nSPECGRID\n 2 2 1 1 F /\n"


def deck_output_and_dissolution_options(body: str = "") -> DeckFile:
    return DeckFile(HEAD_output_and_dissolution_options + body)


SPE1 = SPE1_DECK

WELLS = "WELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\nCOMPDAT\n 'P' 1 1 1 1 OPEN /\n/\n"


def deck_run_spec_loading(body: str = "") -> DeckFile:
    return DeckFile(HEAD + body)


GAS_WATER_DECK = (
    "GAS\nWATER\nPVDG\n 1000 1.0 0.02\n 5000 0.5 0.03 /\nPVTW\n 3000 1.02 3e-6 0.5 0 /\n"
)


def small_grid(body: str) -> tuple[DeckFile, Grid]:
    text = HEAD + "DX\n 4*10 /\nDY\n 4*10 /\nDZ\n 4*5 /\nTOPS\n 4*1000 /\nPERMX\n 4*100 /\n" + body
    deck_file = DeckFile(text)
    return deck_file, Grid.from_deck(deck_file)


class TestRunSettings:
    """Generic phases, run-spec options and dimensions, MINPV, TUNING and the presence constants."""

    class TestGenericPhases:
        def test_a_deck_phases_is_a_phases_and_can_drop_the_deck_labelling(self) -> None:
            deck_phases = read_deck_phases(deck("OIL\nWATER\nGAS\nDISGAS\n"))
            assert isinstance(deck_phases, DeckPhases) and isinstance(deck_phases, Phases)
            generic = deck_phases.to_phases()
            assert type(generic) is Phases and not hasattr(generic, "aqueous_slot")
            assert generic.is_three_phase and generic.dissolved_gas_in_oil

        def test_the_run_spec_holds_the_generic_type(self) -> None:
            spec = load_run_spec(deck("OIL\nWATER\nGAS\n"))
            assert type(spec.phases) is Phases

        def test_a_co2_storage_deck_keeps_its_aqueous_slot_only_on_the_deck_type(self) -> None:
            deck_phases = read_deck_phases(deck("OIL\nGAS\nCO2STOR\n"))
            assert deck_phases.aqueous_slot == "oil" and deck_phases.co2_storage
            assert deck_phases.to_phases().co2_storage

    class TestRunSpecOptions:
        def test_saturation_options(self) -> None:
            options = load_saturation_options(
                deck("SATOPTS\n 'HYSTER' 'DIRECT' 'SURFTENS' 'FOO' /\n")
            )
            assert options.directional_relative_permeability and options.surface_tension_dependence
            assert not options.irreversible_directional_relative_permeability
            assert options.unrecognized == {"FOO"}
            assert load_saturation_options(deck()) == load_saturation_options(
                deck("SATOPTS\n /\n")
            )

        def test_equilibration_options(self) -> None:
            options = load_equilibration_options(deck("EQLOPTS\n THPRES MOBILE /\n"))
            assert options.threshold_pressures and options.mobile_fluid_endpoint_correction
            assert not options.quiescent_start and not options.irreversible_threshold_pressures

        def test_dimensions_are_none_without_any_dimension_keyword_and_per_item_otherwise(
            self,
        ) -> None:
            assert load_model_dimensions(deck()) is None
            dims = load_model_dimensions(deck("WELLDIMS\n 5 10 /\nREGDIMS\n 22 3 1* 20 /\n"))
            assert (dims.wells, dims.connections_per_well) == (5, 10)
            assert (
                dims.fluid_in_place_regions,
                dims.fluid_in_place_region_sets,
                dims.flux_regions,
            ) == (22, 3, 20)
            assert dims.equilibration_regions is None

        def test_the_run_spec_carries_them(self) -> None:
            spec = load_run_spec(
                deck("SATOPTS\n HYSTER SURFTENS /\nEQLOPTS\n QUIESC /\nWELLDIMS\n 3 /\n")
            )
            assert spec.saturation_options.hysteresis_enabled
            assert spec.saturation_options.surface_tension_dependence
            assert spec.equilibration_options.quiescent_start and spec.dimensions.wells == 3

    class TestMinimumPoreVolume:
        def test_it_is_none_without_the_keyword(self) -> None:
            assert load_minimum_pore_volume(deck()) is None
            assert load_run_spec(deck()).physics_options.minimum_pore_volume is None

        def test_reservoir_barrels_become_cubic_feet_for_field_decks(self) -> None:
            assert load_minimum_pore_volume(deck("MINPV\n 1 /\n", FIELD_HEAD)) == pytest.approx(
                c.BARRELS_TO_CUBIC_FEET
            )

        def test_metric_decks_need_no_conversion(self) -> None:
            assert load_minimum_pore_volume(deck("MINPV\n 0.5 /\n")) == pytest.approx(0.5)

        def test_it_converts_with_the_run_spec(self) -> None:
            spec = load_run_spec(deck("MINPV\n 1 /\n", FIELD_HEAD))
            assert spec.convert(
                UnitSystem.METRIC
            ).physics_options.minimum_pore_volume == pytest.approx(0.158987294928)

        def test_a_negative_value_is_rejected(self) -> None:
            with pytest.raises(ValueError):
                PhysicsOptions(minimum_pore_volume=-1.0)

        def test_the_flow_mask_compares_reference_pore_volumes_and_keeps_all_cells_without_a_minimum(
            self,
        ) -> None:
            from bores.reservoir.model import Reservoir

            class Stub:
                pore_volumes = np.array([0.0, 1e-7, 1e-6, 5.0])
                grid = type("Grid", (), {"n_cells": 4})()

            mask = Reservoir.compute_flow_mask(Stub(), 1e-6)  # type: ignore[arg-type]
            assert mask.tolist() == [False, False, True, True]
            assert Reservoir.compute_flow_mask(Stub(), None).all()  # type: ignore[arg-type]

    class TestTuningNames:
        def test_fields_have_descriptive_names(self) -> None:
            names = [field.name for _, fields in TUNING.records for field in fields]
            assert "initial_time_step" in names and "maximum_newton_iterations" in names
            assert not {"tsinit", "newtmx", "mxwsit"} & set(names)
            assert all(len(name) > 8 for name in names)

        def test_defaults_come_from_the_keyword_itself(self) -> None:
            for _, fields in TUNING.records:
                for field in fields:
                    assert TUNING_DEFAULTS[field.name] == field.default

        def test_parse_uses_the_new_names(self) -> None:
            tuning = get_tuning_at_start(deck("TUNING\n 0.5 20 /\n /\n 15 /\n"))
            assert tuning["time_step"]["initial_time_step"] == 0.5
            assert tuning["iteration"]["maximum_newton_iterations"] == 15

    class TestRetuneTimer:
        def test_settings_change_and_the_planned_step_stays_inside_the_new_limits(self) -> None:
            timer = make_timer()
            timer.next_step_size = 25.0
            timer.retune({"maximum_step_size": 10.0, "maximum_growth_per_step": 2.0})
            assert timer.maximum_step_size == 10.0 and timer.maximum_growth_per_step == 2.0
            assert timer.next_step_size == 10.0

        def test_an_initial_step_caps_the_next_step(self) -> None:
            timer = make_timer()
            timer.next_step_size = 20.0
            timer.retune({"initial_step_size": 4.0})
            assert timer.next_step_size == 4.0

        def test_a_failure_ceiling_the_new_maximum_has_passed_is_dropped(self) -> None:
            timer = make_timer()
            timer.failure_ceiling = 12.0
            timer.retune({"maximum_step_size": 10.0})
            assert timer.failure_ceiling is None

        def test_settings_that_do_not_hold_together_change_nothing(self) -> None:
            timer = make_timer()
            with pytest.raises(ValidationError):
                timer.retune({"backoff_factor": 2.0})
            assert timer.backoff_factor == 0.5
            with pytest.raises(ValidationError):
                timer.retune({"minimum_step_size": 50.0})
            assert timer.minimum_step_size == 0.1 and timer.initial_step_size == 1.0

        def test_a_setting_that_cannot_change_during_a_run_is_refused(self) -> None:
            with pytest.raises(ValidationError, match="simulation_time"):
                make_timer().retune({"simulation_time": 5.0})

        def test_the_action_changes_the_timer_in_the_context_and_returns_the_model(self) -> None:
            timer = make_timer()
            model = object()
            context = ScheduleContext(time=10.0, extra={TIMER_CONTEXT_KEY: timer})
            assert RetuneTimer(settings={"maximum_step_size": 5.0})(model, context) is model
            assert timer.maximum_step_size == 5.0

        def test_the_action_needs_a_timer_in_the_context(self) -> None:
            with pytest.raises(ActionError, match="needs the run's `Timer`"):
                RetuneTimer(settings={"maximum_step_size": 5.0})(
                    object(), ScheduleContext(time=1.0)
                )

    class TestTimerSchedule:
        BODY = (
            "TUNING\n 1 /\n /\n /\nTSTEP\n 10 /\n"
            "TUNING\n 2 7 /\n /\n /\nTSTEP\n 5 /\n"
            "TUNING\n /\n /\n /\nTSTEP\n 5 /\n"
        )

        def test_each_later_tuning_that_sets_something_is_one_item_at_its_time(self) -> None:
            items = load_timer_schedule(deck(self.BODY))
            assert [item.name for item in items] == ["tuning at 10"]
            assert items[0].event.at == 10.0
            assert dict(items[0].action.settings) == {
                "initial_step_size": 2.0,
                "maximum_step_size": 7.0,
            }

        def test_a_deck_with_one_tuning_or_none_has_nothing_scheduled(self) -> None:
            assert load_timer_schedule(deck("TUNING\n 1 /\n /\n /\nTSTEP\n 10 /\n")) == ()
            assert load_timer_schedule(deck("TSTEP\n 10 /\n")) == ()

        def test_the_start_timer_warns_once_that_later_changes_exist(self) -> None:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                load_timer(deck(self.BODY))
            assert len(caught) == 1 and "load_timer_schedule" in str(caught[0].message)

        def test_a_scheduled_change_reaches_a_real_timer(self) -> None:
            items = load_timer_schedule(deck(self.BODY))
            timer = load_timer(deck("TUNING\n 1 /\n /\n /\nTSTEP\n 10 /\n"))
            context = ScheduleContext(
                time=10.0, previous_time=0.0, extra={TIMER_CONTEXT_KEY: timer}
            )
            assert items[0].event(object(), context)
            items[0].action(object(), context)
            assert timer.maximum_step_size == 7.0

    class TestPresenceConstants:
        def state(self, **options: Number) -> list[warnings.WarningMessage]:
            pressure = np.array([100.0, 100.0])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warn_on_inconsistent_phase_state(
                    pressure=pressure,
                    oil_bubble_point_pressure=np.array([200.0, 50.0]),
                    gas_dew_point_pressure=np.array([0.0, 0.0]),
                    water_saturation=np.array([0.2, 0.2]),
                    gas_saturation=np.array([0.0, 0.0]),
                    oil_saturation=np.array([0.8, 0.8]),
                    active=None,
                    explicit_fields=[],
                    **options,
                )
            return caught

        def test_the_constants_are_registered_with_the_values_that_were_hardcoded(self) -> None:
            assert c.OIL_PRESENCE_SATURATION == 1e-3 and c.GAS_PRESENCE_SATURATION == 1e-3
            assert c.FREE_PHASE_SATURATION == 1e-6 and c.PRESSURE_CONSISTENCY_TOLERANCE == 1e-4

        def test_the_defaults_come_from_the_constants(self) -> None:
            assert len(self.state()) == 1

        def test_arguments_override_the_constants(self) -> None:
            assert (
                len(self.state(oil_presence_saturation=0.9)) == 0
            )  # 0.8 oil no longer counts as oil
            assert (
                len(self.state(pressure_consistency_tolerance=2.0)) == 0
            )  # pressure floor 1 - 2 < 0

        def test_the_run_spec_fields_default_to_none_so_the_constants_apply(self) -> None:
            spec = RunSpec(unit_system=UnitSystem.METRIC)
            phase_options = spec.phase_options
            assert phase_options.oil_presence_saturation is None
            assert phase_options.gas_presence_saturation is None
            assert phase_options.pressure_consistency_tolerance is None
            with pytest.raises(ValueError):
                PhaseOptions(oil_presence_saturation=-0.1)

    def test_api_gravity_converts_to_specific_gravity_and_back(self) -> None:
        specific_gravity = correlations.compute_oil_specific_gravity_from_api_gravity(
            oil_api_gravity=35.0
        )
        assert correlations.compute_oil_api_gravity(specific_gravity) == pytest.approx(35.0)


class TestRunOptions:
    """The grouped run options on `RunSpec`, their validation and unit conversion."""

    class TestStructure:
        def test_every_group_is_a_run_spec_attribute_with_its_own_defaults(self) -> None:
            spec = RunSpec()
            for name, group in GROUPS.items():
                assert getattr(spec, name) == group()

        def test_the_flat_level_is_small(self) -> None:
            assert len(attrs.fields(RunSpec)) <= 20

        def test_no_setting_is_in_two_groups(self) -> None:
            names = [field.name for group in GROUPS.values() for field in attrs.fields(group)]
            assert len(names) == len(set(names))

        def test_the_defaults_are_the_ones_the_flat_fields_had(self) -> None:
            spec = RunSpec()
            assert spec.newton_options.maximum_newton_iterations == 10
            assert spec.phase_options.phase_appearance_tolerance == 1e-6
            assert spec.output_options.output_frequency == 1
            assert spec.solver_options.pressure_solver == "bicgstab"
            assert spec.physics_options.minimum_pore_volume is None

        def test_changing_one_group_leaves_the_others(self) -> None:
            spec = attrs.evolve(
                RunSpec(), newton_options=NewtonOptions(maximum_newton_iterations=20)
            )
            assert spec.newton_options.maximum_newton_iterations == 20
            assert spec.solver_options == SolverOptions()

    class TestValidationMovedWithTheFields:
        def test_a_newton_iteration_limit_outside_the_range_is_rejected(self) -> None:
            with pytest.raises(ValueError):
                NewtonOptions(maximum_newton_iterations=51)
            with pytest.raises(ValueError):
                NewtonOptions(maximum_newton_iterations=0)

        def test_an_output_frequency_below_one_is_rejected(self) -> None:
            with pytest.raises(ValueError):
                OutputOptions(output_frequency=0)

        def test_injector_saturation_must_exceed_the_phase_appearance_tolerance(self) -> None:
            with pytest.raises(
                ValidationError, match=r"physics_options.minimum_injector_gas_saturation"
            ):
                RunSpec(
                    phase_options=PhaseOptions(phase_appearance_tolerance=1e-3),
                    physics_options=PhysicsOptions(minimum_injector_gas_saturation=1e-3),
                )
            RunSpec(
                phase_options=PhaseOptions(phase_appearance_tolerance=1e-3),
                physics_options=PhysicsOptions(minimum_injector_water_saturation=2e-3),
            )

    class TestConversion:
        def test_the_pressure_change_limit_and_minimum_pore_volume_follow_the_unit_system(
            self,
        ) -> None:
            spec = RunSpec(
                unit_system=UnitSystem.FIELD,
                step_limit_options=StepLimitOptions(maximum_pressure_change=100.0),
                physics_options=PhysicsOptions(minimum_pore_volume=5.614583333333333),
            )
            metric = spec.convert(UnitSystem.METRIC)
            pressure_factor = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)[
                "pressure"
            ]
            assert metric.step_limit_options.maximum_pressure_change == pytest.approx(
                100.0 * pressure_factor
            )
            assert metric.physics_options.minimum_pore_volume == pytest.approx(0.158987294928)
            assert metric.newton_options == spec.newton_options

        def test_a_group_with_nothing_to_convert_is_returned_as_it_is(self) -> None:
            physics = PhysicsOptions()
            assert physics.convert(volume_factor=2.0) is physics

    class TestExtraRunKeywords:
        def test_endscale_and_scalecrs(self) -> None:
            options = load_saturation_options(
                DeckFile(HEAD + "ENDSCALE\n DIRECT IRREVERS 2 7 /\nSCALECRS\n YES /\n")
            )
            assert options.endpoint_scaling_enabled and options.directional_endpoint_scaling
            assert options.irreversible_endpoint_scaling and options.scale_critical_saturations

        def test_a_plain_endscale_turns_scaling_on_without_direction_or_irreversibility(
            self,
        ) -> None:
            options = load_saturation_options(DeckFile(HEAD + "ENDSCALE\n /\n"))
            assert options.endpoint_scaling_enabled
            assert (
                not options.directional_endpoint_scaling
                and not options.irreversible_endpoint_scaling
            )

        def test_a_deck_without_them_has_none_on(self) -> None:
            options = load_saturation_options(DeckFile(HEAD))
            assert not options.endpoint_scaling_enabled and not options.scale_critical_saturations
            assert not load_saturation_options(
                DeckFile(HEAD + "SCALECRS\n NO /\n")
            ).scale_critical_saturations

        def test_hysteresis_comes_from_satopts_and_lives_with_the_saturation_options(self) -> None:
            assert load_saturation_options(
                DeckFile(HEAD + "SATOPTS\n HYSTER /\n")
            ).hysteresis_enabled
            assert not load_saturation_options(
                DeckFile(HEAD + "SATOPTS\n DIRECT /\n")
            ).hysteresis_enabled

        def test_nosim_means_data_check_only(self) -> None:
            assert load_run_spec(DeckFile(HEAD + "NOSIM\n")).data_check_only is True
            assert load_run_spec(DeckFile(HEAD)).data_check_only is False

        def test_the_extra_capacities_are_read(self) -> None:
            dims = load_model_dimensions(
                DeckFile(
                    HEAD + "ENDSCALE\n DIRECT REVERS 2 7 /\nFAULTDIM\n 100 /\nPIMTDIMS\n 3 20 /\n"
                )
            )
            assert (dims.endpoint_depth_tables, dims.endpoint_depth_nodes) == (2, 7)
            assert dims.fault_segments == 100
            assert (dims.multiplier_tables, dims.multiplier_table_rows) == (3, 20)

        def test_a_deck_loads_a_run_spec_with_each_setting_in_its_group(self) -> None:
            spec = load_run_spec(
                DeckFile(
                    FIELD_HEAD
                    + "SATOPTS\n HYSTER /\nMINPV\n 1 /\nTUNING\n /\n /\n 20 /\nTSTEP\n 5 /\n"
                )
            )
            assert spec.saturation_options.hysteresis_enabled
            assert spec.physics_options.minimum_pore_volume == pytest.approx(5.614583333333333)
            assert spec.newton_options.maximum_newton_iterations == 20


class TestOutputAndDissolutionOptions:
    """Output and file keywords, `DRSDT`/`DRVDT`, and when equilibration is needed."""

    class TestOutputOptions:
        def test_a_deck_with_none_of_them_keeps_the_defaults(self) -> None:
            assert load_output_options(deck_output_and_dissolution_options()) == OutputOptions()

        def test_the_file_and_echo_flags(self) -> None:
            options = load_output_options(
                deck_output_and_dissolution_options(
                    "NOECHO\nFMTIN\nFMTOUT\nUNIFIN\nUNIFOUT\nINIT\nRUNSUM\n"
                )
            )
            assert not options.echo_input
            assert options.formatted_input and options.formatted_output
            assert options.unified_input and options.unified_output
            assert options.write_initial_file and options.write_run_summary

        def test_gridfile_items_are_separate(self) -> None:
            options = load_output_options(
                deck_output_and_dissolution_options("GRIDFILE\n 0 1 /\n")
            )
            assert not options.write_grid_file and options.write_extended_grid_file

        def test_messages_become_named_limits(self) -> None:
            limits = load_output_options(
                deck_output_and_dissolution_options("MESSAGES\n 1 2 3 4 5 6 7 8 9 10 11 12 13 /\n")
            ).message_limits
            assert isinstance(limits, MessageLimits)
            assert (limits.message_print_limit, limits.warning_print_limit) == (1, 3)
            assert (limits.error_stop_limit, limits.group_print_limit) == (11, 13)
            assert (
                load_output_options(deck_output_and_dissolution_options()).message_limits is None
            )

        def test_report_requests_keep_their_time_and_mnemonics(self) -> None:
            options = load_output_options(
                deck_output_and_dissolution_options(
                    "RPTRST\n BASIC=2 /\nTSTEP\n 10 /\nRPTSCHED\n 'PRES' 'SGAS' /\n"
                )
            )
            by_keyword = {request.keyword: request for request in options.report_requests}
            assert by_keyword["RPTRST"].time == 0.0 and by_keyword["RPTRST"].mnemonics == (
                ("BASIC", 2.0),
            )
            assert by_keyword["RPTSCHED"].time == 10.0
            assert [name for name, _ in by_keyword["RPTSCHED"].mnemonics] == ["PRES", "SGAS"]
            assert [request.time for request in options.report_requests] == [0.0, 10.0]

        def test_the_run_spec_carries_them(self) -> None:
            assert not load_run_spec(
                deck_output_and_dissolution_options("NOECHO\n")
            ).output_options.echo_input

    class TestDissolutionLimits:
        def test_drsdt_and_drvdt_at_the_start(self) -> None:
            settings = load_dissolution_limits(
                deck_output_and_dissolution_options("DRSDT\n 0.5 FREE /\nDRVDT\n 0.0001 /\n")
            )
            # A FIELD deck_output_and_dissolution_options gives these per Mscf, and the codebase holds them per scf
            assert settings == pytest.approx({
                "maximum_solution_gor_increase_rate": 500.0,
                "solution_gor_limit_applies_to_all_cells": False,
                "maximum_vaporized_oil_gas_ratio_increase_rate": 1.0e-7,
            })

        def test_a_metric_deck_is_not_converted(self) -> None:
            body = "DRSDT\n 0.5 /\nDRVDT\n 0.0001 /\n"
            settings = load_dissolution_limits(DeckFile("METRIC\nSPECGRID\n 2 2 1 1 F /\n" + body))
            assert settings["maximum_solution_gor_increase_rate"] == pytest.approx(0.5)
            assert settings["maximum_vaporized_oil_gas_ratio_increase_rate"] == pytest.approx(
                0.0001
            )

        def test_the_default_option_applies_the_limit_everywhere(self) -> None:
            assert load_dissolution_limits(deck_output_and_dissolution_options("DRSDT\n 2 /\n"))[
                "solution_gor_limit_applies_to_all_cells"
            ]

        def test_a_defaulted_rate_means_no_limit(self) -> None:
            assert "maximum_solution_gor_increase_rate" not in load_dissolution_limits(
                deck_output_and_dissolution_options("DRSDT\n /\n")
            )

        def test_a_deck_with_neither_sets_nothing(self) -> None:
            assert load_dissolution_limits(deck_output_and_dissolution_options()) == {}
            # Only the regime constant, which every deck_output_and_dissolution_options sets to Eclipse's 0
            assert load_run_spec(
                deck_output_and_dissolution_options()
            ).physics_options == PhysicsOptions(well_index_regime_constant=0.0)

        def test_later_records_are_warned_about_and_not_used(self) -> None:
            body = "DRSDT\n 0.5 /\nTSTEP\n 10 /\nDRSDT\n 9 /\nTSTEP\n 5 /\n"
            with pytest.warns(UserWarning, match="`DRSDT` appears again at 10"):
                settings = load_dissolution_limits(deck_output_and_dissolution_options(body))
            assert settings["maximum_solution_gor_increase_rate"] == pytest.approx(500.0)

        def test_the_rates_must_not_be_negative(self) -> None:
            with pytest.raises(ValueError):
                PhysicsOptions(maximum_solution_gor_increase_rate=-1.0)

        def test_the_loaded_values_reach_the_run_spec(self) -> None:
            spec = load_run_spec(
                deck_output_and_dissolution_options("DRSDT\n 0.5 /\nTSTEP\n 5 /\n")
            )
            assert spec.physics_options.maximum_solution_gor_increase_rate == pytest.approx(500.0)

        def test_a_scheduled_keyword_with_nothing_at_the_start_gives_none(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert (
                    get_scheduled_at_start(
                        deck_output_and_dissolution_options("TSTEP\n 5 /\nDRSDT\n 1 /\n"), "DRSDT"
                    )
                    is None
                )

    class TestEquilibrationOnlyWhenNeeded:
        ARRAYS = "PRESSURE\n 4*3000 /\nRS\n 4*0.5 /\nRV\n 4*0 /\n"

        def test_a_deck_that_gives_everything_needs_none(self) -> None:
            assert not initial_state_needs_equilibration(
                deck_output_and_dissolution_options(self.ARRAYS + "SWAT\n 4*0.2 /\nSGAS\n 4*0 /\n")
            )

        def test_oil_saturation_can_stand_in_for_one_of_the_two(self) -> None:
            assert not initial_state_needs_equilibration(
                deck_output_and_dissolution_options(
                    self.ARRAYS + "SWAT\n 4*0.2 /\nSOIL\n 4*0.8 /\n"
                )
            )
            assert not initial_state_needs_equilibration(
                deck_output_and_dissolution_options(self.ARRAYS + "SGAS\n 4*0 /\nSOIL\n 4*0.8 /\n")
            )

        def test_one_saturation_alone_is_not_enough(self) -> None:
            assert initial_state_needs_equilibration(
                deck_output_and_dissolution_options(self.ARRAYS + "SWAT\n 4*0.2 /\n")
            )
            assert initial_state_needs_equilibration(
                deck_output_and_dissolution_options(self.ARRAYS + "SOIL\n 4*0.8 /\n")
            )

        def test_a_missing_pressure_or_ratio_needs_it(self) -> None:
            saturations = "SWAT\n 4*0.2 /\nSGAS\n 4*0 /\n"
            assert initial_state_needs_equilibration(
                deck_output_and_dissolution_options("RS\n 4*0.5 /\nRV\n 4*0 /\n" + saturations)
            )
            assert initial_state_needs_equilibration(
                deck_output_and_dissolution_options(
                    "PRESSURE\n 4*3000 /\nRV\n 4*0 /\n" + saturations
                )
            )
            assert initial_state_needs_equilibration(deck_output_and_dissolution_options())

        def test_a_model_without_oil_needs_only_pressure_and_both_saturations(self) -> None:
            without_oil = Phases(
                oil=False,
                water=True,
                gas=True,
                dissolved_gas_in_oil=False,
                vaporized_oil=False,
                dissolved_gas_in_water=False,
                vaporized_water=False,
                co2_storage=False,
            )
            saturations = "SWAT\n 4*0.2 /\nSGAS\n 4*0.8 /\n"
            assert not initial_state_needs_equilibration(
                deck_output_and_dissolution_options("PRESSURE\n 4*3000 /\n" + saturations),
                phases=without_oil,
            )
            assert initial_state_needs_equilibration(
                deck_output_and_dissolution_options("PRESSURE\n 4*3000 /\nSWAT\n 4*0.2 /\n"),
                phases=without_oil,
            )
            assert initial_state_needs_equilibration(
                deck_output_and_dissolution_options(saturations), phases=without_oil
            )


class TestRunSpecLoading:
    """Loading the run configuration, timer, well control settings, phases-driven PVT, `GRAVITY`, `PORV` and `*DIMS`."""

    class TestTimer:
        def test_schedule_length_and_default_step_sizes(self) -> None:
            timer = load_timer(deck_run_spec_loading("SCHEDULE\nTSTEP\n 10 20 /\n"))
            assert timer.simulation_time == 30.0
            assert (timer.initial_step_size, timer.maximum_step_size, timer.minimum_step_size) == (
                1.0,
                365.0,
                0.1,
            )
            assert timer.unit_system == UnitSystem.METRIC

        def test_tuning_step_sizes_are_read_and_initial_is_kept_inside_the_limits(self) -> None:
            timer = load_timer(
                deck_run_spec_loading("TUNING\n 50 20 2 /\n /\n /\nTSTEP\n 100 /\n")
            )
            assert (timer.initial_step_size, timer.maximum_step_size, timer.minimum_step_size) == (
                20.0,
                20.0,
                2.0,
            )

        def test_optional_settings_are_taken_only_when_the_deck_departs_from_eclipses_default(
            self,
        ) -> None:
            plain = load_timer(deck_run_spec_loading("TUNING\n /\n /\n /\nTSTEP\n 10 /\n"))
            tuned = load_timer(
                deck_run_spec_loading(
                    "TUNING\n 1* 1* 1* 1* 2.0 1* 0.2 /\n 1* 1* 1* 1* 1* 1* 5e-6 /\n /\nTSTEP\n 10 /\n"
                )
            )
            assert plain.maximum_growth_per_step == 1.3 and plain.backoff_factor == 0.5
            assert plain.maximum_total_relative_mbe is None
            assert tuned.maximum_growth_per_step == 2.0
            assert (tuned.backoff_factor, tuned.aggressive_backoff_factor) == (0.2, 0.2)
            assert tuned.maximum_total_relative_mbe == pytest.approx(5e-6)

        def test_a_minimum_above_the_maximum_is_rejected(self) -> None:
            with pytest.raises(ValidationError, match="inconsistent"):
                load_timer(deck_run_spec_loading("TUNING\n 1 5 9 /\n /\n /\nTSTEP\n 10 /\n"))

        def test_no_schedule_length_gives_no_timer(self) -> None:
            assert load_timer(deck_run_spec_loading()) is None

        def test_a_later_tuning_is_reported_not_silently_used(self) -> None:
            body = "TUNING\n 1 /\n /\n /\nTSTEP\n 10 /\nTUNING\n 2 /\n /\n /\nTSTEP\n 5 /\n"
            with pytest.warns(UserWarning, match="appears again at 10"):
                timer = load_timer(deck_run_spec_loading(body))
            assert timer.initial_step_size == 1.0

    class TestWellControlSpec:
        def test_deck_wells_use_hydrostatic_connection_pressures(self) -> None:
            assert (
                load_well_control_spec(deck_run_spec_loading(WELLS)).connection_pressure_mode
                == ConnectionPressureMode.HYDROSTATIC
            )
            assert (
                load_well_control_spec(deck_run_spec_loading()).connection_pressure_mode
                == ConnectionPressureMode.HYDRAULIC
            )

        def test_tuning_can_raise_the_iteration_limits_but_never_lower_them(self) -> None:
            higher = load_well_control_spec(
                deck_run_spec_loading("TUNING\n /\n /\n 1* 1* 1* 1* 30 50 /\n")
            )
            lower = load_well_control_spec(
                deck_run_spec_loading("TUNING\n /\n /\n 1* 1* 1* 1* 4 4 /\n")
            )
            assert (higher.max_fixed_point_iterations, higher.max_bisection_iterations) == (30, 50)
            assert (lower.max_fixed_point_iterations, lower.max_bisection_iterations) == (20, 40)

    class TestRunSpec:
        def test_spe1(self) -> None:
            spec = load_run_spec(DeckFile(SPE1, encoding="utf-8"))
            assert spec.unit_system == UnitSystem.FIELD
            assert spec.start_date is not None and spec.start_date.year == 2015
            assert (
                spec.phases is not None
                and spec.phases.is_three_phase
                and spec.phases.dissolved_gas_in_oil
            )
            assert spec.timer is not None and spec.timer.unit_system == UnitSystem.FIELD
            assert spec.saturation_options.hysteresis_enabled is False
            assert spec.well_control.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC

        def test_hysteresis_comes_from_satopts(self) -> None:
            assert (
                load_run_spec(
                    deck_run_spec_loading("OIL\nGAS\nSATOPTS\n 'HYSTER' /\n")
                ).saturation_options.hysteresis_enabled
                is True
            )
            assert (
                load_run_spec(
                    deck_run_spec_loading("OIL\nGAS\nSATOPTS\n 'DIRECT' /\n")
                ).saturation_options.hysteresis_enabled
                is False
            )

        def test_newton_iterations_follow_a_non_default_newtmx_only(self) -> None:
            assert (
                load_run_spec(
                    deck_run_spec_loading("TUNING\n /\n /\n 20 /\n")
                ).newton_options.maximum_newton_iterations
                == 20
            )
            assert (
                load_run_spec(
                    deck_run_spec_loading("TUNING\n /\n /\n /\n")
                ).newton_options.maximum_newton_iterations
                == 10
            )
            assert (
                load_run_spec(
                    deck_run_spec_loading("TUNING\n /\n /\n 99 /\n")
                ).newton_options.maximum_newton_iterations
                == 10
            )

        def test_a_deck_with_no_phases_gives_none(self) -> None:
            assert load_run_spec(deck_run_spec_loading()).phases is None

    class TestPhasesDrivePvt:
        def test_requirements_follow_the_phases(self) -> None:
            three = read_deck_phases(deck_run_spec_loading("OIL\nWATER\nGAS\nDISGAS\n"))
            assert pvt_requirements(three) == {
                "all_of": ("PVTW",),
                "any_of": (("PVTO", "PVCO"), ("PVTG", "PVDG")),
            }
            gas_water = read_deck_phases(deck_run_spec_loading("GAS\nWATER\n"))
            assert pvt_requirements(gas_water) == {
                "all_of": ("PVTW",),
                "any_of": (("PVTG", "PVDG"),),
            }
            co2 = read_deck_phases(deck_run_spec_loading("GAS\nWATER\nCO2STORE\n"))
            assert pvt_requirements(co2) == {"all_of": (), "any_of": ()}

        def test_vaporized_water_is_read_but_reported_as_not_modelled(self) -> None:
            with pytest.warns(UserWarning, match="VAPWAT.*not modelled"):
                phases = read_deck_phases(deck_run_spec_loading("GAS\nWATER\nVAPWAT\n"))
            assert phases.vaporized_water

        def test_a_deck_without_vaporized_water_does_not_warn(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                read_deck_phases(deck_run_spec_loading("GAS\nWATER\nDISGASW\n"))

        def test_a_gas_water_deck_loads_with_no_oil_table(self) -> None:
            pvt = PVT.from_deck(deck_run_spec_loading(GAS_WATER_DECK), temperature=150.0)
            region = pvt.regions[1]
            assert region.tables.oil is None
            assert region.tables.gas is not None and region.tables.water is not None

        def test_a_table_the_phases_need_is_reported_before_parsing(self) -> None:
            with pytest.raises(ValidationError, match="`PVTW`"):
                PVT.from_deck(
                    deck_run_spec_loading("GAS\nWATER\nPVDG\n 1000 1.0 0.02\n 5000 0.5 0.03 /\n"),
                    temperature=150.0,
                )

        def test_tables_of_an_undeclared_phase_are_left_unread(self) -> None:
            body = "OIL\nWATER\nPVDO\n 1000 1.1 1\n 5000 1.05 1.2 /\nPVTW\n 3000 1.02 3e-6 0.5 0 /\nPVDG\n 1 1 1 /\n"
            region = PVT.from_deck(deck_run_spec_loading(body), temperature=150.0).regions[1]
            assert region.tables.gas is None and region.tables.oil is not None

        def test_a_co2_storage_deck_gets_computed_gas_and_water_tables(self) -> None:
            region = PVT.from_deck(
                deck_run_spec_loading("GAS\nWATER\nCO2STORE\n"), temperature=150.0
            ).regions[1]
            assert region.tables.oil is None
            assert region.tables.gas is not None and region.tables.water is not None

    class TestGravity:
        def test_gravity_becomes_densities_from_the_correlation_and_standard_constants(
            self,
        ) -> None:
            from bores import correlations
            from bores.constants import c
            from bores.units import get_conversion_factors

            to_deck = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)["density"]
            record = load_density_records(deck_run_spec_loading("GRAVITY\n 45 1.0 0.8 /\n"))[0][0]
            oil_gravity = correlations.compute_oil_specific_gravity_from_api_gravity(
                oil_api_gravity=45.0
            )
            assert record["oil"] == pytest.approx(
                oil_gravity * c.STANDARD_WATER_DENSITY_IMPERIAL * to_deck
            )
            assert record["water"] == pytest.approx(c.STANDARD_WATER_DENSITY_IMPERIAL * to_deck)
            assert record["gas"] == pytest.approx(0.8 * c.STANDARD_AIR_DENSITY_IMPERIAL * to_deck)

        def test_it_follows_the_runtime_constants(self) -> None:
            from bores.constants import Constants, ConstantsContext

            with ConstantsContext(Constants({"STANDARD_WATER_DENSITY_IMPERIAL": 63.0})):
                water = load_density_records(
                    DeckFile("FIELD\nSPECGRID\n 2 2 1 1 F /\nGRAVITY\n 45 1.0 0.8 /\n")
                )[0][0]["water"]
            assert water == pytest.approx(63.0)

        def test_density_wins_over_gravity_and_neither_gives_none(self) -> None:
            both = load_density_records(
                deck_run_spec_loading("GRAVITY\n 45 1.0 0.8 /\nDENSITY\n 800 1000 1 /\n")
            )
            assert both[0][0]["oil"] == 800.0
            assert load_density_records(deck_run_spec_loading()) is None

        def test_field_units_need_no_conversion(self) -> None:
            from bores.constants import c

            record = load_density_records(
                DeckFile("FIELD\nSPECGRID\n 2 2 1 1 F /\nGRAVITY\n 45 1.0 0.8 /\n")
            )[0][0]
            assert record["water"] == pytest.approx(c.STANDARD_WATER_DENSITY_IMPERIAL)

    class TestPorv:
        def test_porv_overrides_poro_through_the_porosity_that_reproduces_it(self) -> None:
            deck_file, grid = small_grid("PORO\n 4*0.2 /\nNTG\n 4*0.5 /\nPORV\n 100 200 250 0 /\n")
            rock = Rock.from_deck(deck_file, grid=grid)
            pore_volume = rock.porosity * rock.net_to_gross * grid.cell_volumes
            np.testing.assert_allclose(pore_volume, [100, 200, 250, 0])

        def test_porv_alone_is_enough(self) -> None:
            deck_file, grid = small_grid("PORV\n 4*500 /\n")
            rock = Rock.from_deck(deck_file, grid=grid)
            np.testing.assert_allclose(rock.porosity * grid.cell_volumes, 500.0)

        def test_without_porv_poro_is_used_unchanged(self) -> None:
            deck_file, grid = small_grid("PORO\n 4*0.2 /\n")
            np.testing.assert_allclose(Rock.from_deck(deck_file, grid=grid).porosity, 0.2)

        def test_a_pore_volume_larger_than_the_bulk_volume_is_rejected(self) -> None:
            deck_file, grid = small_grid("PORV\n 4*5000 /\n")  # bulk volume is 10 x 10 x 5 = 500
            with pytest.raises(ValidationError, match="porosity above 1"):
                Rock.from_deck(deck_file, grid=grid)

        def test_a_pore_volume_in_a_cell_with_no_net_rock_is_rejected(self) -> None:
            deck_file, grid = small_grid("NTG\n 0 3*1 /\nPORV\n 4*100 /\n")
            with pytest.raises(ValidationError, match="no bulk volume"):
                Rock.from_deck(deck_file, grid=grid)

        def test_neither_keyword_is_reported(self) -> None:
            deck_file, grid = small_grid("")
            with pytest.raises(ValidationError, match=r"PORO.*PORV"):
                Rock.from_deck(deck_file, grid=grid)

    class TestDimensions:
        def test_spe1_is_within_its_own_limits(self) -> None:
            assert check_deck_dimensions(DeckFile(SPE1, encoding="utf-8")) == []

        def test_each_exceeded_limit_is_named(self) -> None:
            body = (
                "TABDIMS\n 1 1 /\nEQLDIMS\n 1 /\nWELLDIMS\n 1 /\nVFPPDIMS\n 5 5 5 5 5 0 /\n"
                "SWOF\n 0.2 0 1 0\n 1 1 0 0 /\n 0.2 0 1 0\n 1 1 0 0 /\n"
                "PVTW\n 3000 1 3e-6 .5 0 /\n 3000 1 3e-6 .5 0 /\n"
                "EQUIL\n 1000 3000 1100 0 900 0 /\n 1000 3000 1100 0 900 0 /\n"
                "WELSPECS\n 'A' 'G' 1 1 1* OIL /\n 'B' 'G' 2 2 1* OIL /\n/\n"
            )
            problems = check_deck_dimensions(deck_run_spec_loading(body))
            text = "\n".join(problems)
            for item in (
                "num_saturation_tables",
                "num_pvt_tables",
                "max_equilibration_regions",
                "max_wells",
            ):
                assert item in text

        def test_a_dimension_keyword_the_deck_omits_is_not_enforced(self) -> None:
            assert (
                check_deck_dimensions(
                    deck_run_spec_loading(
                        "WELSPECS\n 'A' 'G' 1 1 1* OIL /\n 'B' 'G' 2 2 1* OIL /\n/\n"
                    )
                )
                == []
            )

        def test_exceeding_a_limit_warns_and_does_not_fail(self) -> None:
            with pytest.warns(DeckDimensionWarning, match="Eclipse would reject"):
                warn_deck_dimensions(
                    deck_run_spec_loading(
                        "WELLDIMS\n 1 /\nWELSPECS\n 'A' 'G' 1 1 1* OIL /\n 'B' 'G' 2 2 1* OIL /\n/\n"
                    )
                )

    def test_a_real_deck_loads_a_case_with_the_deck_derived_run_spec(self) -> None:
        from bores.simulation.case import load_case

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            case = load_case(DeckFile(SPE1, encoding="utf-8"), temperature=200.0)
        assert case.runspec.phases is not None and case.runspec.phases.is_three_phase
        assert case.runspec.timer is not None
