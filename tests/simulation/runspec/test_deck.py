"""Tests for `bores.simulation.runspec.deck`: loading run settings from a deck."""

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
from bores.deck.phases import DeckPhases, read_deck_phases
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.initialization import (
    initial_state_needs_equilibration,
    missing_initial_state_arrays,
)
from bores.reservoir.rock.model import Rock
from bores.simulation.runspec.deck import (
    get_scheduled_at_start,
    load_dissolution_limits,
    load_equilibration_options,
    load_minimum_pore_volume,
    load_model_dimensions,
    load_run_spec,
    load_saturation_options,
)
from bores.simulation.runspec.options.newton import NewtonOptions, StepLimitOptions
from bores.simulation.runspec.options.output import OutputOptions
from bores.simulation.runspec.options.physics import PhaseOptions, PhysicsOptions
from bores.simulation.runspec.options.wells import ConnectionPressureMode
from bores.types import Phases, UnitSystem
from bores.units import get_conversion_factors
from bores.wells.deck import load_well_solve_options
from tests.factories import SPE1_DECK

HEAD = "METRIC\nSPECGRID\n 2 2 1 1 F /\n"

FIELD_HEAD = "FIELD\nSPECGRID\n 2 2 1 1 F /\n"


def deck(body: str = "", head: str = HEAD) -> DeckFile:
    return DeckFile(head + body)


GROUPS = {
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
            assert not load_run_spec(
                deck_output_and_dissolution_options("NOECHO\n")
            ).output_options.echo_input

    class TestMinimumPoreVolume:
        def test_a_scalar_keyword_is_in_the_pore_volume_unit_of_the_deck(self) -> None:
            metric = load_minimum_pore_volume(deck("MINPV\n 40 /\n"))
            field = load_minimum_pore_volume(deck("MINPORV\n 40 /\n", head=FIELD_HEAD))
            assert metric == 40.0
            assert field == pytest.approx(40.0 * c.BARRELS_TO_CUBIC_FEET)

        def test_a_vector_replaces_the_scalar_and_is_converted(self) -> None:
            limits = load_minimum_pore_volume(
                deck("MINPV\n 99 /\nMINPVV\n 1 2 3 4 /\n", head=FIELD_HEAD)
            )
            np.testing.assert_allclose(
                limits, np.array([1.0, 2.0, 3.0, 4.0]) * c.BARRELS_TO_CUBIC_FEET
            )

        def test_the_cells_a_vector_leaves_unset_keep_the_scalar(self) -> None:
            limits = load_minimum_pore_volume(deck("MINPV\n 99 /\nMINPVV\n 1 0 3 0 /\n"))
            np.testing.assert_allclose(limits, [1.0, 99.0, 3.0, 99.0])

        def test_the_cells_a_vector_leaves_unset_have_no_limit_without_a_scalar(self) -> None:
            limits = load_minimum_pore_volume(deck("MINPVV\n 1 0 3 0 /\n"))
            np.testing.assert_allclose(limits, [1.0, 0.0, 3.0, 0.0])

        def test_a_deck_with_both_scalar_spellings_is_refused(self) -> None:
            with pytest.raises(ValidationError, match="MINPORV"):
                load_minimum_pore_volume(deck("MINPV\n 1 /\nMINPORV\n 2 /\n"))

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

        @staticmethod
        def phases_of(*, oil: bool, water: bool, gas: bool) -> Phases:
            return Phases(
                oil=oil,
                water=water,
                gas=gas,
                dissolved_gas_in_oil=False,
                vaporized_oil=False,
                dissolved_gas_in_water=False,
                vaporized_water=False,
                co2_storage=False,
            )

        @pytest.mark.parametrize(
            ("phases", "body", "needs_equilibration"),
            [
                pytest.param(
                    dict(oil=False, water=True, gas=True),
                    "PRESSURE\n 4*3000 /\nSWAT\n 4*0.2 /\n",
                    False,
                    id="gas-water: pressure and water give the gas",
                ),
                pytest.param(
                    dict(oil=False, water=True, gas=True),
                    "PRESSURE\n 4*3000 /\nSGAS\n 4*0.8 /\n",
                    False,
                    id="gas-water: pressure and gas give the water",
                ),
                pytest.param(
                    dict(oil=False, water=True, gas=True),
                    "SWAT\n 4*0.2 /\nSGAS\n 4*0.8 /\n",
                    True,
                    id="gas-water: no pressure",
                ),
                pytest.param(
                    dict(oil=False, water=True, gas=True),
                    "PRESSURE\n 4*3000 /\n",
                    True,
                    id="gas-water: no saturation",
                ),
                pytest.param(
                    dict(oil=True, water=True, gas=False),
                    "PRESSURE\n 4*3000 /\nSWAT\n 4*0.2 /\n",
                    False,
                    id="oil-water: pressure and water",
                ),
                pytest.param(
                    dict(oil=True, water=True, gas=False),
                    "PRESSURE\n 4*3000 /\nSOIL\n 4*0.8 /\n",
                    False,
                    id="oil-water: pressure and oil",
                ),
                pytest.param(
                    dict(oil=True, water=False, gas=True),
                    "PRESSURE\n 4*3000 /\nSGAS\n 4*0.2 /\n",
                    False,
                    id="oil-gas: pressure and gas",
                ),
                pytest.param(
                    dict(oil=True, water=True, gas=False),
                    "SWAT\n 4*0.2 /\n",
                    True,
                    id="oil-water: no pressure",
                ),
            ],
        )
        def test_a_two_phase_model_needs_pressure_and_one_saturation(
            self, phases: dict[str, bool], body: str, needs_equilibration: bool
        ) -> None:
            assert (
                initial_state_needs_equilibration(
                    deck_output_and_dissolution_options(body), phases=self.phases_of(**phases)
                )
                is needs_equilibration
            )

        def test_what_is_missing_is_named_for_the_phases_of_the_model(self) -> None:
            assert missing_initial_state_arrays(
                deck_output_and_dissolution_options("SWAT\n 4*0.2 /\n"),
                phases=self.phases_of(oil=True, water=True, gas=False),
            ) == ["`PRESSURE`"]
            assert missing_initial_state_arrays(
                deck_output_and_dissolution_options("PRESSURE\n 4*3000 /\n"),
                phases=self.phases_of(oil=True, water=True, gas=False),
            ) == ["`SWAT` or `SOIL`"]
            assert missing_initial_state_arrays(
                deck_output_and_dissolution_options("PRESSURE\n 4*3000 /\n"),
                phases=attrs.evolve(
                    self.phases_of(oil=True, water=True, gas=True),
                    dissolved_gas_in_oil=True,
                    vaporized_oil=True,
                ),
            ) == ["2 of `SWAT`, `SGAS` and `SOIL`", "`RS`", "`RV`"]


class TestRunSpecLoading:
    """Loading the run configuration, timer, well control settings, phases-driven PVT, `GRAVITY`, `PORV` and `*DIMS`."""

    class TestWellSolveOptions:
        def test_deck_wells_use_hydrostatic_connection_pressures(self) -> None:
            assert (
                load_well_solve_options(deck_run_spec_loading(WELLS)).connection_pressure_mode
                == ConnectionPressureMode.HYDROSTATIC
            )
            assert (
                load_well_solve_options(deck_run_spec_loading()).connection_pressure_mode
                == ConnectionPressureMode.HYDRAULIC
            )

        def test_tuning_can_raise_the_iteration_limits_but_never_lower_them(self) -> None:
            higher = load_well_solve_options(
                deck_run_spec_loading("TUNING\n /\n /\n 1* 1* 1* 1* 100 50 /\n")
            )
            lower = load_well_solve_options(
                deck_run_spec_loading("TUNING\n /\n /\n 1* 1* 1* 1* 4 4 /\n")
            )
            assert (higher.maximum_well_iterations, higher.maximum_well_pressure_iterations) == (
                100,
                50,
            )
            assert (lower.maximum_well_iterations, lower.maximum_well_pressure_iterations) == (
                60,
                40,
            )

    class TestStepLimitsFromTuning:
        def test_ddslim_and_ddplim_set_the_step_limits(self) -> None:
            spec = load_run_spec(
                deck_run_spec_loading("TUNING\n /\n /\n 1* 1* 1* 1* 1* 1* 500 0.2 /\n")
            )
            assert spec.step_limit_options.maximum_pressure_change == 500.0
            assert spec.step_limit_options.maximum_saturation_change == 0.2

        def test_a_deck_with_tuning_takes_the_keywords_own_pressure_limit_when_it_names_none(
            self,
        ) -> None:
            # A deck that has `TUNING` has set the limit, to the keyword's default (1e6, in the
            # deck's pressure units) where it gave none. BORES's own 1000 psi would stop a first
            # step that must raise pressure far more than that, as SPE10 does.
            spec = load_run_spec(
                deck_run_spec_loading("TUNING\n /\n /\n 1* 1* 1* 1* 1* 1* 1* 0.2 /\n")
            )
            assert spec.step_limit_options.maximum_pressure_change == 1e6
            assert spec.step_limit_options.maximum_saturation_change == 0.2

        def test_a_deck_without_tuning_keeps_the_default_pressure_limit(self) -> None:
            untuned = load_run_spec(deck_run_spec_loading())
            assert untuned.step_limit_options.maximum_pressure_change < 1e6

        def test_defaulted_tuning_items_leave_the_saturation_limit_and_free_the_pressure_one(
            self,
        ) -> None:
            spec = load_run_spec(deck_run_spec_loading("TUNING\n /\n /\n 1* /\n"))
            untuned = load_run_spec(deck_run_spec_loading())
            assert (
                spec.step_limit_options.maximum_saturation_change
                == untuned.step_limit_options.maximum_saturation_change
            )
            assert spec.step_limit_options.maximum_pressure_change == 1e6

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
            assert spec.well_solve.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC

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

        def test_newton_iterations_follow_newtmx_when_the_deck_has_a_tuning(self) -> None:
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
                == 12
            )
            assert (
                load_run_spec(deck_run_spec_loading()).newton_options.maximum_newton_iterations
                == NewtonOptions().maximum_newton_iterations
            )
            assert (
                load_run_spec(
                    deck_run_spec_loading("TUNING\n /\n /\n 99 /\n")
                ).newton_options.maximum_newton_iterations
                == 99
            )

        @pytest.mark.parametrize(
            ("iteration", "item"),
            [("0", "NEWTMX"), ("12 -1", "NEWTMN"), ("5 6", "NEWTMN"), ("12 1 0", "LITMAX")],
        )
        def test_an_invalid_iteration_limit_raises_naming_the_item(
            self, iteration: str, item: str
        ) -> None:
            with pytest.raises(ValidationError, match=item):
                load_run_spec(deck_run_spec_loading(f"TUNING\n /\n /\n {iteration} /\n"))

        def test_convergence_targets_follow_the_tuning_items_a_deck_sets(self) -> None:
            options = load_run_spec(
                deck_run_spec_loading("TUNING\n /\n 1* 1E-4 1E-6 1* 1* 0.05 /\n /\n")
            ).newton_options
            assert options.newton_tolerance == pytest.approx(1e-4)
            assert options.mass_balance_tolerance == pytest.approx(1e-6)
            assert options.relaxed_newton_tolerance == pytest.approx(0.05)

        def test_a_defaulted_cnv_target_is_taken_and_a_defaulted_mass_balance_target_is_left_to_the_options(
            self,
        ) -> None:
            options = load_run_spec(deck_run_spec_loading("TUNING\n /\n /\n /\n")).newton_options
            assert options.newton_tolerance == pytest.approx(1e-3)
            assert options.mass_balance_tolerance == NewtonOptions().mass_balance_tolerance
            assert options.relaxed_newton_tolerance == NewtonOptions().relaxed_newton_tolerance

        @pytest.mark.parametrize("litmax", [15, 80])
        def test_litmax_is_taken_as_the_linear_iteration_limit(self, litmax: int) -> None:
            options = load_run_spec(
                deck_run_spec_loading(f"TUNING\n /\n /\n 12 1 {litmax} /\n")
            ).newton_options
            assert options.maximum_linear_iterations == litmax

        def test_a_deck_without_tuning_keeps_the_newton_default_tolerance(self) -> None:
            options = load_run_spec(deck_run_spec_loading()).newton_options
            assert options.mass_balance_tolerance == NewtonOptions().mass_balance_tolerance
            assert options.newton_tolerance == NewtonOptions().newton_tolerance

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

        def test_vaporized_water_is_kept_for_a_co2_storage_deck(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                phases = read_deck_phases(deck_run_spec_loading("GAS\nWATER\nCO2STORE\nVAPWAT\n"))
            assert phases.vaporized_water

        def test_vaporized_water_is_kept_for_a_gas_and_water_deck(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                phases = read_deck_phases(deck_run_spec_loading("GAS\nWATER\nVAPWAT\n"))
            assert phases.vaporized_water

        def test_vaporized_water_is_kept_for_a_deck_with_oil(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                phases = read_deck_phases(deck_run_spec_loading("OIL\nGAS\nWATER\nVAPWAT\n"))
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
            from bores.constants import c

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
        from bores.simulation.case.deck import load_case

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            case = load_case(DeckFile(SPE1, encoding="utf-8"), temperature=200.0)
        assert case.runspec.phases is not None and case.runspec.phases.is_three_phase
        assert case.runspec.timer is not None


class TestLinearTolerance:
    @pytest.mark.parametrize(
        ("dimensions", "expected"),
        [("10 10 3", 1e-2), ("100 1 20", 1e-3), ("300 1 1", 1e-3)],
    )
    def test_only_a_three_dimensional_grid_is_solved_more_loosely(
        self, dimensions: str, expected: float
    ) -> None:
        spec = load_run_spec(DeckFile(f"RUNSPEC\nFIELD\nOIL\nWATER\nDIMENS\n {dimensions} /\n"))

        assert spec.newton_options.linear_tolerance == expected
