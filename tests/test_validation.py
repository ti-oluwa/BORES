"""`validate` cascades through a model, collects every finding, and raises once."""

import logging

import attrs
import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
from bores.deck import DeckFile
from bores.errors import CaseValidationError, ValidationError
from bores.simulation.case import SimulationCase, load_case
from bores.timestep.control import Timer
from bores.types import FloatArray, Number, OneDimension
from bores.validation import Severity, ValidationReport, validator
from bores.wells.hydraulics.vfp import VFPTable


@pytest.fixture(scope="module")
def case() -> SimulationCase:
    return load_case(
        DeckFile.from_file("data/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )


def broken(
    case: SimulationCase,
    *,
    porosity: FloatArray[OneDimension] | None = None,
    state_changes: dict[str, FloatArray[OneDimension]] | None = None,
) -> SimulationCase:
    reservoir = case.model.reservoir
    if porosity is not None:
        # Corrupt the values after construction, which is what `validate` is there to catch.
        rock = attrs.evolve(reservoir.rock, porosity=reservoir.rock.porosity.copy())
        rock.porosity[:] = porosity
        reservoir = type(reservoir)(grid=reservoir.grid, rock=rock, regions=reservoir.regions)
    state = attrs.evolve(case.initial_state, **(state_changes or {}))
    return attrs.evolve(case, model=case.model._replace(reservoir=reservoir), initial_state=state)


def test_report_collects_scopes_and_drops_repeats() -> None:
    report = ValidationReport()
    with report.scope(label="PVT region 2"):
        report.error(source="Table", message="bad")
        report.error(source="Table", message="bad")
    report.warn(source="Rock", message="odd")
    assert [str(i) for i in report.issues] == [
        "[error] PVT region 2 > Table: bad",
        "[warning] Rock: odd",
    ]
    assert not report.passed


def test_alone_a_validator_raises_once_with_every_error_and_logs_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Thing:
        @validator
        def validate(self, report: ValidationReport) -> None:
            report.error(source=self, message="first")
            report.error(source=self, message="second")
            report.warn(source=self, message="careful")

    with caplog.at_level(logging.WARNING), pytest.raises(ValidationError) as raised:
        Thing().validate()
    assert "2 error(s)" in str(raised.value)
    assert "first" in str(raised.value) and "second" in str(raised.value)
    assert "careful" in caplog.text

    report = ValidationReport()
    Thing().validate(report=report)
    assert len(report.errors) == 2 and report.warnings[0].severity is Severity.WARNING


@pytest.mark.integration
def test_a_clean_case_has_no_findings(case: SimulationCase) -> None:
    report = ValidationReport()
    case.validate(report=report)
    assert report.issues == []


@pytest.mark.integration
def test_a_broken_case_reports_every_problem_at_once(case: SimulationCase) -> None:
    porosity = case.model.reservoir.rock.porosity.copy()
    porosity[0] = 1.4
    pressure = case.initial_state.pressure.copy()
    pressure[0] = -5.0
    saturation = case.initial_state.gas_saturation.copy()
    saturation[2] += 0.2
    bad = broken(
        case, porosity=porosity, state_changes={"pressure": pressure, "gas_saturation": saturation}
    )
    with pytest.raises(CaseValidationError) as raised:
        bad.validate()
    message = str(raised.value)
    assert "Rock" in message and "`porosity` must lie in [0, 1]" in message
    assert "`pressure` must be positive" in message
    assert "Saturations do not add up to 1" in message


@pytest.mark.integration
def test_a_region_number_without_a_table_is_reported(case: SimulationCase) -> None:
    regions = case.model.reservoir.regions
    assert regions is not None and regions.pvt_region is not None
    pvt_region = regions.pvt_region.copy()
    pvt_region[0] = 99
    reservoir = case.model.reservoir
    bad_reservoir = type(reservoir)(
        grid=reservoir.grid,
        rock=reservoir.rock,
        regions=attrs.evolve(regions, pvt_region=pvt_region),
    )
    report = ValidationReport()
    from bores.blackoil.model import BlackOilModel

    BlackOilModel(reservoir=bad_reservoir, fluid=case.model.fluid).validate(report)
    assert any("pvt_region" in issue.message and "99" in issue.message for issue in report.errors)


@pytest.mark.integration
def test_a_state_with_the_wrong_cell_count_is_reported(case: SimulationCase) -> None:
    short = {
        name: getattr(case.initial_state, name)[:-1]
        for name in (
            "pressure",
            "temperature",
            "oil_saturation",
            "water_saturation",
            "gas_saturation",
            "solution_gor",
            "oil_bubble_point_pressure",
        )
    }
    report = ValidationReport()
    broken(case, state_changes=short).validate(report)
    assert any("initial state has" in issue.message for issue in report.errors)


@pytest.mark.integration
def test_zero_permeability_is_a_warning_not_an_error(case: SimulationCase) -> None:
    rock = case.model.reservoir.rock
    x = rock.absolute_permeability.x.copy()
    x[0] = 0.0
    changed = attrs.evolve(
        rock, absolute_permeability=attrs.evolve(rock.absolute_permeability, x=x)
    )
    report = ValidationReport()
    changed.validate(report=report)
    assert report.passed and len(report.warnings) == 1


def test_a_timer_still_fails_fast_when_built_badly() -> None:
    with pytest.raises(ValidationError, match="simulation_time"):
        Timer(simulation_time=-1, initial_step_size=1, maximum_step_size=2, minimum_step_size=0.5)


@pytest.mark.integration
def test_a_vfp_table_whose_bhp_falls_with_thp_is_a_warning(case: SimulationCase) -> None:
    from bores.wells.hydraulics.vfp import VFPTable

    wells = case.model.wells
    assert wells is not None
    table = _small_vfp_table(VFPTable)
    report = ValidationReport()
    table.validate(report=report)
    assert report.passed and len(report.warnings) == 1


def _small_vfp_table(VFPTable: type[VFPTable]) -> VFPTable:
    from bores.wells.base import WellType
    from bores.wells.hydraulics.vfp import (
        VFPData,
        VFPFlowType,
        VFPGasFractionType,
        VFPWaterFractionType,
    )

    bhps = np.array([500.0, 400.0]).reshape(1, 2, 1, 1, 1)
    data = VFPData(
        table_number=1,
        well_type=WellType.PRODUCER,
        datum_depth=8000.0,
        flow_type=VFPFlowType.LIQUID,
        water_fraction_type=VFPWaterFractionType.WATER_CUT,
        gas_fraction_type=VFPGasFractionType.GAS_OIL_RATIO,
        flow_rates=np.array([1000.0]),
        thps=np.array([100.0, 200.0]),
        water_fractions=np.array([0.0]),
        gas_fractions=np.array([0.0]),
        bhps=bhps,
    )
    return VFPTable(data)


def relperm(
    wetting: list[Number], non_wetting: list[Number], reference_phase: str = "wetting"
) -> TwoPhaseRelPermTable:
    from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
    from bores.types import FluidPhase

    return TwoPhaseRelPermTable(
        wetting_phase=FluidPhase.WATER,
        non_wetting_phase=FluidPhase.OIL,
        reference_saturation=[0.2, 0.5, 0.8],
        wetting_phase_relative_permeability=wetting,
        non_wetting_phase_relative_permeability=non_wetting,
        reference_phase=reference_phase,
    )


def capillary(
    values: list[Number], reference_phase: str = "wetting"
) -> TwoPhaseCapillaryPressureTable:
    from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
    from bores.types import FluidPhase

    return TwoPhaseCapillaryPressureTable(
        wetting_phase=FluidPhase.WATER,
        non_wetting_phase=FluidPhase.OIL,
        reference_saturation=[0.2, 0.5, 0.8],
        capillary_pressure=values,
        reference_phase=reference_phase,
    )


def test_a_sensible_relperm_and_capillary_table_have_no_findings() -> None:
    report = ValidationReport()
    relperm([0.0, 0.3, 1.0], [1.0, 0.4, 0.0]).validate(report)
    capillary([5.0, 1.0, 0.0]).validate(report)
    assert report.issues == []


def test_relperm_values_out_of_range_are_an_error() -> None:
    report = ValidationReport()
    relperm([0.0, 0.3, 1.5], [1.0, 0.4, 0.0]).validate(report)
    assert len(report.errors) == 1 and "[0, 1]" in report.errors[0].message


def test_relperm_moving_the_wrong_way_is_a_warning() -> None:
    report = ValidationReport()
    relperm([0.0, 0.6, 0.3], [0.0, 0.4, 1.0]).validate(report)
    assert report.passed and len(report.warnings) == 2


def test_relperm_direction_flips_when_indexed_by_the_non_wetting_phase() -> None:
    report = ValidationReport()
    relperm([1.0, 0.3, 0.0], [0.0, 0.4, 1.0], reference_phase="non_wetting").validate(report)
    assert report.issues == []


def test_capillary_pressure_rising_with_wetting_saturation_is_a_warning() -> None:
    report = ValidationReport()
    capillary([0.0, 1.0, 5.0]).validate(report)
    assert report.passed and len(report.warnings) == 1


def test_option_classes_flag_what_they_can_see() -> None:
    from bores.simulation.options import (
        EquilibrationOptions,
        MessageLimits,
        OutputOptions,
        PhysicsOptions,
        SaturationOptions,
        StepLimitOptions,
    )

    report = ValidationReport()
    SaturationOptions(unrecognized=frozenset({"FOO"})).validate(report)
    EquilibrationOptions(irreversible_threshold_pressures=True).validate(report)
    PhysicsOptions(capillary_effects_enabled=False, capillary_strength_factor=2.0).validate(report)
    StepLimitOptions(cfl_threshold=1.5).validate(report)
    assert report.passed and len(report.warnings) == 4

    for bad in (StepLimitOptions(cfl_threshold=0.0),):
        with pytest.raises(ValidationError, match="cfl_threshold"):
            bad.validate()
    limits = MessageLimits(error_stop_limit=-1)
    with pytest.raises(ValidationError, match="error_stop_limit"):
        OutputOptions(message_limits=limits).validate()


@pytest.mark.integration
def test_a_runspec_validates_its_options(case: SimulationCase) -> None:
    runspec = attrs.evolve(
        case.runspec,
        step_limit_options=attrs.evolve(case.runspec.step_limit_options, cfl_threshold=-1.0),
    )
    report = ValidationReport()
    runspec.validate(report=report)
    assert any("cfl_threshold" in issue.message for issue in report.errors)
