"""`validate` cascades through a model, collects every finding, and raises once."""

import logging

import attrs
import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import CaseValidationError, ValidationError
from bores.simulation.case import load_case
from bores.timestep.control import Timer
from bores.validation import Severity, ValidationReport, validator


@pytest.fixture(scope="module")
def case():
    return load_case(
        DeckFile.from_file("data/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )


def broken(case, *, porosity=None, state_changes=None):
    reservoir = case.model.reservoir
    if porosity is not None:
        # Corrupt the values after construction, which is what `validate` is there to catch.
        rock = attrs.evolve(reservoir.rock, porosity=reservoir.rock.porosity.copy())
        rock.porosity[:] = porosity
        reservoir = type(reservoir)(grid=reservoir.grid, rock=rock, regions=reservoir.regions)
    state = attrs.evolve(case.initial_state, **(state_changes or {}))
    return attrs.evolve(case, model=case.model._replace(reservoir=reservoir), initial_state=state)


def test_report_collects_scopes_and_drops_repeats():
    report = ValidationReport()
    with report.scope("PVT region 2"):
        report.error("Table", "bad")
        report.error("Table", "bad")
    report.warn("Rock", "odd")
    assert [str(i) for i in report.issues] == [
        "[error] PVT region 2 > Table: bad",
        "[warning] Rock: odd",
    ]
    assert not report.passed


def test_alone_a_validator_raises_once_with_every_error_and_logs_warnings(caplog):
    class Thing:
        @validator
        def validate(self, report):
            report.error(self, "first")
            report.error(self, "second")
            report.warn(self, "careful")

    with caplog.at_level(logging.WARNING), pytest.raises(ValidationError) as raised:
        Thing().validate()
    assert "2 error(s)" in str(raised.value)
    assert "first" in str(raised.value) and "second" in str(raised.value)
    assert "careful" in caplog.text

    report = ValidationReport()
    Thing().validate(report)
    assert len(report.errors) == 2 and report.warnings[0].severity is Severity.WARNING


def test_a_clean_case_has_no_findings(case):
    report = ValidationReport()
    case.validate(report)
    assert report.issues == []


def test_a_broken_case_reports_every_problem_at_once(case):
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


def test_a_region_number_without_a_table_is_reported(case):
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


def test_a_state_with_the_wrong_cell_count_is_reported(case):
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


def test_zero_permeability_is_a_warning_not_an_error(case):
    rock = case.model.reservoir.rock
    x = rock.absolute_permeability.x.copy()
    x[0] = 0.0
    changed = attrs.evolve(
        rock, absolute_permeability=attrs.evolve(rock.absolute_permeability, x=x)
    )
    report = ValidationReport()
    changed.validate(report)
    assert report.passed and len(report.warnings) == 1


def test_a_timer_still_fails_fast_when_built_badly():
    with pytest.raises(ValidationError, match="simulation_time"):
        Timer(simulation_time=-1, initial_step_size=1, maximum_step_size=2, minimum_step_size=0.5)


def test_a_vfp_table_whose_bhp_falls_with_thp_is_a_warning(case):
    from bores.wells.hydraulics.vfp import VFPTable

    wells = case.model.wells
    assert wells is not None
    table = _small_vfp_table(VFPTable)
    report = ValidationReport()
    table.validate(report)
    assert report.passed and len(report.warnings) == 1


def _small_vfp_table(VFPTable):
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
