"""The two-phase correlations give the same physical pressure drop in every unit system."""

import typing

import pytest

from bores.types import UnitSystem
from bores.units import get_conversion_factors
from bores.wells.hydraulics import beggs_and_brill, hagedorn_brown
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore

# A segment in field units: ft, ft/s, lbm/ft3, cP, dyne/cm, psi
FIELD_STATE = {
    "length": 500.0,
    "superficial_liquid_velocity": 1.5,
    "superficial_gas_velocity": 9.0,
    "liquid_density": 50.0,
    "gas_density": 4.0,
    "liquid_viscosity": 1.2,
    "gas_viscosity": 0.015,
    "liquid_surface_tension": 25.0,
}
FIELD_DIAMETER = 0.25
FIELD_PRESSURE = 1800.0
FACTORS = {
    unit_system: get_conversion_factors(UnitSystem.FIELD, unit_system)
    for unit_system in (UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI)
}


def express(unit_system: UnitSystem) -> tuple[dict[str, float], float, float]:
    """`FIELD_STATE`, the diameter and the pressure in the units of `unit_system`."""
    factors = FACTORS[unit_system]
    state = dict(FIELD_STATE)
    for name in ("length", "superficial_liquid_velocity", "superficial_gas_velocity"):
        state[name] = FIELD_STATE[name] * factors["length"]
    for name in ("liquid_density", "gas_density"):
        state[name] = FIELD_STATE[name] * factors["density"]
    for name in ("liquid_viscosity", "gas_viscosity"):
        state[name] = FIELD_STATE[name] * factors["viscosity"]
    return state, FIELD_DIAMETER * factors["length"], FIELD_PRESSURE * factors["pressure"]


def drop_in_field_units(drop: typing.Any, unit_system: UnitSystem) -> tuple[float, ...]:
    factor = 1.0 / FACTORS[unit_system]["pressure"]
    return tuple(float(part) * factor for part in drop)


@pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
class TestPressureDropAcrossUnitSystems:
    def test_hagedorn_brown_drop_is_the_same_physical_drop(self, unit_system: UnitSystem) -> None:
        field = hagedorn_brown_wellbore(
            tubing_inner_diameter=FIELD_DIAMETER, unit_system=UnitSystem.FIELD
        ).options
        state, diameter, pressure = express(unit_system)
        other = hagedorn_brown_wellbore(
            tubing_inner_diameter=diameter, unit_system=unit_system
        ).options
        reference = hagedorn_brown.compute_segment_drop(
            model=field,
            inclination_from_vertical=0.0,
            pressure=FIELD_PRESSURE,
            is_injector=False,
            **FIELD_STATE,
        )
        drop = hagedorn_brown.compute_segment_drop(
            model=other,
            inclination_from_vertical=0.0,
            pressure=pressure,
            is_injector=False,
            **state,
        )
        assert drop_in_field_units(drop, unit_system) == pytest.approx(
            tuple(float(part) for part in reference), rel=1e-6
        )

    def test_beggs_and_brill_drop_is_the_same_physical_drop(self, unit_system: UnitSystem) -> None:
        field = beggs_and_brill_wellbore(
            tubing_inner_diameter=FIELD_DIAMETER, unit_system=UnitSystem.FIELD
        ).options
        state, diameter, pressure = express(unit_system)
        other = beggs_and_brill_wellbore(
            tubing_inner_diameter=diameter, unit_system=unit_system
        ).options
        reference = beggs_and_brill.compute_segment_drop(
            model=field,
            inclination_from_vertical=0.3,
            local_pressure=FIELD_PRESSURE,
            is_injector=False,
            **FIELD_STATE,
        )
        drop = beggs_and_brill.compute_segment_drop(
            model=other,
            inclination_from_vertical=0.3,
            local_pressure=pressure,
            is_injector=False,
            **state,
        )
        assert drop_in_field_units(drop, unit_system) == pytest.approx(
            tuple(float(part) for part in reference), rel=1e-6
        )
