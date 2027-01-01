"""Saturation functions from plain columns of numbers."""

import numpy as np
import numpy.typing as npt

from bores.arrays import array
from bores.blackoil.satfunc.capillary_pressure import (
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.mixing_rules import MixingRule
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.errors import ValidationError
from bores.types import FluidPhase, UnitSystem

__all__ = ["build_satfunc_from_tables"]


def build_satfunc_from_tables(
    *,
    water_saturation: npt.ArrayLike,
    water_relperm: npt.ArrayLike,
    oil_water_relperm: npt.ArrayLike,
    gas_saturation: npt.ArrayLike | None = None,
    gas_relperm: npt.ArrayLike | None = None,
    oil_gas_relperm: npt.ArrayLike | None = None,
    water_capillary_pressure: npt.ArrayLike | None = None,
    gas_capillary_pressure: npt.ArrayLike | None = None,
    mixing_rule: MixingRule | str = "eclipse_rule",
    unit_system: UnitSystem = UnitSystem.FIELD,
) -> SatFunc:
    """
    Builds the saturation functions of one region from its curves, as `SWOF` and `SGOF` give them.

    Water with oil is read against water saturation, gas with oil against gas saturation. Leave
    the gas curves out for a run of water and oil. Use `SatFunc` and the table classes themselves
    for several regions, hysteresis or analytic curves.

    :param water_saturation: Water saturations, increasing.
    :param water_relperm: Water relative permeability at each.
    :param oil_water_relperm: Oil relative permeability with water at each.
    :param gas_saturation: Gas saturations, increasing.
    :param gas_relperm: Gas relative permeability at each.
    :param oil_gas_relperm: Oil relative permeability with gas at each.
    :param water_capillary_pressure: Oil-water capillary pressure at each water saturation.
    :param gas_capillary_pressure: Gas-oil capillary pressure at each gas saturation.
    :param mixing_rule: How the oil relative permeability is found with three phases.
    :param unit_system: The unit system of the capillary pressures.
    :returns: The saturation functions, region 1.
    :raises ValidationError: If a gas curve is given without the others.
    """
    gas = (gas_saturation, gas_relperm, oil_gas_relperm)
    has_gas = all(column is not None for column in gas)
    if not has_gas and any(column is not None for column in (*gas, gas_capillary_pressure)):
        raise ValidationError(
            "Give `gas_saturation`, `gas_relperm` and `oil_gas_relperm` together."
        )

    sw = array(water_saturation, name="water_saturation")
    oil_water = TwoPhaseRelPermTable(
        wetting_phase=FluidPhase.WATER,
        non_wetting_phase=FluidPhase.OIL,
        reference_saturation=sw,
        wetting_phase_relative_permeability=array(water_relperm, name="water_relperm"),
        non_wetting_phase_relative_permeability=array(oil_water_relperm, name="oil_water_relperm"),
    )
    has_capillary = water_capillary_pressure is not None or gas_capillary_pressure is not None
    water_oil_capillary = None
    if has_capillary:
        water_oil_capillary = TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=sw,
            capillary_pressure=np.zeros_like(sw)
            if water_capillary_pressure is None
            else array(water_capillary_pressure, name="water_capillary_pressure"),
            unit_system=unit_system,
        )

    if not has_gas:
        tables = SatFuncTables(
            relative_permeability=oil_water, capillary_pressure=water_oil_capillary
        )
        return SatFunc({1: tables}, unit_system=unit_system)

    sg = array(gas_saturation, name="gas_saturation")  # type: ignore[arg-type]
    gas_oil = TwoPhaseRelPermTable(
        wetting_phase=FluidPhase.OIL,
        non_wetting_phase=FluidPhase.GAS,
        reference_saturation=sg,
        reference_phase="non_wetting",
        wetting_phase_relative_permeability=array(oil_gas_relperm, name="oil_gas_relperm"),  # type: ignore[arg-type]
        non_wetting_phase_relative_permeability=array(gas_relperm, name="gas_relperm"),  # type: ignore[arg-type]
    )
    capillary = None
    if water_oil_capillary is not None:
        capillary = ThreePhaseCapillaryPressureTable(
            oil_water_table=water_oil_capillary,
            gas_oil_table=TwoPhaseCapillaryPressureTable(
                wetting_phase=FluidPhase.OIL,
                non_wetting_phase=FluidPhase.GAS,
                reference_saturation=sg,
                reference_phase="non_wetting",
                capillary_pressure=np.zeros_like(sg)
                if gas_capillary_pressure is None
                else array(gas_capillary_pressure, name="gas_capillary_pressure"),
                unit_system=unit_system,
            ),
        )
    relperm = ThreePhaseRelPermTable(
        oil_water_table=oil_water, gas_oil_table=gas_oil, mixing_rule=mixing_rule
    )
    return SatFunc(
        {1: SatFuncTables(relative_permeability=relperm, capillary_pressure=capillary)},
        unit_system=unit_system,
    )
