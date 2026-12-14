"""The check that a gas density table is not in the wrong unit system."""

import warnings

import numpy as np
import pytest

from bores.blackoil.pvt.data import PVTData
from bores.blackoil.pvt.tables import check_physical_consistency
from bores.types import FluidPhase, UnitSystem

KG_PER_M3_PER_LBM_PER_FT3 = 16.018463


def gas_data(density: float, unit_system: UnitSystem) -> PVTData:
    return PVTData(
        phase=FluidPhase.GAS,
        pressures=np.array([1000.0, 2000.0]),
        temperatures=np.array([100.0, 200.0]),
        density_table=np.full((2, 2), density),
        dtype=np.float64,
        unit_system=unit_system,
    )


def test_dense_co2_in_field_units_is_not_reported():
    """CO2 at 440 bar and 32 C is about 1000 kg/m3, which is 62 lbm/ft3."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_physical_consistency(gas_data(62.0, UnitSystem.FIELD))


def test_dense_co2_in_metric_units_is_not_reported():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_physical_consistency(gas_data(62.0 * KG_PER_M3_PER_LBM_PER_FT3, UnitSystem.METRIC))


def test_a_density_no_gas_reaches_is_reported():
    with pytest.warns(UserWarning, match="Gas density table"):
        check_physical_consistency(gas_data(90.0, UnitSystem.FIELD))


def test_a_field_table_read_as_metric_is_reported():
    """Natural gas at about 14 lbm/ft3 is 224 kg/m3, so the same number in the wrong unit is caught."""
    with pytest.warns(UserWarning, match="Gas density table"):
        check_physical_consistency(gas_data(224.0, UnitSystem.FIELD))
