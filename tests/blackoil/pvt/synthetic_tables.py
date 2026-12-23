"""
Hand-built oil and wet-gas PVT tables from smooth analytic functions, for testing the state
(`Rs`/`Rv`) derivatives and the saturation-pressure modes without needing correlations.
"""

import types
from types import SimpleNamespace

import numpy as np

from bores.blackoil.pvt.data import PVTData
from bores.blackoil.pvt.regions import build_oil_data_from_pvdo
from bores.blackoil.pvt.static import StaticPVT
from bores.blackoil.pvt.tables import PVTTable, PVTTables
from bores.types import FloatArray, FluidPhase, Number, OneDimension, TwoDimensions, UnitSystem

PRESSURES = np.linspace(500.0, 6000.0, 23)
TEMPERATURES = np.array([150.0, 200.0, 250.0])
RS_AXIS = np.linspace(20.0, 800.0, 14)
RV_AXIS = np.linspace(0.0, 1.0e-4, 9)


def _solubility_coefficient(
    temperature: FloatArray[TwoDimensions] | Number,
) -> FloatArray[TwoDimensions] | Number:
    return 0.02 * (1.0 - 0.002 * (temperature - 150.0))


def solution_gor_at_saturation(
    pressure: FloatArray[TwoDimensions] | Number, temperature: FloatArray[TwoDimensions] | Number
) -> FloatArray[TwoDimensions] | Number:
    return _solubility_coefficient(temperature) * pressure**1.15


def bubble_point(
    solution_gor: FloatArray[OneDimension] | Number, temperature: Number
) -> FloatArray[OneDimension] | Number:
    return (solution_gor / _solubility_coefficient(temperature)) ** (1.0 / 1.15)


def _oil_fvf_at_saturation(
    pressure: FloatArray[TwoDimensions] | Number, temperature: FloatArray[TwoDimensions] | Number
) -> FloatArray[TwoDimensions] | Number:
    return (
        1.05
        + 5e-4 * solution_gor_at_saturation(pressure, temperature)
        + 2e-4 * (temperature - 150.0) / 50.0
    )


def _oil_viscosity_at_saturation(
    pressure: FloatArray[TwoDimensions] | Number, temperature: FloatArray[TwoDimensions] | Number
) -> FloatArray[TwoDimensions] | Number:
    return (
        2.0
        * np.exp(-0.0011 * solution_gor_at_saturation(pressure, temperature))
        * (1.0 - 0.003 * (temperature - 150.0))
    )


def _static_pvt() -> StaticPVT:
    """Stock-tank densities, which enable the undersaturated density correction."""
    return StaticPVT(stock_tank_oil_density=53.0, stock_tank_gas_density=0.0494)


def _oil_density_at_saturation(
    pressure: FloatArray[TwoDimensions], temperature: FloatArray[TwoDimensions]
) -> FloatArray[TwoDimensions]:
    return (
        56.0
        - 0.012 * solution_gor_at_saturation(pressure, temperature)
        - 0.01 * (temperature - 150.0)
        + 4e-4 * pressure
    )


def build_oil_table(
    with_undersaturated_tables: bool = False, dtype: np.dtype | None = None
) -> PVTTable:
    """
    An oil table. With `with_undersaturated_tables` the undersaturated `Bo` and `μo` are read
    from 3-D `(P, T, Rs)` tables, otherwise they come from the bubble-point value and the
    compressibility.
    """
    pressure_grid, temperature_grid = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    data = {
        "phase": FluidPhase.OIL,
        "pressures": PRESSURES,
        "temperatures": TEMPERATURES,
        "solution_gas_to_oil_ratios": RS_AXIS,
        "bubble_point_pressures": np.array([
            [bubble_point(rs, t) for t in TEMPERATURES] for rs in RS_AXIS
        ]),
        "viscosity_table": _oil_viscosity_at_saturation(pressure_grid, temperature_grid),
        "formation_volume_factor_table": _oil_fvf_at_saturation(pressure_grid, temperature_grid),
        "solution_gor_table": solution_gor_at_saturation(pressure_grid, temperature_grid),
        "compressibility_table": np.full_like(pressure_grid, 1.5e-5),
        "density_table": _oil_density_at_saturation(pressure_grid, temperature_grid),
        "dtype": dtype,
    }
    if with_undersaturated_tables:
        fvf = np.zeros((len(PRESSURES), len(TEMPERATURES), len(RS_AXIS)))
        viscosity = np.zeros_like(fvf)
        for k, rs in enumerate(RS_AXIS):
            for j, t in enumerate(TEMPERATURES):
                pb = bubble_point(rs, t)
                # Signed, so the branch extrapolates below the bubble point as a PVTO branch does
                excess = PRESSURES - pb
                fvf[:, j, k] = _oil_fvf_at_saturation(pb, t) * np.exp(-1.5e-5 * excess)
                viscosity[:, j, k] = _oil_viscosity_at_saturation(pb, t) * (1.0 + 4e-5 * excess)
        data["undersaturated_formation_volume_factor_table"] = fvf
        data["undersaturated_viscosity_table"] = viscosity
    return PVTTable(data=PVTData(**data), pvt=_static_pvt(), validate=False)


def _vaporization_coefficient(
    temperature: FloatArray[TwoDimensions] | Number,
) -> FloatArray[TwoDimensions] | Number:
    return 1.5e-8 * (1.0 + 0.001 * (temperature - 150.0))


def vaporized_oil_ratio_at_saturation(
    pressure: FloatArray[TwoDimensions], temperature: FloatArray[TwoDimensions]
) -> FloatArray[TwoDimensions]:
    return _vaporization_coefficient(temperature) * pressure


def dew_point(
    vaporized_oil_ratio: FloatArray[OneDimension] | Number, temperature: Number
) -> FloatArray[OneDimension] | Number:
    return vaporized_oil_ratio / _vaporization_coefficient(temperature)


def _gas_fvf_dry(
    pressure: FloatArray[TwoDimensions], temperature: FloatArray[TwoDimensions]
) -> FloatArray[TwoDimensions]:
    return 0.0283 * 0.9 * (temperature + 460.0) / pressure


def _gas_viscosity_dry(
    pressure: FloatArray[TwoDimensions], temperature: FloatArray[TwoDimensions]
) -> FloatArray[TwoDimensions]:
    return 0.012 + 2e-6 * pressure + 1e-5 * (temperature - 150.0)


def _gas_density_at_saturation(
    pressure: FloatArray[TwoDimensions], temperature: FloatArray[TwoDimensions]
) -> FloatArray[TwoDimensions]:
    return 0.0283 * 0 + 0.0763 * pressure / (0.9 * (temperature + 460.0)) * (
        1.0 + 800.0 * vaporized_oil_ratio_at_saturation(pressure, temperature)
    )


SALINITIES = np.array([0.0, 35000.0, 70000.0])
WATER_STOCK_TANK_DENSITY = 62.4


def gas_solubility_in_water(pressure: Number) -> Number:
    """`Rsw_sat(P)` of the synthetic gas table: smooth, positive and linear in pressure."""
    return 5.0 + 4e-3 * pressure


def build_water_table(dtype: np.dtype | None = None) -> PVTTable:
    """
    A water table whose water swells with dissolved gas: `Bw = Bw_gf + Rsw·DV/f` with
    `DV = 0.02 + 1e-6·P`. The viscosity does not depend on the dissolved gas, as in the model.
    """
    pressure_grid, _ = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    gas_free = 1.02 * np.exp(-3e-6 * (pressure_grid - 14.7))
    over_salinity = (len(PRESSURES), len(TEMPERATURES), len(SALINITIES))
    data = PVTData(
        phase=FluidPhase.WATER,
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        salinities=SALINITIES,
        viscosity_table=np.full(over_salinity, 0.5),
        formation_volume_factor_table=np.repeat(gas_free[..., None], len(SALINITIES), axis=2),
        density_table=np.repeat(
            (WATER_STOCK_TANK_DENSITY / gas_free)[..., None], len(SALINITIES), axis=2
        ),
        compressibility_table=np.full(over_salinity, 3e-6),
        gas_free_water_fvf_table=gas_free,
        dissolved_gas_volume_table=0.02 + 1e-6 * pressure_grid,
        dtype=dtype,
    )
    static = StaticPVT(
        stock_tank_oil_density=53.0,
        stock_tank_gas_density=0.0494,
        stock_tank_water_density=WATER_STOCK_TANK_DENSITY,
    )
    return PVTTable(data=data, pvt=static, validate=False)


def build_gas_table(
    dtype: np.dtype | None = None, z_slope: float = 4e-5, with_solubility_in_water: bool = False
) -> PVTTable:
    """A wet-gas table whose undersaturated `Bg` and `μg` come from 3-D `(P, T, Rv)` tables."""
    pressure_grid, temperature_grid = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    fvf = np.zeros((len(PRESSURES), len(TEMPERATURES), len(RV_AXIS)))
    viscosity = np.zeros_like(fvf)
    for k, rv in enumerate(RV_AXIS):
        fvf[:, :, k] = _gas_fvf_dry(pressure_grid, temperature_grid) * (1.0 + 2000.0 * rv)
        viscosity[:, :, k] = _gas_viscosity_dry(pressure_grid, temperature_grid) * (
            1.0 + 500.0 * rv
        )
    saturated_rv = vaporized_oil_ratio_at_saturation(pressure_grid, temperature_grid)
    data = {
        "phase": FluidPhase.GAS,
        "pressures": PRESSURES,
        "temperatures": TEMPERATURES,
        "vaporized_oil_ratios": RV_AXIS,
        "dew_point_pressures": np.array([
            [dew_point(rv, t) for t in TEMPERATURES] for rv in RV_AXIS
        ]),
        "vaporized_oil_ratio_table": saturated_rv,
        "viscosity_table": _gas_viscosity_dry(pressure_grid, temperature_grid)
        * (1.0 + 500.0 * saturated_rv),
        "formation_volume_factor_table": _gas_fvf_dry(pressure_grid, temperature_grid)
        * (1.0 + 2000.0 * saturated_rv),
        "compressibility_factor_table": 0.95 - z_slope * pressure_grid,
        "density_table": _gas_density_at_saturation(pressure_grid, temperature_grid),
        "undersaturated_formation_volume_factor_table": fvf,
        "undersaturated_viscosity_table": viscosity,
        "dtype": dtype,
    }
    if with_solubility_in_water:
        data["salinities"] = SALINITIES
        data["solubility_in_water_table"] = np.repeat(
            gas_solubility_in_water(pressure_grid)[..., None], len(SALINITIES), axis=2
        )
    return PVTTable(data=PVTData(**data), pvt=_static_pvt(), validate=False)


def build_dead_oil_table(dtype: np.dtype | None = None) -> PVTTable:
    """An oil table with no dissolved gas: `Bo`, `μo` and `ρo` read off pressure and temperature."""
    pressure_grid, temperature_grid = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    data = PVTData(
        phase=FluidPhase.OIL,
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        viscosity_table=_oil_viscosity_at_saturation(pressure_grid, temperature_grid),
        formation_volume_factor_table=_oil_fvf_at_saturation(pressure_grid, temperature_grid),
        density_table=_oil_density_at_saturation(pressure_grid, temperature_grid),
        dtype=dtype,
    )
    return PVTTable(data=data, pvt=_static_pvt(), validate=False)


def build_deck_dead_oil_table(dtype: np.dtype | None = None) -> PVTTable:
    """A dead oil as a deck's `PVDO` builds it, with an `Rs` table of zeros."""
    records = [
        {
            "pressure": float(pressure),
            "fvf": 1.2 - 2e-5 * pressure,
            "viscosity": 1.0 + 1e-4 * pressure,
        }
        for pressure in PRESSURES
    ]
    data = build_oil_data_from_pvdo(
        pvdo_records=records,
        density_record={"oil": 53.0},
        temperature=200.0,
        unit_system=UnitSystem.FIELD,
        dtype=dtype,
    )
    return PVTTable(data=data, pvt=_static_pvt(), validate=False)


def build_dry_gas_table(dtype: np.dtype | None = None) -> PVTTable:
    """A gas table with no vaporized oil: `Bg`, `μg` and `ρg` read off pressure and temperature."""
    pressure_grid, temperature_grid = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    data = PVTData(
        phase=FluidPhase.GAS,
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        viscosity_table=_gas_viscosity_dry(pressure_grid, temperature_grid),
        formation_volume_factor_table=_gas_fvf_dry(pressure_grid, temperature_grid),
        density_table=_gas_density_at_saturation(pressure_grid, temperature_grid),
        compressibility_factor_table=0.95 - 4e-5 * pressure_grid,
        dtype=dtype,
    )
    return PVTTable(data=data, pvt=_static_pvt(), validate=False)


def build_constant_salinity_water_table(dtype: np.dtype | None = None) -> PVTTable:
    """A water table of one salinity, with no dissolved gas to swell it."""
    pressure_grid, _ = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    gas_free = 1.02 * np.exp(-3e-6 * (pressure_grid - 14.7))
    shape = (len(PRESSURES), len(TEMPERATURES), 1)
    data = PVTData(
        phase=FluidPhase.WATER,
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        salinities=SALINITIES[1:2],
        viscosity_table=np.full(shape, 0.5),
        formation_volume_factor_table=gas_free[..., None],
        density_table=(WATER_STOCK_TANK_DENSITY / gas_free)[..., None],
        compressibility_table=np.full(shape, 3e-6),
        dtype=dtype,
    )
    static = StaticPVT(
        stock_tank_oil_density=53.0,
        stock_tank_gas_density=0.0494,
        stock_tank_water_density=WATER_STOCK_TANK_DENSITY,
    )
    return PVTTable(data=data, pvt=static, validate=False)


def build_swelling_water_table(dtype: np.dtype | None = None) -> PVTTable:
    """
    A water table of one salinity that swells with dissolved gas, as `build_water_table` does,
    and so has a fused form beside a gas that dissolves in it.
    """
    pressure_grid, _ = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    gas_free = 1.02 * np.exp(-3e-6 * (pressure_grid - 14.7))
    shape = (len(PRESSURES), len(TEMPERATURES), 1)
    data = PVTData(
        phase=FluidPhase.WATER,
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        salinities=SALINITIES[1:2],
        viscosity_table=np.full(shape, 0.5) + 1e-5 * pressure_grid[..., None],
        formation_volume_factor_table=gas_free[..., None],
        density_table=(WATER_STOCK_TANK_DENSITY / gas_free)[..., None],
        compressibility_table=np.full(shape, 3e-6),
        gas_free_water_fvf_table=gas_free,
        dissolved_gas_volume_table=0.02 + 1e-6 * pressure_grid,
        dtype=dtype,
    )
    static = StaticPVT(
        stock_tank_oil_density=53.0,
        stock_tank_gas_density=0.0494,
        stock_tank_water_density=WATER_STOCK_TANK_DENSITY,
    )
    return PVTTable(data=data, pvt=static, validate=False)


def build_dry_gas_in_water_table(
    dtype: np.dtype | None = None, *, with_vaporized_water: bool = True
) -> PVTTable:
    """
    A dry gas that dissolves in water of one salinity (`Rsw`) and carries water as vapor (`Rvw`),
    which is a CO2 and brine pair's gas.
    """
    pressure_grid, temperature_grid = np.meshgrid(PRESSURES, TEMPERATURES, indexing="ij")
    data = PVTData(
        phase=FluidPhase.GAS,
        pressures=PRESSURES,
        temperatures=TEMPERATURES,
        salinities=SALINITIES[1:2],
        viscosity_table=_gas_viscosity_dry(pressure_grid, temperature_grid),
        formation_volume_factor_table=_gas_fvf_dry(pressure_grid, temperature_grid),
        density_table=_gas_density_at_saturation(pressure_grid, temperature_grid),
        compressibility_factor_table=0.95 - 4e-5 * pressure_grid,
        solubility_in_water_table=gas_solubility_in_water(pressure_grid)[..., None]
        * (1.0 - 0.001 * (temperature_grid[..., None] - 150.0)),
        vaporized_water_ratio_table=1e-6
        * (1.0 + 1e-4 * pressure_grid)
        * (1.0 + 0.002 * (temperature_grid - 150.0)),
        dtype=dtype,
    )
    return PVTTable(data=data, pvt=_static_pvt(), validate=False)


class SingleRegionPVT:
    """Stands in for `PVT`: every region has the same tables (`compute_pvt_cache` only indexes it)."""

    def __init__(
        self,
        oil: PVTTable | None = None,
        gas: PVTTable | None = None,
        water: PVTTable | None = None,
    ) -> None:
        self._region = types.SimpleNamespace(tables=PVTTables(oil=oil, gas=gas, water=water))

    def region(self, pvtnum: int) -> SimpleNamespace:
        return self._region

    def __getitem__(self, key: int) -> SimpleNamespace:
        return self.region(key)
