"""Phase masses derived from saturations, pore volume, and PVT properties."""

import typing
import warnings

import numba  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt

from bores.blackoil.pvt.water_vapor import read_inverse_fvf_excess
from bores.constants import c
from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.reservoir.regions import iterate_regions
from bores.types import (
    Boolean,
    CellArray,
    FluidPhase,
    IntCellArray,
    NumberArray,
    OneDimension,
    UnitSystem,
)

if typing.TYPE_CHECKING:
    from bores.blackoil.pvt.regions import PVT

__all__ = ["Masses", "compute_masses"]


class Masses(typing.NamedTuple):
    """Per-cell phase masses, one row per cell."""

    oil_mass: CellArray
    """Shape `(n_cells,)`. Stock-tank oil mass in place, excluding its dissolved gas."""

    water_mass: CellArray
    """Shape `(n_cells,)`. Stock-tank water mass in place."""

    free_gas_mass: CellArray
    """Shape `(n_cells,)`. Free (non-dissolved) gas mass in place."""

    dissolved_gas_mass_in_oil: CellArray
    """Shape `(n_cells,)`. Gas mass dissolved in the oil phase, `Rs`-derived."""

    dissolved_gas_mass_in_water: CellArray
    """
    Shape `(n_cells,)`. Gas mass dissolved in the water phase, `Rsw`-derived.
    Zero wherever `gas_solubility_in_water` isn't given.
    """

    vaporized_oil_mass_in_gas: CellArray
    """Shape `(n_cells,)`. Oil mass vaporized into the gas phase, `Rv`-derived."""

    vaporized_water_gas_ratio: CellArray
    """Shape `(n_cells,)`. `Rvw` of the cells. Zero wherever the gas carries no water."""

    vaporized_water_mass_in_gas: CellArray
    """
    Shape `(n_cells,)`. Water mass vaporized into the gas phase, `Rvw`-derived. Zero wherever the
    gas carries no water.
    """


VAPOR_CEILING_TOLERANCE = 1e-9
"""How far above its saturated value a given vaporized water ratio must be to count as above it."""


def compute_masses(
    *,
    pressure: CellArray,
    temperature: CellArray,
    oil_saturation: CellArray,
    water_saturation: CellArray,
    gas_saturation: CellArray,
    solution_gor: CellArray,
    vaporized_oil_gas_ratio: CellArray,
    pore_volumes: CellArray,
    pvt: "PVT",
    pvt_region_index: IntCellArray | None = None,
    gas_solubility_in_water: CellArray | None = None,
    salinity: CellArray | None = None,
    reference_phase: FluidPhase | None = None,
    oil_water_capillary_pressure: CellArray | None = None,
    gas_oil_capillary_pressure: CellArray | None = None,
    gas_water_capillary_pressure: CellArray | None = None,
    capillary_effects_enabled: Boolean = True,
    vaporized_water: Boolean = False,
    held_vaporized_water_ratio: CellArray | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
    dtype: npt.DTypeLike = None,
) -> Masses:
    """
    Computes per-cell phase masses from saturations, pore volume, and PVT
    properties.

    Masses are not primary unknowns anywhere in this codebase, they're
    derived from pressure, saturations, `Rs`/`Rv`/`Rsw`, and each `PVTNUM`
    region's own PVT tables.

    Each phase's formation volume factor is read at that phase's own pressure: the oil at
    `pressure`, and the water and gas at the pressures the capillary pressures give them
    (`compute_phase_pressures`), the same rule `compute_pvt_cache` follows. The masses of a state
    and the PVT cache built for it therefore describe the same fluid. Without capillary pressures
    every phase is read at `pressure`.

    :param pressure: Pressure of the reference phase, which is oil, or water in a model without
        oil, shape `(n_cells,)`.
    :param temperature: Reservoir temperature, shape `(n_cells,)`.
    :param oil_saturation: Shape `(n_cells,)`.
    :param water_saturation: Shape `(n_cells,)`.
    :param gas_saturation: Shape `(n_cells,)`.
    :param solution_gor: `Rs`, shape `(n_cells,)`.
    :param vaporized_oil_gas_ratio: `Rv`, shape `(n_cells,)`.
    :param pore_volumes: Pore volume at `pressure`, shape `(n_cells,)`. Use
        `Reservoir.compute_pore_volumes(pressure)`, which applies rock compaction.
    :param pvt: PVT tables to evaluate `Bo`/`Bg`/`Bw` and stock-tank
        densities from, by `PVTNUM` region.
    :param pvt_region_index: `PVTNUM` per cell. All region `1` if not given.
    :param gas_solubility_in_water: `Rsw`, shape `(n_cells,)`. Not every
        deck or PVT model carries this. A plain `PVTW`-only water model
        doesn't so it's optional. `dissolved_gas_mass_in_water` is zero
        wherever it isn't given, or a region has no `stock_tank_gas_density`. Water whose table
        swells with dissolved gas takes up more volume, so it holds less water for the same
        saturation.
    :param salinity: Water salinity (ppm NaCl), shape `(n_cells,)`. The default salinity of each
        region's water table if not given.
    :param reference_phase: The phase `pressure` belongs to, `Phases.reference_phase`. Oil if the
        PVT tables have an oil table, and water otherwise, when not given.
    :param oil_water_capillary_pressure: `Pcow`, shape `(n_cells,)`. Used with an oil reference.
    :param gas_oil_capillary_pressure: `Pcgo`, shape `(n_cells,)`. Used with an oil reference.
    :param gas_water_capillary_pressure: `Pcgw`, shape `(n_cells,)`. Used with a water reference.
    :param capillary_effects_enabled: Whether capillary pressure separates the phase pressures.
        If `False`, every phase is read at `pressure`.
    :param vaporized_water: Whether the gas carries water as vapor. `Rvw` is then the saturated
        value of each region's gas table at the gas pressure, and the water the gas carries is
        counted in `vaporized_water_mass_in_gas`. A region whose gas table holds no `Rvw` has none.
    :param held_vaporized_water_ratio: `Rvw` that the gas of a cell with no liquid water holds,
        shape `(n_cells,)`. Gas in contact with water holds the saturated value whatever is given,
        and a value above the saturated one is lowered to it, with a warning. The gas of such a
        cell takes up the volume of the vapor it holds. Every cell holds the saturated value if
        not given, and a `NaN` cell does.
    :param unit_system: Needed to apply the `FIELD`-only ft3<->bbl
        correction between `Rs`/`Rsw` (SCF/STB), `Rv` (STB/SCF) and the
        oil/water/gas volumes they scale.
    :param dtype: Output array dtype. `bores.precision.get_compute_dtype()` if not given.
    :returns: `Masses` for every cell.
    :raises ValidationError: If a `PVTNUM` region needed by at least one
        cell has no oil PVT table, no `stock_tank_oil_density`, is
        missing a gas/water PVT table for a cell with nonzero gas/water
        saturation, or has no `stock_tank_gas_density` where gas is free or dissolved in oil.
    """
    # Imported here: `bores.blackoil` imports `bores.reservoir.workspace`, which imports this module.
    from bores.blackoil.pressure import compute_phase_pressures

    dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
    n_cells = len(pressure)
    if pvt_region_index is None:
        pvt_region_index = typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))

    has_capillary_pressure = capillary_effects_enabled and any(
        array is not None
        for array in (
            oil_water_capillary_pressure,
            gas_oil_capillary_pressure,
            gas_water_capillary_pressure,
        )
    )
    if has_capillary_pressure and reference_phase is None:
        reference_phase = FluidPhase.OIL if pvt.has_oil else FluidPhase.WATER

    oil_mass = np.zeros(n_cells, dtype=dtype)
    water_mass = np.zeros(n_cells, dtype=dtype)
    free_gas_mass = np.zeros(n_cells, dtype=dtype)
    dissolved_gas_mass_in_oil = np.zeros(n_cells, dtype=dtype)
    dissolved_gas_mass_in_water = np.zeros(n_cells, dtype=dtype)
    vaporized_oil_mass_in_gas = np.zeros(n_cells, dtype=dtype)
    vaporized_water_gas_ratio = np.zeros(n_cells, dtype=dtype)
    vaporized_water_mass_in_gas = np.zeros(n_cells, dtype=dtype)

    # `UnitSystem.FIELD` mixes two volume "families": oil/water are barrels (STB), gas is
    # cubic feet (SCF), and 1 barrel = 5.614583 ft3 (`c.BARRELS_TO_CUBIC_FEET`).
    # `solution_gor` (Rs) and `gas_solubility_in_water` (Rsw) are in SCF/STB, while
    # `vaporized_oil_gas_ratio` (Rv) is the inverse family, STB/SCF (the deck's STB/Mscf
    # is rescaled by 1/1000 on load: see `build_gas_data_from_pvtg` and the `RVVD` handling
    # in `reservoir.equilibrium.regions`). Turning `Rs * rho_g_sc` (or `Rsw * rho_g_sc`) into a
    # gas-mass-per-STB term therefore divides by 5.614583 ft3/STB
    # (`volume_correction`), and turning `Rv * rho_o_sc` into an oil-mass-per-SCF term
    # multiplies by it (`inverse_volume_correction`). Skipping either misstates the mass by
    # ~5.615x. `METRIC`/`SI`/`LAB` use a single volume unit throughout (m3/m3, cc/cc) so no
    # such correction applies for them.
    volume_correction = c.CUBIC_FEET_TO_STB if unit_system is UnitSystem.FIELD else 1.0
    inverse_volume_correction = c.STB_TO_CUBIC_FEET if unit_system is UnitSystem.FIELD else 1.0

    for pvtnum, mask in iterate_regions(pvt_region_index):
        pvt_region = pvt.region(pvtnum)
        static = pvt_region.static
        has_oil = pvt_region.tables.oil is not None
        if has_oil and static.stock_tank_oil_density is None:
            raise ValidationError(
                f"`PVTNUM` {pvtnum}: `stock_tank_oil_density` (`DENSITY` "
                "keyword) is required to compute masses."
            )

        rho_o_sc = static.stock_tank_oil_density or 0.0
        rho_g_sc = static.stock_tank_gas_density
        rho_w_sc = static.stock_tank_water_density

        p = pressure[mask]
        p_water = p_gas = p
        if has_capillary_pressure:
            p_water, _, p_gas = compute_phase_pressures(
                pressure=p,  # type: ignore[arg-type]
                reference_phase=typing.cast("FluidPhase", reference_phase),
                oil_water_capillary_pressure=(  # type: ignore[arg-type]
                    oil_water_capillary_pressure[mask]
                    if oil_water_capillary_pressure is not None
                    else None
                ),
                gas_oil_capillary_pressure=(  # type: ignore[arg-type]
                    gas_oil_capillary_pressure[mask]
                    if gas_oil_capillary_pressure is not None
                    else None
                ),
                gas_water_capillary_pressure=(  # type: ignore[arg-type]
                    gas_water_capillary_pressure[mask]
                    if gas_water_capillary_pressure is not None
                    else None
                ),
            )
        t = temperature[mask]
        so = oil_saturation[mask]
        sw = water_saturation[mask]
        sg = gas_saturation[mask]
        rs = solution_gor[mask]
        rv = vaporized_oil_gas_ratio[mask]
        pv = pore_volumes[mask]

        if pvt_region.tables.oil is not None:
            bo = pvt_region.tables.oil.formation_volume_factor(
                pressure=p, temperature=t, solution_gor=rs
            )
            if bo is None:
                raise ValidationError(
                    f"`PVTNUM` {pvtnum}: oil formation volume factor table is unavailable."
                )
            oil_mass[mask] = so * pv / bo * rho_o_sc

        rvw = None
        vapor_volume_factor = None
        inverse_fvf_excess = None
        if vaporized_water and pvt_region.tables.gas is not None:
            rvw = pvt_region.tables.gas.vaporized_water_gas_ratio(pressure=p_gas, temperature=t)
            if rvw is not None:
                rvw = np.asarray(rvw, dtype=dtype)
                if held_vaporized_water_ratio is not None and rho_w_sc and rho_g_sc:
                    # A cell with no value (`NaN`) holds the saturated one
                    held = held_vaporized_water_ratio[mask]
                    held = np.where(np.isnan(held), rvw, held)
                    if np.any((held > rvw * (1.0 + VAPOR_CEILING_TOLERANCE)) & (sg > 0.0)):
                        warnings.warn(
                            f"`PVTNUM` {pvtnum}: a vaporized water-gas ratio above what the gas "
                            "holds when saturated is lowered to it.",
                            UserWarning,
                            stacklevel=3,
                        )
                    # Only gas with no liquid water beside it holds less than it could, and its
                    # vapor adds its volume to the gas, as the gas of CO2 storage has it
                    holds_less = (sw <= 0.0) & (held < rvw)
                    wet_per_ratio = inverse_volume_correction * rho_w_sc / rho_g_sc
                    vapor_volume_factor = np.where(
                        holds_less, (1.0 + wet_per_ratio * held) / (1.0 + wet_per_ratio * rvw), 1.0
                    )
                    rvw = np.where(holds_less, held, rvw)
                    vapor_tables = pvt_region.tables.gas.get_water_vapor_tables()
                    if vapor_tables is not None:
                        # The gas of `PVTGW` takes the change of its `1/Bg` that the rows give,
                        # not the model of the volume of the vapor
                        vapor_volume_factor = None
                        inverse_fvf_excess = read_inverse_fvf_excess(
                            tables=vapor_tables,
                            pressure=np.ascontiguousarray(p_gas, dtype=np.float64),
                            ratio=np.ascontiguousarray(
                                np.where(holds_less, held, np.nan), dtype=np.float64
                            ),
                        )
                vaporized_water_gas_ratio[mask] = rvw

        if any_positive(values=sg):  # type: ignore[arg-type]
            if pvt_region.tables.gas is None:
                raise ValidationError(
                    f"`PVTNUM` {pvtnum}: free gas saturation is present "
                    "but no gas PVT table is available."
                )

            bg = pvt_region.tables.gas.formation_volume_factor(
                pressure=p_gas, temperature=t, vaporized_oil_ratio=rv
            )
            if bg is not None and vapor_volume_factor is not None:
                bg = bg * vapor_volume_factor
            elif bg is not None and inverse_fvf_excess is not None:
                bg = 1.0 / (1.0 / bg + inverse_fvf_excess)

            if bg is None or rho_g_sc is None:
                raise ValidationError(
                    f"`PVTNUM` {pvtnum}: gas FVF table or "
                    "`stock_tank_gas_density` is unavailable but Sg > 0."
                )
            free_gas_mass[mask] = sg * pv / bg * rho_g_sc
            if has_oil:
                vaporized_oil_mass_in_gas[mask] = (
                    rv * free_gas_mass[mask] * (rho_o_sc / rho_g_sc) * inverse_volume_correction
                )
            if rvw is not None and rho_w_sc is not None:
                vaporized_water_mass_in_gas[mask] = (
                    rvw * free_gas_mass[mask] * (rho_w_sc / rho_g_sc) * inverse_volume_correction
                )

        if any_positive(values=sw):  # type: ignore[arg-type]
            if pvt_region.tables.water is None:
                raise ValidationError(
                    f"`PVTNUM` {pvtnum}: water saturation is present "
                    "but no water PVT table is available."
                )

            bw = pvt_region.tables.water.formation_volume_factor(
                pressure=p_water,
                temperature=t,
                salinity=salinity[mask] if salinity is not None else None,
                dissolved_gas_ratio=(
                    gas_solubility_in_water[mask] if gas_solubility_in_water is not None else None
                ),
            )
            if bw is None or rho_w_sc is None:
                raise ValidationError(
                    f"`PVTNUM` {pvtnum}: water FVF table or "
                    "`stock_tank_water_density` is unavailable."
                )
            water_mass[mask] = sw * pv / bw * rho_w_sc

            if gas_solubility_in_water is not None and rho_g_sc is not None:
                rsw = gas_solubility_in_water[mask]
                dissolved_gas_mass_in_water[mask] = (
                    rsw * water_mass[mask] * (rho_g_sc / rho_w_sc) * volume_correction
                )

        if has_oil and any_positive(values=rs):  # type: ignore[arg-type]
            if rho_g_sc is None:
                raise ValidationError(
                    f"`PVTNUM` {pvtnum}: `stock_tank_gas_density` is required to compute the "
                    "mass of gas dissolved in oil, but solution gas-oil ratio is nonzero."
                )
            dissolved_gas_mass_in_oil[mask] = (
                rs * oil_mass[mask] * (rho_g_sc / rho_o_sc) * volume_correction
            )

    return Masses(
        oil_mass=typing.cast(CellArray, oil_mass),
        water_mass=typing.cast(CellArray, water_mass),
        free_gas_mass=typing.cast(CellArray, free_gas_mass),
        dissolved_gas_mass_in_oil=typing.cast(CellArray, dissolved_gas_mass_in_oil),
        dissolved_gas_mass_in_water=typing.cast(CellArray, dissolved_gas_mass_in_water),
        vaporized_oil_mass_in_gas=typing.cast(CellArray, vaporized_oil_mass_in_gas),
        vaporized_water_gas_ratio=typing.cast(CellArray, vaporized_water_gas_ratio),
        vaporized_water_mass_in_gas=typing.cast(CellArray, vaporized_water_mass_in_gas),
    )


@numba.njit(cache=True)
def any_positive(values: NumberArray[OneDimension]) -> Boolean:
    """Checks whether any value is above zero, stopping at the first that is, with no temporary array."""
    for index in range(values.shape[0]):
        if values[index] > 0.0:
            return True
    return False
