import logging
import typing
import warnings
from os import PathLike

import attrs
import numpy as np
import numpy.typing as npt
from scipy.interpolate import (  # type: ignore[import-untyped]
    PchipInterpolator,
    interp1d,
)
from typing_extensions import Self

from bores.blackoil.interpolation import (
    ANCHORED_ALONG_PRESSURE,
    ANCHORED_ALONG_THIRD,
    NOT_ANCHORED,
    LinearTable,
    build_linear_2d_interpolator,
    build_linear_3d_interpolator,
    build_pchip_2d_derivative_interpolator,
    build_pchip_2d_interpolator,
    build_pchip_3d_derivative_interpolator,
    build_pchip_3d_interpolator,
    evaluate_linear_split,
)
from bores.blackoil.pvt.data import (
    PVTData,
    PVTDataSet,
    WaterVaporData,
    get_stb_to_volume_factor,
)
from bores.blackoil.pvt.fused import (
    FlatTables,
    GasWaterTables,
    LiveTables,
    build_flat_tables,
    build_gas_water_tables,
    build_live_tables,
)
from bores.blackoil.pvt.live_oil import compose_quotient_viscosity, invert_interpolators
from bores.blackoil.pvt.static import StaticPVT
from bores.blackoil.pvt.water_vapor import WaterVaporTables, build_water_vapor_tables
from bores.constants import c
from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.reservoir.temperature import Temperature
from bores.serde.stores import StoreSerializable
from bores.types import (
    Boolean,
    BooleanArray,
    FluidPhase,
    Integer,
    InterpolationMethod,
    NDimension,
    Number,
    NumberArray,
    OneDimension,
    PVTExtrapolation,
    TableQuery,
    TableResult,
    TwoDimensions,
    UnitSystem,
)
from bores.units import UnitConversionTable, get_conversion_factors, resolve_unit_conversion_table
from bores.validation import ValidationReport, validator

logger = logging.getLogger(__name__)

__all__ = ["PVTTable", "PVTTables"]

INTERPOLATION_DEGREES: dict[str, int] = {"linear": 1, "cubic": 3}


def clip_compressibility(
    values: NumberArray[NDimension],
    *,
    dtype: npt.DTypeLike,
    unit_system: UnitSystem = UnitSystem.FIELD,
    pressure: NumberArray[NDimension] | None = None,
    max_value: Number | None = None,
    context: str = "compressibility",
) -> NumberArray[NDimension]:
    """
    Clips a raw `-(1/B)·(dB/dP)` array to the physically valid range `[0, max_value]`.

    Negative values are expected on saturated-branch (Rs/Rv-bracketed) tables -
    `PVTO`/`PVTG` - where this formula implicitly assumes constant Rs/Rv, which
    doesn't hold on the saturated envelope. That's a known modeling artifact, not
    noise, so it's floored to 0 quietly (debug log only).

    Values above `max_value` are a different story: nothing physically
    reasonable should ever hit `1e-1` psi⁻¹ (typical oil/water compressibility
    is `~1e-6`-`1e-5`), so an excess almost always means a noisy or sparsely
    tabulated PVT table producing a PCHIP-derivative blow-up. Those are warned
    on loudly instead of silently absorbed.

    :param values: Raw compressibility array before clipping.
    :param dtype: Output dtype.
    :param unit_system: Unit system `values` are expressed in. The default ceiling
        (`c.DEFAULT_MAX_COMPRESSIBILITY`, 1/psi) is converted to it with
        `get_conversion_factors`.
    :param pressure: Pressure of each value, broadcastable to `values`. Gas only: the
        ceiling is raised to `c.GAS_COMPRESSIBILITY_PRESSURE_FACTOR / P` wherever that
        exceeds the default, since `cg ≈ 1/P` is legitimately large at low pressure.
    :param max_value: Upper clip bound in `unit_system` (1/pressure-unit). Defaults to
        `c.DEFAULT_MAX_COMPRESSIBILITY` converted to `unit_system`.
    :param context: Label used in the warning/log message (e.g. `"PVTO oil compressibility"`).
    :returns: Clipped array, dtype *dtype*.
    """
    if max_value is None:
        factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
        max_value = typing.cast(Number, c.DEFAULT_MAX_COMPRESSIBILITY * factors["compressibility"])

    ceiling = max_value
    if pressure is not None:
        ceiling = np.maximum(
            max_value,
            c.GAS_COMPRESSIBILITY_PRESSURE_FACTOR
            / np.maximum(pressure, np.finfo(np.float64).tiny),
        )

    n_negative = int(np.count_nonzero(values < 0.0))
    if n_negative:
        logger.debug(
            "%s: %d value(s) were negative (min %.4g), clipped to 0. Expected on "
            "the saturated branch, where -(1/B)*(dB/dP) is not a true "
            "constant-composition compressibility.",
            context,
            n_negative,
            float(np.min(values)),
        )

    n_excess = int(np.count_nonzero(values > ceiling))
    if n_excess:
        warnings.warn(
            f"{context}: {n_excess} value(s) exceeded the {float(np.min(ceiling)):g} ceiling "
            f"(max {float(np.max(values)):.4g}) and were clipped. This usually "
            "indicates a noisy or sparsely-tabulated PVT table rather than "
            "physical compressibility. Consider checking the source table.",
            UserWarning,
            stacklevel=3,
        )
    return np.clip(values, 0.0, ceiling, dtype=dtype, out=values)


TWO_DIMENSIONAL_TABLES = (
    "viscosity_table",
    "density_table",
    "formation_volume_factor_table",
    "compressibility_table",
    "solution_gor_table",
    "compressibility_factor_table",
    "gas_free_water_fvf_table",
    "dissolved_gas_volume_table",
    "vaporized_oil_ratio_table",
    "vaporized_water_ratio_table",
)
THREE_DIMENSIONAL_TABLES = (
    "solubility_in_water_table",
    "bubble_point_pressure_table",
)
UNDERSATURATED_TABLES = (
    "undersaturated_formation_volume_factor_table",
    "undersaturated_viscosity_table",
)
RECIPROCAL_INTERPOLATED_TABLES = (
    "formation_volume_factor",
    "undersaturated_formation_volume_factor",
)
"""
Interpolators registered on `1/table` and inverted at query time (see `invert_interpolators`).
A formation volume factor is much closer to linear in `1/B` than in `B` (ideal-gas `Bg ∝ 1/P`),
so linear interpolation between tabulated pressures is far more accurate on `1/B`.
"""


SLOPE_EXTRAPOLATED_TABLES = (
    "formation_volume_factor",
    "inverse_fvf",
    "inverse_fvf_viscosity",
    "viscosity",
    "density",
)
"""
Interpolators whose interpolated quantity (`1/B`, `1/(B·μ)`, `ρ`, ...) is continued outside the
table's pressures on the slope of its two end rows.
"""

RATIO_EXTRAPOLATED_TABLES = ("solution_gor", "vaporized_oil_gas_ratio")
"""Interpolators continued like `SLOPE_EXTRAPOLATED_TABLES`, but down to zero."""

EXTRAPOLATION_TOP_FACTOR = 10.0
"""How many times the highest tabulated pressure the continued tables reach, at least."""

EXTRAPOLATION_TOP_PRESSURE_PSI = 1.0e5
"""The pressure in psi the continued tables reach, at least."""

LOW_END_FRACTION = 1.0e-3
"""The least a continued quantity falls to below a table, as a fraction of its lowest row."""

HIGH_END_FRACTION = 1.0e-2
"""The least a continued quantity falls to above a table, as a fraction of its highest row."""


def extend_pressure_rows(
    *,
    pressures: NumberArray[OneDimension],
    values: NumberArray[TwoDimensions],
    name: str,
    top_pressure: Number,
) -> tuple[NumberArray[OneDimension], NumberArray[TwoDimensions]]:
    """
    Adds a row at zero pressure and one at a high pressure to a 2-D table, so that reading it
    outside its own pressures continues it. Rows between the old ends read as before.

    :param pressures: Pressure knots of the table.
    :param values: The quantity the table interpolates, shape `(n_pressures, n_temperatures)`.
    :param name: Property key. The ones in `SLOPE_EXTRAPOLATED_TABLES` and
        `RATIO_EXTRAPOLATED_TABLES` are continued on their end slopes, the others hold their
        end values.
    :param top_pressure: The pressure of the high row, in the unit of `pressures`.
    :returns: The pressures and values with the rows added.
    """
    pressures = np.asarray(pressures)
    values = np.asarray(values)
    base = name.removeprefix("undersaturated_")
    sloped = base in SLOPE_EXTRAPOLATED_TABLES
    ratio = base in RATIO_EXTRAPOLATED_TABLES
    knots = [pressures]
    rows = [values]
    if pressures[-1] < top_pressure:
        top = values[-1]
        if sloped or ratio:
            slope = (values[-1] - values[-2]) / (pressures[-1] - pressures[-2])
            floor = 0.0 if ratio else HIGH_END_FRACTION * top
            top = np.maximum(values[-1] + slope * (top_pressure - pressures[-1]), floor)

        knots.append(np.array([top_pressure], dtype=pressures.dtype))
        rows.append(top[None, :].astype(values.dtype, copy=False))

    if pressures[0] > 0:
        bottom = values[0]
        if sloped or ratio:
            slope = (values[1] - values[0]) / (pressures[1] - pressures[0])
            floor = 0.0 if ratio else LOW_END_FRACTION * bottom
            bottom = np.maximum(values[0] - slope * pressures[0], floor)

        knots.insert(0, np.zeros(1, dtype=pressures.dtype))
        rows.insert(0, bottom[None, :].astype(values.dtype, copy=False))
    return np.concatenate(knots), np.concatenate(rows)


def build_derived_tables(data: PVTData, pvt: StaticPVT, dtype: npt.DTypeLike = None) -> PVTData:
    """
    Builds `density_table` and `compressibility_table` if absent.

    Uses the standard reservoir-engineering formulas so that at
    simulation time every property is a single interpolator call.

    :param data: Source `PVTData`.
    :param pvt: Static PVT properties.
    :returns: `PVTData` with derived tables filled in (may be the same
        object if nothing was missing).
    """
    phase = typing.cast(FluidPhase, data.phase)
    pressures = data.pressures
    temperatures = data.temperatures
    n_p = len(pressures)
    n_t = len(temperatures)
    pressure_table, _ = np.meshgrid(pressures, temperatures, indexing="ij")

    updates: dict[str, typing.Any] = {}
    stock_tank_oil_density = pvt.stock_tank_oil_density
    stock_tank_gas_density = pvt.stock_tank_gas_density
    stock_tank_water_density = pvt.stock_tank_water_density
    # ft³/STB in FIELD units (1 otherwise); reconciles Rs/Rsw (SCF/STB) and Rv (STB/SCF)
    # with the density units
    stb_to_volume = get_stb_to_volume_factor(data.unit_system)

    # Oil Phase
    if phase == FluidPhase.OIL:
        oil_fvf_table = data.formation_volume_factor_table
        solution_gor_table = data.solution_gor_table

        # Density: ρo = (ρo,SC + Rs·ρg,SC / f) / Bo
        if (
            data.density_table is None
            and oil_fvf_table is not None
            and solution_gor_table is not None
            and stock_tank_oil_density is not None
            and stock_tank_gas_density is not None
        ):
            density_table = (
                stock_tank_oil_density
                + solution_gor_table * stock_tank_gas_density / stb_to_volume
            ) / oil_fvf_table
            updates["density_table"] = density_table.astype(dtype, copy=False)

        # Compressibility: co = -(1/Bo)·(∂Bo/∂P)
        if data.compressibility_table is None and oil_fvf_table is not None:
            # Build dBo/dP via PCHIP derivative at each temperature column
            dbo_dp = np.empty((n_p, n_t), dtype=dtype)
            for j in range(n_t):
                d = PchipInterpolator(pressures, oil_fvf_table[:, j]).derivative(1)
                dbo_dp[:, j] = d(pressures)

            oil_compressibility_table = -(1.0 / oil_fvf_table) * dbo_dp
            clip_compressibility(
                oil_compressibility_table,
                dtype=dtype,
                unit_system=data.unit_system,
                context="PVT table derived oil compressibility",
            )
            updates["compressibility_table"] = oil_compressibility_table.astype(dtype, copy=False)

    # Gas Phase
    elif phase == FluidPhase.GAS:
        gas_fvf_table = data.formation_volume_factor_table
        vaporized_oil_ratio_table = data.vaporized_oil_ratio_table
        compressibility_factor_table = data.compressibility_factor_table

        # Density: ρg = (ρg,SC + Rv·ρo,SC · f) / Bg  [wet] or ρg,SC / Bg [dry]
        if (
            data.density_table is None
            and gas_fvf_table is not None
            and stock_tank_oil_density is not None
            and stock_tank_gas_density is not None
        ):
            if vaporized_oil_ratio_table is not None:
                density = (
                    stock_tank_gas_density
                    + vaporized_oil_ratio_table * stock_tank_oil_density * stb_to_volume
                ) / gas_fvf_table
            else:
                density = stock_tank_gas_density / gas_fvf_table
            updates["density_table"] = density.astype(dtype, copy=False)

        # Compressibility: cg = 1/P - (1/z)·(∂z/∂P)
        if data.compressibility_table is None:
            if compressibility_factor_table is not None:
                dz_dp = np.empty((n_p, n_t), dtype=dtype)
                for j in range(n_t):
                    d = PchipInterpolator(
                        pressures, compressibility_factor_table[:, j]
                    ).derivative(1)
                    dz_dp[:, j] = d(pressures)

                gas_compressibility_table = (
                    1.0 / pressure_table - (1.0 / compressibility_factor_table) * dz_dp
                )
                clip_compressibility(
                    gas_compressibility_table,
                    dtype=dtype,
                    unit_system=data.unit_system,
                    pressure=pressure_table,
                    context="PVT table derived gas compressibility",
                )
                updates["compressibility_table"] = gas_compressibility_table.astype(
                    dtype, copy=False
                )

            elif gas_fvf_table is not None:
                # Fallback: cg ≈ -(1/Bg)·(∂Bg/∂P)
                dbg_dp = np.empty((n_p, n_t), dtype=dtype)
                for j in range(n_t):
                    d = PchipInterpolator(pressures, gas_fvf_table[:, j]).derivative(1)
                    dbg_dp[:, j] = d(pressures)

                gas_compressibility_table = -(1.0 / gas_fvf_table) * dbg_dp
                clip_compressibility(
                    gas_compressibility_table,
                    dtype=dtype,
                    unit_system=data.unit_system,
                    pressure=pressure_table,
                    context="PVT table derived gas compressibility",
                )
                updates["compressibility_table"] = gas_compressibility_table.astype(
                    dtype, copy=False
                )

    # Water Phase
    elif phase == FluidPhase.WATER:
        gas_free_water_fvf_table = data.gas_free_water_fvf_table

        # Density: ρw = (ρw,SC + Rsw · ρg,SC) / Bw
        if (
            data.density_table is None
            and gas_free_water_fvf_table is not None
            and stock_tank_water_density is not None
            and stock_tank_gas_density is not None
        ):
            salinities = data.salinities
            if salinities is not None:
                n_s = len(salinities)
                density_3d_table = np.empty((n_p, n_t, n_s), dtype=dtype)
                for s_idx in range(n_s):
                    # Use gas solubility in water (Rsw) if available,
                    # otherwise fall back to gas-free approximation (Rsw = 0)
                    if (
                        data.solubility_in_water_table is not None
                        and data.solubility_in_water_table.shape[2] > s_idx
                    ):
                        rsw_slice = data.solubility_in_water_table[:, :, s_idx]
                        density_3d_table[:, :, s_idx] = (
                            stock_tank_water_density
                            + rsw_slice * stock_tank_gas_density / stb_to_volume
                        ) / gas_free_water_fvf_table
                    else:
                        density_3d_table[:, :, s_idx] = (
                            stock_tank_water_density / gas_free_water_fvf_table
                        )
                updates["density_table"] = density_3d_table.astype(dtype, copy=False)

        # Compressibility: cw = -(1/Bw_gf)·(∂Bw_gf/∂P) [undersaturated]
        if data.compressibility_table is None and gas_free_water_fvf_table is not None:
            dbw_dp = np.empty((n_p, n_t), dtype=dtype)
            for j in range(n_t):
                d = PchipInterpolator(pressures, gas_free_water_fvf_table[:, j]).derivative(1)
                dbw_dp[:, j] = d(pressures)

            water_compressibility_2d_table = -(1.0 / gas_free_water_fvf_table) * dbw_dp
            clip_compressibility(
                water_compressibility_2d_table,
                dtype=dtype,
                unit_system=data.unit_system,
                context="PVT table derived water compressibility",
            )
            if data.salinities is not None:
                n_s = len(data.salinities)
                water_compressibility_3d_table = np.broadcast_to(
                    water_compressibility_2d_table[:, :, np.newaxis],
                    (n_p, n_t, n_s),
                ).copy()
                updates["compressibility_table"] = water_compressibility_3d_table.astype(
                    dtype, copy=False
                )

    if not updates:
        return data
    return attrs.evolve(data, **updates)


def validate_pvt_data(data: PVTData) -> None:
    """Validates grid monotonicity, shapes, and phase-specific field/table rules."""
    pressures = data.pressures
    temperatures = data.temperatures
    salinities = data.salinities
    n_p = len(pressures)
    n_t = len(temperatures)
    n_s = len(salinities) if salinities is not None else None

    for field in attrs.fields(type(data)):
        value = getattr(data, field.name)
        if isinstance(value, np.ndarray) and not np.all(np.isfinite(value)):
            raise ValidationError(f"`{field.name}` contains NaN or infinite values.")

    if pressures.ndim != 1:
        raise ValidationError("`pressures` must be 1-dimensional.")
    if temperatures.ndim != 1:
        raise ValidationError("`temperatures` must be 1-dimensional.")
    if not np.all(np.diff(pressures) > 0):
        raise ValidationError("`pressures` must be strictly monotonically increasing.")
    if not np.all(np.diff(temperatures) > 0):
        raise ValidationError("`temperatures` must be strictly monotonically increasing.")
    if salinities is not None:
        if salinities.ndim != 1:
            raise ValidationError("`salinities` must be 1-dimensional.")
        if not np.all(np.diff(salinities) > 0):
            raise ValidationError("`salinities` must be strictly monotonically increasing.")

    bubble_point_array = data.bubble_point_pressures
    if bubble_point_array is not None:
        if bubble_point_array.ndim == 1:
            if len(bubble_point_array) != n_t:
                raise ValidationError(
                    f"`bubble_point_pressures` 1-D length {len(bubble_point_array)} must "
                    f"match n_temperatures={n_t}."
                )

        elif bubble_point_array.ndim == 2:
            solution_gors = data.solution_gas_to_oil_ratios
            if solution_gors is None:
                raise ValidationError(
                    "2-D `bubble_point_pressures` requires `solution_gas_to_oil_ratios`."
                )
            if not np.all(np.diff(solution_gors) > 0):
                raise ValidationError(
                    "`solution_gas_to_oil_ratios` must be strictly monotonically increasing."
                )
            if bubble_point_array.shape != (len(solution_gors), n_t):
                raise ValidationError(
                    f"`bubble_point_pressures` shape {bubble_point_array.shape} must be "
                    f"({len(solution_gors)}, {n_t})."
                )
        else:
            raise ValidationError("`bubble_point_pressures` must be 1-D or 2-D.")

    for table_name in TWO_DIMENSIONAL_TABLES:
        array = getattr(data, table_name, None)
        if array is not None and array.ndim == 2 and array.shape != (n_p, n_t):
            raise ValidationError(
                f"`{table_name}` shape {array.shape} must be "
                f"(n_pressures={n_p}, n_temperatures={n_t})."
            )

    phase = typing.cast(FluidPhase, data.phase)
    for table_name in THREE_DIMENSIONAL_TABLES:
        array = getattr(data, table_name, None)
        if array is None:
            continue
        if array.ndim == 3:
            if n_s is None:
                raise ValidationError(f"`{table_name}` is 3-D but `salinities` was not provided.")
            if array.shape != (n_p, n_t, n_s):
                raise ValidationError(
                    f"`{table_name}` shape {array.shape} must be "
                    f"(n_p={n_p}, n_t={n_t}, n_s={n_s})."
                )

    if phase == FluidPhase.WATER:
        # Water property tables are always 3-D: (n_pressures, n_temperatures, n_salinities)
        for table_name in (
            "viscosity_table",
            "density_table",
            "formation_volume_factor_table",
            "compressibility_table",
        ):
            array = getattr(data, table_name, None)
            if array is None:
                continue
            if n_s is None:
                raise ValidationError(f"`{table_name}` requires `salinities` for the water phase.")
            if array.shape != (n_p, n_t, n_s):
                raise ValidationError(
                    f"`{table_name}` shape {array.shape} must be "
                    f"(n_p={n_p}, n_t={n_t}, n_s={n_s}) for the water phase."
                )

    rv_axis = data.vaporized_oil_ratios
    n_rv = len(rv_axis) if rv_axis is not None else None
    if rv_axis is not None:
        if rv_axis.ndim != 1:
            raise ValidationError("`vaporized_oil_ratios` must be 1-dimensional.")
        if not np.all(np.diff(rv_axis) > 0):
            raise ValidationError(
                "`vaporized_oil_ratios` must be strictly monotonically increasing."
            )

    dew_point_array = data.dew_point_pressures
    if dew_point_array is not None:
        if dew_point_array.ndim == 1:
            if len(dew_point_array) != n_t:
                raise ValidationError(
                    f"`dew_point_pressures` 1-D length {len(dew_point_array)} must "
                    f"match n_temperatures={n_t}."
                )
        elif dew_point_array.ndim == 2:
            if rv_axis is None:
                raise ValidationError("2-D `dew_point_pressures` requires `vaporized_oil_ratios`.")
            if dew_point_array.shape != (n_rv, n_t):
                raise ValidationError(
                    f"`dew_point_pressures` shape {dew_point_array.shape} must be ({n_rv}, {n_t})."
                )
        else:
            raise ValidationError("`dew_point_pressures` must be 1-D or 2-D.")

    # Third axis of the undersaturated tables: Rs for oil, Rv for wet gas
    if phase == FluidPhase.OIL:
        undersaturated_axis_name = "solution_gas_to_oil_ratios"
        undersaturated_axis = data.solution_gas_to_oil_ratios
    else:
        undersaturated_axis_name = "vaporized_oil_ratios"
        undersaturated_axis = rv_axis
    for table_name in UNDERSATURATED_TABLES:
        array = getattr(data, table_name, None)
        if array is None:
            continue
        if undersaturated_axis is None:
            raise ValidationError(f"`{table_name}` requires `{undersaturated_axis_name}`.")
        if not np.all(np.diff(undersaturated_axis) > 0):
            raise ValidationError(
                f"`{undersaturated_axis_name}` must be strictly monotonically increasing."
            )
        if array.shape != (n_p, n_t, len(undersaturated_axis)):
            raise ValidationError(
                f"`{table_name}` shape {array.shape} must be "
                f"(n_p={n_p}, n_t={n_t}, n_axis={len(undersaturated_axis)}) over "
                f"`{undersaturated_axis_name}`."
            )

    if data.solubility_in_water_table is not None and salinities is None:
        raise ValidationError("`solubility_in_water_table` is 3-D and requires `salinities`.")


def check_physical_consistency(data: PVTData) -> None:
    """Returns phase-aware physical sanity checks on table values."""
    phase = typing.cast(FluidPhase, data.phase)
    if data.viscosity_table is not None and np.any(data.viscosity_table <= 0):
        raise ValidationError(f"{phase.value.upper()} viscosity must be positive everywhere.")
    if data.density_table is not None and np.any(data.density_table <= 0):
        raise ValidationError(f"{phase.value.upper()} density must be positive everywhere.")
    if data.formation_volume_factor_table is not None and np.any(
        data.formation_volume_factor_table <= 0
    ):
        raise ValidationError(f"{phase.value.upper()} FVF must be positive everywhere.")
    for table_name in UNDERSATURATED_TABLES:
        array = getattr(data, table_name, None)
        if array is not None and np.any(array <= 0):
            raise ValidationError(f"`{table_name}` must be positive everywhere.")
    if (
        phase == FluidPhase.GAS
        and data.compressibility_factor_table is not None
        and np.any(data.compressibility_factor_table <= 0)
    ):
        raise ValidationError("Gas z-factor must be positive everywhere.")

    factors = get_conversion_factors(UnitSystem.FIELD, data.unit_system)
    max_gas_density = c.MAX_PLAUSIBLE_GAS_DENSITY * factors["density"]
    if (
        phase == FluidPhase.GAS
        and data.density_table is not None
        and np.any(data.density_table >= max_gas_density)
    ):
        warnings.warn(
            f"Gas density table contains values >= {max_gas_density} density units (e.g, lbm/ft³ for FIELD). "
            "Verify that the table's values are in right unit system.",
            UserWarning,
            stacklevel=3,
        )


def broadcast_query_arrays(
    **inputs: TableQuery[NDimension],
) -> tuple[npt.NDArray[np.floating], ...]:
    """
    Broadcasts the inputs of a PVT query against each other, element by element.

    A query pairs its inputs: `pressure[i]` is evaluated at `temperature[i]` (and so on), so
    the inputs must have the same shape, or be scalars or otherwise broadcastable to a
    common shape. To evaluate a pressure x temperature grid, reshape one input to a column
    and the other to a row, e.g. `pressure[:, None]` and `temperature[None, :]`.

    :param inputs: The named query inputs, in the order they are returned.
    :return: The inputs as arrays of a common shape, in the order given.
    :raises ValidationError: When the inputs cannot be broadcast to a common shape.
    """
    arrays = [np.atleast_1d(value) for value in inputs.values()]
    first_shape = arrays[0].shape
    if all(array.shape == first_shape for array in arrays):
        # Already one shape, so there is nothing to broadcast and no views to make
        return typing.cast("tuple[npt.NDArray[np.floating], ...]", tuple(arrays))
    try:
        return typing.cast(
            "tuple[npt.NDArray[np.floating], ...]", tuple(np.broadcast_arrays(*arrays))
        )
    except ValueError:
        shapes = ", ".join(
            f"{name} {array.shape}" for name, array in zip(inputs, arrays, strict=True)
        )
        raise ValidationError(
            f"PVT query inputs are paired element by element, but their shapes cannot be "
            f"broadcast to a common shape: {shapes}. Pass inputs of the same shape, or a "
            f"scalar for any input that is constant. To evaluate a grid, reshape one input to "
            f"a column and the other to a row, e.g. `pressure[:, None]` and `temperature[None, :]`."
        ) from None


def select_saturated_states(
    *,
    pressure: NumberArray[OneDimension],
    saturation_pressure: NumberArray[OneDimension],
    saturated: BooleanArray[NDimension] | None,
) -> BooleanArray[OneDimension]:
    """
    Decides which states are saturated.

    By default a state is saturated when its pressure is at or below its saturation pressure
    (bubble point for oil, dew point for gas). A caller that tracks the regime itself, such as a
    Newton solver whose iterate may carry `Rs` above `Rs_sat(P)` before its variables are
    switched, imposes it instead.

    :param pressure: Pressure of each state, already broadcast with the other query arrays.
    :param saturation_pressure: Saturation pressure of each state.
    :param saturated: Imposed regime, `True` for saturated, broadcastable to `pressure`. `None`
        decides from the pressures.
    :returns: Boolean mask with the shape of `pressure`.
    """
    if saturated is None:
        return typing.cast("BooleanArray[OneDimension]", pressure <= saturation_pressure)
    return typing.cast(
        "BooleanArray[OneDimension]", np.broadcast_to(np.atleast_1d(saturated), pressure.shape)
    )


_REBUILT_ON_LOAD = (
    "_interpolatants",
    "_derivative_interpolatants",
    "_third_derivative_interpolatants",
    "_split_tables",
    "_fused_tables",
    "_fused_tables_built",
    "_gas_water_tables",
    "_water_vapor_tables",
    "_warned_outside_range",
    "_warned_accepted_outside",
    "_cells_outside",
)
"""The attributes of a `PVTTable` that a pickle leaves out and `__setstate__` builds again."""


class PVTTable(StoreSerializable):
    """
    Phase-aware PVT property lookup with pre-built interpolators.

    Wraps a `PVTData` instance and builds SciPy / PCHIP interpolators for
    every table column, including derived tables (density, compressibility) if
    they were not supplied in the data.

    **Construction-time derivation**

    When `PVT` reference densities are supplied and the data
    does not already contain a `density_table` or `compressibility_table`,
    this constructor builds those tables now from the primary columns
    (Bo / Rs / Bg / Rv / Bw) so that all subsequent simulation lookups are a
    single interpolator call.

    **Derivative methods**

    Every primary property `prop(p, t)` has a matching `prop_dp(p, t)`
    that returns `∂prop/∂P` using the analytical derivative of the same PCHIP
    or the partial-derivative of the `RectBivariateSpline`. No finite
    differences are used.

    **Interpolation modes**

    - `"linear"`: `RectBivariateSpline` (kx=ky=1) for 2-D; `interp1d` for 1-D.
    - `"cubic"`: two-stage PCHIP-along-axes for 2-D; monotone cubic for 1-D.

    The cubic path preserves monotonicity independently along each axis,
    avoiding oscillation on noisy PVT data.

    **Unit-system agnostic**

    All dimensional quantities (pressure, temperature, viscosity, density, FVF, compressibility, etc.)
    follow the unit system specified in the input `PVTData`. Query results are in
    the same unit system as the underlying data and the optional `StaticPVT`. Units do not affect
    the interpolation algorithms, which are purely numerical.

    **Water phase**

    When only one salinity value is present the 3-D tables are pre-sliced to
    2-D at construction time and the fast 2-D interpolators are used.

    **Extrapolation**

    Outside table bounds, `"linear"` 2-D tables hold their end value (so their pressure slope there
    is zero) and 3-D tables extrapolate linearly, and `"cubic"` tables continue the end cubic. Set
    `warn_on_extrapolation=True` to log warnings.
    """

    __abstract_serializable__ = True

    def __init__(
        self,
        data: PVTData | PathLike[str] | str,
        interpolation_method: InterpolationMethod = "linear",
        validate: bool = True,
        warn_on_extrapolation: bool = False,
        pvt: StaticPVT | None = None,
        dtype: npt.DTypeLike = None,
        pvt_extrapolation: PVTExtrapolation = "linear",
    ) -> None:
        """
        Builds a `PVTTable` from raw tabulated data.

        :param data: Phase-tagged `PVTData` or path to a serialised file.
        :param interpolation_method: `"linear"` (default) or `"cubic"`.
        :param validate: Run physical-consistency checks on `data`.
        :param warn_on_extrapolation: Log a warning when queries fall outside
            the table pressure / temperature / salinity bounds.
        :param pvt: Optional `StaticPVT` carrying stock-tank reference densities
            (`stock_tank_oil_density`, `stock_tank_gas_density`, `stock_tank_water_density`).
            When provided, missing `density_table` and `compressibility_table` entries are
            built automatically, and the stock-tank densities are used to recompute oil
            density above the bubble point. Converted to `data.unit_system` if they differ.
        :param pvt_extrapolation: What the linear tables do outside their pressures, see
            `bores.types.PVTExtrapolation`. The cubic tables are not continued.
        :param dtype: Floating-point dtype of the tables and interpolators. Defaults to the
            dtype of `data`, or the active `BORES` precision.
        """
        if interpolation_method not in INTERPOLATION_DEGREES:
            raise ValidationError(
                f"Invalid interpolation_method {interpolation_method!r}. "
                f"Must be one of: {list(INTERPOLATION_DEGREES.keys())}"
            )
        if pvt_extrapolation not in ("linear", "hold"):
            raise ValidationError(
                f"Invalid `pvt_extrapolation` {pvt_extrapolation!r}. Must be 'linear' or 'hold'."
            )
        if not isinstance(data, PVTData):
            pvt_data = PVTData.read(data)  # type: ignore[assignment]
            if pvt_data is None:
                raise ValidationError(f"Invalid PVT data file {data!s}")
            data = pvt_data

        self._phase = data.phase
        self.interpolation_method: InterpolationMethod = interpolation_method
        self._validate_on_build = validate
        self.warn_on_extrapolation = warn_on_extrapolation
        self.pvt_extrapolation: PVTExtrapolation = pvt_extrapolation
        # Multiplier from this table's pressure unit to psi, for correlations fitted in psia
        self._pressure_to_psi = get_conversion_factors(data.unit_system, UnitSystem.FIELD)[
            "pressure"
        ]

        if interpolation_method != "linear":
            if len(data.pressures) < 4:
                raise ValidationError(
                    f"At least 4 pressure points required for {interpolation_method!r} "
                    f"interpolation, got {len(data.pressures)}."
                )
            if len(data.temperatures) < 4:
                raise ValidationError(
                    f"At least 4 temperature points required for "
                    f"{interpolation_method!r} interpolation, "
                    f"got {len(data.temperatures)}."
                )

        validate_pvt_data(data)
        if validate:
            check_physical_consistency(data)

        self._extrapolation_bounds: dict[str, tuple[Number, Number]] = {
            "pressure": (data.pressures[0], data.pressures[-1]),
            "temperature": (data.temperatures[0], data.temperatures[-1]),
        }
        if data.salinities is not None:
            self._extrapolation_bounds["salinity"] = (
                data.salinities[0],
                data.salinities[-1],
            )

        self._bubble_point_ndim: int | None = None
        if data.phase == FluidPhase.OIL and data.bubble_point_pressures is not None:
            self._bubble_point_ndim = data.bubble_point_pressures.ndim

        self._dew_point_ndim: int | None = None
        if data.phase == FluidPhase.GAS and data.dew_point_pressures is not None:
            self._dew_point_ndim = data.dew_point_pressures.ndim

        self.default_salinity: Number | None = (
            data.salinities[0] if data.salinities is not None else None
        )
        self._water_constant_salinity: bool = (
            data.phase == FluidPhase.WATER
            and data.salinities is not None
            and len(data.salinities) == 1
        )

        if dtype is None:
            if data.dtype is not None:
                self.dtype = np.dtype(data.dtype)
            else:
                self.dtype = get_compute_dtype()
                data.ensure_dtype(self.dtype, force=True)
        else:
            self.dtype = np.dtype(dtype)
            data.ensure_dtype(self.dtype, force=False)

        # Potentially augment data with derived tables before building interpolators
        self._pvt: StaticPVT | None = None
        self._stock_tank_oil_density: Number | None = None
        self._stock_tank_gas_density: Number | None = None
        self._stock_tank_water_density: Number | None = None
        # ft³/STB in FIELD units (1 otherwise); reconciles Rs (SCF/STB) with density units
        self._stb_to_volume = get_stb_to_volume_factor(data.unit_system)
        if pvt is not None:
            if pvt.unit_system != data.unit_system:
                pvt = pvt.convert(data.unit_system)
            self._pvt = pvt
            self._stock_tank_oil_density = pvt.stock_tank_oil_density
            self._stock_tank_gas_density = pvt.stock_tank_gas_density
            self._stock_tank_water_density = pvt.stock_tank_water_density
            data = build_derived_tables(data, pvt, self.dtype)

        self._data = data
        self._interpolatants: dict[str, typing.Any] = {}
        self._derivative_interpolatants: dict[str, typing.Any] = {}
        self._split_tables: dict[str, typing.Any] = {}
        """The linear tables of each live-phase property, found on first use."""
        self._fused_tables: LiveTables | FlatTables | None = None
        """The tables of the fused evaluation, found on first use (`None` if it has none)."""
        self._fused_tables_built: bool = False
        self._gas_water_tables: dict[int, GasWaterTables | None] = {}
        """The tables of a dry gas with the water that holds it, by the water table's `id`."""
        """Whether `_fused_tables` has been looked for."""
        self._water_vapor_tables: WaterVaporTables | None = None
        """The tables of the water vapor pass, found on first use."""
        self._warned_outside_range: bool = False
        self._warned_accepted_outside: bool = False
        # How many cells the last evaluation of every cell found outside the deck's pressures
        self._cells_outside: Integer = 0
        """Whether the fused evaluation has said that cells left the pressure knots."""
        self._third_derivative_interpolatants: dict[str, typing.Any] = {}
        """Slopes of the undersaturated tables along their `Rs` or `Rv` axis, by table name."""
        self.build_interpolants(data)

        logger.debug(
            "%s init: phase=%s, n_p=%d, n_t=%d, method=%r, n_interp=%d, n_deriv=%d",
            self.__class__.__name__,
            data.phase.value.upper(),  # type: ignore
            len(data.pressures),
            len(data.temperatures),
            interpolation_method,
            len(self._interpolatants),
            len(self._derivative_interpolatants),
        )

    def build_interpolants(self, data: PVTData) -> None:
        """Builds scipy / PCHIP interpolators and their pressure-derivatives."""
        phase = typing.cast(FluidPhase, data.phase)
        pressures = data.pressures
        temperatures = data.temperatures
        salinities = data.salinities
        use_pchip = self.interpolation_method == "cubic"
        # The cubic tables are left as they are
        extends = not use_pchip and self.pvt_extrapolation == "linear"
        top_pressure = max(
            EXTRAPOLATION_TOP_FACTOR * float(pressures[-1]),
            EXTRAPOLATION_TOP_PRESSURE_PSI / float(self._pressure_to_psi),
        )

        # Where each undersaturated branch leaves the saturation curve: the bubble point of its
        # `Rs`, or the saturated `Rv` of its pressure. The linear tables blend their branches from
        # there, so that a property does not jump when a cell changes regime
        anchors, anchored_along = data.bubble_point_pressures, ANCHORED_ALONG_PRESSURE
        if phase != FluidPhase.OIL:
            anchors, anchored_along = data.vaporized_oil_ratio_table, ANCHORED_ALONG_THIRD
        if anchors is None or anchors.ndim != 2:
            anchors, anchored_along = None, NOT_ANCHORED

        def register_2d(name: str, table: npt.NDArray | None) -> None:
            """Registers a 2-D property interpolator and its ∂/∂P derivative."""
            if table is None:
                return

            # FVFs are interpolated as `1/B` and inverted at query time
            reciprocal = name in RECIPROCAL_INTERPOLATED_TABLES
            values = 1.0 / table if reciprocal else table
            if use_pchip:
                interpolant = build_pchip_2d_interpolator(
                    pressures, temperatures, values, dtype=self.dtype
                )
                derivative = build_pchip_2d_derivative_interpolator(
                    pressures, temperatures, values, dtype=self.dtype
                )
                if reciprocal:
                    interpolant, derivative = invert_interpolators(interpolant, derivative)
            else:
                # Compiled kernels, with `B = 1 / g` and `-g' / g²` fused in for a `1/B` table
                knots = pressures
                if extends:
                    knots, values = extend_pressure_rows(
                        pressures=pressures,
                        values=values,
                        name=name,
                        top_pressure=top_pressure,
                    )
                interpolant = build_linear_2d_interpolator(
                    knots, temperatures, values, reciprocal=reciprocal, dtype=self.dtype
                )
                derivative = build_linear_2d_interpolator(
                    knots,
                    temperatures,
                    values,
                    reciprocal=reciprocal,
                    derivative=True,
                    dtype=self.dtype,
                )
            self._interpolatants[name] = interpolant
            self._derivative_interpolatants[name] = derivative

        def register_3d(
            name: str, table: npt.NDArray | None, axis: npt.NDArray | None = None
        ) -> None:
            """
            Registers a 3-D property interpolator over `(pressure, temperature, axis)`.

            *axis* is the third coordinate: salinity by default (water, and gas solubility
            in water), or the Rv axis of the undersaturated wet-gas tables. For
            single-salinity tables the 3-D array is pre-sliced to 2-D and a fast 2-D
            interpolator is registered instead.
            """
            third_axis = salinities if axis is None else axis
            if table is None or third_axis is None:
                return

            if axis is None and self._water_constant_salinity:
                register_2d(name, table[:, :, 0])
                return

            # FVFs are interpolated as `1/B` and inverted at query time
            reciprocal = name in RECIPROCAL_INTERPOLATED_TABLES
            values = 1.0 / table if reciprocal else table
            if len(third_axis) == 1:
                # One value on the third axis: the property is flat along it, so interpolate
                # over pressure and temperature and ignore the third coordinate
                flat_values = values[:, :, 0]
                flat_pressures = pressures
                if extends:
                    # The knots of the 2-D tables, which are read beside this one
                    flat_pressures, flat_values = extend_pressure_rows(
                        pressures=pressures,
                        values=flat_values,
                        name=name,
                        top_pressure=top_pressure,
                    )
                if use_pchip:
                    flat = build_pchip_2d_interpolator(
                        pressures, temperatures, flat_values, dtype=self.dtype
                    )
                    flat_derivative = build_pchip_2d_derivative_interpolator(
                        pressures, temperatures, flat_values, dtype=self.dtype
                    )
                    if reciprocal:
                        flat, flat_derivative = invert_interpolators(flat, flat_derivative)
                else:
                    flat = build_linear_2d_interpolator(
                        flat_pressures,
                        temperatures,
                        flat_values,
                        reciprocal=reciprocal,
                        dtype=self.dtype,
                    )
                    flat_derivative = build_linear_2d_interpolator(
                        flat_pressures,
                        temperatures,
                        flat_values,
                        reciprocal=reciprocal,
                        derivative=True,
                        dtype=self.dtype,
                    )

                def over_points(
                    function: typing.Callable[[typing.Any, typing.Any], typing.Any],
                ) -> typing.Callable[[typing.Any], typing.Any]:
                    """Takes `(n, 3)` points, as the 3-D interpolants do, and drops the third."""
                    return lambda points: function(points[:, 0], points[:, 1])

                self._interpolatants[name] = over_points(flat)
                self._derivative_interpolatants[name] = over_points(flat_derivative)
                if name.startswith("undersaturated_"):
                    # Flat along the third axis, so the slope along it is zero
                    self._third_derivative_interpolatants[name] = lambda points: np.zeros(
                        len(points), dtype=self.dtype
                    )
                return

            if use_pchip:
                # PCHIP for the values too, so they are consistent with the derivative
                # (`RegularGridInterpolator("cubic")` is a different, tensor-product spline).
                interpolant = build_pchip_3d_interpolator(
                    pressures, temperatures, third_axis, values, dtype=self.dtype
                )
                derivative = build_pchip_3d_derivative_interpolator(
                    pressures, temperatures, third_axis, values, dtype=self.dtype
                )
                if reciprocal:
                    interpolant, derivative = invert_interpolators(interpolant, derivative)
            else:
                branches = name.startswith("undersaturated_")
                anchoring = {
                    "anchors": anchors if branches else None,
                    "anchored_along": anchored_along if branches else NOT_ANCHORED,
                }
                interpolant = build_linear_3d_interpolator(
                    pressures,
                    temperatures,
                    third_axis,
                    values,
                    reciprocal=reciprocal,
                    dtype=self.dtype,
                    **anchoring,  # type: ignore[arg-type]
                )
                derivative = build_linear_3d_interpolator(
                    pressures,
                    temperatures,
                    third_axis,
                    values,
                    reciprocal=reciprocal,
                    derivative=True,
                    dtype=self.dtype,
                    **anchoring,  # type: ignore[arg-type]
                )
                if branches:
                    self._third_derivative_interpolatants[name] = build_linear_3d_interpolator(
                        pressures,
                        temperatures,
                        third_axis,
                        values,
                        reciprocal=reciprocal,
                        derivative=True,
                        along_third=True,
                        dtype=self.dtype,
                        **anchoring,  # type: ignore[arg-type]
                    )
            self._interpolatants[name] = interpolant
            self._derivative_interpolatants[name] = derivative

        # Oil and gas viscosity follows the rule that interpolates `1/B` and `1/(B·μ)` linearly
        # between rows (see `compose_quotient_viscosity`). The cubic method keeps `μ` itself.
        quotient = not use_pchip and phase in (FluidPhase.OIL, FluidPhase.GAS)

        def register_viscosity(
            name: str,
            viscosity_table: npt.NDArray | None,
            fvf_table: npt.NDArray | None,
            axis: npt.NDArray | None = None,
        ) -> None:
            """
            Registers a viscosity interpolator: `μ = (1/B) / (1/(B·μ))` from two linear tables
            where `quotient` holds, the table's own values otherwise.
            """
            if viscosity_table is None or fvf_table is None or not quotient:
                if axis is None:
                    register_2d(name, viscosity_table)
                else:
                    register_3d(name, viscosity_table, axis)
                return

            inverse_name = name.replace("viscosity", "inverse_fvf")
            product_name = name.replace("viscosity", "inverse_fvf_viscosity")
            inverse_fvf = 1.0 / fvf_table
            inverse_product = inverse_fvf / viscosity_table
            if axis is None:
                register_2d(inverse_name, inverse_fvf)
                register_2d(product_name, inverse_product)
            else:
                register_3d(inverse_name, inverse_fvf, axis)
                register_3d(product_name, inverse_product, axis)
            compose_quotient_viscosity(
                interpolants=self._interpolatants,
                derivatives=self._derivative_interpolatants,
                third_derivatives=self._third_derivative_interpolatants,
                name=name,
                inverse_fvf=inverse_name,
                inverse_product=product_name,
            )

        # Shared properties
        if phase == FluidPhase.WATER:
            register_3d("viscosity", data.viscosity_table)
            register_3d("density", data.density_table)
            register_3d("formation_volume_factor", data.formation_volume_factor_table)
            register_3d("compressibility", data.compressibility_table)
            register_2d("dissolved_gas_volume", data.dissolved_gas_volume_table)
        else:
            register_viscosity(
                "viscosity", data.viscosity_table, data.formation_volume_factor_table
            )
            register_2d("density", data.density_table)
            register_2d("formation_volume_factor", data.formation_volume_factor_table)
            register_2d("compressibility", data.compressibility_table)

        # Phase-specific
        if phase == FluidPhase.OIL:
            # Undersaturated live oil: one branch per Rs, 3-D over `(pressure, temperature, Rs)`
            solution_gor_axis = data.solution_gas_to_oil_ratios
            register_3d(
                "undersaturated_formation_volume_factor",
                data.undersaturated_formation_volume_factor_table,
                solution_gor_axis,
            )
            register_viscosity(
                "undersaturated_viscosity",
                data.undersaturated_viscosity_table,
                data.undersaturated_formation_volume_factor_table,
                solution_gor_axis,
            )

            register_2d("solution_gor", data.solution_gor_table)
            register_2d("vaporized_oil_gas_ratio", None)  # not applicable for oil

            bubble_point_array = data.bubble_point_pressures
            if bubble_point_array is not None:
                if bubble_point_array.ndim == 1:
                    self._interpolatants["bubble_point_pressure"] = interp1d(
                        x=temperatures,
                        y=bubble_point_array,
                        kind=self.interpolation_method,
                        bounds_error=False,
                        fill_value="extrapolate",  # type: ignore[arg-type]
                    )
                else:
                    solution_gors = data.solution_gas_to_oil_ratios
                    assert solution_gors is not None
                    if use_pchip:
                        self._interpolatants["bubble_point_pressure"] = (
                            build_pchip_2d_interpolator(
                                solution_gors,
                                temperatures,
                                bubble_point_array,  # type: ignore
                                dtype=self.dtype,
                            )
                        )
                        self._derivative_interpolatants["dpb_drs"] = (
                            build_pchip_2d_derivative_interpolator(
                                solution_gors,
                                temperatures,
                                bubble_point_array,  # type: ignore
                                dtype=self.dtype,
                            )
                        )
                    else:
                        self._interpolatants["bubble_point_pressure"] = (
                            build_linear_2d_interpolator(
                                solution_gors,
                                temperatures,
                                bubble_point_array,
                                dtype=self.dtype,
                            )
                        )
                        self._derivative_interpolatants["dpb_drs"] = build_linear_2d_interpolator(
                            solution_gors,
                            temperatures,
                            bubble_point_array,
                            derivative=True,
                            dtype=self.dtype,
                        )

        if phase == FluidPhase.GAS:
            register_2d("compressibility_factor", data.compressibility_factor_table)
            register_2d("vaporized_oil_gas_ratio", data.vaporized_oil_ratio_table)
            register_2d("vaporized_water_gas_ratio", data.vaporized_water_ratio_table)
            register_3d("solubility_in_water", data.solubility_in_water_table)

            # Undersaturated wet gas: 3-D over `(pressure, temperature, Rv)`
            rv_axis = data.vaporized_oil_ratios
            register_3d(
                "undersaturated_formation_volume_factor",
                data.undersaturated_formation_volume_factor_table,
                rv_axis,
            )
            register_viscosity(
                "undersaturated_viscosity",
                data.undersaturated_viscosity_table,
                data.undersaturated_formation_volume_factor_table,
                rv_axis,
            )

            dp = data.dew_point_pressures
            if dp is not None:
                if dp.ndim == 1:
                    self._interpolatants["dew_point_pressure"] = interp1d(
                        x=temperatures,
                        y=dp,
                        kind=self.interpolation_method,
                        bounds_error=False,
                        fill_value="extrapolate",  # type: ignore[arg-type]
                    )
                elif rv_axis is not None:
                    # Pdew(Rv, T), the gas-side analogue of Pb(Rs, T)
                    if use_pchip:
                        self._interpolatants["dew_point_pressure"] = build_pchip_2d_interpolator(
                            rv_axis,
                            temperatures,
                            dp,  # type: ignore
                            dtype=self.dtype,
                        )
                    else:
                        self._interpolatants["dew_point_pressure"] = build_linear_2d_interpolator(
                            rv_axis, temperatures, dp, dtype=self.dtype
                        )

        if phase == FluidPhase.WATER:
            register_3d("bubble_point_pressure", data.bubble_point_pressure_table)
            register_2d("gas_free_fvf", data.gas_free_water_fvf_table)

    def __getstate__(self) -> dict[str, typing.Any]:
        """
        Returns what a pickle keeps: the table's data and settings, without its interpolators.

        The interpolators are closures, which cannot be pickled, and the fused tables are keyed by
        the `id` of another table, which means nothing in another process. `__setstate__` builds
        them again from the data, which gives the same values bit for bit.

        :returns: The instance state without the built interpolators and caches.
        """
        state = dict(self.__dict__)
        for name in _REBUILT_ON_LOAD:
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict[str, typing.Any]) -> None:
        """
        Restores a pickled table and builds its interpolators again from its data.

        :param state: What `__getstate__` returned.
        """
        self.__dict__.update(state)  # type: ignore[attr-defined]
        self._interpolatants = {}
        self._derivative_interpolatants = {}
        self._third_derivative_interpolatants = {}
        self._split_tables = {}
        self._fused_tables = None
        self._fused_tables_built = False
        self._gas_water_tables = {}
        self._water_vapor_tables = None
        self._warned_outside_range = False
        self._warned_accepted_outside = False
        self._cells_outside = 0
        self.build_interpolants(self._data)

    def __dump__(self) -> dict[str, typing.Any]:
        dumped: dict[str, typing.Any] = {
            "data": self._data.dump(),
            "interpolation_method": self.interpolation_method,
            "validate": self._validate_on_build,
            "warn_on_extrapolation": self.warn_on_extrapolation,
            "pvt_extrapolation": self.pvt_extrapolation,
        }
        if self._pvt is not None:
            dumped["pvt"] = self._pvt.dump()
        return dumped

    @classmethod
    def __load__(cls, data: typing.Mapping[str, typing.Any]) -> "PVTTable":
        pvt_data = PVTData.load(data["data"])
        static_pvt = StaticPVT.load(data["pvt"]) if data.get("pvt") is not None else None
        return cls(
            data=pvt_data,
            interpolation_method=data.get("interpolation_method", "linear"),
            validate=data.get("validate", True),
            warn_on_extrapolation=data.get("warn_on_extrapolation", False),
            pvt=static_pvt,
            pvt_extrapolation=data.get("pvt_extrapolation", "linear"),
        )

    @property
    def phase(self) -> FluidPhase:
        """Returns fluid phase this table describes."""
        return typing.cast(FluidPhase, self._phase)

    @property
    def stock_tank_oil_density(self) -> Number | None:
        """Returns the density of the oil at stock-tank conditions, if this table was given it."""
        return self._stock_tank_oil_density

    @property
    def stock_tank_gas_density(self) -> Number | None:
        """Returns the density of the gas at standard conditions, if this table was given it."""
        return self._stock_tank_gas_density

    @property
    def stock_tank_water_density(self) -> Number | None:
        """Returns the density of the water at stock-tank conditions, if this table was given it."""
        return self._stock_tank_water_density

    @property
    def unit_system(self) -> UnitSystem:
        """Returns unit system of the underlying table data."""
        return typing.cast(UnitSystem, self._data.unit_system)

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the table's values: finite, in order, and physically sensible (positive
        viscosities, densities and volume factors, and so on). They are also checked when the
        table is built, unless that was switched off.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for check in (validate_pvt_data, check_physical_consistency):
            try:
                check(self._data)
            except ValidationError as exc:
                report.error(source=self, message=str(exc))

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `PVTTable` with all dimensional quantities rescaled to *target*.

        The underlying `PVTData` (pressure and temperature axes, densities, FVFs,
        viscosities, compressibilities, gas-oil and oil-gas ratios) and the optional
        `StaticPVT` are rescaled using `get_conversion_factors`. Dimensionless
        quantities (e.g. the z-factor) and salinities (ppm) are copied unchanged.

        :param target: Target `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the default.
        :returns `PVTTable`: New `PVTTable` in *target* units.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)

        return self.__class__(
            data=self._data.convert(target, table=table),
            interpolation_method=self.interpolation_method,
            validate=False,  # already validated at construction
            warn_on_extrapolation=self.warn_on_extrapolation,
            pvt=self._pvt.convert(target, table=table) if self._pvt is not None else None,
            dtype=self.dtype,
            pvt_extrapolation=self.pvt_extrapolation,
        )

    def has(self, name: str) -> bool:
        """Returns `True` if an interpolator for *name* was built."""
        return name in self._interpolatants

    def __contains__(self, name: str, /) -> bool:
        return self.has(name)

    def _warn_extrapolation(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
    ) -> None:
        if not self.warn_on_extrapolation:
            return

        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        min_pressure, max_pressure = self._extrapolation_bounds["pressure"]
        min_temperature, max_temperature = self._extrapolation_bounds["temperature"]
        if np.any(pressure_array < min_pressure) or np.any(pressure_array > max_pressure):
            logger.warning(
                "Pressure extrapolation: queried P ∈ [%.1f, %.1f] psi, "
                "table range [%.1f, %.1f] psi",
                float(pressure_array.min()),
                float(pressure_array.max()),
                min_pressure,
                max_pressure,
            )

        if np.any(temperature_array < min_temperature) or np.any(
            temperature_array > max_temperature
        ):
            logger.warning(
                "Temperature extrapolation: queried T ∈ [%.1f, %.1f] °F, "
                "table range [%.1f, %.1f] °F",
                float(temperature_array.min()),
                float(temperature_array.max()),
                min_temperature,
                max_temperature,
            )

        if salinity is not None and "salinity" in self._extrapolation_bounds:
            salinity_array = np.atleast_1d(salinity)
            min_salinity, max_salinity = self._extrapolation_bounds["salinity"]
            if np.any(salinity_array < min_salinity) or np.any(salinity_array > max_salinity):
                logger.warning(
                    "Salinity extrapolation: queried S ∈ [%.0f, %.0f] ppm, "
                    "table range [%.0f, %.0f] ppm",
                    float(salinity_array.min()),
                    float(salinity_array.max()),
                    min_salinity,
                    max_salinity,
                )

    def query(
        self,
        name: str,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Evaluates a 2-D interpolator at `(pressure, temperature)` pairs.

        :param name: Key in `_interpolatants` / `_derivative_interpolatants`.
        :param pressure: Pressure.
        :param temperature: Temperature.
        :param derivative: If `True`, return `∂/∂P` instead of the value.
        :returns: Interpolated value (or derivative), or `None` when the
            table was not built.
        """
        store = self._derivative_interpolatants if derivative else self._interpolatants
        interp = store.get(name)
        if interp is None:
            return None
        if not derivative:
            self._warn_extrapolation(pressure, temperature)

        is_scalar = np.isscalar(pressure) and np.isscalar(temperature)
        dtype = self.dtype
        if is_scalar:
            raw = (
                interp.ev(pressure, temperature)
                if hasattr(interp, "ev")
                else interp(np.atleast_1d(pressure), np.atleast_1d(temperature))[0]
            )
            result = dtype.type(raw)  # type: ignore[attr-defined]
        else:
            pressure_array = np.atleast_1d(pressure)
            temperature_array = np.atleast_1d(temperature)
            if pressure_array.shape != temperature_array.shape:
                if pressure_array.size == 1:
                    pressure_array = np.full_like(
                        temperature_array, pressure_array[0], dtype=dtype
                    )
                elif temperature_array.size == 1:
                    temperature_array = np.full_like(
                        pressure_array, temperature_array[0], dtype=dtype
                    )
                else:
                    raise ValidationError(
                        f"Incompatible shapes: pressure {pressure_array.shape}, temperature {temperature_array.shape}"
                    )
            result = (
                interp.ev(pressure_array, temperature_array)
                if hasattr(interp, "ev")
                else interp(pressure_array, temperature_array)
            )
            if isinstance(result, np.ndarray) and result.shape != pressure_array.shape:
                # Some interpolators flatten their inputs
                result = result.reshape(pressure_array.shape)

        if (is_array := isinstance(result, np.ndarray)) and result.ndim == 0:
            return typing.cast(Number, dtype.type(result))  # type: ignore[attr-defined]
        elif is_array and result.size == 1:
            return typing.cast(Number, dtype.type(result.item()))  # type: ignore[attr-defined]
        return typing.cast("NumberArray[NDimension]", result.astype(dtype, copy=False))

    def squery(
        self,
        name: str,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension],
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Evaluates a 3-D interpolator at `(pressure, temperature, salinity)` points.

        When `_water_constant_salinity` is `True` the registered
        interpolator is actually 2-D (the salinity slice was taken at
        construction) and `query` is called directly.

        :param name: Interpolator key.
        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl).
        :param derivative: Return `∂/∂P` when `True`.
        :returns: Interpolated value or `None`.
        """
        if self._water_constant_salinity:
            return self.query(name, pressure, temperature, derivative=derivative)

        store = self._derivative_interpolatants if derivative else self._interpolatants
        interp = store.get(name)
        if interp is None:
            return None
        if not derivative:
            self._warn_extrapolation(pressure, temperature, salinity)

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        salinity_array = np.atleast_1d(salinity)
        pressure_array, temperature_array, salinity_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, salinity=salinity_array
        )
        points = np.column_stack([
            pressure_array.ravel(),
            temperature_array.ravel(),
            salinity_array.ravel(),
        ])
        result = interp(points).reshape(pressure_array.shape).astype(dtype, copy=False)

        if result.ndim == 0:
            return typing.cast(Number, dtype.type(result))  # type: ignore[attr-defined]
        if result.size == 1:
            return typing.cast(Number, dtype.type(result.item()))  # type: ignore[attr-defined]
        return typing.cast("NumberArray[NDimension]", result.astype(dtype, copy=False))

    def resolve_salinity(self, salinity: TableQuery[NDimension] | None) -> TableQuery[NDimension]:
        if salinity is not None:
            return salinity
        if self.default_salinity is not None:
            return self.default_salinity
        raise ValidationError(
            "Salinity is required for water-phase PVT lookup but none was provided "
            "and no default salinity is set."
        )

    def solution_gor_at_bubble_point(
        self,
        temperature: TableQuery[NDimension],
        bubble_point_pressure: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets the Rs of oil at its bubble point, the value it keeps while it stays undersaturated.

        The cell's own `solution_gor` when given; otherwise `Rs_sat` read off the saturated table
        at `(Pb, T)`, which is the Rs of that bubble point.

        :param temperature: Temperature.
        :param bubble_point_pressure: Bubble-point pressure of the oil.
        :param solution_gor: Rs of the oil, if known.
        :returns: Rs, or `None` when neither `solution_gor` nor an Rs table is available.
        """
        if solution_gor is not None:
            return solution_gor  # type: ignore[return-value]
        return self.query("solution_gor", bubble_point_pressure, temperature)

    def warn_outside_pressure_range(self, count: Integer) -> None:
        """
        Notes how many cells an evaluation found with a pressure outside the table's own, and
        says so once per table: a warning if the table holds its end values there, a note if it
        is continued, which an iterate of the solver may well need.

        The fused evaluation counts such cells for free. `warn_on_extrapolation` is the
        per-query check, which the fused evaluation does not serve.

        :param count: How many cells are outside, from the fused evaluation.
        """
        self._cells_outside = count
        if count <= 0 or self._warned_outside_range:
            return

        self._warned_outside_range = True
        low, high = self._extrapolation_bounds["pressure"]
        phase = self._phase.value if self._phase is not None else "fluid"  # type: ignore[union-attr]
        if self.pvt_extrapolation == "linear" and self.interpolation_method != "cubic":
            logger.info(
                "%d cell(s) hold a %s pressure outside the deck's PVT table [%.6g, %.6g]; the "
                "table is continued in a straight line from its last two rows.",
                int(count),
                phase,
                float(low),
                float(high),
            )
            return

        logger.warning(
            "%d cell(s) hold a %s pressure outside the PVT table's range [%.6g, %.6g]. Beyond it "
            "the table holds its end values, so the fluid is taken as incompressible there "
            "(gas above its last row) and its properties can jump where a cell changes regime. "
            "Extend the table to cover the pressures reached. Said once per table.",
            int(count),
            phase,
            float(low),
            float(high),
        )

    def warn_accepted_outside(self) -> None:
        """
        Warns, once per table, if the last evaluation found cells outside the deck's pressures
        of a table that is continued there. Called for the state a step is accepted with.
        """
        if (
            self._cells_outside <= 0
            or self._warned_accepted_outside
            or self.pvt_extrapolation != "linear"
            or self.interpolation_method == "cubic"
        ):
            return

        self._warned_accepted_outside = True
        low, high = self._extrapolation_bounds["pressure"]
        logger.warning(
            "A step was accepted with %d cell(s) holding a %s pressure outside the deck's PVT "
            "table [%.6g, %.6g], where the table is continued in a straight line from its last "
            "two rows. Extend the table to cover the pressures reached. Said once per table.",
            int(self._cells_outside),
            self._phase.value if self._phase is not None else "fluid",  # type: ignore[union-attr]
            float(low),
            float(high),
        )

    def get_linear_table(self, name: str) -> LinearTable | None:
        """
        Returns the linear table behind a property's interpolator.

        :param name: Property key, as `has` takes it.
        :returns: The table, or `None` if there is no such property or it is not a linear table.
        """
        return getattr(self._interpolatants.get(name), "table", None)

    def get_fused_tables(self) -> LiveTables | FlatTables | None:
        """
        Returns the tables the fused evaluation (`pvt.fused`) reads, built once.

        The fused evaluation gives bitwise what the queries of this table give, from one compiled
        pass, so it applies only where every query reads a linear table of double precision:
        a live oil (`PVTO`) or wet gas (`PVTG`) with a saturation curve and undersaturated tables,
        and a phase with nothing dissolved in it (dead oil, dry gas, water of one salinity).

        :returns: `LiveTables` or `FlatTables`, or `None` for a table without a fused form (cubic
            tables, an oil on its compressibility branch, gas that dissolves in or vaporizes
            water, water of several salinities or one that swells with dissolved gas, a table
            that warns on extrapolation).
        """
        if not self._fused_tables_built:
            self._fused_tables = self._build_fused_tables()
            self._fused_tables_built = True
        return self._fused_tables

    def get_water_vapor_tables(self) -> WaterVaporTables | None:
        """
        Returns the tables the water vapor pass reads, built once.

        :returns: The tables, or `None` for a gas with no water vapor tables.
        :raises ValueError: If the table was built without the stock-tank water density, which
            sets the mass the vapor adds.
        """
        data = self._data.water_vapor
        if self._phase != FluidPhase.GAS or data is None:
            return None
        if self._water_vapor_tables is None:
            if self._stock_tank_water_density is None:
                raise ValueError("The water vapor pass needs the stock-tank water density.")
            self._water_vapor_tables = build_water_vapor_tables(
                data=data, water_mass=self._stb_to_volume * self._stock_tank_water_density
            )
        return self._water_vapor_tables

    def get_fused_gas_water_tables(self, water: "PVTTable") -> GasWaterTables | None:
        """
        Returns the tables `evaluate_gas_water` reads for this gas and the water that holds it,
        built once per water table.

        The gas must be a dry gas with `Rsw` (and `Rvw`, if it has it) at one salinity, the water
        of one salinity with a dissolved-gas volume table, both in double precision with linear
        tables of the same knots and with stock-tank densities, and neither warning on
        extrapolation.

        :param water: The water table.
        :returns: The tables, or `None` for a pair with no fused form.
        """
        key = id(water)
        if key not in self._gas_water_tables:
            self._gas_water_tables[key] = self._build_gas_water_tables(water)
        return self._gas_water_tables[key]

    def _build_gas_water_tables(self, water: "PVTTable") -> GasWaterTables | None:
        """Builds the tables of `get_fused_gas_water_tables`."""
        data = self._data
        water_density = water._stock_tank_water_density
        gas_density = self._stock_tank_gas_density
        solubility_table = data.solubility_in_water_table
        live_names = (
            "solution_gor",
            "vaporized_oil_gas_ratio",
            "bubble_point_pressure",
            "dew_point_pressure",
            "undersaturated_formation_volume_factor",
            "undersaturated_viscosity",
        )
        if (
            self._phase != FluidPhase.GAS
            or water._phase != FluidPhase.WATER
            or not self.has_solubility_in_water
            or not water._water_constant_salinity
            or not water.has("dissolved_gas_volume")
            or self.warn_on_extrapolation
            or water.warn_on_extrapolation
            or self.dtype != np.float64
            or water.dtype != np.float64
            or any(self.has(name) for name in live_names)
            or water_density is None
            or gas_density is None
            or solubility_table is None
            or solubility_table.shape[2] != 1
        ):
            return None

        knots, solubility_rows = data.pressures, solubility_table[:, :, 0]
        if self.pvt_extrapolation == "linear" and self.interpolation_method != "cubic":
            knots, solubility_rows = extend_pressure_rows(
                pressures=knots,
                values=solubility_rows,
                name="solubility_in_water",
                top_pressure=max(
                    EXTRAPOLATION_TOP_FACTOR * float(knots[-1]),
                    EXTRAPOLATION_TOP_PRESSURE_PSI / float(self._pressure_to_psi),
                ),
            )

        solubility = getattr(
            build_linear_2d_interpolator(knots, data.temperatures, solubility_rows),
            "table",
            None,
        )
        tables = {
            "water_fvf": water.get_linear_table("formation_volume_factor"),
            "water_viscosity": water.get_linear_table("viscosity"),
            "dissolved_volume": water.get_linear_table("dissolved_gas_volume"),
            "solubility": solubility,
            "gas_fvf": self.get_linear_table("formation_volume_factor"),
            "gas_viscosity": self.get_linear_table("viscosity"),
            "gas_density": self.get_linear_table("density"),
        }
        if any(table is None for table in tables.values()):
            return None
        return build_gas_water_tables(
            **tables,  # type: ignore[arg-type]
            vaporized_water=(
                self.get_linear_table("vaporized_water_gas_ratio")
                if self.has_vaporized_water
                else None
            ),
            stock_tank_water_density=water_density,
            stock_tank_gas_density=gas_density,
            stb_to_volume=self._stb_to_volume,
            pressure_range=self._extrapolation_bounds["pressure"],
        )

    def _build_fused_tables(self) -> LiveTables | FlatTables | None:
        """Builds the tables of `get_fused_tables`."""
        fvf = self.get_linear_table("formation_volume_factor")
        viscosity = self.get_linear_table("viscosity")
        density = self.get_linear_table("density")
        if (
            self.warn_on_extrapolation
            or fvf is None
            or viscosity is None
            or density is None
            or self.dtype != np.float64
        ):
            return None

        phase = self._phase
        if phase == FluidPhase.WATER:
            if not self._water_constant_salinity or self.has("dissolved_gas_volume"):
                return None
            return build_flat_tables(
                fvf=fvf,
                viscosity=viscosity,
                density=density,
                pressure_range=self._extrapolation_bounds["pressure"],
            )

        ratio_name, saturation_pressure_name = (
            ("solution_gor", "bubble_point_pressure")
            if phase == FluidPhase.OIL
            else ("vaporized_oil_gas_ratio", "dew_point_pressure")
        )
        branch_names = (
            "undersaturated_formation_volume_factor",
            "undersaturated_viscosity",
        )
        # Water vapor tables leave the core gas as it is: the vapor is a pass after its kernels
        if phase == FluidPhase.GAS and (
            self.has_solubility_in_water
            or (self.has_vaporized_water and self._data.water_vapor is None)
        ):
            return None

        live_names = (ratio_name, saturation_pressure_name, *branch_names)
        if not any(self.has(name) for name in live_names):
            return build_flat_tables(
                fvf=fvf,
                viscosity=viscosity,
                density=density,
                pressure_range=self._extrapolation_bounds["pressure"],
            )

        if (
            phase == FluidPhase.OIL
            and self.has(ratio_name)
            and not any(self.has(name) for name in (saturation_pressure_name, *branch_names))
        ):
            # A deck's dead oil carries an `Rs` table of zeros
            ratio_table = self.get_linear_table(ratio_name)
            if ratio_table is not None and not np.any(ratio_table.values):
                return build_flat_tables(
                    fvf=fvf,
                    viscosity=viscosity,
                    density=density,
                    pressure_range=self._extrapolation_bounds["pressure"],
                    zero_ratio=True,
                )

        ratio = self.get_linear_table(ratio_name)
        branch_fvf = self.get_linear_table(branch_names[0])
        branch_viscosity = self.get_linear_table(branch_names[1])
        if (
            ratio is None
            or branch_fvf is None
            or branch_viscosity is None
            or not self.has(saturation_pressure_name)
            or self._stock_tank_oil_density is None
            or self._stock_tank_gas_density is None
        ):
            return None

        return build_live_tables(
            fvf=fvf,
            viscosity=viscosity,
            ratio=ratio,
            branch_fvf=branch_fvf,
            branch_viscosity=branch_viscosity,
            stock_tank_oil_density=self._stock_tank_oil_density,
            stock_tank_gas_density=self._stock_tank_gas_density,
            stb_to_volume=self._stb_to_volume,
            pressure_range=self._extrapolation_bounds["pressure"],
        )

    def _get_split_tables(self, name: str) -> tuple[LinearTable, LinearTable] | None:
        """
        Returns the linear tables of a live phase's property, the saturation curve's and the
        undersaturated branch's, for the fused read, or `None` if either is not linear and
        three-dimensional (a cubic table, or a branch with one `Rs` or `Rv` knot).

        :param name: Property key (`"formation_volume_factor"` or `"viscosity"`).
        """
        found = self._split_tables.get(name, False)
        if found is False:
            saturated = getattr(self._interpolatants.get(name), "table", None)
            branch = getattr(self._interpolatants.get(f"undersaturated_{name}"), "table", None)
            found = (
                (saturated, branch)
                if saturated is not None
                and branch is not None
                and branch.thirds.size > 0
                and not (saturated.quotient or branch.quotient)
                else None
            )
            self._split_tables[name] = found
        return found

    def finish_result(self, result: npt.NDArray[np.floating]) -> TableResult[NDimension]:
        """
        Gives a query result in the table's dtype: a scalar for a single value, an array
        otherwise, without a copy when it is already in that dtype.

        :param result: The result array.
        :returns: The scalar or array.
        """
        dtype = self.dtype
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    def get_gas_saturation_pressure(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension],
        saturated: BooleanArray[NDimension] | None,
    ) -> TableResult[NDimension] | None:
        """
        Gets the saturation pressure a split query of a wet gas needs.

        Where the regime is given, it decides which table each cell reads and the dew point is
        never compared with the pressure, so the lookup (a table read and its temporaries) is
        skipped and `pressure` stands in for it.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param vaporized_oil_ratio: `Rv`.
        :param saturated: The regime of each cell, if imposed.
        :returns: The dew-point pressure, `pressure` where `saturated` is given, or `None` if the
            table has no dew-point curve.
        """
        if saturated is not None and "dew_point_pressure" in self._interpolatants:
            return typing.cast("TableResult[NDimension]", pressure)
        return self.dew_point_pressure(temperature, vaporized_oil_ratio=vaporized_oil_ratio)

    def saturation_split_query(
        self,
        name: str,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        state: TableQuery[NDimension],
        saturation_pressure: TableResult[NDimension] | None,
        *,
        derivative: bool = False,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Evaluates a live-phase property across its saturated and undersaturated regimes.

        Saturated states (`P <= saturation_pressure`) read the 2-D table `name`, which holds the
        property along the saturation curve. Undersaturated states read the 3-D table
        `undersaturated_<name>` at `(P, T, state)`, where `state` is the cell's own Rv (wet gas),
        which stays fixed while the gas is undersaturated.

        :param name: Property key (`"formation_volume_factor"` or `"viscosity"`).
        :param pressure: Pressure.
        :param temperature: Temperature.
        :param state: Rv of the gas.
        :param saturation_pressure: Dew-point pressure of each state. When `None` every state
            is treated as saturated.
        :param derivative: Return `∂/∂P` (at fixed Rv when undersaturated) instead of the value.
        :returns: The property, or `None` when the table is absent.
        """
        if saturation_pressure is None:
            return self.query(name, pressure, temperature, derivative=derivative)

        dtype = self.dtype
        pressure_array, temperature_array, state_array, saturation_array = broadcast_query_arrays(
            pressure=np.atleast_1d(pressure),
            temperature=np.atleast_1d(temperature),
            state=np.atleast_1d(state),
            saturation=np.atleast_1d(saturation_pressure),
        )
        tables = self._get_split_tables(name)
        if tables is not None:
            if not derivative:
                self._warn_extrapolation(pressure_array, temperature_array)

            regime = (
                None
                if saturated is None
                else np.ascontiguousarray(
                    np.broadcast_to(np.atleast_1d(saturated), pressure_array.shape).reshape(-1),
                    dtype=np.float64,
                )
            )
            found = evaluate_linear_split(
                tables[0],
                tables[1],
                pressure=np.ascontiguousarray(pressure_array, dtype=np.float64).reshape(-1),
                temperature=np.ascontiguousarray(temperature_array, dtype=np.float64).reshape(-1),
                state=np.ascontiguousarray(state_array, dtype=np.float64).reshape(-1),
                saturation_pressure=np.ascontiguousarray(
                    saturation_array, dtype=np.float64
                ).reshape(-1),
                regime=regime,  # type: ignore[arg-type]
                derivative=derivative,
            ).reshape(pressure_array.shape)
            return typing.cast(
                "TableResult[NDimension]",
                dtype.type(found.item())  # type: ignore[attr-defined]
                if found.size == 1
                else found.astype(dtype, copy=False),
            )

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=saturation_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.query(  # type: ignore[index]
                name,
                pressure_array[saturated],
                temperature_array[saturated],
                derivative=derivative,
            )
        if np.any(undersaturated):
            result[undersaturated] = self.squery(  # type: ignore[index]
                f"undersaturated_{name}",
                pressure_array[undersaturated],
                temperature_array[undersaturated],
                state_array[undersaturated],
                derivative=derivative,
            )

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    def can_rebuild_density(self) -> bool:
        """
        Whether a live phase's density is built from its own ratio and formation volume factor,
        which needs its ratio and saturation-pressure curves, `B`, and both stock-tank densities.
        """
        oil = self._phase == FluidPhase.OIL
        return (
            self.has("solution_gor" if oil else "vaporized_oil_gas_ratio")
            and self.has("bubble_point_pressure" if oil else "dew_point_pressure")
            and self.has("formation_volume_factor")
            and self._stock_tank_oil_density is not None
            and self._stock_tank_gas_density is not None
        )

    def live_density(
        self,
        pressure: npt.NDArray[np.floating],
        temperature: npt.NDArray[np.floating],
        held: npt.NDArray[np.floating] | None,
        saturation_pressure: npt.NDArray[np.floating],
        saturated: npt.NDArray[np.bool_],
        *,
        derivative: Boolean = False,
    ) -> npt.NDArray[np.floating]:
        """
        Gets the density of a live oil or wet gas, or its `∂ρ/∂P`, from each cell's own `Rs` or
        `Rv` and formation volume factor, in one pass over all the cells: `ρo = (ρo,SC + Rs·ρg,SC / f) / Bo`
        and `ρg = (ρg,SC + Rv·ρo,SC · f) / Bg`. A saturated cell reads its ratio off the
        saturation curve, an undersaturated one holds its own.

        The inputs are arrays of one shape, and `can_rebuild_density` must hold.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param held: The cells' own `Rs` or `Rv`, or `None` to hold the curve's value at the
            saturation pressure (an oil with no `Rs` of its own).
        :param saturation_pressure: The bubble-point or dew-point pressure.
        :param saturated: Whether each cell is on the saturation curve.
        :param derivative: Return the slope along the curve, or at fixed ratio when
            undersaturated, instead.
        :returns: The density or its slope.
        """
        oil = self._phase == FluidPhase.OIL
        factor = self._stb_to_volume
        own = self._stock_tank_oil_density if oil else self._stock_tank_gas_density
        other = self._stock_tank_gas_density if oil else self._stock_tank_oil_density
        assert own is not None and other is not None
        ratio_name = "solution_gor" if oil else "vaporized_oil_gas_ratio"
        arguments: dict[str, typing.Any] = (
            {"solution_gor": held, "bubble_point_pressure": saturation_pressure}
            if oil
            else {"vaporized_oil_ratio": held}
        )
        volume_factor = np.asarray(
            self.formation_volume_factor(pressure, temperature, saturated=saturated, **arguments)
        )
        if held is None:
            ratio = np.asarray(
                self.query(
                    ratio_name, np.where(saturated, pressure, saturation_pressure), temperature
                )
            )
        else:
            ratio = np.where(saturated, self.query(ratio_name, pressure, temperature), held)  # type: ignore[arg-type]

        other_per_volume = other / factor if oil else other * factor
        # Multiplied before the conversion, as `curve_density` and the undersaturated branch are
        density = (
            (own + ratio * other / factor) if oil else (own + ratio * other * factor)
        ) / volume_factor
        if not derivative:
            return density

        volume_factor_slope = np.asarray(
            self.db_dp(pressure, temperature, saturated=saturated, **arguments)
        )
        ratio_slope = np.where(
            saturated,
            self.query(ratio_name, pressure, temperature, derivative=True),  # type: ignore[arg-type]
            0.0,
        )
        return (other_per_volume * ratio_slope - density * volume_factor_slope) / volume_factor

    def curve_density(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Gets the density of a live phase on its saturation curve, rebuilt from the `Rs` (oil) or
        `Rv` (gas) and the formation volume factor read at the same point: `ρo = (ρo,SC + Rs·ρg,SC / f) / Bo`,
        `ρg = (ρg,SC + Rv·ρo,SC · f) / Bg`. Or its total slope along the curve,
        `(∂R/∂P · ρ_other,SC · (1/f or f) - ρ · ∂B/∂P) / B`.

        Reading the density table instead interpolates `ρ` linearly between knots while `1/B` is
        interpolated, so the two are only consistent at the knots, by up to a few tenths of a
        percent between them.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param derivative: Return the total slope along the saturation curve instead.
        :returns: The density, or `None` if the table is not a live oil or gas with its
            saturation pressure, `Rs` or `Rv` curve and stock-tank densities, in which case the
            density table is what to read.
        """
        oil = self._phase == FluidPhase.OIL
        ratio_name = "solution_gor" if oil else "vaporized_oil_gas_ratio"
        saturation_pressure_name = "bubble_point_pressure" if oil else "dew_point_pressure"
        stock_tank_oil_density = self._stock_tank_oil_density
        stock_tank_gas_density = self._stock_tank_gas_density
        if (
            not (
                self.has(ratio_name)
                and self.has(saturation_pressure_name)
                and self.has("formation_volume_factor")
            )
            or stock_tank_oil_density is None
            or stock_tank_gas_density is None
        ):
            return None

        ratio = np.asarray(self.query(ratio_name, pressure, temperature))
        volume_factor = np.asarray(self.query("formation_volume_factor", pressure, temperature))
        if oil:
            other_per_volume = stock_tank_gas_density / self._stb_to_volume
            density = (
                stock_tank_oil_density + ratio * stock_tank_gas_density / self._stb_to_volume
            ) / volume_factor
        else:
            other_per_volume = stock_tank_oil_density * self._stb_to_volume
            density = (
                stock_tank_gas_density + ratio * stock_tank_oil_density * self._stb_to_volume
            ) / volume_factor

        if derivative:
            ratio_slope = np.asarray(
                self.query(ratio_name, pressure, temperature, derivative=True)
            )
            volume_factor_slope = np.asarray(
                self.query("formation_volume_factor", pressure, temperature, derivative=True)
            )
            density = (other_per_volume * ratio_slope - density * volume_factor_slope) / (
                volume_factor
            )
        dtype = self.dtype
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(density.item())  # type: ignore[attr-defined]
            if density.ndim == 0
            else density.astype(dtype, copy=False),
        )

    def saturated_density(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Gets the density (or slope) of a phase on its saturation curve: `curve_density` where the
        phase has one, the density table otherwise.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param derivative: Return the slope along the curve instead.
        """
        rebuilt = self.curve_density(pressure, temperature, derivative=derivative)
        if rebuilt is not None:
            return rebuilt
        return self.query("density", pressure, temperature, derivative=derivative)

    def wet_gas_density(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension],
        *,
        derivative: bool = False,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns the density (or `∂ρ/∂P` at fixed Rv) of wet gas with its own Rv.

        Saturated gas reads the dew-curve density table. Undersaturated gas is recomputed from
        its own Rv, `ρg = (ρg,SC + Rv·ρo,SC · f) / Bg(P, T, Rv)` with `f` from
        `get_stb_to_volume_factor`, whose pressure derivative at fixed Rv is `-ρg·(∂Bg/∂P)/Bg`.
        """
        dew_point_pressure = self.get_gas_saturation_pressure(
            pressure, temperature, vaporized_oil_ratio, saturated
        )
        stock_tank_gas_density = self._stock_tank_gas_density
        stock_tank_oil_density = self._stock_tank_oil_density
        if (
            dew_point_pressure is None
            or stock_tank_gas_density is None
            or stock_tank_oil_density is None
        ):
            return self.query("density", pressure, temperature, derivative=derivative)

        dtype = self.dtype
        pressure_array, temperature_array, state_array, dew_point_array = broadcast_query_arrays(
            pressure=np.atleast_1d(pressure),
            temperature=np.atleast_1d(temperature),
            state=np.atleast_1d(vaporized_oil_ratio),
            dew_point=np.atleast_1d(dew_point_pressure),
        )
        if self.can_rebuild_density() and self.has("undersaturated_formation_volume_factor"):
            return self.finish_result(
                self.live_density(
                    pressure_array,
                    temperature_array,
                    state_array,
                    dew_point_array,
                    select_saturated_states(
                        pressure=pressure_array,  # type: ignore[arg-type]
                        saturation_pressure=dew_point_array,  # type: ignore[arg-type]
                        saturated=saturated,
                    ),
                    derivative=derivative,
                )
            )

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=dew_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.saturated_density(  # type: ignore[index]
                pressure_array[saturated],
                temperature_array[saturated],
                derivative=derivative,
            )
        if np.any(undersaturated):
            p_undersaturated = pressure_array[undersaturated]
            t_undersaturated = temperature_array[undersaturated]
            rv_undersaturated = state_array[undersaturated]
            gas_fvf = np.asarray(
                self.squery(
                    "undersaturated_formation_volume_factor",
                    p_undersaturated,
                    t_undersaturated,
                    rv_undersaturated,
                )
            )
            density = (
                stock_tank_gas_density
                + rv_undersaturated * stock_tank_oil_density * self._stb_to_volume
            ) / gas_fvf
            if derivative:
                dgas_fvf_dp = np.asarray(
                    self.squery(
                        "undersaturated_formation_volume_factor",
                        p_undersaturated,
                        t_undersaturated,
                        rv_undersaturated,
                        derivative=True,
                    )
                )
                result[undersaturated] = -density * dgas_fvf_dp / gas_fvf  # type: ignore[index]
            else:
                result[undersaturated] = density  # type: ignore[index]

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    def dissolved_gas_volume(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Gets the volume that dissolved gas adds to the water, per unit standard volume of the gas.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param derivative: Return `∂/∂P` when `True`.
        :returns: The volume, which has no unit, or `None` if the table has no
            `dissolved_gas_volume_table`.
        """
        if not self.has("dissolved_gas_volume"):
            return None
        return self.query("dissolved_gas_volume", pressure, temperature, derivative=derivative)

    def add_dissolved_gas_volume(
        self,
        gas_free: TableResult[NDimension] | None,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        dissolved_gas_ratio: TableQuery[NDimension] | None,
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Adds the volume of the dissolved gas to a gas-free water formation volume factor.

        The result is `Bw_gf + Rsw · DV / f`, or its pressure derivative `∂Bw_gf/∂P + Rsw · ∂DV/∂P / f`
        when `derivative` is set.

        :param gas_free: The gas-free formation volume factor, or its derivative.
        :param pressure: Pressure.
        :param temperature: Temperature.
        :param dissolved_gas_ratio: `Rsw` of the water. The water is gas-free when `None`.
        :param derivative: Whether `gas_free` is the pressure derivative.
        :returns: The formation volume factor of the water with the dissolved gas, or `gas_free`
            if there is no dissolved gas or no `dissolved_gas_volume_table`.
        """
        if gas_free is None or dissolved_gas_ratio is None:
            return gas_free

        volume = self.dissolved_gas_volume(pressure, temperature, derivative=derivative)
        if volume is None:
            return gas_free

        result = np.asarray(gas_free) + np.asarray(dissolved_gas_ratio) * np.asarray(volume) / (
            self._stb_to_volume
        )
        dtype = self.dtype
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.ndim == 0
            else result.astype(dtype, copy=False),
        )

    def dissolved_gas_water_density(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None,
        dissolved_gas_ratio: TableQuery[NDimension] | None,
        *,
        derivative: bool = False,
    ) -> TableResult[NDimension] | None:
        """
        Gets the density of water holding dissolved gas, `ρw = (ρw,SC + Rsw·ρg,SC / f) / Bw`, or its
        pressure derivative `-ρw · (∂Bw/∂P) / Bw`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl).
        :param dissolved_gas_ratio: `Rsw` of the water.
        :param derivative: Return `∂ρ/∂P` when `True`.
        :returns: The density, or `None` when it cannot be worked out: there is no dissolved gas,
            no `dissolved_gas_volume_table`, or the stock-tank densities were not supplied at
            construction (`pvt=`).
        """
        if (
            dissolved_gas_ratio is None
            or not self.has("dissolved_gas_volume")
            or self._stock_tank_water_density is None
            or self._stock_tank_gas_density is None
        ):
            return None

        fvf = self.formation_volume_factor(
            pressure, temperature, salinity, dissolved_gas_ratio=dissolved_gas_ratio
        )
        if fvf is None:
            return None

        density = (
            self._stock_tank_water_density
            + np.asarray(dissolved_gas_ratio) * self._stock_tank_gas_density / self._stb_to_volume
        ) / np.asarray(fvf)
        if derivative:
            fvf_dp = self.db_dp(
                pressure, temperature, salinity, dissolved_gas_ratio=dissolved_gas_ratio
            )
            density = -density * np.asarray(fvf_dp) / np.asarray(fvf)

        dtype = self.dtype
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(density.item())  # type: ignore[attr-defined]
            if density.ndim == 0
            else density.astype(dtype, copy=False),
        )

    def db_drsw(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂Bw/∂Rsw`, the volume each unit of dissolved gas adds to a unit of water.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :returns: `DV / f`, or `None` if this is not a water table with a
            `dissolved_gas_volume_table`.
        """
        if self._phase != FluidPhase.WATER:
            return None
        volume = self.dissolved_gas_volume(pressure, temperature)
        if volume is None:
            return None
        return typing.cast("TableResult[NDimension]", volume / self._stb_to_volume)

    def dρ_drsw(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None,
        dissolved_gas_ratio: TableQuery[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂ρw/∂Rsw` for water holding dissolved gas, at constant pressure.

        With `ρw = N / Bw`, `N = ρw,SC + Rsw·ρg,SC / f` and `∂Bw/∂Rsw = DV / f`, it is
        `(ρg,SC / f · Bw - N · DV / f) / Bw²`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl).
        :param dissolved_gas_ratio: `Rsw` of the water.
        :returns: `∂ρw/∂Rsw`, or `None` when the density cannot be worked out. See
            `dissolved_gas_water_density`.
        """
        fvf_drsw = self.db_drsw(pressure, temperature)
        fvf = self.formation_volume_factor(
            pressure, temperature, salinity, dissolved_gas_ratio=dissolved_gas_ratio
        )
        if (
            fvf_drsw is None
            or fvf is None
            or self._stock_tank_water_density is None
            or self._stock_tank_gas_density is None
        ):
            return None
        fvf_array = np.asarray(fvf)
        mass_numerator = (
            self._stock_tank_water_density
            + np.asarray(dissolved_gas_ratio) * self._stock_tank_gas_density / self._stb_to_volume
        )
        result = (
            self._stock_tank_gas_density / self._stb_to_volume * fvf_array
            - mass_numerator * np.asarray(fvf_drsw)
        ) / fvf_array**2
        dtype = self.dtype
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.ndim == 0
            else result.astype(dtype, copy=False),
        )

    def formation_volume_factor(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        dissolved_gas_ratio: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets formation volume factor `B`.

        Units depend on `unit_system` and phase:
        - Oil/water: bbl/STB (FIELD), m³/Sm³ (METRIC/SI), cc/scc (LAB)
        - Gas: ft³/SCF (FIELD), m³/Sm³ (METRIC/SI), cc/scc (LAB)

        **Oil phase** - saturated / undersaturated switching on the bubble point:

        - Saturated (`P ≤ Pb`): interpolated directly from the 2-D (bubble-curve) table.
        - Undersaturated (`P > Pb`) with per-Rs branch tables (`PVTO` / `PVCO` decks): the 3-D
          `undersaturated_formation_volume_factor` table at the oil's own Rs, which blends the two
          bounding Rs branches linearly in Rs, each read as far above its own bubble point as the
          oil is above its own.
        - Undersaturated without branch tables (correlation-built data): the McCain exponential
          correction `Bo = Bob · exp(-c̄ · (P - Pb))`, `c̄` the mean of the compressibility table at
          `Pb` and `P`. Falls back to `Bob` if unavailable.

        **Wet gas** - saturated / undersaturated switching on the dew point: the 2-D table
        (the dew curve) for saturated gas, the 3-D table at the gas's own Rv otherwise.

        **Dry gas and water** - direct table interpolation; no saturation switching.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param solution_gor: Solution GOR. Oil, for 2-D `Pb(Rs, T)` table only.
        :param bubble_point_pressure: Pre-computed `Pb`. Oil only; skips the internal `Pb`
            lookup when supplied.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Gas at or below its dew point
            reads the saturated (dew-curve) table; gas above it is undersaturated and is looked
            up at its own Rv. When omitted, gas is treated as saturated.
        :param dissolved_gas_ratio: `Rsw` of the water, the gas dissolved in it. Water phase only.
            The water swells by the volume the dissolved gas takes up, if the table has the
            `dissolved_gas_volume_table`. When omitted, the water is gas-free.
        :returns: FVF or `None` if the table is not present.
        """
        if self._phase == FluidPhase.WATER:
            gas_free = self.squery(
                "formation_volume_factor",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
            )
            return self.add_dissolved_gas_volume(
                gas_free, pressure, temperature, dissolved_gas_ratio
            )
        if self._phase == FluidPhase.GAS:
            if vaporized_oil_ratio is not None and self.has(
                "undersaturated_formation_volume_factor"
            ):
                return self.saturation_split_query(
                    "formation_volume_factor",
                    pressure,
                    temperature,
                    vaporized_oil_ratio,
                    self.get_gas_saturation_pressure(
                        pressure, temperature, vaporized_oil_ratio, saturated
                    ),
                    saturated=saturated,
                )
            return self.query("formation_volume_factor", pressure, temperature)

        if not self.has("formation_volume_factor"):
            return None

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        if bubble_point_array is None:
            return self.query("formation_volume_factor", pressure, temperature)

        if self.has("undersaturated_formation_volume_factor"):
            solution_gor_state = self.solution_gor_at_bubble_point(
                temperature, bubble_point_array, solution_gor
            )
            if solution_gor_state is not None:
                return self.saturation_split_query(
                    "formation_volume_factor",
                    pressure,
                    temperature,
                    solution_gor_state,
                    bubble_point_array,  # type: ignore[arg-type]
                    saturated=saturated,
                )

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        if "compressibility" in self._interpolatants:
            # One read of the curve, at the cell's own pressure while saturated and at the
            # bubble point above it, then the compressibility correction of the undersaturated
            saturated = select_saturated_states(  # type: ignore[assignment]
                pressure=pressure_array,  # type: ignore[arg-type]
                saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                saturated=saturated,
            )
            result = np.atleast_1d(  # type: ignore[call-arg]
                self.query(  # type: ignore[arg-type]
                    "formation_volume_factor",
                    np.where(saturated, pressure_array, bubble_point_array),  # type: ignore[arg-type]
                    temperature_array,
                )
            ).astype(dtype, copy=False)
            undersaturated = ~saturated  # type: ignore[assignment]
            if np.any(undersaturated):
                p_undersaturated = pressure_array[undersaturated]
                t_undersaturated = temperature_array[undersaturated]
                pb_undersaturated = bubble_point_array[undersaturated]
                average_compressibility = 0.5 * (
                    np.asarray(self.query("compressibility", pb_undersaturated, t_undersaturated))
                    + np.asarray(self.query("compressibility", p_undersaturated, t_undersaturated))
                )
                result[undersaturated] = result[undersaturated] * np.exp(
                    -average_compressibility * (p_undersaturated - pb_undersaturated)
                )
            return self.finish_result(result)

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.query(  # type: ignore[index]
                "formation_volume_factor",
                pressure_array[saturated],
                temperature_array[saturated],
            )
        if np.any(undersaturated):
            fvf_at_bubble_point = self.query(
                "formation_volume_factor",
                bubble_point_array[undersaturated],
                temperature_array[undersaturated],
            )
            if "compressibility" in self._interpolatants:
                compressibility_at_bubble_point = self.query(
                    "compressibility",
                    bubble_point_array[undersaturated],
                    temperature_array[undersaturated],
                )
                compressibility_at_pressure = self.query(
                    "compressibility",
                    pressure_array[undersaturated],
                    temperature_array[undersaturated],
                )
                avg_compressibility_array = 0.5 * (
                    np.asarray(compressibility_at_bubble_point)
                    + np.asarray(compressibility_at_pressure)
                )
                result[undersaturated] = np.asarray(fvf_at_bubble_point) * np.exp(
                    -avg_compressibility_array
                    * (pressure_array[undersaturated] - bubble_point_array[undersaturated])
                )
            else:
                result[undersaturated] = np.asarray(fvf_at_bubble_point)

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    fvf = B = b = formation_volume_factor

    def db_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        dissolved_gas_ratio: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂B/∂P`. Units depend on `unit_system`.

        **For oil/water**: (psi⁻¹ · bbl/STB) in FIELD, (bar⁻¹ · m³/Sm³) in METRIC, (Pa⁻¹ · m³/Sm³) in SI,
        (atm⁻¹ · cc/scc) in LAB

        **For gas**: (psi⁻¹ · ft³/SCF) in FIELD, (bar⁻¹ · m³/Sm³) in METRIC, (Pa⁻¹ · m³/Sm³) in SI,
        (atm⁻¹ · cc/scc) in LAB

        **Oil phase** - saturated/undersaturated switching, matching
        `formation_volume_factor`'s own regime split exactly (previously this
        always returned the raw saturated-curve derivative regardless of
        regime, which is wrong above the bubble point):

        - Saturated (`P <= bubble_point_array`): the raw table interpolant's
          own derivative - correct, since interpolation is valid in this
          regime.
        - Undersaturated (`P > bubble_point_array`): analytically
          differentiated from the *exact* McCain correction formula
          `formation_volume_factor` itself evaluates
          (`Bo = Bob * exp(-cbar(P) * (P - Pb))`,
          `cbar(P) = 0.5*(c(Pb) + c(P))`), including `cbar`'s own
          P-dependence via the compressibility table's own derivative - not
          a finite-difference or other approximation. Validated against
          finite-difference differentiation of the value formula directly
          (~1e-9 relative error on a representative case) before writing
          this.

        With per-Rs branch tables (`PVTO` / `PVCO` decks) the undersaturated derivative is that of
        the 3-D branch table at the oil's own Rs, i.e. `∂B/∂P` along its branch; the McCain
        description above then only applies to correlation-built data.

        **Wet gas** - matches `formation_volume_factor`'s split: the slope along the dew curve
        for saturated gas, `∂B/∂P` at fixed Rv for undersaturated gas.

        **Dry gas and water** - unchanged, direct table derivative; no switching.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param solution_gor: Solution GOR. Oil, for 2-D `Pb(Rs, T)` table only.
        :param bubble_point_pressure: Pre-computed `Pb`. Oil only.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Gas at or below its dew point
            reads the saturated (dew-curve) table; gas above it is undersaturated and is looked
            up at its own Rv. When omitted, gas is treated as saturated.
        :param dissolved_gas_ratio: `Rsw` of the water. Water phase only. See
            `formation_volume_factor`.
        :returns: `∂B/∂P` or `None` if table is absent.
        """
        if self._phase == FluidPhase.WATER:
            gas_free = self.squery(
                "formation_volume_factor",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
                derivative=True,
            )
            return self.add_dissolved_gas_volume(
                gas_free, pressure, temperature, dissolved_gas_ratio, derivative=True
            )

        if self._phase == FluidPhase.GAS:
            if vaporized_oil_ratio is not None and self.has(
                "undersaturated_formation_volume_factor"
            ):
                return self.saturation_split_query(
                    "formation_volume_factor",
                    pressure,
                    temperature,
                    state=vaporized_oil_ratio,
                    saturation_pressure=self.get_gas_saturation_pressure(
                        pressure, temperature, vaporized_oil_ratio, saturated
                    ),
                    derivative=True,
                    saturated=saturated,
                )
            return self.query("formation_volume_factor", pressure, temperature, derivative=True)

        # Mirror `formation_volume_factor`'s own saturated/undersaturated
        # split rather than using the raw (saturated-only) derivative.
        if not self.has("formation_volume_factor"):
            return None

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        if bubble_point_array is None:
            return self.query("formation_volume_factor", pressure, temperature, derivative=True)

        if self.has("undersaturated_formation_volume_factor"):
            solution_gor_state = self.solution_gor_at_bubble_point(
                temperature, bubble_point_array, solution_gor
            )
            if solution_gor_state is not None:
                return self.saturation_split_query(
                    "formation_volume_factor",
                    pressure,
                    temperature,
                    state=solution_gor_state,
                    saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                    derivative=True,
                    saturated=saturated,
                )

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        if "compressibility" in self._interpolatants:
            saturated = select_saturated_states(  # type: ignore[assignment]
                pressure=pressure_array,  # type: ignore[arg-type]
                saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                saturated=saturated,
            )
            result = np.atleast_1d(  # type: ignore[call-arg]
                self.query(  # type: ignore[arg-type]
                    "formation_volume_factor", pressure_array, temperature_array, derivative=True
                )
            ).astype(dtype, copy=False)
            undersaturated = ~saturated  # type: ignore[assignment]
            if np.any(undersaturated):
                p_undersaturated = pressure_array[undersaturated]
                t_undersaturated = temperature_array[undersaturated]
                pb_undersaturated = bubble_point_array[undersaturated]
                c_at_bubble_point = np.asarray(
                    self.query("compressibility", pb_undersaturated, t_undersaturated)
                )
                c_at_pressure = np.asarray(
                    self.query("compressibility", p_undersaturated, t_undersaturated)
                )
                average_compressibility = 0.5 * (c_at_bubble_point + c_at_pressure)
                # `Bo` at the cell's pressure, from the value at the bubble point already read
                bo_at_pressure = (
                    np.asarray(
                        self.query("formation_volume_factor", pb_undersaturated, t_undersaturated)
                    )
                    * np.exp(-average_compressibility * (p_undersaturated - pb_undersaturated))
                ).astype(dtype, copy=False)
                dc_dp_at_pressure = self.query(
                    "compressibility", p_undersaturated, t_undersaturated, derivative=True
                )
                dc_dp_at_pressure = (
                    np.zeros_like(p_undersaturated)
                    if dc_dp_at_pressure is None
                    else np.asarray(dc_dp_at_pressure)
                )
                result[undersaturated] = bo_at_pressure * (
                    -0.5 * dc_dp_at_pressure * (p_undersaturated - pb_undersaturated)
                    - average_compressibility
                )
            return self.finish_result(result)

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.query(  # type: ignore[index]
                "formation_volume_factor",
                pressure_array[saturated],
                temperature_array[saturated],
                derivative=True,
            )

        if np.any(undersaturated) and "compressibility" in self._interpolatants:
            p_undersaturated = pressure_array[undersaturated]
            t_undersaturated = temperature_array[undersaturated]
            pb_undersaturated = bubble_point_array[undersaturated]

            bo_at_pressure = np.asarray(
                self.formation_volume_factor(
                    p_undersaturated,
                    t_undersaturated,
                    bubble_point_pressure=pb_undersaturated,
                    saturated=np.zeros(p_undersaturated.shape, dtype=np.bool_),
                )
            )
            c_at_bubble_point = np.asarray(
                self.query("compressibility", pb_undersaturated, t_undersaturated)
            )
            c_at_pressure = np.asarray(
                self.query("compressibility", p_undersaturated, t_undersaturated)
            )
            dc_dp_at_pressure = self.query(
                "compressibility",
                p_undersaturated,
                t_undersaturated,
                derivative=True,
            )
            dc_dp_at_pressure = (
                np.zeros_like(p_undersaturated)
                if dc_dp_at_pressure is None
                else np.asarray(dc_dp_at_pressure)
            )
            average_compressibility = 0.5 * (c_at_bubble_point + c_at_pressure)
            result[undersaturated] = bo_at_pressure * (
                -0.5 * dc_dp_at_pressure * (p_undersaturated - pb_undersaturated)
                - average_compressibility
            )
        elif np.any(undersaturated):
            # No compressibility table so `formation_volume_factor` falls back
            # to a flat Bob in this regime, so its derivative is zero here.
            result[undersaturated] = 0.0

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    def viscosity(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets fluid viscosity `μ`. Units depend on `unit_system` (cP in FIELD/METRIC/LAB, Pa·s in SI).

        **Oil phase** - saturated / undersaturated switching on the bubble point. With per-Rs
        branch tables (`PVTO` / `PVCO` decks) undersaturated oil reads the 3-D
        `undersaturated_viscosity` table at its own Rs (a linear blend of the two bounding Rs
        branches, each read as far above its own bubble point as the oil is above its own).
        Without them (correlation-built data) the Vazquez-Beggs undersaturated correction applies
        above the bubble point
        (`μo = μob · (P / Pb)^m`; the exponent's psia correlation is evaluated on the
        pressure converted to psi, whatever the table's unit system).

        **Wet gas** - saturated / undersaturated switching on the dew point: the 2-D table
        (the dew curve) for saturated gas, the 3-D table at the gas's own Rv otherwise.

        **Dry gas and water** - direct table interpolation.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param solution_gor: Solution GOR. Oil, 2-D `Pb(Rs, T)` table only.
        :param bubble_point_pressure: Pre-computed `Pb`. Oil only.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Gas at or below its dew point
            reads the saturated (dew-curve) table; gas above it is undersaturated and is looked
            up at its own Rv. When omitted, gas is treated as saturated.
        :returns: Viscosity in cP, or `None` if table is absent.
        """
        if self._phase == FluidPhase.WATER:
            return self.squery(
                "viscosity",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
            )
        if self._phase == FluidPhase.GAS:
            if vaporized_oil_ratio is not None and self.has("undersaturated_viscosity"):
                return self.saturation_split_query(
                    "viscosity",
                    pressure,
                    temperature,
                    state=vaporized_oil_ratio,
                    saturation_pressure=self.get_gas_saturation_pressure(
                        pressure, temperature, vaporized_oil_ratio, saturated
                    ),
                    saturated=saturated,
                )
            return self.query("viscosity", pressure, temperature)

        if not self.has("viscosity"):
            return None

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        if bubble_point_array is None:
            return self.query("viscosity", pressure, temperature)

        if self.has("undersaturated_viscosity"):
            solution_gor_state = self.solution_gor_at_bubble_point(
                temperature, bubble_point_array, solution_gor
            )
            if solution_gor_state is not None:
                return self.saturation_split_query(
                    "viscosity",
                    pressure,
                    temperature,
                    state=solution_gor_state,
                    saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                    saturated=saturated,
                )

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.query(
                "viscosity", pressure_array[saturated], temperature_array[saturated]
            )  # type: ignore[index]

        if np.any(undersaturated):
            mu_ob = np.asarray(
                self.query(
                    "viscosity",
                    bubble_point_array[undersaturated],
                    temperature_array[undersaturated],
                )
            )
            p_undersaturated = pressure_array[undersaturated]
            pb_undersaturated = bubble_point_array[undersaturated]
            # The Vazquez-Beggs exponent is fitted in psia, whatever the table's unit system
            p_psi = p_undersaturated * self._pressure_to_psi
            X = 2.6 * (p_psi**1.187) * np.exp(-11.513 - 8.98e-5 * p_psi)
            X = np.clip(X, 0.0, 5.0, dtype=dtype)
            ratio = np.clip(p_undersaturated / pb_undersaturated, 1.0, None, dtype=dtype)
            result[undersaturated] = np.clip(mu_ob * (ratio**X), mu_ob, mu_ob * 100.0, dtype=dtype)

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    μ = mu = viscosity

    def dμ_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂μ/∂P` (viscosity-unit / pressure-unit, unit_system-dependent - cP/psi in FIELD).

        **Oil phase** - saturated/undersaturated switching, matching
        `viscosity`'s own regime split (previously this always returned the
        raw saturated-curve derivative regardless of regime, which is wrong
        above the bubble point):

        - Saturated: the raw table interpolant's own derivative.
        - Undersaturated: analytically differentiated from the Vazquez-Beggs
          correction `viscosity` evaluates there, `μ = μob · (P / Pb)^X(P)`,
          including the pressure dependence of the exponent `X`. The slope is zero
          wherever `viscosity` itself clips (exponent at its bounds, or the final
          `100 · μob` ceiling). Evaluated in float64: differencing float32
          viscosities loses most of its digits at any reasonable step.

        With per-Rs branch tables (`PVTO` / `PVCO` decks) the undersaturated derivative is that of
        the 3-D branch table at the oil's own Rs; the Vazquez-Beggs description above then only
        applies to correlation-built data.

        **Wet gas** - matches `viscosity`'s split: the slope along the dew curve for saturated
        gas, `∂μ/∂P` at fixed Rv for undersaturated gas.

        **Dry gas and water** - unchanged, direct table derivative; no switching.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param solution_gor: Solution GOR. Oil, for 2-D `Pb(Rs, T)` table only.
        :param bubble_point_pressure: Pre-computed `Pb`. Oil only.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Gas at or below its dew point
            reads the saturated (dew-curve) table; gas above it is undersaturated and is looked
            up at its own Rv. When omitted, gas is treated as saturated.
        :returns: `∂μ/∂P` or `None`.
        """
        if self._phase == FluidPhase.WATER:
            return self.squery(
                "viscosity",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
                derivative=True,
            )
        if self._phase == FluidPhase.GAS:
            if vaporized_oil_ratio is not None and self.has("undersaturated_viscosity"):
                return self.saturation_split_query(
                    "viscosity",
                    pressure,
                    temperature,
                    state=vaporized_oil_ratio,
                    saturation_pressure=self.get_gas_saturation_pressure(
                        pressure, temperature, vaporized_oil_ratio, saturated
                    ),
                    derivative=True,
                    saturated=saturated,
                )
            return self.query("viscosity", pressure, temperature, derivative=True)

        # Mirror viscosity's own saturated/undersaturated split rather
        # than using the raw (saturated-only) derivative.
        if not self.has("viscosity"):
            return None

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        if bubble_point_array is None:
            return self.query("viscosity", pressure, temperature, derivative=True)

        if self.has("undersaturated_viscosity"):
            solution_gor_state = self.solution_gor_at_bubble_point(
                temperature, bubble_point_array, solution_gor
            )
            if solution_gor_state is not None:
                return self.saturation_split_query(
                    "viscosity",
                    pressure,
                    temperature,
                    state=solution_gor_state,
                    saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                    derivative=True,
                    saturated=saturated,
                )

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.query(  # type: ignore[index]
                "viscosity",
                pressure_array[saturated],
                temperature_array[saturated],
                derivative=True,
            )

        if np.any(undersaturated):
            p_undersaturated = pressure_array[undersaturated].astype(np.float64)
            t_undersaturated = temperature_array[undersaturated]
            pb_undersaturated = bubble_point_array[undersaturated].astype(np.float64)
            viscosity_at_bubble_point = np.asarray(
                self.query("viscosity", pb_undersaturated, t_undersaturated), dtype=np.float64
            )
            # d(μ)/dP of `μ = μ_ob * (P / Pb)**X(P)` with the same clipping as `viscosity`
            p_psi = p_undersaturated * self._pressure_to_psi
            x_raw = 2.6 * (p_psi**1.187) * np.exp(-11.513 - 8.98e-5 * p_psi)
            x_clipped = np.clip(x_raw, 0.0, 5.0)
            dx_dp = np.where(
                (x_raw > 0.0) & (x_raw < 5.0),
                x_raw * (1.187 / p_undersaturated - 8.98e-5 * self._pressure_to_psi),
                0.0,
            )
            ratio = np.maximum(p_undersaturated / pb_undersaturated, 1.0)
            unclipped_viscosity = viscosity_at_bubble_point * ratio**x_clipped
            dμ_dp = unclipped_viscosity * (x_clipped / p_undersaturated + np.log(ratio) * dx_dp)
            # Below the bubble point `viscosity` holds the value flat (the ratio is clipped at 1),
            # so the slope is zero there too. That only happens when the regime is imposed on a
            # cell whose `Rs` has grown past the curve.
            result[undersaturated] = np.where(
                (unclipped_viscosity < viscosity_at_bubble_point * 100.0)
                & (p_undersaturated > pb_undersaturated),
                dμ_dp,
                0.0,
            )

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    dmu_dp = dμ_dp

    def density(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        dissolved_gas_ratio: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets fluid density `ρ`. Units depend on `unit_system` (lbm/ft³ in FIELD, kg/m³ in METRIC/SI, g/cm³ in LAB).

        Returned from the pre-built density table which was constructed using
        the standard formula at `PVTTable` initialisation time:

        - Oil:   `ρo = (ρo,SC + Rs·ρg,SC) / Bo`
        - Gas:   `ρg = (ρg,SC + Rv·ρo,SC) / Bg`  [wet gas]
                 `ρg = ρg,SC / Bg`                 [dry gas]
        - Water: `ρw = ρw,SC / Bw`, or `ρw = (ρw,SC + Rsw·ρg,SC) / Bw` for water holding dissolved
                 gas, whose `Bw` includes the volume the gas takes up

        **Oil phase - saturated/undersaturated switching**: the pre-built
        table's pressure axis is the bubble curve, so it's only exactly
        correct where `pressure` equals the cell's own bubble point.
        Above it (`pressure > bubble_point_array`), `Rs` no longer changes
        with pressure - the raw table would return `ρo` for whatever *other*
        state has its bubble point at this `pressure`, not this cell's own
        density. This branches the same way `formation_volume_factor`
        does, using its own already-correct `Bo` for the undersaturated
        recomputation, when the stock-tank densities needed for that
        recomputation were supplied at construction (`pvt=`); falls back to
        the raw table (potentially wrong above the bubble point) otherwise.

        :param pressure: Pressure. Units depend on `unit_system`.
        :param temperature: Temperature. Units depend on `unit_system`.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param solution_gor: Solution GOR. Oil, for 2-D `bubble_point_array`
            table only - also enables the undersaturated correction.
        :param bubble_point_pressure: Pre-computed `Pb`. Oil only; skips the internal `Pb`
            lookup when supplied.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Saturated gas reads the dew-curve
            density table; undersaturated gas is recomputed from its own Rv with
            `ρg = (ρg,SC + Rv·ρo,SC · f) / Bg(P, T, Rv)` when the stock-tank densities were
            supplied at construction (`pvt=`), and falls back to the dew-curve table otherwise.
        :param dissolved_gas_ratio: `Rsw` of the water, the gas dissolved in it. Water phase only.
            Counts only when the table has the `dissolved_gas_volume_table` and the stock-tank
            densities were supplied at construction (`pvt=`). Otherwise the density is the
            gas-free one.
        :returns: Density, or `None` if table not present.
        """
        if self._phase == FluidPhase.WATER:
            gas_free = self.squery(
                "density",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
            )
            laden = self.dissolved_gas_water_density(
                pressure, temperature, salinity, dissolved_gas_ratio
            )
            return gas_free if laden is None else laden

        if self._phase == FluidPhase.GAS:
            if vaporized_oil_ratio is not None and self.has(
                "undersaturated_formation_volume_factor"
            ):
                return self.wet_gas_density(
                    pressure, temperature, vaporized_oil_ratio, saturated=saturated
                )
            return self.saturated_density(pressure, temperature)

        # Mirror `formation_volume_factor`'s own saturated/undersaturated
        # split, recomputing live above the bubble point when possible.
        if not self.has("density"):
            return None
        if self._stock_tank_oil_density is None or self._stock_tank_gas_density is None:
            return self.query("density", pressure, temperature)

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        if bubble_point_array is None:
            return self.query("density", pressure, temperature)

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        if self.can_rebuild_density():
            return self.finish_result(
                self.live_density(
                    pressure_array,
                    temperature_array,
                    None
                    if solution_gor is None
                    else np.broadcast_to(np.atleast_1d(solution_gor), pressure_array.shape),
                    bubble_point_array,
                    select_saturated_states(
                        pressure=pressure_array,  # type: ignore[arg-type]
                        saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                        saturated=saturated,
                    ),
                )
            )

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[operator]
            result[saturated] = self.saturated_density(  # type: ignore[index]
                pressure_array[saturated], temperature_array[saturated]
            )
        if np.any(undersaturated):
            p_undersaturated = pressure_array[undersaturated]
            t_undersaturated = temperature_array[undersaturated]
            pb_undersaturated = bubble_point_array[undersaturated]
            # Rs is frozen at its bubble-point value above Pb. Use the cell's own
            # `solution_gor` when given (2-D Pb tables); otherwise read Rs at Pb off the
            # Rs table (1-D Pb tables, or callers that only pass `bubble_point_pressure`).
            if solution_gor is not None:
                solution_gor_undersaturated = np.broadcast_to(
                    np.atleast_1d(solution_gor), pressure_array.shape
                )[undersaturated]
            else:
                solution_gor_undersaturated = self.query(
                    "solution_gor", pb_undersaturated, t_undersaturated
                )

            if solution_gor_undersaturated is None:
                # No Rs table to freeze at Pb, so fall back to the raw (saturated-curve) table
                result[undersaturated] = self.query(  # type: ignore[index]
                    "density", p_undersaturated, t_undersaturated
                )
            else:
                undersaturated_fvf = self.formation_volume_factor(
                    p_undersaturated,
                    t_undersaturated,
                    solution_gor=np.asarray(solution_gor_undersaturated),
                    bubble_point_pressure=pb_undersaturated,
                    saturated=np.zeros(p_undersaturated.shape, dtype=np.bool_),
                )
                result[undersaturated] = (
                    self._stock_tank_oil_density
                    + np.asarray(solution_gor_undersaturated)
                    * self._stock_tank_gas_density
                    / self._stb_to_volume
                ) / np.asarray(undersaturated_fvf)

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    ρ = rho = density

    def dρ_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        dissolved_gas_ratio: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂ρ/∂P` (density-unit / pressure-unit, unit_system-dependent - lbm/ft³/psi in FIELD).

        **Oil phase - saturated/undersaturated switching**, matching
        `density`'s own regime split:

        - Saturated: the raw table interpolant's own derivative.
        - Undersaturated: analytically differentiated from `density`'s own
          undersaturated formula (`ρ = (ρo,SC + Rs·ρg,SC) / Bo`, `Rs` fixed
          above `Pb`), which reduces to `∂ρ/∂P = -ρ · (∂Bo/∂P) / Bo` - reusing
          `db_dp`'s already-correct undersaturated derivative rather than
          re-deriving it.

        Falls back to the raw table derivative throughout (potentially
        wrong above the bubble point) when the stock-tank densities needed
        for the undersaturated recomputation weren't supplied at
        construction (`pvt=`).

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param solution_gor: Solution GOR. Oil, for 2-D `bubble_point_array`
            table only - also enables the undersaturated correction.
        :param bubble_point_pressure: Pre-computed `Pb`. Oil only.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Saturated gas: the slope of the
            dew-curve density table. Undersaturated gas: `-ρ·(∂Bg/∂P)/Bg` at fixed Rv (see
            `density`).
        :param dissolved_gas_ratio: `Rsw` of the water. Water phase only. See `density`.
        :returns: `∂ρ/∂P` or `None`.
        """
        if self._phase == FluidPhase.WATER:
            laden = self.dissolved_gas_water_density(
                pressure, temperature, salinity, dissolved_gas_ratio, derivative=True
            )
            if laden is not None:
                return laden
            return self.squery(
                "density",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
                derivative=True,
            )

        if self._phase == FluidPhase.GAS:
            if vaporized_oil_ratio is not None and self.has(
                "undersaturated_formation_volume_factor"
            ):
                return self.wet_gas_density(
                    pressure,
                    temperature,
                    vaporized_oil_ratio,
                    derivative=True,
                    saturated=saturated,
                )
            return self.saturated_density(pressure, temperature, derivative=True)

        if not self.has("density"):
            return None
        if self._stock_tank_oil_density is None or self._stock_tank_gas_density is None:
            return self.query("density", pressure, temperature, derivative=True)

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        if bubble_point_array is None:
            return self.query("density", pressure, temperature, derivative=True)

        dtype = self.dtype
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)
        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        if self.can_rebuild_density():
            return self.finish_result(
                self.live_density(
                    pressure_array,
                    temperature_array,
                    None
                    if solution_gor is None
                    else np.broadcast_to(np.atleast_1d(solution_gor), pressure_array.shape),
                    bubble_point_array,
                    select_saturated_states(
                        pressure=pressure_array,  # type: ignore[arg-type]
                        saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                        saturated=saturated,
                    ),
                    derivative=True,
                )
            )

        result = np.zeros_like(pressure_array, dtype=dtype)
        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        undersaturated = ~saturated  # type: ignore[assignment]

        if np.any(saturated):  # type: ignore[arg-type]
            result[saturated] = self.saturated_density(  # type: ignore[index]
                pressure_array[saturated],
                temperature_array[saturated],
                derivative=True,
            )
        if np.any(undersaturated):
            p_undersaturated = pressure_array[undersaturated]
            t_undersaturated = temperature_array[undersaturated]
            pb_undersaturated = bubble_point_array[undersaturated]
            # The cell's own Rs, masked to the undersaturated cells like the other arrays
            solution_gor_undersaturated = (
                np.broadcast_to(np.atleast_1d(solution_gor), pressure_array.shape)[undersaturated]
                if solution_gor is not None
                else None
            )
            # These cells are undersaturated by decision, so the lookups must not decide again
            still_undersaturated = np.zeros(p_undersaturated.shape, dtype=np.bool_)
            rho_undersaturated = self.density(
                p_undersaturated,
                t_undersaturated,
                solution_gor=solution_gor_undersaturated,
                bubble_point_pressure=pb_undersaturated,
                saturated=still_undersaturated,
            )
            bo_undersaturated = self.formation_volume_factor(
                p_undersaturated,
                t_undersaturated,
                solution_gor=solution_gor_undersaturated,
                bubble_point_pressure=pb_undersaturated,
                saturated=still_undersaturated,
            )
            dbo_dp_undersaturated = self.db_dp(
                p_undersaturated,
                t_undersaturated,
                solution_gor=solution_gor_undersaturated,
                bubble_point_pressure=pb_undersaturated,
                saturated=still_undersaturated,
            )
            result[undersaturated] = (
                -np.asarray(rho_undersaturated)
                * np.asarray(dbo_dp_undersaturated)
                / np.asarray(bo_undersaturated)
            )

        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    drho_dp = dρ_dp

    def compressibility(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets fluid compressibility `c`. Units depend on `unit_system` (1/psi in FIELD,
        1/bar in METRIC, 1/atm in LAB, 1/Pa in SI).

        Returned from the pre-built compressibility table constructed at
        `PVTTable` initialisation time using:

        - Oil / water: `c = -(1/B) · (∂B/∂P)`
        - Gas: `cg = 1/P - (1/z) · (∂z/∂P)`

        :param pressure: Pressure. Units depend on `unit_system`.
        :param temperature: Temperature. Units depend on `unit_system`.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :param vaporized_oil_ratio: Rv of the gas (wet gas only). Compressibility is then
            `-(1/Bg)·(∂Bg/∂P)` from `formation_volume_factor` and `db_dp`, which are saturated /
            undersaturated aware; otherwise the pre-built table is used.
        :param solution_gor: Rs of the oil (oil only). With it, or *bubble_point_pressure*, and
            per-Rs branch tables, undersaturated oil gets `-(1/Bo)·(∂Bo/∂P)` along its own branch
            instead of the saturated-curve table value.
        :param bubble_point_pressure: Pre-computed `Pb` (oil only).
        :returns: Compressibility. Units depend on `unit_system`, or `None`.
        """
        if self._phase == FluidPhase.WATER:
            return self.squery(
                "compressibility",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
            )
        if (
            self._phase == FluidPhase.GAS
            and vaporized_oil_ratio is not None
            and self.has("undersaturated_formation_volume_factor")
        ):
            gas_fvf = self.formation_volume_factor(
                pressure,
                temperature,
                vaporized_oil_ratio=vaporized_oil_ratio,
                saturated=saturated,
            )
            dgas_fvf_dp = self.db_dp(
                pressure,
                temperature,
                vaporized_oil_ratio=vaporized_oil_ratio,
                saturated=saturated,
            )
            compressibility = -np.asarray(dgas_fvf_dp) / np.asarray(gas_fvf)
            return typing.cast(
                "TableResult[NDimension]",
                self.dtype.type(compressibility.item())  # type: ignore[attr-defined]
                if compressibility.size == 1
                else compressibility.astype(self.dtype, copy=False),
            )

        if (
            self._phase == FluidPhase.OIL
            and self.has("undersaturated_formation_volume_factor")
            and (solution_gor is not None or bubble_point_pressure is not None)
        ):
            bubble_point_array = (
                bubble_point_pressure
                if bubble_point_pressure is not None
                else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
            )
            if bubble_point_array is not None:
                pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
                    pressure=np.atleast_1d(pressure),
                    temperature=np.atleast_1d(temperature),
                    bubble_point=np.atleast_1d(bubble_point_array),
                )
                saturated = select_saturated_states(  # type: ignore[assignment]
                    pressure=pressure_array,  # type: ignore[arg-type]
                    saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                    saturated=saturated,
                )
                if self.interpolation_method == "linear":
                    # A linear read costs no more over all the cells than over a masked part of
                    # them, so every cell is read for both regimes and the regime picks.
                    # (A cubic read costs by the cell, so it keeps the masks below.)
                    regime_arguments = dict(
                        solution_gor=solution_gor,
                        bubble_point_pressure=bubble_point_array,
                        saturated=saturated,
                    )
                    return self.finish_result(
                        np.where(
                            saturated,  # type: ignore[arg-type]
                            self.query("compressibility", pressure_array, temperature_array),  # type: ignore[arg-type]
                            -np.asarray(
                                self.db_dp(
                                    pressure_array,
                                    temperature_array,
                                    **regime_arguments,  # type: ignore[arg-type]
                                )
                            )
                            / np.asarray(
                                self.formation_volume_factor(
                                    pressure_array,
                                    temperature_array,
                                    **regime_arguments,  # type: ignore[arg-type]
                                )
                            ),
                        )
                    )
                result = np.zeros_like(pressure_array, dtype=self.dtype)
                undersaturated = ~saturated  # type: ignore[assignment]
                if np.any(saturated):  # type: ignore[arg-type]
                    result[saturated] = self.query(  # type: ignore[index]
                        "compressibility",
                        pressure_array[saturated],
                        temperature_array[saturated],
                    )
                if np.any(undersaturated):
                    solution_gor_undersaturated = (
                        np.broadcast_to(np.atleast_1d(solution_gor), pressure_array.shape)[
                            undersaturated
                        ]
                        if solution_gor is not None
                        else None
                    )
                    undersaturated_arguments = dict(
                        solution_gor=solution_gor_undersaturated,
                        bubble_point_pressure=bubble_point_array[undersaturated],
                        saturated=np.zeros(np.count_nonzero(undersaturated), dtype=np.bool_),
                    )
                    oil_fvf = self.formation_volume_factor(
                        pressure_array[undersaturated],
                        temperature_array[undersaturated],
                        **undersaturated_arguments,  # type: ignore[arg-type]
                    )
                    doil_fvf_dp = self.db_dp(
                        pressure_array[undersaturated],
                        temperature_array[undersaturated],
                        **undersaturated_arguments,  # type: ignore[arg-type]
                    )
                    result[undersaturated] = -np.asarray(doil_fvf_dp) / np.asarray(oil_fvf)  # type: ignore[index]
                return typing.cast(
                    "TableResult[NDimension]",
                    self.dtype.type(result.item())  # type: ignore[attr-defined]
                    if result.size == 1
                    else result.astype(self.dtype, copy=False),
                )
        return self.query("compressibility", pressure, temperature)

    c = cf = compressibility

    def dc_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂c/∂P` (1 / pressure-unit-squared, unit_system-dependent - psi⁻² in FIELD).

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :returns: `∂c/∂P` or `None`.
        """
        if self._phase == FluidPhase.WATER:
            return self.squery(
                "compressibility",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
                derivative=True,
            )
        return self.query("compressibility", pressure, temperature, derivative=True)

    dcf_dp = dc_dp

    def bubble_point_pressure(
        self,
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension] | None = None,
        pressure: TableQuery[NDimension] | None = None,
        salinity: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets bubble-point pressure `bubble_point_array`. Units depend on `unit_system`.

        **Oil phase:**

        - 1-D table bubble_point_array(T): pass `temperature` only.
        - 2-D table bubble_point_array(Rs, T): both `temperature` and `solution_gor` required.

        **Water phase:** Pbw(P, T, S) - `pressure` required; uses
        `default_salinity` when `salinity` is `None`.

        **Gas phase:** returns `None`.

        :param temperature: Temperature.
        :param solution_gor: Solution GOR. Required for 2-D bubble_point_array table.
        :param pressure: Pressure. Required for water `bubble_point_array` table.
        :param salinity: Salinity (ppm NaCl). Water phase only.
        :returns: Bubble-point pressure, or `None`.
        """
        if self._phase == FluidPhase.GAS:
            return None

        if self._phase == FluidPhase.WATER:
            if pressure is None:
                raise ValidationError(
                    "Water bubble-point pressure requires the `pressure` argument."
                )
            return self.squery(
                "bubble_point_pressure",
                pressure,
                temperature,
                self.resolve_salinity(salinity),
            )

        interp = self._interpolatants.get("bubble_point_pressure")
        if interp is None:
            return None

        dtype = self.dtype
        if self._bubble_point_ndim == 1:
            result = interp(temperature)
            return (
                dtype.type(result)  # type: ignore[attr-defined]
                if np.isscalar(temperature)
                else result.astype(dtype, copy=False)  # type: ignore[attr-defined]
            )

        if solution_gor is None:
            raise ValidationError("2-D bubble-point table requires the `solution_gor` argument.")

        solution_gor_array = np.atleast_1d(solution_gor)
        temperature_array = np.atleast_1d(temperature)
        if solution_gor_array.shape != temperature_array.shape:
            if solution_gor_array.size == 1:
                solution_gor_array = np.full(
                    temperature_array.shape, solution_gor_array[0], dtype=np.float64
                )
            elif temperature_array.size == 1:
                temperature_array = np.full(
                    solution_gor_array.shape, temperature_array[0], dtype=np.float64
                )
            else:
                raise ValidationError(
                    "`solution_gor` and `temperature` must have compatible shapes."
                )
        result = (
            interp.ev(solution_gor_array, temperature_array)
            if hasattr(interp, "ev")
            else interp(solution_gor_array, temperature_array)
        )
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    pb = pbub = p_bub = bubble_point_pressure

    def _undersaturated_state_derivative(
        self,
        value: typing.Callable[[TableQuery[NDimension]], TableResult[NDimension] | None],
        saturation_pressure: typing.Callable[
            [TableQuery[NDimension]], TableResult[NDimension] | None
        ],
        pressure: TableQuery[NDimension],
        state: TableQuery[NDimension],
        state_floor: Number,
        *,
        saturated: BooleanArray[NDimension] | None = None,
        analytic: typing.Callable[[], TableResult[NDimension] | None] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns derivative of an undersaturated live-phase property with respect to the cell's own
        state (`Rs` for oil, `Rv` for gas) at constant pressure and temperature.

        The derivative is taken on the table's own value function, so it is consistent with
        it whichever way the value is built (a 3-D undersaturated table, or the formula from
        the bubble-point value and compressibility). It stays on the undersaturated branch: a
        step up in the state raises the saturation pressure, and where that would cross
        `pressure` a backward difference is used instead of a central one.

        The step is relative, `c.FINITE_DIFFERENCE_EPSILON * max(|state|, state_floor)`, and
        the state is not stepped below zero.

        :param value: The property as a function of the state, at the cell's pressure and
            temperature, with the saturation pressure recomputed from that state.
        :param saturation_pressure: The saturation pressure (bubble or dew point) as a
            function of the state.
        :param pressure: Pressure.
        :param state: The cell's `Rs` or `Rv`.
        :param state_floor: The smallest state magnitude the step is scaled by, so a state near
            zero still gets a step that is meaningful on the table's state axis.
        :param saturated: Imposed regime, `True` for saturated cells. Without it a cell is
            undersaturated when `pressure` is above the saturation pressure of its state, and the
            stepped states may not cross it. With it the regime is not decided here: every cell
            that is not saturated gets the derivative along its own branch, even when its state is
            past the saturation curve, and the caller's `value` must evaluate on that branch too.
        :param analytic: Computes the exact derivative where the table allows it. Used when the
            regime is imposed and it returns a result, and then no value is differenced.
        :returns: The derivative, `NaN` for saturated cells (their state is not independent),
            or `None` when the table does not supply the value or the saturation pressure.
        """
        if saturated is not None and analytic is not None:
            exact = analytic()
            if exact is not None:
                return exact

        if saturated is not None:
            return self._imposed_regime_state_derivative(
                value=value,
                pressure=pressure,
                state=state,
                state_floor=state_floor,
                saturated=saturated,
            )

        pressure_array, state_array = broadcast_query_arrays(pressure=pressure, state=state)
        pressure_array = pressure_array.astype(np.float64)
        state_array = state_array.astype(np.float64)
        step = c.FINITE_DIFFERENCE_EPSILON * np.maximum(np.abs(state_array), state_floor)
        lower = np.maximum(state_array - step, 0.0)
        upper = state_array + step

        def evaluate(
            function: typing.Callable[[TableQuery[NDimension]], TableResult[NDimension] | None],
            *arguments: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64] | None:
            """Evaluates `function` at all `arguments` in one call; the result has a leading axis."""
            result = function(np.stack(arguments))  # type: ignore[arg-type]
            return None if result is None else np.asarray(result, dtype=np.float64)

        # One call per function, over the stacked states, instead of one call per state
        values = evaluate(value, state_array, lower, upper)
        if values is None:
            return None

        value_at_state, value_at_lower, value_at_upper = values
        saturation_pressure_at_state = saturation_pressure_at_upper = None
        if saturated is None:
            # The regime is decided here, from the saturation pressure of the state
            saturation_pressures = evaluate(saturation_pressure, state_array, upper)
            if saturation_pressures is None:
                return None
            saturation_pressure_at_state, saturation_pressure_at_upper = saturation_pressures

        can_step_back = state_array > lower
        if saturated is not None:
            undersaturated = ~np.broadcast_to(np.atleast_1d(saturated), pressure_array.shape)
            central_stays_undersaturated = np.ones_like(undersaturated)
        else:
            undersaturated = pressure_array > saturation_pressure_at_state  # type: ignore[operator]
            central_stays_undersaturated = pressure_array > saturation_pressure_at_upper  # type: ignore[operator]

        central = (value_at_upper - value_at_lower) / (upper - lower)
        backward = (value_at_state - value_at_lower) / np.where(
            can_step_back, state_array - lower, 1.0
        )
        result = np.where(
            undersaturated & central_stays_undersaturated,
            central,
            np.where(undersaturated & can_step_back, backward, np.nan),
        )
        dtype = self.dtype  # type: ignore[has-type]
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    def _imposed_regime_state_derivative(
        self,
        *,
        value: typing.Callable[[TableQuery[NDimension]], TableResult[NDimension] | None],
        pressure: TableQuery[NDimension],
        state: TableQuery[NDimension],
        state_floor: Number,
        saturated: BooleanArray[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Returns `_undersaturated_state_derivative` for cells whose regime is imposed.

        The regime is not decided from a saturation pressure, so neither is looked up, and a
        central difference never has to step back: two values are read instead of three. A
        table with no saturation curve or undersaturated branch gives a value that does not
        depend on the state at all, which is read once.

        :param value: The property as a function of the state.
        :param pressure: Pressure.
        :param state: The cell's `Rs` or `Rv`.
        :param state_floor: The smallest state magnitude the step is scaled by.
        :param saturated: Imposed regime, `True` for saturated cells.
        :returns: The derivative, `NaN` for saturated cells, or `None` if there is no value.
        """
        pressure_array, state_array = broadcast_query_arrays(pressure=pressure, state=state)
        undersaturated = ~np.broadcast_to(np.atleast_1d(saturated), pressure_array.shape)
        if not undersaturated.any():
            return self.finish_result(np.full(pressure_array.shape, np.nan))
        state_array = state_array.astype(np.float64, copy=False)

        has_branch = any(
            self.has(name)
            for name in (
                "bubble_point_pressure",
                "dew_point_pressure",
                "undersaturated_formation_volume_factor",
                "undersaturated_viscosity",
            )
        )
        if not has_branch:
            # Whatever the state, the value is the same: its derivative is 0, or NaN where the
            # value or the state is
            unchanged = value(state_array)
            if unchanged is None:
                return None
            unchanged = np.asarray(unchanged, dtype=np.float64)
            derivative = unchanged - unchanged + (state_array - state_array)
            return self.finish_result(np.where(undersaturated, derivative, np.nan))

        step = c.FINITE_DIFFERENCE_EPSILON * np.maximum(np.abs(state_array), state_floor)
        lower = np.maximum(state_array - step, 0.0)
        upper = state_array + step
        values = value(np.stack((lower, upper)))  # type: ignore[arg-type]
        if values is None:
            return None
        value_at_lower, value_at_upper = np.asarray(values, dtype=np.float64)
        central = (value_at_upper - value_at_lower) / (upper - lower)
        return self.finish_result(np.where(undersaturated, central, np.nan))

    def _state_floor(self, axis: NumberArray[OneDimension] | None, default: Number) -> Number:
        """
        Returns the smallest state magnitude the derivative step is scaled by: 1 % of the span of the
        table's `Rs` or `Rv` axis, or `default` when the table has no such axis.
        """
        if axis is None or len(axis) < 2:
            return default
        span = float(np.max(axis) - np.min(axis))
        return 0.01 * span if span > 0.0 else default

    def _branch_state_derivative(
        self,
        *,
        table: str,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        state: TableQuery[NDimension],
        saturated: BooleanArray[NDimension] | None,
        saturation_curve: str,
        density_of: typing.Literal["oil", "gas"] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns the exact derivative of an undersaturated property with respect to the cell's own
        `Rs` or `Rv`, for cells whose regime is imposed as undersaturated.

        The value of such a cell is the 3-D table `table` read at `(P, T, state)`, whatever the
        saturation pressure, which only picks the regime. Its derivative is therefore the slope
        of that table along its third axis, with `1/B` tables handled in the kernel. The density
        follows from `ρ = (ρ_sc + state · ρ_other / f) / B` as `(ρ_other / f - ρ · dB) / B` for
        oil, and `(ρ_other · f - ρ · dB) / B` for gas. Saturated cells are `NaN`.

        :param table: Name of the undersaturated table the value is read from, which holds
            `B` (`undersaturated_formation_volume_factor`) or `μ` (`undersaturated_viscosity`).
        :param pressure: Pressure.
        :param temperature: Temperature.
        :param state: The cell's `Rs` (oil) or `Rv` (gas).
        :param saturated: Imposed regime. Without it nothing is done here.
        :param saturation_curve: The saturation pressure table (`bubble_point_pressure` or
            `dew_point_pressure`) whose presence makes the value come from `table`.
        :param density_of: `"oil"` or `"gas"` for a density derivative, which then reads the
            formation volume factor table, or `None` for the table's own property.
        :returns: The derivative, or `None` when the value does not come from `table`, so the
            derivative has to be differenced.
        """
        if (
            saturated is None
            or table not in self._third_derivative_interpolatants
            or saturation_curve not in self._interpolatants
        ):
            return None
        oil_density = self._stock_tank_oil_density
        gas_density = self._stock_tank_gas_density
        if density_of is not None and (oil_density is None or gas_density is None):
            return None

        pressure_array, temperature_array, state_array, regime = np.broadcast_arrays(
            *(
                np.atleast_1d(np.asarray(array, dtype=np.float64))
                for array in (pressure, temperature, state)
            ),
            np.atleast_1d(saturated),
        )
        undersaturated = ~regime.astype(np.bool_)
        result = np.full(pressure_array.shape, np.nan)
        if undersaturated.any():
            p, t, s = (
                pressure_array[undersaturated],
                temperature_array[undersaturated],
                state_array[undersaturated],
            )
            slope = np.asarray(self.third_axis_derivative(table, p, t, s), dtype=np.float64)
            if density_of is not None:
                fvf = np.asarray(
                    self.squery("undersaturated_formation_volume_factor", p, t, s),
                    dtype=np.float64,
                )
                volume = self._stb_to_volume
                if density_of == "oil":
                    density = (oil_density + s * gas_density / volume) / fvf  # type: ignore[operator]
                    slope = (gas_density / volume - density * slope) / fvf  # type: ignore[operator]
                else:
                    density = (gas_density + s * oil_density * volume) / fvf  # type: ignore[operator]
                    slope = (oil_density * volume - density * slope) / fvf  # type: ignore[operator]
            result[undersaturated] = slope

        dtype = self.dtype
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    def third_axis_derivative(
        self,
        name: str,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        state: TableQuery[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Evaluates the slope of an undersaturated table along its `Rs` or `Rv` axis.

        :param name: Table name, such as `undersaturated_formation_volume_factor`.
        :param pressure: Pressure.
        :param temperature: Temperature.
        :param state: The `Rs` or `Rv` to read the slope at.
        :returns: The slope at each point, or `None` when the table has no slope curve (a cubic
            table, or none).
        """
        interp = self._third_derivative_interpolatants.get(name)
        if interp is None:
            return None
        pressure_array, temperature_array, state_array = broadcast_query_arrays(
            pressure=np.atleast_1d(pressure),
            temperature=np.atleast_1d(temperature),
            state=np.atleast_1d(state),
        )
        points = np.column_stack([
            pressure_array.ravel(),
            temperature_array.ravel(),
            state_array.ravel(),
        ])
        return typing.cast(
            "TableResult[NDimension]",
            interp(points).reshape(pressure_array.shape).astype(self.dtype, copy=False),
        )

    def db_drs(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension],
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns oil formation volume factor derivative `∂Bo/∂Rs` at constant `P` and `T`, for
        undersaturated oil whose `Rs` is a primary variable. See `_undersaturated_state_derivative`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param solution_gor: The oil's `Rs`.
        :returns: `∂Bo/∂Rs` (`NaN` for saturated oil), or `None` for non-oil tables or when
            there is no formation volume factor or bubble point.
        """
        if self._phase != FluidPhase.OIL or not self.has("formation_volume_factor"):
            return None
        # With an imposed regime the stepped states stay on the branch they started on
        on_branch = None if saturated is None else np.False_
        return self._undersaturated_state_derivative(  # type: ignore[return-value]
            value=lambda rs: self.formation_volume_factor(
                np.broadcast_to(pressure, rs.shape),  # type: ignore[attr-defined]
                np.broadcast_to(temperature, rs.shape),  # type: ignore[attr-defined]
                solution_gor=rs,
                saturated=on_branch,  # type: ignore[arg-type]
            ),
            saturation_pressure=lambda rs: self.bubble_point_pressure(
                temperature=np.broadcast_to(temperature, rs.shape),  # type: ignore[attr-defined]
                solution_gor=rs,
            ),
            pressure=pressure,
            state=solution_gor,
            state_floor=self._state_floor(self._data.solution_gas_to_oil_ratios, 1.0),
            saturated=saturated,
            analytic=lambda: self._branch_state_derivative(
                table="undersaturated_formation_volume_factor",
                pressure=pressure,
                temperature=temperature,
                state=solution_gor,
                saturated=saturated,
                saturation_curve="bubble_point_pressure",
            ),
        )

    def dμ_drs(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension],
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns oil viscosity derivative `∂μo/∂Rs` at constant `P` and `T`, for undersaturated oil
        whose `Rs` is a primary variable. See `_undersaturated_state_derivative`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param solution_gor: The oil's `Rs`.
        :returns: `∂μo/∂Rs` (`NaN` for saturated oil), or `None` for non-oil tables or when
            there is no viscosity or bubble point.
        """
        if self._phase != FluidPhase.OIL or not self.has("viscosity"):
            return None
        # With an imposed regime the stepped states stay on the branch they started on
        on_branch = None if saturated is None else np.False_
        return self._undersaturated_state_derivative(  # type: ignore[return-value]
            value=lambda rs: self.viscosity(
                np.broadcast_to(pressure, rs.shape),  # type: ignore[attr-defined]
                np.broadcast_to(temperature, rs.shape),  # type: ignore[attr-defined]
                solution_gor=rs,
                saturated=on_branch,  # type: ignore[arg-type]
            ),
            saturation_pressure=lambda rs: self.bubble_point_pressure(
                temperature=np.broadcast_to(temperature, rs.shape),  # type: ignore[attr-defined]
                solution_gor=rs,
            ),
            pressure=pressure,
            state=solution_gor,
            state_floor=self._state_floor(self._data.solution_gas_to_oil_ratios, 1.0),
            saturated=saturated,
            analytic=lambda: self._branch_state_derivative(
                table="undersaturated_viscosity",
                pressure=pressure,
                temperature=temperature,
                state=solution_gor,
                saturated=saturated,
                saturation_curve="bubble_point_pressure",
            ),
        )

    def dρ_drs(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension],
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns oil density derivative `∂ρo/∂Rs` at constant `P` and `T`, for undersaturated oil whose
        `Rs` is a primary variable. See `_undersaturated_state_derivative`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param solution_gor: The oil's `Rs`.
        :returns: `∂ρo/∂Rs` (`NaN` for saturated oil), or `None` for non-oil tables or when
            there is no density or bubble point.
        """
        if self._phase != FluidPhase.OIL or not self.has("density"):
            return None
        # With an imposed regime the stepped states stay on the branch they started on
        on_branch = None if saturated is None else np.False_
        return self._undersaturated_state_derivative(  # type: ignore[return-value]
            value=lambda rs: self.density(
                np.broadcast_to(pressure, rs.shape),  # type: ignore[attr-defined]
                np.broadcast_to(temperature, rs.shape),  # type: ignore[attr-defined]
                solution_gor=rs,
                saturated=on_branch,  # type: ignore[arg-type]
            ),
            saturation_pressure=lambda rs: self.bubble_point_pressure(
                temperature=np.broadcast_to(temperature, rs.shape),  # type: ignore[attr-defined]
                solution_gor=rs,
            ),
            pressure=pressure,
            state=solution_gor,
            state_floor=self._state_floor(self._data.solution_gas_to_oil_ratios, 1.0),
            saturated=saturated,
            analytic=lambda: self._branch_state_derivative(
                table="undersaturated_formation_volume_factor",
                pressure=pressure,
                temperature=temperature,
                state=solution_gor,
                saturated=saturated,
                saturation_curve="bubble_point_pressure",
                density_of="oil",
            ),
        )

    def db_drv(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension],
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns gas formation volume factor derivative `∂Bg/∂Rv` at constant `P` and `T`, for
        undersaturated (wet) gas whose `Rv` is a primary variable. See
        `_undersaturated_state_derivative`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param vaporized_oil_ratio: The gas's `Rv`.
        :returns: `∂Bg/∂Rv` (`NaN` for saturated gas), or `None` for non-gas tables or when
            there is no formation volume factor or dew point.
        """
        if self._phase != FluidPhase.GAS or not self.has("formation_volume_factor"):
            return None
        # With an imposed regime the stepped states stay on the branch they started on
        on_branch = None if saturated is None else np.False_
        return self._undersaturated_state_derivative(  # type: ignore[return-value]
            value=lambda rv: self.formation_volume_factor(
                np.broadcast_to(pressure, rv.shape),  # type: ignore[attr-defined]
                np.broadcast_to(temperature, rv.shape),  # type: ignore[attr-defined]
                vaporized_oil_ratio=rv,
                saturated=on_branch,  # type: ignore[arg-type]
            ),
            saturation_pressure=lambda rv: self.dew_point_pressure(
                np.broadcast_to(temperature, rv.shape),  # type: ignore[attr-defined]
                vaporized_oil_ratio=rv,
            ),
            pressure=pressure,
            state=vaporized_oil_ratio,
            state_floor=self._state_floor(self._data.vaporized_oil_ratios, 1e-6),
            saturated=saturated,
            analytic=lambda: self._branch_state_derivative(
                table="undersaturated_formation_volume_factor",
                pressure=pressure,
                temperature=temperature,
                state=vaporized_oil_ratio,
                saturated=saturated,
                saturation_curve="dew_point_pressure",
            ),
        )

    def dμ_drv(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension],
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns gas viscosity derivative `∂μg/∂Rv` at constant `P` and `T`, for undersaturated (wet) gas
        whose `Rv` is a primary variable. See `_undersaturated_state_derivative`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param vaporized_oil_ratio: The gas's `Rv`.
        :returns: `∂μg/∂Rv` (`NaN` for saturated gas), or `None` for non-gas tables or when
            there is no viscosity or dew point.
        """
        if self._phase != FluidPhase.GAS or not self.has("viscosity"):
            return None
        # With an imposed regime the stepped states stay on the branch they started on
        on_branch = None if saturated is None else np.False_
        return self._undersaturated_state_derivative(  # type: ignore[return-value]
            value=lambda rv: self.viscosity(
                np.broadcast_to(pressure, rv.shape),  # type: ignore[attr-defined]
                np.broadcast_to(temperature, rv.shape),  # type: ignore[attr-defined]
                vaporized_oil_ratio=rv,
                saturated=on_branch,  # type: ignore[arg-type]
            ),
            saturation_pressure=lambda rv: self.dew_point_pressure(
                np.broadcast_to(temperature, rv.shape),  # type: ignore[attr-defined]
                vaporized_oil_ratio=rv,
            ),
            pressure=pressure,
            state=vaporized_oil_ratio,
            state_floor=self._state_floor(self._data.vaporized_oil_ratios, 1e-6),
            saturated=saturated,
            analytic=lambda: self._branch_state_derivative(
                table="undersaturated_viscosity",
                pressure=pressure,
                temperature=temperature,
                state=vaporized_oil_ratio,
                saturated=saturated,
                saturation_curve="dew_point_pressure",
            ),
        )

    def dρ_drv(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension],
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns gas density derivative `∂ρg/∂Rv` at constant `P` and `T`, for undersaturated (wet) gas
        whose `Rv` is a primary variable. See `_undersaturated_state_derivative`.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param vaporized_oil_ratio: The gas's `Rv`.
        :returns: `∂ρg/∂Rv` (`NaN` for saturated gas), or `None` for non-gas tables or when
            there is no density or dew point.
        """
        if self._phase != FluidPhase.GAS or not self.has("density"):
            return None
        # With an imposed regime the stepped states stay on the branch they started on
        on_branch = None if saturated is None else np.False_
        return self._undersaturated_state_derivative(  # type: ignore[return-value]
            value=lambda rv: self.density(
                np.broadcast_to(pressure, rv.shape),  # type: ignore[attr-defined]
                np.broadcast_to(temperature, rv.shape),  # type: ignore[attr-defined]
                vaporized_oil_ratio=rv,
                saturated=on_branch,  # type: ignore[arg-type]
            ),
            saturation_pressure=lambda rv: self.dew_point_pressure(
                np.broadcast_to(temperature, rv.shape),  # type: ignore[attr-defined]
                vaporized_oil_ratio=rv,
            ),
            pressure=pressure,
            state=vaporized_oil_ratio,
            state_floor=self._state_floor(self._data.vaporized_oil_ratios, 1e-6),
            saturated=saturated,
            analytic=lambda: self._branch_state_derivative(
                table="undersaturated_formation_volume_factor",
                pressure=pressure,
                temperature=temperature,
                state=vaporized_oil_ratio,
                saturated=saturated,
                saturation_curve="dew_point_pressure",
                density_of="gas",
            ),
        )

    def dpb_drs(
        self,
        solution_gor: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂Pb/∂Rs` (pressure-unit / GOR-unit, unit_system-dependent - psi · STB/SCF in FIELD).

        Only available when the bubble-point table is 2-D (bubble_point_array(Rs, T)).
        Returns `None` for 1-D bubble_point_array(T) tables or gas / water phases.

        :param solution_gor: Solution GOR.
        :param temperature: Temperature.
        :returns: `∂Pb/∂Rs` or `None`.
        """
        if self._phase != FluidPhase.OIL or self._bubble_point_ndim != 2:
            return None

        interp = self._derivative_interpolatants.get("dpb_drs")
        if interp is None:
            return None

        dtype = self.dtype
        solution_gor_array, temperature_array = np.broadcast_arrays(
            np.atleast_1d(solution_gor), np.atleast_1d(temperature)
        )
        result = (
            interp.ev(solution_gor_array, temperature_array)
            if hasattr(interp, "ev")
            else interp(solution_gor_array, temperature_array)
        )
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    dpbub_drs = dpb_drs

    def solution_gas_to_oil_ratio(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets solution gas-to-oil ratio `Rs`. Units: SCF/STB (FIELD), Sm³/Sm³ (METRIC/SI), scc/scc (LAB).

        **Oil phase only.**  Rs is frozen at Rsb above bubble point.

        :param pressure: Pressure. Units depend on `unit_system`.
        :param temperature: Temperature. Units depend on `unit_system`.
        :param solution_gor: Solution GOR (dimensionless ratio). Required for 2-D `bubble_point_array` table.
        :param bubble_point_pressure: Pre-computed `bubble_point_array`. Units depend on `unit_system`.
        :returns: Rs. Units depend on `unit_system`, or `None`.
        """
        if self._phase != FluidPhase.OIL:
            return None
        if not self.has("solution_gor"):
            return None

        bubble_point_array = (
            bubble_point_pressure
            if bubble_point_pressure is not None
            else self.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        pressure_array = np.atleast_1d(pressure)
        temperature_array = np.atleast_1d(temperature)

        if bubble_point_array is None:
            return self.query("solution_gor", pressure_array, temperature_array)

        bubble_point_array = np.atleast_1d(bubble_point_array)
        pressure_array, temperature_array, bubble_point_array = broadcast_query_arrays(
            pressure=pressure_array, temperature=temperature_array, bubble_point=bubble_point_array
        )

        saturated = select_saturated_states(  # type: ignore[assignment]
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        # `Rs` follows the saturation curve while saturated and is held at its bubble-point value
        # above it, which is the curve read at the bubble point: one read at the right pressure
        read_at = np.where(saturated, pressure_array, bubble_point_array)  # type: ignore[arg-type]
        return self.finish_result(
            np.asarray(self.query("solution_gor", read_at, temperature_array))
        )

    rs = Rs = solution_gor = solution_gas_to_oil_ratio

    def drs_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension] | None = None,
        bubble_point_pressure: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂Rs/∂P` (GOR-unit / pressure-unit, unit_system-dependent - SCF/STB/psi in FIELD).
        Oil phase only.

        Matches `solution_gas_to_oil_ratio`'s regime split: along the bubble curve the slope of
        `Rs_sat(P)`, and zero for undersaturated oil (`P > Pb`), whose Rs is frozen at `Rsb`.
        Without *solution_gor* or *bubble_point_pressure* the oil is treated as saturated.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param solution_gor: Rs of the oil. Used to find the bubble point when
            *bubble_point_pressure* is not given (required for a 2-D `Pb(Rs, T)` table).
        :param bubble_point_pressure: Pre-computed bubble-point pressure of the oil.
        :returns: `∂Rs/∂P` or `None`.
        """
        if self._phase != FluidPhase.OIL:
            return None
        if solution_gor is not None or bubble_point_pressure is not None:
            if bubble_point_pressure is None:
                bubble_point_pressure = self.bubble_point_pressure(
                    temperature=temperature, solution_gor=solution_gor
                )
            slope = self.query("solution_gor", pressure, temperature, derivative=True)
            if bubble_point_pressure is not None and slope is not None:
                pressure_array, bubble_point_array, slope_array = broadcast_query_arrays(
                    pressure=np.atleast_1d(pressure),
                    bubble_point=np.atleast_1d(bubble_point_pressure),
                    slope=np.atleast_1d(slope),
                )
                is_saturated = select_saturated_states(
                    pressure=pressure_array,  # type: ignore[arg-type]
                    saturation_pressure=bubble_point_array,  # type: ignore[arg-type]
                    saturated=saturated,
                )
                result = np.where(is_saturated, slope_array, 0.0)
                return typing.cast(
                    "TableResult[NDimension]",
                    self.dtype.type(result.item())  # type: ignore[attr-defined]
                    if result.size == 1
                    else result.astype(self.dtype, copy=False),
                )
        return self.query("solution_gor", pressure, temperature, derivative=True)

    dRs_dP = drs_dp

    def is_saturated(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        solution_gor: TableQuery[NDimension] | None = None,
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
    ) -> Boolean | BooleanArray[NDimension] | None:
        """
        Determines whether conditions are saturated: `P ≤ Pb` for oil, `P ≤ Pdew` for wet gas.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param solution_gor: Solution GOR. Oil; required for a 2-D `Pb(Rs, T)` table.
        :param vaporized_oil_ratio: Rv of the gas. Wet gas; required for a 2-D `Pdew(Rv, T)` table.
        :returns: Boolean mask (True = saturated), or `None` for water or when the table
            is absent.
        """
        if self._phase == FluidPhase.OIL:
            saturation_pressure = self.bubble_point_pressure(
                temperature=temperature, solution_gor=solution_gor
            )
        elif self._phase == FluidPhase.GAS:
            saturation_pressure = self.dew_point_pressure(
                temperature, vaporized_oil_ratio=vaporized_oil_ratio
            )
        else:
            return None
        if saturation_pressure is None:
            return None

        pressure_array = np.atleast_1d(pressure)
        saturation_array = np.atleast_1d(saturation_pressure)
        result = pressure_array <= saturation_array
        return typing.cast(
            "Boolean | BooleanArray[NDimension]",
            bool(result.item()) if result.size == 1 else result,
        )

    def compressibility_factor(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Gets gas z-factor `z` (dimensionless). Gas phase only.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :returns: z-factor or `None`.
        """
        if self._phase != FluidPhase.GAS:
            return None
        return self.query("compressibility_factor", pressure, temperature)

    z = Z = compressibility_factor

    def dz_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂z/∂P` (1 / pressure-unit, unit_system-dependent - psi⁻¹ in FIELD).
        Gas phase only.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :returns: `∂z/∂P` or `None`.
        """
        if self._phase != FluidPhase.GAS:
            return None
        return self.query("compressibility_factor", pressure, temperature, derivative=True)

    dZ_dP = dz_dp

    def vaporized_oil_gas_ratio(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets the vaporized oil ratio `Rv` (unit_system-dependent - STB/scf in FIELD).
        Gas / condensate phase only.

        Without `vaporized_oil_ratio` this is `Rv_sat(P, T)`, the Rv of saturated gas on the dew
        point curve. Undersaturated gas keeps its own Rv, a state variable held by the caller, so
        with *vaporized_oil_ratio* the effective Rv is `min(Rv, Rv_sat(P, T))`: the gas's own Rv
        while undersaturated, capped at `Rv_sat` once the pressure has fallen to its dew point.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param vaporized_oil_ratio: Rv of the gas.
        :returns: Rv in STB/scf, or `None` if table is absent.
        """
        if self._phase != FluidPhase.GAS:
            return None

        saturated_ratio = self.query("vaporized_oil_gas_ratio", pressure, temperature)
        if vaporized_oil_ratio is None or saturated_ratio is None:
            return saturated_ratio

        result = np.minimum(np.asarray(vaporized_oil_ratio), np.asarray(saturated_ratio))
        return typing.cast(
            "TableResult[NDimension]",
            self.dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(self.dtype, copy=False),
        )

    rv = Rv = vaporized_ogr = vaporized_oil_gas_ratio

    def drv_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
        dew_point_pressure: TableQuery[NDimension] | None = None,
        *,
        saturated: BooleanArray[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂Rv/∂P` (vaporized-oil-ratio-unit / pressure-unit, `unit_system`-dependent - STB/scf/psi in FIELD).
        Gas / condensate phase only.

        Matches `vaporized_oil_gas_ratio`'s regime split: along the dew curve the slope of
        `Rv_sat(P)`, and zero for undersaturated gas (`P > Pdew`), whose Rv does not change with
        pressure. Without *vaporized_oil_ratio* or *dew_point_pressure* the gas is
        treated as saturated.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param vaporized_oil_ratio: Rv of the gas. Used to find the dew point when
            *dew_point_pressure* is not given.
        :param dew_point_pressure: Pre-computed dew-point pressure of the gas.
        :returns: `∂Rv/∂P` or `None`.
        """
        if self._phase != FluidPhase.GAS:
            return None

        slope = self.query("vaporized_oil_gas_ratio", pressure, temperature, derivative=True)
        if slope is None or (vaporized_oil_ratio is None and dew_point_pressure is None):
            return slope

        if dew_point_pressure is None:
            dew_point_pressure = self.dew_point_pressure(
                temperature, vaporized_oil_ratio=vaporized_oil_ratio
            )
        if dew_point_pressure is None:
            return slope

        pressure_array, dew_point_array, slope_array = broadcast_query_arrays(
            pressure=np.atleast_1d(pressure),
            dew_point=np.atleast_1d(dew_point_pressure),
            slope=np.atleast_1d(slope),
        )
        is_saturated = select_saturated_states(
            pressure=pressure_array,  # type: ignore[arg-type]
            saturation_pressure=dew_point_array,  # type: ignore[arg-type]
            saturated=saturated,
        )
        result = np.where(is_saturated, slope_array, 0.0)
        return typing.cast(
            "TableResult[NDimension]",
            self.dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(self.dtype, copy=False),
        )

    def dew_point_pressure(
        self,
        temperature: TableQuery[NDimension],
        vaporized_oil_ratio: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets gas dew-point pressure. Gas phase only. Units depend on `unit_system`.

        - 1-D table `Pdew(T)`: pass `temperature` only.
        - 2-D table `Pdew(Rv, T)`: both `temperature` and `vaporized_oil_ratio` are required. Gas
          at pressure `P` with that Rv is saturated when `P <= Pdew`.

        :param temperature: Temperature.
        :param vaporized_oil_ratio: Rv of the gas. Required for a 2-D dew-point table.
        :returns: Dew-point pressure, or `None` if table is absent.
        """
        if self._phase != FluidPhase.GAS:
            return None

        interp = self._interpolatants.get("dew_point_pressure")
        if interp is None:
            return None

        dtype = self.dtype
        if self._dew_point_ndim == 1:
            result = interp(temperature)
            return (
                dtype.type(result)  # type: ignore[attr-defined]
                if np.isscalar(temperature)
                else result.astype(dtype, copy=False)
            )

        if vaporized_oil_ratio is None:
            raise ValidationError(
                "2-D dew-point table requires the `vaporized_oil_ratio` argument."
            )

        rv_array, temperature_array = broadcast_query_arrays(
            rv=np.atleast_1d(vaporized_oil_ratio), temperature=np.atleast_1d(temperature)
        )
        result = (
            interp.ev(rv_array, temperature_array)
            if hasattr(interp, "ev")
            else interp(rv_array, temperature_array)
        )
        return typing.cast(
            "TableResult[NDimension]",
            dtype.type(result.item())  # type: ignore[attr-defined]
            if result.size == 1
            else result.astype(dtype, copy=False),
        )

    pd = pdew = p_dew = dew_point_pressure

    @property
    def has_solubility_in_water(self) -> bool:
        """Checks whether this table holds gas solubility in water (`Rsw`) data. Gas phase only."""
        return self._phase == FluidPhase.GAS and "solubility_in_water" in self._interpolatants

    def solubility_in_water(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Gets gas solubility in water `Rsw` (SCF/STB). Gas phase only.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl); uses default if `None`.
        :returns: Rsw in SCF/STB, or `None` if this is not a gas table or it holds no solubility
            data. Salinity is only needed when it does.
        """
        if not self.has_solubility_in_water:
            return None
        return self.squery(
            "solubility_in_water",
            pressure,
            temperature,
            self.resolve_salinity(salinity),
        )

    rsw = Rsw = solubility_in_water

    def drsw_dp(
        self,
        pressure: TableQuery[NDimension],
        temperature: TableQuery[NDimension],
        salinity: TableQuery[NDimension] | None = None,
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂Rsw/∂P` (solubility-unit / pressure-unit, unit_system-dependent - SCF/STB/psi in FIELD).
        Gas phase only.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :param salinity: Salinity (ppm NaCl).
        :returns: `∂Rsw/∂P`, or `None` if this is not a gas table or it holds no solubility data.
        """
        if not self.has_solubility_in_water:
            return None
        return self.squery(
            "solubility_in_water",
            pressure,
            temperature,
            self.resolve_salinity(salinity),
            derivative=True,
        )

    dRsw_dP = drsw_dp

    @property
    def water_vapor(self) -> WaterVaporData | None:
        """The water vapor tables of a gas with oil (`PVTGW`), or `None`. Gas phase only."""
        return self._data.water_vapor if self._phase == FluidPhase.GAS else None

    @property
    def has_vaporized_water(self) -> bool:
        """
        Checks whether this gas carries water as vapor: its own table holds the vaporized water
        ratio (`Rvw`), or it has water vapor tables. Gas phase only.
        """
        return self._phase == FluidPhase.GAS and (
            "vaporized_water_gas_ratio" in self._interpolatants
            or self._data.water_vapor is not None
        )

    def _water_vapor_saturated_ratio(
        self, pressure: TableQuery[NDimension], *, derivative: Boolean
    ) -> TableResult[NDimension]:
        """
        Reads `Rvw_sat(P)` or its slope from the water vapor tables, linearly between pressures
        and holding the end value (slope zero) beyond them.

        :param pressure: Pressure.
        :param derivative: Whether to return the slope.
        :returns: The ratio or its slope.
        """
        vapor = typing.cast(WaterVaporData, self._data.water_vapor)
        pressures = np.asarray(vapor.pressures, dtype=np.float64)
        ratios = np.asarray(vapor.saturated_ratio, dtype=np.float64)
        pressure = np.asarray(pressure, dtype=np.float64)
        if not derivative:
            return np.interp(pressure, pressures, ratios)  # type: ignore[return-value]
        slopes = np.diff(ratios) / np.diff(pressures)
        segment = np.clip(
            np.searchsorted(pressures, pressure, side="right") - 1, 0, len(slopes) - 1
        )
        inside = (pressure >= pressures[0]) & (pressure <= pressures[-1])
        return np.where(inside, slopes[segment], 0.0)  # type: ignore[return-value]

    def vaporized_water_gas_ratio(
        self, pressure: TableQuery[NDimension], temperature: TableQuery[NDimension]
    ) -> TableResult[NDimension] | None:
        """
        Gets the saturated vaporized water ratio `Rvw_sat(P, T)` (STB/scf in FIELD): the water
        that gas in contact with water carries as vapor. Gas phase only.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :returns: Rvw in the unit system's units, or `None` if this is not a gas table or it holds
            no vaporized water ratio.
        """
        if not self.has_vaporized_water:
            return None
        if self._data.water_vapor is not None:
            return self._water_vapor_saturated_ratio(pressure=pressure, derivative=False)
        return self.query("vaporized_water_gas_ratio", pressure, temperature)

    rvw = Rvw = vaporized_water_gas_ratio

    def drvw_dp(
        self, pressure: TableQuery[NDimension], temperature: TableQuery[NDimension]
    ) -> TableResult[NDimension] | None:
        """
        Returns `∂Rvw_sat/∂P` (vaporized-water-ratio-unit / pressure-unit). Gas phase only.

        :param pressure: Pressure.
        :param temperature: Temperature.
        :returns: The slope, or `None` if this is not a gas table or it holds no vaporized water
            ratio.
        """
        if not self.has_vaporized_water:
            return None
        if self._data.water_vapor is not None:
            return self._water_vapor_saturated_ratio(pressure=pressure, derivative=True)
        return self.query("vaporized_water_gas_ratio", pressure, temperature, derivative=True)

    dRvw_dP = drvw_dp


@attrs.frozen(slots=True)
class PVTTables(StoreSerializable):
    """
    Bundle of phase-specific `PVTTable` instances for a single PVT region.

    Access phase tables via attributes:

    ```python
    tables.oil.viscosity(p, t)
    tables.gas.formation_volume_factor(p, t)
    tables.water.density(p, t, salinity=35_000)
    ```

    Build from a `PVTDataSet` or from individual serialised files:

    ```python
    tables = PVTTables.from_dataset(dataset, interpolation_method="cubic")
    tables = PVTTables.read_files(oil="oil.h5", gas="gas.h5")
    tables = PVTTables.from_deck(deck_file, temperature=200.0)
    ```
    """

    oil: PVTTable | None = None
    """PVT table for the oil phase."""

    gas: PVTTable | None = None
    """PVT table for the gas phase."""

    water: PVTTable | None = None
    """PVT table for the water phase."""

    unit_system: UnitSystem = attrs.field(init=False, repr=False, eq=False, hash=False)
    """Unit system of the underlying tables."""

    def __attrs_post_init__(self) -> None:
        if self.oil is None and self.gas is None and self.water is None:
            raise ValidationError("At least one of `oil`, `gas`, or `water` must be provided.")

        # Check that the phase tables are consistent with their declared phases
        for phase, table in (
            (FluidPhase.OIL, self.oil),
            (FluidPhase.GAS, self.gas),
            (FluidPhase.WATER, self.water),
        ):
            if table is not None and table.phase != phase:
                raise ValidationError(
                    f"Phase table mismatch: {phase.value} table has phase {table.phase.value}."
                )

        # All unit systems must be the same across phases
        unit_systems = {
            table.unit_system for table in (self.oil, self.gas, self.water) if table is not None
        }
        if len(unit_systems) > 1:
            raise ValidationError("All phase tables must have the same unit system.")

        unit_system = unit_systems.pop()
        object.__setattr__(self, "unit_system", unit_system)

    @classmethod
    def from_dataset(
        cls,
        dataset: PVTDataSet,
        interpolation_method: InterpolationMethod = "linear",
        validate: bool = True,
        warn_on_extrapolation: bool = False,
        pvt: StaticPVT | None = None,
        dtype: npt.DTypeLike = None,
        pvt_extrapolation: PVTExtrapolation = "linear",
    ) -> Self:
        """
        Builds a `PVTTables` bundle from a `PVTDataSet`.

        :param dataset: Source `PVTDataSet`.
        :param interpolation_method: `"linear"` or `"cubic"`.
        :param validate: Run physical-consistency checks on each phase.
        :param warn_on_extrapolation: Log warnings when queries exceed table bounds.
        :param pvt: Reference densities for derived table construction
            (`stock_tank_oil_density`, `stock_tank_gas_density`, `stock_tank_water_density`).
        :param dtype: Floating-point dtype of the tables.
        :param pvt_extrapolation: What the linear tables do outside their pressures, see
            `bores.types.PVTExtrapolation`.
        :returns: `PVTTables` ready for simulation.
        """
        base_kwargs: dict[str, typing.Any] = dict(
            interpolation_method=interpolation_method,
            validate=validate,
            warn_on_extrapolation=warn_on_extrapolation,
            pvt=pvt,
            dtype=dtype,
            pvt_extrapolation=pvt_extrapolation,
        )
        oil_table = PVTTable(dataset.oil, **base_kwargs) if dataset.oil is not None else None
        gas_table = PVTTable(dataset.gas, **base_kwargs) if dataset.gas is not None else None
        water_table = PVTTable(dataset.water, **base_kwargs) if dataset.water is not None else None
        return cls(oil=oil_table, gas=gas_table, water=water_table)

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        temperature: Temperature | Number,
        pvtnum: int = 1,
        *,
        interpolation_method: InterpolationMethod = "linear",
        validate: bool = True,
        warn_on_extrapolation: bool = False,
        dtype: npt.DTypeLike = None,
    ) -> Self:
        """
        Builds `PVTTables` for a single PVT region from a parsed `DeckFile`.

        Convenience wrapper around `PVT.from_deck` for the
        common single-region case.

        :param deck_file: Parsed `DeckFile` containing PROPS-section keywords.
        :param temperature: Reservoir temperature - used as the single
            temperature value for deck-loaded isothermal tables, or a reservoir
            regional `Temperature` instance.
        :param pvtnum: 1-based PVT region index to extract (default 1).
        :param interpolation_method: `"linear"` or `"cubic"`.
        :param validate: Run physical-consistency checks.
        :param warn_on_extrapolation: Log warnings on extrapolation.
        :param dtype: Floating-point dtype of the tables.
        :returns: `PVTTables` for the specified region.
        """
        from bores.blackoil.pvt.regions import PVT

        regions = PVT.from_deck(
            deck_file=deck_file,
            temperature=temperature,
            interpolation_method=interpolation_method,
            validate=validate,
            warn_on_extrapolation=warn_on_extrapolation,
            dtype=dtype,
        )
        return typing.cast(Self, regions.region(pvtnum).tables)

    @property
    def dataset(self) -> PVTDataSet:
        """
        Returns the underlying raw data as a `PVTDataSet`.

        Useful when you want to persist the raw tabulated data independently
        of interpolator settings.

        :returns: `PVTDataSet` with each non-`None` phase's raw data.
        """
        return PVTDataSet(
            oil=self.oil._data if self.oil is not None else None,
            gas=self.gas._data if self.gas is not None else None,
            water=self.water._data if self.water is not None else None,
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the oil, gas and water tables that are present.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for phase in ("oil", "gas", "water"):
            table = getattr(self, phase)
            if table is not None:
                with report.scope(label=f"{phase} PVT table"):
                    table.validate(report=report)

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `PVTTables` with all phase tables converted to *target*.

        :param target: Target `UnitSystem`.
        :returns: New `PVTTables` in *target* units.
        """
        table = resolve_unit_conversion_table(table)
        return attrs.evolve(
            self,
            oil=self.oil.convert(target, table=table) if self.oil is not None else None,
            gas=self.gas.convert(target, table=table) if self.gas is not None else None,
            water=self.water.convert(target, table=table) if self.water is not None else None,
        )
