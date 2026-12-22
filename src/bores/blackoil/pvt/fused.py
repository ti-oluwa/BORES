"""
Fused reads of a live phase's PVT cache fields.

A cell's oil (or wet gas) properties are a handful of table reads that depend on one another:
the density follows from the formation volume factor, the compressibility and the density slope
from its slope. Reading them one property at a time costs a pass over the cells, and a round of
array bookkeeping, for each. Here one kernel reads every field of a cell in a single pass, with
the arithmetic of the separate reads, so the answers are the same to the last bit.

Only linear tables with per-`Rs` (or per-`Rv`) branch tables are read this way, with the regime
of every cell imposed. Anything else keeps the separate reads.
"""

import concurrent.futures
import itertools
import typing

import numba
import numpy as np

from bores.blackoil.interpolation import (
    CHUNKS_PER_THREAD,
    PARALLEL_THRESHOLD,
    LinearTable,
    linear_2d_point,
    linear_3d_point,
)
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, TwoDimensions

__all__ = [
    "OIL_FIELDS",
    "FusedOil",
    "evaluate_live_oil",
]

OIL_FIELDS = (
    "oil_formation_volume_factor",
    "dbo_dp",
    "oil_viscosity",
    "dμo_dp",
    "oil_density",
    "dρo_dp",
    "oil_compressibility",
    "solution_gas_oil_ratio",
    "saturated_solution_gas_oil_ratio",
    "drs_dp",
    "bubble_point_pressure",
    "dpb_drs",
    "dbo_drs",
    "dμo_drs",
    "dρo_drs",
)
"""The `PVTCache` fields the oil kernel writes, in the order of the rows it returns."""

(
    BO,
    DBO_DP,
    MU,
    DMU_DP,
    RHO,
    DRHO_DP,
    CO,
    RS,
    RS_SAT,
    DRS_DP,
    PB,
    DPB_DRS,
    DBO_DRS,
    DMU_DRS,
    DRHO_DRS,
) = range(len(OIL_FIELDS))


class FusedOil(typing.NamedTuple):
    """The linear tables and constants of an oil with branch tables, for `evaluate_live_oil`."""

    formation_volume_factor: LinearTable
    """`Bo` along the bubble-point curve over `(P, T)`."""

    viscosity: LinearTable
    """`μo` along the bubble-point curve over `(P, T)`."""

    density: LinearTable
    """`ρo` along the bubble-point curve over `(P, T)`."""

    compressibility: LinearTable
    """`co` along the bubble-point curve over `(P, T)`."""

    solution_gor: LinearTable
    """`Rs` along the bubble-point curve over `(P, T)`."""

    bubble_point: LinearTable
    """`Pb` over `(Rs, T)`."""

    undersaturated_formation_volume_factor: LinearTable
    """`Bo` of the branch of each `Rs` over `(P, T, Rs)`."""

    undersaturated_viscosity: LinearTable
    """`μo` of the branch of each `Rs` over `(P, T, Rs)`."""

    stock_tank_oil_density: Number
    """Density of the stock-tank oil."""

    stock_tank_gas_density: Number
    """Density of the surface gas."""

    stb_to_volume: Number
    """The unit-system factor between stock-tank barrels and the volume unit."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def live_oil_cell(
    fused: FusedOil,
    pressure: Number,
    temperature: Number,
    solution_gor: Number,
    saturated: Boolean,
    out: NumberArray[TwoDimensions],
    cell: Integer,
) -> None:
    """Writes every oil field of one cell to row `cell` of `out`. See `OIL_FIELDS`."""
    bo2 = fused.formation_volume_factor
    mu2 = fused.viscosity
    rho2 = fused.density
    co2 = fused.compressibility
    rs2 = fused.solution_gor
    pb2 = fused.bubble_point
    bo3 = fused.undersaturated_formation_volume_factor
    mu3 = fused.undersaturated_viscosity

    # The Rs the oil sits at when it is on the saturation curve, and the slope of the curve
    rs_curve = linear_2d_point(
        pressures=rs2.pressures,
        temperatures=rs2.temperatures,
        table=rs2.values,
        slopes=rs2.slopes,
        pressure=pressure,
        temperature=temperature,
        reciprocal=rs2.reciprocal,
        derivative=False,
    )
    out[cell, RS_SAT] = rs_curve
    out[cell, DPB_DRS] = linear_2d_point(
        pressures=pb2.pressures,
        temperatures=pb2.temperatures,
        table=pb2.values,
        slopes=pb2.slopes,
        pressure=solution_gor,
        temperature=temperature,
        reciprocal=pb2.reciprocal,
        derivative=True,
    )
    bubble_point = linear_2d_point(
        pressures=pb2.pressures,
        temperatures=pb2.temperatures,
        table=pb2.values,
        slopes=pb2.slopes,
        pressure=solution_gor,
        temperature=temperature,
        reciprocal=pb2.reciprocal,
        derivative=False,
    )

    if saturated:
        out[cell, BO] = linear_2d_point(
            pressures=bo2.pressures,
            temperatures=bo2.temperatures,
            table=bo2.values,
            slopes=bo2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=bo2.reciprocal,
            derivative=False,
        )
        out[cell, DBO_DP] = linear_2d_point(
            pressures=bo2.pressures,
            temperatures=bo2.temperatures,
            table=bo2.values,
            slopes=bo2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=bo2.reciprocal,
            derivative=True,
        )
        out[cell, MU] = linear_2d_point(
            pressures=mu2.pressures,
            temperatures=mu2.temperatures,
            table=mu2.values,
            slopes=mu2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=mu2.reciprocal,
            derivative=False,
        )
        out[cell, DMU_DP] = linear_2d_point(
            pressures=mu2.pressures,
            temperatures=mu2.temperatures,
            table=mu2.values,
            slopes=mu2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=mu2.reciprocal,
            derivative=True,
        )
        out[cell, RHO] = linear_2d_point(
            pressures=rho2.pressures,
            temperatures=rho2.temperatures,
            table=rho2.values,
            slopes=rho2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=rho2.reciprocal,
            derivative=False,
        )
        out[cell, DRHO_DP] = linear_2d_point(
            pressures=rho2.pressures,
            temperatures=rho2.temperatures,
            table=rho2.values,
            slopes=rho2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=rho2.reciprocal,
            derivative=True,
        )
        out[cell, CO] = linear_2d_point(
            pressures=co2.pressures,
            temperatures=co2.temperatures,
            table=co2.values,
            slopes=co2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=co2.reciprocal,
            derivative=False,
        )
        out[cell, RS] = rs_curve
        out[cell, DRS_DP] = linear_2d_point(
            pressures=rs2.pressures,
            temperatures=rs2.temperatures,
            table=rs2.values,
            slopes=rs2.slopes,
            pressure=pressure,
            temperature=temperature,
            reciprocal=rs2.reciprocal,
            derivative=True,
        )
        # The bubble point of a saturated cell is its own pressure
        out[cell, PB] = pressure
        out[cell, DBO_DRS] = np.nan
        out[cell, DMU_DRS] = np.nan
        out[cell, DRHO_DRS] = np.nan
        return

    bo = linear_3d_point(
        pressures=bo3.pressures,
        temperatures=bo3.temperatures,
        thirds=bo3.thirds,
        table=bo3.values,
        slopes=bo3.slopes,
        pressure=pressure,
        temperature=temperature,
        third=solution_gor,
        reciprocal=bo3.reciprocal,
        derivative=False,
        along_third=False,
    )
    dbo_dp = linear_3d_point(
        pressures=bo3.pressures,
        temperatures=bo3.temperatures,
        thirds=bo3.thirds,
        table=bo3.values,
        slopes=bo3.slopes,
        pressure=pressure,
        temperature=temperature,
        third=solution_gor,
        reciprocal=bo3.reciprocal,
        derivative=True,
        along_third=False,
    )
    density = (
        fused.stock_tank_oil_density
        + solution_gor * fused.stock_tank_gas_density / fused.stb_to_volume
    ) / bo
    dbo_drs = linear_3d_point(
        pressures=bo3.pressures,
        temperatures=bo3.temperatures,
        thirds=bo3.thirds,
        table=bo3.values,
        slopes=bo3.slopes,
        pressure=pressure,
        temperature=temperature,
        third=solution_gor,
        reciprocal=bo3.reciprocal,
        derivative=True,
        along_third=True,
    )
    out[cell, BO] = bo
    out[cell, DBO_DP] = dbo_dp
    out[cell, MU] = linear_3d_point(
        pressures=mu3.pressures,
        temperatures=mu3.temperatures,
        thirds=mu3.thirds,
        table=mu3.values,
        slopes=mu3.slopes,
        pressure=pressure,
        temperature=temperature,
        third=solution_gor,
        reciprocal=mu3.reciprocal,
        derivative=False,
        along_third=False,
    )
    out[cell, DMU_DP] = linear_3d_point(
        pressures=mu3.pressures,
        temperatures=mu3.temperatures,
        thirds=mu3.thirds,
        table=mu3.values,
        slopes=mu3.slopes,
        pressure=pressure,
        temperature=temperature,
        third=solution_gor,
        reciprocal=mu3.reciprocal,
        derivative=True,
        along_third=False,
    )
    out[cell, RHO] = density
    out[cell, DRHO_DP] = -density * dbo_dp / bo
    out[cell, CO] = -dbo_dp / bo
    out[cell, RS] = solution_gor
    out[cell, DRS_DP] = 0.0
    out[cell, PB] = bubble_point
    out[cell, DBO_DRS] = dbo_drs
    out[cell, DMU_DRS] = linear_3d_point(
        pressures=mu3.pressures,
        temperatures=mu3.temperatures,
        thirds=mu3.thirds,
        table=mu3.values,
        slopes=mu3.slopes,
        pressure=pressure,
        temperature=temperature,
        third=solution_gor,
        reciprocal=mu3.reciprocal,
        derivative=True,
        along_third=True,
    )
    out[cell, DRHO_DRS] = (
        fused.stock_tank_gas_density / fused.stb_to_volume - density * dbo_drs
    ) / bo


@numba.njit(cache=True, nogil=True, error_model="numpy")
def live_oil_serial(
    fused: FusedOil,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    solution_gor: NumberArray[OneDimension],
    saturated: NumberArray[OneDimension],
    out: NumberArray[TwoDimensions],
) -> None:
    """Fills `out` with the oil fields of every cell, on one thread, without holding the GIL."""
    for cell in range(pressure.shape[0]):
        live_oil_cell(
            fused=fused,
            pressure=pressure[cell],
            temperature=temperature[cell],
            solution_gor=solution_gor[cell],
            saturated=saturated[cell] != 0,
            out=out,
            cell=cell,
        )


_pool: concurrent.futures.ThreadPoolExecutor | None = None


def get_pool() -> concurrent.futures.ThreadPoolExecutor:
    """The threads that read the cells of a large group side by side."""
    global _pool
    if _pool is None:
        _pool = concurrent.futures.ThreadPoolExecutor(max_workers=numba.get_num_threads())
    return _pool


def evaluate_live_oil(
    fused: FusedOil,
    *,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    solution_gor: NumberArray[OneDimension],
    saturated: NumberArray[OneDimension],
) -> NumberArray[TwoDimensions]:
    """
    Reads every oil field of each cell in one pass.

    The kernel takes tables of different shapes, which numba cannot hand to a parallel loop, so a
    large group is cut into runs that threads read side by side, the kernel not holding the GIL.

    :param fused: The oil's linear tables.
    :param pressure: Oil pressure of each cell, float64.
    :param temperature: Temperature of each cell, float64.
    :param solution_gor: `Rs` of each cell, float64. An undersaturated cell keeps it, and a
        saturated cell's is the one its bubble-point curve has at its pressure.
    :param saturated: Whether each cell is on its saturation curve, as float64 (`0` or `1`).
    :returns: An array of one row for each cell, one column for each of `OIL_FIELDS`.
    """
    count = pressure.shape[0]
    out = np.empty((count, len(OIL_FIELDS)), dtype=np.float64)
    if count < PARALLEL_THRESHOLD:
        live_oil_serial(fused, pressure, temperature, solution_gor, saturated, out)
        return out

    runs = numba.get_num_threads() * CHUNKS_PER_THREAD
    edges = np.linspace(0, count, runs + 1).astype(np.int64)
    futures = [
        get_pool().submit(
            live_oil_serial,
            fused,
            pressure[start:stop],
            temperature[start:stop],
            solution_gor[start:stop],
            saturated[start:stop],
            out[start:stop],
        )
        for start, stop in itertools.pairwise(edges.tolist())
        if stop > start
    ]
    for future in futures:
        future.result()
    return out
