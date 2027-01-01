"""A reservoir from a grid and plain rock numbers."""

import numpy.typing as npt

from bores.arrays import cells
from bores.blackoil.satfunc.regions import SatFunc
from bores.grids.base import Grid
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import Regions
from bores.reservoir.rock import (
    Permeability,
    Rock,
    RockCompressibilityTable,
    RockCompressibilityTables,
)
from bores.types import Number, UnitSystem

__all__ = ["build_reservoir"]


def build_reservoir(
    grid: Grid,
    *,
    porosity: npt.ArrayLike,
    permeability: npt.ArrayLike,
    satfunc: SatFunc,
    rock_compressibility: Number,
    reference_pressure: Number,
    permeability_y: npt.ArrayLike | None = None,
    permeability_z: npt.ArrayLike | None = None,
    net_to_gross: npt.ArrayLike = 1.0,
    saturation_region: npt.ArrayLike = 1,
    pvt_region: npt.ArrayLike | None = None,
    equilibrium_region: npt.ArrayLike | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
) -> Reservoir:
    """
    Builds a reservoir, reading each cell's saturation end points off the saturation functions.

    Every per-cell input is one number for all cells or one per cell (see `bores.cells` and
    `bores.layers`). Build `Rock`, `Regions` and `Reservoir` yourself for end-point scaling,
    rock compaction tables or faults, or change the result with `bores.update`.

    :param grid: The grid.
    :param porosity: Porosity.
    :param permeability: Permeability along x, and along y and z unless given.
    :param satfunc: The saturation functions.
    :param rock_compressibility: Pore compressibility.
    :param reference_pressure: Pressure the porosity is given at.
    :param permeability_y: Permeability along y.
    :param permeability_z: Permeability along z.
    :param net_to_gross: Net-to-gross ratio.
    :param saturation_region: Saturation function region of each cell.
    :param pvt_region: PVT region of each cell.
    :param equilibrium_region: Equilibration region of each cell.
    :param unit_system: The unit system of the numbers.
    :returns: The reservoir.
    """
    region = cells(grid, saturation_region, dtype=int, name="saturation_region")
    rock = Rock(
        porosity=cells(grid, porosity, name="porosity"),
        net_to_gross=cells(grid, net_to_gross, name="net_to_gross"),
        absolute_permeability=Permeability(
            x=cells(grid, permeability, name="permeability"),
            **{
                axis: cells(grid, value, name=f"permeability_{axis}")
                for axis, value in (("y", permeability_y), ("z", permeability_z))
                if value is not None
            },
        ),
        compressibility=RockCompressibilityTables.from_one(
            RockCompressibilityTable.from_rock_record(
                reference_pressure=reference_pressure,
                rock_compressibility=rock_compressibility,
                unit_system=unit_system,
            )
        ),
        unit_system=unit_system,
        **Rock.get_saturation_endpoints(
            satfunc=satfunc, saturation_region=region, n_cells=grid.n_cells
        ),
    )
    regions = Regions(
        saturation_region=region,
        pvt_region=None if pvt_region is None else cells(grid, pvt_region, dtype=int),
        equilibrium_region=None
        if equilibrium_region is None
        else cells(grid, equilibrium_region, dtype=int),
    )
    return Reservoir(grid=grid, rock=rock, regions=regions, unit_system=unit_system)
