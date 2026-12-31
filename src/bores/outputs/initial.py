"""
The static properties file of a run: what does not change while it goes, for each cell.

It starts with the same three header records as a restart file, then the pore volume of every
cell of the grid (0 for an inactive cell), and for the active cells their depth, size, porosity,
permeability, net-to-gross, the transmissibility to the next cell along each axis, the
transmissibility multipliers and the region numbers. The transmissibility of every connection
between cells that are not neighbours in the index follows, in the order the grid file lists
them.

What is not written, by decision. The table dimensions record (`TABDIMS`) and the table arrays
(`TAB`, the saturation and PVT tables of the deck in the layout the file format fixes) are left
out. Every array a post-processor reads cell by cell is here and matches the reference, and the
tables only matter to a tool that rebuilds the fluid properties from the file, which nothing we
know of needs. Writing them means laying out every saturation and PVT table of the run in that
format. If a tool refuses a file for lacking them, this is the place to add them.
"""

import typing
from pathlib import Path

import numpy as np

from bores.outputs.connections import SortedConnections
from bores.outputs.grid import get_cell_sizes
from bores.outputs.records import ElementType, Record, write_records
from bores.outputs.records.shapes import as_number_vector, as_whole_vector
from bores.outputs.restart import RestartLayout, build_headers
from bores.outputs.units import FileQuantity, to_file_factor
from bores.types import Boolean, IntArray, Number, NumberArray, OneDimension

__all__ = ["build_initial_records", "write_initial_file"]

if typing.TYPE_CHECKING:
    from bores.reservoir.model import Reservoir


def build_initial_records(
    *,
    reservoir: "Reservoir",
    layout: RestartLayout,
    pore_volumes: NumberArray[OneDimension],
    connections: SortedConnections,
) -> list[Record]:
    """
    Builds the records of a static properties file.

    :param reservoir: The reservoir.
    :param layout: The grid, the phases and the units of the run.
    :param pore_volumes: The pore volume of every cell, in the unit of the model.
    :param connections: The connections of the run, sorted.
    :returns: The records, in order.
    """
    factors = layout.factors
    active = layout.active_cells
    nx, ny, nz = layout.dimensions
    n_cells = int(nx * ny * nz)
    grid = reservoir.grid
    rock = reservoir.rock
    regions = reservoir.regions
    flow = to_file_factor(quantity=FileQuantity.TRANSMISSIBILITY, unit_system=layout.unit_system)
    permeability = to_file_factor(
        quantity=FileQuantity.PERMEABILITY, unit_system=layout.unit_system
    )
    volume_factor = factors[FileQuantity.RESERVOIR_VOLUME]

    integers, logicals, doubles = build_headers(
        layout=layout, sequence=0, time=0.0, time_steps=0, with_wells=False
    )
    records = [
        Record(name="INTEHEAD", element_type=ElementType.INTEGER, values=integers),
        Record(name="LOGIHEAD", element_type=ElementType.LOGICAL, values=logicals),
        Record(name="DOUBHEAD", element_type=ElementType.DOUBLE, values=doubles),
    ]

    def real(name: str, values: typing.Any, factor: Number = 1.0) -> None:
        taken = as_number_vector(np.asarray(values, dtype=np.float64)[active] * factor)
        records.append(Record(name=name, element_type=ElementType.REAL, values=taken))

    def integer(name: str, values: IntArray[OneDimension] | None) -> None:
        taken = as_whole_vector(
            np.ones(active.shape[0], dtype=np.int32)
            if values is None
            else np.asarray(values, dtype=np.int32)[active]
        )
        records.append(Record(name=name, element_type=ElementType.INTEGER, values=taken))

    everywhere = as_number_vector(np.zeros(n_cells, dtype=np.float64))
    everywhere[active] = np.asarray(pore_volumes, dtype=np.float64)[active] * volume_factor
    records.append(Record(name="PORV", element_type=ElementType.REAL, values=everywhere))
    sizes_x, sizes_y, sizes_z, depths = get_cell_sizes(grid)
    real("DEPTH", depths)
    real("DX", sizes_x)
    real("DY", sizes_y)
    real("DZ", sizes_z)
    real("PORO", rock.porosity)
    real("PERMX", rock.absolute_permeability.x, permeability)
    real("PERMY", rock.absolute_permeability.y, permeability)
    real("PERMZ", rock.absolute_permeability.z, permeability)
    real("NTG", rock.net_to_gross)
    real("TRANX", connections.transmissibility_x, flow)
    real("TRANY", connections.transmissibility_y, flow)
    real("TRANZ", connections.transmissibility_z, flow)
    for name, multipliers in (
        ("MULTX", grid.positive_x_transmissibility_multipliers),
        ("MULTY", grid.positive_y_transmissibility_multipliers),
        ("MULTZ", grid.positive_z_transmissibility_multipliers),
    ):
        real(name, np.ones(n_cells) if multipliers is None else multipliers)

    integer("EQLNUM", None if regions is None else regions.equilibrium_region)
    integer("FIPNUM", None if regions is None else regions.fluid_in_place_region)
    integer("PVTNUM", None if regions is None else regions.pvt_region)
    integer("SATNUM", None if regions is None else regions.saturation_region)
    if connections.first_cells.shape[0]:
        records.append(
            Record(
                name="TRANNNC",
                element_type=ElementType.REAL,
                values=as_number_vector(connections.pair_transmissibility * flow),
            )
        )
    return records


def write_initial_file(
    *,
    path: Path,
    reservoir: "Reservoir",
    layout: RestartLayout,
    pore_volumes: NumberArray[OneDimension],
    connections: SortedConnections,
    formatted: Boolean = False,
) -> None:
    """
    Writes a static properties file, whole and atomically.

    :param path: The file, which is replaced.
    :param reservoir: The reservoir.
    :param layout: The grid, the phases and the units of the run.
    :param pore_volumes: The pore volume of every cell, in the unit of the model.
    :param connections: The connections of the run, sorted.
    :param formatted: Whether to write text.
    """
    write_records(
        path=path,
        records=build_initial_records(
            reservoir=reservoir,
            layout=layout,
            pore_volumes=pore_volumes,
            connections=connections,
        ),
        formatted=formatted,
    )
