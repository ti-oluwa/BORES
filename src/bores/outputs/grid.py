"""
The grid file of a run: the corner-point geometry of the cells, which cells are active, and the
connections between cells that are not neighbours in the index.

The geometry is the `COORD` and `ZCORN` the grid was made from, which the grid keeps in its
metadata, so that a grid with sloping pillars and faults is written as it was given. A grid made
of boxes (a Cartesian grid) has none stored, and its boxes are written. A grid of any other kind
has no such geometry and is refused.
"""

import typing
import warnings
from pathlib import Path

import numpy as np

from bores.errors import GridExportError
from bores.grids.base import Grid
from bores.grids.factories.corner_point import rederive_corner_point_arrays
from bores.outputs.records import ElementType, Record, write_records
from bores.outputs.records.shapes import as_number_vector
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    UnitSystem,
)

__all__ = [
    "build_grid_records",
    "get_cell_sizes",
    "get_corner_point_arrays",
    "write_grid_file",
]

GRID_UNIT_LABELS: dict[UnitSystem, str] = {
    UnitSystem.FIELD: "FEET",
    UnitSystem.METRIC: "METRES",
    UnitSystem.SI: "METRES",
    UnitSystem.LAB: "CM",
}
"""The label of the unit of length a grid file gives for each unit system."""

FILE_VERSION = 2007
"""The version a grid file states."""

BOX_TOLERANCE = 1e-6
"""How much the volume of a cell may differ from that of its bounding box, relatively, for the
cell to count as a box."""


def get_corner_point_arrays(
    grid: Grid,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], Integer, Integer, Integer]:
    """
    Gives the pillars and corner depths of a grid.

    :param grid: The grid.
    :returns: The flat `COORD`, the flat `ZCORN`, and the cells along `i`, `j` and `k`.
    :raises GridExportError: If the grid has no structured dimensions, or keeps no corner-point
        geometry and its cells are not boxes.
    """
    if grid.dimensions is None:
        raise GridExportError("A grid with no structured dimensions has no grid file.")

    nx, ny, nz = grid.dimensions
    metadata = grid.metadata or {}
    stored = metadata.get("coord") is not None and metadata.get("zcorn") is not None
    if not stored:
        sizes = grid.cell_max_xyz - grid.cell_min_xyz
        boxes = np.prod(sizes, axis=1)
        if not np.allclose(boxes, np.asarray(grid.cell_volumes), rtol=BOX_TOLERANCE):
            raise GridExportError(
                "The grid keeps no `COORD` and `ZCORN` and its cells are not boxes, so its "
                "geometry cannot be written."
            )

    with warnings.catch_warnings():
        # The boxes are written exactly, which the warning about straight pillars does not apply to
        warnings.simplefilter("ignore")
        coord, zcorn, nx, ny, nz = rederive_corner_point_arrays(grid)
    return coord.reshape(-1), zcorn.reshape(-1), int(nx), int(ny), int(nz)


def get_cell_sizes(
    grid: Grid,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    """
    Gives the size and depth of every cell from its corners, as a deck's `DX`, `DY`, `DZ` and
    `DEPTH` are: the mean horizontal length of the four edges along each axis, the mean vertical
    distance between the corners of the top and the bottom, and the mean depth of the eight
    corners. The bounding box of a cell would add the dip and the slope of its pillars.

    :param grid: The grid.
    :returns: `DX`, `DY`, `DZ` and the depth of each cell in natural order, in the unit of the grid.
    :raises GridExportError: If the grid cannot be written.
    """
    coord, zcorn, nx, ny, nz = get_corner_point_arrays(grid)
    pillars = coord.reshape(ny + 1, nx + 1, 6)
    depths = zcorn.reshape(nz, 2, ny, 2, nx, 2)
    corners: dict[tuple[int, int, int], NumberArray[ThreeDimensions]] = {}
    for layer_side in (0, 1):
        for row_side in (0, 1):
            for column_side in (0, 1):
                pillar = pillars[row_side : ny + row_side, column_side : nx + column_side]
                z = depths[:, layer_side, :, row_side, :, column_side]
                top, bottom = pillar[..., 2], pillar[..., 5]
                span = bottom - top
                fraction = np.divide(z - top, span, out=np.zeros_like(z), where=np.abs(span) > 0)
                x = pillar[..., 0] + (pillar[..., 3] - pillar[..., 0]) * fraction
                y = pillar[..., 1] + (pillar[..., 4] - pillar[..., 1]) * fraction
                corners[layer_side, row_side, column_side] = typing.cast(
                    "NumberArray[ThreeDimensions]", np.stack((x, y, z), axis=-1)
                )

    def mean_length(
        pairs: list[tuple[tuple[int, int, int], tuple[int, int, int]]],
    ) -> NumberArray[OneDimension]:
        total = sum(
            np.linalg.norm((corners[end] - corners[start])[..., :2], axis=-1)
            for start, end in pairs
        )
        return as_number_vector((total / len(pairs)).reshape(-1))  # type: ignore[attr-defined]

    dx = mean_length([((a, b, 0), (a, b, 1)) for a in (0, 1) for b in (0, 1)])
    dy = mean_length([((a, 0, c), (a, 1, c)) for a in (0, 1) for c in (0, 1)])
    vertical = np.stack([
        corners[1, b, c][..., 2] - corners[0, b, c][..., 2] for b in (0, 1) for c in (0, 1)
    ])
    dz = as_number_vector(np.abs(vertical.mean(axis=0)).reshape(-1))
    heights = np.stack([corner[..., 2] for corner in corners.values()])
    depth = as_number_vector(heights.mean(axis=0).reshape(-1))
    return dx, dy, dz, depth


def build_grid_records(
    *,
    grid: Grid,
    active_cells: IntArray[OneDimension],
    first_cells: IntArray[OneDimension],
    second_cells: IntArray[OneDimension],
) -> list[Record]:
    """
    Builds the records of a grid file.

    :param grid: The grid.
    :param active_cells: The natural index of each active cell.
    :param first_cells: The lower natural index of each pair that is not of neighbours in the
        index.
    :param second_cells: The higher natural index of each of those pairs.
    :returns: The records, in order.
    :raises GridExportError: If the grid cannot be written.
    """
    coord, zcorn, nx, ny, nz = get_corner_point_arrays(grid)
    actnum = np.zeros(nx * ny * nz, dtype=np.int32)
    actnum[active_cells] = 1

    filehead = np.zeros(100, dtype=np.int32)
    filehead[0] = 3
    filehead[1] = FILE_VERSION
    filehead[6] = 1
    gridhead = np.zeros(100, dtype=np.int32)
    gridhead[0] = 1
    gridhead[1:4] = (nx, ny, nz)
    gridhead[24] = 1

    records = [Record(name="FILEHEAD", element_type=ElementType.INTEGER, values=filehead)]
    map_axes = (grid.metadata or {}).get("map_axes")
    if map_axes is not None:
        records.append(
            Record(
                name="MAPUNITS",
                element_type=ElementType.CHARACTER,
                values=[GRID_UNIT_LABELS[map_axes.unit_system]],
            )
        )
        axes = [*map_axes.map_y_axis_point, *map_axes.origin, *map_axes.map_x_axis_point]
        records.append(
            Record(
                name="MAPAXES",
                element_type=ElementType.REAL,
                values=as_number_vector(np.asarray(axes, dtype=np.float64)),
            )
        )

    records += [
        Record(
            name="GRIDUNIT",
            element_type=ElementType.CHARACTER,
            values=[GRID_UNIT_LABELS[grid.unit_system], ""],
        ),
        Record(name="GRIDHEAD", element_type=ElementType.INTEGER, values=gridhead),
        Record(name="COORD", element_type=ElementType.REAL, values=coord),
        Record(name="ZCORN", element_type=ElementType.REAL, values=zcorn),
        Record(name="ACTNUM", element_type=ElementType.INTEGER, values=actnum),
        Record(name="ENDGRID", element_type=ElementType.INTEGER, values=np.zeros(0, np.int32)),
    ]
    if first_cells.shape[0]:
        header = np.zeros(10, dtype=np.int32)
        header[0] = first_cells.shape[0]
        records += [
            Record(name="NNCHEAD", element_type=ElementType.INTEGER, values=header),
            Record(
                name="NNC1",
                element_type=ElementType.INTEGER,
                values=(first_cells + 1).astype(np.int32),
            ),
            Record(
                name="NNC2",
                element_type=ElementType.INTEGER,
                values=(second_cells + 1).astype(np.int32),
            ),
        ]
    return records


def write_grid_file(
    *,
    path: Path,
    grid: Grid,
    active_cells: IntArray[OneDimension],
    first_cells: IntArray[OneDimension],
    second_cells: IntArray[OneDimension],
    formatted: Boolean = False,
) -> None:
    """
    Writes a grid file, whole and atomically.

    :param path: The file, which is replaced.
    :param grid: The grid.
    :param active_cells: The natural index of each active cell.
    :param first_cells: The lower natural index of each pair that is not of neighbours.
    :param second_cells: The higher natural index of each of those pairs.
    :param formatted: Whether to write text.
    :raises GridExportError: If the grid cannot be written.
    """
    write_records(
        path=path,
        records=typing.cast(
            "typing.Iterable[Record]",
            build_grid_records(
                grid=grid,
                active_cells=active_cells,
                first_cells=first_cells,
                second_cells=second_cells,
            ),
        ),
        formatted=formatted,
    )
