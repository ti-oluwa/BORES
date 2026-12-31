"""
Connections across the cells that a minimum pore volume removes.

A cell whose pore volume is under the limit (`MINPORV`, `MINPV` or `MINPVV`) takes no part in the
flow. In a deck that asks for pinch-out connections (`PINCH` or `PINCHOUT`) it does not cut the
column: the cells above and below it are joined as if they were
neighbours, each with its half-transmissibility towards the face it shares with the removed cells,
as for a pinched-out cell. A column cut by cells that the grid itself gives no flow
(`ACTNUM` of zero, with a thickness) stays cut.

The transmissibility of a face already holds every multiplier and edit of the deck. What the
removed cells leave out of it is their own half-transmissibility, so each side of a bridge is the
half-transmissibility of the active cell, scaled by the ratio of the final transmissibility of its
face to the one the geometry alone gives, and the two sides are joined in series.
"""

import typing

import numpy as np

from bores.grids.base import CellStatus, Grid
from bores.reservoir.model import Reservoir
from bores.types import (
    BooleanCellArray,
    IntArray,
    Integer,
    NumberArray,
    OneDimension,
)

__all__ = ["Bridges", "build_bridges"]


class Bridges(typing.NamedTuple):
    """The connections across removed cells, as pairs of cells."""

    owners: IntArray[OneDimension]
    """Shape `(n_bridges,)` - the cell above each bridge."""

    neighbours: IntArray[OneDimension]
    """Shape `(n_bridges,)` - the cell below each bridge."""

    transmissibility: NumberArray[OneDimension]
    """Shape `(n_bridges,)` - the geometric transmissibility of each bridge, in the unit of the
    face transmissibilities it was made from."""

    def get_count(self) -> Integer:
        """Number of bridges."""
        return len(self.owners)


def get_half_transmissibilities(
    *,
    grid: Grid,
    faces: IntArray[OneDimension],
    cells: IntArray[OneDimension],
    kx: NumberArray[OneDimension],
    ky: NumberArray[OneDimension],
    kz: NumberArray[OneDimension],
) -> NumberArray[OneDimension]:
    """
    Finds the half-transmissibility of cells towards faces along `k`, from the geometry alone.

    :param grid: The grid.
    :param faces: The face of each entry.
    :param cells: The cell of each entry, one of the two cells of its face.
    :param kx: Effective permeability of every cell along `i`.
    :param ky: Effective permeability of every cell along `j`.
    :param kz: Effective permeability of every cell along `k`.
    :returns: The half-transmissibility of each entry.
    """
    normals = np.asarray(grid.face_unit_normals)[faces]
    areas = np.asarray(grid.face_areas)[faces]
    if grid.face_side_offsets is not None and len(grid.face_side_offsets) > 0:
        side = (np.asarray(grid.face_cell_indices)[faces, 1] == cells).astype(np.int64)
        offsets = np.asarray(grid.face_side_offsets)[faces, side]
        projected = kz[cells] * np.abs(np.sum(normals * offsets, axis=1))
    else:
        offsets = np.asarray(grid.face_centroids)[faces] - np.asarray(grid.cell_centroids)[cells]
        permeability = np.stack([kx[cells], ky[cells], kz[cells]], axis=1)
        projected = np.abs(np.sum(permeability * normals * offsets, axis=1))
    squared = np.sum(offsets * offsets, axis=1)
    return np.where(squared > 0.0, areas * projected / np.where(squared > 0.0, squared, 1.0), 0.0)  # type: ignore[return-value]


def build_bridges(
    *,
    grid: Grid,
    reservoir: Reservoir,
    active_mask: BooleanCellArray,
) -> Bridges | None:
    """
    Joins the active cells above and below the cells that the minimum pore volume removes.

    :param grid: The grid, whose cell index must be `i + j * nx + k * nx * ny`.
    :param reservoir: Supplies the pore volumes, the permeability and the transmissibilities.
    :param active_mask: Shape `(n_cells,)`, `True` for the cells with a row.
    :returns: The bridges, or `None` when there are none.
    """
    dimensions = grid.dimensions
    n_cells = grid.n_cells
    # Only a deck that asks for pinch-out connections (`PINCH` or `PINCHOUT`) has them
    if (grid.metadata or {}).get("pinch") is None:
        return None
    if dimensions is None or dimensions.nx * dimensions.ny * dimensions.nz != n_cells:
        return None

    statuses_active = (
        np.ones(n_cells, dtype=np.bool_)
        if grid.cell_statuses is None
        else grid.cell_statuses == CellStatus.ACTIVE
    )
    removed = statuses_active & ~active_mask & (np.asarray(reservoir.pore_volumes) > 0.0)
    if not removed.any():
        return None

    layer = dimensions.nx * dimensions.ny
    faces_all = np.asarray(grid.interior_face_indices, dtype=np.int64)
    cells_all = np.asarray(grid.face_cell_indices)[faces_all].astype(np.int64)
    low = cells_all.min(axis=1)
    high = cells_all.max(axis=1)
    along_k = ((high - low) >= layer) & ((high - low) % layer == 0)
    position = np.flatnonzero(along_k)
    # The face below each cell, the widest when a cell has several
    order = position[np.argsort(np.asarray(grid.face_areas)[faces_all[position]], kind="stable")]
    below_face = np.full(n_cells, -1, dtype=np.int64)
    below_face[low[order]] = faces_all[order]
    face_lower_cell = np.full(grid.n_faces, -1, dtype=np.int64)
    face_lower_cell[faces_all] = high
    below_cell = np.where(below_face >= 0, face_lower_cell[np.maximum(below_face, 0)], -1)

    # Walk down from each active cell whose face below leads to a removed cell
    starts = np.flatnonzero(active_mask & (below_face >= 0))
    starts = starts[removed[below_cell[starts]]]
    if len(starts) == 0:
        return None
    top = starts
    first_face = below_face[starts]
    current = below_cell[starts]
    last_face = np.full(len(starts), -1, dtype=np.int64)
    bottom = np.full(len(starts), -1, dtype=np.int64)
    last_removed = np.full(len(starts), -1, dtype=np.int64)
    walking = np.ones(len(starts), dtype=np.bool_)
    for _ in range(dimensions.nz):
        if not walking.any():
            break
        walkers = np.flatnonzero(walking)
        next_face = below_face[current[walkers]]
        next_cell = np.where(next_face >= 0, face_lower_cell[np.maximum(next_face, 0)], -1)
        dead = next_face < 0
        reached = ~dead & active_mask[np.maximum(next_cell, 0)]
        continues = ~dead & ~reached & removed[np.maximum(next_cell, 0)]
        found = walkers[reached]
        bottom[found] = next_cell[reached]
        last_face[found] = next_face[reached]
        last_removed[found] = current[found]
        walking[walkers[dead | reached | ~continues]] = False
        current[walkers[continues]] = next_cell[continues]

    joined = bottom >= 0
    if not joined.any():
        return None
    top, bottom = top[joined], bottom[joined]
    first_face, last_face = first_face[joined], last_face[joined]
    first_removed = below_cell[top]
    last_removed = last_removed[joined]

    rock = reservoir.rock
    permeability = rock.absolute_permeability
    ntg = np.asarray(rock.net_to_gross)
    kx = np.asarray(permeability.x) * ntg
    ky = np.asarray(permeability.y) * ntg
    kz = np.asarray(permeability.z)

    interior = np.asarray(reservoir.transmissibilities.interior, dtype=np.float64)
    slot = np.full(grid.n_faces, -1, dtype=np.int64)
    slot[faces_all] = np.arange(len(faces_all))
    areas = np.asarray(grid.face_areas)
    overlap = np.minimum(areas[first_face], areas[last_face])

    def side(
        *,
        face: IntArray[OneDimension],
        cell: IntArray[OneDimension],
        removed_cell: IntArray[OneDimension],
    ):
        kept = get_half_transmissibilities(grid=grid, faces=face, cells=cell, kx=kx, ky=ky, kz=kz)
        gone = get_half_transmissibilities(
            grid=grid, faces=face, cells=removed_cell, kx=kx, ky=ky, kz=kz
        )
        both = kept + gone
        geometric = np.where(both > 0.0, kept * gone / np.where(both > 0.0, both, 1.0), 0.0)
        ratio = np.where(
            geometric > 0.0, interior[slot[face]] / np.where(geometric > 0.0, geometric, 1.0), 0.0
        )
        return kept, ratio

    kept_top, ratio_top = side(face=first_face, cell=top, removed_cell=first_removed)
    kept_bottom, ratio_bottom = side(face=last_face, cell=bottom, removed_cell=last_removed)
    upper = kept_top * ratio_top * overlap / areas[first_face]
    lower = kept_bottom * ratio_bottom * overlap / areas[last_face]
    both = upper + lower
    series = np.where(
        (upper > 0.0) & (lower > 0.0), upper * lower / np.where(both > 0.0, both, 1.0), 0.0
    )
    usable = series > 0.0
    if not usable.any():
        return None
    return Bridges(owners=top[usable], neighbours=bottom[usable], transmissibility=series[usable])
