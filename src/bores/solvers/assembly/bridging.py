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

import numba
import numpy as np

from bores.grids.base import CellStatus, Grid
from bores.reservoir.model import Reservoir
from bores.types import (
    Boolean,
    BooleanCellArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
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


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def get_half_transmissibility(
    face: Integer,
    cell: Integer,
    uses_side_offsets: Boolean,
    face_cell_indices: IntArray[TwoDimensions],
    face_areas: NumberArray[OneDimension],
    face_unit_normals: NumberArray[TwoDimensions],
    face_side_offsets: NumberArray[ThreeDimensions],
    face_centroids: NumberArray[TwoDimensions],
    cell_centroids: NumberArray[TwoDimensions],
    kx: NumberArray[OneDimension],
    ky: NumberArray[OneDimension],
    kz: NumberArray[OneDimension],
) -> Number:
    """
    Finds the half-transmissibility of a cell towards a face along `k`, from the geometry alone.

    :param face: The face.
    :param cell: The cell, one of the two cells of the face.
    :param uses_side_offsets: `True` when the grid gives the offset of the face from each of its
        two cells, `False` when it is taken from the centroids.
    :param face_cell_indices: Shape `(n_faces, 2)` - the two cells of each face.
    :param face_areas: Shape `(n_faces,)` - the area of each face.
    :param face_unit_normals: Shape `(n_faces, 3)` - the unit normal of each face.
    :param face_side_offsets: Shape `(n_faces, 2, 3)` - the offset from each cell to its face.
        Read only when `uses_side_offsets` is `True`.
    :param face_centroids: Shape `(n_faces, 3)` - the centroid of each face. Read only when
        `uses_side_offsets` is `False`.
    :param cell_centroids: Shape `(n_cells, 3)` - the centroid of each cell. Read only when
        `uses_side_offsets` is `False`.
    :param kx: Effective permeability of every cell along `i`.
    :param ky: Effective permeability of every cell along `j`.
    :param kz: Effective permeability of every cell along `k`.
    :returns: The half-transmissibility.
    """
    squared = 0.0
    if uses_side_offsets:
        side = 1 if face_cell_indices[face, 1] == cell else 0
        projected = 0.0
        for axis in range(3):
            offset = face_side_offsets[face, side, axis]
            projected += face_unit_normals[face, axis] * offset
            squared += offset * offset
        projected = kz[cell] * abs(projected)
    else:
        projected = 0.0
        for axis in range(3):
            offset = face_centroids[face, axis] - cell_centroids[cell, axis]
            if axis == 0:
                permeability = kx[cell]
            elif axis == 1:
                permeability = ky[cell]
            else:
                permeability = kz[cell]
            projected += permeability * face_unit_normals[face, axis] * offset
            squared += offset * offset
        projected = abs(projected)

    if squared > 0.0:
        return face_areas[face] * projected / squared
    return 0.0


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def find_faces_below(
    faces: IntArray[OneDimension],
    face_cell_indices: IntArray[TwoDimensions],
    face_areas: NumberArray[OneDimension],
    layer: Integer,
    below_face: IntArray[OneDimension],
    face_lower_cell: IntArray[OneDimension],
) -> None:
    """
    Finds the face below each cell, and the lower cell of each interior face.

    A face lies below a cell when its other cell is a whole number of layers further on. The
    widest face is kept when a cell has several, the last of them when they are as wide.

    :param faces: The interior faces.
    :param face_cell_indices: Shape `(n_faces, 2)` - the two cells of each face.
    :param face_areas: Shape `(n_faces,)` - the area of each face.
    :param layer: Number of cells in a layer, `nx * ny`.
    :param below_face: Filled with the face below each cell, `-1` when it has none.
    :param face_lower_cell: Filled with the lower cell of each interior face, `-1` for any other
        face and for a face that does not lie below a cell.
    """
    below_face[:] = -1
    face_lower_cell[:] = -1
    for face in faces:
        first = face_cell_indices[face, 0]
        second = face_cell_indices[face, 1]
        low = min(first, second)
        high = max(first, second)
        face_lower_cell[face] = high
        distance = high - low
        if distance >= layer and distance % layer == 0:
            current = below_face[low]
            if current < 0 or face_areas[face] >= face_areas[current]:
                below_face[low] = face


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def walk_down_removed_cells(
    starts: IntArray[OneDimension],
    below_face: IntArray[OneDimension],
    below_cell: IntArray[OneDimension],
    face_lower_cell: IntArray[OneDimension],
    active_mask: BooleanCellArray,
    removed: BooleanCellArray,
    bottom: IntArray[OneDimension],
    last_face: IntArray[OneDimension],
    last_removed: IntArray[OneDimension],
) -> None:
    """
    Walks down each column from an active cell, through the removed cells, to the next active cell.

    :param starts: The active cells whose cell below is removed.
    :param below_face: The face below each cell, `-1` when it has none.
    :param below_cell: The cell below each cell, `-1` when it has none.
    :param face_lower_cell: The lower cell of each face.
    :param active_mask: `True` for the cells with a row.
    :param removed: `True` for the cells that the minimum pore volume removes.
    :param bottom: Filled with the active cell reached from each start, `-1` when the column is cut.
    :param last_face: Filled with the face by which `bottom` is reached.
    :param last_removed: Filled with the removed cell just above `bottom`.
    """
    for entry in range(starts.shape[0]):
        current = below_cell[starts[entry]]
        bottom[entry] = -1
        last_face[entry] = -1
        last_removed[entry] = -1
        # A column of removed cells is at most as long as the grid is deep, and never loops
        while True:
            next_face = below_face[current]
            if next_face < 0:
                break

            next_cell = face_lower_cell[next_face]
            if active_mask[next_cell]:
                bottom[entry] = next_cell
                last_face[entry] = next_face
                last_removed[entry] = current
                break

            if not removed[next_cell]:
                break
            current = next_cell


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def get_bridge_side(
    face: Integer,
    cell: Integer,
    removed_cell: Integer,
    overlap: Number,
    interior_transmissibility: Number,
    uses_side_offsets: Boolean,
    face_cell_indices: IntArray[TwoDimensions],
    face_areas: NumberArray[OneDimension],
    face_unit_normals: NumberArray[TwoDimensions],
    face_side_offsets: NumberArray[ThreeDimensions],
    face_centroids: NumberArray[TwoDimensions],
    cell_centroids: NumberArray[TwoDimensions],
    kx: NumberArray[OneDimension],
    ky: NumberArray[OneDimension],
    kz: NumberArray[OneDimension],
) -> Number:
    """
    Finds the transmissibility of one side of a bridge.

    It is the half-transmissibility of the active cell towards its face, scaled by the ratio of
    the final transmissibility of the face to the one the geometry alone gives, and by the share
    of the face that the bridge covers.

    :param face: The face of the side.
    :param cell: The active cell of the side.
    :param removed_cell: The removed cell on the other side of the face.
    :param overlap: The area that both faces of the bridge share.
    :param interior_transmissibility: The final transmissibility of the face.
    :param uses_side_offsets: See `get_half_transmissibility`.
    :param face_cell_indices: See `get_half_transmissibility`.
    :param face_areas: See `get_half_transmissibility`.
    :param face_unit_normals: See `get_half_transmissibility`.
    :param face_side_offsets: See `get_half_transmissibility`.
    :param face_centroids: See `get_half_transmissibility`.
    :param cell_centroids: See `get_half_transmissibility`.
    :param kx: Effective permeability of every cell along `i`.
    :param ky: Effective permeability of every cell along `j`.
    :param kz: Effective permeability of every cell along `k`.
    :returns: The transmissibility of the side, zero when the face has none to give.
    """
    kept = get_half_transmissibility(
        face=face,
        cell=cell,
        uses_side_offsets=uses_side_offsets,
        face_cell_indices=face_cell_indices,
        face_areas=face_areas,
        face_unit_normals=face_unit_normals,
        face_side_offsets=face_side_offsets,
        face_centroids=face_centroids,
        cell_centroids=cell_centroids,
        kx=kx,
        ky=ky,
        kz=kz,
    )
    gone = get_half_transmissibility(
        face=face,
        cell=removed_cell,
        uses_side_offsets=uses_side_offsets,
        face_cell_indices=face_cell_indices,
        face_areas=face_areas,
        face_unit_normals=face_unit_normals,
        face_side_offsets=face_side_offsets,
        face_centroids=face_centroids,
        cell_centroids=cell_centroids,
        kx=kx,
        ky=ky,
        kz=kz,
    )
    both = kept + gone
    if both <= 0.0:
        return 0.0

    geometric = kept * gone / both
    if geometric <= 0.0:
        return 0.0
    ratio = interior_transmissibility / geometric
    return kept * ratio * overlap / face_areas[face]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def get_bridge_transmissibilities(
    top: IntArray[OneDimension],
    bottom: IntArray[OneDimension],
    first_face: IntArray[OneDimension],
    last_face: IntArray[OneDimension],
    first_removed: IntArray[OneDimension],
    last_removed: IntArray[OneDimension],
    face_slot: IntArray[OneDimension],
    interior: NumberArray[OneDimension],
    uses_side_offsets: Boolean,
    face_cell_indices: IntArray[TwoDimensions],
    face_areas: NumberArray[OneDimension],
    face_unit_normals: NumberArray[TwoDimensions],
    face_side_offsets: NumberArray[ThreeDimensions],
    face_centroids: NumberArray[TwoDimensions],
    cell_centroids: NumberArray[TwoDimensions],
    kx: NumberArray[OneDimension],
    ky: NumberArray[OneDimension],
    kz: NumberArray[OneDimension],
    series: NumberArray[OneDimension],
) -> None:
    """
    Finds the transmissibility of each bridge: its two sides joined in series.

    :param top: The cell above each bridge.
    :param bottom: The cell below each bridge.
    :param first_face: The face below `top`.
    :param last_face: The face above `bottom`.
    :param first_removed: The removed cell below `top`.
    :param last_removed: The removed cell above `bottom`.
    :param face_slot: The slot of each face among the interior faces, `-1` for any other.
    :param interior: The final transmissibility of each interior face.
    :param uses_side_offsets: See `get_half_transmissibility`.
    :param face_cell_indices: See `get_half_transmissibility`.
    :param face_areas: See `get_half_transmissibility`.
    :param face_unit_normals: See `get_half_transmissibility`.
    :param face_side_offsets: See `get_half_transmissibility`.
    :param face_centroids: See `get_half_transmissibility`.
    :param cell_centroids: See `get_half_transmissibility`.
    :param kx: Effective permeability of every cell along `i`.
    :param ky: Effective permeability of every cell along `j`.
    :param kz: Effective permeability of every cell along `k`.
    :param series: Filled with the transmissibility of each bridge, zero when it is unusable.
    """
    for entry in range(top.shape[0]):
        overlap = min(face_areas[first_face[entry]], face_areas[last_face[entry]])
        upper = get_bridge_side(
            face=first_face[entry],
            cell=top[entry],
            removed_cell=first_removed[entry],
            overlap=overlap,  # type: ignore[arg-type]
            interior_transmissibility=interior[face_slot[first_face[entry]]],  # type: ignore[arg-type]
            uses_side_offsets=uses_side_offsets,
            face_cell_indices=face_cell_indices,
            face_areas=face_areas,
            face_unit_normals=face_unit_normals,
            face_side_offsets=face_side_offsets,
            face_centroids=face_centroids,
            cell_centroids=cell_centroids,
            kx=kx,
            ky=ky,
            kz=kz,
        )
        lower = get_bridge_side(
            face=last_face[entry],
            cell=bottom[entry],
            removed_cell=last_removed[entry],
            overlap=overlap,  # type: ignore[arg-type]
            interior_transmissibility=interior[face_slot[last_face[entry]]],  # type: ignore[arg-type]
            uses_side_offsets=uses_side_offsets,
            face_cell_indices=face_cell_indices,
            face_areas=face_areas,
            face_unit_normals=face_unit_normals,
            face_side_offsets=face_side_offsets,
            face_centroids=face_centroids,
            cell_centroids=cell_centroids,
            kx=kx,
            ky=ky,
            kz=kz,
        )
        if upper > 0.0 and lower > 0.0:
            series[entry] = upper * lower / (upper + lower)
        else:
            series[entry] = 0.0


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

    faces_all = np.asarray(grid.interior_face_indices, dtype=np.int64)
    below_face = np.empty(n_cells, dtype=np.int64)
    face_lower_cell = np.empty(grid.n_faces, dtype=np.int64)
    find_faces_below(
        faces=faces_all,  # type: ignore[arg-type]
        face_cell_indices=np.asarray(grid.face_cell_indices),  # type: ignore[arg-type]
        face_areas=np.asarray(grid.face_areas, dtype=np.float64),  # type: ignore[arg-type]
        layer=dimensions.nx * dimensions.ny,
        below_face=below_face,
        face_lower_cell=face_lower_cell,
    )
    below_cell = np.where(below_face >= 0, face_lower_cell[np.maximum(below_face, 0)], -1)

    # Walk down from each active cell whose face below leads to a removed cell
    starts = np.flatnonzero(active_mask & (below_face >= 0))
    starts = starts[removed[below_cell[starts]]]
    if len(starts) == 0:
        return None
    last_face = np.empty(len(starts), dtype=np.int64)
    bottom = np.empty(len(starts), dtype=np.int64)
    last_removed = np.empty(len(starts), dtype=np.int64)
    walk_down_removed_cells(
        starts=starts,  # type: ignore[arg-type]
        below_face=below_face,
        below_cell=below_cell,  # type: ignore[arg-type]
        face_lower_cell=face_lower_cell,
        active_mask=active_mask,
        removed=removed,  # type: ignore[arg-type]
        bottom=bottom,
        last_face=last_face,
        last_removed=last_removed,
    )

    joined = bottom >= 0
    if not joined.any():
        return None
    top, bottom = starts[joined], bottom[joined]
    first_face, last_face = below_face[top], last_face[joined]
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
    uses_side_offsets = grid.face_side_offsets is not None and len(grid.face_side_offsets) > 0
    empty_two = np.empty((0, 3), dtype=np.float64)
    series = np.empty(len(top), dtype=np.float64)
    get_bridge_transmissibilities(
        top=top,  # type: ignore[arg-type]
        bottom=bottom,  # type: ignore[arg-type]
        first_face=first_face,  # type: ignore[arg-type]
        last_face=last_face,  # type: ignore[arg-type]
        first_removed=first_removed,  # type: ignore[arg-type]
        last_removed=last_removed,  # type: ignore[arg-type]
        face_slot=slot,  # type: ignore[arg-type]
        interior=interior,  # type: ignore[arg-type]
        uses_side_offsets=uses_side_offsets,  # type: ignore[arg-type]
        face_cell_indices=np.asarray(grid.face_cell_indices),  # type: ignore[arg-type]
        face_areas=np.asarray(grid.face_areas, dtype=np.float64),  # type: ignore[arg-type]
        face_unit_normals=np.asarray(grid.face_unit_normals, dtype=np.float64),  # type: ignore[arg-type]
        face_side_offsets=(  # type: ignore[arg-type]
            np.asarray(grid.face_side_offsets, dtype=np.float64)
            if uses_side_offsets
            else np.empty((0, 2, 3), dtype=np.float64)
        ),
        face_centroids=empty_two
        if uses_side_offsets
        else np.asarray(grid.face_centroids, dtype=np.float64),  # type: ignore[arg-type]
        cell_centroids=empty_two
        if uses_side_offsets
        else np.asarray(grid.cell_centroids, dtype=np.float64),  # type: ignore[arg-type]
        kx=np.ascontiguousarray(kx, dtype=np.float64),  # type: ignore[arg-type]
        ky=np.ascontiguousarray(ky, dtype=np.float64),  # type: ignore[arg-type]
        kz=np.ascontiguousarray(kz, dtype=np.float64),  # type: ignore[arg-type]
        series=series,
    )
    usable = series > 0.0
    if not usable.any():
        return None
    return Bridges(owners=top[usable], neighbours=bottom[usable], transmissibility=series[usable])  # type: ignore[arg-type]
