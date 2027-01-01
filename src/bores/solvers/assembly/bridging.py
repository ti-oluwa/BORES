"""
Connections across the cells that a minimum pore volume removes.

A cell whose pore volume is under the limit (`MINPORV`, `MINPV` or `MINPVV`) takes no part in the
flow. In a deck that asks for pinch-out connections (`PINCH` or `PINCHOUT`) it does not cut the
column: the cells above and below it are joined as if they were
neighbours, each with its half-transmissibility towards the face it shares with the removed cells,
as for a pinched-out cell. A column cut by cells that the grid itself gives no flow
(`ACTNUM` of zero, with a thickness) stays cut.

A bridge is a connection of its own, made as the deck's `PINCH` defaults say (`TOPBOT` and
`TOP`): the half-transmissibility of each of the two active cells towards the face it shares with
the removed cells, joined in series, and multiplied by what belongs to those two cells: `MULTZ` of
the upper, `MULTZ-` of the lower, `MULTREGT` between their regions, the `MULTFLT` of a fault on the
upper face and a `TRANZ` the deck gives the upper cell. Nothing of the removed cells takes part,
unless `PINCH` asks for `ALL` multipliers, when the smallest `MULTZ` of the upper and the removed
cells is taken.
"""

import typing

import numba
import numpy as np

from bores.grids.base import CellStatus, Grid
from bores.reservoir.model import Reservoir
from bores.reservoir.transmissibility.region_multipliers import apply_region_multipliers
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
from bores.units import get_darcy_flow_constant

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
    """
    for entry in range(starts.shape[0]):
        current = below_cell[starts[entry]]
        bottom[entry] = -1
        last_face[entry] = -1
        # A column of removed cells is at most as long as the grid is deep, and never loops
        while True:
            next_face = below_face[current]
            if next_face < 0:
                break

            next_cell = face_lower_cell[next_face]
            if active_mask[next_cell]:
                bottom[entry] = next_cell
                last_face[entry] = next_face
                break

            if not removed[next_cell]:
                break
            current = next_cell


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def get_bridge_transmissibilities(
    top: IntArray[OneDimension],
    bottom: IntArray[OneDimension],
    first_face: IntArray[OneDimension],
    last_face: IntArray[OneDimension],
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
    Finds the geometric transmissibility of each bridge: the half-transmissibility of each of its
    cells, over the share of the face that both cover, joined in series.

    :param top: The cell above each bridge.
    :param bottom: The cell below each bridge.
    :param first_face: The face below `top`.
    :param last_face: The face above `bottom`.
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
        upper = get_half_transmissibility(
            face=first_face[entry],
            cell=top[entry],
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
        lower = get_half_transmissibility(
            face=last_face[entry],
            cell=bottom[entry],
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
            upper *= overlap / face_areas[first_face[entry]]
            lower *= overlap / face_areas[last_face[entry]]
            series[entry] = upper * lower / (upper + lower)
        else:
            series[entry] = 0.0


def apply_bridge_multipliers(
    *,
    grid: Grid,
    reservoir: Reservoir,
    top: IntArray[OneDimension],
    bottom: IntArray[OneDimension],
    first_face: IntArray[OneDimension],
    series: NumberArray[OneDimension],
) -> None:
    """
    Multiplies the geometric transmissibility of the bridges by what the deck says of their cells,
    in place (see the module).

    :param grid: The grid, which has the directional and fault multipliers.
    :param reservoir: Supplies the regions and the transmissibility edits.
    :param top: The cell above each bridge.
    :param bottom: The cell below each bridge.
    :param first_face: The face below `top`.
    :param series: The geometric transmissibility of each bridge, changed in place.
    """
    layer = grid.dimensions.nx * grid.dimensions.ny  # type: ignore[union-attr]
    positive = grid.positive_z_transmissibility_multipliers
    if positive is not None:
        multiplier = np.asarray(positive, dtype=np.float64)[top]
        if (grid.metadata or {}).get("pinch_multz") == "ALL":
            # The smallest of the upper cell and of the cells removed below it
            cell = top + layer
            while (cell < bottom).any():
                inside = cell < bottom
                multiplier[inside] = np.minimum(multiplier[inside], positive[cell[inside]])
                cell = cell + layer
        series *= multiplier

    negative = grid.negative_z_transmissibility_multipliers
    if negative is not None:
        series *= negative[bottom]

    if grid.fault_face_indices and grid.fault_transmissibility_multipliers:
        for name, faces in grid.fault_face_indices.items():
            factor = grid.fault_transmissibility_multipliers.get(name, 1.0)
            if factor != 1.0:
                # A face listed twice is multiplied twice
                ordered = np.sort(faces)
                count = np.searchsorted(ordered, first_face, side="right") - np.searchsorted(
                    ordered, first_face, side="left"
                )
                series *= float(factor) ** count

    regions = reservoir.regions
    if regions is not None and regions.transmissibility_multipliers:
        # A bridge is a connection between cells that are no neighbours
        apply_region_multipliers(
            tables=regions.transmissibility_multipliers,
            regions=regions,
            interior_transmissibilities=np.empty(0, dtype=np.float64),
            interior_face_indices=np.empty(0, dtype=np.int64),
            face_cell_indices=np.asarray(grid.face_cell_indices),  # type: ignore[arg-type]
            face_unit_normals=np.asarray(grid.face_unit_normals),  # type: ignore[arg-type]
            nnc_transmissibilities=series,
            nnc_cell_indices=np.stack((top, bottom), axis=1),  # type: ignore[arg-type]
            dimensions=None,
        )

    edits = reservoir.rock.transmissibility_edits
    if edits is not None:
        if edits.z_multipliers is not None:
            series *= edits.z_multipliers[top]
        if edits.z_transmissibilities is not None:
            given = edits.z_transmissibilities[top]
            darcy_constant = get_darcy_flow_constant(reservoir.unit_system)
            series[:] = np.where(np.isnan(given), series, given / darcy_constant)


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
    walk_down_removed_cells(
        starts=starts,  # type: ignore[arg-type]
        below_face=below_face,
        below_cell=below_cell,  # type: ignore[arg-type]
        face_lower_cell=face_lower_cell,
        active_mask=active_mask,
        removed=removed,  # type: ignore[arg-type]
        bottom=bottom,
        last_face=last_face,
    )

    joined = bottom >= 0
    if not joined.any():
        return None
    top, bottom = starts[joined], bottom[joined]
    first_face, last_face = below_face[top], last_face[joined]

    rock = reservoir.rock
    permeability = rock.absolute_permeability
    ntg = np.asarray(rock.net_to_gross)
    kx = np.asarray(permeability.x) * ntg
    ky = np.asarray(permeability.y) * ntg
    kz = np.asarray(permeability.z)

    uses_side_offsets = grid.face_side_offsets is not None and len(grid.face_side_offsets) > 0
    empty_two = np.empty((0, 3), dtype=np.float64)
    series = np.empty(len(top), dtype=np.float64)
    get_bridge_transmissibilities(
        top=top,  # type: ignore[arg-type]
        bottom=bottom,  # type: ignore[arg-type]
        first_face=first_face,  # type: ignore[arg-type]
        last_face=last_face,  # type: ignore[arg-type]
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
    apply_bridge_multipliers(
        grid=grid,
        reservoir=reservoir,
        top=top,  # type: ignore[arg-type]
        bottom=bottom,  # type: ignore[arg-type]
        first_face=first_face,  # type: ignore[arg-type]
        series=series,
    )
    usable = series > 0.0
    if not usable.any():
        return None
    return Bridges(owners=top[usable], neighbours=bottom[usable], transmissibility=series[usable])  # type: ignore[arg-type]
