"""Finding the cells a straight segment passes through, using each cell's own faces."""

import math

import numba
import numpy as np

from bores.constants import c
from bores.grids.base import Grid
from bores.grids.containment import contains_point, geometry_arrays
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "check_point_in_polygon_2d",
    "check_point_in_polygon_3d",
    "check_point_on_segment",
    "walk_segment_cells",
]


@numba.njit(cache=True)
def check_point_on_segment(
    px: Number,
    py: Number,
    x1: Number,
    y1: Number,
    x2: Number,
    y2: Number,
    tolerance: Number,
) -> Boolean:
    """
    Checks whether `(px, py)` lies on the segment `(x1, y1)` to `(x2, y2)`, within `tolerance`.

    :param px: x coordinate of the point.
    :param py: y coordinate of the point.
    :param x1: x coordinate of the segment's start.
    :param y1: y coordinate of the segment's start.
    :param x2: x coordinate of the segment's end.
    :param y2: y coordinate of the segment's end.
    :param tolerance: Distance from the segment within which the point counts as on it.
    :returns: `True` if the point is on the segment.
    """
    segment_length = math.hypot(x2 - x1, y2 - y1)
    if segment_length < tolerance:
        return math.hypot(px - x1, py - y1) < tolerance

    cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    if abs(cross) / segment_length > tolerance:
        return False
    dot = (px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)
    return -tolerance <= dot <= (segment_length**2 + tolerance)


@numba.njit(cache=True)
def check_point_in_indexed_polygon(
    x: Number,
    y: Number,
    u_axis: Integer,
    v_axis: Integer,
    vertex_indices: IntArray[OneDimension],
    vertex_coordinates: NumberArray[TwoDimensions],
    tolerance: Number,
) -> Boolean:
    """
    Tests with the even-odd rule whether a point is in a polygon on two chosen coordinate axes, counting a point on the
    polygon's boundary as inside.

    :param x: Coordinate of the point along `u_axis`.
    :param y: Coordinate of the point along `v_axis`.
    :param u_axis: Index of the coordinate that plays the part of `x`.
    :param v_axis: Index of the coordinate that plays the part of `y`.
    :param vertex_indices: Rows of `vertex_coordinates` that make up the polygon, in order.
    :param vertex_coordinates: Shape `(n_vertices, n_axes)` vertex positions.
    :param tolerance: Distance from the boundary within which a point counts as on it.
    :returns: `True` if the point is inside or on the boundary of the polygon.
    """
    count = vertex_indices.shape[0]
    inside = False
    previous = count - 1
    for current in range(count):
        xi = vertex_coordinates[vertex_indices[current], u_axis]
        yi = vertex_coordinates[vertex_indices[current], v_axis]
        xj = vertex_coordinates[vertex_indices[previous], u_axis]
        yj = vertex_coordinates[vertex_indices[previous], v_axis]
        if check_point_on_segment(x, y, xi, yi, xj, yj, tolerance):
            return True

        if (yi > y) != (yj > y):
            x_intersect = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_intersect:
                inside = not inside
        previous = current
    return inside


@numba.njit(cache=True)
def get_dominant_axis_of(nx: Number, ny: Number, nz: Number) -> Integer:
    """Returns the axis a normal is most aligned with, the lowest axis if several tie."""
    axis = 0
    largest = abs(nx)
    if abs(ny) > largest:
        axis = 1
        largest = abs(ny)
    if abs(nz) > largest:
        axis = 2
    return axis


@numba.njit(cache=True)
def check_point_in_polygon_2d(
    x: Number,
    y: Number,
    polygon_xy: NumberArray[TwoDimensions],
    tolerance: Number = 1e-9,
) -> Boolean:
    """
    Tests by even-odd ray casting whether a point is in a polygon, with a boundary tolerance so a point falling
    exactly on a shared cell face is counted as inside rather than dropped by roundoff.

    :param x: Query x-coordinate.
    :param y: Query y-coordinate.
    :param polygon_xy: Shape `(n, 2)` polygon vertices, in order.
    :param tolerance: Distance tolerance for the boundary case.
    :returns: `True` if `(x, y)` is inside or on the boundary of the polygon.
    """
    return check_point_in_indexed_polygon(
        x=x,
        y=y,
        u_axis=0,
        v_axis=1,
        vertex_indices=np.arange(polygon_xy.shape[0]),
        vertex_coordinates=polygon_xy,
        tolerance=tolerance,
    )


@numba.njit(cache=True)
def check_point_in_polygon_3d(
    point: tuple[Number, Number, Number],
    polygon_xyz: NumberArray[TwoDimensions],
    normal: NumberArray[OneDimension],
    tolerance: Number = 1e-9,
) -> Boolean:
    """
    Returns point-in-polygon test for a planar polygon in 3-D, given a point already known to lie on (or
    very near) the polygon's plane.

    Both are projected onto the pair of axes the normal is least aligned with, so a steeply tilted
    face keeps a usable area, and the 2-D test is run on that projection.

    :param point: 3-D point on the polygon's plane.
    :param polygon_xyz: Shape `(n, 3)` polygon vertices, in order.
    :param normal: The polygon's unit normal.
    :param tolerance: Distance tolerance for the boundary case.
    :returns: `True` if `point` is inside or on the boundary of the polygon.
    """
    dominant = get_dominant_axis_of(nx=normal[0], ny=normal[1], nz=normal[2])
    u_axis = 1 if dominant == 0 else 0
    v_axis = 1 if dominant == 2 else 2
    return check_point_in_indexed_polygon(
        x=point[u_axis],
        y=point[v_axis],
        u_axis=u_axis,
        v_axis=v_axis,
        vertex_indices=np.arange(polygon_xyz.shape[0]),
        vertex_coordinates=polygon_xyz,
        tolerance=tolerance,
    )


@numba.njit(cache=True)
def get_triangle_crossing(
    sx: Number,
    sy: Number,
    sz: Number,
    dx: Number,
    dy: Number,
    dz: Number,
    first: Integer,
    second: Integer,
    third: Integer,
    vertex_coordinates: NumberArray[TwoDimensions],
    parallel_tolerance: Number,
    edge_tolerance: Number,
) -> Number:
    """
    Returns where a segment crosses a triangle.

    :param sx: x coordinate of the segment's start.
    :param sy: y coordinate of the segment's start.
    :param sz: z coordinate of the segment's start.
    :param dx: x component of the segment's direction (end minus start).
    :param dy: y component of the segment's direction (end minus start).
    :param dz: z component of the segment's direction (end minus start).
    :param first: Row of `vertex_coordinates` of the triangle's first corner.
    :param second: Row of the second corner.
    :param third: Row of the third corner.
    :param vertex_coordinates: Shape `(n_vertices, 3)` vertex positions.
    :param parallel_tolerance: A segment is parallel to the triangle, and never crosses it, if the
        sine of the angle between them is no more than this.
    :param edge_tolerance: Fraction of the triangle's size by which a crossing may fall outside it
        and still count, so that a segment through an edge or a corner does not slip between the
        triangles that meet there.
    :returns: The parameter `t` of the crossing (`start + t * direction`), or `nan` if the segment
        is parallel to the triangle, passes beside it, or does not reach it.
    """
    ax = vertex_coordinates[first, 0]
    ay = vertex_coordinates[first, 1]
    az = vertex_coordinates[first, 2]
    bx = vertex_coordinates[second, 0] - ax
    by = vertex_coordinates[second, 1] - ay
    bz = vertex_coordinates[second, 2] - az
    cx = vertex_coordinates[third, 0] - ax
    cy = vertex_coordinates[third, 1] - ay
    cz = vertex_coordinates[third, 2] - az
    nx = by * cz - bz * cy
    ny = bz * cx - bx * cz
    nz = bx * cy - by * cx
    approach = -(nx * dx + ny * dy + nz * dz)
    scale = math.sqrt((nx * nx + ny * ny + nz * nz) * (dx * dx + dy * dy + dz * dz))
    if abs(approach) <= parallel_tolerance * scale:
        return np.nan

    ox = sx - ax
    oy = sy - ay
    oz = sz - az
    t = (nx * ox + ny * oy + nz * oz) / approach
    if t <= 0.0 or t >= 1.0:
        return np.nan

    # How far along the triangle's two sides from its first corner the crossing is
    ex = oy * dz - oz * dy
    ey = oz * dx - ox * dz
    ez = ox * dy - oy * dx
    u = (cx * ex + cy * ey + cz * ez) / approach
    v = -(bx * ex + by * ey + bz * ez) / approach
    if u < -edge_tolerance or v < -edge_tolerance or u + v > 1.0 + edge_tolerance:
        return np.nan
    return t


@numba.njit(cache=True)
def clip_segment_to_cells(
    sx: Number,
    sy: Number,
    sz: Number,
    dx: Number,
    dy: Number,
    dz: Number,
    candidates: IntArray[OneDimension],
    shortest_stretch: Number,
    tolerance: Number,
    cell_face_offsets: IntArray[OneDimension],
    cell_face_indices: IntArray[OneDimension],
    face_vertex_offsets: IntArray[OneDimension],
    face_vertex_indices: IntArray[OneDimension],
    vertex_coordinates: NumberArray[TwoDimensions],
    face_cell_indices: IntArray[TwoDimensions],
    face_unit_normals: NumberArray[TwoDimensions],
    cell_min_xyz: NumberArray[TwoDimensions],
    cell_max_xyz: NumberArray[TwoDimensions],
    parallel_tolerance: Number,
    edge_tolerance: Number,
) -> tuple[IntArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Finds the stretches of a segment that lie inside each of a set of cells.

    The segment is cut wherever it crosses a cell's surface, and a piece belongs to the cell if
    its middle is inside. An extra cut, such as the second one where the segment passes through
    an edge that two faces share, only splits a piece in two, and the parts are joined again.

    The surface is every face split into triangles that fan out from the face's first vertex, as
    in `bores.grids.containment`. The average plane of a warped face can be far from the face.

    :param sx: x coordinate of the segment's start.
    :param sy: y coordinate of the segment's start.
    :param sz: z coordinate of the segment's start.
    :param dx: x component of the segment's direction (end minus start).
    :param dy: y component of the segment's direction (end minus start).
    :param dz: z component of the segment's direction (end minus start).
    :param candidates: The cells to test.
    :param shortest_stretch: Pieces no longer than this are left out, as a fraction of the segment.
    :param tolerance: Distance from a cell's surface up to which a point counts as inside.
    :param cell_face_offsets: Offsets into `cell_face_indices` for each cell.
    :param cell_face_indices: The faces of every cell, one cell after another.
    :param face_vertex_offsets: Offsets into `face_vertex_indices` for each face.
    :param face_vertex_indices: The vertices of every face, one face after another.
    :param vertex_coordinates: Shape `(n_vertices, 3)` vertex positions.
    :param face_cell_indices: Shape `(n_faces, 2)` owner and neighbour of every face.
    :param face_unit_normals: Shape `(n_faces, 3)` unit normals pointing out of the owner.
    :param cell_min_xyz: Shape `(n_cells, 3)` lower corner of each cell's bounding box.
    :param cell_max_xyz: Shape `(n_cells, 3)` upper corner of each cell's bounding box.
    :param parallel_tolerance: A segment is parallel to a triangle, and never crosses it, if the
        sine of the angle between them is no more than this.
    :param edge_tolerance: Fraction of a triangle's size by which a crossing may fall outside it
        and still count.
    :returns: The cell of every stretch, in the order of `candidates`, with the parameter `t`
        (`start + t * direction`) at which the segment enters and leaves it.
    """
    cells = []
    entries = []
    exits = []
    for cell in candidates:
        cuts = [1.0]
        for slot in range(cell_face_offsets[cell], cell_face_offsets[cell + 1]):
            face = cell_face_indices[slot]
            first = face_vertex_offsets[face]
            for position in range(first + 1, face_vertex_offsets[face + 1] - 1):
                t = get_triangle_crossing(
                    sx=sx,
                    sy=sy,
                    sz=sz,
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    first=face_vertex_indices[first],  # type: ignore[arg-type]
                    second=face_vertex_indices[position],  # type: ignore[arg-type]
                    third=face_vertex_indices[position + 1],  # type: ignore[arg-type]
                    vertex_coordinates=vertex_coordinates,
                    parallel_tolerance=parallel_tolerance,
                    edge_tolerance=edge_tolerance,
                )
                if not np.isnan(t):
                    cuts.append(t)  # type: ignore[arg-type]

        cuts.sort()
        previous = 0.0
        is_inside = False
        for cut in cuts:
            if cut - previous <= shortest_stretch:
                continue
            middle = 0.5 * (previous + cut)
            was_inside = is_inside
            is_inside = contains_point(
                x=sx + middle * dx,
                y=sy + middle * dy,
                z=sz + middle * dz,
                cell=cell,
                tolerance=tolerance,
                cell_face_offsets=cell_face_offsets,
                cell_face_indices=cell_face_indices,
                face_vertex_offsets=face_vertex_offsets,
                face_vertex_indices=face_vertex_indices,
                vertex_coordinates=vertex_coordinates,
                face_cell_indices=face_cell_indices,
                face_unit_normals=face_unit_normals,
                cell_min_xyz=cell_min_xyz,
                cell_max_xyz=cell_max_xyz,
            )
            if is_inside and was_inside:
                exits[-1] = cut
            elif is_inside:
                cells.append(cell)
                entries.append(previous)
                exits.append(cut)
            previous = cut
    return (  # type: ignore[return-value]
        np.array(cells, dtype=np.int64),
        np.array(entries, dtype=np.float64),
        np.array(exits, dtype=np.float64),
    )


@numba.njit(cache=True)
def order_stretches(
    cells: IntArray[OneDimension],
    entries: NumberArray[OneDimension],
    exits: NumberArray[OneDimension],
    shortest_stretch: Number,
) -> tuple[IntArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Puts the stretches of a segment inside its cells in order along it, with no overlaps.

    Two cells both claim a stretch that runs along the face between them, or is too short to say
    which side of it it is on. The one with the lower index gets it, so the answer does not depend
    on which way the segment runs.

    :param cells: The cell of every stretch.
    :param entries: Where the segment enters each of them.
    :param exits: Where it leaves them.
    :param shortest_stretch: Stretches no longer than this are left out.
    :returns: The cell, entry and exit of every stretch, in order along the segment.
    """
    cuts = np.sort(np.concatenate((entries, exits)))
    ordered_cells = np.empty(cuts.shape[0], dtype=np.int64)
    ordered_entries = np.empty(cuts.shape[0], dtype=np.float64)
    ordered_exits = np.empty(cuts.shape[0], dtype=np.float64)
    count = 0
    previous = cuts[0] if cuts.shape[0] > 0 else 0.0
    for position in range(1, cuts.shape[0]):
        cut = cuts[position]
        if cut - previous <= shortest_stretch:
            continue

        middle = 0.5 * (previous + cut)
        claiming = -1
        for stretch in range(cells.shape[0]):
            if entries[stretch] < middle < exits[stretch] and (
                claiming < 0 or cells[stretch] < claiming
            ):
                claiming = cells[stretch]

        if claiming >= 0:
            if (
                count > 0
                and ordered_cells[count - 1] == claiming
                and ordered_exits[count - 1] == previous
            ):
                ordered_exits[count - 1] = cut
            else:
                ordered_cells[count] = claiming
                ordered_entries[count] = previous
                ordered_exits[count] = cut
                count += 1
        previous = cut
    return (  # type: ignore[return-value]
        ordered_cells[:count].copy(),
        ordered_entries[:count].copy(),
        ordered_exits[:count].copy(),
    )


@numba.njit(cache=True)
def get_cells_near_segment(
    sx: Number,
    sy: Number,
    sz: Number,
    dx: Number,
    dy: Number,
    dz: Number,
    tolerance: Number,
    cell_face_offsets: IntArray[OneDimension],
    cell_min_xyz: NumberArray[TwoDimensions],
    cell_max_xyz: NumberArray[TwoDimensions],
) -> IntArray[OneDimension]:
    """
    Returns the cells whose bounding box touches the bounding box of a segment.

    A cell with no faces (an inactive or pinched-out cell) is left out.

    :param sx: x coordinate of the segment's start.
    :param sy: y coordinate of the segment's start.
    :param sz: z coordinate of the segment's start.
    :param dx: x component of the segment's direction (end minus start).
    :param dy: y component of the segment's direction (end minus start).
    :param dz: z component of the segment's direction (end minus start).
    :param tolerance: Distance by which the segment's box is made larger on every side.
    :param cell_face_offsets: Offsets into the faces of each cell.
    :param cell_min_xyz: Shape `(n_cells, 3)` lower corner of each cell's bounding box.
    :param cell_max_xyz: Shape `(n_cells, 3)` upper corner of each cell's bounding box.
    :returns: The cells, in increasing order.
    """
    low_x = min(sx, sx + dx) - tolerance
    low_y = min(sy, sy + dy) - tolerance
    low_z = min(sz, sz + dz) - tolerance
    high_x = max(sx, sx + dx) + tolerance
    high_y = max(sy, sy + dy) + tolerance
    high_z = max(sz, sz + dz) + tolerance
    near = np.empty(cell_min_xyz.shape[0], dtype=np.int64)
    count = 0
    for cell in range(cell_min_xyz.shape[0]):
        if (
            cell_min_xyz[cell, 0] <= high_x
            and cell_max_xyz[cell, 0] >= low_x
            and cell_min_xyz[cell, 1] <= high_y
            and cell_max_xyz[cell, 1] >= low_y
            and cell_min_xyz[cell, 2] <= high_z
            and cell_max_xyz[cell, 2] >= low_z
            and cell_face_offsets[cell + 1] > cell_face_offsets[cell]
        ):
            near[count] = cell
            count += 1
    return near[:count].copy()  # type: ignore[return-value]


@numba.njit(cache=True)
def walk_cells(
    sx: Number,
    sy: Number,
    sz: Number,
    dx: Number,
    dy: Number,
    dz: Number,
    tolerance: Number,
    cell_face_offsets: IntArray[OneDimension],
    cell_face_indices: IntArray[OneDimension],
    face_vertex_offsets: IntArray[OneDimension],
    face_vertex_indices: IntArray[OneDimension],
    vertex_coordinates: NumberArray[TwoDimensions],
    face_cell_indices: IntArray[TwoDimensions],
    face_unit_normals: NumberArray[TwoDimensions],
    cell_min_xyz: NumberArray[TwoDimensions],
    cell_max_xyz: NumberArray[TwoDimensions],
    parallel_tolerance: Number,
    edge_tolerance: Number,
    longest_ignored_fraction: Number,
) -> tuple[IntArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Finds the cells a segment passes through, in order, from the cells near it.

    :param sx: x coordinate of the segment's start.
    :param sy: y coordinate of the segment's start.
    :param sz: z coordinate of the segment's start.
    :param dx: x component of the segment's direction (end minus start).
    :param dy: y component of the segment's direction (end minus start).
    :param dz: z component of the segment's direction (end minus start).
    :param tolerance: Distance from a cell's surface up to which a point counts as inside.
    :param cell_face_offsets: Offsets into `cell_face_indices` for each cell.
    :param cell_face_indices: The faces of every cell, one cell after another.
    :param face_vertex_offsets: Offsets into `face_vertex_indices` for each face.
    :param face_vertex_indices: The vertices of every face, one face after another.
    :param vertex_coordinates: Shape `(n_vertices, 3)` vertex positions.
    :param face_cell_indices: Shape `(n_faces, 2)` owner and neighbour of every face.
    :param face_unit_normals: Shape `(n_faces, 3)` unit normals pointing out of the owner.
    :param cell_min_xyz: Shape `(n_cells, 3)` lower corner of each cell's bounding box.
    :param cell_max_xyz: Shape `(n_cells, 3)` upper corner of each cell's bounding box.
    :param parallel_tolerance: A segment is parallel to a triangle, and never crosses it, if the
        sine of the angle between them is no more than this.
    :param edge_tolerance: Fraction of a triangle's size by which a crossing may fall outside it
        and still count.
    :param longest_ignored_fraction: Most of the segment's length that a stretch inside a cell may
        be and still be ignored as roundoff.
    :returns: The cells passed through, in order, with the parameter `t`
        (`start + t * direction`) at which the segment enters and leaves each of them. Empty if
        the segment has no length.
    """
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length == 0.0:
        return (  # type: ignore[return-value]
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    candidates = get_cells_near_segment(
        sx=sx,
        sy=sy,
        sz=sz,
        dx=dx,
        dy=dy,
        dz=dz,
        tolerance=tolerance,
        cell_face_offsets=cell_face_offsets,
        cell_min_xyz=cell_min_xyz,
        cell_max_xyz=cell_max_xyz,
    )
    shortest_stretch = min(tolerance / length, longest_ignored_fraction)
    cells, entries, exits = clip_segment_to_cells(
        sx=sx,
        sy=sy,
        sz=sz,
        dx=dx,
        dy=dy,
        dz=dz,
        candidates=candidates,
        shortest_stretch=shortest_stretch,
        tolerance=tolerance,
        cell_face_offsets=cell_face_offsets,
        cell_face_indices=cell_face_indices,
        face_vertex_offsets=face_vertex_offsets,
        face_vertex_indices=face_vertex_indices,
        vertex_coordinates=vertex_coordinates,
        face_cell_indices=face_cell_indices,
        face_unit_normals=face_unit_normals,
        cell_min_xyz=cell_min_xyz,
        cell_max_xyz=cell_max_xyz,
        parallel_tolerance=parallel_tolerance,
        edge_tolerance=edge_tolerance,
    )
    return order_stretches(
        cells=cells, entries=entries, exits=exits, shortest_stretch=shortest_stretch
    )


def walk_segment_cells(
    grid: Grid,
    start: tuple[Number, Number, Number],
    end: tuple[Number, Number, Number],
) -> tuple[IntArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Finds the cells the straight segment from `start` to `end` passes through, in order.

    Every active cell whose bounding box the segment's own box touches is tested on its own, not
    reached from the cell before. So the segment may start outside the grid or on a face, pass
    exactly through an edge or a corner, and leave the active grid and enter it again. The
    stretches outside every active cell are left out.

    :param grid: The grid.
    :param start: Segment start point.
    :param end: Segment end point.
    :returns: The cells passed through, in order, with the fraction of the segment (`0` at
        `start`, `1` at `end`) at which it enters and leaves each of them. A cell the segment
        comes back to is there once for each time. Empty if the segment has no length.
    """
    return walk_cells(
        sx=start[0],
        sy=start[1],
        sz=start[2],
        dx=end[0] - start[0],
        dy=end[1] - start[1],
        dz=end[2] - start[2],
        tolerance=c.CELL_CONTAINMENT_TOLERANCE,
        parallel_tolerance=c.TRAVERSAL_PARALLEL_TOLERANCE,
        edge_tolerance=c.TRAVERSAL_EDGE_TOLERANCE,
        longest_ignored_fraction=c.TRAVERSAL_LONGEST_IGNORED_FRACTION,
        **geometry_arrays(grid),  # type: ignore[arg-type]
    )
