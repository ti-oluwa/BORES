import typing
import warnings

import numpy as np
import numpy.typing as npt

from bores.datastructures import GridDimensions, MapAxes
from bores.errors import ValidationError
from bores.grids.base import ConnectionType, Grid
from bores.grids.factories.base import (
    VALID_FAULT_FACE_DIRECTIONS,
    FaultRecord,
    VertexCoordinates,
    map_xy_to_map_space,
    validate_map_axes,
)
from bores.schedule.changes import list_names
from bores.types import (
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    TwoDimensions,
    UnitSystem,
)

__all__ = ["make_cartesian_grid"]


def make_cartesian_grid(
    *,
    nx: Integer | None = None,
    ny: Integer | None = None,
    nz: Integer | None = None,
    dx: NumberOrArray[OneDimension] = 1.0,
    dy: NumberOrArray[OneDimension] = 1.0,
    dz: NumberOrArray[OneDimension] = 1.0,
    origin: tuple[Number, Number, Number] = (0.0, 0.0, 0.0),
    unit_system: UnitSystem = UnitSystem.FIELD,
    metadata: typing.Mapping[str, typing.Any] | None = None,
    map_axes: MapAxes | None = None,
    apply_map_axes: bool = True,
    fault_records: typing.Sequence[FaultRecord] | None = None,
    fault_transmissibility_multipliers: typing.Mapping[str, Number] | None = None,
    nnc_cell_indices: IntArray[TwoDimensions] | None = None,
    nnc_transmissibilities: NumberArray[OneDimension] | None = None,
    positive_x_transmissibility_multipliers: NumberArray[OneDimension] | None = None,
    negative_x_transmissibility_multipliers: NumberArray[OneDimension] | None = None,
    positive_y_transmissibility_multipliers: NumberArray[OneDimension] | None = None,
    negative_y_transmissibility_multipliers: NumberArray[OneDimension] | None = None,
    positive_z_transmissibility_multipliers: NumberArray[OneDimension] | None = None,
    negative_z_transmissibility_multipliers: NumberArray[OneDimension] | None = None,
) -> Grid:
    """
    Builds an axis-aligned structured Cartesian hexahedral grid.

    Supports scalar (uniform) or array (variable) spacing in each direction.
    Cell counts `nx`, `ny`, `nz` may be inferred from array-valued spacing.

    Fault records whose IJK range resolves to cell pairs sharing no geometric
    face (e.g. boundary cells) are skipped.

    :param nx: Number of cells in x.
    :param ny: Number of cells in y.
    :param nz: Number of cells in z (positive downward).
    :param dx: Cell width(s) in x. Scalar = uniform; 1-D array = variable.
    :param dy: Cell width(s) in y.
    :param dz: Cell thickness(es) in z.
    :param origin: `(x0, y0, z0)` coordinate of the grid origin, in local
        (pre-`MAPAXES`) space.
    :param unit_system: Declared unit system.
    :param metadata: Optional metadata dictionary.
    :param map_axes: `MAPAXES` to apply to the generated vertices before
        returning the `Grid`. Falls back to `metadata['map_axes']` when
        `None`. Unlike the corner-point factory, this rotates the *entire*
        `(nx+1)*(ny+1)*(nz+1)` vertex array, not just an origin - a
        non-axis-aligngap_mode `max_empty_gap` pinchout_optioned rotation means the cells are no longer axis-
        aligned boxes in map space, so there's no cheaper equivalent here. Axes that point
        the way a deck usually has them (Y towards the south) mirror the grid, and the faces are
        wound the other way to keep their normals outward. Axes that are not perpendicular raise
        `ValidationError`, since they would shear the cells.
        `Grid`'s own geometry computation (face areas, normals, volumes)
        doesn't assume axis alignment, so this is still safe; only GRDECL
        re-export (`dump_grdecl`) needs to know to undo it - see
        `bores.grids.io.grdecl._local_cartesian_cell_bounds`.
    :param apply_map_axes: When `True` (the default) and a `map_axes` is
        resolved (from this parameter or `metadata`), vertices are rotated/
        translated into map space before the `Grid` is returned. Set
        `False` to keep the grid in local space - the resolved `map_axes`
        is still stored on `grid.metadata` either way.
    :param fault_records: `FaultRecord` objects from `FAULTS` keyword.
    :param fault_transmissibility_multipliers: `{name: multiplier}` from `MULTFLT`.
    :param positive_x_transmissibility_multipliers: Per-cell MULTX.
    :param negative_x_transmissibility_multipliers: Per-cell MULTX-.
    :param positive_y_transmissibility_multipliers: Per-cell MULTY.
    :param negative_y_transmissibility_multipliers: Per-cell MULTY-.
    :param positive_z_transmissibility_multipliers: Per-cell MULTZ.
    :param negative_z_transmissibility_multipliers: Per-cell MULTZ-.
    :param nnc_cell_indices: Shape `(n_nnc, 2)` user-declared NNC pairs.
    :param nnc_transmissibilities: Shape `(n_nnc,)` flow transmissibility of each NNC pair.
        Required with `nnc_cell_indices`.
    :returns: Fully initialised `Grid`.
    :raises ValidationError: If spacing or NNC arrays are inconsistent.
    """
    if nnc_transmissibilities is not None and nnc_cell_indices is None:
        raise ValidationError("`nnc_transmissibilities` was given without `nnc_cell_indices`.")
    if (
        nnc_cell_indices is not None
        and len(nnc_cell_indices) > 0
        and nnc_transmissibilities is None
    ):
        raise ValidationError("`nnc_cell_indices` was given without `nnc_transmissibilities`.")
    if nnc_cell_indices is not None and nnc_transmissibilities is not None:
        if len(nnc_cell_indices) != len(nnc_transmissibilities):
            raise ValidationError(
                f"nnc_cell_indices has {len(nnc_cell_indices)} rows but "
                f"nnc_transmissibilities has {len(nnc_transmissibilities)} entries."
            )

    dx, dy, dz = resolve_spacing(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz)
    nx = len(dx)
    ny = len(dy)
    nz = len(dz)

    vertex_coordinates = build_vertex_coordinates(dx=dx, dy=dy, dz=dz, origin=origin)

    resolved_map_axes = map_axes if map_axes is not None else (metadata or {}).get("map_axes")
    if resolved_map_axes is not None:
        # `MAPUNITS` (map_axes' own unit_system) can differ from GRIDUNIT
        # (this grid's unit_system) so we normalise once, upfront, so both the
        # applied transform and the stored metadata are self-consistent.
        resolved_map_axes = resolved_map_axes.convert(unit_system)

    if resolved_map_axes is not None and apply_map_axes:
        validate_map_axes(resolved_map_axes)
        vertex_coordinates = vertex_coordinates.copy()
        vertex_coordinates[:, :2] = map_xy_to_map_space(
            xy=vertex_coordinates[:, :2],  # type: ignore[arg-type]
            map_axes=resolved_map_axes,
        )

    if resolved_map_axes is not None:
        # Keep grid.metadata['map_axes'] consistent with whatever was
        # actually resolved above, even if an explicit `map_axes` argument
        # differed from (or `metadata` didn't yet have) one.
        metadata = {**(metadata or {}), "map_axes": resolved_map_axes}

    face_vertex_indices, face_vertex_offsets, face_cell_indices = build_face_arrays(
        nx=nx, ny=ny, nz=nz
    )
    mirrored = (
        resolved_map_axes is not None
        and apply_map_axes
        and np.linalg.det(resolved_map_axes.rotation_matrix) < 0
    )
    metadata = {**(metadata or {}), "mirrored_frame": mirrored}
    if mirrored:
        # A reflection reverses handedness, so every face must be wound the other way round for
        # its normal to point outward. Every face of a Cartesian grid has four vertices.
        face_vertex_indices = np.ascontiguousarray(
            face_vertex_indices.reshape(-1, 4)[:, ::-1]
        ).ravel()

    n_x_faces = (nx + 1) * ny * nz
    n_y_faces = nx * (ny + 1) * nz

    face_connection_types = np.where(
        (face_cell_indices[:, 0] >= 0) & (face_cell_indices[:, 1] >= 0),
        int(ConnectionType.INTERIOR_FACE),
        int(ConnectionType.BOUNDARY_FACE),
    ).astype(np.int8)

    fault_face_indices: dict[str, IntArray[OneDimension]] | None = None
    if fault_records:
        fault_face_indices = resolve_fault_face_indices(
            fault_records=fault_records,
            nx=nx,
            ny=ny,
            nz=nz,
            n_x_faces=n_x_faces,
            n_y_faces=n_y_faces,
        )
        for face_indices in fault_face_indices.values():
            boundary_fault_mask = (face_cell_indices[face_indices, 0] < 0) | (
                face_cell_indices[face_indices, 1] < 0
            )
            boundary_fault_faces = face_indices[boundary_fault_mask]
            interior_fault_faces = face_indices[~boundary_fault_mask]

            face_connection_types[interior_fault_faces] = int(ConnectionType.INTERIOR_FAULT_FACE)
            face_connection_types[boundary_fault_faces] = int(ConnectionType.BOUNDARY_FAULT_FACE)

    nnc_pairs = (
        np.asarray(nnc_cell_indices, dtype=np.int32).reshape(-1, 2)
        if nnc_cell_indices is not None and len(nnc_cell_indices) > 0
        else None
    )
    nnc_flow_transmissibilities = (
        np.asarray(nnc_transmissibilities, dtype=np.float64)
        if nnc_pairs is not None and nnc_transmissibilities is not None
        else None
    )

    return Grid(
        vertex_coordinates=vertex_coordinates.astype(np.float64, copy=False),
        face_vertex_indices=face_vertex_indices,
        face_vertex_offsets=face_vertex_offsets,
        face_cell_indices=face_cell_indices,
        unit_system=unit_system,
        dimensions=GridDimensions(nx, ny, nz),
        metadata=metadata,
        face_connection_types=face_connection_types,  # type: ignore[arg-type]
        nnc_cell_indices=nnc_pairs,  # type: ignore[arg-type]
        nnc_transmissibilities=nnc_flow_transmissibilities,  # type: ignore[arg-type]
        fault_face_indices=fault_face_indices,
        fault_transmissibility_multipliers=(
            dict(fault_transmissibility_multipliers)
            if fault_transmissibility_multipliers is not None
            else None
        ),
        positive_x_transmissibility_multipliers=positive_x_transmissibility_multipliers,
        negative_x_transmissibility_multipliers=negative_x_transmissibility_multipliers,
        positive_y_transmissibility_multipliers=positive_y_transmissibility_multipliers,
        negative_y_transmissibility_multipliers=negative_y_transmissibility_multipliers,
        positive_z_transmissibility_multipliers=positive_z_transmissibility_multipliers,
        negative_z_transmissibility_multipliers=negative_z_transmissibility_multipliers,
    )


def resolve_fault_face_indices(
    fault_records: typing.Sequence[FaultRecord],
    nx: Integer,
    ny: Integer,
    nz: Integer,
    n_x_faces: Integer,
    n_y_faces: Integer,
) -> dict[str, IntArray[OneDimension]]:
    """
    Resolves `FaultRecord` IJK ranges to Cartesian face index arrays.

    The Cartesian face layout (from `build_face_arrays`):

    - X-normal faces (count `(nx+1)*ny*nz`): face at plane `i_plane`,
      cell `(j, k)` -> global index `i_plane * ny * nz + j * nz + k`.
    - Y-normal faces (count `nx*(ny+1)*nz`, offset `n_x_faces`):
      `n_x_faces + i * (ny+1) * nz + j_plane * nz + k`.
    - Z-normal faces (count `nx*ny*(nz+1)`, offset `n_x_faces + n_y_faces`):
      `n_x_faces + n_y_faces + i * ny * (nz+1) + j * (nz+1) + k_plane`.

    `X`, `Y` and `Z` select the face on the positive side of each cell in the
    record's range; `X-`, `Y-` and `Z-` select the face on its negative side.
    Faces on the outer edge of the grid have no neighbour and are skipped.

    :param fault_records: Sequence of `FaultRecord`.
    :param nx: Grid dimension x.
    :param ny: Grid dimension y.
    :param nz: Grid dimension z.
    :param n_x_faces: Total X-normal face count.
    :param n_y_faces: Total Y-normal face count.
    :returns: Mapping from fault name to the indices of its faces.
    """
    result: dict[str, list[int]] = {}
    unrecognised: list[str] = []

    for record in fault_records:
        face_dir = record.face_direction.upper()
        if face_dir not in VALID_FAULT_FACE_DIRECTIONS:
            unrecognised.append(f"{record.name!r} ({record.face_direction!r})")
            continue

        negative = face_dir.endswith("-")
        i_range = np.arange(max(record.i1 - 1, 0), min(record.i2, nx), dtype=np.int64)
        j_range = np.arange(max(record.j1 - 1, 0), min(record.j2, ny), dtype=np.int64)
        k_range = np.arange(max(record.k1 - 1, 0), min(record.k2, nz), dtype=np.int64)
        if i_range.size == 0 or j_range.size == 0 or k_range.size == 0:
            continue

        ii, jj, kk = (
            axis.ravel() for axis in np.meshgrid(i_range, j_range, k_range, indexing="ij")
        )
        axis_letter = face_dir[0]
        if axis_letter == "X":
            plane = ii if negative else ii + 1
            is_interior = (plane >= 1) & (plane <= nx - 1)
            global_faces = plane * ny * nz + jj * nz + kk
        elif axis_letter == "Y":
            plane = jj if negative else jj + 1
            is_interior = (plane >= 1) & (plane <= ny - 1)
            global_faces = n_x_faces + ii * (ny + 1) * nz + plane * nz + kk
        else:
            plane = kk if negative else kk + 1
            is_interior = (plane >= 1) & (plane <= nz - 1)
            global_faces = n_x_faces + n_y_faces + ii * ny * (nz + 1) + jj * (nz + 1) + plane

        face_indices: list[int] = global_faces[is_interior].tolist()

        if face_indices:
            existing = result.get(record.name)
            if existing is not None:
                existing.extend(face_indices)
            else:
                result[record.name] = face_indices

    if unrecognised:
        warnings.warn(
            f"{len(unrecognised)} fault record(s) have an unrecognised face direction and are "
            f"skipped: {list_names(unrecognised)}. Valid: {sorted(VALID_FAULT_FACE_DIRECTIONS)}.",
            stacklevel=4,
        )

    return {
        name: typing.cast("IntArray[OneDimension]", np.sort(np.asarray(idxs, dtype=np.int32)))
        for name, idxs in result.items()
    }


def resolve_spacing(
    nx: Integer | None,
    ny: Integer | None,
    nz: Integer | None,
    dx: NumberOrArray[OneDimension],
    dy: NumberOrArray[OneDimension],
    dz: NumberOrArray[OneDimension],
) -> tuple[
    FloatArray[OneDimension],
    FloatArray[OneDimension],
    FloatArray[OneDimension],
]:
    """
    Resolves scalar or array spacing arguments into 1-D float64 arrays.

    :param nx: Explicit x-cell count (or `None` to infer from `dx`).
    :param ny: Explicit y-cell count.
    :param nz: Explicit z-cell count.
    :param dx: Scalar or array x-spacing.
    :param dy: Scalar or array y-spacing.
    :param dz: Scalar or array z-spacing.
    :returns: Tuple of three 1-D float64 spacing arrays.
    :raises ValidationError: If counts cannot be determined or spacings <= 0.
    """

    def to_array(
        value: NumberOrArray[OneDimension],
        count: Integer | None,
        axis: str,
    ) -> FloatArray[OneDimension]:
        array = np.atleast_1d(value).astype(np.float64, copy=False).ravel()
        if array.size == 1:
            if count is None:
                raise ValidationError(f"n{axis} must be provided when d{axis} is a scalar.")
            array = np.full(count, array[0])
        elif count is not None and len(array) != count:
            raise ValidationError(
                f"Length of d{axis} array ({len(array)}) does not match n{axis}={count}."
            )
        if np.any(array <= 0.0):
            raise ValidationError(
                f"All d{axis} values must be strictly positive; got min={array.min():.6g}."
            )
        return array

    return (
        to_array(dx, nx, "x"),
        to_array(dy, ny, "y"),
        to_array(dz, nz, "z"),
    )


def build_vertex_coordinates(
    dx: FloatArray[OneDimension],
    dy: FloatArray[OneDimension],
    dz: FloatArray[OneDimension],
    origin: tuple[Number, Number, Number],
) -> VertexCoordinates:
    """
    Builds the `(n_vertices, 3)` vertex coordinate array via meshgrid.

    :param dx: 1-D array of x-direction cell widths.
    :param dy: 1-D array of y-direction cell widths.
    :param dz: 1-D array of z-direction cell thicknesses.
    :param origin: `(x0, y0, z0)` grid origin.
    :returns: Shape `((nx+1)*(ny+1)*(nz+1), 3)` float64 array.
    """
    x_nodes = origin[0] + np.concatenate([[0.0], np.cumsum(dx)])
    y_nodes = origin[1] + np.concatenate([[0.0], np.cumsum(dy)])
    z_nodes = origin[2] + np.concatenate([[0.0], np.cumsum(dz)])

    xx, yy, zz = np.meshgrid(x_nodes, y_nodes, z_nodes, indexing="ij")
    return typing.cast(
        VertexCoordinates,
        np.column_stack([
            xx.ravel(order="F"),
            yy.ravel(order="F"),
            zz.ravel(order="F"),
        ]),
    )


def build_face_arrays(
    nx: Integer, ny: Integer, nz: Integer
) -> tuple[
    IntArray[OneDimension],
    IntArray[OneDimension],
    IntArray[TwoDimensions],
]:
    """
    Builds face connectivity arrays for a structured Cartesian grid.

    Face winding conventions (CCW from owner = lower-index side):

    - X-normal: `(i,j,k) -> (i,j+1,k) -> (i,j+1,k+1) -> (i,j,k+1)`
    - Y-normal: `(i,j,k) -> (i,j,k+1) -> (i+1,j,k+1) -> (i+1,j,k)`
    - Z-normal: `(i,j,k) -> (i+1,j,k) -> (i+1,j+1,k) -> (i,j+1,k)`

    :param nx: Number of cells in x.
    :param ny: Number of cells in y.
    :param nz: Number of cells in z.
    :returns: Tuple `(face_vertex_indices, face_vertex_offsets, face_cell_indices)`.
    """
    stride_j = nx + 1
    stride_k = (nx + 1) * (ny + 1)
    cell_stride_j = nx
    cell_stride_k = nx * ny

    face_vertex_indices_parts: list[npt.NDArray[np.int32]] = []
    face_cell_indices_parts: list[npt.NDArray[np.int32]] = []

    i_planes = np.arange(nx + 1, dtype=np.int32)
    j_cells = np.arange(ny, dtype=np.int32)
    k_cells = np.arange(nz, dtype=np.int32)
    ii_x, jj_x, kk_x = np.meshgrid(i_planes, j_cells, k_cells, indexing="ij")
    ii_x = ii_x.ravel()
    jj_x = jj_x.ravel()
    kk_x = kk_x.ravel()

    v0_x = ii_x + jj_x * stride_j + kk_x * stride_k
    v1_x = ii_x + (jj_x + 1) * stride_j + kk_x * stride_k
    v2_x = ii_x + (jj_x + 1) * stride_j + (kk_x + 1) * stride_k
    v3_x = ii_x + jj_x * stride_j + (kk_x + 1) * stride_k
    nx_faces = len(ii_x)
    face_vertex_indices_parts.append(
        np.column_stack([v0_x, v1_x, v2_x, v3_x]).astype(np.int32, copy=False).ravel()
    )
    owner_x = np.where(
        ii_x > 0, (ii_x - 1) + jj_x * cell_stride_j + kk_x * cell_stride_k, -1
    ).astype(np.int32, copy=False)
    neighbour_x = np.where(
        ii_x < nx, ii_x + jj_x * cell_stride_j + kk_x * cell_stride_k, -1
    ).astype(np.int32, copy=False)
    face_cell_indices_parts.append(
        np.column_stack([owner_x, neighbour_x]).astype(np.int32, copy=False)
    )

    i_cells_y = np.arange(nx, dtype=np.int32)
    j_planes = np.arange(ny + 1, dtype=np.int32)
    k_cells_y = np.arange(nz, dtype=np.int32)
    ii_y, jj_y, kk_y = np.meshgrid(i_cells_y, j_planes, k_cells_y, indexing="ij")
    ii_y = ii_y.ravel()
    jj_y = jj_y.ravel()
    kk_y = kk_y.ravel()

    v0_y = ii_y + jj_y * stride_j + kk_y * stride_k
    v1_y = ii_y + jj_y * stride_j + (kk_y + 1) * stride_k
    v2_y = (ii_y + 1) + jj_y * stride_j + (kk_y + 1) * stride_k
    v3_y = (ii_y + 1) + jj_y * stride_j + kk_y * stride_k
    face_vertex_indices_parts.append(
        np.column_stack([v0_y, v1_y, v2_y, v3_y]).astype(np.int32, copy=False).ravel()
    )
    owner_y = np.where(
        jj_y > 0, ii_y + (jj_y - 1) * cell_stride_j + kk_y * cell_stride_k, -1
    ).astype(np.int32, copy=False)
    neighbour_y = np.where(
        jj_y < ny, ii_y + jj_y * cell_stride_j + kk_y * cell_stride_k, -1
    ).astype(np.int32, copy=False)
    face_cell_indices_parts.append(
        np.column_stack([owner_y, neighbour_y]).astype(np.int32, copy=False)
    )

    i_cells_z = np.arange(nx, dtype=np.int32)
    j_cells_z = np.arange(ny, dtype=np.int32)
    k_planes = np.arange(nz + 1, dtype=np.int32)
    ii_z, jj_z, kk_z = np.meshgrid(i_cells_z, j_cells_z, k_planes, indexing="ij")
    ii_z = ii_z.ravel()
    jj_z = jj_z.ravel()
    kk_z = kk_z.ravel()

    v0_z = ii_z + jj_z * stride_j + kk_z * stride_k
    v1_z = (ii_z + 1) + jj_z * stride_j + kk_z * stride_k
    v2_z = (ii_z + 1) + (jj_z + 1) * stride_j + kk_z * stride_k
    v3_z = ii_z + (jj_z + 1) * stride_j + kk_z * stride_k
    face_vertex_indices_parts.append(
        np.column_stack([v0_z, v1_z, v2_z, v3_z]).astype(np.int32, copy=False).ravel()
    )
    owner_z = np.where(
        kk_z > 0, ii_z + jj_z * cell_stride_j + (kk_z - 1) * cell_stride_k, -1
    ).astype(np.int32, copy=False)
    neighbour_z = np.where(
        kk_z < nz, ii_z + jj_z * cell_stride_j + kk_z * cell_stride_k, -1
    ).astype(np.int32, copy=False)
    face_cell_indices_parts.append(
        np.column_stack([owner_z, neighbour_z]).astype(np.int32, copy=False)
    )

    all_face_vertices = np.concatenate(face_vertex_indices_parts)
    all_face_cell_indices = np.vstack(face_cell_indices_parts).astype(np.int32, copy=False)

    n_total_faces = nx_faces + len(ii_y) + len(ii_z)
    verts_per_face = 4
    face_vertex_offsets = np.arange(
        0, (n_total_faces + 1) * verts_per_face, verts_per_face, dtype=np.int32
    )
    return all_face_vertices, face_vertex_offsets, all_face_cell_indices  # type: ignore[return-value]
