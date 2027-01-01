"""
`meshio` supported file formats' reader and writer.

The reader delegates cell-block assembly to `bores.grids.factories.polyhedral.make_polyhedral_grid` after
converting each `meshio` cell block to a `{"cell_type": ..., "connectivity": ...}` dict.

**Dependencies**:

`meshio` must be installed (`pip install meshio`).

**Files that name other files**: Abaqus, XDMF and MED files can name files beside them, which are
read too. `load_mesh` refuses those formats unless `allow_external_files=True`; pass it only for
meshes you trust.
"""

import os
import stat
import tempfile
import typing
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt

from bores.constants import c
from bores.files.names import to_path
from bores.types import IntArray, Integer, NumberArray, OneDimension, UnitSystem

try:
    import meshio  # type: ignore[import-untyped]

except ImportError as exc:
    raise ImportError(
        "The 'meshio' library is required for VTK / generic mesh IO. "
        "Install it with: pip install meshio"
    ) from exc


from bores.errors import GridExportError, GridImportError, UnsafeDataError
from bores.files.operations import atomic_write, read_regular_file
from bores.grids.base import CellStatus, Grid
from bores.grids.factories.polyhedral import make_polyhedral_grid
from bores.grids.io.vtu import (
    check_decompressed_size,
    dump_polyhedral,
    get_outward_face_loops,
    load_polyhedral,
)
from bores.serde.limits import MAXIMUM_ARRAY_BYTES
from bores.types import Boolean, PathOrStr, TextOrPath

__all__ = ["dump_mesh", "load_mesh"]


SELF_CONTAINED_FORMATS: frozenset[str] = frozenset({
    "vtk",
    "vtu",
    "gmsh",
    "medit",
    "ansys",
    "netgen",
    "nastran",
    "stl",
    "ply",
    "obj",
})
"""
`meshio` formats whose files hold the whole mesh. The others can name other files for the reader to
open: Abaqus follows `*INCLUDE`, XDMF reads the files its items name, TetGen reads the `.node` or
`.ele` file that matches the one it was given, and the formats built on HDF5 (MED, CGNS, H5M, HMF)
can link to other files. `load_mesh` reads them only with `allow_external_files=True`.
"""

# `meshio` cell type names that map to 3-D volumetric elements.
# 2-D surface elements (triangle, quad, …) are discarded during import.
VOLUMETRIC_CELL_TYPES: frozenset[str] = frozenset({
    "tetra",
    "hexahedron",
    "wedge",
    "pyramid",
    "tetra10",  # quadratic - treated as linear (first 4 nodes)
    "hexahedron20",  # quadratic - treated as linear (first 8 nodes)
})

# Map from `meshio` quadratic type to the linear equivalent and node count.
QUADRATIC_TO_LINEAR: dict[str, tuple[str, int]] = {
    "tetra10": ("tetra", 4),
    "hexahedron20": ("hexahedron", 8),
}


@typing.overload
def load_mesh(
    source: Path,
    *,
    file_format: str | None = ...,
    unit_system: UnitSystem | None = ...,
    metadata: typing.Mapping[str, typing.Any] | None = ...,
    allow_external_files: Boolean = ...,
    use_stored_geometry: Boolean = ...,
) -> Grid: ...
@typing.overload
def load_mesh(
    source: str,
    *,
    file_format: str | None = ...,
    unit_system: UnitSystem | None = ...,
    metadata: typing.Mapping[str, typing.Any] | None = ...,
    allow_external_files: Boolean = ...,
    use_stored_geometry: Boolean = ...,
) -> Grid: ...
@typing.overload
def load_mesh(
    source: bytes,
    *,
    file_format: str | None = ...,
    unit_system: UnitSystem | None = ...,
    metadata: typing.Mapping[str, typing.Any] | None = ...,
    allow_external_files: Boolean = ...,
    use_stored_geometry: Boolean = ...,
) -> Grid: ...


def load_mesh(
    source: TextOrPath,
    *,
    file_format: str | None = None,
    unit_system: UnitSystem | None = None,
    metadata: typing.Mapping[str, typing.Any] | None = None,
    allow_external_files: Boolean = False,
    use_stored_geometry: Boolean = True,
) -> Grid:
    """
    Loads any mesh format supported by `meshio` from a path or bytes.

    This is the most general import path. `meshio` supports over 20
    formats including Abaqus, Ansys, OpenFOAM, MEDIT, etc.

    :param source: Filesystem path (`pathlib.Path` or `str`)
        or raw file bytes (`bytes`).
    :param file_format: Explicit `meshio` format string (e.g.
        `"abaqus"`, `"medit"`). If `None`, `meshio` auto-detects
        from the file extension.
    :param unit_system: Unit system the mesh coordinates are expressed in (default `FIELD`).
    :param allow_external_files: Whether to read a format whose files can name other files, which
        the reader then opens (see `SELF_CONTAINED_FORMATS`). A file from someone else can name any
        file you can read, and what is in it goes into the mesh. Leave it `False` for such a file.
    :param use_stored_geometry: For a `.vtu` document of polyhedra, whether the cell volumes and
        centroids that a BORES export stores in it are used. Pass `False` for a document from
        someone else to compute them from the faces.
    :returns: A fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If the mesh cannot be read or contains no
        supported 3-D cells, a cell names a point the mesh does not have, the format is not one of
        `meshio`'s, or it is one that can name other files and `allow_external_files` is `False`.
    :raises UnsafeDataError: If the file is not a regular file, is larger than
        `c.MAXIMUM_MESH_BYTES`, or a compressed `.vtu` document expands to more than
        `MAXIMUM_ARRAY_BYTES`.
    :raises UnsupportedGridFormatError: If `meshio` is not installed or
        the format is not recognised.
    """
    return _load(
        source,
        file_format=file_format,
        metadata=metadata,
        unit_system=unit_system,
        allow_external_files=allow_external_files,
        use_stored_geometry=use_stored_geometry,
    )


@typing.overload
def dump_mesh(
    grid: Grid,
    destination: Path,
    *,
    file_format: str,
    cell_data: dict[str, np.ndarray] | None = ...,
) -> None: ...
@typing.overload
def dump_mesh(
    grid: Grid,
    destination: None = None,
    *,
    file_format: str,
    cell_data: dict[str, np.ndarray] | None = ...,
) -> bytes: ...
@typing.overload
def dump_mesh(
    grid: Grid,
    destination: str,
    *,
    file_format: str,
    cell_data: dict[str, np.ndarray] | None = ...,
) -> None: ...


def dump_mesh(
    grid: Grid,
    destination: PathOrStr | None = None,
    *,
    file_format: str,
    cell_data: dict[str, np.ndarray] | None = None,
) -> bytes | None:
    """
    Writes a `bores.grids.base.Grid` to any format supported by `meshio`.

    This is the most general export path. `meshio` supports over 20
    formats including Abaqus, Ansys, MEDIT, OpenFOAM, etc.

    Note:
        `file_format` is mandatory here (unlike `load_mesh`) because
        when `destination` is `None` there is no file extension for
        `meshio` to infer from. Being explicit also avoids surprises when
        writing to a path with an unusual or missing extension.

    :param grid: The grid to serialise.
    :param destination: One of:

        - `pathlib.Path` or `str` path - write to file and
          return `None`.
        - `None` - return the serialised content as `bytes`.

    :param file_format: Explicit `meshio` format string (e.g. `"abaqus"`,
        `"medit"`, `"vtk"`, `"vtu"`). Always required.
    :param cell_data: Optional mapping of scalar field name to shape
        `(n_cells,)` array.
    :returns: `bytes` when `destination` is `None`; `None` otherwise.
    :raises GridExportError: If serialisation fails.
    :raises UnsupportedGridFormatError: If `meshio` is not installed or
        the format is not recognised.
    """
    return _dump(grid, destination=destination, file_format=file_format, cell_data=cell_data)


def _load(
    source: TextOrPath,
    *,
    file_format: str | None = None,
    metadata: typing.Mapping[str, typing.Any] | None = None,
    unit_system: UnitSystem | None = None,
    allow_external_files: Boolean = False,
    use_stored_geometry: Boolean = True,
) -> Grid:
    """
    Loads any `meshio`-supported mesh and converts to a
    `bores.grids.base.Grid`.

    :param source: Path or bytes source.
    :param file_format: Explicit `meshio` format string or `None` for
        auto-detection.
    :param allow_external_files: See `load_mesh`.
    :param use_stored_geometry: See `load_mesh`.
    :returns: A fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If the mesh contains no supported 3-D cells.
    :raises UnsafeDataError: See `load_mesh`.
    """
    if file_format is not None:
        _check_format_name(file_format, error=GridImportError)

    if isinstance(source, os.PathLike):
        source = to_path(source)

    if isinstance(source, bytes):
        if file_format is None:
            raise GridImportError(
                "`file_format` must be specified when loading from raw bytes "
                "(e.g. file_format='vtk' or 'vtu')."
            )

        _check_external_files(
            file_format=file_format, path=None, allow_external_files=allow_external_files
        )
        if len(source) > c.MAXIMUM_MESH_BYTES:
            raise UnsafeDataError(f"The mesh has more than {c.MAXIMUM_MESH_BYTES:,} bytes.")

        if file_format in {"vtu", "vtk"}:
            check_decompressed_size(source, maximum_bytes=MAXIMUM_ARRAY_BYTES)

        if file_format == "vtu":
            polyhedral = load_polyhedral(
                source,
                metadata=metadata,
                unit_system=unit_system,
                use_stored_geometry=use_stored_geometry,
            )
            if polyhedral is not None:
                return polyhedral

        mesh = _read_copy(source, name=f"grid.{file_format}", file_format=file_format)
    else:
        path = Path(source)  # type: ignore[arg-type]
        try:
            exists = path.exists()
        except (OSError, ValueError):
            exists = False

        # Whether it is a regular file is decided by the check that opens it
        if not exists:
            raise GridImportError(f"Mesh file not found: {str(path)[:200]!r}")

        _check_external_files(
            file_format=file_format, path=path, allow_external_files=allow_external_files
        )
        is_vtu = file_format == "vtu" or (file_format is None and path.suffix.lower() == ".vtu")
        if allow_external_files:
            # `meshio` has to open the file itself to find the files beside it
            _check_mesh_file(path)
            data = None
        else:
            # The bytes that were checked are the bytes that are read, whatever the name becomes.
            try:
                data = read_regular_file(path, maximum_bytes=c.MAXIMUM_MESH_BYTES)
            except OSError as exc:
                raise GridImportError(f"Cannot read mesh file {str(path)[:200]!r}: {exc}") from exc

        if data is not None and (is_vtu or path.suffix.lower() == ".vtk"):
            check_decompressed_size(data, maximum_bytes=MAXIMUM_ARRAY_BYTES)

        if is_vtu:
            polyhedral = load_polyhedral(
                data if data is not None else path.read_bytes(),
                metadata=metadata,
                unit_system=unit_system,
                use_stored_geometry=use_stored_geometry,
            )
            if polyhedral is not None:
                return polyhedral

        if data is None:
            try:
                mesh = meshio.read(str(path), file_format=file_format)
            except Exception as exc:
                raise GridImportError(
                    f"`meshio` failed to read {str(path)[:200]!r}: {exc}"
                ) from exc
        else:
            mesh = _read_copy(data, name="grid" + "".join(path.suffixes), file_format=file_format)

    return _mesh_to_grid(mesh, metadata=metadata, unit_system=unit_system)


def _read_copy(data: bytes, *, name: str, file_format: str | None) -> meshio.Mesh:
    """
    Reads a mesh with `meshio` from a private copy of its bytes, alone in a new directory, so the
    reader finds no other file beside it. `meshio` readers need a real path.

    :param data: The bytes of the mesh file.
    :param name: The name of the copy, which `meshio` finds the format from.
    :param file_format: Explicit `meshio` format, or `None` to take it from `name`.
    :returns: The mesh.
    :raises GridImportError: If `meshio` cannot read it.
    """
    with tempfile.TemporaryDirectory() as directory:
        temporary_path = Path(directory) / name
        temporary_path.write_bytes(data)
        try:
            return meshio.read(str(temporary_path), file_format=file_format)
        except Exception as exc:
            raise GridImportError(f"`meshio` failed to read the mesh: {exc}") from exc


def _check_mesh_file(path: Path) -> None:
    """
    :param path: A mesh file that `meshio` is going to open itself.
    :raises UnsafeDataError: If it is not a regular file, or has more than `c.MAXIMUM_MESH_BYTES`.
    """
    try:
        status = path.stat()
    except OSError as exc:
        raise GridImportError(f"Cannot read mesh file {str(path)[:200]!r}: {exc}") from exc
    if not stat.S_ISREG(status.st_mode):
        raise UnsafeDataError(f"Cannot read {str(path)[:200]!r}: it is not a regular file.")
    if status.st_size > c.MAXIMUM_MESH_BYTES:
        raise UnsafeDataError(
            f"Cannot read {str(path)[:200]!r}: it has more than {c.MAXIMUM_MESH_BYTES:,} bytes."
        )


def _check_format_name(
    file_format: str, *, error: type[GridImportError] | type[GridExportError]
) -> None:
    """
    :param file_format: A format the caller gave.
    :param error: What to raise.
    :raises GridImportError: If it is not one of the formats `meshio` has, so that it never
        becomes part of a file name.
    """
    known = set(meshio._helpers.reader_map) | set(getattr(meshio._helpers, "_writer_map", {}))
    if file_format not in known:
        raise error(f"`file_format` {file_format!r} is not one of the formats of `meshio`.")


def _check_external_files(
    *, file_format: str | None, path: Path | None, allow_external_files: Boolean
) -> None:
    """
    :param file_format: The format the caller gave, if any.
    :param path: The file, if the mesh is read from one, for the format its name gives.
    :param allow_external_files: Whether the caller allows formats that name other files.
    :raises GridImportError: If the mesh is of a format that can name other files, and the caller
        does not allow them.
    """
    if allow_external_files:
        return
    if file_format is not None:
        formats: typing.Iterable[str] = (file_format,)
    elif path is not None:
        formats = _get_formats_of_name(path)
    else:
        formats = ()

    for name in formats:
        if name not in SELF_CONTAINED_FORMATS:
            raise GridImportError(
                f"The {name!r} format can name other files for the reader to open, so a file "
                "from someone else can read any file you can. Pass `allow_external_files=True` "
                "if you trust the file."
            )


def _get_formats_of_name(path: Path) -> list[str]:
    """The formats `meshio` would try for a file with this name, as it finds them."""
    extension = ""
    for suffix in reversed(path.suffixes):
        extension = (suffix + extension).lower()
        formats = meshio._helpers.extension_to_filetypes.get(extension)
        if formats:
            return list(formats)
    return []


def _mesh_to_grid(
    mesh: meshio.Mesh,
    metadata: typing.Mapping[str, typing.Any] | None = None,
    unit_system: UnitSystem | None = None,
) -> Grid:
    """
    Converts a `meshio.Mesh` object to a `bores.grids.base.Grid`.

    Only volumetric (3-D) cell types are retained. Quadratic elements are
    reduced to their linear counterparts by discarding mid-side nodes.

    :param mesh: A `meshio.Mesh` instance.
    :param unit_system: Unit system the coordinates are expressed in (default `FIELD`).
    :returns: A fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If no supported 3-D cell blocks are found, or a cell names a point
        the mesh does not have.
    """
    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise GridImportError(f"The mesh points must have 2 or 3 coordinates, got {points.shape}.")

    if points.shape[1] == 2:
        # 2-D mesh: promote to 3-D with z = 0
        points = np.column_stack([points, np.zeros(len(points))])

    cell_blocks = []
    for block in mesh.cells:
        cell_type = block.type
        indices = np.asarray(block.data)
        if indices.size and (indices.min() < 0 or indices.max() >= len(points)):
            raise GridImportError(
                f"A {cell_type!r} cell names a point outside the {len(points)} points of the mesh."
            )
        connectivity = indices.astype(np.int32)

        if cell_type in QUADRATIC_TO_LINEAR:
            linear_type, n_linear_verts = QUADRATIC_TO_LINEAR[cell_type]
            connectivity = connectivity[:, :n_linear_verts]
            cell_type = linear_type

        if cell_type not in VOLUMETRIC_CELL_TYPES:
            continue  # skip surface / line elements

        cell_blocks.append({"cell_type": cell_type, "connectivity": connectivity})

    if not cell_blocks:
        raise GridImportError(
            "Mesh contains no supported 3-D cell types "
            f"(supported: {sorted(VOLUMETRIC_CELL_TYPES)})."
        )

    meta = {"source_format": "meshio"}
    if metadata:
        meta.update(metadata)
    try:
        return make_polyhedral_grid(
            vertex_coordinates=points,  # type: ignore[arg-type]
            cell_blocks=cell_blocks,
            metadata=meta,
            unit_system=unit_system if unit_system is not None else UnitSystem.FIELD,
        )
    except Exception as exc:
        raise GridImportError(f"Failed to build Grid from `meshio` cell blocks: {exc}") from exc


def _get_vtk_cell_nodes(grid: Grid, cell: Integer) -> tuple[str, IntArray[OneDimension]] | None:
    """
    Gets vertex indices of a cell in VTK node order, if the cell is a hexahedron or a tetrahedron.

    A hexahedron has six quadrilateral faces over eight vertices, each shared by three faces;
    a tetrahedron has four triangular faces over four vertices.

    :param grid: Source grid.
    :param cell: Cell index.
    :returns: `(`meshio` cell type, node indices)`, or `None` for any other cell shape.
    """
    loops = get_outward_face_loops(grid, cell)
    unique = np.unique(np.concatenate(loops)) if loops else np.empty(0, dtype=np.int32)

    if len(loops) == 4 and all(len(loop) == 3 for loop in loops) and len(unique) == 4:
        base = loops[0]
        apex = next(vertex for vertex in unique if vertex not in base)
        return "tetra", typing.cast(
            "IntArray[OneDimension]", np.array([base[2], base[1], base[0], apex], dtype=np.int32)
        )

    if len(loops) == 6 and all(len(loop) == 4 for loop in loops) and len(unique) == 8:
        faces_per_vertex = np.bincount(np.concatenate(loops), minlength=int(unique.max()) + 1)
        if not (faces_per_vertex[unique] == 3).all():
            return None

        base = loops[0]
        opposite = next((loop for loop in loops[1:] if not set(loop) & set(base)), None)
        if opposite is None:
            return None

        edges: set[tuple[int, int]] = set()
        for loop in loops:
            for index, vertex in enumerate(loop):
                following = loop[(index + 1) % 4]
                edges.add((int(vertex), int(following)))
                edges.add((int(following), int(vertex)))

        top = []
        for vertex in base:
            partners = [w for w in opposite if (int(vertex), int(w)) in edges]
            if len(partners) != 1:
                return None
            top.append(partners[0])

        # The outward winding of the base points away from the top; VTK wants it toward the top.
        order = [3, 2, 1, 0]
        nodes = [base[i] for i in order] + [top[i] for i in order]
        return "hexahedron", typing.cast("IntArray[OneDimension]", np.array(nodes, dtype=np.int32))

    return None


def _has_cells_needing_polyhedra(grid: Grid) -> bool:
    """
    Checks whether any active cell is neither a hexahedron nor a tetrahedron.

    :param grid: Source grid.
    :returns: `True` if the grid cannot be written exactly with standard VTK cell types.
    """
    assert grid.cell_statuses is not None
    return any(
        _get_vtk_cell_nodes(grid, int(cell)) is None
        for cell in np.flatnonzero(grid.cell_statuses == int(CellStatus.ACTIVE))
    )


def _grid_to_mesh(grid: Grid, *, cell_data: dict[str, npt.NDArray] | None) -> typing.Any:
    """
    Converts a `bores.grids.base.Grid` to a `meshio.Mesh`.

    Cells whose faces form a hexahedron or a tetrahedron are exported exactly, sharing the
    grid's own vertices. Any other cell (for example a Voronoi polyhedron, or a hexahedron cut
    by a fault into more than six faces) is exported as the hexahedron of its bounding box and
    a warning reports how many there were. Writing such a grid as `vtu` bypasses this and
    exports every cell exactly as a polyhedron. Only active cells are exported; the `cell_index`
    cell field holds each exported cell's index in the grid.

    :param grid: Source grid.
    :param cell_data: Optional per-cell data fields.
    :returns: A `meshio.Mesh` instance.
    """
    n_cells = grid.n_cells
    assert grid.cell_statuses is not None
    exported_cells = np.flatnonzero(grid.cell_statuses == int(CellStatus.ACTIVE))

    blocks: dict[str, tuple[list[Integer], list[IntArray[OneDimension]]]] = {
        "hexahedron": ([], []),
        "tetra": ([], []),
    }
    extra_points: list[NumberArray[OneDimension]] = []
    next_point = len(grid.vertex_coordinates)
    n_approximated = 0
    for cell in exported_cells:
        exact = _get_vtk_cell_nodes(grid, int(cell))
        if exact is not None:
            cell_type, nodes = exact
        else:
            n_approximated += 1
            low, high = grid.cell_min_xyz[cell], grid.cell_max_xyz[cell]
            corners = [
                (low[0], low[1], low[2]),
                (high[0], low[1], low[2]),
                (high[0], high[1], low[2]),
                (low[0], high[1], low[2]),
                (low[0], low[1], high[2]),
                (high[0], low[1], high[2]),
                (high[0], high[1], high[2]),
                (low[0], high[1], high[2]),
            ]
            extra_points.extend(
                typing.cast("NumberArray[OneDimension]", np.array(corner, dtype=np.float64))
                for corner in corners
            )
            nodes = np.arange(next_point, next_point + 8, dtype=np.int32)
            next_point += 8
            cell_type = "hexahedron"

        blocks[cell_type][0].append(int(cell))
        blocks[cell_type][1].append(nodes)

    if n_approximated:
        warnings.warn(
            f"{n_approximated} cell(s) are not hexahedra or tetrahedra and were exported as "
            "the hexahedron of their bounding box.",
            stacklevel=3,
        )

    points = grid.vertex_coordinates
    if extra_points:
        points = np.vstack([points, np.asarray(extra_points)])

    fields: dict[str, npt.NDArray] = {}
    if cell_data:
        for field_name, field_array in cell_data.items():
            array = np.asarray(field_array, dtype=np.float64)
            if array.shape[0] != n_cells:
                raise GridExportError(
                    f"cell_data[{field_name!r}] has {array.shape[0]} entries "
                    f"but grid has {n_cells} cells."
                )
            fields[field_name] = array

    fields["cell_index"] = np.arange(n_cells, dtype=np.int64)

    cells = []
    meshio_cell_data: dict[str, list[npt.NDArray]] = {name: [] for name in fields}
    for cell_type, (indices, nodes_list) in blocks.items():
        if not indices:
            continue
        cells.append((cell_type, np.asarray(nodes_list, dtype=np.int32)))
        for name, array in fields.items():
            meshio_cell_data[name].append(array[np.asarray(indices)])

    return meshio.Mesh(
        points=points,
        cells=cells,
        cell_data=meshio_cell_data,  # type: ignore
    )


def _dump(
    grid: Grid,
    *,
    destination: PathOrStr | None,
    file_format: str,
    cell_data: dict[str, npt.NDArray] | None,
) -> bytes | None:
    """
    Writes a `bores.grids.base.Grid` using `meshio`.

    :param grid: Source grid.
    :param destination: File path or `None` to return bytes.
    :param file_format: `meshio` format string (`"vtk"` or `"vtu"`).
    :param cell_data: Optional per-cell data mapping.
    :returns: `bytes` if `destination` is `None`; `None` otherwise.
    :raises GridExportError: If serialisation fails, or the format is not one of `meshio`'s.
    """
    _check_format_name(file_format, error=GridExportError)
    if file_format == "vtu" and _has_cells_needing_polyhedra(grid):
        payload = dump_polyhedral(grid, cell_data=cell_data)
        if destination is None:
            return payload
        with atomic_write(to_path(destination)) as file:
            file.write(payload)
        return None

    try:
        mesh = _grid_to_mesh(grid, cell_data=cell_data)
    except GridExportError:
        raise
    except Exception as exc:
        raise GridExportError(f"Failed to convert grid to `meshio.Mesh`: {exc}") from exc

    if destination is None or file_format in SELF_CONTAINED_FORMATS:
        # `meshio` writers need a real path; they cannot write to an in-memory buffer.
        with tempfile.TemporaryDirectory() as directory:
            temporary_path = Path(directory) / f"grid.{file_format}"
            try:
                meshio.write(str(temporary_path), mesh, file_format=file_format)
            except Exception as exc:
                raise GridExportError(f"`meshio` failed to write {file_format!r}: {exc}") from exc
            payload = temporary_path.read_bytes()

        if destination is None:
            return payload

        # A file that holds the whole mesh is replaced whole or not at all
        with atomic_write(to_path(destination)) as file:
            file.write(payload)
        return None

    # The other formats write files beside this one, which are written where they are named
    path = to_path(destination)
    try:
        meshio.write(str(path), mesh, file_format=file_format)
    except Exception as exc:
        raise GridExportError(
            f"`meshio` failed to write {file_format!r} to {path!r}: {exc}"
        ) from exc
    return None
