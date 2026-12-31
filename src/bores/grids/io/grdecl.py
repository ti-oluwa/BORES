"""
GRDECL text-format reader and writer.

GRDECL is the ASCII keyword-based format used by Eclipse, ResInsight, and
most other reservoir simulators to describe/declare corner-point pillar grids.

**Supported keywords (read)**:

`SPECGRID`, `DIMENS`, `COORD`, `ZCORN`, `ACTNUM`, `GRIDUNIT`,
`TOPS`, `DX`, `DY`, `DZ`, `DXV`, `DYV`, `DZV`,
`MAPAXES`, `MAPUNITS`, `GDORIENT`, `PINCH`, `PINCHOUT`, `NNC`, `FAULTS`, `MULTFLT`,
`MULTX`, `MULTY`, `MULTZ`, `MULTX-`, `MULTY-`, `MULTZ-`.

**Supported keywords (write)**:

`SPECGRID`, `GRIDUNIT`, `GDORIENT`, `MAPAXES`, `MAPUNITS`,
`COORD`, `ZCORN`, `ACTNUM` (corner-point grids);
`SPECGRID`, `GRIDUNIT`, `GDORIENT`, `MAPAXES`, `MAPUNITS`,
`TOPS`, `DXV`, `DYV`, `DZV`, `ACTNUM` (Cartesian grids).

Both grid types also emit (when present on the grid):
`MULTX`, `MULTY`, `MULTZ`, `MULTX-`, `MULTY-`, `MULTZ-`,
`FAULTS`, `MULTFLT`, `NNC`, `PINCH`.
"""

import math
import sys
import typing
import warnings
from pathlib import Path

import numba
import numpy as np
import numpy.typing as npt

from bores.constants import c
from bores.datastructures import (
    DepthDirection,
    GridOrientation,
    Handedness,
    IndexDirection,
    MapAxes,
)
from bores.deck.core import DeckParseError, check_deck_name
from bores.deck.file import DeckFile
from bores.deck.precheck import find_missing
from bores.errors import GridExportError, GridImportError
from bores.filesystem.files import atomic_write
from bores.grids.base import CellStatus, Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.corner_point import (
    ActNumArray,
    FaultRecord,
    InvertedCellPolicy,
    get_map_axes_xy_inverse,
    make_corner_point_grid,
    rederive_corner_point_arrays,
)
from bores.types import (
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PathOrStr,
    TextOrPath,
    TwoDimensions,
    UnitSystem,
)

__all__ = ["dump_grdecl", "load_grdecl"]


UNITS_MAP: dict[str, UnitSystem] = {
    "METRES": UnitSystem.METRIC,
    "METER": UnitSystem.METRIC,
    "M": UnitSystem.METRIC,
    "FEET": UnitSystem.FIELD,
    "FT": UnitSystem.FIELD,
    "CM": UnitSystem.LAB,
    "CENTIMETRES": UnitSystem.LAB,
    "CENTIMETERS": UnitSystem.LAB,
}


US_TO_GRIDUNIT: dict[UnitSystem, str] = {
    UnitSystem.FIELD: "FEET",
    UnitSystem.METRIC: "METRES",
    UnitSystem.LAB: "CM",
    UnitSystem.SI: "METRES",
}

US_TO_MAPUNITS: dict[UnitSystem, str] = {
    UnitSystem.FIELD: "FEET",
    UnitSystem.METRIC: "METRES",
    UnitSystem.LAB: "CM",
    UnitSystem.SI: "METRES",
}


def detect_unit_system(deck_file: DeckFile) -> UnitSystem:
    """
    Determines the grid geometry unit system from a parsed `DeckFile`.

    :param deck_file: Already-constructed `DeckFile`.
    :returns: The declared `bores.typing.UnitSystem`.
    """
    gridunit = deck_file.get("GRIDUNIT")
    if gridunit is not None:
        unit_str = str(gridunit.get("unit", "")).strip().upper()
        unit_system = UNITS_MAP.get(unit_str)
        if unit_system is not None:
            return unit_system

    return deck_file.unit_system


def build_map_axes(deck_file: DeckFile) -> MapAxes | None:
    """
    Constructs a `MapAxes` from parsed `MAPAXES` / `MAPUNITS` keyword dicts.

    `MAPAXES` field order:
    `(Y-axis X, Y-axis Y, origin X, origin Y, X-axis X, X-axis Y)`.

    :param deck_file: Parsed deck.
    :returns: `MapAxes` or `None` if `MAPAXES` is absent.
    """
    mapaxes = deck_file.get("MAPAXES")
    if mapaxes is None:
        return None

    mapunits = deck_file.get("MAPUNITS")
    map_unit_str = str(mapunits.get("unit", "")).strip().upper() if mapunits else ""
    map_unit = UNITS_MAP.get(map_unit_str, UnitSystem.FIELD)
    return MapAxes(  # type: ignore[arg-type]
        origin=np.array([mapaxes["origin_x"], mapaxes["origin_y"]], dtype=np.float64),  # type: ignore[arg-type]
        map_x_axis_point=np.array(  # type: ignore[arg-type]
            [mapaxes["x_axis_x"], mapaxes["x_axis_y"]], dtype=np.float64
        ),
        map_y_axis_point=np.array(  # type: ignore[arg-type]
            [mapaxes["y_axis_x"], mapaxes["y_axis_y"]], dtype=np.float64
        ),
        unit_system=map_unit,
    )


INDEX_DIRECTION_MAP: dict[str, IndexDirection] = {
    "INC": IndexDirection.INCREASING,
    "DEC": IndexDirection.DECREASING,
}
"""`GDORIENT` index-direction keywords, by deck spelling."""

DEPTH_DIRECTION_MAP: dict[str, DepthDirection] = {
    "DOWN": DepthDirection.DOWN,
    "UP": DepthDirection.UP,
}
"""`GDORIENT` vertical-direction keywords, by deck spelling."""

HANDEDNESS_MAP: dict[str, Handedness] = {
    "RIGHT": Handedness.RIGHT,
    "LEFT": Handedness.LEFT,
}
"""`GDORIENT` handedness keywords, by deck spelling."""

INDEX_DIRECTION_TO_DECK: dict[IndexDirection, str] = {
    direction: keyword for keyword, direction in INDEX_DIRECTION_MAP.items()
}
DEPTH_DIRECTION_TO_DECK: dict[DepthDirection, str] = {
    direction: keyword for keyword, direction in DEPTH_DIRECTION_MAP.items()
}
HANDEDNESS_TO_DECK: dict[Handedness, str] = {
    handedness: keyword for keyword, handedness in HANDEDNESS_MAP.items()
}


def build_grid_orientation(deck_file: DeckFile) -> GridOrientation | None:
    """
    Constructs a `GridOrientation` from the parsed `GDORIENT` keyword.

    :param deck_file: Parsed deck.
    :returns: The orientation, with defaults for any item the record leaves out, or `None` if
        `GDORIENT` is absent.
    """
    record = deck_file.get("GDORIENT")
    if record is None:
        return None

    return GridOrientation(
        i_direction=INDEX_DIRECTION_MAP[record["i_direction"]],
        j_direction=INDEX_DIRECTION_MAP[record["j_direction"]],
        k_direction=INDEX_DIRECTION_MAP[record["k_direction"]],
        depth_direction=DEPTH_DIRECTION_MAP[record["z_direction"]],
        handedness=HANDEDNESS_MAP[record["handedness"]],
    )


def check_declared_orientation(orientation: GridOrientation, *, grid: Grid) -> None:
    """
    Warns when the declared `GDORIENT` disagrees with the grid the geometry describes.

    `COORD`, `ZCORN` and `MAPAXES` fix the geometry completely, and the index directions only
    say how `i`, `j` and `k` run through it, so only two declarations can contradict it: a
    handedness different from the one the geometry has, and vertical coordinates that are
    elevations rather than depths.

    :param orientation: The declared orientation.
    :param grid: The grid built from the deck. Its metadata records whether its frame is mirrored.
    """
    mirrored = bool((grid.metadata or {}).get("mirrored_frame", False))
    # With depth increasing downward, x east and y north is left-handed
    geometric = Handedness.RIGHT if mirrored else Handedness.LEFT
    if orientation.handedness is not geometric:
        warnings.warn(
            f"`GDORIENT` declares handedness={orientation.handedness.value} but `COORD`/`ZCORN` "
            f"describe a {geometric.value}-handed grid. The geometry is used as written.",
            stacklevel=3,
        )
    if orientation.depth_direction is DepthDirection.UP:
        warnings.warn(
            "`GDORIENT` declares vertical coordinates that increase upward. They are treated as "
            "depths that increase downward, so a deck whose vertical coordinates are elevations "
            "will have its gravity head reversed.",
            stacklevel=3,
        )


def get_deck_nnc_volume_factor(unit_system: UnitSystem) -> float:
    """
    Returns factor that converts a deck's `NNC` transmissibility into the internal volume basis.

    A FIELD deck expresses reservoir volume in barrels (cP.rb/day/psi) while BORES uses cubic
    feet. METRIC (m3) and LAB (cm3) decks already match the internal volume unit.
    """
    if unit_system == UnitSystem.FIELD:
        return float(c.BARRELS_TO_CUBIC_FEET)
    return 1.0


def build_nnc_arrays(
    deck_file: DeckFile,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    unit_system: UnitSystem,
) -> tuple[
    IntArray[TwoDimensions] | None,
    NumberArray[OneDimension] | None,
]:
    """
    Converts parsed `NNC` keyword records to flat cell-index arrays.

    Transmissibilities stay flow transmissibilities (they include the Darcy constant) and are
    only rescaled to the internal reservoir volume unit.

    :param deck_file: Parsed deck (`NNC` keyword already registered).
    :param nx: Grid extent in x.
    :param ny: Grid extent in y.
    :param nz: Grid extent in z.
    :param unit_system: Unit system of the deck.
    :returns: `(pairs, transmissibilities)` - shape `(n_nnc, 2)` int32
        and shape `(n_nnc,)` float64 arrays, or `(None, None)` if the
        keyword is absent.
    :raises GridImportError: If a record has out-of-bounds cell indices.
    """
    nnc_records = deck_file.get("NNC")
    if not nnc_records:
        return None, None

    volume_factor = get_deck_nnc_volume_factor(unit_system)
    pairs: list[tuple[int, int]] = []
    transmissibilities: list[float] = []

    for idx, record in enumerate(nnc_records):
        i1, j1, k1 = record["i1"], record["j1"], record["k1"]
        i2, j2, k2 = record["i2"], record["j2"], record["k2"]
        transmissibility = record["transmissibility"]

        for label, i, j, k in [("first", i1, j1, k1), ("second", i2, j2, k2)]:
            if not (1 <= i <= nx and 1 <= j <= ny and 1 <= k <= nz):
                raise GridImportError(
                    f"`NNC` record {idx} {label} cell ({i},{j},{k}) is outside "
                    f"grid bounds ({nx}x{ny}x{nz})."
                )

        # Flat index: i fastest -> (i-1) + (j-1)*nx + (k-1)*nx*ny
        c1 = (i1 - 1) + (j1 - 1) * nx + (k1 - 1) * nx * ny
        c2 = (i2 - 1) + (j2 - 1) * nx + (k2 - 1) * nx * ny
        pairs.append((c1, c2))
        transmissibilities.append(transmissibility * volume_factor)

    if not pairs:
        return None, None

    return (
        np.asarray(pairs, dtype=np.int32).reshape(-1, 2),
        np.asarray(transmissibilities, dtype=np.float64),  # type: ignore[arg-type]
    )


def resolve_shift_range(
    *,
    lower: Integer | None,
    upper: Integer | None,
    first_flag: Integer | None,
    last_flag: Integer | None,
    size: Integer,
    axis: str,
    record_index: Integer,
) -> tuple[Integer, Integer]:
    """
    Turns the cell bounds of one `ADDZCORN` axis into the range of corner positions it moves.

    A cell has two corner positions along an axis, so cell `n` (0-based) owns positions `2 n` and
    `2 n + 1`. The shift covers the box's own positions, and a continuity flag one cell outside the
    box adds the shared position of that neighbour, so the two cells stay joined.

    :param lower: 1-based first cell of the box, or `None` for the first cell of the grid.
    :param upper: 1-based last cell of the box, or `None` for the last cell of the grid.
    :param first_flag: Continuity flag at the first cell: the box's first cell (a gap may open) or
        the cell before it (the shared side moves too). `None` is the box's first cell.
    :param last_flag: The same at the last cell, with the cell after it for continuity.
    :param size: Number of cells along the axis.
    :param axis: `I`, `J` or `K`, for messages.
    :param record_index: Position of the record in its keyword, for messages.
    :returns: `(first, last)` inclusive 0-based corner positions.
    :raises GridImportError: If the box lies outside the grid, is reversed, or a flag is neither
        the box bound nor the cell next to it.
    """
    first_cell = 1 if lower is None else lower
    last_cell = size if upper is None else upper
    if not 1 <= first_cell <= last_cell <= size:
        raise GridImportError(
            f"`ADDZCORN` record {record_index} has the {axis} range {first_cell} to {last_cell}, "
            f"which does not lie within the grid's 1 to {size}."
        )
    first = 2 * (first_cell - 1)
    last = 2 * (last_cell - 1) + 1
    if first_flag is not None and first_flag not in (first_cell, first_cell - 1):
        raise GridImportError(
            f"`ADDZCORN` record {record_index} has the {axis} continuity flag {first_flag} at "
            f"cell {first_cell}, which must be {first_cell} or {first_cell - 1}."
        )
    if last_flag is not None and last_flag not in (last_cell, last_cell + 1):
        raise GridImportError(
            f"`ADDZCORN` record {record_index} has the {axis} continuity flag {last_flag} at "
            f"cell {last_cell}, which must be {last_cell} or {last_cell + 1}."
        )
    if first_flag == first_cell - 1 and first_cell > 1:
        first -= 1
    if last_flag == last_cell + 1 and last_cell < size:
        last += 1
    return first, last


def apply_zcorn_shifts(
    deck_file: DeckFile,
    zcorn: NumberArray[OneDimension],
    nx: Integer,
    ny: Integer,
    nz: Integer,
) -> NumberArray[OneDimension]:
    """
    Adds the depths of the deck's `ADDZCORN` records to the corner depths of `ZCORN`.

    :param deck_file: Parsed deck.
    :param zcorn: Flat `ZCORN` array in deck order (`i` fastest). It is not changed.
    :param nx: Grid extent in x.
    :param ny: Grid extent in y.
    :param nz: Grid extent in z.
    :returns: `zcorn` itself when the deck has no `ADDZCORN`, otherwise a shifted copy.
    :raises GridImportError: If a record's box or continuity flag is not valid.
    """
    records = deck_file.get("ADDZCORN")
    if not records:
        return zcorn

    shifted = np.array(zcorn, dtype=np.float64).reshape(2 * nz, 2 * ny, 2 * nx)
    for index, record in enumerate(records, start=1):
        i_first, i_last = resolve_shift_range(
            lower=record["i1"],
            upper=record["i2"],
            first_flag=record["first_i_continuity"],
            last_flag=record["last_i_continuity"],
            size=nx,
            axis="I",
            record_index=index,
        )
        j_first, j_last = resolve_shift_range(
            lower=record["j1"],
            upper=record["j2"],
            first_flag=record["first_j_continuity"],
            last_flag=record["last_j_continuity"],
            size=ny,
            axis="J",
            record_index=index,
        )
        k_first, k_last = resolve_shift_range(
            lower=record["k1"],
            upper=record["k2"],
            first_flag=None,
            last_flag=None,
            size=nz,
            axis="K",
            record_index=index,
        )
        shifted[k_first : k_last + 1, j_first : j_last + 1, i_first : i_last + 1] += record[
            "shift"
        ]
    return shifted.ravel()


def build_fault_records(deck_file: DeckFile) -> list[FaultRecord]:
    """
    Converts parsed `FAULTS` keyword records to `FaultRecord` objects.

    :param deck_file: Parsed deck.
    :returns: List of `FaultRecord` in file order.
    """
    faults = deck_file.get("FAULTS")
    if not faults:
        return []

    return [
        FaultRecord(
            name=record["name"],
            i1=record["i1"],
            i2=record["i2"],
            j1=record["j1"],
            j2=record["j2"],
            k1=record["k1"],
            k2=record["k2"],
            face_direction=record["face"],
        )
        for record in faults
    ]


def build_multflt(deck_file: DeckFile) -> dict[str, Number] | None:
    """
    Converts parsed `MULTFLT` records to a `{name: multiplier}` dict.

    :param deck_file: Parsed deck.
    :returns: Dict or `None` if `MULTFLT` is absent.
    """
    multflt_records = deck_file.get("MULTFLT")
    if not multflt_records:
        return None
    return {record["name"]: record["multiplier"] for record in multflt_records}


def resolve_cell_spacing(
    deck_file: DeckFile,
    vector_key: str,
    per_cell_key: str,
    count: Integer,
    axis: str,
    nz: Integer,
    ny: Integer,
    nx: Integer,
) -> npt.NDArray[np.float64] | None:
    """
    Reads the cell spacing along one axis as a `(nz, ny, nx)` array.

    The vector form (`DXV` / `DYV` / `DZV`, one value per cell along the axis) is preferred
    and broadcast over the other axes. Otherwise the per-cell form (`DX` / `DY` / `DZ`, one
    value per cell) is used as given.

    :param deck_file: Parsed deck.
    :param vector_key: Vector keyword name (`"DXV"`, `"DYV"`, `"DZV"`).
    :param per_cell_key: Per-cell keyword name (`"DX"`, `"DY"`, `"DZ"`).
    :param count: Expected length of the vector form (`nx`, `ny`, or `nz`).
    :param axis: Axis label (`"x"`, `"y"`, `"z"`).
    :returns: Spacing for every cell, or `None` if neither keyword is present.
    :raises GridImportError: If either keyword has the wrong number of values.
    """
    vector = deck_file.get(vector_key)
    if vector is not None:
        array = np.asarray(vector, dtype=np.float64).ravel()
        if len(array) != count:
            raise GridImportError(
                f"{vector_key} has {len(array)} values but expected {count} "
                f"(grid has n{axis}={count})."
            )
        shape = {"x": (1, 1, nx), "y": (1, ny, 1), "z": (nz, 1, 1)}[axis]
        return np.broadcast_to(array.reshape(shape), (nz, ny, nx)).copy()  # type: ignore[arg-type]

    per_cell = deck_file.get(per_cell_key)
    if per_cell is None:
        return None
    flat = np.asarray(per_cell, dtype=np.float64).ravel()
    if flat.size != nx * ny * nz:
        raise GridImportError(
            f"{per_cell_key} has {flat.size} values but expected {nx * ny * nz} ({nx}x{ny}x{nz})."
        )
    return flat.reshape(nz, ny, nx)


def uniform_along_other_axes(
    spacing: npt.NDArray[np.float64], axis: str
) -> npt.NDArray[np.float64] | None:
    """
    Reduces a `(nz, ny, nx)` spacing array to one value per cell along `axis`.

    :returns: The 1-D spacing, or `None` if it differs across the other two axes.
    """
    keep = {"x": 2, "y": 1, "z": 0}[axis]
    moved = np.moveaxis(spacing, keep, 0)
    vector = moved.reshape(moved.shape[0], -1)[:, 0]
    if np.allclose(moved.reshape(moved.shape[0], -1), vector[:, None], rtol=1e-9, atol=0.0):
        return vector
    return None


def cartesian_corner_point_arrays(
    dx: npt.NDArray[np.float64],
    dy: npt.NDArray[np.float64],
    cell_tops: npt.NDArray[np.float64],
    cell_thicknesses: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Builds `COORD` and `ZCORN` for a block grid with vertical pillars.

    Each cell keeps its deck top and thickness exactly, so its volume is
    `DX * DY * DZ` and its depth is `TOPS + DZ / 2`. Neighbouring cells at different depths are
    connected through the overlap of their side faces by `make_corner_point_grid`. A layer offset
    by more than its thickness connects to the cells it overlaps, not to its logical neighbour.

    :param dx: Shape `(nx,)` cell widths along x.
    :param dy: Shape `(ny,)` cell widths along y.
    :param cell_tops: Shape `(nz, ny, nx)` depth of each cell's top.
    :param cell_thicknesses: Shape `(nz, ny, nx)` thickness of each cell.
    :returns: `(coord, zcorn)` with shapes `(ny + 1, nx + 1, 6)` and `(2 * nz, 2 * ny, 2 * nx)`.
    """
    nz, ny, nx = cell_tops.shape
    x_edges = np.concatenate([[0.0], np.cumsum(dx)])
    y_edges = np.concatenate([[0.0], np.cumsum(dy)])
    cell_bottoms = cell_tops + cell_thicknesses
    zcorn = np.empty((2 * nz, 2 * ny, 2 * nx))
    for dj in (0, 1):
        for di in (0, 1):
            zcorn[0::2, dj::2, di::2] = cell_tops
            zcorn[1::2, dj::2, di::2] = cell_bottoms

    coord = np.zeros((ny + 1, nx + 1, 6))
    coord[:, :, 0] = coord[:, :, 3] = x_edges[None, :]
    coord[:, :, 1] = coord[:, :, 4] = y_edges[:, None]
    coord[:, :, 2] = zcorn.min()
    coord[:, :, 5] = zcorn.max()
    return coord, zcorn


class LateralPairCounts(typing.NamedTuple):
    """How many pairs of active cells side by side in a layer share no depth range."""

    disconnected: int
    """Pairs that share no depth range."""

    total: int
    """Pairs of active cells that are neighbours along i or j in the same layer."""


def get_external_stacklevel() -> int:
    """
    Returns the `stacklevel` that attributes a warning to the first caller outside the `bores`
    package, so that it points at the code that called the library. Call it from the function that
    warns.

    :returns: The `stacklevel` of the `warnings.warn` call that follows.
    """
    frame = sys._getframe(1)
    level = 1
    while (
        frame.f_back is not None and frame.f_globals.get("__name__", "").split(".")[0] == "bores"
    ):
        frame = frame.f_back
        level += 1
    return level


def count_laterally_disconnected_pairs(
    cell_tops: npt.NDArray[np.float64],
    cell_thicknesses: npt.NDArray[np.float64],
    actnum: npt.NDArray[np.int32] | None,
) -> LateralPairCounts:
    """
    Counts pairs of active cells that are neighbours along i or j in the same layer, and how many
    of them share no depth range, because the step in `TOPS` between them is at least their
    thickness.

    :param cell_tops: Shape `(nz, ny, nx)` depth of each cell's top.
    :param cell_thicknesses: Shape `(nz, ny, nx)` thickness of each cell.
    :param actnum: Shape `(nz, ny, nx)` activation flags, or `None` for all active.
    :returns: The number of pairs that share no depth range, and the number of pairs.
    """
    cell_bottoms = cell_tops + cell_thicknesses
    active = np.ones(cell_tops.shape, dtype=bool) if actnum is None else actnum > 0
    count = 0
    total = 0
    for axis in (1, 2):
        ahead = [slice(None)] * 3
        behind = [slice(None)] * 3
        ahead[axis] = slice(1, None)
        behind[axis] = slice(None, -1)
        ahead_index, behind_index = tuple(ahead), tuple(behind)
        both_active = active[ahead_index] & active[behind_index]
        highest_top = np.maximum(cell_tops[ahead_index], cell_tops[behind_index])
        lowest_bottom = np.minimum(cell_bottoms[ahead_index], cell_bottoms[behind_index])
        count += int(np.count_nonzero(both_active & (highest_top >= lowest_bottom)))
        total += int(np.count_nonzero(both_active))
    return LateralPairCounts(disconnected=count, total=total)


def load_grdecl(
    source: TextOrPath | DeckFile,
    *,
    encoding: str = "ascii",
    unit_system: UnitSystem | None = None,
    metadata: typing.Mapping[str, typing.Any] | None = None,
    on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
    strict: bool = False,
    include_root: PathOrStr | None = None,
    maximum_grid_cells: Integer | None = None,
) -> Grid:
    """
    Loads a GRDECL corner-point (or Cartesian) grid from a `DeckFile`, file path, raw
    string, or bytes.

    Automatically detects whether `source` is a filesystem path or raw
    GRDECL text / bytes, or a `DeckFile`. Recursively resolves `INCLUDE` directives when
    loading from a file path.

    Parsed keyword coverage:

    * Grid dimensions:   `SPECGRID`, `DIMENS`
    * Geometry:          `COORD`, `ZCORN`, `TOPS`, `DX`, `DY`,
                         `DZ`, `DXV`, `DYV`, `DZV`
    * Activity:          `ACTNUM`
    * Units:             `GRIDUNIT`, `FIELD`, `METRIC`, `LAB`, `SI`
    * Map CRS:           `MAPAXES`, `MAPUNITS`
    * Orientation:       `GDORIENT` (recorded on `grid.orientation`, not applied)
    * Pinchouts:         `PINCH`, `PINCHOUT`
    * Connections:       `NNC` (with transmissibilities)
    * Faults:            `FAULTS`, `MULTFLT`
    * Multipliers:       `MULTX`, `MULTY`, `MULTZ` and `-` variants

    :param source: One of:

        * `pathlib.Path` - path to a `.grdecl` file.
        * `str` - filesystem path *or* raw GRDECL text content.
        * `bytes` - raw GRDECL content encoded as `encoding`.

    :param encoding: Text encoding used when decoding `bytes` / file
        input (default `"ascii"`).
    :param unit_system: If provided, the returned
        `bores.grids.base.Grid` is converted to this unit system
        after loading.
    :param metadata: Optional extra key/value pairs merged into the
        `Grid.metadata` dict.
    :param on_inverted_cells: What to do with active corner-point cells whose corners fold
        the cell inside out. `"raise"` (the default) refuses to load the grid,
        `"deactivate"` marks those cells inactive and `"absolute"` keeps them with the
        magnitude of their volume. Both of the latter warn with how many cells were affected.
    :param strict: Raise instead of warning when the deck is malformed or ambiguous (data without
        a terminating `/`, an unclosed quote, a repeated single-use keyword, `SPECGRID` and
        `DIMENS` disagreeing, several unit-system keywords, and so on; see `DeckFile`). Ignored
        when `source` is already a `DeckFile`, which was built with its own setting.
    :param include_root: The directory every `INCLUDE`d file has to be in, as the files are found
        after links are followed. Pass it for a file from someone else, which may include any
        file you can read. `None` follows any path. Ignored when `source` is already a
        `DeckFile`, which was built with its own setting.
    :param maximum_grid_cells: Most cells the grid may have. `None` allows
        `bores.deck.core.MAXIMUM_GRID_CELLS`; raise it only for a file you trust. Ignored when
        `source` is already a `DeckFile`.
    :returns: A fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If required keywords are missing or malformed, if the grid has an
        extent below 1 or more cells than allowed, or if active cells are inverted and
        `on_inverted_cells` is `"raise"`.
    """
    if isinstance(source, DeckFile):
        deck_file = source
    else:
        try:
            deck_file = DeckFile(
                source,
                encoding=encoding,
                unit_system=unit_system,
                strict=strict,
                include_root=include_root,
                maximum_grid_cells=maximum_grid_cells,
            )
        except DeckParseError as exc:
            raise GridImportError(f"Failed to parse GRDECL deck: {exc}") from exc

    grid = assemble_grid(deck_file, metadata=metadata, on_inverted_cells=on_inverted_cells)
    return grid.convert(unit_system) if unit_system is not None else grid


def dump_grdecl(
    grid: Grid,
    destination: PathOrStr | None = None,
    *,
    actnum: ActNumArray | None = None,
    encoding: str = "ascii",
) -> str | None:
    """
    Serialises a `Grid` to GRDECL text format.

    Emits all keywords that can be reconstructed from the grid object.
    The full set that may appear in the output is:

    `SPECGRID`, `GRIDUNIT`, `GDORIENT` (when not the default), `MAPAXES`, `MAPUNITS`,
    `COORD` / `ZCORN` (corner-point) or `TOPS` / `DXV` / `DYV` /
    `DZV` (Cartesian), `ACTNUM`, `MULTX`, `MULTY`, `MULTZ`,
    `MULTX-`, `MULTY-`, `MULTZ-`, `FAULTS`, `MULTFLT`,
    `NNC`, `PINCH`.

    :param grid: The grid to serialise.
    :param destination: One of:

        * `pathlib.Path` or `str` path - write to file, return `None`.
        * `None` - return the GRDECL text as a `str`.

    :param actnum: Optional shape `(n_cells,)` integer array of
        active-cell flags (1 = active, 0 = inactive). If `None`, the
        value stored in `grid.metadata["actnum"]` is used; if that is
        also absent, all cells are written as active.
    :param encoding: Encoding used when writing to a file (default
        `"ascii"`).
    :returns: GRDECL text as a `str` when `destination` is `None`;
        `None` otherwise. Numbers are written with all their digits, so that the text reads back
        to the same grid.
    :raises GridExportError: If the grid cannot be serialised: a number is not finite, or a fault
        name has a quote, a slash or a control character, or the text cannot be encoded. A file
        that exists is left as it was.
    """
    try:
        text = build_grdecl_text(grid, actnum=actnum)
    except Exception as exc:
        raise GridExportError(f"Failed to serialise grid to GRDECL: {exc}") from exc

    if destination is None:
        return text

    try:
        data = text.encode(encoding)
    except (UnicodeEncodeError, LookupError) as exc:
        raise GridExportError(f"The GRDECL text cannot be encoded as {encoding!r}: {exc}") from exc

    # The old file stays whole until the new one is complete.
    with atomic_write(Path(destination), mode="wb") as file:
        file.write(data)
    return None


def assemble_grid(
    deck_file: DeckFile,
    metadata: typing.Mapping[str, typing.Any] | None = None,
    on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
) -> Grid:
    """
    Assembles a `bores.grids.base.Grid` from a parsed `bores.deck.file`.

    :param deck_file: Parsed deck with grid dimensions resolved.
    :param metadata: Optional extra metadata for the returned grid.
    :returns: A fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If required keywords are missing or the deck
        has no grid-dimension keyword.
    """
    if deck_file.dimensions is None:
        raise GridImportError("GRDECL file is missing the required `SPECGRID` keyword.")

    dims = deck_file.dimensions
    nx, ny, nz = dims

    # Settle the geometry family and what it needs before any array is parsed, so a grid that
    # lacks (say) `DY` is reported at once instead of after `DX` and `TOPS` have been read.
    is_corner_point = deck_file.has("COORD")
    missing_geometry = find_missing(deck_file, **grid_geometry_requirements(is_corner_point))
    if missing_geometry:
        if is_corner_point:
            raise GridImportError(
                f"GRDECL corner-point grid is missing required keyword {missing_geometry[0]}."
            )
        if len(missing_geometry) == 3 and not deck_file.has_any("TOPS"):
            raise GridImportError(
                "GRDECL file contains neither `COORD` (corner-point) nor `TOPS` / `DX` / `DXV` "
                "(Cartesian) geometry keywords."
            )
        raise GridImportError(
            "Cartesian GRDECL grid is missing required spacing keyword(s): "
            + ", ".join(missing_geometry)
            + "."
        )

    unit_system = detect_unit_system(deck_file)
    map_axes = build_map_axes(deck_file)
    orientation = build_grid_orientation(deck_file)
    pinch_rec = deck_file.get("PINCH")
    pinch = pinch_rec["thickness"] if pinch_rec is not None else None
    if pinch is None and deck_file.has("PINCHOUT"):
        pinch = 1e-6

    meta: dict[str, typing.Any] = dict(metadata or {})
    meta.update(
        map_axes=map_axes,
        orientation=orientation,
        pinch=pinch,
        nx=nx,
        ny=ny,
        nz=nz,
        dimensions=dims,
    )

    assemble = assemble_corner_point_grid if is_corner_point else assemble_cartesian_grid
    try:
        grid = assemble(
            deck_file, nx, ny, nz, unit_system, meta, on_inverted_cells=on_inverted_cells
        )
    except GridImportError:
        raise
    except Exception as exc:
        raise GridImportError(
            f"Failed to construct grid from parsed GRDECL arrays: {exc}"
        ) from exc
    if orientation is not None:
        check_declared_orientation(orientation, grid=grid)
    return grid


def grid_geometry_requirements(
    is_corner_point: bool,
) -> dict[str, typing.Any]:
    """
    Returns the keywords a grid's geometry needs, as the `all_of`/`any_of` arguments of `find_missing`.

    :param is_corner_point: Whether the grid is corner-point (the deck has `COORD`) rather than
        Cartesian.
    :returns: A corner-point grid needs `COORD` and `ZCORN`. A Cartesian grid needs a spacing along
        each axis, as either the per-cell or the vector keyword (`TOPS` is optional).
    """
    if is_corner_point:
        return {"all_of": ("COORD", "ZCORN")}
    return {"any_of": (("DX", "DXV"), ("DY", "DYV"), ("DZ", "DZV"))}


def assemble_corner_point_grid(
    deck_file: DeckFile,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    unit_system: UnitSystem,
    meta: dict[str, typing.Any],
    on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
) -> Grid:
    """
    Builds a corner-point `bores.grids.base.Grid` from a parsed deck.

    :param deck_file: Parsed deck.
    :param nx: Grid extent in x.
    :param ny: Grid extent in y.
    :param nz: Grid extent in z.
    :param unit_system: Detected unit system.
    :param meta: Metadata dict (augmented in-place and passed to factory).
    :param on_inverted_cells: What to do with inverted active cells.
    :returns: Fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If `COORD` or `ZCORN` are missing or
        malformed.
    """
    coord = deck_file.get("COORD")
    if coord is None:
        raise GridImportError("GRDECL file is missing the required `COORD` keyword.")

    zcorn = deck_file.get("ZCORN")
    if zcorn is None:
        raise GridImportError("GRDECL file is missing the required `ZCORN` keyword.")

    actnum_flat = deck_file.get("ACTNUM")
    if actnum_flat is not None:
        actnum = actnum_flat.astype(np.int32, copy=False).reshape(nz, ny, nx)
    else:
        actnum = None

    zcorn = apply_zcorn_shifts(deck_file, np.asarray(zcorn).ravel(), nx, ny, nz).reshape(
        2 * nz, 2 * ny, 2 * nx
    )

    meta["source_format"] = "grdecl_corner_point"
    meta["actnum"] = actnum
    meta["coord"] = np.asarray(coord, dtype=np.float64).ravel()
    meta["zcorn"] = np.asarray(zcorn, dtype=np.float64).ravel()

    nnc_pairs, nnc_transmissibilities = build_nnc_arrays(deck_file, nx, ny, nz, unit_system)
    fault_records = build_fault_records(deck_file)
    multflt = build_multflt(deck_file)
    return make_corner_point_grid(
        on_inverted_cells=on_inverted_cells,
        coord=coord,
        zcorn=zcorn,
        actnum=actnum,
        unit_system=unit_system,
        metadata=meta,
        nnc_cell_indices=nnc_pairs,
        nnc_transmissibilities=nnc_transmissibilities,
        fault_records=fault_records,
        fault_transmissibility_multipliers=multflt,
        positive_x_transmissibility_multipliers=deck_file.get("MULTX"),
        negative_x_transmissibility_multipliers=deck_file.get("MULTX-"),
        positive_y_transmissibility_multipliers=deck_file.get("MULTY"),
        negative_y_transmissibility_multipliers=deck_file.get("MULTY-"),
        positive_z_transmissibility_multipliers=deck_file.get("MULTZ"),
        negative_z_transmissibility_multipliers=deck_file.get("MULTZ-"),
    )


def assemble_cartesian_grid(
    deck_file: DeckFile,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    unit_system: UnitSystem,
    meta: dict[str, typing.Any],
    on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
) -> Grid:
    """
    Builds a `bores.grids.base.Grid` from `TOPS` / `DX` / `DY` / `DZ` (per-cell) or
    `DXV` / `DYV` / `DZV` (vector) keywords.

    A deck with uniform spacing, a flat top surface and every cell active becomes a
    regular Cartesian grid. Anything else (a varying `TOPS` surface, `DZ` varying across
    columns, or inactive cells in `ACTNUM`) is built as a corner-point grid with vertical
    pillars so that no part of the deck's geometry is dropped. `DX` must be constant along
    y and z, and `DY` along x and z, since pillars are straight.

    Also reads `FAULTS`, `MULTFLT`, `NNC`, and all six `MULT*` arrays.

    :param deck_file: Parsed deck.
    :param nx: Grid extent in x.
    :param ny: Grid extent in y.
    :param nz: Grid extent in z.
    :param unit_system: Detected unit system.
    :param meta: Metadata dict passed to the factory.
    :param on_inverted_cells: What to do with inverted active cells.
    :returns: Fully initialised `bores.grids.base.Grid`.
    :raises GridImportError: If required keywords are missing or malformed, or `DX` / `DY`
        vary in a way vertical pillars cannot represent.
    """
    dx_cells = resolve_cell_spacing(deck_file, "DXV", "DX", nx, "x", nz, ny, nx)
    dy_cells = resolve_cell_spacing(deck_file, "DYV", "DY", ny, "y", nz, ny, nx)
    dz_cells = resolve_cell_spacing(deck_file, "DZV", "DZ", nz, "z", nz, ny, nx)
    for cells, name in ((dx_cells, "DX"), (dy_cells, "DY"), (dz_cells, "DZ")):
        if cells is None:
            raise GridImportError(
                f"Cartesian GRDECL grid is missing required spacing keyword `{name}` or `{name}V`."
            )
    assert dx_cells is not None and dy_cells is not None and dz_cells is not None

    dx_1d = uniform_along_other_axes(dx_cells, "x")
    dy_1d = uniform_along_other_axes(dy_cells, "y")
    if dx_1d is None:
        raise GridImportError(
            "`DX` varies along y or z, which a grid with straight pillars cannot represent."
        )
    if dy_1d is None:
        raise GridImportError(
            "`DY` varies along x or z, which a grid with straight pillars cannot represent."
        )

    tops_values = deck_file.get("TOPS")
    if tops_values is None:
        cell_tops = np.zeros((nz, ny, nx))
        cell_tops[1:] = np.cumsum(dz_cells, axis=0)[:-1]
    else:
        tops = np.asarray(tops_values, dtype=np.float64).ravel()
        if tops.size not in (nx * ny, nx * ny * nz):
            raise GridImportError(
                f"`TOPS` has {tops.size} values but expected {nx * ny} or {nx * ny * nz}."
            )
        # The deck repeats an `nx * ny` TOPS array to fill the grid, so layers that are all
        # identical mean only the top layer was given (the standard form).
        layers = np.resize(tops, (nz, ny, nx))
        if np.allclose(layers, layers[0], rtol=0.0, atol=0.0):
            cell_tops = np.empty((nz, ny, nx))
            cell_tops[0] = layers[0]
            cell_tops[1:] = cell_tops[0] + np.cumsum(dz_cells, axis=0)[:-1]
        else:
            cell_tops = layers

    actnum_values = deck_file.get("ACTNUM")
    actnum = (
        np.asarray(actnum_values, dtype=np.int32).reshape(nz, ny, nx)
        if actnum_values is not None
        else None
    )

    nnc_pairs, nnc_transmissibilities = build_nnc_arrays(deck_file, nx, ny, nz, unit_system)
    fault_records = build_fault_records(deck_file)
    multflt = build_multflt(deck_file)
    multipliers = {
        "positive_x_transmissibility_multipliers": deck_file.get("MULTX"),
        "negative_x_transmissibility_multipliers": deck_file.get("MULTX-"),
        "positive_y_transmissibility_multipliers": deck_file.get("MULTY"),
        "negative_y_transmissibility_multipliers": deck_file.get("MULTY-"),
        "positive_z_transmissibility_multipliers": deck_file.get("MULTZ"),
        "negative_z_transmissibility_multipliers": deck_file.get("MULTZ-"),
    }

    dz_1d = uniform_along_other_axes(dz_cells, "z")
    contiguous = bool(
        np.allclose(cell_tops[1:], cell_tops[:-1] + dz_cells[:-1], rtol=1e-9, atol=1e-9)
    )
    flat_top = bool(np.allclose(cell_tops[0], cell_tops[0, 0, 0], rtol=0.0, atol=1e-9))
    all_active = actnum is None or bool((actnum > 0).all())

    if (
        dz_1d is not None
        and contiguous
        and flat_top
        and all_active
        and not deck_file.has("ADDZCORN")
    ):
        meta["source_format"] = "grdecl_cartesian"
        return make_cartesian_grid(
            nx=nx,
            ny=ny,
            nz=nz,
            dx=dx_1d,  # type: ignore[arg-type]
            dy=dy_1d,  # type: ignore[arg-type]
            dz=dz_1d,  # type: ignore[arg-type]
            origin=(0.0, 0.0, float(cell_tops[0, 0, 0])),
            unit_system=unit_system,
            metadata=meta,
            fault_records=fault_records,
            fault_transmissibility_multipliers=multflt,
            nnc_cell_indices=nnc_pairs,
            nnc_transmissibilities=nnc_transmissibilities,
            **multipliers,  # type: ignore
        )

    pairs = count_laterally_disconnected_pairs(cell_tops, dz_cells, actnum)
    if pairs.disconnected:
        warnings.warn(
            f"{pairs.disconnected} of {pairs.total} pairs of side-by-side active cells do not "
            "overlap in depth, because the step in `TOPS` between them is at least the cell "
            "thickness. Cells are connected where their faces overlap, so no flow passes directly "
            "between the two cells of such a pair; each one flows to the cells of other layers "
            "that it touches across that side. If the layers are meant to be continuous, as in a "
            "dipping reservoir, give the grid with `COORD` and `ZCORN`.",
            stacklevel=get_external_stacklevel(),
        )
    coord, zcorn = cartesian_corner_point_arrays(dx_1d, dy_1d, cell_tops, dz_cells)
    zcorn = apply_zcorn_shifts(deck_file, zcorn.ravel(), nx, ny, nz).reshape(
        2 * nz, 2 * ny, 2 * nx
    )
    meta["source_format"] = "grdecl_corner_point"
    meta["dimensions"] = (nx, ny, nz)
    meta["coord"] = coord.ravel()
    meta["zcorn"] = zcorn.ravel()
    return make_corner_point_grid(
        on_inverted_cells=on_inverted_cells,
        coord=coord,  # type: ignore[arg-type]
        zcorn=zcorn,  # type: ignore[arg-type]
        actnum=actnum,
        unit_system=unit_system,
        metadata=meta,
        nnc_cell_indices=nnc_pairs,
        nnc_transmissibilities=nnc_transmissibilities,
        fault_records=fault_records,
        fault_transmissibility_multipliers=multflt,
        **multipliers,  # type: ignore
    )


GRDECL_SOURCES = frozenset({"grdecl_corner_point", "grdecl_cartesian"})


def build_grdecl_text(grid: Grid, *, actnum: ActNumArray | None = None) -> str:
    meta: typing.Mapping[str, typing.Any] = getattr(grid, "metadata", {}) or {}
    source_format: str = meta.get("source_format", "")
    if source_format not in GRDECL_SOURCES:
        raise GridExportError(
            f"Cannot export a `Grid` with `source_format={source_format!r}` to GRDECL. "
            "Only grids originally loaded by `load_grdecl()` support GRDECL export. "
            f"Supported source formats: {sorted(GRDECL_SOURCES)}."
        )
    if source_format == "grdecl_cartesian":
        return build_grdecl_cartesian_text(grid, actnum=actnum)
    return build_grdecl_corner_point_text(grid, actnum=actnum)


def _emit_specgrid(lines: list[str], nx: Integer, ny: Integer, nz: Integer) -> None:
    """Appends a `SPECGRID` block."""
    lines.append("SPECGRID")
    lines.append(f"  {nx}  {ny}  {nz}  1  F /")
    lines.append("")


def _emit_gridunit(lines: list[str], unit_system: UnitSystem) -> None:
    """Appends a `GRIDUNIT` block."""
    unit_str = US_TO_GRIDUNIT.get(unit_system, "FEET")
    lines.append("GRIDUNIT")
    lines.append(f"  '{unit_str}  ' '        ' /")
    lines.append("")


def _emit_gdorient(lines: list[str], orientation: GridOrientation) -> None:
    """Appends a `GDORIENT` block."""
    lines.append("GDORIENT")
    lines.append(
        f"  {INDEX_DIRECTION_TO_DECK[orientation.i_direction]}"
        f"  {INDEX_DIRECTION_TO_DECK[orientation.j_direction]}"
        f"  {INDEX_DIRECTION_TO_DECK[orientation.k_direction]}"
        f"  {DEPTH_DIRECTION_TO_DECK[orientation.depth_direction]}"
        f"  {HANDEDNESS_TO_DECK[orientation.handedness]}  /"
    )
    lines.append("")


def format_number(value: Number) -> str:
    """
    Writes a number with all its digits, so that reading the text gives the same number.

    :param value: A finite number.
    :returns: The number as text.
    :raises GridExportError: If `value` is not finite.
    """
    number = float(value)
    if not math.isfinite(number):
        raise GridExportError(f"Cannot write {number} to a GRDECL file: it is not finite.")
    return repr(number)


def check_name(name: str, *, what: str) -> str:
    """
    Checks a name that is written as a quoted string.

    :param name: The name.
    :param what: What it names, for the message.
    :returns: `name`.
    :raises GridExportError: If it cannot be written as one quoted string (see `check_deck_name`).
    """
    try:
        return check_deck_name(name, what=what)
    except ValueError as exc:
        raise GridExportError(str(exc)) from exc


def _emit_mapaxes(lines: list[str], map_axes: MapAxes) -> None:
    """Appends `MAPUNITS` and `MAPAXES` blocks."""
    # Order for MAPAXES: Y-axis point, origin, X-axis point
    my = map_axes.map_y_axis_point
    o = map_axes.origin
    mx = map_axes.map_x_axis_point

    unit_str = US_TO_MAPUNITS.get(map_axes.unit_system, "FEET")
    lines.append("MAPUNITS")
    lines.append(f"  '{unit_str}' /")
    lines.append("")

    lines.append("MAPAXES")
    lines.append(
        "  "
        + "  ".join(format_number(v) for v in (my[0], my[1], o[0], o[1], mx[0], mx[1]))
        + "  /"
    )
    lines.append("")


def _actnum_from_grid(grid: Grid) -> ActNumArray | None:
    """Builds the `ACTNUM` mask from the grid's cell statuses, or `None` if every cell is active."""
    if grid.cell_statuses is None or bool((grid.cell_statuses == int(CellStatus.ACTIVE)).all()):
        return None
    return typing.cast(
        ActNumArray, (grid.cell_statuses == int(CellStatus.ACTIVE)).astype(np.int32)
    )


def _emit_actnum(
    lines: list[str],
    actnum: ActNumArray,
    nx: Integer,
    ny: Integer,
    nz: Integer,
) -> None:
    """Appends an `ACTNUM` block in Fortran order (i fastest)."""
    actnum_array = np.asarray(actnum, dtype=np.int32)
    if actnum_array.size != nx * ny * nz:
        raise GridExportError(
            f"`actnum` has {actnum_array.size} entries but the grid has {nx * ny * nz} "
            f"cells ({nx} x {ny} x {nz})."
        )
    lines.append("")
    lines.append("ACTNUM")
    flat = actnum_array.reshape(nz, ny, nx).ravel()
    for i in range(0, len(flat), 20):
        chunk = flat[i : i + 20]
        lines.append("  " + "  ".join(str(int(v)) for v in chunk))
    lines.append("/")


def _emit_mult_array(
    lines: list[str],
    keyword: str,
    array: NumberArray[OneDimension],
    nx: Integer,
    ny: Integer,
    nz: Integer,
) -> None:
    """Appends a `MULT*` array block in Fortran order (i fastest)."""
    lines.append("")
    lines.append(keyword)
    flat = (
        np.asarray(array, dtype=np.float64).reshape(nz, ny, nx).transpose(2, 1, 0).ravel(order="F")
    )
    for i in range(0, len(flat), 6):
        chunk = flat[i : i + 6]
        lines.append("  " + "  ".join(format_number(v) for v in chunk))
    lines.append("/")


def _emit_mult_arrays(
    lines: list[str],
    grid: Grid,
    nx: Integer,
    ny: Integer,
    nz: Integer,
) -> None:
    """Emits all non-`None` `MULT*` arrays from `grid`."""
    pairs = [
        ("MULTX", grid.positive_x_transmissibility_multipliers),
        ("MULTX-", grid.negative_x_transmissibility_multipliers),
        ("MULTY", grid.positive_y_transmissibility_multipliers),
        ("MULTY-", grid.negative_y_transmissibility_multipliers),
        ("MULTZ", grid.positive_z_transmissibility_multipliers),
        ("MULTZ-", grid.negative_z_transmissibility_multipliers),
    ]
    for kw, array in pairs:
        if array is not None:
            _emit_mult_array(lines, kw, array, nx, ny, nz)


def _emit_faults(lines: list[str], grid: Grid, nx: Integer, ny: Integer) -> None:
    """
    Appends a `FAULTS` block to `lines` covering all named faults on the grid.

    Each face in `grid.fault_face_indices` is looked up in `grid.face_cell_indices` to recover
    its two adjacent cells, which are converted to 1-based IJK and compared to infer the face
    direction.

    Faces whose cells have identical IJK in all three directions (degenerate connections) are
    skipped with a warning.

    Does nothing if `grid.fault_face_indices` is absent or empty.

    :param lines: Output text lines list, mutated in-place.
    :param grid: Source grid.
    :param nx: Grid dimension in x.
    :param ny: Grid dimension in y.
    :param nz: Grid dimension in z.
    """
    if not grid.fault_face_indices:
        return

    def _flat_to_ijk(flat: int) -> tuple[int, int, int]:
        i = flat % nx
        j = (flat // nx) % ny
        k = flat // (nx * ny)
        # Add 1, to move from 0-based to 1-based indexing which decks use
        return (i + 1, j + 1, k + 1)

    def _fault_line(fault_name: str, label: str, cell_a: int, cell_b: int) -> str | None:
        """
        Returns one `FAULTS` record for the face between two adjacent cells, anchored on the
        lower-indexed cell and pointing to its positive side (`X`, `Y` or `Z`).
        """
        ai, aj, ak = _flat_to_ijk(cell_a)
        bi, bj, bk = _flat_to_ijk(cell_b)
        if bi != ai:
            face_dir = "X"
            ai, aj, ak = min((ai, aj, ak), (bi, bj, bk), key=lambda ijk: ijk[0])
        elif bj != aj:
            face_dir = "Y"
            ai, aj, ak = min((ai, aj, ak), (bi, bj, bk), key=lambda ijk: ijk[1])
        elif bk != ak:
            face_dir = "Z"
            ai, aj, ak = min((ai, aj, ak), (bi, bj, bk), key=lambda ijk: ijk[2])
        else:
            warnings.warn(
                f"Fault {fault_name!r}: {label} connects cells with "
                f"identical IJK ({ai},{aj},{ak}) - cannot determine direction. "
                f"Skipping.",
                stacklevel=4,
            )
            return None
        return (
            f"  '{check_name(fault_name, what='fault name')}'"
            f"  {ai}  {ai}  {aj}  {aj}  {ak}  {ak}  '{face_dir}'  /"
        )

    lines.append("")
    lines.append("FAULTS")

    for fault_name, face_indices in sorted(grid.fault_face_indices.items()):
        for face_idx in face_indices:
            owner = grid.face_cell_indices[face_idx, 0]
            neighbour = grid.face_cell_indices[face_idx, 1]
            if owner < 0 or neighbour < 0:
                continue
            line = _fault_line(fault_name, f"face {face_idx}", int(owner), int(neighbour))
            if line is not None:
                lines.append(line)

    lines.append("/")
    lines.append("")


def _emit_multflt(lines: list[str], grid: Grid) -> None:
    """Appends a `MULTFLT` block from `grid.fault_transmissibility_multipliers`."""
    if not grid.fault_transmissibility_multipliers:
        return
    lines.append("")
    lines.append("MULTFLT")
    for name, mult in sorted(grid.fault_transmissibility_multipliers.items()):
        lines.append(f"  '{check_name(name, what='fault name')}'  {format_number(mult)}  /")
    lines.append("/")
    lines.append("")


def _emit_nnc(lines: list[str], grid: Grid, nx: Integer, ny: Integer) -> None:
    """
    Emits an `NNC` block with the flow transmissibility of every NNC, in the deck's volume unit.
    """
    if grid.nnc_cell_indices is None or grid.nnc_transmissibilities is None:
        return

    volume_factor = get_deck_nnc_volume_factor(grid.unit_system)

    def _flat_to_ijk(flat: Integer) -> tuple[Integer, Integer, Integer]:
        i = flat % nx
        j = (flat // nx) % ny
        k = flat // (nx * ny)
        return i + 1, j + 1, k + 1

    nnc_lines: list[str] = []
    for (c1, c2), transmissibility in zip(
        grid.nnc_cell_indices, grid.nnc_transmissibilities, strict=True
    ):
        i1, j1, k1 = _flat_to_ijk(int(c1))
        i2, j2, k2 = _flat_to_ijk(int(c2))
        nnc_lines.append(
            f"  {i1}  {j1}  {k1}  {i2}  {j2}  {k2}  {format_number(transmissibility / volume_factor)}  /"
        )

    lines.append("")
    lines.append("NNC")
    lines.extend(nnc_lines)
    lines.append("/")
    lines.append("")


def _emit_pinch(
    lines: list[str],
    meta: typing.Mapping[str, typing.Any],
) -> None:
    """
    Emits a `PINCH` block when the pinch tolerance is stored in metadata.

    :param lines: Output text lines list.
    :param meta: Grid metadata mapping; reads `meta["pinch"]`.
    """
    pinch = meta.get("pinch")
    if pinch is None:
        return
    lines.append("")
    lines.append("PINCH")
    lines.append(f"  {format_number(pinch)}  /")
    lines.append("")


@numba.njit(cache=True, parallel=True)
def compute_cell_bounds_from_vertices(
    local_vertices: NumberArray[TwoDimensions],
    cell_face_offsets: IntArray[OneDimension],
    cell_face_indices: IntArray[OneDimension],
    face_vertex_offsets: IntArray[OneDimension],
    face_vertex_indices: IntArray[OneDimension],
    n_cells: int,
) -> tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]:
    """
    Returns per-cell (min, max) over each cell's own vertices, walked via
    cell -> face -> vertex CSR connectivity.

    :param local_vertices: Shape `(n_vertices, 3)`.
    :param cell_face_offsets: Shape `(n_cells + 1,)` CSR offsets.
    :param cell_face_indices: Shape `(n_cell_face,)` face index per
        (cell, face) occurrence.
    :param face_vertex_offsets: Shape `(n_faces + 1,)` CSR offsets.
    :param face_vertex_indices: Shape `(n_face_vertex,)` vertex index per
        (face, vertex) occurrence.
    :param n_cells: Number of cells.
    :returns: `(cell_min, cell_max)`, each shape `(n_cells, 3)`.
    """
    cell_min = np.empty((n_cells, 3), dtype=local_vertices.dtype)
    cell_max = np.empty((n_cells, 3), dtype=local_vertices.dtype)

    for cell_idx in numba.prange(n_cells):
        xmin = ymin = zmin = np.inf
        xmax = ymax = zmax = -np.inf
        face_start = cell_face_offsets[cell_idx]
        face_end = cell_face_offsets[cell_idx + 1]

        for f in range(face_start, face_end):
            face_idx = cell_face_indices[f]
            vertex_start = face_vertex_offsets[face_idx]
            vertex_end = face_vertex_offsets[face_idx + 1]

            for v in range(vertex_start, vertex_end):
                vertex_idx = face_vertex_indices[v]
                x = local_vertices[vertex_idx, 0]
                y = local_vertices[vertex_idx, 1]
                z = local_vertices[vertex_idx, 2]

                if x < xmin:
                    xmin = x
                if x > xmax:
                    xmax = x

                if y < ymin:
                    ymin = y
                if y > ymax:
                    ymax = y

                if z < zmin:
                    zmin = z
                if z > zmax:
                    zmax = z

        cell_min[cell_idx, 0] = xmin
        cell_min[cell_idx, 1] = ymin
        cell_min[cell_idx, 2] = zmin
        cell_max[cell_idx, 0] = xmax
        cell_max[cell_idx, 1] = ymax
        cell_max[cell_idx, 2] = zmax

    return cell_min, cell_max  # type: ignore[return-value]


def compute_local_cartesian_cell_bounds(
    grid: Grid, map_axes: MapAxes
) -> tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]:
    """
    Recomputes each cell's axis-aligned bounding box in local (pre-`MAPAXES`)
    space, from the grid's (map-space) vertex positions.

    `grid.cell_min_xyz`/`grid.cell_max_xyz` can't be inverse-rotated
    directly to get this: an axis-aligned bounding box computed in map
    space doesn't correspond to the local-space bounding box of the same
    cell once you rotate it back - a rotated box's AABB is, in general,
    larger than the box itself along the new axes. Unlike the corner-point
    writer (`rederive_corner_point_arrays`), Cartesian cells have no "z is
    a free axis" shortcut to fall back on, since `MAPAXES` generally
    rotates their edges away from the map-space X/Y axes entirely. So this
    re-derives the bound from each cell's actual vertices, individually
    inverse-transformed, rather than from the already-computed (map-space)
    per-cell AABB.

    :param grid: A Cartesian `Grid` whose `vertex_coordinates` are in map
        space (i.e. built with `apply_map_axes=True`, the default).
    :param map_axes: The `MAPAXES` that was applied when building `grid`.
    :returns: `(cell_min_xyz, cell_max_xyz)`, each shape `(n_cells, 3)`, in
        local space.
    """
    local_xy = get_map_axes_xy_inverse(
        xy=grid.vertex_coordinates[:, :2],  # type: ignore[arg-type]
        map_axes=map_axes,
    )
    local_vertices = np.column_stack([local_xy, grid.vertex_coordinates[:, 2]])
    return compute_cell_bounds_from_vertices(
        local_vertices=local_vertices,  # type: ignore[arg-type]
        cell_face_offsets=grid.cell_face_offsets,
        cell_face_indices=grid.cell_face_indices,
        face_vertex_offsets=grid.face_vertex_offsets,
        face_vertex_indices=grid.face_vertex_indices,
        n_cells=grid.n_cells,
    )


def build_grdecl_cartesian_text(grid: Grid, *, actnum: ActNumArray | None = None) -> str:
    """
    Builds a GRDECL text representation for a Cartesian grid.

    Emits (in order): `SPECGRID`, `GRIDUNIT`, `MAPAXES` (if present),
    `TOPS`, `DXV`, `DYV`, `DZV`, `ACTNUM` (if present),
    `MULTX` / `MULTY` / `MULTZ` / `-` variants (if present),
    `FAULTS` (if present), `MULTFLT` (if present),
    `NNC` (if present), `PINCH` (if present).

    :param grid: Cartesian grid with `source_format = "grdecl_cartesian"`
        in metadata.
    :param actnum: Optional active-cell mask; falls back to
        `grid.metadata["actnum"]`.
    :returns: GRDECL text string.
    """
    meta: typing.Mapping[str, typing.Any] = getattr(grid, "metadata", {}) or {}

    if grid.dimensions is not None:
        nx, ny, nz = grid.dimensions
    else:
        nx = meta.get("nx")
        ny = meta.get("ny")
        nz = meta.get("nz")
        if nx is None or ny is None or nz is None:
            nx, ny, nz = 1, 1, grid.n_cells

    n_cells = nx * ny * nz
    if n_cells != grid.n_cells:
        raise GridExportError(
            f"Stored dimensions ({nx}x{ny}x{nz}={n_cells}) do not match "
            f"`grid.n_cells={grid.n_cells}`."
        )

    lines: list[str] = []

    _emit_specgrid(lines, nx, ny, nz)
    _emit_gridunit(lines, grid.unit_system)

    orientation: GridOrientation | None = meta.get("orientation")
    if orientation is not None and not orientation.is_default:
        _emit_gdorient(lines, orientation)

    map_axes: MapAxes | None = meta.get("map_axes")
    if map_axes is not None:
        _emit_mapaxes(lines, map_axes)
        # grid.cell_min_xyz/cell_max_xyz are in map space; TOPS/DXV/DYV/DZV
        # need local-space bounds so they stay consistent with the `MAPAXES`
        # card just emitted above (see `compute_local_cartesian_cell_bounds`).
        cell_min_xyz, cell_max_xyz = compute_local_cartesian_cell_bounds(grid, map_axes)
    else:
        cell_min_xyz, cell_max_xyz = grid.cell_min_xyz, grid.cell_max_xyz

    # TOPS - use the top-layer cell minimum z values.
    # Order: i fastest (Fortran order, or C order with transposed axes).
    top_layer_indices = [i + j * nx for j in range(ny) for i in range(nx)]
    tops_vals = cell_min_xyz[top_layer_indices, 2]
    lines.append("TOPS")
    for i in range(0, len(tops_vals), 6):
        chunk = tops_vals[i : i + 6]
        lines.append("  " + "  ".join(format_number(v) for v in chunk))
    lines.append("/")
    lines.append("")

    # DXV / DYV / DZV - one representative value per cell count.
    # We extract from cell bounding boxes: first j=0, k=0 row for DXV; etc.
    dx_vals = cell_max_xyz[:nx, 0] - cell_min_xyz[:nx, 0]
    lines.append("DXV")
    lines.append("  " + "  ".join(format_number(v) for v in dx_vals))
    lines.append("/")
    lines.append("")

    # DYV: cells at i=0, k=0 -> indices 0, nx, 2*nx, …
    dy_indices = np.arange(ny) * nx
    dy_vals = cell_max_xyz[dy_indices, 1] - cell_min_xyz[dy_indices, 1]
    lines.append("DYV")
    lines.append("  " + "  ".join(format_number(v) for v in dy_vals))
    lines.append("/")
    lines.append("")

    # DZV: cells at i=0, j=0, k=0..nz-1 -> indices 0, nx*ny, 2*nx*ny, …
    dz_indices = np.arange(nz) * nx * ny
    dz_vals = cell_max_xyz[dz_indices, 2] - cell_min_xyz[dz_indices, 2]
    lines.append("DZV")
    lines.append("  " + "  ".join(format_number(v) for v in dz_vals))
    lines.append("/")
    lines.append("")

    effective_actnum = actnum if actnum is not None else _actnum_from_grid(grid)
    if effective_actnum is not None:
        _emit_actnum(lines, effective_actnum, nx, ny, nz)

    _emit_mult_arrays(lines, grid, nx, ny, nz)
    _emit_faults(lines, grid, nx, ny)
    _emit_multflt(lines, grid)
    _emit_nnc(lines, grid, nx, ny)
    _emit_pinch(lines, meta)
    return "\n".join(lines)


def build_grdecl_corner_point_text(grid: Grid, *, actnum: ActNumArray | None = None) -> str:
    """
    Builds a GRDECL text representation for a corner-point grid.

    Emits (in order): `SPECGRID`, `GRIDUNIT`, `MAPAXES` (if present),
    `COORD`, `ZCORN`, `ACTNUM` (if present),
    `MULTX` / `MULTY` / `MULTZ` / `-` variants (if present),
    `FAULTS` (if present), `MULTFLT` (if present),
    `NNC` (if present), `PINCH` (if present).

    :param grid: Corner-point grid with `source_format = "grdecl_corner_point"`
        in metadata.
    :param actnum: Optional active-cell mask.
    :returns: GRDECL text string.
    """
    coord, zcorn, nx, ny, nz = rederive_corner_point_arrays(grid)
    meta: typing.Mapping[str, typing.Any] = getattr(grid, "metadata", {}) or {}

    lines: list[str] = []

    _emit_specgrid(lines, nx, ny, nz)
    _emit_gridunit(lines, grid.unit_system)

    orientation: GridOrientation | None = meta.get("orientation")
    if orientation is not None and not orientation.is_default:
        _emit_gdorient(lines, orientation)

    map_axes: MapAxes | None = meta.get("map_axes")
    if map_axes is not None:
        _emit_mapaxes(lines, map_axes)

    # COORD (ny + 1, nx + 1, 6)
    # Already in COORD order, so we flatten and write as is
    lines.append("COORD")
    flat_coord = coord.reshape(-1, 6)
    for row in flat_coord:
        x1, y1, z1, x2, y2, z2 = row
        lines.append("  " + "  ".join(format_number(v) for v in (x1, y1, z1, x2, y2, z2)))
    lines.append("/")
    lines.append("")

    # ZCORN (nz*2, ny*2, nx*2)
    # We flatten the 3D array; x vary fastest, and z slowest which is the order a deck writes it in
    lines.append("ZCORN")
    flat_zcorn = zcorn.ravel()
    for i in range(0, len(flat_zcorn), 6):
        chunk = flat_zcorn[i : i + 6]
        lines.append("  " + "  ".join(format_number(v) for v in chunk))
    lines.append("/")
    lines.append("")

    effective_actnum = actnum if actnum is not None else _actnum_from_grid(grid)
    if effective_actnum is not None:
        _emit_actnum(lines, effective_actnum, nx, ny, nz)

    _emit_mult_arrays(lines, grid, nx, ny, nz)
    _emit_faults(lines, grid, nx, ny)
    _emit_multflt(lines, grid)
    _emit_nnc(lines, grid, nx, ny)
    _emit_pinch(lines, meta)
    return "\n".join(lines)
