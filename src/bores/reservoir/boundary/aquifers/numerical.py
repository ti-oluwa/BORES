"""
Numerical aquifers (`AQUNUM` and `AQUCON`).

A numerical aquifer is a chain of grid cells that are given an aquifer's volume, depth and rock
and are joined to the reservoir by non-neighbour connections. The solver sees ordinary cells and
ordinary connections, so nothing in it knows about them: `NumericalAquifers.apply` rewrites the
grid, rock and regions, and the aquifer is what the rewritten cells and connections are.

References:


Behaviour followed: `AQUNUM` and `AQUCON` define a chain of cells with an aquifer's volume, depth
and rock, joined to the grid by non-neighbour connections. No paper is cited.
"""

import typing

import attrs
import numba
import numpy as np
from typing_extensions import Self

from bores.datastructures import GridDimensions
from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.grids.base import CellStatus, Grid
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Permeability, Rock
from bores.reservoir.state import ReservoirState
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberOrArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)
from bores.units import get_darcy_flow_constant

__all__ = [
    "AquiferConnection",
    "NumericalAquifer",
    "NumericalAquiferCell",
    "NumericalAquifers",
    "compute_aquifer_cell_transmissibility",
    "compute_cell_axes",
    "compute_chain_transmissibilities",
    "compute_connection_transmissibility",
    "compute_side_geometry",
]

FACES = ("I-", "I+", "J-", "J+", "K-", "K+")
"""The faces of a cell a connection can be made to."""


@numba.njit(cache=True)
def compute_aquifer_cell_transmissibility(
    area: NumberOrArray[OneDimension],
    length: NumberOrArray[OneDimension],
    permeability: NumberOrArray[OneDimension],
) -> NumberOrArray[OneDimension]:
    """
    The geometric transmissibility of half an aquifer cell, `2 k A / L`: from its centre to its
    end, `k A / (L / 2)`.

    :param area: Cross-section of the cell, or of each of several cells.
    :param length: Length of the cell along the flow, or of each cell.
    :param permeability: Permeability, or of each cell.
    :returns: The geometric transmissibility, before the Darcy constant, of one cell or of each.
    """
    return 2.0 * permeability * area / length  # type: ignore[return-value]


@numba.njit(cache=True)
def compute_chain_transmissibilities(
    areas: CellArray,
    lengths: CellArray,
    permeabilities: CellArray,
    darcy_constant: Number,
) -> CellArray:
    """
    The flow transmissibility between each cell of an aquifer and the next one, the two halves in
    series: `1 / (1 / T_i + 1 / T_{i+1})` with `T = 2 k A / L`.

    :param areas: Shape `(n,)`, the cells' cross-sections, in record order.
    :param lengths: Shape `(n,)`, the cells' lengths.
    :param permeabilities: Shape `(n,)`, the cells' permeabilities.
    :param darcy_constant: `get_darcy_flow_constant` of the unit system.
    :returns: Shape `(n - 1,)`, the transmissibility of each link.
    """
    half = compute_aquifer_cell_transmissibility(areas, lengths, permeabilities)
    return darcy_constant * half[:-1] * half[1:] / (half[:-1] + half[1:])  # type: ignore[return-value]


def compute_cell_axes(*, grid: Grid) -> FloatArray[ThreeDimensions]:
    """
    The direction in which `i`, `j` and `k` increase through each cell, as unit vectors.

    A cell's axis is the mean of the vectors to its active neighbours' centres along the index
    (the next one minus itself, the previous one subtracted from itself), so a grid turned or bent
    in space keeps its own `I-` and `J-`. A cell with no active neighbour along an axis takes
    the mean of the grid's, and a grid without dimensions takes `x`, `y` and `z`.

    :param grid: The grid, before the aquifer cells are rewritten.
    :returns: Shape `(3, n_cells, 3)`, the unit vector of each index axis of each cell.
    """
    assert grid.cell_centroids is not None and grid.cell_statuses is not None
    n_cells = grid.n_cells
    axes = np.zeros((3, n_cells, 3), dtype=np.float64)
    if grid.dimensions is None:
        for axis in range(3):
            axes[axis, :, axis] = 1.0
        return axes

    centroids = np.asarray(grid.cell_centroids, dtype=np.float64)
    active = np.asarray(grid.cell_statuses) == int(CellStatus.ACTIVE)
    nx, ny, nz = grid.dimensions
    flat = np.arange(n_cells, dtype=np.int64).reshape(nz, ny, nx)
    for axis, array_axis in enumerate((2, 1, 0)):
        low = np.take(flat, np.arange(flat.shape[array_axis] - 1), axis=array_axis).ravel()
        high = np.take(flat, np.arange(1, flat.shape[array_axis]), axis=array_axis).ravel()
        both = active[low] & active[high]
        low, high = low[both], high[both]
        steps = centroids[high] - centroids[low]
        for end in (low, high):
            for component in range(3):
                axes[axis, :, component] += np.bincount(
                    end, weights=steps[:, component], minlength=n_cells
                )
        fallback = steps.mean(axis=0) if len(steps) else np.eye(3)[axis]
        lengths = np.linalg.norm(axes[axis], axis=1)
        missing = lengths <= 0.0
        axes[axis, missing] = fallback
        lengths[missing] = np.linalg.norm(fallback)
        axes[axis] /= lengths[:, None]
    return axes


def compute_side_geometry(
    *, grid: Grid
) -> tuple[FloatArray[TwoDimensions], FloatArray[TwoDimensions]]:
    """
    The geometry of each cell's six sides, from the faces the grid keeps.

    A face belongs to the side of its cell that its outward normal mostly points along, measured
    on the cell's own index axes (`compute_cell_axes`) so a grid turned in space still has its
    `I-` and `J-`; a side made of several faces sums them. For each face the geometric factor is
    the one the grid's own transmissibility uses, `A |n . c| / |c|^2` with `c` from the cell's
    centre to the centre of its side (`Grid.face_side_offsets`, else to the face's centre), so a
    connection to a skewed or tilted cell takes the area and distance of the face itself and
    not the cell's volume over its size. On a box this is `A / (d / 2)`.

    :param grid: The grid, before the aquifer cells are rewritten.
    :returns: The factor and the area of each side, each of shape `(6, n_cells)`, sides in the
        order `X+, X-, Y+, Y-, Z+, Z-`.
    """
    assert grid.cell_centroids is not None
    n_cells = grid.n_cells
    factors = np.zeros(6 * n_cells, dtype=np.float64)
    totals = np.zeros(6 * n_cells, dtype=np.float64)
    face_areas = np.asarray(grid.face_areas, dtype=np.float64)
    axes = compute_cell_axes(grid=grid)
    for slot in (0, 1):
        cells = np.asarray(grid.face_cell_indices[:, slot])
        faces = np.flatnonzero(cells >= 0)
        cells = cells[faces]
        normals = np.asarray(grid.face_unit_normals)[faces] * (1.0 if slot == 0 else -1.0)
        if grid.face_side_offsets is not None:
            offsets = np.asarray(grid.face_side_offsets)[faces, slot, :]
        else:
            offsets = np.asarray(grid.face_centroids)[faces] - grid.cell_centroids[cells]
        squared = np.einsum("fi,fi->f", offsets, offsets)
        projected = np.abs(np.einsum("fi,fi->f", normals, offsets))
        factor = np.divide(
            face_areas[faces] * projected, squared, out=np.zeros(len(faces)), where=squared > 0.0
        )
        along = np.einsum("fi,afi->fa", normals, axes[:, cells, :])
        axis = np.argmax(np.abs(along), axis=1)
        towards_positive = along[np.arange(len(faces)), axis] > 0.0
        position = (2 * axis + np.where(towards_positive, 0, 1)) * n_cells + cells
        factors += np.bincount(position, weights=factor, minlength=6 * n_cells)
        totals += np.bincount(position, weights=face_areas[faces], minlength=6 * n_cells)
    return factors.reshape(6, n_cells), totals.reshape(6, n_cells)


@numba.njit(cache=True)
def compute_connection_transmissibility(
    aquifer_half: NumberOrArray[OneDimension],
    reservoir_half: NumberOrArray[OneDimension],
    multiplier: Number,
    darcy_constant: Number,
) -> NumberOrArray[OneDimension]:
    """
    The flow transmissibility between an aquifer's first cell and a reservoir cell: the two
    halves in series, times the record's multiplier.

    :param aquifer_half: Geometric half-transmissibility of the aquifer cell, or of each connection.
    :param reservoir_half: Geometric half-transmissibility of the reservoir cell's face, or of each
        connection.
    :param multiplier: `AQUCON`'s transmissibility multiplier.
    :param darcy_constant: `get_darcy_flow_constant` of the unit system.
    :returns: The transmissibility.
    """
    return (  # type: ignore[return-value]
        darcy_constant
        * multiplier
        * aquifer_half
        * reservoir_half
        / (aquifer_half + reservoir_half)
    )


@numba.njit(cache=True)
def compute_reservoir_face_halves(
    i_first: Integer,
    i_last: Integer,
    j_first: Integer,
    j_last: Integer,
    k_first: Integer,
    k_last: Integer,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    direction: Integer,
    step: Integer,
    side_geometry: CellArray,
    side_areas: CellArray,
    permeability: CellArray,
    net_to_gross: CellArray,
    multipliers: CellArray,
    has_multipliers: Boolean,
    reservoir_active: BooleanCellArray,
    allow_internal: Boolean,
) -> tuple[IntArray[OneDimension], CellArray, CellArray]:
    """
    The geometric half-transmissibility of one side of each reservoir cell of a box, `m k G` with
    `G` the side's geometric factor (`compute_side_geometry`, the cell's own face areas and the
    distance to them, so a skewed cell is not taken for a box). Net-to-gross scales the
    permeability of the `I` and `J` sides only.

    A cell is left out if it is not a reservoir cell (inactive, or an aquifer cell), if its
    neighbour across the face is a reservoir cell and `allow_internal` is off, or if the half is
    not positive. Nothing is allocated beyond the three results, and the box is walked, not listed.

    :param i_first: First `i` of the box, 0-based.
    :param i_last: Last `i` of the box, inclusive.
    :param j_first: First `j` of the box.
    :param j_last: Last `j` of the box.
    :param k_first: First `k` of the box.
    :param k_last: Last `k` of the box.
    :param nx: Cells in x.
    :param ny: Cells in y.
    :param nz: Cells in z.
    :param direction: The axis of the face, 0, 1 or 2.
    :param step: `1` for a face on the positive side of its cell, `-1` for the negative one.
    :param side_geometry: Shape `(n_cells,)`, `G` of the side the connection is on.
    :param side_areas: Shape `(n_cells,)`, the area of that side.
    :param permeability: Shape `(n_cells,)`, along `direction`.
    :param net_to_gross: Shape `(n_cells,)`.
    :param multipliers: Shape `(n_cells,)`, the `MULT` of the face's side; unread if
        `has_multipliers` is off.
    :param has_multipliers: Whether `multipliers` applies.
    :param reservoir_active: Shape `(n_cells,)`, the cells the aquifer may connect to.
    :param allow_internal: Whether a face with an active neighbour is kept.
    :returns: The cells kept, their halves and their face areas.
    """
    count = (i_last - i_first + 1) * (j_last - j_first + 1) * (k_last - k_first + 1)
    cells = np.empty(count, dtype=np.int64)
    halves = np.empty(count, dtype=np.float64)
    areas = np.empty(count, dtype=np.float64)
    kept = 0
    for k in range(k_first, k_last + 1):
        for j in range(j_first, j_last + 1):
            for i in range(i_first, i_last + 1):
                cell = i + nx * (j + ny * k)
                if not reservoir_active[cell]:
                    continue
                if not allow_internal:
                    ni = i + (step if direction == 0 else 0)
                    nj = j + (step if direction == 1 else 0)
                    nk = k + (step if direction == 2 else 0)
                    if (
                        0 <= ni < nx
                        and 0 <= nj < ny
                        and 0 <= nk < nz
                        and reservoir_active[ni + nx * (nj + ny * nk)]
                    ):
                        continue

                area = side_areas[cell]
                face_permeability = permeability[cell]
                if direction < 2:
                    face_permeability *= net_to_gross[cell]

                half = face_permeability * side_geometry[cell]
                if has_multipliers:
                    half *= multipliers[cell]
                if not half > 0.0:
                    continue

                cells[kept] = cell
                halves[kept] = half
                areas[kept] = area
                kept += 1
    return cells[:kept], halves[:kept], areas[:kept]  # type: ignore[return-value]


@numba.njit(cache=True)
def compute_aquifer_connections(
    aquifer_offsets: IntArray[OneDimension],
    areas: CellArray,
    lengths: CellArray,
    permeabilities: CellArray,
    cells: IntArray[OneDimension],
    connection_offsets: IntArray[OneDimension],
    boxes: IntArray[TwoDimensions],
    directions: IntArray[OneDimension],
    steps: IntArray[OneDimension],
    connection_multipliers: CellArray,
    uses_face_area: BooleanCellArray,
    allow_internal: BooleanCellArray,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    side_geometries: FloatArray[TwoDimensions],
    side_areas: FloatArray[TwoDimensions],
    cell_permeabilities: tuple[CellArray, CellArray, CellArray],
    net_to_gross: CellArray,
    side_multipliers: tuple[CellArray, CellArray, CellArray, CellArray, CellArray, CellArray],
    has_side_multipliers: BooleanCellArray,
    reservoir_active: BooleanCellArray,
    darcy_constant: Number,
) -> tuple[IntArray[TwoDimensions], CellArray]:
    """
    Every connection of every numerical aquifer, in one pass: the links of each aquifer's chain
    and, from its first cell, one to each reservoir cell its `AQUCON` records reach.

    Aquifers and connections are given flat, with offsets: aquifer `a` owns the cells
    `aquifer_offsets[a]:aquifer_offsets[a + 1]` and the connections
    `connection_offsets[a]:connection_offsets[a + 1]`. A connection is a box of cells, a face
    (`directions` and `steps`) and its options.

    :param aquifer_offsets: Shape `(n_aquifers + 1,)`.
    :param areas: Shape `(n_aquifer_cells,)`, the cells' cross-sections, in record order.
    :param lengths: Shape `(n_aquifer_cells,)`.
    :param permeabilities: Shape `(n_aquifer_cells,)`.
    :param cells: Shape `(n_aquifer_cells,)`, the cells' flat indices.
    :param connection_offsets: Shape `(n_aquifers + 1,)`.
    :param boxes: Shape `(n_connections, 6)`, `i_first, i_last, j_first, j_last, k_first,
        k_last`, 0-based and inclusive.
    :param directions: Shape `(n_connections,)`, the axis of the face.
    :param steps: Shape `(n_connections,)`, `1` for a face on the positive side, else `-1`.
    :param connection_multipliers: Shape `(n_connections,)`, the records' multipliers.
    :param uses_face_area: Shape `(n_connections,)`, `TRANS_OPTION 1`.
    :param allow_internal: Shape `(n_connections,)`.
    :param nx: Cells in x.
    :param ny: Cells in y.
    :param nz: Cells in z.
    :param side_geometries: Shape `(6, n_cells)`, `compute_side_geometry`'s factors, sides in
        the order `X+, X-, Y+, Y-, Z+, Z-`.
    :param side_areas: Shape `(6, n_cells)`, the area of each side.
    :param cell_permeabilities: The rock's permeability along x, y and z.
    :param net_to_gross: Shape `(n_cells,)`.
    :param side_multipliers: The grid's six `MULT` arrays, `X+, X-, Y+, Y-, Z+, Z-`. An array that
        is absent is empty, and `has_side_multipliers` says so.
    :param has_side_multipliers: Shape `(6,)`.
    :param reservoir_active: Shape `(n_cells,)`, the cells an aquifer may connect to.
    :param darcy_constant: `get_darcy_flow_constant` of the unit system.
    :returns: The cell pairs and the flow transmissibility of each, chains first within an
        aquifer, then its connections.
    """
    n_aquifers = aquifer_offsets.shape[0] - 1
    capacity = 0
    for aquifer in range(n_aquifers):
        capacity += aquifer_offsets[aquifer + 1] - aquifer_offsets[aquifer] - 1
        for connection in range(connection_offsets[aquifer], connection_offsets[aquifer + 1]):
            capacity += (
                (boxes[connection, 1] - boxes[connection, 0] + 1)
                * (boxes[connection, 3] - boxes[connection, 2] + 1)
                * (boxes[connection, 5] - boxes[connection, 4] + 1)
            )

    pairs = np.empty((capacity, 2), dtype=np.int64)
    values = np.empty(capacity, dtype=np.float64)
    count = 0
    for aquifer in range(n_aquifers):
        first = aquifer_offsets[aquifer]
        last = aquifer_offsets[aquifer + 1]
        chain = compute_chain_transmissibilities(
            areas=areas[first:last],  # type: ignore[arg-type]
            lengths=lengths[first:last],  # type: ignore[arg-type]
            permeabilities=permeabilities[first:last],  # type: ignore[arg-type]
            darcy_constant=darcy_constant,
        )
        for link in range(chain.shape[0]):
            pairs[count, 0] = cells[first + link]
            pairs[count, 1] = cells[first + link + 1]
            values[count] = chain[link]
            count += 1

        for connection in range(connection_offsets[aquifer], connection_offsets[aquifer + 1]):
            direction = directions[connection]
            side = 2 * direction + (0 if steps[connection] > 0 else 1)
            reached, halves, face_areas = compute_reservoir_face_halves(
                i_first=boxes[connection, 0],
                i_last=boxes[connection, 1],
                j_first=boxes[connection, 2],
                j_last=boxes[connection, 3],
                k_first=boxes[connection, 4],
                k_last=boxes[connection, 5],
                nx=nx,
                ny=ny,
                nz=nz,
                direction=direction,
                step=steps[connection],
                side_geometry=side_geometries[side],  # type: ignore[arg-type]
                side_areas=side_areas[side],  # type: ignore[arg-type]
                permeability=cell_permeabilities[direction],
                net_to_gross=net_to_gross,
                multipliers=side_multipliers[side],
                has_multipliers=has_side_multipliers[side],  # type: ignore[arg-type]
                reservoir_active=reservoir_active,
                allow_internal=allow_internal[connection],
            )

            for position in range(reached.shape[0]):
                aquifer_half = compute_aquifer_cell_transmissibility(
                    face_areas[position] if uses_face_area[connection] else areas[first],  # type: ignore[arg-type]
                    lengths[first],  # type: ignore[arg-type]
                    permeabilities[first],  # type: ignore[arg-type]
                )
                pairs[count, 0] = cells[first]
                pairs[count, 1] = reached[position]
                values[count] = compute_connection_transmissibility(
                    aquifer_half=aquifer_half,
                    reservoir_half=halves[position],
                    multiplier=connection_multipliers[connection],
                    darcy_constant=darcy_constant,
                )
                count += 1
    return pairs[:count], values[:count]  # type: ignore[return-value]


@attrs.frozen(slots=True)
class NumericalAquiferCell:
    """A grid cell turned into part of a numerical aquifer (one `AQUNUM` record)."""

    aquifer_id: Integer
    """The aquifer the cell belongs to."""

    cell: Integer
    """0-based flat index of the cell in the grid."""

    area: Number
    """Cross-section of the cell perpendicular to the flow."""

    length: Number
    """Length of the cell along the flow."""

    porosity: Number | None = None
    """Porosity; the cell's own if `None`."""

    permeability: Number | None = None
    """Permeability the cell's transmissibilities are computed with; the cell's own if `None`."""

    depth: Number | None = None
    """Depth of the cell's centre; the cell's own if `None`."""

    initial_pressure: Number | None = None
    """Pressure at `depth`; equilibration gives it if `None`."""

    pvt_region: Integer | None = None
    """PVT region; the cell's own if `None`."""

    saturation_region: Integer | None = None
    """Saturation region; the cell's own if `None`."""


@attrs.frozen(slots=True)
class AquiferConnection:
    """One `AQUCON` record: the reservoir cells of a box whose face the aquifer touches."""

    aquifer_id: Integer
    """The aquifer that is connected."""

    lower: tuple[Integer, Integer, Integer]
    """0-based `(i, j, k)` of the box's first cell."""

    upper: tuple[Integer, Integer, Integer]
    """0-based `(i, j, k)` of the box's last cell, inclusive."""

    face: str
    """The face of those cells the aquifer touches, one of `FACES`."""

    multiplier: Number = 1.0
    """Multiplies the transmissibility of each connection."""

    uses_face_area: Boolean = False
    """
    Whether the aquifer's half is computed with the face's area (`TRANS_OPTION 1`) and not the
    aquifer cell's cross-section.
    """

    allow_internal_cells: Boolean = False
    """Whether a face that adjoins an active cell is connected too."""


@attrs.frozen(slots=True)
class NumericalAquifer:
    """A numerical aquifer: its cells in chain order, and what they are connected to."""

    aquifer_id: Integer
    """The aquifer's number."""

    cells: tuple[NumericalAquiferCell, ...]
    """The cells, in record order. The first one is what the reservoir is connected to."""

    connections: tuple[AquiferConnection, ...] = ()
    """The connections to the reservoir."""


def get_direction(face: str) -> Integer:
    """The axis of a face, 0 for `I`, 1 for `J` and 2 for `K`."""
    return "IJK".index(face[0])


class AquiferCellData(typing.NamedTuple):
    """The records of every aquifer cell as arrays in record order."""

    area: CellArray
    """Cross-sections."""

    length: CellArray
    """Lengths."""

    porosity: CellArray
    """Porosities, the grid cell's own where the record has none."""

    permeability: CellArray
    """Permeabilities, the grid cell's own where the record has none."""

    record_depth: CellArray
    """Depths of the records, `nan` where there is none."""

    pvt_region: IntArray[OneDimension]
    """PVT regions of the records, `0` where there is none."""

    saturation_region: IntArray[OneDimension]
    """Saturation regions of the records, `0` where there is none."""


# TODO: Make the implementation a lot more optimized (jitted, better datastrutures)
@attrs.frozen(slots=True)
class NumericalAquifers:
    """The numerical aquifers of a deck."""

    aquifers: tuple[NumericalAquifer, ...]
    """The aquifers, in the order of their first record."""

    @property
    def cells(self) -> IntArray[OneDimension]:
        """0-based flat indices of every aquifer cell."""
        return np.array(  # type: ignore[return-value]
            [cell.cell for aquifer in self.aquifers for cell in aquifer.cells], dtype=np.int64
        )

    @classmethod
    def from_deck(cls, deck_file: DeckFile, *, dimensions: GridDimensions) -> Self | None:
        """
        Reads `AQUNUM` and `AQUCON`.

        :param deck_file: The deck.
        :param dimensions: The grid's dimensions, to turn each record's IJK into a cell.
        :returns: The aquifers, `None` if the deck has none.
        :raises ValidationError: If a cell is in the deck's aquifers twice, a cell or box is outside
            the grid, or a connection names an aquifer that has no cells.
        """
        if not deck_file.has("AQUNUM"):
            return None

        def index(i: Integer, j: Integer, k: Integer, *, source: str) -> Integer:
            if not (
                1 <= i <= dimensions.nx and 1 <= j <= dimensions.ny and 1 <= k <= dimensions.nz
            ):
                raise ValidationError(
                    f"{source} names cell ({i}, {j}, {k}), outside the {dimensions.nx} x "
                    f"{dimensions.ny} x {dimensions.nz} grid."
                )
            return int(dimensions.flat_index(i - 1, j - 1, k - 1))

        cells_of: dict[Integer, list[NumericalAquiferCell]] = {}
        seen: set[Integer] = set()
        for record in deck_file.get("AQUNUM"):  # type: ignore[union-attr]
            cell = index(record["i"], record["j"], record["k"], source="`AQUNUM`")
            if cell in seen:
                raise ValidationError(
                    f"`AQUNUM` names cell ({record['i']}, {record['j']}, {record['k']}) twice."
                )
            seen.add(cell)
            for name in ("area", "length"):
                if not record[name] > 0.0:
                    raise ValidationError(f"`AQUNUM` {name} must be positive; got {record[name]}.")

            cells_of.setdefault(int(record["aquifer_id"]), []).append(
                NumericalAquiferCell(
                    aquifer_id=int(record["aquifer_id"]),
                    cell=cell,
                    area=float(record["area"]),
                    length=float(record["length"]),
                    porosity=to_optional(record["porosity"], float),
                    permeability=to_optional(record["permeability"], float),
                    depth=to_optional(record["depth"], float),
                    initial_pressure=to_optional(record["initial_pressure"], float),
                    pvt_region=to_optional(record["pvt_table_number"], int),
                    saturation_region=to_optional(record["saturation_table_number"], int),
                )
            )

        connections_of: dict[Integer, list[AquiferConnection]] = {}
        if deck_file.has("AQUCON"):
            for record in deck_file.get("AQUCON"):  # type: ignore[union-attr]
                aquifer_id = int(record["aquifer_id"])
                if aquifer_id not in cells_of:
                    raise ValidationError(
                        f"`AQUCON` connects aquifer {aquifer_id}, which `AQUNUM` does not define."
                    )

                for i, j, k in (
                    (record["i1"], record["j1"], record["k1"]),
                    (record["i2"], record["j2"], record["k2"]),
                ):
                    index(i, j, k, source="`AQUCON`")

                if (
                    record["i1"] > record["i2"]
                    or record["j1"] > record["j2"]
                    or (record["k1"] > record["k2"])
                ):
                    raise ValidationError(f"`AQUCON` box of aquifer {aquifer_id} is empty.")
                connections_of.setdefault(aquifer_id, []).append(
                    AquiferConnection(
                        aquifer_id=aquifer_id,
                        lower=(record["i1"] - 1, record["j1"] - 1, record["k1"] - 1),
                        upper=(record["i2"] - 1, record["j2"] - 1, record["k2"] - 1),
                        face=record["face"],
                        multiplier=float(record["transmissibility_multiplier"]),
                        uses_face_area=record["transmissibility_option"] == 1,
                        allow_internal_cells=record["allow_internal_cells"] == "YES",
                    )
                )

        return cls(
            aquifers=tuple(
                NumericalAquifer(
                    aquifer_id=aquifer_id,
                    cells=tuple(cells),
                    connections=tuple(connections_of.get(aquifer_id, ())),
                )
                for aquifer_id, cells in cells_of.items()
            )
        )

    def apply(self, *, grid: Grid, rock: Rock, regions: Regions) -> tuple[Grid, Rock, Regions]:
        """
        Makes the aquifer cells what the aquifers say they are.

        Each aquifer cell becomes active with the volume `area * length`, the depth, porosity,
        permeability and regions of its record, and a net-to-gross of one. The faces it had are
        cut, by zero transmissibility multipliers on all six of its sides, so the only flow
        into it is through the connections made here: a chain of connections between the cells
        of an aquifer, and one from its first cell to each reservoir cell of its `AQUCON`
        records. These are appended to the grid's non-neighbour connections.

        The connections are computed from the arrays as they are given, before anything is
        written, so a reservoir cell is never read after an aquifer cell has been changed, and
        only the arrays that change are copied.

        :param grid: The grid, with the aquifer cells in it (active or not).
        :param rock: The rock, in the grid's unit system.
        :param regions: The regions.
        :returns: The grid, rock and regions with the aquifers applied.
        :raises ValidationError: If a cell's porosity or permeability, from its record or its
            own, is not positive.
        """
        assert grid.cell_volumes is not None and grid.cell_centroids is not None
        assert grid.cell_statuses is not None and grid.dimensions is not None
        darcy_constant = get_darcy_flow_constant(grid.unit_system)
        dimensions = grid.dimensions
        cells = self.cells
        permeabilities = (
            rock.absolute_permeability.x,
            rock.absolute_permeability.y,
            rock.absolute_permeability.z,
        )
        side_geometries, side_areas = compute_side_geometry(grid=grid)
        reservoir_active = grid.cell_statuses == int(CellStatus.ACTIVE)
        reservoir_active[cells] = False

        data = self.get_cell_data(porosity=rock.porosity, permeability=permeabilities[0])
        bad = ~((data.porosity > 0.0) & (data.permeability > 0.0))
        if bad.any():
            raise ValidationError(
                f"Numerical aquifer cell {int(cells[bad][0])} needs a positive porosity and "
                f"permeability; got {float(data.porosity[bad][0])} and "
                f"{float(data.permeability[bad][0])}."
            )

        counts = np.array([len(aquifer.cells) for aquifer in self.aquifers], dtype=np.int64)
        connections = [
            connection for aquifer in self.aquifers for connection in aquifer.connections
        ]
        connection_counts = np.array(
            [len(aquifer.connections) for aquifer in self.aquifers], dtype=np.int64
        )
        sides = [
            getattr(grid, f"{sign}_{axis}_transmissibility_multipliers")
            for axis in "xyz"
            for sign in ("positive", "negative")
        ]
        pairs, flow = compute_aquifer_connections(
            aquifer_offsets=np.concatenate([[0], np.cumsum(counts)]),  # type: ignore[arg-type]
            areas=data.area,
            lengths=data.length,
            permeabilities=data.permeability,
            cells=cells,
            connection_offsets=np.concatenate([[0], np.cumsum(connection_counts)]),  # type: ignore[arg-type]
            boxes=np.array(
                [
                    [
                        connection.lower[0],
                        connection.upper[0],
                        connection.lower[1],
                        connection.upper[1],
                        connection.lower[2],
                        connection.upper[2],
                    ]
                    for connection in connections
                ],
                dtype=np.int64,
            ).reshape(-1, 6),
            directions=np.array(  # type: ignore[arg-type]
                [get_direction(connection.face) for connection in connections], dtype=np.int64
            ),
            steps=np.array(  # type: ignore[arg-type]
                [1 if connection.face[1] == "+" else -1 for connection in connections],
                dtype=np.int64,
            ),
            connection_multipliers=np.array(
                [connection.multiplier for connection in connections], dtype=np.float64
            ),  # type: ignore[arg-type]
            uses_face_area=np.array(
                [connection.uses_face_area for connection in connections], dtype=np.bool_
            ),  # type: ignore[arg-type]
            allow_internal=np.array(  # type: ignore[arg-type]
                [connection.allow_internal_cells for connection in connections], dtype=np.bool_
            ),
            nx=dimensions.nx,
            ny=dimensions.ny,
            nz=dimensions.nz,
            side_geometries=side_geometries,  # type: ignore[arg-type]
            side_areas=side_areas,  # type: ignore[arg-type]
            cell_permeabilities=tuple(
                np.ascontiguousarray(values, dtype=np.float64) for values in permeabilities
            ),  # type: ignore[arg-type]
            net_to_gross=np.ascontiguousarray(rock.net_to_gross, dtype=np.float64),  # type: ignore[arg-type]
            side_multipliers=tuple(  # type: ignore[arg-type]
                np.empty(0) if values is None else np.ascontiguousarray(values, dtype=np.float64)
                for values in sides
            ),
            has_side_multipliers=np.array(
                [values is not None for values in sides], dtype=np.bool_
            ),  # type: ignore[arg-type]
            reservoir_active=reservoir_active,
            darcy_constant=darcy_constant,
        )
        if grid.nnc_cell_indices is not None and len(grid.nnc_cell_indices):
            assert grid.nnc_transmissibilities is not None
            pairs = np.concatenate([np.asarray(grid.nnc_cell_indices), pairs])
            flow = np.concatenate([np.asarray(grid.nnc_transmissibilities), flow])

        statuses = grid.cell_statuses.copy()
        statuses[cells] = int(CellStatus.ACTIVE)
        volumes = grid.cell_volumes.copy()
        volumes[cells] = data.area * data.length
        centroids = grid.cell_centroids.copy()
        has_depth = ~np.isnan(data.record_depth)
        centroids[cells[has_depth], 2] = data.record_depth[has_depth]
        multipliers = {}
        for name in MULTIPLIER_NAMES:
            current = getattr(grid, name)
            values_of = (
                np.ones(grid.n_cells, dtype=np.float64) if current is None else current.copy()
            )
            values_of[cells] = 0.0
            multipliers[name] = values_of

        porosity = rock.porosity.copy()
        porosity[cells] = data.porosity
        net_to_gross = rock.net_to_gross.copy()
        net_to_gross[cells] = 1.0
        components = []
        for component in permeabilities:
            component = component.copy()
            component[cells] = data.permeability
            components.append(component)

        pvt_region = regions.pvt_region
        if pvt_region is not None:
            pvt_region = pvt_region.copy()
            pvt_region[cells] = np.where(
                data.pvt_region > 0, data.pvt_region, np.maximum(pvt_region[cells], 1)
            )
        saturation_region = regions.saturation_region
        if saturation_region is not None:
            saturation_region = saturation_region.copy()
            saturation_region[cells] = np.where(
                data.saturation_region > 0,
                data.saturation_region,
                np.maximum(saturation_region[cells], 1),
            )

        new_grid = attrs.evolve(
            grid,
            cell_statuses=statuses,
            cell_volumes=volumes,
            cell_centroids=centroids,
            nnc_cell_indices=pairs if len(pairs) else None,
            nnc_transmissibilities=flow if len(pairs) else None,
            **multipliers,
        )
        # A well reads its cell's three sizes. The grid cell's own sizes belong to the cell it
        # was before, so give the aquifer cell a square section of its area and its length, which
        # makes the three sizes multiply to its volume.
        side = np.sqrt(data.area)
        for name, size in (
            ("cell_length_x", side),
            ("cell_length_y", side),
            ("cell_length_z", data.length),
        ):
            sizes = np.array(getattr(new_grid, name), copy=True)
            sizes[cells] = size
            object.__setattr__(new_grid, name, sizes)

        new_rock = attrs.evolve(
            rock,
            porosity=porosity,
            net_to_gross=net_to_gross,
            absolute_permeability=Permeability(  # type: ignore[arg-type]
                x=components[0], y=components[1], z=components[2]
            ),
        )
        numerical_aquifer = np.zeros(grid.n_cells, dtype=np.int64)
        for aquifer in self.aquifers:
            numerical_aquifer[[entry.cell for entry in aquifer.cells]] = aquifer.aquifer_id  # type: ignore[index]

        new_regions = attrs.evolve(
            regions,
            pvt_region=pvt_region,
            saturation_region=saturation_region,
            numerical_aquifer=numerical_aquifer,
        )
        return new_grid, new_rock, new_regions

    def get_cell_data(
        self,
        *,
        porosity: CellArray,
        permeability: CellArray,
    ) -> AquiferCellData:
        """
        The aquifer cells' records as arrays, in record order, with a defaulted field taken from
        the grid cell itself.

        :param porosity: Shape `(n_cells,)`, the rock's porosity.
        :param permeability: Shape `(n_cells,)`, the rock's `x` permeability.
        :returns: The records as arrays.
        """
        entries = [entry for aquifer in self.aquifers for entry in aquifer.cells]
        cells = self.cells

        def column(name: str, *, default: Number) -> CellArray:
            return np.array(  # type: ignore[return-value]
                [
                    default if getattr(entry, name) is None else getattr(entry, name)
                    for entry in entries
                ],
                dtype=np.float64,
            )

        record_porosity = column("porosity", default=np.nan)
        record_permeability = column("permeability", default=np.nan)
        return AquiferCellData(
            area=column("area", default=np.nan),
            length=column("length", default=np.nan),
            porosity=np.where(np.isnan(record_porosity), porosity[cells], record_porosity),  # type: ignore[arg-type]
            permeability=np.where(  # type: ignore[arg-type]
                np.isnan(record_permeability), permeability[cells], record_permeability
            ),
            record_depth=column("depth", default=np.nan),
            pvt_region=column("pvt_region", default=0.0).astype(np.int64),  # type: ignore[arg-type]
            saturation_region=column("saturation_region", default=0.0).astype(np.int64),  # type: ignore[arg-type]
        )

    def get_initial_water_volumes(
        self, *, pore_volumes: CellArray, water_formation_volume_factors: CellArray
    ) -> dict[Integer, Number]:
        """
        The stock-tank water each aquifer holds at the start, which is all its pore volume
        brought to surface conditions.

        :param pore_volumes: Shape `(n_cells,)`, the pore volume of every cell at the initial
            pressure.
        :param water_formation_volume_factors: Shape `(n_cells,)`, the water formation volume
            factor of every cell at the initial pressure.
        :returns: The stock-tank water of each aquifer, by aquifer number.
        """
        return {
            aquifer.aquifer_id: (
                pore_volumes[cells] / water_formation_volume_factors[cells]  # type: ignore[index]
            ).sum()
            for aquifer in self.aquifers
            for cells in ([entry.cell for entry in aquifer.cells],)
        }

    def apply_initial_state(self, state: ReservoirState) -> ReservoirState:
        """
        Fills the aquifer cells with water at their record's pressure.

        Equilibration has already run, at the cells' depths, so the pressure is what it gave
        unless the record has one. Every aquifer cell holds only water, whatever the equilibrium
        contacts say: its saturations are one, zero and zero.

        :param state: The initial state, from equilibration.
        :returns: The state with the aquifer cells filled.
        """
        pressure = np.asarray(state.pressure).copy()
        water = np.asarray(state.water_saturation).copy()
        oil = np.asarray(state.oil_saturation).copy()
        gas = np.asarray(state.gas_saturation).copy()
        cells = self.cells
        water[cells] = 1.0
        oil[cells] = 0.0
        gas[cells] = 0.0
        given = np.array(
            [
                np.nan if entry.initial_pressure is None else entry.initial_pressure
                for aquifer in self.aquifers
                for entry in aquifer.cells
            ],
            dtype=np.float64,
        )
        has_pressure = ~np.isnan(given)
        pressure[cells[has_pressure]] = given[has_pressure]
        return attrs.evolve(
            state,
            pressure=pressure,
            water_saturation=water,
            oil_saturation=oil,
            gas_saturation=gas,
        )


MULTIPLIER_NAMES = (
    "positive_x_transmissibility_multipliers",
    "negative_x_transmissibility_multipliers",
    "positive_y_transmissibility_multipliers",
    "negative_y_transmissibility_multipliers",
    "positive_z_transmissibility_multipliers",
    "negative_z_transmissibility_multipliers",
)


def to_optional(value: typing.Any, kind: type) -> typing.Any:
    """`value` as `kind`, `None` for a defaulted field."""
    return None if value is None else kind(value)
