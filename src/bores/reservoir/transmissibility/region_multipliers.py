"""
`MULTREGT`: transmissibility multipliers between regions.

The records are resolved once, when the deck is loaded, into a `RegionMultipliers` table per
region array: the multiplier of each pair of regions, and of each region against every
neighbour. A numba pass then multiplies the connection transmissibilities in place. Nothing is
stored per face or per record.
"""

import typing
import warnings

import attrs
import numba
import numpy as np

from bores.deck.file import DeckFile
from bores.errors import ValidationError

if typing.TYPE_CHECKING:
    from bores.reservoir.regions import Regions

from bores.schedule.changes import list_names
from bores.types import (
    Boolean,
    CellArray,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "CONNECTION_CODES",
    "RegionMultipliers",
    "apply_region_multipliers",
    "build_region_multipliers",
]

MAXIMUM_REGION_PAIRS: Integer = 10_000_000
"""Most pairs of regions the records of `MULTREGT` may name, a defaulted region standing for every
region the array holds."""

AXIS_BITS = {"X": 1, "Y": 2, "Z": 4}
"""Bit of each axis in a direction mask."""

CONNECTION_CODES = {"ALL": 0, "NNC": 1, "NONNC": 2, "NOAQUNNC": 3}
"""Code of each `NNC_MULT` value."""

REGION_ARRAYS = {"M": "multnum", "F": "fluxnum", "O": "opernum"}
"""The `Regions` field each `REGION_DEF` letter names."""

ALL_AXES = 7
"""Direction mask of `XYZ`."""

PAIR_SHIFT = 32
"""Bits the smaller region number is shifted by in a pair's key."""


@attrs.frozen(slots=True)
class RegionMultipliers:
    """
    The `MULTREGT` multipliers that apply to one region array, resolved from the deck's records.

    Pairs and single regions are kept as sorted key arrays to search, never as a table of every
    pair, so the size grows with the records and not with the region numbers.
    """

    array: str
    """The `Regions` field the multipliers are between the regions of."""

    pair_keys: IntCellArray
    """Shape `(n_pairs,)`, ascending. `(smaller << 32) | larger` of each pair of regions."""

    pair_values: CellArray
    """Shape `(n_pairs,)`, the multiplier of each pair."""

    pair_axes: IntCellArray
    """Shape `(n_pairs,)`, the axes each pair applies to, a mask of `X=1`, `Y=2`, `Z=4`."""

    pair_connections: IntCellArray
    """Shape `(n_pairs,)`, which connections each pair applies to, a `CONNECTION_CODES` value."""

    same_keys: IntCellArray
    """Shape `(n_same,)`, ascending. The regions whose own connections are multiplied."""

    same_values: CellArray
    """Shape `(n_same,)`, the multiplier of each such region."""

    same_axes: IntCellArray
    """Shape `(n_same,)`, the axes each applies to."""

    same_connections: IntCellArray
    """Shape `(n_same,)`, which connections each applies to."""


def get_pair_key(first: Integer, second: Integer) -> Integer:
    """
    The key of a pair of regions, the same whichever is given first.

    :param first: A region number.
    :param second: The other region number.
    :returns: `(smaller << 32) | larger`.
    """
    low, high = (first, second) if first <= second else (second, first)
    return (int(low) << PAIR_SHIFT) | int(high)


def get_axis_mask(directions: str) -> Integer:
    """
    :param directions: `X`, `Y`, `Z`, or a combination such as `XZ`.
    :returns: The mask of the axes named.
    """
    mask = 0
    for letter in directions:
        mask |= AXIS_BITS[letter]
    return mask


def build_region_multipliers(
    deck_file: DeckFile,
    *,
    regions: typing.Mapping[str, IntCellArray | None],
    at: Number = 0.0,
    warn: Boolean = True,
) -> tuple[RegionMultipliers, ...] | None:
    """
    Resolves the deck's `MULTREGT` records into one table per region array they name.

    Only the records that take effect by time `at` count: those outside the `SCHEDULE` section and
    those written at or before `at`. The result is what holds from `at` until the next record.

    A later record for the same pair of regions (in either order) in the same array replaces an
    earlier one, and a defaulted region stands for every region number the array holds. A pair
    of a region with itself, written out, multiplies every connection that touches the region.

    :param deck_file: The deck.
    :param regions: The region arrays by `Regions` field name (`multnum`, `fluxnum`, `opernum`),
        `None` for one the deck does not have.
    :param at: The time to resolve the multipliers for, in the deck's time unit.
    :param warn: Whether to warn about a region the cells do not have.
    :returns: A table for each array named, or `None` if the deck has no `MULTREGT`.
    :raises ValidationError: If a record has a negative or non-finite multiplier or names an array
        the deck does not have, or the records pair more than `MAXIMUM_REGION_PAIRS` regions.
    :warns UserWarning: If a record names a region outside the numbers the array holds, and `warn`.
        A number inside that range that no cell has is left alone, since a generated table names
        them all.
    """
    records = deck_file.get("MULTREGT")
    if not records:
        return None

    pairs: dict[str, dict[tuple[int, int], tuple[Number, int, int]]] = {}
    same: dict[str, dict[int, tuple[Number, int, int]]] = {}
    present: dict[str, IntCellArray] = {}
    n_pairs = 0
    outside_records: list[str] = []
    for record in records:
        multiplier = float(record["transmissibility_multiplier"])
        if not np.isfinite(multiplier):
            raise ValidationError(
                f"`MULTREGT` has a multiplier, {multiplier}, that is not finite."
            )
        if multiplier < 0.0:
            raise ValidationError(f"`MULTREGT` has a negative multiplier, {multiplier}.")
        if record["schedule_time"] > at:
            continue

        name = REGION_ARRAYS[record["region_array"]]
        array = regions.get(name)
        if array is None:
            keyword = name.upper()
            raise ValidationError(
                f"`MULTREGT` multiplies between `{keyword}` regions, but the deck has no "
                f"`{keyword}`."
            )
        if name not in present:
            present[name] = np.unique(array)  # type: ignore[arg-type,assignment]

        axes = get_axis_mask(directions=record["directions"])
        connections = CONNECTION_CODES[record["connections"]]
        source = int(record["source_region"])
        target = int(record["target_region"])
        every = present[name]
        # A table written for every pair of regions (a generated one) names regions the model
        # leaves unused, so only a number outside the range the array holds is suspicious
        missing = [
            region
            for region in (source, target)
            if region >= 0 and not every[0] <= region <= every[-1]
        ]
        if missing and warn:
            outside_records.append(
                f"{sorted(set(missing))} of `{name.upper()}` (cells have {every[0]} to {every[-1]})"
            )

        sources = [source] if source >= 0 else every.tolist()
        targets = [target] if target >= 0 else every.tolist()
        # A record with defaulted regions pairs every region with every other
        n_pairs += len(sources) * len(targets)
        if n_pairs > MAXIMUM_REGION_PAIRS:
            raise ValidationError(
                f"`MULTREGT` pairs more than MAXIMUM_REGION_PAIRS ({MAXIMUM_REGION_PAIRS:,}) "
                "regions with one another."
            )

        for first in sources:
            for second in targets:
                value = (multiplier, axes, connections)
                if first == second:
                    if source >= 0 and target >= 0:
                        same.setdefault(name, {})[first] = value  # type: ignore[arg-type,assignment]
                    continue
                pairs.setdefault(name, {})[min(first, second), max(first, second)] = value  # type: ignore[arg-type,assignment]

    if outside_records:
        warnings.warn(
            f"{len(outside_records)} `MULTREGT` record(s) multiply between regions outside the "
            f"region numbers the cells have, so they have no effect: "
            f"{list_names(outside_records)}.",
            UserWarning,
            stacklevel=2,
        )

    tables = []
    for name in dict.fromkeys([*pairs, *same]):
        pair_items = sorted(
            (get_pair_key(first=low, second=high), value)
            for (low, high), value in pairs.get(name, {}).items()
        )
        same_items = sorted(same.get(name, {}).items())
        tables.append(
            RegionMultipliers(
                array=name,
                pair_keys=np.array([key for key, _ in pair_items], dtype=np.int64),  # type: ignore[arg-type]
                pair_values=np.array([item[0] for _, item in pair_items], dtype=np.float64),  # type: ignore[arg-type]
                pair_axes=np.array([item[1] for _, item in pair_items], dtype=np.int64),  # type: ignore[arg-type]
                pair_connections=np.array([item[2] for _, item in pair_items], dtype=np.int64),  # type: ignore[arg-type]
                same_keys=np.array([key for key, _ in same_items], dtype=np.int64),  # type: ignore[arg-type]
                same_values=np.array([item[0] for _, item in same_items], dtype=np.float64),  # type: ignore[arg-type]
                same_axes=np.array([item[1] for _, item in same_items], dtype=np.int64),  # type: ignore[arg-type]
                same_connections=np.array([item[2] for _, item in same_items], dtype=np.int64),  # type: ignore[arg-type]
            )
        )
    return tuple(tables)


@numba.njit(cache=True, inline="always")
def applies(
    connections: Integer,
    axes: Integer,
    axis: Integer,
    adjacent: bool,
    touches_aquifer: bool,
) -> bool:
    """
    Whether a record applies to one connection.

    :param connections: The record's `CONNECTION_CODES` value.
    :param axes: The record's direction mask.
    :param axis: Axis of the connection, `0`, `1` or `2`, or `-1` for one with no direction.
    :param adjacent: Whether the two cells are neighbours in the grid's IJK.
    :param touches_aquifer: Whether either cell is a numerical aquifer cell.
    :returns: Whether the record's multiplier applies.
    """
    if axis >= 0 and ((axes >> axis) & 1) == 0:
        return False
    if connections == 1:
        return (not adjacent) or touches_aquifer
    if connections == 2:
        return adjacent and not touches_aquifer
    if connections == 3:
        return not touches_aquifer
    return True


@numba.njit(cache=True, inline="always")
def get_region_multiplier(
    first_region: Integer,
    second_region: Integer,
    axis: Integer,
    adjacent: bool,
    touches_aquifer: bool,
    pair_keys: IntCellArray,
    pair_values: CellArray,
    pair_axes: IntCellArray,
    pair_connections: IntCellArray,
    same_keys: IntCellArray,
    same_values: CellArray,
    same_axes: IntCellArray,
    same_connections: IntCellArray,
) -> Number:
    """
    The multiplier of one connection between two cells, from the records of one region array.

    :param first_region: Region of one cell.
    :param second_region: Region of the other cell.
    :param axis: Axis of the connection, or `-1` for one with no direction.
    :param adjacent: Whether the two cells are neighbours in the grid's IJK.
    :param touches_aquifer: Whether either cell is a numerical aquifer cell.
    :param pair_keys: See `RegionMultipliers`.
    :param pair_values: See `RegionMultipliers`.
    :param pair_axes: See `RegionMultipliers`.
    :param pair_connections: See `RegionMultipliers`.
    :param same_keys: See `RegionMultipliers`.
    :param same_values: See `RegionMultipliers`.
    :param same_axes: See `RegionMultipliers`.
    :param same_connections: See `RegionMultipliers`.
    :returns: The product of every record that applies, `1` if none does.
    """
    multiplier = 1.0
    if first_region != second_region and pair_keys.shape[0] > 0:
        low = min(first_region, second_region)
        high = max(first_region, second_region)
        key = (np.int64(low) << PAIR_SHIFT) | np.int64(high)
        position = np.searchsorted(pair_keys, key)
        if (
            position < pair_keys.shape[0]
            and pair_keys[position] == key
            and applies(
                connections=pair_connections[position],
                axes=pair_axes[position],
                axis=axis,
                adjacent=adjacent,
                touches_aquifer=touches_aquifer,
            )
        ):
            multiplier *= pair_values[position]

    if same_keys.shape[0] > 0:
        position = np.searchsorted(same_keys, first_region)
        if (
            position < same_keys.shape[0]
            and same_keys[position] == first_region
            and applies(
                connections=same_connections[position],
                axes=same_axes[position],
                axis=axis,
                adjacent=adjacent,
                touches_aquifer=touches_aquifer,
            )
        ):
            multiplier *= same_values[position]

        if second_region != first_region:
            position = np.searchsorted(same_keys, second_region)
            if (
                position < same_keys.shape[0]
                and same_keys[position] == second_region
                and applies(
                    connections=same_connections[position],
                    axes=same_axes[position],
                    axis=axis,
                    adjacent=adjacent,
                    touches_aquifer=touches_aquifer,
                )
            ):
                multiplier *= same_values[position]
    return multiplier


@numba.njit(parallel=True, cache=True)
def apply_interior_region_multipliers(
    transmissibilities: NumberArray[OneDimension],
    interior_face_indices: IntArray[OneDimension],
    face_cell_indices: IntArray[TwoDimensions],
    face_unit_normals: NumberArray[TwoDimensions],
    region: IntCellArray,
    aquifer: IntCellArray,
    has_aquifers: bool,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    pair_keys: IntCellArray,
    pair_values: CellArray,
    pair_axes: IntCellArray,
    pair_connections: IntCellArray,
    same_keys: IntCellArray,
    same_values: CellArray,
    same_axes: IntCellArray,
    same_connections: IntCellArray,
) -> None:
    """
    Multiplies the interior faces' transmissibilities by one region array's `MULTREGT`
    multipliers, in place.

    Two cells are neighbours when their `(i, j, k)` differ by one in a single index, and the
    axis of the face is that index. Any other face (a fault's juxtaposition, a pinch-out) is a
    non-neighbouring connection, with the axis of its normal's largest component. With no
    dimensions (`nx == 0`) every face is a neighbour.

    :param transmissibilities: Shape `(n_interior,)`, changed in place.
    :param interior_face_indices: Shape `(n_interior,)`, the global index of each interior face.
    :param face_cell_indices: Shape `(n_faces, 2)`.
    :param face_unit_normals: Shape `(n_faces, 3)`.
    :param region: Shape `(n_cells,)`, the region array.
    :param aquifer: Shape `(n_cells,)`, each cell's numerical aquifer, `0` for none.
    :param has_aquifers: Whether `aquifer` is in use. If not it may be empty.
    :param nx: Cells in x, `0` if the grid has no dimensions.
    :param ny: Cells in y.
    :param nz: Cells in z.
    :param pair_keys: See `RegionMultipliers`.
    :param pair_values: See `RegionMultipliers`.
    :param pair_axes: See `RegionMultipliers`.
    :param pair_connections: See `RegionMultipliers`.
    :param same_keys: See `RegionMultipliers`.
    :param same_values: See `RegionMultipliers`.
    :param same_axes: See `RegionMultipliers`.
    :param same_connections: See `RegionMultipliers`.
    """
    layer = nx * ny
    for position in numba.prange(interior_face_indices.shape[0]):
        face = interior_face_indices[position]
        first = face_cell_indices[face, 0]
        second = face_cell_indices[face, 1]
        adjacent = True
        axis = -1
        if nx > 0:
            di = abs((first % nx) - (second % nx))
            dj = abs(((first // nx) % ny) - ((second // nx) % ny))
            dk = abs((first // layer) - (second // layer))
            adjacent = di + dj + dk == 1
            if adjacent:
                axis = 0 if di == 1 else (1 if dj == 1 else 2)

        if axis < 0:
            normal_x = abs(face_unit_normals[face, 0])
            normal_y = abs(face_unit_normals[face, 1])
            normal_z = abs(face_unit_normals[face, 2])
            if normal_x >= normal_y and normal_x >= normal_z:
                axis = 0
            elif normal_y >= normal_z:
                axis = 1
            else:
                axis = 2

        touches_aquifer = has_aquifers and (aquifer[first] > 0 or aquifer[second] > 0)
        transmissibilities[position] *= get_region_multiplier(
            first_region=region[first],  # type: ignore[arg-type]
            second_region=region[second],  # type: ignore[arg-type]
            axis=axis,
            adjacent=adjacent,
            touches_aquifer=touches_aquifer,  # type: ignore[arg-type]
            pair_keys=pair_keys,
            pair_values=pair_values,
            pair_axes=pair_axes,
            pair_connections=pair_connections,
            same_keys=same_keys,
            same_values=same_values,
            same_axes=same_axes,
            same_connections=same_connections,
        )


@numba.njit(cache=True)
def apply_nnc_region_multipliers(
    transmissibilities: NumberArray[OneDimension],
    nnc_cell_indices: IntArray[TwoDimensions],
    region: IntCellArray,
    aquifer: IntCellArray,
    has_aquifers: bool,
    pair_keys: IntCellArray,
    pair_values: CellArray,
    pair_axes: IntCellArray,
    pair_connections: IntCellArray,
    same_keys: IntCellArray,
    same_values: CellArray,
    same_axes: IntCellArray,
    same_connections: IntCellArray,
) -> None:
    """
    Multiplies the non-neighbouring connections' transmissibilities by one region array's
    `MULTREGT` multipliers, in place. A connection has no direction, so a record's directions do
    not limit it.

    :param transmissibilities: Shape `(n_nnc,)`, changed in place.
    :param nnc_cell_indices: Shape `(n_nnc, 2)`.
    :param region: Shape `(n_cells,)`, the region array.
    :param aquifer: Shape `(n_cells,)`, each cell's numerical aquifer, `0` for none.
    :param has_aquifers: Whether `aquifer` is in use. If not it may be empty.
    :param pair_keys: See `RegionMultipliers`.
    :param pair_values: See `RegionMultipliers`.
    :param pair_axes: See `RegionMultipliers`.
    :param pair_connections: See `RegionMultipliers`.
    :param same_keys: See `RegionMultipliers`.
    :param same_values: See `RegionMultipliers`.
    :param same_axes: See `RegionMultipliers`.
    :param same_connections: See `RegionMultipliers`.
    """
    for position in range(nnc_cell_indices.shape[0]):
        first = nnc_cell_indices[position, 0]
        second = nnc_cell_indices[position, 1]
        touches_aquifer = has_aquifers and (aquifer[first] > 0 or aquifer[second] > 0)
        transmissibilities[position] *= get_region_multiplier(
            first_region=region[first],  # type: ignore[arg-type]
            second_region=region[second],  # type: ignore[arg-type]
            axis=-1,
            adjacent=False,
            touches_aquifer=touches_aquifer,  # type: ignore[arg-type]
            pair_keys=pair_keys,
            pair_values=pair_values,
            pair_axes=pair_axes,
            pair_connections=pair_connections,
            same_keys=same_keys,
            same_values=same_values,
            same_axes=same_axes,
            same_connections=same_connections,
        )


def apply_region_multipliers(
    *,
    tables: tuple[RegionMultipliers, ...],
    regions: "Regions",
    interior_transmissibilities: NumberArray[OneDimension],
    interior_face_indices: IntArray[OneDimension],
    face_cell_indices: IntArray[TwoDimensions],
    face_unit_normals: NumberArray[TwoDimensions],
    nnc_transmissibilities: NumberArray[OneDimension] | None,
    nnc_cell_indices: IntArray[TwoDimensions] | None,
    dimensions: tuple[Integer, Integer, Integer] | None,
) -> None:
    """
    Multiplies the connection transmissibilities by the `MULTREGT` multipliers, in place. Boundary
    faces have one cell and are left alone.

    :param tables: The multipliers of each region array, from `build_region_multipliers`.
    :param regions: The `Regions`, holding the region arrays and the numerical aquifer numbers.
    :param interior_transmissibilities: Shape `(n_interior,)`.
    :param interior_face_indices: Shape `(n_interior,)`.
    :param face_cell_indices: Shape `(n_faces, 2)`.
    :param face_unit_normals: Shape `(n_faces, 3)`.
    :param nnc_transmissibilities: Shape `(n_nnc,)`, or `None` if there are none.
    :param nnc_cell_indices: Shape `(n_nnc, 2)`, or `None` if there are none.
    :param dimensions: Cells in x, y and z, or `None` if the grid has none.
    """
    aquifer = regions.numerical_aquifer
    has_aquifers = aquifer is not None
    if aquifer is None:
        aquifer = np.empty(0, dtype=np.int64)

    nx, ny, nz = dimensions if dimensions is not None else (0, 0, 0)
    for table in tables:
        region = getattr(regions, table.array)
        apply_interior_region_multipliers(
            transmissibilities=interior_transmissibilities,  # type: ignore[arg-type]
            interior_face_indices=interior_face_indices,
            face_cell_indices=face_cell_indices,
            face_unit_normals=face_unit_normals,  # type: ignore[arg-type]
            region=region,
            aquifer=aquifer,
            has_aquifers=has_aquifers,
            nx=nx,
            ny=ny,
            nz=nz,
            pair_keys=table.pair_keys,
            pair_values=table.pair_values,
            pair_axes=table.pair_axes,
            pair_connections=table.pair_connections,
            same_keys=table.same_keys,
            same_values=table.same_values,
            same_axes=table.same_axes,
            same_connections=table.same_connections,
        )
        if nnc_transmissibilities is not None and nnc_cell_indices is not None:
            apply_nnc_region_multipliers(
                transmissibilities=nnc_transmissibilities,
                nnc_cell_indices=nnc_cell_indices,
                region=region,
                aquifer=aquifer,
                has_aquifers=has_aquifers,
                pair_keys=table.pair_keys,
                pair_values=table.pair_values,
                pair_axes=table.pair_axes,
                pair_connections=table.pair_connections,
                same_keys=table.same_keys,
                same_values=table.same_values,
                same_axes=table.same_axes,
                same_connections=table.same_connections,
            )
