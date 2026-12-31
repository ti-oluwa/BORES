import typing

import attrs
import numba
import numpy as np
from typing_extensions import Self

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.reservoir.equilibrium.threshold_pressures import (
    RegionThresholdPressures,
    build_region_threshold_pressures,
)
from bores.reservoir.transmissibility.region_multipliers import (
    RegionMultipliers,
    build_region_multipliers,
)
from bores.types import (
    Boolean,
    BooleanCellArray,
    IntArray,
    IntCellArray,
    Integer,
    NumberArray,
    OneDimension,
)
from bores.updates import update
from bores.validation import ValidationReport, validator

__all__ = ["RegionGroups", "Regions", "group_cells_by_region"]

MAXIMUM_DIRECT_REGION_KEYS: Integer = 1_000_000
"""Region number pairs that `group_cells_by_region` counts directly, however few cells there are.
More are counted by the rank of each number instead, so that a number of two billion does not take
gigabytes."""


def get_rock_region_keyword(deck_file: DeckFile) -> str:
    """
    Names the region array that picks a cell's `ROCK` or `ROCKTAB` table.

    `ROCKTAB` tables are always picked by `ROCKNUM`. The `ROCK` records are picked by the array
    `ROCKOPTS` names, `PVTNUM` if the deck has no `ROCKOPTS`, as in Eclipse. A deck that lacks the
    array it names falls back to `ROCKNUM`.

    :param deck_file: Parsed deck.
    :returns: `"ROCKNUM"`, `"PVTNUM"` or `"SATNUM"`.
    """
    if deck_file.has("ROCKTAB"):
        return "ROCKNUM"
    options = deck_file.get("ROCKOPTS")
    name = options["rock_region_array"] if options else "PVTNUM"
    return name if deck_file.has(name) else "ROCKNUM"


def load_region_array(
    deck_file: DeckFile,
    keyword: str,
    n_cells: Integer,
    default_region: Integer | None = None,
    *,
    active: BooleanCellArray | None = None,
) -> IntCellArray | None:
    """
    Loads a region number array (`SATNUM`, `EQLNUM`, ...) from a deck.

    :param deck_file: Parsed deck.
    :param keyword: Region keyword, e.g. `"EQLNUM"`.
    :param n_cells: Number of cells the array must have (every cell of the grid, active or not).
    :param default_region: Region of every cell when the deck does not have the keyword. `None`
        returns `None` in that case.
    :param active: Which cells are active. The region number of an inactive cell is ignored,
        and decks routinely write `0` there (Norne's `EQLNUM` and `FIPNUM` do), whereas every cell
        here needs a region of at least 1. When given, an inactive cell with a number below 1 gets
        region 1. Active cells are never changed, so a bad number in one is still reported.
    :returns: Region numbers as `int32`, or `None`.
    :raises ValidationError: If the array does not have `n_cells` values.
    """
    array = deck_file.get(keyword)
    if array is None:
        if default_region is not None:
            return np.full(n_cells, default_region, dtype=np.int32)
        return None

    array = array.astype(np.int32, copy=False)
    if array.size != n_cells:
        raise ValidationError(f"{keyword} has {array.size} values; expected {n_cells}.")

    if active is not None:
        if active.shape != (n_cells,):
            raise ValidationError(
                f"`active` has shape {active.shape}; expected ({n_cells},) to match {keyword}."
            )
        unused = ~active & (array < 1)
        if unused.any():
            array = np.where(unused, 1, array).astype(np.int32)
    return typing.cast(IntCellArray, array)


class RegionGroups(typing.NamedTuple):
    """
    Cells grouped by the pair of regions that decides which saturation function table a cell
    uses. Region numbers never change during a run, so the grouping is built once and then reused
    on every timestep instead of being rediscovered from the region arrays each time.
    """

    saturation_regions: tuple[Integer, ...]
    """Saturation region number (`SATNUM`) of each group."""

    imbibition_regions: tuple[Integer, ...]
    """Imbibition region number (`IMBNUM`) of each group, `0` when no imbibition regions are used."""

    cell_indices: tuple[IntCellArray | None, ...]
    """
    Ascending cell indices of each group. `None` means the group holds every cell, which is the
    case whenever there is a single group, so callers can use whole-array views and skip the
    gather and scatter.
    """

    def __len__(self) -> int:
        return len(self.saturation_regions)


@numba.njit(cache=True)
def sort_cells_by_region(
    saturation_region: IntCellArray,
    imbibition_region: IntCellArray,
    use_imbibition_region: Boolean,
    stride: Integer,
    offsets: IntArray[OneDimension],
    order: IntCellArray,
) -> None:
    """
    Returns counting sort of the cells by `saturation_region * stride + imbibition_region`.

    The sort is stable, so the cells of each group stay in ascending order. `offsets` has one entry more
    than there are keys, and must be zero on entry. On exit the cells of key `k` are
    `order[offsets[k] : offsets[k + 1]]`.
    """
    size = saturation_region.size
    for cell in range(size):
        key = saturation_region[cell] * stride
        if use_imbibition_region:
            key += imbibition_region[cell]
        offsets[key + 1] += 1

    for key in range(offsets.size - 1):
        offsets[key + 1] += offsets[key]

    # `cursor` walks each key's slot, leaving `offsets` untouched for the caller.
    cursor = offsets[:-1].copy()
    for cell in range(size):
        key = saturation_region[cell] * stride
        if use_imbibition_region:
            key += imbibition_region[cell]
        order[cursor[key]] = cell
        cursor[key] += 1


def group_cells_by_region(
    *,
    saturation_region: IntCellArray,
    imbibition_region: IntCellArray | None = None,
) -> RegionGroups:
    """
    Groups cells by `(SATNUM, IMBNUM)`, once, so that later timesteps can evaluate each group's
    tables without searching the region arrays again.

    Groups are ordered by saturation region and then imbibition region, and the cells in each
    group keep their original order.

    :param saturation_region: Saturation region number of every cell.
    :param imbibition_region: Imbibition region number of every cell. Cells are grouped by
        saturation region alone when this is not given.
    :returns: The cell groups. Region numbers may be far apart: memory follows the number of
        cells and of distinct numbers, not the largest number.
    :raises ValidationError: If the two arrays differ in size, or a region number is negative.
    """
    size = saturation_region.size
    use_imbibition_region = imbibition_region is not None

    if imbibition_region is None:
        imbibition_region = typing.cast(IntCellArray, saturation_region[:0])
    elif imbibition_region.size != size:
        raise ValidationError(
            f"`imbibition_region` has {imbibition_region.size} values; "
            f"`saturation_region` has {size}."
        )

    if size == 0:
        raise ValidationError("`saturation_region` is empty, so there are no cells to group.")
    if saturation_region.min() < 0 or (use_imbibition_region and imbibition_region.min() < 0):
        raise ValidationError("Region numbers must not be negative.")

    # The counting below takes memory for every region number up to the largest, so numbers
    # that are far apart are replaced by their rank first, and put back at the end.
    saturation_numbers: NumberArray[OneDimension] | None = None
    imbibition_numbers: NumberArray[OneDimension] | None = None
    stride = int(imbibition_region.max()) + 1 if use_imbibition_region else 1
    key_count = (int(saturation_region.max()) + 1) * stride
    if key_count > max(MAXIMUM_DIRECT_REGION_KEYS, 4 * size):
        saturation_numbers, saturation_ranks = np.unique(saturation_region, return_inverse=True)  # type: ignore[assignment]
        saturation_region = typing.cast(
            IntCellArray, saturation_ranks.astype(saturation_region.dtype)
        )
        if use_imbibition_region:
            imbibition_numbers, imbibition_ranks = np.unique(  # type: ignore[assignment]
                imbibition_region, return_inverse=True
            )
            imbibition_region = typing.cast(
                IntCellArray, imbibition_ranks.astype(imbibition_region.dtype)
            )
        stride = int(imbibition_region.max()) + 1 if use_imbibition_region else 1
        key_count = (int(saturation_region.max()) + 1) * stride

    offsets = np.zeros(key_count + 1, dtype=np.int64)
    order = np.empty(size, dtype=np.int64)
    sort_cells_by_region(
        saturation_region=saturation_region,
        imbibition_region=imbibition_region,
        use_imbibition_region=use_imbibition_region,
        stride=stride,
        offsets=offsets,
        order=order,
    )

    saturation_regions: list[int] = []
    imbibition_regions: list[int] = []
    cell_indices: list[IntCellArray | None] = []
    occupied = np.flatnonzero(offsets[1:] != offsets[:-1])
    for key in occupied.tolist():
        saturation_regions.append(key // stride)
        imbibition_regions.append(key % stride if use_imbibition_region else 0)
        cell_indices.append(typing.cast(IntCellArray, order[offsets[key] : offsets[key + 1]]))

    if saturation_numbers is not None:
        saturation_regions = [int(saturation_numbers[rank]) for rank in saturation_regions]
    if imbibition_numbers is not None:
        imbibition_regions = [int(imbibition_numbers[rank]) for rank in imbibition_regions]

    if len(occupied) == 1:
        cell_indices = [None]
    return RegionGroups(
        saturation_regions=tuple(saturation_regions),
        imbibition_regions=tuple(imbibition_regions),
        cell_indices=tuple(cell_indices),
    )


@attrs.frozen(slots=True)
class Regions:
    """
    Reservoir per-cell region assignments metadata.

    Populated from the `REGIONS` section of a deck, or supplied
    directly by the user. All region arrays are 1-based integer indices
    selecting which PVT, saturation-function, equilibration, or rock
    compaction table applies to each cell.

    All fields are optional, but an important behaviour to note is that when absent,
    region 1 is assumed for every cell in the `get_*_region` methods.
    """

    pvt_region: IntCellArray | None = None
    """
    Shape (n_cells,) - PVT region index per cell (1-based).
    Selects which PVTTables entry from PVT applies.
    Read from PVTNUM. Default: 1 everywhere.
    """

    saturation_region: IntCellArray | None = None
    """
    Shape (n_cells,) - saturation function region index (1-based).
    Selects SWOF/SGOF/SWFN/SGFN table. Read from SATNUM.
    """

    imbibition_region: IntCellArray | None = None
    """
    Shape (n_cells,) - imbibition saturation function region index (1-based).
    Used for hysteresis scanning curves. Read from IMBNUM.
    """

    equilibrium_region: IntCellArray | None = None
    """
    Shape (n_cells,) - equilibration region index (1-based).
    Selects which EQUIL record governs initialisation. Read from EQLNUM.
    """

    rock_region: IntCellArray | None = None
    """
    Shape (n_cells,) - rock compaction region index (1-based).
    Selects ROCK/ROCKTAB table. Read from ROCKNUM when the deck has `ROCKTAB`, otherwise from the
    array `ROCKOPTS` names, `PVTNUM` by default.
    """

    fluid_in_place_region: IntCellArray | None = None
    """
    Shape (n_cells,) - fluid-in-place reporting region (1-based).
    Controls which cells contribute to ROIP/RGIP/RWIP output groups.
    Read from FIPNUM.
    """

    multnum: IntCellArray | None = None
    """
    Shape (n_cells,) - the regions `MULTREGT` multiplies transmissibility between (1-based).
    Read from MULTNUM.
    """

    fluxnum: IntCellArray | None = None
    """
    Shape (n_cells,) - the regions a `MULTREGT` record naming `F` multiplies between (1-based).
    Read from FLUXNUM.
    """

    opernum: IntCellArray | None = None
    """
    Shape (n_cells,) - the regions a `MULTREGT` record naming `O` multiplies between (1-based).
    Read from OPERNUM.
    """

    transmissibility_multipliers: tuple[RegionMultipliers, ...] | None = None
    """
    The `MULTREGT` multipliers between regions, one table per region array the records name, or
    `None` if the deck has none.
    """

    threshold_pressures: RegionThresholdPressures | None = None
    """
    The `THPRES` threshold pressures between equilibration regions, or `None` if the deck has none
    or does not list `THPRES` in `EQLOPTS`. They apply to the connections between cells of
    different `equilibrium_region` numbers.
    """

    numerical_aquifer: IntCellArray | None = None
    """
    Shape (n_cells,) - the number of the numerical aquifer (`AQUNUM`) each cell belongs to, `0`
    for a cell that belongs to none. Set when the aquifers are applied, not read from a keyword.
    """

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that every region number is valid. Region numbers start at 1, except the
        imbibition region, where 0 means imbibition regions are not in use.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for field in attrs.fields(type(self)):
            values = getattr(self, field.name)
            if not isinstance(values, np.ndarray) or values.size == 0:
                continue
            lowest = 0 if field.name in ("imbibition_region", "numerical_aquifer") else 1
            if values.min() < lowest:
                report.error(
                    source=self, message=f"`{field.name}` has region numbers below {lowest}."
                )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        n_cells: int,
        use_default: bool = False,
        active: BooleanCellArray | None = None,
    ) -> Self:
        """
        Builds `Regions` from a parsed DeckFile.

        Missing keywords default to None (region 1 is assumed by callers).

        :param deck_file: Parsed DeckFile.
        :param n_cells: Number of cells in the grid (active or not), for validation.
        :param use_default: If True, missing keywords are filled with region 1.
            Else, they are left as None. Default: False.
        :param active: Which cells of the grid are active. Pass it when the grid has inactive
            cells: decks write `0` as the region number of those (it is ignored), which
            would otherwise fail validation, so inactive cells with a number below 1 are given
            region 1. `None` leaves every number as written.
        :returns: `Regions` object loaded from a deck.
        """
        default_region = 1 if use_default else None
        multiplier_regions = {
            name: load_region_array(
                deck_file,
                name.upper(),
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            )
            for name in ("multnum", "fluxnum", "opernum")
        }
        return cls(
            multnum=multiplier_regions["multnum"],
            fluxnum=multiplier_regions["fluxnum"],
            opernum=multiplier_regions["opernum"],
            transmissibility_multipliers=build_region_multipliers(
                deck_file, regions=multiplier_regions
            ),
            threshold_pressures=build_region_threshold_pressures(deck_file),
            pvt_region=load_region_array(
                deck_file,
                "PVTNUM",
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            ),
            saturation_region=load_region_array(
                deck_file,
                "SATNUM",
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            ),
            imbibition_region=load_region_array(
                deck_file,
                "IMBNUM",
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            ),
            equilibrium_region=load_region_array(
                deck_file,
                "EQLNUM",
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            ),
            rock_region=load_region_array(
                deck_file,
                get_rock_region_keyword(deck_file),
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            ),
            fluid_in_place_region=load_region_array(
                deck_file,
                "FIPNUM",
                n_cells=n_cells,
                default_region=default_region,
                active=active,
            ),
        )

    def group_saturation_cells(self, *, use_imbibition_region: bool = False) -> RegionGroups:
        """
        Groups the cells by the regions that decide their saturation function tables.

        The regions do not change during a run, so call this once and reuse the result.

        :param use_imbibition_region: Group by `(SATNUM, IMBNUM)` rather than by `SATNUM` alone.
            Needed once imbibition tables are evaluated, a cell then being described by both.
        :returns: The cell groups.
        :raises ValidationError: If `saturation_region` is not set, or `use_imbibition_region`
            is set while `imbibition_region` is not.
        """
        if self.saturation_region is None:
            raise ValidationError("`saturation_region` is not set, so cells cannot be grouped.")
        if use_imbibition_region and self.imbibition_region is None:
            raise ValidationError(
                "`imbibition_region` is not set, so cells cannot be grouped by it."
            )
        return group_cells_by_region(
            saturation_region=self.saturation_region,
            imbibition_region=self.imbibition_region if use_imbibition_region else None,
        )

    def get_pvt_region(self, cell_idx: Integer) -> Integer:
        """Returns the PVT region for a cell, defaulting to 1."""
        if self.pvt_region is None:
            return 1
        return self.pvt_region[cell_idx]

    get_pvtnum = get_pvt_region

    def get_saturation_region(self, cell_idx: Integer) -> Integer:
        """Returns the saturation function region for a cell, defaulting to 1."""
        if self.saturation_region is None:
            return 1
        return self.saturation_region[cell_idx]

    get_satnum = get_saturation_region

    def get_imbibition_region(self, cell_idx: Integer) -> Integer:
        """Returns the imbibition region for a cell, defaulting to 1."""
        if self.imbibition_region is None:
            return 1
        return self.imbibition_region[cell_idx]

    def get_equilibration_region(self, cell_idx: Integer) -> Integer:
        """Returns the equilibration region for a cell, defaulting to 1."""
        if self.equilibrium_region is None:
            return 1
        return self.equilibrium_region[cell_idx]

    get_eqlnum = get_equilibration_region

    def get_fluid_in_place_region(self, cell_idx: Integer) -> Integer:
        """Returns the fluid-in-place region for a cell, defaulting to 1."""
        if self.fluid_in_place_region is None:
            return 1
        return self.fluid_in_place_region[cell_idx]

    get_fipnum = get_fluid_in_place_region

    def get_rock_region(self, cell_idx: Integer) -> Integer:
        """Returns the rock function region for a cell, defaulting to 1."""
        if self.rock_region is None:
            return 1
        return self.rock_region[cell_idx]

    get_rocknum = get_rock_region

    def update(self, **changes: typing.Any) -> Self:
        """
        Returns a copy with the fields given changed, each as a new value or a function of the
        current one. See `bores.update`.

        :param changes: The fields to change, by name.
        :returns: The new object, or this one if nothing changes.
        :raises ValidationError: If a name is not a field that can be updated, or the result is
            not valid.
        """
        return update(self, **changes)


RegionSelector: typing.TypeAlias = slice | BooleanCellArray
"""Indexes the cells of one region: a slice of all cells for a single region, otherwise a mask."""


def iterate_regions(
    region_index: IntCellArray,
) -> typing.Iterator[tuple[np.integer[typing.Any], RegionSelector]]:
    """
    Yields each region number with the cells it selects.

    A grid with a single region selects all of its cells with a slice, which reads and writes
    the cell arrays in place, where a mask would copy every array it selects.

    :param region_index: Region number of each cell.
    :returns: `(region number, selector)` pairs, to index a cell array with.
    """
    region_numbers = np.unique(region_index)
    if len(region_numbers) == 1:
        yield region_numbers[0], slice(None)
        return
    for region_number in region_numbers:
        yield region_number, region_index == region_number
