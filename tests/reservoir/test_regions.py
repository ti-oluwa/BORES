"""Tests for `bores.reservoir.regions`."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.reservoir.model import validate_regions
from bores.reservoir.regions import (
    Regions,
    group_cells_by_region,
    iterate_regions,
    load_region_array,
)
from bores.types import (
    BooleanArray,
    IntCellArray,
    OneDimension,
)

# A 2x2 grid whose first and last cells are inactive. Like Norne's `EQLNUM` and `FIPNUM`, the deck
# writes 0 as the region of those cells, which Eclipse ignores.


DECK = "METRIC\nSPECGRID\n 2 2 1 1 F /\nEQLNUM\n 0 2 3 0 /\nFIPNUM\n 0 1 1 0 /\n"

ACTIVE = np.array([False, True, True, False])


def deck() -> DeckFile:
    return DeckFile(DECK)


class TestRegionsFromDeck:
    """`Regions.from_deck` and the active-cell mask."""

    def test_inactive_cells_with_region_zero_get_region_one(self) -> None:
        regions = Regions.from_deck(deck(), n_cells=4, use_default=True, active=ACTIVE)
        assert regions.equilibrium_region.tolist() == [1, 2, 3, 1]
        assert regions.fluid_in_place_region.tolist() == [1, 1, 1, 1]
        validate_regions(regions, 4)

    def test_active_cells_are_never_changed(self) -> None:
        regions = Regions.from_deck(deck(), n_cells=4, use_default=True, active=ACTIVE)
        assert regions.equilibrium_region[ACTIVE].tolist() == [2, 3]

    def test_without_the_active_mask_numbers_are_left_as_written_and_validation_explains(
        self,
    ) -> None:
        regions = Regions.from_deck(deck(), n_cells=4, use_default=True)
        assert regions.equilibrium_region.tolist() == [0, 2, 3, 0]
        with pytest.raises(ValidationError, match=r"2 region number\(s\) below 1 .*active=\.\.\."):
            validate_regions(regions, 4)

    def test_a_zero_in_an_active_cell_is_still_an_error(self) -> None:
        everything_active = np.ones(4, dtype=bool)
        regions = Regions.from_deck(deck(), n_cells=4, use_default=True, active=everything_active)
        with pytest.raises(ValidationError, match="below 1"):
            validate_regions(regions, 4)

    def test_the_active_mask_must_match_the_grid(self) -> None:
        with pytest.raises(ValidationError, match="`active` has shape"):
            load_region_array(deck(), "EQLNUM", 4, active=np.ones(3, dtype=bool))

    def test_missing_keywords_still_default_to_region_one(self) -> None:
        only_grid = DeckFile("METRIC\nSPECGRID\n 2 2 1 1 F /\n")
        regions = Regions.from_deck(only_grid, n_cells=4, use_default=True, active=ACTIVE)
        assert regions.equilibrium_region.tolist() == [1, 1, 1, 1]


class TestRockTableRegion:
    """The array that picks a cell's `ROCK` record is `PVTNUM` unless `ROCKOPTS` or `ROCKTAB` say."""

    ARRAYS = "PVTNUM\n 1 1 2 2 /\nSATNUM\n 1 2 1 2 /\nROCKNUM\n 2 2 2 1 /\n"
    TABLE = "ROCKTAB\n 1000 1.0 1.0\n 4000 1.1 1.2 /\n"

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            ("", [1, 1, 2, 2]),
            ("ROCKOPTS\n PRESSURE NOSTORE PVTNUM /\n", [1, 1, 2, 2]),
            ("ROCKOPTS\n PRESSURE NOSTORE SATNUM /\n", [1, 2, 1, 2]),
            ("ROCKOPTS\n PRESSURE NOSTORE ROCKNUM /\n", [2, 2, 2, 1]),
            (TABLE, [2, 2, 2, 1]),
        ],
        ids=["default", "pvtnum", "satnum", "rocknum", "rocktab"],
    )
    def test_the_rock_region_is_the_array_that_picks_the_record(
        self, options: str, expected: list[int]
    ) -> None:
        text = "METRIC\nSPECGRID\n 2 2 1 1 F /\nPROPS\n" + self.ARRAYS + options
        regions = Regions.from_deck(DeckFile(text), n_cells=4, use_default=False)
        assert regions.rock_region.tolist() == expected

    def test_a_deck_without_the_array_falls_back_to_rocknum(self) -> None:
        text = "METRIC\nSPECGRID\n 2 2 1 1 F /\nPROPS\nROCKNUM\n 2 2 2 1 /\n"
        regions = Regions.from_deck(DeckFile(text), n_cells=4, use_default=False)
        assert regions.rock_region.tolist() == [2, 2, 2, 1]


class TestIterateRegions:
    """`iterate_regions` yields each region with a selector for its cells."""

    def test_a_single_region_is_selected_with_a_slice(self) -> None:
        regions = list(iterate_regions(np.array([4, 4, 4])))
        assert len(regions) == 1
        number, selector = regions[0]
        assert number == 4
        assert selector == slice(None)

    def test_several_regions_are_selected_with_masks_in_ascending_order(self) -> None:
        region_index: IntCellArray = np.array([2, 1, 2, 3])
        found = {int(number): selector for number, selector in iterate_regions(region_index)}
        assert list(found) == [1, 2, 3]
        mask: BooleanArray[OneDimension] = found[2]
        np.testing.assert_array_equal(mask, [True, False, True, False])


class TestGroupCellsByRegion:
    """Cells are grouped by region number, whatever the numbers are."""

    def test_numbers_that_are_far_apart_give_the_same_groups_without_a_large_allocation(
        self,
    ) -> None:
        saturation = np.array([1, 2_000_000_000, 1, 2_000_000_000], dtype=np.int32)

        groups = group_cells_by_region(saturation_region=saturation)

        assert groups.saturation_regions == (1, 2_000_000_000)
        assert groups.cell_indices[0].tolist() == [0, 2]
        assert groups.cell_indices[1].tolist() == [1, 3]

    def test_imbibition_numbers_that_are_far_apart_are_put_back(self) -> None:
        saturation = np.array([1, 1, 2, 2], dtype=np.int32)
        imbibition = np.array([5, 1_500_000_000, 5, 5], dtype=np.int32)

        groups = group_cells_by_region(saturation_region=saturation, imbibition_region=imbibition)

        assert groups.saturation_regions == (1, 1, 2)
        assert groups.imbibition_regions == (5, 1_500_000_000, 5)
        assert [indices.tolist() for indices in groups.cell_indices] == [[0], [1], [2, 3]]

    def test_small_numbers_give_the_groups_of_their_values(self) -> None:
        saturation = np.array([3, 1, 3, 2], dtype=np.int32)

        groups = group_cells_by_region(saturation_region=saturation)

        assert groups.saturation_regions == (1, 2, 3)
        assert [indices.tolist() for indices in groups.cell_indices] == [[1], [3], [0, 2]]
