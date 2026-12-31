"""Tests for `bores.reservoir.transmissibility.edits`: `TRANX`, `EDITNNC` and `EDITNNCR`."""

import warnings

import numpy as np
import pytest

from bores.constants import c
from bores.deck import DeckFile
from bores.grids.base import Grid
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Rock
from bores.reservoir.transmissibility import (
    ConnectionTransmissibilities,
    compute_connection_transmissibilities,
)
from bores.types import UnitSystem
from bores.units import get_darcy_flow_constant

HEAD = """FIELD
SPECGRID
 4 1 2 1 F /
DX
 8*100 /
DY
 8*100 /
DZ
 8*10 /
TOPS
 4*1000 /
PORO
 8*0.2 /
PERMX
 8*100 /
PERMY
 8*100 /
PERMZ
 8*10 /
"""


def build(extra: str) -> tuple[Grid, ConnectionTransmissibilities]:
    deck_file = DeckFile(HEAD + extra)
    grid = Grid.from_deck(deck_file)
    rock = Rock.from_deck(deck_file, grid=grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return grid, compute_connection_transmissibilities(grid, rock)


def interior_value(
    grid: Grid, transmissibilities: ConnectionTransmissibilities, a: int, b: int
) -> float:
    """The interior transmissibility of the face between the cells with flat indices `a` and `b`."""
    faces = np.asarray(grid.interior_face_indices)
    cells = np.sort(grid.face_cell_indices[faces], axis=1)
    (position,) = np.flatnonzero((cells[:, 0] == min(a, b)) & (cells[:, 1] == max(a, b)))
    return float(transmissibilities.interior[position])


class TestTransmissibilityFromTheDeck:
    """`TRANX` is the transmissibility of a connection, and no multiplier is applied to it."""

    def test_a_given_value_replaces_the_face_and_a_multiplier_does_not_touch_it(self) -> None:
        grid, plain = build("")
        _, given = build("MULTX\n 8*0.5 /\nEDIT\nEQUALS\n TRANX 2.0 1 1 1 1 1 1 /\n/\n")
        # The face between cells 0 and 1 takes the deck's value, in barrels, as a geometric one
        expected = 2.0 * c.BARRELS_TO_CUBIC_FEET / get_darcy_flow_constant(UnitSystem.FIELD)
        assert interior_value(grid, given, 0, 1) == pytest.approx(expected)
        # A face the deck gives no value for is only multiplied
        assert interior_value(grid, given, 1, 2) == pytest.approx(
            0.5 * interior_value(grid, plain, 1, 2)
        )

    def test_a_value_toward_the_next_layer_is_the_one_of_the_cell_above(self) -> None:
        grid, plain = build("")
        _, given = build("EDIT\nEQUALS\n TRANZ 5.0 2 2 1 1 1 1 /\n/\n")
        expected = 5.0 * c.BARRELS_TO_CUBIC_FEET / get_darcy_flow_constant(UnitSystem.FIELD)
        assert interior_value(grid, given, 1, 5) == pytest.approx(expected)
        assert interior_value(grid, given, 2, 6) == pytest.approx(
            interior_value(grid, plain, 2, 6)
        )

    def test_a_multiply_for_cells_the_deck_gives_no_value_for_multiplies_what_is_computed(
        self,
    ) -> None:
        grid, plain = build("")
        _, edited = build("EDIT\nMULTIPLY\n TRANX 0.25 1 2 1 1 1 1 /\n TRANZ 3 1 1 1 1 1 1 /\n/\n")
        # The faces of cells 0 and 1 toward their next cell along x, and of cell 0 toward the layer
        assert interior_value(grid, edited, 0, 1) == pytest.approx(
            0.25 * interior_value(grid, plain, 0, 1)
        )
        assert interior_value(grid, edited, 1, 2) == pytest.approx(
            0.25 * interior_value(grid, plain, 1, 2)
        )
        assert interior_value(grid, edited, 0, 4) == pytest.approx(
            3.0 * interior_value(grid, plain, 0, 4)
        )
        # The others are not touched
        assert interior_value(grid, edited, 2, 3) == pytest.approx(
            interior_value(grid, plain, 2, 3)
        )

    def test_a_multiply_after_a_value_multiplies_the_value(self) -> None:
        grid, _ = build("")
        _, edited = build(
            "EDIT\nEQUALS\n TRANX 2.0 1 1 1 1 1 1 /\n/\nMULTIPLY\n TRANX 0.5 1 1 1 1 1 1 /\n/\n"
        )
        expected = 1.0 * c.BARRELS_TO_CUBIC_FEET / get_darcy_flow_constant(UnitSystem.FIELD)
        assert interior_value(grid, edited, 0, 1) == pytest.approx(expected)


class TestEditsToNonNeighbourConnections:
    """`EDITNNC` and `EDITNNCR` change the connections between cells that are not neighbours."""

    NNC = "NNC\n 1 1 1 4 1 2 4.0 /\n/\n"

    def test_a_multiplier_scales_the_connection_and_a_replacement_is_the_final_value(self) -> None:
        factor = c.BARRELS_TO_CUBIC_FEET
        _, multiplied = build(
            self.NNC + "EDIT\nEDITNNC\n 4 1 2 1 1 1 0.5 /\n 1 1 1 4 1 2 3 /\n/\n"
        )
        _, replaced = build(
            self.NNC + "EDIT\nEDITNNC\n 1 1 1 4 1 2 3 /\nEDITNNCR\n 1 1 1 4 1 2 9.0 /\n/\n"
        )
        assert multiplied.nnc is not None and replaced.nnc is not None
        np.testing.assert_allclose(multiplied.nnc, [4.0 * factor * 1.5])
        np.testing.assert_allclose(replaced.nnc, [9.0 * factor])

    def test_a_neighbour_pair_and_a_pair_without_a_connection_are_left_alone(self) -> None:
        grid, plain = build(self.NNC)
        with pytest.warns(UserWarning, match="no non-neighbour connection"):
            deck_file = DeckFile(
                HEAD + self.NNC + "EDIT\nEDITNNC\n 1 1 1 2 1 1 0.001 /\n 2 1 1 3 1 2 0.001 /\n/\n"
            )
            rock = Rock.from_deck(deck_file, grid=Grid.from_deck(deck_file))
            edited = compute_connection_transmissibilities(grid, rock)
        np.testing.assert_array_equal(edited.interior, plain.interior)
        np.testing.assert_array_equal(edited.nnc, plain.nnc)


class TestEditsAndRegionMultipliers:
    """The region multiplier applies once to a connection whose value the deck replaces."""

    def test_the_multiplier_between_the_regions_scales_the_replaced_value_once(self) -> None:
        deck_file = DeckFile(
            HEAD
            + "MULTNUM\n 4*1 4*2 /\nMULTREGT\n 1 2 0.5 XYZ ALL M /\n/\n"
            + "NNC\n 1 1 1 4 1 2 4.0 /\n/\nEDIT\nEDITNNCR\n 1 1 1 4 1 2 9.0 /\n/\n"
        )
        grid = Grid.from_deck(deck_file)
        rock = Rock.from_deck(deck_file, grid=grid)
        regions = Regions.from_deck(deck_file, n_cells=8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compute_connection_transmissibilities(grid, rock, regions=regions)
        assert result.nnc is not None
        np.testing.assert_allclose(result.nnc, [9.0 * 0.5 * c.BARRELS_TO_CUBIC_FEET])
