"""Tests for `bores.reservoir.transmissibility.region_multipliers`."""

import typing
import warnings

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Permeability, Rock
from bores.reservoir.transmissibility import (
    compute_connection_transmissibilities,
    region_multipliers,
)
from bores.reservoir.transmissibility.region_multipliers import (
    CONNECTION_CODES,
    RegionMultipliers,
    apply_interior_region_multipliers,
    build_region_multipliers,
)
from bores.types import IntCellArray

N_CELLS = 3
MULTNUM = np.array([1, 2, 2], dtype=np.int32)


def make_deck(records: str, *, arrays: str = "MULTNUM\n 1 2 2 /\n") -> DeckFile:
    return DeckFile(
        f"RUNSPEC\nFIELD\nSPECGRID\n 3 1 1 1 F /\nGRID\n{arrays}MULTREGT\n{records}/\n",
        encoding="utf-8",
    )


def build(
    records: str, *, multnum: IntCellArray = MULTNUM, **others: IntCellArray | None
) -> tuple[RegionMultipliers, ...]:
    tables = build_region_multipliers(
        make_deck(records),
        regions={"multnum": multnum, "fluxnum": None, "opernum": None, **others},
    )
    assert tables is not None
    return tables


def make_rock() -> Rock:
    ones = np.ones(N_CELLS)
    return Rock(
        porosity=ones * 0.2,  # type: ignore[arg-type]
        absolute_permeability=Permeability(x=ones * 100.0, y=ones * 100.0, z=ones * 100.0),  # type: ignore[arg-type]
        net_to_gross=ones,  # type: ignore[arg-type]
        connate_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        irreducible_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_water=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_gas=ones * 0.1,  # type: ignore[arg-type]
        residual_gas_saturation=ones * 0.05,  # type: ignore[arg-type]
    )


def faces(
    records: str | None,
    *,
    nnc: bool = False,
    aquifer: IntCellArray | None = None,
    **others: IntCellArray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Interior and NNC transmissibilities of a 3x1x1 grid, with the records applied."""
    grid = make_cartesian_grid(
        nx=3,
        ny=1,
        nz=1,
        dx=10.0,
        dy=10.0,
        dz=10.0,
        nnc_cell_indices=np.array([[0, 2]]) if nnc else None,
        nnc_transmissibilities=np.array([8.0]) if nnc else None,
    )
    regions = None
    if records is not None:
        arrays = {"multnum": MULTNUM, **others}
        regions = Regions(
            multnum=MULTNUM,
            numerical_aquifer=aquifer,
            transmissibility_multipliers=build_region_multipliers(
                make_deck(records),
                regions={"multnum": MULTNUM, "fluxnum": None, "opernum": None, **arrays},
            ),
            **{name: value for name, value in others.items()},
        )
    result = compute_connection_transmissibilities(grid, make_rock(), regions=regions)
    order = np.argsort(
        [grid.face_cell_indices[face, 0] for face in grid.interior_face_indices], kind="stable"
    )
    return result.interior[order], result.nnc, result.boundary


class TestBuildRegionMultipliers:
    """The records become one resolved table per region array."""

    def test_a_deck_without_the_keyword_has_no_tables(self) -> None:
        deck = DeckFile("RUNSPEC\nFIELD\nSPECGRID\n 3 1 1 1 F /\n", encoding="utf-8")
        assert build_region_multipliers(deck, regions={"multnum": MULTNUM}) is None

    def test_a_pair_is_the_same_whichever_region_is_named_first(self) -> None:
        (forward,) = build(" 1 2 0.1 /\n")
        (backward,) = build(" 2 1 0.1 /\n")
        np.testing.assert_array_equal(forward.pair_keys, backward.pair_keys)

    def test_a_later_record_for_the_same_pair_replaces_the_earlier_one(self) -> None:
        (table,) = build(" 1 2 0.1 /\n 2 1 0.3 /\n")
        assert table.pair_values.tolist() == [0.3]

    def test_a_defaulted_region_stands_for_every_other_region(self) -> None:
        (table,) = build(" 1 1* 0.5 /\n", multnum=np.array([1, 2, 3], dtype=np.int32))
        assert table.pair_values.tolist() == [0.5, 0.5]
        assert table.same_keys.size == 0

    def test_a_region_written_twice_multiplies_its_own_connections(self) -> None:
        (table,) = build(" 2 2 0.5 /\n")
        assert table.pair_keys.size == 0
        assert table.same_keys.tolist() == [2]
        assert table.same_values.tolist() == [0.5]

    def test_the_directions_and_connections_are_kept(self) -> None:
        (table,) = build(" 1 2 0.1 XZ NNC /\n")
        assert table.pair_axes.tolist() == [1 | 4]
        assert table.pair_connections.tolist() == [CONNECTION_CODES["NNC"]]

    def test_a_record_for_a_region_outside_the_numbers_of_the_cells_warns_that_it_has_no_effect(
        self,
    ) -> None:
        with pytest.warns(UserWarning, match=r"1 `MULTREGT` record\(s\).*no effect.*\[7\]"):
            build(" 1 7 0.1 /\n")

    def test_a_region_inside_the_range_that_no_cell_has_is_left_alone(self) -> None:
        # The cells hold regions 1 and 3, so 2 is a gap in a generated table, not a mistake
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build(" 1 2 0.1 /\n", multnum=np.array([1, 3, 3], dtype=np.int32))

    def test_a_record_for_regions_that_exist_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build(" 1 2 0.1 /\n 2 1* 0.5 /\n")

    def test_a_negative_multiplier_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="negative multiplier"):
            build(" 1 2 -0.1 /\n")

    def test_a_record_naming_an_array_the_deck_lacks_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="no `FLUXNUM`"):
            build(" 1 2 0.1 XYZ ALL F /\n")


class TestApplyRegionMultipliers:
    """The transmissibilities of the faces and NNCs between regions are multiplied."""

    base = faces(None)[0]

    @pytest.mark.parametrize("record", [" 1 2 0.1 X /\n", " 2 1 0.1 X /\n"], ids=["1 2", "2 1"])
    def test_only_the_face_between_the_two_regions_is_scaled_in_either_order(
        self, record: str
    ) -> None:
        interior, _, _ = faces(record)
        np.testing.assert_allclose(interior, self.base * [0.1, 1.0])

    def test_a_direction_the_face_does_not_have_leaves_it_alone(self) -> None:
        interior, _, _ = faces(" 1 2 0.1 YZ /\n")
        np.testing.assert_array_equal(interior, self.base)

    def test_a_region_written_twice_scales_each_of_its_connections_once(self) -> None:
        interior, _, _ = faces(" 2 2 0.5 /\n")
        np.testing.assert_allclose(interior, self.base * [0.5, 0.5])

    def test_a_pair_and_a_region_record_both_apply(self) -> None:
        interior, _, _ = faces(" 1 2 0.1 /\n 2 2 0.5 /\n")
        np.testing.assert_allclose(interior, self.base * [0.05, 0.5])

    def test_records_on_different_arrays_multiply(self) -> None:
        fluxnum = np.array([1, 1, 2], dtype=np.int32)
        interior, _, _ = faces(" 1 2 0.1 /\n 1 2 0.5 XYZ ALL F /\n", fluxnum=fluxnum)
        np.testing.assert_allclose(interior, self.base * [0.1, 0.5])

    def test_boundary_faces_are_not_scaled(self) -> None:
        _, _, boundary = faces(" 1* 1* 0.1 /\n")
        np.testing.assert_array_equal(boundary, faces(None)[2])

    def test_no_records_give_the_transmissibilities_unchanged(self) -> None:
        np.testing.assert_array_equal(faces(None)[0], self.base)

    @pytest.mark.parametrize(
        ("connections", "factor"),
        [("ALL", 0.1), ("NNC", 0.1), ("NONNC", 1.0)],
    )
    def test_a_grid_nnc_is_scaled_unless_the_record_is_for_neighbours(
        self, connections: str, factor: float
    ) -> None:
        _, nnc, _ = faces(f" 1 2 0.1 XYZ {connections} /\n", nnc=True)
        assert nnc is not None
        assert nnc.tolist() == pytest.approx([8.0 * factor])

    @pytest.mark.parametrize(("connections", "factor"), [("NOAQUNNC", 1.0), ("NNC", 0.1)])
    def test_an_aquifer_connection_is_left_alone_only_by_noaqunnc(
        self, connections: str, factor: float
    ) -> None:
        aquifer = np.array([1, 0, 0], dtype=np.int64)
        _, nnc, _ = faces(f" 1 2 0.1 XYZ {connections} /\n", nnc=True, aquifer=aquifer)
        assert nnc is not None
        assert nnc.tolist() == pytest.approx([8.0 * factor])

    def test_an_ordinary_nnc_is_scaled_by_noaqunnc(self) -> None:
        _, nnc, _ = faces(" 1 2 0.1 XYZ NOAQUNNC /\n", nnc=True)
        assert nnc is not None
        assert nnc.tolist() == pytest.approx([0.8])


class TestNeighbouringFaces:
    """A face joining cells that are not IJK neighbours is a non-neighbouring connection."""

    def scale(self, connections: str, *, second_cell: int) -> float:
        (table,) = build(f" 1 2 0.1 XYZ {connections} /\n")
        transmissibilities = np.array([1.0])
        apply_interior_region_multipliers(
            transmissibilities,
            np.array([0], dtype=np.int64),
            np.array([[0, second_cell]], dtype=np.int64),
            np.array([[1.0, 0.0, 0.0]]),
            MULTNUM,
            np.empty(0, dtype=np.int64),
            False,
            3,
            1,
            1,
            table.pair_keys,
            table.pair_values,
            table.pair_axes,
            table.pair_connections,
            table.same_keys,
            table.same_values,
            table.same_axes,
            table.same_connections,
        )
        return float(transmissibilities[0])

    @pytest.mark.parametrize(
        ("connections", "neighbour", "skipping"),
        [("NNC", 1.0, 0.1), ("NONNC", 0.1, 1.0), ("ALL", 0.1, 0.1)],
    )
    def test_a_face_is_a_neighbour_only_when_the_cells_are_next_to_each_other(
        self, connections: str, neighbour: float, skipping: float
    ) -> None:
        assert self.scale(connections, second_cell=1) == pytest.approx(neighbour)
        assert self.scale(connections, second_cell=2) == pytest.approx(skipping)


class TestRegionsFromDeck:
    """`Regions.from_deck` reads the region arrays and resolves the records."""

    def test_the_multiplier_tables_and_the_array_are_loaded(self) -> None:
        regions = Regions.from_deck(make_deck(" 1 2 0.1 /\n"), n_cells=N_CELLS)
        assert regions.multnum is not None
        assert regions.multnum.tolist() == MULTNUM.tolist()
        assert typing.cast("tuple", regions.transmissibility_multipliers)[0].array == "multnum"

    def test_a_deck_without_the_keyword_has_none(self) -> None:
        deck = DeckFile(
            "RUNSPEC\nFIELD\nSPECGRID\n 3 1 1 1 F /\nGRID\nMULTNUM\n 1 2 2 /\n", encoding="utf-8"
        )
        assert Regions.from_deck(deck, n_cells=N_CELLS).transmissibility_multipliers is None


class TestMultiplierLimits:
    """`MULTREGT` records do not pair regions without limit, and take finite multipliers."""

    @pytest.mark.parametrize("multiplier", ["1e999", "-1"])
    def test_a_multiplier_that_is_not_finite_or_is_negative_is_refused(
        self, multiplier: str
    ) -> None:
        with pytest.raises(ValidationError):
            build(f" 1 2 {multiplier} /\n")

    def test_records_at_the_pair_limit_are_built(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(region_multipliers, "MAXIMUM_REGION_PAIRS", 4)
        (table,) = build(" 1* 1* 0.5 /\n", multnum=np.array([1, 2], dtype=np.int32))
        assert table.pair_values.tolist() == [0.5]

    def test_a_record_with_defaulted_regions_past_the_limit_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(region_multipliers, "MAXIMUM_REGION_PAIRS", 8)
        with pytest.raises(ValidationError, match="MAXIMUM_REGION_PAIRS"):
            build(" 1* 1* 0.5 /\n", multnum=np.arange(1, 5, dtype=np.int32))

    def test_several_records_that_add_up_past_the_limit_are_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(region_multipliers, "MAXIMUM_REGION_PAIRS", 5)
        with pytest.raises(ValidationError, match="MAXIMUM_REGION_PAIRS"):
            build(" 1 1* 0.5 /\n 2 1* 0.5 /\n", multnum=np.arange(1, 4, dtype=np.int32))


class TestMultregtInSchedule:
    """A `MULTREGT` after `SCHEDULE` counts from its own date, not before it."""

    def test_a_record_in_the_schedule_section_is_in_the_table_of_its_date_and_after(self) -> None:
        deck = DeckFile(
            "RUNSPEC\nFIELD\nSPECGRID\n 3 1 1 1 F /\nGRID\nMULTNUM\n 1 2 2 /\n"
            "SCHEDULE\nTSTEP\n 10 /\nMULTREGT\n1 2 0.5 /\n/\n",
            encoding="utf-8",
        )
        regions = {"multnum": MULTNUM, "fluxnum": None, "opernum": None}
        at_start = build_region_multipliers(deck, regions=regions)
        later = build_region_multipliers(deck, regions=regions, at=10.0)
        assert not at_start
        assert later is not None
        assert later[0].pair_values.tolist() == [0.5]
