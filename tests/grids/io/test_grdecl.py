"""Tests for `bores.grids.io.grdecl`."""

import logging
import warnings
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.datastructures import (
    DepthDirection,
    GridOrientation,
    Handedness,
    IndexDirection,
)
from bores.deck import DeckFile
from bores.errors import GridExportError, ValidationError
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.io.grdecl import (
    GridImportError,
    build_grdecl_text,
    count_laterally_disconnected_pairs,
    dump_grdecl,
    format_number,
    load_grdecl,
)
from bores.types import Number, UnitSystem
from tests.factories import DATA_DIR


def cartesian_deck_text(comment: str = "") -> str:
    cells = NX * NY * NZ
    text = f"{comment}SPECGRID\n{NX} {NY} {NZ} 1 F /\n\nGRIDUNIT\nFEET /\n\n"
    text += keyword("DX", [10] * cells) + keyword("DY", [12] * cells)
    text += keyword("DZ", [2] * cells) + keyword("TOPS", [2000] * (NX * NY))
    return text


BASE = """FIELD
SPECGRID
 3 2 2 1 F /
GRIDUNIT
 'FEET' /
{orientation}
DXV
 100 100 100 /
DYV
 50 50 /
DZV
 10 10 /
TOPS
 6*1000 /
"""


def build(orientation_block: str = "") -> str:
    return BASE.format(orientation=orientation_block)


def load(orientation_block: str = "") -> Grid:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_grdecl(build(orientation_block))


def write_deck(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "grid.grdecl"
    path.write_text(body)
    return path


def keyword(name: str, values: list[Number] | list[int]) -> str:
    return f"{name}\n" + " ".join(map(str, values)) + " /\n"


NX, NY, NZ = 4, 3, 3

N = NX * NY * NZ


def cartesian_deck(
    dx: list[int] | None = None,
    dz: list[Number] | None = None,
    tops: list[int] | None = None,
    actnum: list[int] | None = None,
    extra: str = "",
) -> str:
    text = f"SPECGRID\n{NX} {NY} {NZ} 1 F /\nGRIDUNIT\nFEET /\n"
    text += keyword("DX", dx or [10] * N) + keyword("DY", [12] * N) + keyword("DZ", dz or [2] * N)
    text += keyword("TOPS", tops or [2000] * (NX * NY))
    if actnum is not None:
        text += keyword("ACTNUM", actnum)
    return text + extra


class TestMapAxesFromDecks:
    """Decks that declare `MAPAXES`."""

    @pytest.mark.parametrize(
        ("name", "unit_system"),
        [
            ("cartesian", UnitSystem.METRIC),
            ("dome", UnitSystem.FIELD),
            ("snarkgrid", UnitSystem.FIELD),
            ("40X48X13_faults", UnitSystem.FIELD),
        ],
    )
    def test_bundled_decks_with_map_axes_load(self, name: str, unit_system: UnitSystem) -> None:
        grid = load_grdecl(DATA_DIR / f"{name}.grdecl", unit_system=unit_system)
        active = grid.cell_statuses == 1
        assert active.any()
        assert (grid.cell_volumes[active] >= 0.0).all()

    @pytest.mark.parametrize(
        ("mapunits", "metres_per_unit"),
        [("", 1.0), ("MAPUNITS\n 'FEET' /\n", 0.3048)],
        ids=["the-deck's-units", "declared"],
    )
    def test_map_axes_are_in_mapunits_or_else_the_units_of_the_deck(
        self, mapunits: str, metres_per_unit: Number
    ) -> None:
        origin = (450000.0, 6300000.0)
        deck = (
            "METRIC\nSPECGRID\n 3 2 2 1 F /\nGRIDUNIT\n 'METRES' /\n"
            f"{mapunits}MAPAXES\n 450000 6300100 450000 6300000 450100 6300000 /\n"
            "DXV\n 100 100 100 /\nDYV\n 50 50 /\nDZV\n 10 10 /\nTOPS\n 6*1000 /\n"
        )

        grid = load_grdecl(deck)

        axes = grid.metadata["map_axes"]
        assert axes.unit_system == UnitSystem.METRIC
        np.testing.assert_allclose(axes.origin, np.multiply(origin, metres_per_unit), rtol=1e-12)

    def test_deck_with_swapped_map_axes_values_reports_map_axes(self, tmp_path: Path) -> None:
        deck = (DATA_DIR / "cartesian.grdecl").read_text()
        broken = deck.replace(
            "450000.000000  6299900.000000    450000.000000  6300000.000000    450100.000000  6300000.000000",
            "450000.000000  6300000.000000    450100.000000  6300000.000000    450000.000000  6299900.000000",
        )
        assert broken != deck
        broken_path = tmp_path / "broken.grdecl"
        broken_path.write_text(broken)
        with pytest.raises(GridImportError, match="MAPAXES"):
            load_grdecl(broken_path, unit_system=UnitSystem.METRIC)


class TestSources:
    """Loading a grid from a path, a string path or raw text."""

    def test_raw_text_loads_the_same_grid_as_the_file(self, tmp_path: Path) -> None:
        text = cartesian_deck_text()
        path = tmp_path / "deck.grdecl"
        path.write_text(text)

        from_text = load_grdecl(text, unit_system=UnitSystem.FIELD)
        from_file = load_grdecl(path, unit_system=UnitSystem.FIELD)

        assert from_text.cell_volumes.sum() == pytest.approx(from_file.cell_volumes.sum())
        assert from_text.dimensions == from_file.dimensions

    def test_raw_text_longer_than_the_filename_limit_loads(self) -> None:
        text = cartesian_deck_text(comment="-- " + "x" * 5000 + "\n")
        assert len(text) > 4096
        grid = load_grdecl(text, unit_system=UnitSystem.FIELD)
        assert grid.cell_volumes.sum() == pytest.approx(NX * 10 * NY * 12 * NZ * 2)

    def test_string_path_still_loads(self, tmp_path: Path) -> None:
        path = tmp_path / "deck.grdecl"
        path.write_text(cartesian_deck_text())
        grid = load_grdecl(str(path), unit_system=UnitSystem.FIELD)
        assert grid.cell_volumes.sum() == pytest.approx(NX * 10 * NY * 12 * NZ * 2)

    def test_missing_file_path_is_reported_as_missing(self, tmp_path: Path) -> None:
        with pytest.raises(GridImportError, match="No file exists"):
            load_grdecl(str(tmp_path / "absent.grdecl"), unit_system=UnitSystem.FIELD)

    def test_very_long_single_line_string_is_reported_not_crashed(self) -> None:
        with pytest.raises(GridImportError, match="No file exists"):
            load_grdecl("x" * 5000, unit_system=UnitSystem.FIELD)


class TestGridOrientation:
    """`GDORIENT` is recorded, written back, and never changes the geometry."""

    def test_absent_keyword_gives_no_orientation(self) -> None:
        assert load().orientation is None

    def test_default_record_is_recorded(self) -> None:
        with pytest.warns(UserWarning, match="handedness=right"):
            grid = load_grdecl(build("GDORIENT\n INC INC INC DOWN RIGHT /"))
        assert grid.orientation == GridOrientation()
        assert grid.orientation.is_default

    def test_left_handed_declaration_matching_the_geometry_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            grid = load_grdecl(build("GDORIENT\n INC INC INC DOWN LEFT /"))
        assert grid.orientation.handedness is Handedness.LEFT

    def test_index_directions_alone_do_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_grdecl(build("GDORIENT\n DEC DEC INC DOWN LEFT /"))

    def test_bare_record_takes_defaults(self) -> None:
        assert load("GDORIENT\n /").orientation == GridOrientation()

    def test_items_are_translated_from_deck_spelling(self) -> None:
        orientation = load("GDORIENT\n DEC INC DEC UP LEFT /").orientation
        assert orientation == GridOrientation(
            i_direction=IndexDirection.DECREASING,
            j_direction=IndexDirection.INCREASING,
            k_direction=IndexDirection.DECREASING,
            depth_direction=DepthDirection.UP,
            handedness=Handedness.LEFT,
        )
        assert orientation.non_default_items == {
            "i_direction": "decreasing",
            "k_direction": "decreasing",
            "depth_direction": "up",
            "handedness": "left",
        }

    def test_handedness_that_contradicts_the_geometry_warns(self) -> None:
        with pytest.warns(UserWarning, match=r"GDORIENT.*handedness=right.*left-handed"):
            load_grdecl(build("GDORIENT\n DEC INC INC DOWN RIGHT /"))

    def test_upward_depth_warning_mentions_gravity(self) -> None:
        with pytest.warns(UserWarning, match="gravity"):
            load_grdecl(build("GDORIENT\n INC INC INC UP LEFT /"))

    def test_geometry_is_not_changed_by_orientation(self) -> None:
        plain = load()
        flipped = load("GDORIENT\n DEC DEC DEC UP LEFT /")
        assert (plain.cell_centroids == flipped.cell_centroids).all()
        assert (plain.cell_volumes == flipped.cell_volumes).all()

    def test_dump_writes_non_default_orientation_and_round_trips(self) -> None:
        grid = load("GDORIENT\n DEC INC DEC UP LEFT /")
        text = dump_grdecl(grid)
        assert "GDORIENT" in text
        assert "DEC  INC  DEC  UP  LEFT" in text
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reloaded = load_grdecl(text, unit_system=UnitSystem.FIELD)
        assert reloaded.orientation == grid.orientation

    @pytest.mark.parametrize("block", ["", "GDORIENT\n INC INC INC DOWN RIGHT /"])
    def test_dump_omits_default_or_absent_orientation(self, block: str) -> None:
        assert "GDORIENT" not in dump_grdecl(load(block))

    def test_invalid_item_is_rejected(self) -> None:
        with pytest.raises(Exception, match="GDORIENT"):
            load_grdecl(build("GDORIENT\n SIDEWAYS /"))


class TestAssembleGrid:
    """Cartesian and NNC data read from a deck."""

    def test_uniform_deck_stays_a_cartesian_grid(self, tmp_path: Path) -> None:
        grid = load_grdecl(write_deck(tmp_path, cartesian_deck()), unit_system=UnitSystem.FIELD)
        assert grid.metadata["source_format"] == "grdecl_cartesian"
        assert grid.cell_volumes.sum() == pytest.approx(NX * 10 * NY * 12 * NZ * 2)

    def test_uniform_deck_with_south_pointing_map_axes_loads(self, tmp_path: Path) -> None:
        deck = cartesian_deck(extra="MAPAXES\n0 -100 0 0 100 0 /\n")
        grid = load_grdecl(write_deck(tmp_path, deck), unit_system=UnitSystem.FIELD)
        assert grid.metadata["source_format"] == "grdecl_cartesian"
        np.testing.assert_allclose(grid.cell_volumes, 10 * 12 * 2)

    def test_dipping_tops_and_varying_dz_are_kept_and_connected(self, tmp_path: Path) -> None:
        tops = [2000 + 5 * i + 3 * j for j in range(NY) for i in range(NX)]
        dz = [1 + 0.2 * i + 0.1 * k for k in range(NZ) for j in range(NY) for i in range(NX)]
        grid = load_grdecl(
            write_deck(tmp_path, cartesian_deck(dz=dz, tops=tops)),
            unit_system=UnitSystem.FIELD,
        )
        assert grid.cell_volumes.sum() == pytest.approx(sum(dz) * 10 * 12, rel=1e-12)
        thickness = np.array(dz, dtype=float).reshape(NZ, NY, NX)
        layer_tops = np.array(tops, dtype=float).reshape(1, NY, NX) + (
            np.cumsum(thickness, axis=0) - thickness
        )
        np.testing.assert_allclose(
            grid.cell_center_depths, (layer_tops + thickness / 2).ravel(), rtol=1e-12
        )


class TestBlockCentredGeometry:
    """Each cell of a `DX`/`DY`/`DZ`/`TOPS` deck keeps its own volume, depth and thickness."""

    @staticmethod
    def load(tmp_path: Path, **deck_arguments: list[int] | list[Number]) -> Grid:
        deck = cartesian_deck(**deck_arguments)  # type: ignore[arg-type]
        return load_grdecl(write_deck(tmp_path, deck), unit_system=UnitSystem.FIELD)

    @pytest.mark.parametrize(
        "case",
        ["varying-dz-by-column", "dipping-tops", "inactive-cell-with-large-dz"],
    )
    def test_each_cell_keeps_its_deck_volume_depth_and_thickness(
        self, tmp_path: Path, case: str
    ) -> None:
        tops = [2000] * (NX * NY)
        dz = [2.0] * N
        actnum = None
        if case == "varying-dz-by-column":
            dz = [2.0 + (cell % NX) for cell in range(N)]
        elif case == "dipping-tops":
            tops = [2000 + 0.5 * (cell % NX) for cell in range(NX * NY)]
        else:
            dz[4] = 50.0
            actnum = [1] * N
            actnum[4] = 0
        grid = self.load(tmp_path, dz=dz, tops=tops, actnum=actnum)  # type: ignore[arg-type]
        active = grid.cell_statuses == 1
        layer = np.repeat(np.arange(NZ), NX * NY)
        # Layers stack, so the layer tops follow from the thicknesses above them
        expected_top = np.array(tops, dtype=float)[np.arange(N) % (NX * NY)]
        for k in range(1, NZ):
            expected_top[layer == k] = expected_top[layer == k - 1] + np.array(dz)[layer == k - 1]
        np.testing.assert_allclose(grid.cell_volumes[active], (10 * 12 * np.array(dz))[active])
        np.testing.assert_allclose(
            grid.cell_center_depths[active], (expected_top + np.array(dz) / 2)[active]
        )
        np.testing.assert_allclose(grid.cell_thickness[active], np.array(dz)[active])

    def test_laterally_offset_cells_connect_through_their_overlap(self, tmp_path: Path) -> None:
        deck = (
            "SPECGRID\n2 1 1 1 F /\nGRIDUNIT\nFEET /\n"
            + keyword("DX", [10, 10])
            + keyword("DY", [12, 12])
            + keyword("DZ", [10, 10])
            + keyword("TOPS", [1000, 1005])
        )
        grid = load_grdecl(write_deck(tmp_path, deck), unit_system=UnitSystem.FIELD)
        assert len(grid.interior_face_indices) == 1
        face = grid.interior_face_indices[0]
        assert grid.face_areas[face] == pytest.approx(12 * 5)

    def test_cells_that_do_not_overlap_in_depth_are_reported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        deck = (
            "SPECGRID\n2 1 1 1 F /\nGRIDUNIT\nFEET /\n"
            + keyword("DX", [10, 10])
            + keyword("DY", [12, 12])
            + keyword("DZ", [2, 2])
            + keyword("TOPS", [1000, 1010])
        )
        with caplog.at_level(logging.INFO, logger="bores.grids.io.grdecl"):
            load_grdecl(write_deck(tmp_path, deck), unit_system=UnitSystem.FIELD)
        assert [record.levelno for record in caplog.records] == [logging.INFO]
        assert "do not overlap" in caplog.text

    @staticmethod
    def stepped_deck(*, tops: list[int], dz: list[int]) -> str:
        columns = len(tops)
        return (
            f"SPECGRID\n{columns} 1 1 1 F /\nGRIDUNIT\nFEET /\n"
            + keyword("DX", [10] * columns)
            + keyword("DY", [12] * columns)
            + keyword("DZ", dz)
            + keyword("TOPS", tops)
        )

    def test_the_log_says_how_many_of_the_pairs_do_not_overlap_and_what_that_means(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Of the three pairs, the first overlaps and the other two are a step of 10 apart
        deck = self.stepped_deck(tops=[1000, 1001, 1011, 1021], dz=[2, 2, 2, 2])
        with caplog.at_level(logging.INFO, logger="bores.grids.io.grdecl"):
            load_grdecl(write_deck(tmp_path, deck), unit_system=UnitSystem.FIELD)
        message = caplog.records[0].getMessage()
        assert message.startswith("2 of 3 pairs")
        assert "no flow passes directly" in message
        assert "COORD" in message
        assert "ZCORN" in message

    def test_inactive_cells_are_not_counted_in_the_pairs(self) -> None:
        tops = np.array([[[1000.0, 1010.0, 1020.0]]])
        counts = count_laterally_disconnected_pairs(
            tops, np.full_like(tops, 2.0), np.array([[[1, 1, 0]]], dtype=np.int32)
        )
        assert counts == (1, 1)

    def test_actnum_in_a_cartesian_deck_is_applied(self, tmp_path: Path) -> None:
        actnum = [1] * N
        actnum[4] = 0
        grid = load_grdecl(
            write_deck(tmp_path, cartesian_deck(actnum=actnum)), unit_system=UnitSystem.FIELD
        )
        assert grid.cell_statuses[grid.flat_index(0, 1, 0)] == 0
        assert grid.cell_statuses.sum() == N - 1

    def test_dx_varying_across_rows_is_rejected(self, tmp_path: Path) -> None:
        dx = [10 + j for _ in range(NZ) for j in range(NY) for _ in range(NX)]
        with pytest.raises(GridImportError):
            load_grdecl(write_deck(tmp_path, cartesian_deck(dx=dx)), unit_system=UnitSystem.FIELD)

    def test_deck_nnc_flow_transmissibility_is_rescaled_to_cubic_feet_and_round_trips(
        self, tmp_path: Path
    ) -> None:
        deck = cartesian_deck(extra="NNC\n1 1 1 4 3 3 0.5 /\n/\n")
        grid = load_grdecl(write_deck(tmp_path, deck), unit_system=UnitSystem.FIELD)
        from bores.constants import c

        assert grid.nnc_transmissibilities[-1] == pytest.approx(0.5 * c.BARRELS_TO_CUBIC_FEET)
        path = tmp_path / "out.grdecl"
        path.write_text(build_grdecl_text(grid))
        reloaded = load_grdecl(path, unit_system=UnitSystem.FIELD)
        assert reloaded.nnc_transmissibilities[-1] == pytest.approx(
            0.5 * c.BARRELS_TO_CUBIC_FEET, rel=1e-5
        )

    def test_nnc_flow_transmissibility_is_passed_through_unchanged(self) -> None:
        import bores.reservoir.rock as rock_module
        from bores.reservoir.transmissibility import compute_connection_transmissibilities

        n = 4 * 3 * 2
        grid = make_cartesian_grid(
            nx=4,
            ny=3,
            nz=2,
            dx=10.0,
            dy=10.0,
            dz=1.0,
            nnc_cell_indices=np.array([[0, 23], [1, 22]]),
            nnc_transmissibilities=np.array([5.0, 7.0]),
        )
        permeability_type = next(
            getattr(rock_module, name) for name in dir(rock_module) if "Permeab" in name
        )
        ones = np.ones(n)
        rock = rock_module.Rock(
            porosity=ones * 0.2,
            absolute_permeability=permeability_type(x=ones * 100, y=ones * 100, z=ones * 10),
            net_to_gross=ones,
            connate_water_saturation=ones * 0.2,
            irreducible_water_saturation=ones * 0.2,
            residual_oil_saturation_water=ones * 0.2,
            residual_oil_saturation_gas=ones * 0.1,
            residual_gas_saturation=ones * 0.05,
        )
        result = compute_connection_transmissibilities(grid, rock)
        assert result.nnc.tolist() == [5.0, 7.0]

    def test_nnc_requires_a_finite_non_negative_transmissibility(self) -> None:
        kwargs = dict(
            nx=4, ny=3, nz=2, dx=10.0, dy=10.0, dz=1.0, nnc_cell_indices=np.array([[0, 23]])
        )
        with pytest.raises(ValidationError):
            make_cartesian_grid(**kwargs)
        with pytest.raises(ValidationError):
            make_cartesian_grid(**kwargs, nnc_transmissibilities=np.array([np.nan]))
        with pytest.raises(ValidationError):
            make_cartesian_grid(**kwargs, nnc_transmissibilities=np.array([-1.0]))

    def test_export_round_trip_with_inactive_cells(self, tmp_path: Path) -> None:
        actnum = [1] * N
        actnum[4] = actnum[20] = 0
        dz = [1 + 0.1 * k + 0.05 * i for k in range(NZ) for j in range(NY) for i in range(NX)]
        grid = load_grdecl(
            write_deck(tmp_path, cartesian_deck(dz=dz, actnum=actnum)),
            unit_system=UnitSystem.FIELD,
        )
        path = tmp_path / "out.grdecl"
        path.write_text(build_grdecl_text(grid))
        reloaded = load_grdecl(path, unit_system=UnitSystem.FIELD)
        assert np.array_equal(reloaded.cell_statuses, grid.cell_statuses)
        assert np.allclose(reloaded.cell_volumes, grid.cell_volumes)


def faulted_corner_point_grid(
    name: str = "F1", multiplier: Number = 0.5, x_scale: Number = 1.0
) -> Grid:
    """A 2 x 1 x 1 corner-point grid from a deck, with one fault named `name`."""
    coord = []
    for j in range(2):
        for i in range(3):
            coord += [i * x_scale, float(j), 0.0, i * x_scale, float(j), 1.0]
    zcorn = [0.0] * 8 + [1.0] * 8
    text = (
        "FIELD\nSPECGRID\n 2 1 1 1 F /\n"
        + keyword("COORD", [repr(value) for value in coord])
        + keyword("ZCORN", zcorn)
        + "FAULTS\n 'F1' 1 1 1 1 1 1 X /\n/\n"
        + "MULTFLT\n 'F1' 0.5 /\n/\n"
    )
    grid = load_grdecl(text)
    return attrs.evolve(
        grid,
        fault_face_indices={name: grid.fault_face_indices["F1"]},
        fault_transmissibility_multipliers={name: multiplier},
    )


class TestDumpFaultNames:
    """A fault name is written as one quoted string, or refused."""

    @pytest.mark.parametrize(
        "name",
        [
            "X' 1 1 1 1 1 1 X /\n/\nINCLUDE\n'/etc/hostname' /\n--",
            'A"B',
            "A\nB",
            "A\x00B",
            "A/B",
            "",
            " ",
            "A'B",
            "x" * 133,
        ],
    )
    def test_a_name_that_cannot_be_quoted_is_refused_before_any_text_is_written(
        self, name: str, tmp_path: Path
    ) -> None:
        grid = faulted_corner_point_grid(name=name)
        destination = tmp_path / "out.grdecl"
        with pytest.raises(GridExportError):
            dump_grdecl(grid, destination)
        assert not destination.exists()

    def test_an_ordinary_name_is_written_and_read_back(self) -> None:
        loaded = load_grdecl(
            dump_grdecl(faulted_corner_point_grid(name="FAULT-1 north")),
            unit_system=UnitSystem.FIELD,
        )
        assert "FAULT-1 north" in loaded.fault_transmissibility_multipliers


class TestDumpGrdecl:
    """A failed write leaves what was in the file."""

    def test_a_name_the_encoding_cannot_hold_leaves_the_old_file_whole(
        self, tmp_path: Path
    ) -> None:
        destination = tmp_path / "out.grdecl"
        destination.write_bytes(b"old content")
        with pytest.raises(GridExportError, match="encoded"):
            dump_grdecl(faulted_corner_point_grid(name="Fl\u00e4che"), destination)
        assert destination.read_bytes() == b"old content"
        assert [path.name for path in tmp_path.iterdir()] == ["out.grdecl"]

    def test_a_grid_is_written_to_a_file_that_reads_back(self, tmp_path: Path) -> None:
        destination = tmp_path / "out.grdecl"
        assert dump_grdecl(faulted_corner_point_grid(), destination) is None
        assert load_grdecl(destination, unit_system=UnitSystem.FIELD).n_cells == 2

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_a_number_that_is_not_finite_is_refused(self, value: float) -> None:
        with pytest.raises(GridExportError, match="finite"):
            format_number(value)


class TestGrdeclRoundTrip:
    """Numbers are written with all their digits."""

    @pytest.mark.parametrize("multiplier", [1e-7, 0.123456789012345, 1e-300, 3.0])
    def test_a_fault_multiplier_comes_back_equal(self, multiplier: Number) -> None:
        loaded = load_grdecl(
            dump_grdecl(faulted_corner_point_grid(multiplier=multiplier)),
            unit_system=UnitSystem.FIELD,
        )
        assert loaded.fault_transmissibility_multipliers["F1"] == multiplier

    def test_a_large_coordinate_comes_back_equal(self) -> None:
        grid = faulted_corner_point_grid(x_scale=123456789.123456789)
        loaded = load_grdecl(dump_grdecl(grid), unit_system=UnitSystem.FIELD)
        np.testing.assert_array_equal(loaded.vertex_coordinates, grid.vertex_coordinates)


class TestLoadGrdeclLimits:
    """A file from someone else is read within the limits it is given."""

    def test_an_include_outside_the_root_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "root").mkdir()
        (tmp_path / "outside").mkdir()
        (tmp_path / "outside" / "geometry.inc").write_text(cartesian_deck_text())
        main = tmp_path / "root" / "main.grdecl"
        main.write_text("FIELD\nINCLUDE\n '../outside/geometry.inc' /\n")
        with pytest.raises(GridImportError, match="outside"):
            load_grdecl(main, include_root=tmp_path / "root")

    def test_an_include_inside_the_root_is_followed(self, tmp_path: Path) -> None:
        (tmp_path / "geometry.inc").write_text(cartesian_deck_text())
        main = tmp_path / "main.grdecl"
        main.write_text("FIELD\nINCLUDE\n 'geometry.inc' /\n")
        assert load_grdecl(main, include_root=tmp_path).n_cells == N

    def test_a_grid_over_the_cell_limit_is_refused(self) -> None:
        with pytest.raises(GridImportError, match="cells"):
            load_grdecl(cartesian_deck_text(), maximum_grid_cells=N - 1)

    def test_a_grid_at_the_cell_limit_is_read(self) -> None:
        grid = load_grdecl(
            cartesian_deck_text(), unit_system=UnitSystem.FIELD, maximum_grid_cells=N
        )
        assert grid.n_cells == N


class TestAddCornerDepths:
    """`ADDZCORN` moves the corners of a box of cells, and a flag decides what a neighbour does."""

    def load_depths(self, records: str) -> np.ndarray:
        text = "FIELD\nSPECGRID\n 3 2 1 1 F /\nGRIDUNIT\n 'FEET' /\n"
        text += keyword("DX", [100] * 6) + keyword("DY", [100] * 6)
        text += keyword("DZ", [10] * 6) + keyword("TOPS", [1000] * 6)
        text += f"ADDZCORN\n{records}\n/\n"
        grid = load_grdecl(text, unit_system=UnitSystem.FIELD)
        assert grid.cell_center_depths is not None
        return np.asarray(grid.cell_center_depths).reshape(2, 3)

    def test_only_the_cells_of_the_box_move_without_a_flag(self) -> None:
        depths = self.load_depths(" 20 2 2 1 1 1 1 /")
        assert depths.tolist() == [[1005.0, 1025.0, 1005.0], [1005.0, 1005.0, 1005.0]]

    def test_a_flag_next_to_the_box_moves_the_shared_side_of_that_neighbour(self) -> None:
        depths = self.load_depths(" 20 2 2 1 1 1 1 1 3 1 1 /")
        assert depths.tolist() == [[1015.0, 1025.0, 1015.0], [1005.0, 1005.0, 1005.0]]

    def test_records_are_added_in_order_and_a_whole_grid_record_moves_every_corner(self) -> None:
        depths = self.load_depths(" 5 /\n -2 1 1 /")
        assert depths.tolist() == [[1008.0, 1010.0, 1010.0], [1008.0, 1010.0, 1010.0]]

    def test_a_flag_that_is_not_next_to_the_box_is_refused(self) -> None:
        with pytest.raises(GridImportError, match="continuity flag"):
            self.load_depths(" 20 2 2 1 1 1 1 3 3 1 1 /")


def build_faulted_pinched_text(*, extra: str = "") -> str:
    """
    A `3 x 1 x 3` corner-point deck: the middle column is 10 ft lower than the others, the middle
    layer of the third column has no thickness, and `NNC` joins the first cell to the last.

    :param extra: Keywords to put in `RUNSPEC`.
    :returns: The deck text.
    """
    offsets = (0, 10, 0)
    thicknesses = ((10, 10, 10), (10, 10, 10), (10, 0, 10))
    depths = []
    for layer in range(3):
        for face in (0, 1):
            for _ in range(2):
                for column in range(3):
                    depth = 8000 + offsets[column] + sum(thicknesses[column][: layer + face])
                    depths += [depth, depth]
    pillars = [
        value
        for j in range(2)
        for i in range(4)
        for value in (i * 100, j * 100, 7000, i * 100, j * 100, 9000)
    ]
    return (
        f"RUNSPEC\nDIMENS\n 3 1 3 /\nFIELD\n{extra}GRID\nPINCH\n /\n"
        f"COORD\n {' '.join(map(str, pillars))} /\nZCORN\n {' '.join(map(str, depths))} /\n"
        "NNC\n 1 1 1 3 1 3 0.5 /\n 1 1 1 1 1 2 0.25 /\n/\n"
    )


class TestNoNonNeighborConnections:
    """`NONNC` leaves only the connections between cells that are next to each other."""

    @pytest.mark.parametrize(
        ("extra", "faces", "nnc"),
        [
            (
                "",
                [(1, 4), (2, 4), (2, 5), (2, 9), (3, 9), (4, 7), (5, 7), (5, 8)],
                [[1, 9], [1, 4]],
            ),
            ("NONNC\n", [(1, 4), (2, 5), (4, 7), (5, 8)], [[1, 4]]),
        ],
        ids=["every-connection", "neighbors-only"],
    )
    def test_the_connections_of_other_cells_are_left_out(
        self, extra: str, faces: list[tuple[int, int]], nnc: list[list[int]]
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid = Grid.from_deck(
                DeckFile(build_faulted_pinched_text(extra=extra), encoding="utf-8")
            )
        pairs = np.sort(grid.face_cell_indices[grid.interior_face_indices], axis=1) + 1
        assert sorted(map(tuple, pairs.tolist())) == faces
        assert grid.nnc_cell_indices is not None
        assert (grid.nnc_cell_indices + 1).tolist() == nnc
        assert grid.nnc_transmissibilities is not None
        assert len(grid.nnc_transmissibilities) == len(nnc)
