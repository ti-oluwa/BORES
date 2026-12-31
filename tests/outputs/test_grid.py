"""Tests for `bores.outputs.grid`."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import GridExportError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.outputs.grid import build_grid_records, get_cell_sizes
from bores.simulation.case.base import SimulationCase
from bores.types import UnitSystem
from tests.factories import DATA_DIR, SPE1_DECK


class TestCellSizes:
    def test_the_sizes_and_depths_of_boxes_are_their_own(self) -> None:
        grid = make_cartesian_grid(
            nx=3, ny=2, nz=2, dx=100.0, dy=50.0, dz=20.0, unit_system=UnitSystem.FIELD
        )
        sizes_x, sizes_y, sizes_z, depths = get_cell_sizes(grid)
        assert sizes_x == pytest.approx(100.0)
        assert sizes_y == pytest.approx(50.0)
        assert sizes_z == pytest.approx(20.0)
        assert depths[0] == pytest.approx(grid.cell_center_depths[0])
        assert depths[-1] == pytest.approx(grid.cell_center_depths[-1])


class TestGridRecords:
    def test_a_grid_of_boxes_is_written_with_its_active_cells(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=2, nz=2, dx=1.0, dy=1.0, dz=1.0)
        records = {
            record.name: record
            for record in build_grid_records(
                grid=grid,
                active_cells=np.arange(12, dtype=np.int64),
                first_cells=np.zeros(0, dtype=np.int64),
                second_cells=np.zeros(0, dtype=np.int64),
            )
        }
        assert list(np.asarray(records["GRIDHEAD"].values)[1:4]) == [3, 2, 2]
        assert len(records["COORD"].values) == 4 * 3 * 6  # type: ignore[arg-type]
        assert "NNC1" not in records

    def test_pairs_that_are_not_neighbours_are_written_as_one_based_cells(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=2, nz=2, dx=1.0, dy=1.0, dz=1.0)
        records = {
            record.name: record
            for record in build_grid_records(
                grid=grid,
                active_cells=np.arange(12, dtype=np.int64),
                first_cells=np.array([0], dtype=np.int64),
                second_cells=np.array([5], dtype=np.int64),
            )
        }
        assert list(np.asarray(records["NNC1"].values)) == [1]
        assert list(np.asarray(records["NNC2"].values)) == [6]

    def test_a_grid_without_structured_dimensions_is_refused(self) -> None:
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=1.0, dy=1.0, dz=1.0)
        import attrs

        with pytest.raises(GridExportError):
            build_grid_records(
                grid=attrs.evolve(grid, dimensions=None),
                active_cells=np.arange(2, dtype=np.int64),
                first_cells=np.zeros(0, dtype=np.int64),
                second_cells=np.zeros(0, dtype=np.int64),
            )


class TestAgainstTheReferenceFile:
    @pytest.mark.parametrize("name", ["COORD", "ZCORN", "ACTNUM"])
    def test_the_geometry_of_spe1_is_the_reference_geometry(self, name: str) -> None:
        resfo = pytest.importorskip("resfo")
        path = DATA_DIR / "spe1" / "SPE1CASE1.EGRID"
        if not path.exists():
            pytest.skip(f"{path.name} is not in this checkout")

        reference = {key.strip(): np.asarray(values) for key, values in resfo.read(path)}
        case = SimulationCase.from_deck(DeckFile(SPE1_DECK, encoding="latin-1"), temperature=200.0)
        records = {
            record.name: record
            for record in build_grid_records(
                grid=case.model.reservoir.grid,
                active_cells=np.arange(300, dtype=np.int64),
                first_cells=np.zeros(0, dtype=np.int64),
                second_cells=np.zeros(0, dtype=np.int64),
            )
        }
        np.testing.assert_allclose(
            np.asarray(records[name].values, dtype=np.float64),
            reference[name].astype(np.float64),
            rtol=1e-6,
        )
