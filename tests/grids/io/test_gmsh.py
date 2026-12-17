"""Tests for `bores.grids.io.gmsh`."""

import attrs
import numpy as np
import pytest

from bores.errors import GridImportError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.io.gmsh import load_msh
from bores.types import UnitSystem

TETRA10_MESH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
10
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 .5 0 0
6 .5 .5 0
7 0 .5 0
8 0 0 .5
9 .5 0 .5
10 0 .5 .5
$EndNodes
$Elements
2
1 11 0 1 2 3 4 5 6 7 8 9 10
2 2 0 1 2 3
$EndElements
"""


class TestLoadMsh:
    """Reading Gmsh `.msh` text."""

    def test_gmsh_reads_raw_text_and_reduces_higher_order_elements(self) -> None:
        grid = load_msh(TETRA10_MESH)
        assert grid.n_cells == 1
        assert grid.cell_volumes[0] == pytest.approx(1 / 6)

    def test_gmsh_unit_system_declares_the_mesh_units_and_does_not_rescale(self) -> None:
        grid = load_msh(TETRA10_MESH, unit_system=UnitSystem.METRIC)
        assert grid.unit_system == UnitSystem.METRIC
        assert grid.cell_volumes[0] == pytest.approx(1 / 6)

    def test_gmsh_malformed_numbers_raise_grid_import_error(self) -> None:
        with pytest.raises(GridImportError):
            load_msh(TETRA10_MESH.replace("1 0 0 0", "1 0 abc 0"))

    @pytest.mark.parametrize("file_format", ["vtk", "vtu"])
    def test_meshio_bytes_round_trip_and_inactive_cells(self, file_format: str) -> None:
        pytest.importorskip("meshio")
        from bores.grids.io import meshio as mesh_io

        grid = make_cartesian_grid(nx=3, ny=2, nz=2, dx=10.0, dy=10.0, dz=5.0)
        statuses = np.ones(12, dtype=np.int8)
        statuses[4] = 0
        grid = attrs.evolve(grid, cell_statuses=statuses)
        payload = mesh_io.dump_mesh(grid, file_format=file_format)
        loaded = mesh_io.load_mesh(payload, file_format=file_format)
        assert loaded.n_cells == 11
        assert loaded.cell_volumes.sum() == pytest.approx(11 * 500.0)
