"""Tests for `bores.grids.io.gmsh`."""

import os
import time
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.errors import GridImportError, UnsafeDataError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.io import gmsh
from bores.grids.io.gmsh import extract_section, load_msh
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


class TestExtractSection:
    """Sections are found by their markers, in time that grows with the size of the file."""

    def test_a_present_section_is_returned_without_its_surrounding_space(self) -> None:
        assert extract_section("$Nodes\n 3\n 1 2\n$EndNodes\n", "Nodes") == "3\n 1 2"

    def test_an_absent_section_is_none(self) -> None:
        assert extract_section("$Elements\n1\n$EndElements\n", "Nodes") is None

    def test_a_section_of_a_longer_name_is_not_taken_for_it(self) -> None:
        text = "$NodeData\n1\n$EndNodeData\n$Node\n7\n$EndNode\n"
        assert extract_section(text, "Node") == "7"

    def test_a_section_that_is_not_ended_is_refused(self) -> None:
        with pytest.raises(GridImportError, match="Nodes"):
            extract_section("$Nodes\n3\n1 0 0 0\n", "Nodes")

    def test_a_long_run_of_space_after_an_unended_section_returns_quickly(self) -> None:
        text = "$Nodes" + " " * 1_000_000
        start = time.perf_counter()
        with pytest.raises(GridImportError, match="not ended"):
            extract_section(text, "Nodes")
        assert time.perf_counter() - start < 2.0


class TestResolveSource:
    """Mesh files are read as regular files of a limited size, and bad input is a `GridImportError`."""

    def test_a_file_is_read_by_path(self, tmp_path: Path) -> None:
        path = tmp_path / "mesh.msh"
        path.write_text(TETRA10_MESH)
        assert load_msh(path).n_cells == 1

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_pipe_is_refused_and_not_waited_for(self, tmp_path: Path) -> None:
        path = tmp_path / "mesh.msh"
        os.mkfifo(path)
        with pytest.raises(UnsafeDataError, match="not a regular file"):
            load_msh(path)

    def test_a_file_over_the_limit_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "mesh.msh"
        path.write_text(TETRA10_MESH)
        monkeypatch.setattr(gmsh, "MAXIMUM_MESH_BYTES", 20)
        with pytest.raises(UnsafeDataError, match="limit"):
            load_msh(path)

    def test_a_missing_file_raises_grid_import_error(self, tmp_path: Path) -> None:
        with pytest.raises(GridImportError, match="Cannot read"):
            load_msh(tmp_path / "missing.msh")

    def test_bytes_that_are_not_valid_in_the_encoding_raise_grid_import_error(self) -> None:
        with pytest.raises(GridImportError, match="decode"):
            load_msh(b"$MeshFormat\n\xff\xfe\n$EndMeshFormat\n", encoding="ascii")

    def test_a_source_that_is_not_a_mesh_is_echoed_in_part_only(self) -> None:
        with pytest.raises(GridImportError) as error:
            load_msh("x" * 5000)
        assert len(str(error.value)) < 200

    def test_an_empty_mesh_format_raises_grid_import_error(self) -> None:
        with pytest.raises(GridImportError, match="version"):
            load_msh("$MeshFormat\n$EndMeshFormat\n$Nodes\n0\n$EndNodes\n")
