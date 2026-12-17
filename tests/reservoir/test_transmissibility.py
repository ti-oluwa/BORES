"""Tests for `bores.reservoir.transmissibility`."""

import numpy as np
import pytest

from bores.grids.factories.cartesian import make_cartesian_grid


class TestBoundaryTransmissibility:
    """Boundary transmissibility uses the adjacent cell's permeability."""

    def test_boundary_transmissibility_uses_the_adjacent_cell_permeability(self) -> None:
        import bores.reservoir.rock as rock_module
        from bores.reservoir.transmissibility import compute_connection_transmissibilities

        nx, ny, nz = 4, 3, 2
        n = nx * ny * nz
        grid = make_cartesian_grid(nx=nx, ny=ny, nz=nz, dx=10.0, dy=10.0, dz=5.0)
        kx = np.arange(1, n + 1, dtype=float) * 10
        permeability_type = next(
            getattr(rock_module, name) for name in dir(rock_module) if "Permeab" in name
        )
        ones = np.ones(n)
        rock = rock_module.Rock(
            porosity=ones * 0.2,
            absolute_permeability=permeability_type(x=kx, y=kx, z=kx),
            net_to_gross=ones,
            connate_water_saturation=ones * 0.2,
            irreducible_water_saturation=ones * 0.2,
            residual_oil_saturation_water=ones * 0.2,
            residual_oil_saturation_gas=ones * 0.1,
            residual_gas_saturation=ones * 0.05,
        )
        transmissibilities = compute_connection_transmissibilities(grid, rock)
        assert transmissibilities.nnc is None
        for position, face in enumerate(grid.boundary_face_indices):
            cell = grid.face_cell_indices[face, 0]
            distance = abs(
                np.dot(
                    grid.face_centroids[face] - grid.cell_centroids[cell],
                    grid.face_unit_normals[face],
                )
            )
            expected = kx[cell] * grid.face_areas[face] / distance
            assert transmissibilities.boundary[position] == pytest.approx(expected)
