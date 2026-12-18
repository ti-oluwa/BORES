"""Tests for `bores.reservoir.transmissibility`."""

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.rock import Permeability, Rock
from bores.reservoir.transmissibility import (
    ConnectionTransmissibilities,
    compute_connection_transmissibilities,
    compute_half_transmissibility,
)
from bores.types import FloatArray, Number, NumberArray, OneDimension, UnitSystem
from bores.units import get_conversion_factors

DX, DY, DZ = 10.0, 20.0, 5.0
SHAPE = (3, 2, 2)
N_CELLS = int(np.prod(SHAPE))


def make_rock(
    kx: FloatArray[OneDimension] | Number,
    ky: FloatArray[OneDimension] | Number | None = None,
    kz: FloatArray[OneDimension] | Number | None = None,
    ntg: FloatArray[OneDimension] | Number = 1.0,
) -> Rock:
    def full(value: FloatArray[OneDimension] | Number) -> FloatArray[OneDimension]:
        return np.broadcast_to(np.asarray(value, dtype=float), (N_CELLS,)).copy()  # type: ignore[return-value]

    kx_array = full(kx)
    ones = np.ones(N_CELLS)
    return Rock(
        porosity=ones * 0.2,  # type: ignore[arg-type]
        absolute_permeability=Permeability(
            x=kx_array,
            y=full(ky if ky is not None else kx),
            z=full(kz if kz is not None else kx),
        ),
        net_to_gross=full(ntg),
        connate_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        irreducible_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_water=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_gas=ones * 0.1,  # type: ignore[arg-type]
        residual_gas_saturation=ones * 0.05,  # type: ignore[arg-type]
    )


def make_grid(**kwargs: object) -> Grid:
    nx, ny, nz = SHAPE
    return make_cartesian_grid(nx=nx, ny=ny, nz=nz, dx=DX, dy=DY, dz=DZ, **kwargs)  # type: ignore[arg-type]


def cell(i: int, j: int, k: int) -> int:
    """Natural (x fastest) cell index."""
    nx, ny, _ = SHAPE
    return i + nx * (j + ny * k)


def interior_face(grid: Grid, first: int, second: int) -> int:
    """Position, in the interior transmissibilities, of the face between two cells."""
    for position, face in enumerate(grid.interior_face_indices):
        if {int(grid.face_cell_indices[face, 0]), int(grid.face_cell_indices[face, 1])} == {
            first,
            second,
        }:
            return position
    raise AssertionError(f"no face between cells {first} and {second}")


class TestHalfTransmissibility:
    """A cell's half-transmissibility toward one face."""

    def test_a_face_perpendicular_to_an_axis_gives_permeability_times_area_over_distance(
        self,
    ) -> None:
        result = compute_half_transmissibility(
            kx=50.0, ky=1.0, kz=1.0, normal_x=1.0, normal_y=0.0, normal_z=0.0,
            area=100.0, offset_x=5.0, offset_y=0.0, offset_z=0.0,
        )  # fmt: skip
        assert result == pytest.approx(50.0 * 100.0 / 5.0)

    def test_the_sign_of_the_offset_does_not_matter(self) -> None:
        arguments = dict(
            kx=50.0, ky=7.0, kz=3.0, normal_x=0.0, normal_y=1.0, normal_z=0.0, area=40.0
        )
        forward = compute_half_transmissibility(
            **arguments, offset_x=0.0, offset_y=4.0, offset_z=0.0
        )
        backward = compute_half_transmissibility(
            **arguments, offset_x=0.0, offset_y=-4.0, offset_z=0.0
        )
        assert forward == pytest.approx(backward)
        assert forward == pytest.approx(7.0 * 40.0 / 4.0)

    def test_a_centroid_on_its_face_gives_zero(self) -> None:
        assert (
            compute_half_transmissibility(
                kx=1.0,
                ky=1.0,
                kz=1.0,
                normal_x=1.0,
                normal_y=0.0,
                normal_z=0.0,
                area=1.0,
                offset_x=0.0,
                offset_y=0.0,
                offset_z=0.0,
            )
            == 0.0
        )


class TestInteriorTransmissibility:
    """The two half-transmissibilities of a face combine harmonically."""

    def test_a_uniform_rock_gives_permeability_times_area_over_cell_size(self) -> None:
        grid = make_grid()
        result = compute_connection_transmissibilities(grid, make_rock(100.0))
        for first, second, area, size in [
            (cell(0, 0, 0), cell(1, 0, 0), DY * DZ, DX),
            (cell(0, 0, 0), cell(0, 1, 0), DX * DZ, DY),
            (cell(0, 0, 0), cell(0, 0, 1), DX * DY, DZ),
        ]:
            assert result.interior[interior_face(grid, first, second)] == pytest.approx(
                100.0 * area / size
            )

    def test_two_permeabilities_combine_as_a_harmonic_mean(self) -> None:
        grid = make_grid()
        kx = np.full(N_CELLS, 100.0)
        kx[cell(1, 0, 0)] = 400.0
        result = compute_connection_transmissibilities(grid, make_rock(kx))
        harmonic = 2.0 * 100.0 * 400.0 / (100.0 + 400.0)
        assert result.interior[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))] == pytest.approx(
            harmonic * DY * DZ / DX
        )

    def test_each_direction_uses_its_own_permeability(self) -> None:
        grid = make_grid()
        result = compute_connection_transmissibilities(grid, make_rock(kx=100.0, ky=10.0, kz=1.0))
        base = cell(0, 0, 0)
        assert result.interior[interior_face(grid, base, cell(1, 0, 0))] == pytest.approx(
            100.0 * DY * DZ / DX
        )
        assert result.interior[interior_face(grid, base, cell(0, 1, 0))] == pytest.approx(
            10.0 * DX * DZ / DY
        )
        assert result.interior[interior_face(grid, base, cell(0, 0, 1))] == pytest.approx(
            1.0 * DX * DY / DZ
        )

    def test_net_to_gross_scales_horizontal_flow_only(self) -> None:
        grid = make_grid()
        result = compute_connection_transmissibilities(grid, make_rock(100.0, ntg=0.4))
        base = cell(0, 0, 0)
        assert result.interior[interior_face(grid, base, cell(1, 0, 0))] == pytest.approx(
            0.4 * 100.0 * DY * DZ / DX
        )
        assert result.interior[interior_face(grid, base, cell(0, 1, 0))] == pytest.approx(
            0.4 * 100.0 * DX * DZ / DY
        )
        assert result.interior[interior_face(grid, base, cell(0, 0, 1))] == pytest.approx(
            100.0 * DX * DY / DZ
        )

    def test_a_net_to_gross_override_replaces_the_rocks(self) -> None:
        grid = make_grid()
        result = compute_connection_transmissibilities(
            grid, make_rock(100.0, ntg=0.4), net_to_gross=np.full(N_CELLS, 0.5)
        )
        assert result.interior[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))] == pytest.approx(
            0.5 * 100.0 * DY * DZ / DX
        )

    def test_a_cell_with_no_permeability_blocks_its_faces(self) -> None:
        grid = make_grid()
        kx = np.full(N_CELLS, 100.0)
        kx[cell(1, 0, 0)] = 0.0
        result = compute_connection_transmissibilities(grid, make_rock(kx))
        assert result.interior[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))] == 0.0

    def test_an_array_of_the_wrong_length_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="NTG"):
            compute_connection_transmissibilities(
                make_grid(), make_rock(100.0), net_to_gross=np.ones(N_CELLS + 1)
            )


class TestBoundaryTransmissibility:
    """A boundary face keeps the half-transmissibility of the cell it belongs to."""

    def test_it_uses_the_adjacent_cells_permeability(self) -> None:
        grid = make_grid()
        kx = np.arange(1, N_CELLS + 1, dtype=float) * 10
        result = compute_connection_transmissibilities(grid, make_rock(kx))
        for position, face in enumerate(grid.boundary_face_indices):
            owner = grid.face_cell_indices[face, 0]
            distance = abs(
                np.dot(
                    grid.face_centroids[face] - grid.cell_centroids[owner],  # type: ignore[index]
                    grid.face_unit_normals[face],
                )
            )
            expected = kx[owner] * grid.face_areas[face] / distance
            assert result.boundary[position] == pytest.approx(expected)

    def test_it_is_twice_the_interior_value_for_a_uniform_rock(self) -> None:
        grid = make_grid()
        result = compute_connection_transmissibilities(grid, make_rock(100.0))
        interior = result.interior[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))]
        x_boundary = [
            result.boundary[position]
            for position, face in enumerate(grid.boundary_face_indices)
            if abs(grid.face_unit_normals[face, 0]) > 0.9
        ]
        assert x_boundary
        assert x_boundary == pytest.approx([2.0 * interior] * len(x_boundary))


class TestDirectionalMultipliers:
    """`MULTX` and `MULTX-` (and Y, Z) scale the face on their own side of a cell."""

    def multiplied(
        self, **multipliers: FloatArray[OneDimension]
    ) -> tuple[Grid, NumberArray[OneDimension]]:
        grid = make_grid(**multipliers)
        return grid, compute_connection_transmissibilities(grid, make_rock(100.0)).interior

    def test_the_positive_multiplier_scales_the_face_on_the_positive_side_of_the_cell(
        self,
    ) -> None:
        mult = np.ones(N_CELLS)
        mult[cell(0, 0, 0)] = 0.5
        grid, result = self.multiplied(positive_x_transmissibility_multipliers=mult)
        base = 100.0 * DY * DZ / DX
        assert result[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))] == pytest.approx(
            0.5 * base
        )
        # the face on its other side is untouched
        assert result[interior_face(grid, cell(1, 0, 0), cell(2, 0, 0))] == pytest.approx(base)

    def test_the_negative_multiplier_scales_the_face_on_the_negative_side_of_the_cell(
        self,
    ) -> None:
        mult = np.ones(N_CELLS)
        mult[cell(1, 0, 0)] = 0.25
        grid, result = self.multiplied(negative_x_transmissibility_multipliers=mult)
        base = 100.0 * DY * DZ / DX
        assert result[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))] == pytest.approx(
            0.25 * base
        )
        assert result[interior_face(grid, cell(1, 0, 0), cell(2, 0, 0))] == pytest.approx(base)

    def test_the_two_sides_of_one_face_multiply(self) -> None:
        positive, negative = np.ones(N_CELLS), np.ones(N_CELLS)
        positive[cell(0, 0, 0)] = 0.5
        negative[cell(1, 0, 0)] = 0.2
        grid, result = self.multiplied(
            positive_x_transmissibility_multipliers=positive,
            negative_x_transmissibility_multipliers=negative,
        )
        assert result[interior_face(grid, cell(0, 0, 0), cell(1, 0, 0))] == pytest.approx(
            0.1 * 100.0 * DY * DZ / DX
        )

    @pytest.mark.parametrize(
        ("name", "neighbour", "area", "size"),
        [
            ("y", cell(0, 1, 0), DX * DZ, DY),
            ("z", cell(0, 0, 1), DX * DY, DZ),
        ],
    )
    def test_y_and_z_multipliers_follow_the_same_rule(
        self, name: str, neighbour: int, area: Number, size: Number
    ) -> None:
        positive = np.ones(N_CELLS)
        positive[cell(0, 0, 0)] = 0.5
        grid, result = self.multiplied(**{
            f"positive_{name}_transmissibility_multipliers": positive
        })
        assert result[interior_face(grid, cell(0, 0, 0), neighbour)] == pytest.approx(
            0.5 * 100.0 * area / size
        )

    def test_a_boundary_face_takes_the_multiplier_of_its_own_side(self) -> None:
        negative = np.ones(N_CELLS)
        negative[cell(0, 0, 0)] = 0.5
        grid = make_grid(negative_x_transmissibility_multipliers=negative)
        base = compute_connection_transmissibilities(make_grid(), make_rock(100.0)).boundary
        scaled = compute_connection_transmissibilities(grid, make_rock(100.0)).boundary
        ratio = scaled / base
        changed = [
            (int(grid.face_cell_indices[face, 0]), float(grid.face_unit_normals[face, 0]))
            for position, face in enumerate(grid.boundary_face_indices)
            if ratio[position] != pytest.approx(1.0)
        ]
        assert changed == [(cell(0, 0, 0), -1.0)]
        assert ratio[ratio != 1.0] == pytest.approx([0.5])


class TestFaultMultipliers:
    """`MULTFLT` scales the faces of a fault."""

    def test_the_faces_of_the_fault_are_scaled_and_the_others_are_not(self) -> None:
        from bores.reservoir.faults import Fault, apply_faults

        grid = make_grid()
        fault = Fault(
            name="F1", i1=1, i2=1, j1=1, j2=2, k1=1, k2=2, face_direction="X",
            transmissibility_multiplier=0.1,
        )  # fmt: skip
        faulted = apply_faults(grid, fault)
        plain = compute_connection_transmissibilities(grid, make_rock(100.0)).interior
        scaled = compute_connection_transmissibilities(faulted, make_rock(100.0)).interior
        ratio = scaled / plain
        assert np.isclose(ratio, 0.1).sum() == 4
        assert np.all(np.isclose(ratio, 0.1) | np.isclose(ratio, 1.0))


class TestNonNeighbourConnections:
    """A non-neighbour connection is returned as given."""

    def test_its_transmissibility_is_passed_through_unscaled(self) -> None:
        grid = make_grid(
            nnc_cell_indices=np.array([[cell(0, 0, 0), cell(2, 1, 1)]]),
            nnc_transmissibilities=np.array([7.5]),
        )
        result = compute_connection_transmissibilities(grid, make_rock(100.0))
        assert result.nnc is not None
        assert result.nnc == pytest.approx([7.5])

    def test_a_grid_without_them_has_none(self) -> None:
        assert compute_connection_transmissibilities(make_grid(), make_rock(100.0)).nnc is None


class TestUnitSystem:
    """The result is in the unit system asked for."""

    @pytest.mark.parametrize("target", [UnitSystem.METRIC, UnitSystem.SI])
    def test_computing_in_another_unit_system_equals_converting(self, target: UnitSystem) -> None:
        grid = make_grid(
            nnc_cell_indices=np.array([[cell(0, 0, 0), cell(2, 1, 1)]]),
            nnc_transmissibilities=np.array([7.5]),
        )
        rock = make_rock(100.0)
        field = compute_connection_transmissibilities(grid, rock)
        direct = compute_connection_transmissibilities(grid, rock, unit_system=target)
        converted = field.convert(target)
        assert direct.unit_system is target
        assert direct.interior == pytest.approx(converted.interior, rel=1e-6)
        assert direct.boundary == pytest.approx(converted.boundary, rel=1e-6)
        assert direct.nnc == pytest.approx(converted.nnc, rel=1e-6)

    def test_the_conversion_factor_is_permeability_times_area_over_length(self) -> None:
        field = compute_connection_transmissibilities(make_grid(), make_rock(100.0))
        factors = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)
        converted = field.convert(UnitSystem.METRIC)
        expected = factors["permeability"] * factors["area"] / factors["length"]
        assert converted.interior == pytest.approx(field.interior * expected)

    def test_converting_to_its_own_unit_system_changes_nothing(self) -> None:
        field = compute_connection_transmissibilities(make_grid(), make_rock(100.0))
        assert isinstance(field, ConnectionTransmissibilities)
        assert field.convert(UnitSystem.FIELD) is field
