"""Tests for `bores.reservoir.transmissibility.connections`."""

import numpy as np
import pytest

from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.corner_point import make_corner_point_grid
from bores.reservoir.rock import Permeability, Rock
from bores.reservoir.transmissibility.connections import (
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
    n_cells: int = N_CELLS,
) -> Rock:
    def full(value: FloatArray[OneDimension] | Number) -> FloatArray[OneDimension]:
        return np.broadcast_to(np.asarray(value, dtype=float), (n_cells,)).copy()  # type: ignore[return-value]

    kx_array = full(kx)
    ones = np.ones(n_cells)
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


def make_staggered_grid(
    *,
    shift: float,
    nz: int = 3,
    dx: float = 20.0,
    dy: float = 50.0,
    dz: float = 10.0,
    gap: float = 0.0,
    **kwargs: object,
) -> Grid:
    """Two columns of `nz` layers; the second column is `shift` lower than the first."""
    coord = np.zeros((2, 3, 6))
    for j in range(2):
        for i in range(3):
            coord[j, i] = [i * dx, j * dy, -100, i * dx, j * dy, 500]
    zcorn = np.zeros((2 * nz, 2, 4))
    for k in range(nz):
        for column in range(2):
            top = k * (dz + gap) + column * shift
            zcorn[2 * k, :, 2 * column : 2 * column + 2] = top
            zcorn[2 * k + 1, :, 2 * column : 2 * column + 2] = top + dz
    return make_corner_point_grid(
        coord=coord,
        zcorn=zcorn,
        metadata={"dimensions": (2, 1, nz)},
        **kwargs,  # type: ignore[arg-type]
    )


def sideways_connections(grid: Grid, interior: FloatArray[OneDimension]) -> list[float]:
    """The values of the connections between the two columns."""
    values = []
    for position, face in enumerate(grid.interior_face_indices):
        owner, neighbour = (int(index) for index in grid.face_cell_indices[face])
        if owner % 2 != neighbour % 2:
            values.append(float(interior[position]))
    return values


class TestPartlyOverlappingFaces:
    """Each cell's half-transmissibility is measured to its own whole side, not to the overlap."""

    def test_every_sideways_connection_of_half_a_layer_shift_has_the_value_of_aligned_layers(
        self,
    ) -> None:
        grid = make_staggered_grid(shift=5.0)
        result = compute_connection_transmissibilities(grid, make_rock(100.0, n_cells=6))
        values = sideways_connections(grid, result.interior)
        assert len(values) == 5
        assert values == pytest.approx([1250.0] * 5)

    @pytest.mark.parametrize("shift", [2.0, 5.0, 8.0])
    def test_the_connections_of_a_cell_add_up_to_the_flow_across_its_whole_side(
        self, shift: float
    ) -> None:
        grid = make_staggered_grid(shift=shift)
        result = compute_connection_transmissibilities(grid, make_rock(100.0, n_cells=6))
        middle = 2  # second layer of the first column
        total = 0.0
        for position, face in enumerate(grid.interior_face_indices):
            owner, neighbour = (int(index) for index in grid.face_cell_indices[face])
            if middle in (owner, neighbour) and owner % 2 != neighbour % 2:
                total += float(result.interior[position])
        assert total == pytest.approx(100.0 * 50.0 * 10.0 / 20.0)

    def test_two_permeabilities_combine_as_a_harmonic_mean_of_the_halves(self) -> None:
        grid = make_staggered_grid(shift=5.0)
        permeability = np.array([100.0, 400.0] * 3)
        result = compute_connection_transmissibilities(grid, make_rock(permeability, n_cells=6))
        assert sideways_connections(grid, result.interior) == pytest.approx([2000.0] * 5)

    def test_net_to_gross_scales_the_sideways_connections_and_not_the_vertical_ones(self) -> None:
        grid = make_staggered_grid(shift=5.0)
        full = compute_connection_transmissibilities(grid, make_rock(100.0, n_cells=6))
        half = compute_connection_transmissibilities(grid, make_rock(100.0, ntg=0.5, n_cells=6))
        assert sideways_connections(grid, half.interior) == pytest.approx([625.0] * 5)
        vertical = [
            position
            for position, face in enumerate(grid.interior_face_indices)
            if grid.face_cell_indices[face, 0] % 2 == grid.face_cell_indices[face, 1] % 2
        ]
        np.testing.assert_allclose(half.interior[vertical], full.interior[vertical])

    def test_a_left_over_piece_of_a_side_is_measured_to_the_centre_of_that_side(self) -> None:
        grid = make_staggered_grid(shift=5.0)
        result = compute_connection_transmissibilities(grid, make_rock(100.0, n_cells=6))
        pieces = [
            float(value)
            for position, face in enumerate(grid.boundary_face_indices)
            for value in [result.boundary[position]]
            if abs(grid.face_unit_normals[face, 0]) > 0.5 and grid.face_areas[face] < 400.0
        ]
        # 5 high, 50 wide, 10 from the centre of the side: 100 * 250 / 10
        assert pieces == pytest.approx([2500.0, 2500.0])

    def test_a_gap_between_two_layers_is_crossed_from_each_cells_own_side(self) -> None:
        grid = make_staggered_grid(shift=0.0, nz=2, gap=10.0)
        result = compute_connection_transmissibilities(grid, make_rock(100.0, n_cells=4))
        vertical = [
            float(result.interior[position])
            for position, face in enumerate(grid.interior_face_indices)
            if grid.face_cell_indices[face, 0] % 2 == grid.face_cell_indices[face, 1] % 2
        ]
        # 20 x 50 area, 5 from each centre to its own side: half is 100 * 1000 / 5
        assert vertical == pytest.approx([10000.0, 10000.0])


def make_dipping_grid(*, degrees: float) -> Grid:
    """
    Two columns of two layers, 20 wide, 50 deep and 10 thick, tilted by `degrees`: the pillars
    lean over and the layers are perpendicular to them, so each cell is a tilted rectangle.
    """
    angle = np.radians(degrees)
    dx, dy, thickness = 20.0, 50.0, 10.0
    coord = np.zeros((2, 3, 6))
    for j in range(2):
        for i in range(3):
            coord[j, i] = [i * dx, j * dy, 0.0, i * dx + 100.0 * np.tan(angle), j * dy, 100.0]
    zcorn = np.zeros((4, 2, 4))
    for k in range(2):
        for column in range(2):
            for edge, level in ((0, k), (1, k + 1)):
                for side in (0, 1):
                    pillar = column + side
                    height = (30.0 + thickness * level - np.sin(angle) * pillar * dx) * np.cos(
                        angle
                    )
                    zcorn[2 * k + edge, :, 2 * column + side] = height
    return make_corner_point_grid(coord=coord, zcorn=zcorn, metadata={"dimensions": (2, 1, 2)})


class TestTiltedGrids:
    """Permeability acts along the grid's own directions, whatever the tilt."""

    @pytest.mark.parametrize("degrees", [0.0, 5.0, 10.0])
    def test_a_tilted_grid_has_the_connections_of_its_untilted_cells(self, degrees: float) -> None:
        grid = make_dipping_grid(degrees=degrees)
        rock = make_rock(100.0, ky=100.0, kz=1.0, n_cells=4)
        result = compute_connection_transmissibilities(grid, rock)
        cosine = np.cos(np.radians(degrees))
        width = 20.0 * cosine
        for position, face in enumerate(grid.interior_face_indices):
            first, second = (int(index) for index in grid.face_cell_indices[face])
            if first % 2 != second % 2:
                expected = 100.0 * (10.0 * 50.0) / width
            else:
                expected = 1.0 * (width * 50.0) / 10.0
            assert result.interior[position] == pytest.approx(expected, rel=1e-9)


class TestMultipliersOnSidewaysConnections:
    """The direction of a connection follows from the two cells, not from its normal."""

    @staticmethod
    def make_steep_grid(**kwargs: object) -> Grid:
        """Two thin cells between pillars leaning 60 degrees, so that their face points up."""
        coord = np.zeros((2, 3, 6))
        for j in range(2):
            for i in range(3):
                coord[j, i] = [
                    i * 20.0,
                    j * 50.0,
                    0.0,
                    i * 20.0 + 100.0 * np.tan(np.radians(60.0)),
                    j * 50.0,
                    100.0,
                ]
        zcorn = np.zeros((2, 2, 4))
        zcorn[1] = 1.0
        return make_corner_point_grid(
            coord=coord,
            zcorn=zcorn,
            metadata={"dimensions": (2, 1, 1)},
            **kwargs,  # type: ignore[arg-type]
        )

    def sideways_value(self, **kwargs: object) -> float:
        grid = self.make_steep_grid(**kwargs)
        result = compute_connection_transmissibilities(grid, make_rock(100.0, n_cells=2))
        sideways = [
            float(result.interior[position])
            for position, face in enumerate(grid.interior_face_indices)
            if abs(grid.face_unit_normals[face, 2]) > 0.5
        ]
        assert len(sideways) == 1
        return sideways[0]

    def test_a_vertical_multiplier_does_not_scale_it(self) -> None:
        plain = self.sideways_value()
        scaled = self.sideways_value(
            positive_z_transmissibility_multipliers=np.full(2, 0.01),
            negative_z_transmissibility_multipliers=np.full(2, 0.01),
        )
        assert scaled == pytest.approx(plain)

    def test_a_multiplier_of_its_own_direction_scales_it(self) -> None:
        plain = self.sideways_value()
        scaled = self.sideways_value(positive_x_transmissibility_multipliers=np.array([0.5, 1.0]))
        assert scaled == pytest.approx(0.5 * plain)


class TestCartesianFaceSideOffsets:
    """A grid of whole faces needs no offsets, and keeps the centroid rule."""

    def test_a_cartesian_grid_has_none(self) -> None:
        assert make_grid().face_side_offsets is None
