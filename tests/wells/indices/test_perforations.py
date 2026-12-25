"""Tests for `bores.wells.indices.perforations`."""

import math

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.wells.base import Perforation, Well, WellType
from bores.wells.geometry.trajectory import TrajectoryStation, WellTrajectory
from bores.wells.indices.perforations import resolve_md_perforations_indices


def get_connected_lengths(
    *,
    grid: Grid,
    points: list[tuple[float, float, float]],
    interval: tuple[float, float] | None = None,
) -> list[tuple[int, float]]:
    """
    Perforates a bore through `points` and returns each connection's cell and length.

    :param grid: The grid.
    :param points: The bore's stations. The first is at measured depth zero.
    :param interval: Measured depths to perforate. Defaults to the whole bore.
    :returns: The cell and the completed length of every connection, along the bore.
    """
    depths = np.concatenate([
        [0.0],
        np.cumsum(np.linalg.norm(np.diff(np.array(points), axis=0), axis=1)),
    ]).tolist()
    top, bottom = interval if interval is not None else (0.0, depths[-1])
    well = Well(
        name="P",
        well_type=WellType.PRODUCER,
        surface_location=(5.0, 5.0),
        reference_depth=0.0,
        perforations=(Perforation(top_md=top, bottom_md=bottom),),
        trajectory=WellTrajectory(
            stations=tuple(
                TrajectoryStation(measured_depth=depth, x=x, y=y, z=z)
                for depth, (x, y, z) in zip(depths, points, strict=True)
            )
        ),
    )
    return [
        (int(connection.cell_index), connection.partial_penetration_fraction * (bottom - top))
        for connection in resolve_md_perforations_indices(grid=grid, well=well)
    ]


class TestPathWithoutHorizontalPosition:
    """A path read from deck segments, which has no horizontal position."""

    def test_its_cells_cannot_be_found_by_walking_the_grid(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=3, nz=2, dx=100.0, dy=100.0, dz=20.0)
        well = Well(
            name="P",
            well_type=WellType.PRODUCER,
            surface_location=(150.0, 150.0),
            reference_depth=0.0,
            perforations=(Perforation(top_md=5.0, bottom_md=15.0),),
            trajectory=WellTrajectory(
                stations=(
                    TrajectoryStation(measured_depth=0.0, x=0.0, y=0.0, z=0.0),
                    TrajectoryStation(measured_depth=40.0, x=0.0, y=0.0, z=40.0),
                ),
                has_horizontal_position=False,
            ),
        )
        with pytest.raises(ValidationError, match="comes from deck segments"):
            resolve_md_perforations_indices(grid=grid, well=well)


class TestInclinationOfAWalkedConnection:
    """The angle of a surveyed bore where it crosses a cell."""

    @pytest.mark.parametrize("end_depth", [35.0, 5.0])
    def test_a_climbing_bore_has_the_angle_of_one_that_descends_as_steeply(
        self, end_depth: float
    ) -> None:
        # The hydraulics add the sign of the climb from the depths of the connections
        well = Well(
            name="P",
            well_type=WellType.PRODUCER,
            surface_location=(50.0, 50.0),
            reference_depth=20.0,
            perforations=(Perforation(top_md=0.0, bottom_md=25.0),),
            trajectory=WellTrajectory(
                stations=(
                    TrajectoryStation(measured_depth=0.0, x=30.0, y=50.0, z=20.0),
                    TrajectoryStation(measured_depth=25.0, x=50.0, y=50.0, z=end_depth),
                ),
            ),
        )
        grid = make_cartesian_grid(nx=1, ny=1, nz=1, dx=100.0, dy=100.0, dz=40.0)
        (connection,) = resolve_md_perforations_indices(grid=grid, well=well)
        assert connection.inclination_from_vertical == pytest.approx(math.acos(15.0 / 25.0))


class TestConnectionsAlongASurveyedBore:
    """Which cells a surveyed bore is completed in, and over what length."""

    @pytest.fixture
    def grid(self) -> Grid:
        # The cells below one another are 16 apart, and those along y are 4 apart
        return make_cartesian_grid(nx=4, ny=4, nz=4, dx=10.0, dy=10.0, dz=10.0)

    @pytest.mark.parametrize(
        ("points", "interval", "expected"),
        [
            pytest.param(
                [(5.0, 5.0, 0.0), (5.0, 5.0, 40.0)],
                (20.0, 30.0),
                [(32, 10.0)],
                id="top on a layer boundary",
            ),
            pytest.param(
                [(5.0, 5.0, 30.0), (5.0, 5.0, 10.0)],
                None,
                [(32, 10.0), (16, 10.0)],
                id="climbing from a layer boundary",
            ),
            pytest.param(
                [(5.0, 5.0, 0.0), (5.0, 5.0, 20.0), (5.0, 5.0, 40.0)],
                (5.0, 35.0),
                [(0, 5.0), (16, 10.0), (32, 10.0), (48, 5.0)],
                id="survey station on a layer boundary",
            ),
            pytest.param(
                [(5.0, 5.0, 5.0), (35.0, 35.0, 5.0)],
                None,
                [
                    (cell, length * math.sqrt(2.0))
                    for cell, length in ((0, 5.0), (5, 10.0), (10, 10.0), (15, 5.0))
                ],
                id="through the edges between columns",
            ),
            pytest.param(
                [(5.0, 5.0, 5.0), (35.0, 35.0, 35.0)],
                None,
                [
                    (cell, length * math.sqrt(3.0))
                    for cell, length in ((0, 5.0), (21, 10.0), (42, 10.0), (63, 5.0))
                ],
                id="through the corners of cells",
            ),
            pytest.param(
                [(5.0, 5.0, -10.0), (5.0, 5.0, 15.0)],
                None,
                [(0, 10.0), (16, 5.0)],
                id="from above the grid",
            ),
        ],
    )
    def test_each_cell_gets_the_length_inside_it(
        self,
        grid: Grid,
        points: list[tuple[float, float, float]],
        interval: tuple[float, float] | None,
        expected: list[tuple[int, float]],
    ) -> None:
        connected = get_connected_lengths(grid=grid, points=points, interval=interval)
        assert [cell for cell, _ in connected] == [cell for cell, _ in expected]
        assert [length for _, length in connected] == pytest.approx([
            length for _, length in expected
        ])

    def test_a_bore_is_completed_on_both_sides_of_an_inactive_cell(self, grid: Grid) -> None:
        statuses = np.ones(64, dtype=np.int8)
        statuses[16] = 0
        connected = get_connected_lengths(
            grid=attrs.evolve(grid, cell_statuses=statuses),
            points=[(5.0, 5.0, 5.0), (5.0, 5.0, 35.0)],
        )
        assert connected == [
            (0, pytest.approx(5.0)),
            (32, pytest.approx(10.0)),
            (48, pytest.approx(5.0)),
        ]

    def test_a_point_on_the_bore_is_completed_in_one_cell(self, grid: Grid) -> None:
        connected = get_connected_lengths(
            grid=grid, points=[(5.0, 5.0, 0.0), (5.0, 5.0, 40.0)], interval=(25.0, 25.0)
        )
        assert [cell for cell, _ in connected] == [32]

    def test_a_bore_that_stays_outside_the_grid_is_refused(self, grid: Grid) -> None:
        with pytest.raises(ValidationError, match="does not intersect any grid cell"):
            get_connected_lengths(grid=grid, points=[(5.0, 5.0, 50.0), (5.0, 5.0, 60.0)])
