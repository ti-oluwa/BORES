"""Tests for `bores.wells.indices.perforations`."""

import math

import pytest

from bores.errors import ValidationError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.wells.base import Perforation, Well, WellType
from bores.wells.indices.perforations import resolve_md_perforations_indices
from bores.wells.trajectory import TrajectoryStation, WellTrajectory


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
