"""Tests for `bores.wells.indices.perforations`."""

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
