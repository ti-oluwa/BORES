"""Tests for `bores.wells.geometry.trajectory`."""

import math

import pytest

from bores.errors import ValidationError
from bores.types import Number, UnitSystem
from bores.wells.base import Well, WellType
from bores.wells.factories import make_perforation
from bores.wells.geometry.trajectory import TrajectoryStation, WellLateral, WellTrajectory


def station(measured_depth: Number, x: Number, y: Number, z: Number) -> TrajectoryStation:
    return TrajectoryStation(measured_depth=measured_depth, x=x, y=y, z=z)


@pytest.fixture
def vertical() -> WellTrajectory:
    """A well straight down for 1000 ft."""
    return WellTrajectory(
        stations=[station(0.0, 10.0, 20.0, 0.0), station(1000.0, 10.0, 20.0, 1000.0)]
    )


@pytest.fixture
def horizontal_well() -> WellTrajectory:
    """Down 1000 ft, then along +x for 500 ft."""
    return WellTrajectory(
        stations=[
            station(0.0, 0.0, 0.0, 0.0),
            station(1000.0, 0.0, 0.0, 1000.0),
            station(1500.0, 500.0, 0.0, 1000.0),
        ]
    )


class TestWellTrajectory:
    """The trajectory is a polyline of stations that must increase in measured depth."""

    def test_needs_at_least_two_stations(self) -> None:
        with pytest.raises(ValidationError, match="at least 2 stations"):
            WellTrajectory(stations=[station(0.0, 0.0, 0.0, 0.0)])

    @pytest.mark.parametrize("second_depth", [0.0, -5.0])
    def test_measured_depth_must_strictly_increase(self, second_depth: Number) -> None:
        with pytest.raises(ValidationError, match="strictly increasing"):
            WellTrajectory(
                stations=[station(0.0, 0.0, 0.0, 0.0), station(second_depth, 0.0, 0.0, 10.0)]
            )

    def test_the_range_is_that_of_the_first_and_last_station(
        self, horizontal_well: WellTrajectory
    ) -> None:
        assert horizontal_well.top_measured_depth == 0.0
        assert horizontal_well.bottom_measured_depth == 1500.0


class TestPositionAndDirection:
    """Positions interpolate along each leg and the direction is that of the leg."""

    def test_position_is_interpolated_along_the_leg(self, vertical: WellTrajectory) -> None:
        assert vertical.position_at(250.0) == pytest.approx((10.0, 20.0, 250.0))

    def test_position_on_a_later_leg(self, horizontal_well: WellTrajectory) -> None:
        assert horizontal_well.position_at(1250.0) == pytest.approx((250.0, 0.0, 1000.0))

    @pytest.mark.parametrize("measured_depth", [0.0, 1500.0])
    def test_position_at_the_ends_is_the_end_station(
        self, horizontal_well: WellTrajectory, measured_depth: Number
    ) -> None:
        end = horizontal_well.stations[0 if measured_depth == 0.0 else -1]
        assert horizontal_well.position_at(measured_depth) == pytest.approx((end.x, end.y, end.z))

    @pytest.mark.parametrize("measured_depth", [-1.0, 1500.1])
    def test_a_depth_outside_the_range_is_rejected(
        self, horizontal_well: WellTrajectory, measured_depth: Number
    ) -> None:
        with pytest.raises(ValidationError, match="outside"):
            horizontal_well.position_at(measured_depth)

    def test_the_tangent_is_a_unit_vector_along_the_leg(
        self, horizontal_well: WellTrajectory
    ) -> None:
        assert horizontal_well.tangent_at(500.0) == pytest.approx((0.0, 0.0, 1.0))
        assert horizontal_well.tangent_at(1200.0) == pytest.approx((1.0, 0.0, 0.0))

    def test_the_tangent_of_a_zero_length_leg_is_an_error(self) -> None:
        trajectory = WellTrajectory(
            stations=[station(0.0, 1.0, 1.0, 5.0), station(10.0, 1.0, 1.0, 5.0)]
        )
        with pytest.raises(ValidationError, match="Zero-length"):
            trajectory.tangent_at(5.0)

    def test_a_vertical_leg_has_zero_inclination(self, vertical: WellTrajectory) -> None:
        assert vertical.inclination_at(500.0) == pytest.approx(0.0)

    def test_a_horizontal_leg_has_a_right_angle_inclination(
        self, horizontal_well: WellTrajectory
    ) -> None:
        assert horizontal_well.inclination_at(1200.0) == pytest.approx(math.pi / 2)

    def test_a_leg_at_forty_five_degrees(self) -> None:
        trajectory = WellTrajectory(
            stations=[station(0.0, 0.0, 0.0, 0.0), station(100.0, 70.0, 0.0, 70.0)]
        )
        assert trajectory.inclination_at(50.0) == pytest.approx(math.pi / 4)

    def test_an_upward_leg_has_an_inclination_above_a_right_angle(self) -> None:
        trajectory = WellTrajectory(
            stations=[station(0.0, 0.0, 0.0, 100.0), station(50.0, 0.0, 0.0, 50.0)]
        )
        assert trajectory.inclination_at(10.0) == pytest.approx(math.pi)


class TestMeasuredDepthAtVerticalDepth:
    """The measured depth for a true vertical depth is the shallowest point that reaches it."""

    def test_on_a_vertical_well_depths_agree(self, vertical: WellTrajectory) -> None:
        assert vertical.get_measured_depth_at(400.0) == pytest.approx(400.0)

    def test_a_horizontal_section_returns_where_it_is_first_reached(
        self, horizontal_well: WellTrajectory
    ) -> None:
        assert horizontal_well.get_measured_depth_at(1000.0) == pytest.approx(1000.0)

    def test_an_inclined_leg_interpolates(self) -> None:
        trajectory = WellTrajectory(
            stations=[station(0.0, 0.0, 0.0, 0.0), station(200.0, 100.0, 0.0, 100.0)]
        )
        assert trajectory.get_measured_depth_at(25.0) == pytest.approx(50.0)

    @pytest.mark.parametrize(("depth", "expected"), [(7990.3, 0.0), (8040.7, 100.0)])
    def test_a_depth_rounded_to_single_precision_is_still_on_the_path(
        self, depth: Number, expected: Number
    ) -> None:
        # Compiling a well in single precision moves its depths by a few ten-thousandths
        trajectory = WellTrajectory(
            stations=[station(0.0, 0.0, 0.0, 7990.3), station(100.0, 0.0, 0.0, 8040.7)]
        )
        for rounding in (-4e-4, 4e-4):
            assert trajectory.get_measured_depth_at(depth + rounding) == pytest.approx(
                expected, abs=1e-2
            )

    @pytest.mark.parametrize("depth", [-1.0, 1000.5])
    def test_a_depth_the_path_never_reaches_is_rejected(
        self, vertical: WellTrajectory, depth: Number
    ) -> None:
        with pytest.raises(ValidationError, match="never reaches"):
            vertical.get_measured_depth_at(depth)


class TestStationsBetween:
    """`stations_between` returns the interpolated ends and every survey station inside."""

    def test_returns_only_the_ends_when_no_station_is_inside(
        self, vertical: WellTrajectory
    ) -> None:
        found = vertical.stations_between(100.0, 300.0)
        assert [s.measured_depth for s in found] == [100.0, 300.0]
        assert found[0].z == pytest.approx(100.0)
        assert found[1].z == pytest.approx(300.0)

    def test_includes_the_stations_strictly_inside_the_range(
        self, horizontal_well: WellTrajectory
    ) -> None:
        found = horizontal_well.stations_between(800.0, 1200.0)
        assert [s.measured_depth for s in found] == [800.0, 1000.0, 1200.0]
        assert (found[-1].x, found[-1].z) == pytest.approx((200.0, 1000.0))

    def test_a_station_exactly_at_an_end_is_not_repeated(
        self, horizontal_well: WellTrajectory
    ) -> None:
        found = horizontal_well.stations_between(1000.0, 1500.0)
        assert [s.measured_depth for s in found] == [1000.0, 1500.0]

    def test_a_reversed_range_is_rejected(self, vertical: WellTrajectory) -> None:
        with pytest.raises(ValidationError, match="must be <="):
            vertical.stations_between(300.0, 100.0)

    def test_a_range_outside_the_path_is_rejected(self, vertical: WellTrajectory) -> None:
        with pytest.raises(ValidationError, match="outside"):
            vertical.stations_between(900.0, 1100.0)


def lateral(
    branch: int = 2, parent: int = 1, junction: Number = 800.0, length: Number = 400.0
) -> WellLateral:
    return WellLateral(
        branch=branch,
        parent_branch=parent,
        junction_measured_depth=junction,
        trajectory=WellTrajectory(
            stations=[
                station(junction, 0.0, 0.0, junction),
                station(junction + length, 400.0, 0.0, junction),
            ]
        ),
    )


def lateral_well(laterals: list[WellLateral], branches: tuple[int, ...] = (1, 2)) -> Well:
    return Well(
        name="W",
        well_type=WellType.PRODUCER,
        surface_location=(0.0, 0.0),
        reference_depth=1000.0,
        perforations=[
            make_perforation(
                top_md=900.0 + 10.0 * branch,
                bottom_md=905.0 + 10.0 * branch,
                wellbore_radius=0.25,
                branch=branch,
            )
            for branch in branches
        ],
        trajectory=WellTrajectory(
            stations=[station(0.0, 0.0, 0.0, 0.0), station(1000.0, 0.0, 0.0, 1000.0)]
        ),
        laterals=laterals,
    )


class TestWellLaterals:
    """A lateral is a branch with its own trajectory, which perforations name by branch number."""

    def test_a_perforation_is_checked_against_the_trajectory_of_its_branch(self) -> None:
        well = lateral_well([lateral()])
        assert well.get_trajectory(2).bottom_measured_depth == 1200.0
        # The main-bore perforation is at 910 to 915 ft and the lateral runs flat at 800 ft.
        assert well.max_perforation_depth == pytest.approx(915.0)
        assert well.min_perforation_depth == pytest.approx(800.0)

    def test_a_perforation_beyond_its_branchs_trajectory_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="outside branch 2"):
            lateral_well([lateral(length=100.0)])

    def test_a_perforation_on_a_branch_the_well_lacks_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="does not have"):
            lateral_well([], branches=(1, 2))

    def test_a_branch_number_cannot_repeat(self) -> None:
        with pytest.raises(ValidationError, match="two laterals"):
            lateral_well([lateral(), lateral()])

    def test_a_lateral_must_leave_a_branch_that_exists(self) -> None:
        with pytest.raises(ValidationError, match="does not exist"):
            lateral_well([lateral(branch=2, parent=3)])

    def test_laterals_cannot_leave_one_another_in_a_loop(self) -> None:
        with pytest.raises(ValidationError, match="loop"):
            lateral_well([lateral(branch=2, parent=3), lateral(branch=3, parent=2)], branches=(1,))

    def test_a_junction_must_lie_on_its_parent(self) -> None:
        with pytest.raises(ValidationError, match="outside its trajectory"):
            lateral_well([lateral(junction=1500.0, length=100.0)], branches=(1,))

    def test_a_lateral_needs_a_main_bore_trajectory(self) -> None:
        with pytest.raises(ValidationError, match="no `trajectory`"):
            Well(
                name="W",
                well_type=WellType.PRODUCER,
                surface_location=(0.0, 0.0),
                reference_depth=1000.0,
                perforations=[make_perforation(top_depth=900.0, bottom_depth=910.0)],
                laterals=[lateral()],
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [({"branch": 1}, "2 or more"), ({"branch": 2, "parent": 2}, "leave itself")],
    )
    def test_a_lateral_numbers_itself_after_the_main_bore_and_leaves_another_branch(
        self, changes: dict[str, int], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            lateral(**changes)

    def test_converting_units_scales_every_branch(self) -> None:
        metres = lateral_well([lateral()]).convert(UnitSystem.METRIC)
        factor = metres.get_trajectory(1).bottom_measured_depth / 1000.0
        assert metres.laterals[0].junction_measured_depth == pytest.approx(800.0 * factor)
        assert metres.get_trajectory(2).bottom_measured_depth == pytest.approx(1200.0 * factor)
        assert metres.perforations[1].branch == 2
