"""Tests for `bores.wells.geometry.segments`."""

import typing
import warnings

import pytest

from bores.errors import NotSupportedError, ValidationError
from bores.types import Number
from bores.wells.geometry import segments as segments_module
from bores.wells.geometry.segments import (
    MAIN_BORE,
    WellSegments,
    build_well_segments,
    read_segment_placements,
)

SegmentRecord = tuple[int, int, int, int, Number, Number]
"""First segment, last segment, branch, outlet, length and depth change of a `WELSEGS` record."""


def header(
    *records: SegmentRecord,
    mode: str = "INC",
    length: Number = 100.0,
    depth: Number = 8000.0,
    time: Number = 0.0,
) -> dict[str, typing.Any]:
    """Returns a parsed `WELSEGS` occurrence for well P."""
    names = ("first_segment", "last_segment", "branch", "outlet_segment", "length", "depth_change")
    return {
        "well": "P",
        "reference_depth": depth,
        "tubing_length_to_first_segment": length,
        "length_depth_mode": mode,
        "schedule_time": time,
        "details": [dict(zip(names, record, strict=True)) for record in records],
    }


def build(*headers: dict[str, typing.Any], fixed_after: Number = 0.0) -> WellSegments:
    return build_well_segments(well_name="P", headers=headers, fixed_after=fixed_after)


def nodes(segments: WellSegments) -> dict[int, tuple[Number, Number]]:
    """Returns the measured depth and depth of every node, by segment number."""
    return {
        number: (segment.measured_depth, segment.depth)
        for number, segment in segments.segments.items()
    }


class TestSegmentPlacement:
    """Where the records of one `WELSEGS` put their nodes."""

    @pytest.mark.parametrize(
        ("mode", "length", "depth"), [("INC", 50.0, 20.0), ("ABS", 250.0, 8060.0)]
    )
    def test_a_range_chains_from_the_outlet(
        self, mode: str, length: Number, depth: Number
    ) -> None:
        segments = build(header((2, 4, 1, 1, length, depth), mode=mode))
        assert nodes(segments) == {
            1: (100.0, 8000.0),
            2: (150.0, 8020.0),
            3: (200.0, 8040.0),
            4: (250.0, 8060.0),
        }
        assert [segments.segments[number].outlet for number in (2, 3, 4)] == [1, 2, 3]

    def test_a_segment_given_twice_takes_its_last_record_and_moves_what_hangs_from_it(
        self,
    ) -> None:
        segments = build(
            header((2, 2, 1, 1, 10.0, 10.0), (3, 3, 1, 2, 50.0, 50.0), (2, 2, 1, 1, 30.0, 30.0))
        )
        assert nodes(segments)[2] == (130.0, 8030.0)
        assert nodes(segments)[3] == (180.0, 8080.0)

    def test_the_order_of_the_records_does_not_matter(self) -> None:
        records = [
            (2, 3, 1, 1, 50.0, 20.0),
            (4, 4, 2, 2, 40.0, 10.0),
            (5, 5, 3, 4, 30.0, 5.0),
        ]
        assert nodes(build(header(*records))) == nodes(build(header(*reversed(records))))

    @pytest.mark.parametrize(
        ("records", "message"),
        [
            pytest.param([(1, 2, 1, 1, 10.0, 10.0)], "start at 2", id="top segment"),
            pytest.param([(3, 2, 1, 1, 10.0, 10.0)], "runs backwards", id="reversed range"),
            pytest.param([(2, 2, 0, 1, 10.0, 10.0)], "numbered from 1", id="branch"),
            pytest.param([(2, 2, 1, 7, 10.0, 10.0)], "never defined", id="missing outlet"),
            pytest.param(
                [(2, 2, 1, 3, 10.0, 10.0), (3, 3, 1, 2, 10.0, 10.0)], "cycle", id="cycle"
            ),
            pytest.param([(2, 2, 1, 1, 0.0, 0.0)], "positive length", id="no length"),
        ],
    )
    def test_a_record_that_cannot_be_placed_is_rejected(
        self, records: list[SegmentRecord], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            build(header(*records))

    def test_an_absolute_node_nearer_the_wellhead_than_its_outlet_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="positive length"):
            build(
                header((2, 2, 1, 1, 200.0, 8040.0), (3, 3, 1, 2, 150.0, 8060.0), mode="ABS"),
            )

    def test_a_depth_change_longer_than_the_segment_warns(self) -> None:
        with pytest.warns(UserWarning, match="segment 2 changes depth"):
            build(header((2, 2, 1, 1, 60.0, 1060.0)))

    def test_a_vertical_segment_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build(header((2, 2, 1, 1, 60.0, 60.0)))


class TestBranchStructure:
    """A branch is one chain of segments, joined to the rest of the well in one place."""

    def test_a_lateral_is_entered_through_the_segment_that_leaves_another_branch(self) -> None:
        segments = build(
            header((2, 3, 1, 1, 50.0, 20.0), (5, 5, 2, 2, 20.0, 5.0), (4, 4, 2, 5, 20.0, 5.0))
        )
        assert segments.entries[2].number == 5
        assert segments.get_junction(2).number == 2
        stations = segments.get_trajectory(2).stations
        assert [station.measured_depth for station in stations] == [150.0, 170.0, 190.0]

    @pytest.mark.parametrize(
        ("records", "message"),
        [
            pytest.param([(4, 4, 2, 2, 5.0, 1.0), (5, 5, 2, 3, 5.0, 1.0)], "one place", id="two"),
            pytest.param([(4, 4, 2, 2, 5.0, 1.0), (5, 5, 1, 4, 5.0, 1.0)], "one place", id="main"),
            pytest.param([(4, 4, 1, 2, 5.0, 1.0)], "single chain", id="fork"),
        ],
    )
    def test_a_branch_that_is_not_one_chain_is_rejected(
        self, records: list[SegmentRecord], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            build(header((2, 3, 1, 1, 50.0, 20.0), *records))


class TestConnectionDepth:
    """A connection's depth follows the line through the nodes next to it."""

    @pytest.fixture
    def segments(self) -> WellSegments:
        # The main bore flattens after its first segment. A lateral climbs from there.
        return build(
            header(
                (2, 2, 1, 1, 50.0, 50.0),
                (3, 3, 1, 2, 100.0, 10.0),
                (4, 4, 2, 2, 100.0, -20.0),
            )
        )

    @pytest.mark.parametrize(
        ("branch", "measured_depth", "expected"),
        [
            pytest.param(1, 110.0, None, id="top segment"),
            pytest.param(1, 140.0, 8040.0, id="before the node"),
            pytest.param(1, 170.0, 8052.0, id="after the node"),
            pytest.param(1, 300.0, 8065.0, id="past the last node"),
            pytest.param(2, 200.0, 8040.0, id="on the lateral"),
            pytest.param(2, 140.0, 8052.0, id="before the junction"),
        ],
    )
    def test_it_is_interpolated_or_extended(
        self,
        segments: WellSegments,
        branch: int,
        measured_depth: Number,
        expected: Number | None,
    ) -> None:
        depth = segments.get_connection_depth(branch=branch, measured_depth=measured_depth)
        assert depth == (None if expected is None else pytest.approx(expected))

    def test_a_connection_between_two_nodes_belongs_to_the_nearer(
        self, segments: WellSegments
    ) -> None:
        assert segments.get_nearest_segment(branch=1, measured_depth=126.0).number == 2
        assert segments.get_nearest_segment(branch=1, measured_depth=125.0).number == 1
        assert segments.get_nearest_segment(branch=2, measured_depth=0.0).number == 4


class TestRepeatedKeyword:
    """A later `WELSEGS` for a well updates the segments it has."""

    FIRST = ((2, 3, MAIN_BORE, 1, 50.0, 20.0),)

    def test_a_later_keyword_adds_to_the_segments(self) -> None:
        later = header((4, 4, 1, 3, 50.0, 20.0), (5, 5, 2, 2, 10.0, 0.0), time=10.0)
        # Given out of order, as the keywords are taken in schedule order
        segments = build(later, header(*self.FIRST))
        assert nodes(segments)[3] == (200.0, 8040.0)
        assert nodes(segments)[4] == (250.0, 8060.0)
        assert nodes(segments)[5] == (160.0, 8020.0)

    def test_a_later_keyword_may_repeat_what_the_well_has(self) -> None:
        assert build(header(*self.FIRST), header(*self.FIRST, time=10.0)) == build(
            header(*self.FIRST)
        )

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param({"depth": 7900.0}, id="top segment"),
            pytest.param({"length": 50.0}, id="top length"),
        ],
    )
    def test_moving_the_top_segment_during_the_run_is_not_supported(
        self, change: dict[str, typing.Any]
    ) -> None:
        with pytest.raises(NotSupportedError, match="cannot change during a run"):
            build(header(*self.FIRST), header(*self.FIRST, time=100.0, **change))

    def test_moving_a_segment_before_the_run_is_allowed(self) -> None:
        moved = header((3, 3, 1, 2, 80.0, 30.0), time=10.0)
        assert nodes(build(header(*self.FIRST), moved, fixed_after=10.0))[3] == (230.0, 8050.0)
        with pytest.raises(NotSupportedError, match=r"segment\(s\) \[3\]"):
            build(header(*self.FIRST), moved, fixed_after=5.0)

    def test_giving_a_running_well_its_first_segments_is_not_supported(self) -> None:
        with pytest.raises(NotSupportedError, match="adds segments"):
            build(header(*self.FIRST, time=100.0))


class TestReadSegmentPlacements:
    """The segments one `WELSEGS` places are limited in number."""

    def test_a_range_of_the_largest_size_is_placed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(segments_module, "MAXIMUM_WELL_SEGMENTS", 5)
        placements = read_segment_placements(header((2, 6, 1, 1, 10.0, 1.0)))
        assert sorted(placements) == [2, 3, 4, 5, 6]

    def test_a_range_past_the_limit_is_refused_before_any_segment_is_built(self) -> None:
        with pytest.raises(ValidationError, match="MAXIMUM_WELL_SEGMENTS"):
            read_segment_placements(header((2, 1_000_000_000, 1, 1, 10.0, 1.0)))

    def test_several_records_that_add_up_past_the_limit_are_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(segments_module, "MAXIMUM_WELL_SEGMENTS", 5)
        with pytest.raises(ValidationError, match="MAXIMUM_WELL_SEGMENTS"):
            read_segment_placements(header((2, 4, 1, 1, 10.0, 1.0), (5, 7, 1, 4, 10.0, 1.0)))
