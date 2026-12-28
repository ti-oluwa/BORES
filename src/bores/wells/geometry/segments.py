"""
The segment tree of a multi-segment well, as `WELSEGS` describes it.

A segment is a point (its node) on the wellbore and the piece of tubing that leads from it to the
node of its outlet segment. Every node is kept here with its distance from the wellhead and its
true vertical depth, whichever way the deck gave them.
"""

import typing
import warnings

import attrs

from bores.errors import NotSupportedError, ValidationError
from bores.types import Integer, Number
from bores.wells.geometry.trajectory import TrajectoryStation, WellTrajectory

__all__ = [
    "MAIN_BORE",
    "TOP_SEGMENT",
    "WellSegment",
    "WellSegments",
    "build_well_segments",
]

TOP_SEGMENT = 1
"""Number of the segment every other one drains into. `WELSEGS` gives it in its header record."""

MAIN_BORE = 1
"""Number of the branch the top segment is on."""


# TODO: Move these 2 to the `constants` API and load once on `WellSegments` initialization
MAXIMUM_WELL_SEGMENTS: Integer = 100_000
"""Most segments the records of one `WELSEGS` keyword may place, with a segment two records name
counted twice."""

DEPTH_CHANGE_TOLERANCE = 1e-3
"""Fraction by which a segment's depth change may exceed its length before a warning is given."""


@attrs.frozen(kw_only=True, slots=True)
class WellSegment:
    """One segment of a well, placed along the wellbore and in depth."""

    number: Integer
    """The segment's number in the deck. The top segment is `1`."""

    branch: Integer
    """The branch the segment is on. The main bore is `1`."""

    outlet: Integer
    """The segment this one flows into, `0` for the top segment, which flows to the wellhead."""

    measured_depth: Number
    """Distance of the segment's node from the wellhead, along the wellbore."""

    depth: Number
    """True vertical depth of the segment's node."""


@attrs.frozen(kw_only=True, slots=True)
class WellSegments:
    """
    Every segment of a well, checked to form one tree of unbranched branches.

    Each node lies further along the wellbore than the node of its outlet, and each branch is a
    single chain of segments, joined to the rest of the well through the one segment whose outlet
    is on another branch.
    """

    well_name: str
    """Name of the well, for error messages."""

    segments: typing.Mapping[Integer, WellSegment]
    """The segments by number."""

    entries: typing.Mapping[Integer, WellSegment] = attrs.field(init=False)
    """The segment through which each branch other than the main bore joins the rest of the well."""

    def __attrs_post_init__(self) -> None:
        entries: dict[Integer, WellSegment] = {}
        inlets: dict[Integer, Integer] = {}
        for segment in self.segments.values():
            if segment.number == TOP_SEGMENT:
                continue

            outlet = self.segments[segment.outlet]
            length = segment.measured_depth - outlet.measured_depth
            if length <= 0:
                raise ValidationError(
                    f"`WELSEGS` on well {self.well_name!r} puts the node of segment "
                    f"{segment.number} at {segment.measured_depth} along the wellbore, which is "
                    f"not beyond the node of its outlet segment {outlet.number}, at "
                    f"{outlet.measured_depth}. A segment must have a positive length."
                )

            depth_change = abs(segment.depth - outlet.depth)
            if depth_change > (1.0 + DEPTH_CHANGE_TOLERANCE) * length:
                warnings.warn(
                    f"`WELSEGS` on well {self.well_name!r}: segment {segment.number} changes "
                    f"depth by {depth_change} over a length of {length}, which no wellbore can.",
                    stacklevel=3,
                )

            if outlet.branch == segment.branch:
                other = inlets.setdefault(outlet.number, segment.number)
                if other != segment.number:
                    raise ValidationError(
                        f"`WELSEGS` on well {self.well_name!r} has segments {other} and "
                        f"{segment.number} both leading into segment {outlet.number} on branch "
                        f"{segment.branch}. A branch is a single chain of segments, so a new "
                        "chain needs a branch number of its own."
                    )
                continue

            entry = entries.setdefault(segment.branch, segment)
            if segment.branch == MAIN_BORE or entry is not segment:
                raise ValidationError(
                    f"`WELSEGS` on well {self.well_name!r} joins branch {segment.branch} to the "
                    f"rest of the well in more than one place, segment {segment.number} being "
                    "one of them. A branch is a single chain of segments with one segment whose "
                    "outlet is on another branch, and the main bore starts at the top segment."
                )
        object.__setattr__(self, "entries", entries)

    @property
    def top(self) -> WellSegment:
        """Returns the top segment, whose node the well's pressure refers to."""
        return self.segments[TOP_SEGMENT]

    def get_junction(self, branch: Integer) -> WellSegment:
        """
        Returns the segment a lateral leaves the rest of the well from.

        :param branch: The lateral's branch number.
        :returns: The segment, which is on the branch the lateral leaves.
        """
        return self.segments[self.entries[branch].outlet]

    def get_nearest_segment(self, *, branch: Integer, measured_depth: Number) -> WellSegment:
        """
        Returns the segment of a branch whose node is nearest to a point on it.

        :param branch: The branch number.
        :param measured_depth: The point's distance from the wellhead.
        :returns: The segment, the one nearer the wellhead if two are as near.
        """
        return min(
            (segment for segment in self.segments.values() if segment.branch == branch),
            key=lambda segment: (
                abs(measured_depth - segment.measured_depth),
                segment.measured_depth,
            ),
        )

    def get_connection_depth(
        self, *, branch: Integer, measured_depth: Number, segment_number: Integer | None = None
    ) -> Number | None:
        """
        Works out the depth of a connection's centre from the segment it belongs to.

        The depth follows the line between the segment's node and that of its outlet, or that of
        the next segment on the branch if the connection lies beyond the segment's own node and
        there is one. Beyond the last node of a branch the line is extended.

        :param branch: The branch the connection is on.
        :param measured_depth: Distance of the connection's centre from the wellhead.
        :param segment_number: The segment the connection belongs to. Defaults to the nearest.
        :returns: The depth, or `None` for a connection of the top segment, which has no line to
            follow.
        """
        segment = (
            self.get_nearest_segment(branch=branch, measured_depth=measured_depth)
            if segment_number is None
            else self.segments[segment_number]
        )
        if segment.number == TOP_SEGMENT:
            return None

        other = self.segments[segment.outlet]
        if measured_depth > segment.measured_depth:
            other = next(
                (
                    inlet
                    for inlet in self.segments.values()
                    if inlet.outlet == segment.number and inlet.branch == branch
                ),
                other,
            )
        slope = (segment.depth - other.depth) / (segment.measured_depth - other.measured_depth)
        return segment.depth + (measured_depth - segment.measured_depth) * slope

    def get_trajectory(self, branch: Integer) -> WellTrajectory:
        """
        Returns the path of a branch through the nodes of its segments, with no horizontal
        position, since `WELSEGS` gives only distances along the wellbore and depths.

        :param branch: The branch number. A lateral's path starts at its junction.
        :returns: The path.
        :raises NotSupportedError: If the main bore has no segment besides the top one.
        """
        nodes = [segment for segment in self.segments.values() if segment.branch == branch]
        if branch != MAIN_BORE:
            nodes.append(self.get_junction(branch))
        elif len(nodes) == 1:
            raise NotSupportedError(
                f"`WELSEGS` on well {self.well_name!r} puts only the top segment on the main bore "
                f"(branch {MAIN_BORE}), so the main bore has no length. Give it at least one more "
                "segment."
            )
        nodes.sort(key=lambda segment: segment.measured_depth)
        return WellTrajectory(
            stations=tuple(
                TrajectoryStation(measured_depth=node.measured_depth, x=0.0, y=0.0, z=node.depth)
                for node in nodes
            ),
            has_horizontal_position=False,
        )


@attrs.frozen(kw_only=True, slots=True)
class SegmentPlacement:
    """Where a `WELSEGS` record puts one segment, before the segments it hangs from are known."""

    branch: Integer
    """The branch the segment is on."""

    outlet: Integer
    """The segment it flows into."""

    base: Integer
    """The segment its position is worked out from."""

    fraction: Number | None
    """
    How far between the base and the record's own position the node lies, for a record of absolute
    positions. `None` for a record of increments, which are added to the base's position.
    """

    length: Number
    """The record's length: an increment, or the distance of the range's last node."""

    depth: Number
    """The record's depth: a change, or the depth of the range's last node."""

    def place(self, *, number: Integer, base: WellSegment) -> WellSegment:
        """
        Places the segment.

        :param number: The segment's number.
        :param base: The placed base segment.
        :returns: The placed segment.
        """
        if self.fraction is None:
            measured_depth = base.measured_depth + self.length
            depth = base.depth + self.depth
        elif self.fraction == 1:
            measured_depth, depth = self.length, self.depth
        else:
            measured_depth = base.measured_depth + self.fraction * (
                self.length - base.measured_depth
            )
            depth = base.depth + self.fraction * (self.depth - base.depth)
        return WellSegment(
            number=number,
            branch=self.branch,
            outlet=self.outlet,
            measured_depth=measured_depth,
            depth=depth,
        )


def read_segment_placements(
    header: typing.Mapping[str, typing.Any],
) -> dict[Integer, SegmentPlacement]:
    """
    Reads where each segment of one `WELSEGS` keyword goes.

    A record covers a range of segments, which chain from the one before them: the first flows
    into the record's outlet and each later one into the segment before it. With `INC` each adds
    the record's length and depth change to its outlet's. With `ABS` the record's length and depth
    are those of the last segment of the range, measured from the wellhead and from the surface,
    and the others lie evenly between the outlet and it. A segment two records name takes the
    last one.

    :param header: One `WELSEGS` occurrence.
    :returns: The placement of every segment, by number, without the top segment.
    :raises ValidationError: If a record redefines the top segment, gives a range that runs
        backwards, or a branch number below 1, or the records place more than
        `MAXIMUM_WELL_SEGMENTS` segments.
    """
    well_name = header["well"]
    absolute = header["length_depth_mode"] == "ABS"
    placements: dict[Integer, SegmentPlacement] = {}
    placed = 0
    for detail in header["details"]:
        first, last = detail["first_segment"], detail["last_segment"]
        if first <= TOP_SEGMENT:
            raise ValidationError(
                f"`WELSEGS` on well {well_name!r} has a record for segment {first}. Segment "
                "records start at 2, as the header record gives the top segment, number 1."
            )
        if last < first:
            raise ValidationError(
                f"`WELSEGS` on well {well_name!r} has a segment range {first} to {last}, which "
                "runs backwards."
            )
        if detail["branch"] < MAIN_BORE:
            raise ValidationError(
                f"`WELSEGS` on well {well_name!r} puts segment {first} on branch "
                f"{detail['branch']}. Branches are numbered from 1."
            )

        count = last - first + 1
        placed += count
        if placed > MAXIMUM_WELL_SEGMENTS:
            raise ValidationError(
                f"`WELSEGS` on well {well_name!r} places more than MAXIMUM_WELL_SEGMENTS "
                f"({MAXIMUM_WELL_SEGMENTS:,}) segments."
            )

        for step, number in enumerate(range(first, last + 1), start=1):
            outlet = detail["outlet_segment"] if step == 1 else number - 1
            placements[number] = SegmentPlacement(
                branch=detail["branch"],
                outlet=outlet,
                base=detail["outlet_segment"] if absolute else outlet,
                fraction=step / count if absolute else None,
                length=detail["length"],
                depth=detail["depth_change"],
            )
    return placements


def place_segments(
    *,
    header: typing.Mapping[str, typing.Any],
    existing: typing.Mapping[Integer, WellSegment],
) -> dict[Integer, WellSegment]:
    """
    Places the segments of one `WELSEGS` keyword along the wellbore.

    Every record is read before any is placed, so the order of the records does not matter.

    :param header: One `WELSEGS` occurrence.
    :param existing: Segments an earlier `WELSEGS` for the well placed. They stay where they are.
    :returns: The segments this keyword gives, by number.
    :raises ValidationError: If a segment's outlet is never defined, or segments lead into each
        other in a cycle.
    """
    top = WellSegment(
        number=TOP_SEGMENT,
        branch=MAIN_BORE,
        outlet=0,
        measured_depth=header["tubing_length_to_first_segment"],
        depth=header["reference_depth"],
    )
    placements = read_segment_placements(header)
    placed: dict[Integer, WellSegment] = {TOP_SEGMENT: top}
    for number in placements:
        # Follow the bases back to a segment that has a place, then place the way back down
        waiting: list[Integer] = []
        seen: set[Integer] = set()
        current = number
        while current not in placed:
            if current in seen:
                raise ValidationError(
                    f"`WELSEGS` on well {header['well']!r} has segments {sorted(seen)} that lead "
                    "into each other in a cycle."
                )

            if current not in placements:
                if current in existing:
                    break
                raise ValidationError(
                    f"`WELSEGS` on well {header['well']!r} has segment {waiting[-1]} flowing "
                    f"into segment {current}, which is never defined."
                )
            seen.add(current)
            waiting.append(current)
            current = placements[current].base

        base = placed[current] if current in placed else existing[current]
        for waiting_number in reversed(waiting):
            base = placements[waiting_number].place(number=waiting_number, base=base)
            placed[waiting_number] = base
    return placed


def build_well_segments(
    *,
    well_name: str,
    headers: typing.Iterable[typing.Mapping[str, typing.Any]],
    fixed_after: Number = 0.0,
) -> WellSegments:
    """
    Builds a well's segments from every `WELSEGS` keyword that names it.

    The keywords are taken in schedule order. A later one adds its segments to those the well has,
    and replaces the ones it names again, leaving the rest where they are. The segments of a well
    do not change during a run, so a keyword that comes after `fixed_after` may only add to them.

    :param well_name: The well.
    :param headers: The well's `WELSEGS` occurrences, at least one.
    :param fixed_after: Time after which the existing segments cannot change, in the deck's time
        unit.
    :returns: The segments.
    :raises NotSupportedError: If a keyword after `fixed_after` moves a segment.
    :raises ValidationError: If the segments do not form a tree (see `WellSegments`).
    """
    segments: dict[Integer, WellSegment] = {}
    for header in sorted(headers, key=lambda header: header.get("schedule_time", 0.0)):
        placed = place_segments(header=header, existing=segments)
        time = header.get("schedule_time", 0.0)
        moved = [
            number
            for number, segment in placed.items()
            if number in segments and segments[number] != segment
        ]
        if time > fixed_after and (moved or not segments):
            change = f"changes segment(s) {sorted(moved)} of" if moved else "adds segments to"
            raise NotSupportedError(
                f"`WELSEGS` at time {time} {change} well {well_name!r}, which has connections "
                "before that. The path of a well cannot change during a run. A later `WELSEGS` "
                "can only add segments to a well that already has them."
            )
        segments.update(placed)
    return WellSegments(well_name=well_name, segments=segments)
