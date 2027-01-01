"""Static well identity and completion data."""

import enum
import typing
from collections.abc import Mapping

import attrs
from typing_extensions import Self

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.types import (
    Boolean,
    FluidPhase,
    Integer,
    Number,
    Orientation,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import get_conversion_factors, resolve_unit_conversion_table
from bores.utils import scale
from bores.wells.geometry.trajectory import WellLateral, WellTrajectory

__all__ = [
    "CompletionStatus",
    "Perforation",
    "Well",
    "WellStatus",
    "WellType",
    "Wells",
]


class WellType(enum.Enum):
    """Producer/injector identity."""

    PRODUCER = "producer"
    INJECTOR = "injector"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class CompletionStatus(enum.Enum):
    """
    Whether a connection, or a whole well, is open, shut or stopped.

    As a perforation's `status`, it is whether that connection is meant to flow. It comes from
    deck `COMPDAT` item 6, and from `WELOPEN` records that name the connection. As a well's
    `open_status`, it is the well's own flag, set by `WELOPEN` records that name no connection
    and by the status item of `WCONPROD` and `WCONINJE`.

    The two are independent. A connection flows only while its well is open and the connection
    itself is open, and both are in effect (see `WellStatus`). Shutting a well leaves the
    status of each of its connections as it was, so opening the well again brings back the
    connections that were open.

    This is also not `WellState.is_open`, which reports whether a well is flowing at one time
    step, and is false as well when an economic limit shut the well in.
    """

    OPEN = "open"
    SHUT = "shut"
    STOP = "stop"
    """
    Only for a well's own `open_status`, never for a connection. The well produces or injects
    nothing at the surface, but its connections stay open to the formation. If the well allows
    crossflow, they still flow between each other through the wellbore, from the connections at
    higher pressure to those at lower, so that nothing leaves the well in total. If it doesn't,
    a stopped well is the same as a shut one. A shut well is cut off from the formation entirely.
    """

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class WellStatus(enum.Enum):
    """
    Schedule-activation status for a well or perforation under the
    load-once compiled architecture.

    Orthogonal to both `CompletionStatus` (a perforation's static,
    deck-authored intent to ever flow) and `WellState.is_open` (a well's
    runtime operational open/shut state, driven by control/limit resolution
    during simulation). `WellStatus` answers a third, independent question:
    has the schedule clock reached the point in the deck where this well or
    perforation's defining record (`WELSPECS`/`COMPDAT`) takes effect yet?

    Exists for the "load the full roster once" architecture: every well and
    perforation that will ever appear across the whole schedule is loaded
    up front into the compiled arrays as `PENDING`, then flipped to
    `ACTIVE` in place as the schedule clock passes each entity's
    introduction point, rather than reallocating compiled structures
    mid-run. Every solver kernel skips `PENDING` rows entirely, the same
    way it already skips `CompletionStatus.SHUT` perforations.
    """

    PENDING = "pending"
    """Declared somewhere in the deck but not yet reached by the schedule clock."""

    ACTIVE = "active"
    """Reached by the schedule clock; subject to normal processing."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


@attrs.frozen(kw_only=True, slots=True)
class Perforation:
    """
    A single completion interval on a well, defined by true vertical
    depth, measured depth, or both.

    Give `top_depth`/`bottom_depth` for a well with no `trajectory.
    Give `top_md`/`bottom_md` for a well with one,
    since true vertical depth is not invertible along a horizontal or
    S-shaped section (multiple measured depths can share the same
    TVD), so measured depth is the only interval representation that
    identifies a unique location on an arbitrary path there; that
    well's own TVD at this interval is then derived from
    `top_md`/`bottom_md` through the trajectory's own interpolation,
    not given directly. Both may be given together, on a trajectory
    well, if the TVD is already known from some other source.

    Two `Perforation` instances with identical fields are
    interchangeable; nothing about a `Perforation` depends on which
    well it belongs to, beyond `top_md`/`bottom_md` needing that well's
    own `trajectory` to mean anything.
    """

    top_depth: Number | None = None
    """
    Positive-down depth, same convention as `Grid.vertex_coordinates`
    z-axis and `Grid.cell_center_depths`. Required on a well with no
    `trajectory`; derived from `top_md` there instead, on one that has one.
    """

    bottom_depth: Number | None = None
    """Equals `top_depth` for a point perforation. Validated `>= top_depth`, when given."""

    center_depth: Number | None = None
    """
    True vertical depth of the completion's centre, where it is known better than as the middle of
    `top_depth` and `bottom_depth`, which are those of the whole cell on a well read from a deck.
    A multi-segment well gets it from `COMPSEGS` or from its segments.
    """

    top_md: Number | None = None
    """
    Measured depth. Must fall within the trajectory of this perforation's `branch` on the
    owning `Well`, unless that path comes from deck segments, whose nodes do not mark where the
    bore ends. Only valid on a well with a `trajectory`.
    """

    bottom_md: Number | None = None
    """Equals `top_md` for a point perforation. Validated `>= top_md`, when given."""

    branch: int = 1
    """
    The branch of the owning `Well` this perforation is on, numbered as a deck numbers branches:
    `1` is the main bore and a lateral is `2` or more. Its measured depths are along that
    branch. Only a `Well` with a matching `WellLateral` accepts a branch other than `1`.
    """

    skin: Number = 0.0
    """
    Dimensionless skin factor. Deck `COMPDAT` has no direct skin item in
    the base keyword, hence this is carried for use by `WPIMULT`/manual skin
    workflows; harmless default.
    """

    wellbore_radius: Number = 0.25
    """Perforation radius."""

    status: CompletionStatus = CompletionStatus.OPEN
    """See `CompletionStatus`."""

    schedule_status: WellStatus = WellStatus.ACTIVE
    """
    See `WellStatus`. Independent of `status`: a perforation added by a
    `COMPDAT` record later in the schedule can be `WellStatus.PENDING`
    while every already-active sibling perforation on the same well is
    `ACTIVE`, and a `WellStatus.PENDING` perforation can still carry
    `CompletionStatus.SHUT` for when it does activate.
    """

    saturation_region: Integer | None = None

    connection_factor_override: Number | None = None
    """
    Deck `COMPDAT` item 8 (`CF`). When present, wells indices computation uses this
    directly instead of computing a Peaceman/equivalent-radius well index.
    """

    permeability_thickness: Number | None = None
    """
    Deck `COMPDAT` `kh`: the permeability times thickness of the connection. When present it
    replaces the value worked out from the cell permeability, the connection length and
    net-to-gross, and is used as it stands, so neither net-to-gross nor partial penetration
    scales it. `None` to work it out from the grid.
    """

    pressure_equivalent_radius: Number | None = None
    """
    Deck `COMPDAT` pressure equivalent radius, the radius at which the cell pressure equals the
    flowing pressure around the well. When present it replaces the one worked out from the cell
    size and permeability (Peaceman's). `None` to work it out from the grid.
    """

    connection_factor_multiplier: Number | None = None
    """
    Deck `WPIMULT`. Scales the computed well index rather than replacing
    it. Applied after `connection_factor_override`, if that's also set,
    though the two would not normally both be present on one perforation.
    """

    direction: Orientation | None = None
    """
    `bores.typing.Orientation` (`X`/`Y`/`Z`/`UNSET`). `None` means
    `wells.indices` resolves a direction. Peaceman's formula assumes a
    wellbore aligned with a principal permeability axis, which an
    arbitrary trajectory azimuth generally isn't, so a completion given
    by `top_md`/`bottom_md`, whose cells are found along the trajectory,
    resolves through the isotropic equivalent-radius well index and
    cannot have a direction. One whose `cell_index` a deck gives can.
    """

    partial_penetration_fraction: Number | None = None
    """
    **Not to be set by the user.** 

    Populated during perforation indices computation (overlap-length /
    cell-thickness ratio). `None` on a freshly constructed `Perforation` is
    the correct/expected state. Validated: if set, must be in `(0, 1]`.
    """

    cell_index: Integer | None = None
    """
    **Not to be set by the user.**

    The grid cell this completion connects to, when that is already
    exact and known upfront (a single-layer structured-grid connection,
    such as one `COMPDAT` record with `k1 == k2`). `wells.indices`
    resolves straight to this cell instead of re-deriving it from
    geometry, which a horizontal or multi-segment well's completions
    otherwise cannot do reliably: several completions on the same well
    often share a true vertical depth, and measured depth on its own
    carries no lateral position to search with. `None` means the cell
    is derived geometrically instead.
    """

    def __attrs_post_init__(self) -> None:
        has_tvd = self.top_depth is not None or self.bottom_depth is not None
        has_md = self.top_md is not None or self.bottom_md is not None
        if not has_tvd and not has_md:
            raise ValidationError(
                "Give `top_depth`/`bottom_depth`, `top_md`/`bottom_md`, or both."
            )
        if (self.top_depth is None) != (self.bottom_depth is None):
            raise ValidationError("`top_depth` and `bottom_depth` must be given together.")
        if self.top_depth is not None and self.bottom_depth < self.top_depth:  # type: ignore[operator]
            raise ValidationError(
                f"`bottom_depth` ({self.bottom_depth}) must be >= `top_depth` ({self.top_depth})."
            )
        if (self.top_md is None) != (self.bottom_md is None):
            raise ValidationError("`top_md` and `bottom_md` must be given together.")
        if self.top_md is not None and self.bottom_md < self.top_md:  # type: ignore[operator]
            raise ValidationError(
                f"`bottom_md` ({self.bottom_md}) must be >= `top_md` ({self.top_md})."
            )
        if self.direction is not None and has_md and self.cell_index is None:
            raise ValidationError(
                "`direction` has no effect on a completion given by `top_md`/`bottom_md`, whose "
                "cells are found along the trajectory. That always resolves through the "
                "isotropic equivalent-radius well index instead of Peaceman's formula."
            )
        if self.branch < 1:
            raise ValidationError(f"`branch` must be 1 or more; got {self.branch}.")
        if self.branch > 1 and not has_md:
            raise ValidationError(
                "A perforation on a lateral needs `top_md`/`bottom_md`, since its branch is "
                "described by measured depth."
            )
        if self.wellbore_radius <= 0:
            raise ValidationError("`wellbore_radius` must be positive.")
        if self.connection_factor_override is not None and (self.connection_factor_override <= 0):
            raise ValidationError("`connection_factor_override` must be positive.")
        if self.permeability_thickness is not None and self.permeability_thickness <= 0:
            raise ValidationError("`permeability_thickness` must be positive.")
        if self.pressure_equivalent_radius is not None and self.pressure_equivalent_radius <= 0:
            raise ValidationError("`pressure_equivalent_radius` must be positive.")
        if self.partial_penetration_fraction is not None and not (
            0 < self.partial_penetration_fraction <= 1
        ):
            raise ValidationError(
                "`partial_penetration_fraction` must be in (0, 1]; got "
                f"{self.partial_penetration_fraction}."
            )
        if self.cell_index is not None and self.cell_index < 0:
            raise ValidationError(f"`cell_index` must be >= 0; got {self.cell_index}.")

    @property
    def is_point_perforation(self) -> bool:
        """Returns `True` if the given interval (measured depth, if given, else true
        vertical depth) has zero length."""
        if self.top_md is not None:
            return self.top_md == self.bottom_md
        return self.top_depth == self.bottom_depth

    @property
    def is_active(self) -> bool:
        """Returns `True` if `schedule_status is WellStatus.ACTIVE`."""
        return self.schedule_status is WellStatus.ACTIVE

    @property
    def length(self) -> Number:
        """
        Returns `bottom_md - top_md` if measured depth is given, else `bottom_depth
        - top_depth`. Zero for a point perforation. Measured-depth length,
        when given, is not a true-vertical-depth length; along a
        horizontal section these differ substantially.
        """
        if self.top_md is not None:
            return self.bottom_md - self.top_md  # type: ignore[operator]
        return self.bottom_depth - self.top_depth  # type: ignore[operator]


def convert_perforation(
    perforation: Perforation, /, *, length_factor: Number, connection_factor: Number
) -> Perforation:
    """
    Returns a copy of `perforation` with its dimensioned fields rescaled.

    :param perforation: The perforation to convert.
    :param length_factor: Factor from the current length unit to the target one. Applied to the
        depths, measured depths and wellbore radius.
    :param connection_factor: Factor from the current connection-factor unit (permeability times
        length) to the target one. Applied to `connection_factor_override` and
        `permeability_thickness`.
    :returns: The converted perforation.
    """
    return attrs.evolve(
        perforation,
        top_depth=scale(perforation.top_depth, length_factor),
        bottom_depth=scale(perforation.bottom_depth, length_factor),
        center_depth=scale(perforation.center_depth, length_factor),
        top_md=scale(perforation.top_md, length_factor),
        bottom_md=scale(perforation.bottom_md, length_factor),
        wellbore_radius=scale(perforation.wellbore_radius, length_factor),
        connection_factor_override=scale(
            perforation.connection_factor_override, connection_factor
        ),
        permeability_thickness=scale(perforation.permeability_thickness, connection_factor),
        pressure_equivalent_radius=scale(perforation.pressure_equivalent_radius, length_factor),
    )


@attrs.frozen(kw_only=True, slots=True)
class Well:
    """Static well identity and configuration."""

    name: str
    """Unique identifier, deck `WELSPECS` item 1."""

    well_type: WellType
    """The well's production or injection classification."""

    surface_location: tuple[Number, Number] = attrs.field(converter=tuple)  # type: ignore
    """
    `(x, y)` in `Grid` coordinate units - the wellhead location,
    regardless of whether the well is vertical or has a `trajectory`.
    """

    reference_depth: Number
    """BHP/THP reporting datum, deck `WELSPECS` item 5."""

    perforations: tuple[Perforation, ...] = attrs.field(converter=tuple)
    """
    Each with `top_depth`/`bottom_depth` set if `trajectory` is `None`,
    or `top_md`/`bottom_md` set if it isn't (both may be set either way).

    Must not be empty. 
    """

    trajectory: WellTrajectory | None = None
    """
    Deviation survey. 

    **`None`** (default): a vertical well at `surface_location`, and every
    entry in `perforations` must have `top_depth`/`bottom_depth` set. 
    
    **Set**: a deviated/horizontal well, and every entry in `perforations`
    must have `top_md`/`bottom_md` set instead.
    """

    laterals: tuple[WellLateral, ...] = attrs.field(default=(), converter=tuple)
    """
    The branches that leave the main bore or one another, each with its own `trajectory`. Needs a
    main-bore `trajectory`. A perforation is on the branch given by its `branch`.
    """
    preferred_phase: FluidPhase | None = None
    """
    Deck `WELSPECS` item 6. `None` allowed for manual construction where
    it's not yet decided.
    """

    group: str | None = None
    """
    Deck `WELSPECS` item 2. `None` if ungrouped.
    """

    pvt_region: Integer | None = None
    """PVT region number used to select the well's fluid-property table."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system used by the well's deck values."""

    open_status: CompletionStatus = CompletionStatus.OPEN
    """
    The well's own open, shut or stopped flag. A shut well flows nothing, whatever the status of
    its connections, and keeps them as they are for when it is opened again. A stopped well flows
    nothing at the surface, but see `CompletionStatus.STOP`. Independent of
    `schedule_status`: a well can be `ACTIVE` and shut, or `PENDING` and already shut for when
    it comes online. See `CompletionStatus`.
    """

    schedule_status: WellStatus = WellStatus.ACTIVE
    """
    See `WellStatus`. Under the load-once roster architecture, `Wells.from_deck`
    constructs every well the schedule will ever introduce up front; a well
    whose `WELSPECS` hasn't been reached yet by the schedule clock is
    `WellStatus.PENDING`, and is flipped to `ACTIVE` in place once it is.
    A `Well` built directly (not via schedule loading) defaults to `ACTIVE`,
    matching current/pre-schedule-aware behavior.
    """

    metadata: typing.Mapping[str, typing.Any] | None = None
    """Free-form, mirrors `Grid.metadata`."""

    d_factor: Number | None = None
    """Non-Darcy flow coefficient, deck `WDFAC`. `None` if not set."""

    drainage_radius: Number | None = None
    """
    Radius of the well's drainage area, deck `WELSPECS` drainage radius, used to work out the
    well's productivity index. `None` when the deck leaves it to the equivalent radius.
    """

    allows_crossflow: Boolean = True
    """
    Whether this well's connections may flow in the opposite direction to the well, for example
    a producer's connection taking fluid from the wellbore into the formation. Deck `WELSPECS`
    item 11, which defaults to `YES`. Reverse flow is not modelled yet, so well resolution gives
    a reversed connection zero flow whatever this is set to.
    """

    shut_in_status: CompletionStatus = attrs.field(
        default=CompletionStatus.SHUT,
        validator=attrs.validators.in_((CompletionStatus.SHUT, CompletionStatus.STOP)),
    )
    """
    What the well becomes when the run closes it itself, for an economic limit: `SHUT`, or
    `STOP`, which leaves its connections open to the wellbore, so a well that allows crossflow
    still carries fluid between the layers. Deck `WELSPECS` item 9. A schedule's own `WELOPEN`
    and well controls say what they do and are not changed by this.
    """

    def __attrs_post_init__(self) -> None:
        if not self.name:
            raise ValidationError("`name` must be a non-empty string.")
        if not self.perforations:
            raise ValidationError(f"Well {self.name!r} must have at least one perforation.")
        if self.drainage_radius is not None and self.drainage_radius <= 0:
            raise ValidationError(f"Well {self.name!r}: `drainage_radius` must be positive.")

        if self.laterals and self.trajectory is None:
            raise ValidationError(
                f"Well {self.name!r} has `laterals` but no `trajectory` for its main bore."
            )
        if self.trajectory is not None:
            if not all(perforation.top_md is not None for perforation in self.perforations):
                raise ValidationError(
                    f"Well {self.name!r} has a `trajectory`; every entry in `perforations` "
                    "must have `top_md`/`bottom_md` set."
                )
            self.validate_branches()
            for perforation in self.perforations:
                assert perforation.top_md is not None and perforation.bottom_md is not None
                branch_trajectory = self.get_trajectory(perforation.branch)
                if not branch_trajectory.has_horizontal_position:
                    # The path runs through the nodes of deck segments. A node is a point on the
                    # bore that takes in the connections nearest to it, so a connection may reach
                    # past the last node, or start before the node its branch leaves from.
                    continue
                if not (
                    branch_trajectory.top_measured_depth
                    <= perforation.top_md
                    <= perforation.bottom_md
                    <= branch_trajectory.bottom_measured_depth
                ):
                    raise ValidationError(
                        f"Perforation measured-depth range "
                        f"[{perforation.top_md}, {perforation.bottom_md}] falls "
                        f"outside branch {perforation.branch} of well {self.name!r}, whose "
                        f"trajectory range is [{branch_trajectory.top_measured_depth}, "
                        f"{branch_trajectory.bottom_measured_depth}]."
                    )
        else:
            if not all(perforation.top_depth is not None for perforation in self.perforations):
                raise ValidationError(
                    f"Well {self.name!r} has no `trajectory`; every entry in `perforations` "
                    "must have `top_depth`/`bottom_depth` set. Set `trajectory` to use "
                    "`top_md`/`bottom_md` instead."
                )

    def validate_branches(self) -> None:
        """
        Checks that the branches form a tree and that every perforation is on one of them.

        :raises ValidationError: If a branch number repeats, a lateral leaves a branch that does
            not exist or leaves itself through a loop, a junction lies outside its parent's
            trajectory, or a perforation is on a branch that does not exist.
        """
        parents: dict[Integer, Integer] = {}
        for lateral in self.laterals:
            if lateral.branch in parents:
                raise ValidationError(
                    f"Well {self.name!r} has two laterals numbered branch {lateral.branch}."
                )
            parents[lateral.branch] = lateral.parent_branch

        for branch, parent in parents.items():
            if parent != 1 and parent not in parents:
                raise ValidationError(
                    f"Branch {branch} of well {self.name!r} leaves branch {parent}, which "
                    "does not exist."
                )
            seen = {branch}
            while parent != 1:
                if parent in seen:
                    raise ValidationError(
                        f"The branches of well {self.name!r} form a loop through branch {parent}."
                    )
                seen.add(parent)
                parent = parents[parent]

        for lateral in self.laterals:
            parent_trajectory = self.get_trajectory(lateral.parent_branch)
            if not (
                parent_trajectory.top_measured_depth
                <= lateral.junction_measured_depth
                <= parent_trajectory.bottom_measured_depth
            ):
                raise ValidationError(
                    f"Branch {lateral.branch} of well {self.name!r} leaves branch "
                    f"{lateral.parent_branch} at measured depth "
                    f"{lateral.junction_measured_depth}, outside its trajectory range "
                    f"[{parent_trajectory.top_measured_depth}, "
                    f"{parent_trajectory.bottom_measured_depth}]."
                )

        known = {1, *parents}
        for perforation in self.perforations:
            if perforation.branch not in known:
                raise ValidationError(
                    f"A perforation of well {self.name!r} is on branch {perforation.branch}, "
                    f"which the well does not have; it has branches {sorted(known)}."
                )

    def get_trajectory(self, branch: Integer = 1) -> WellTrajectory:
        """
        Returns the trajectory of a branch.

        :param branch: The branch number, `1` for the main bore.
        :returns: That branch's trajectory.
        :raises ValidationError: If the well has no trajectory for that branch.
        """
        if branch == 1:
            if self.trajectory is None:
                raise ValidationError(f"Well {self.name!r} has no `trajectory`.")
            return self.trajectory
        for lateral in self.laterals:
            if lateral.branch == branch:
                return lateral.trajectory
        raise ValidationError(f"Well {self.name!r} has no branch {branch}.")

    @property
    def is_injector(self) -> bool:
        """Returns `True` if `well_type is WellType.INJECTOR`."""
        return self.well_type is WellType.INJECTOR

    @property
    def is_producer(self) -> bool:
        """Returns `True` if `well_type is WellType.PRODUCER`."""
        return self.well_type is WellType.PRODUCER

    @property
    def n_perforations(self) -> int:
        """Returns the total perforation count, including any with `CompletionStatus.SHUT`."""
        return len(self.perforations)

    @property
    def open_perforations(self) -> tuple[Perforation, ...]:
        """Perforations with `CompletionStatus.OPEN` only."""
        return tuple(
            perforation
            for perforation in self.perforations
            if perforation.status is CompletionStatus.OPEN
        )

    @property
    def active_perforations(self) -> tuple[Perforation, ...]:
        """Perforations with `WellStatus.ACTIVE` only."""
        return tuple(
            perforation
            for perforation in self.perforations
            if perforation.schedule_status is WellStatus.ACTIVE
        )

    @property
    def is_active(self) -> bool:
        """Returns `True` if `schedule_status is WellStatus.ACTIVE`."""
        return self.schedule_status is WellStatus.ACTIVE

    @property
    def is_open(self) -> bool:
        """Returns `True` if `open_status is CompletionStatus.OPEN`."""
        return self.open_status is CompletionStatus.OPEN

    @property
    def min_perforation_depth(self) -> Number:
        """Returns shallowest true vertical depth across all perforations (open or shut)."""
        if self.trajectory is not None and self.trajectory.has_horizontal_position:
            return min(
                self.get_trajectory(perforation.branch).position_at(perforation.top_md)[2]  # type: ignore[arg-type]
                for perforation in self.perforations
            )
        return min(perforation.top_depth for perforation in self.perforations)  # type: ignore[union-attr]

    @property
    def max_perforation_depth(self) -> Number:
        """Returns deepest true vertical depth across all perforations (open or shut)."""
        if self.trajectory is not None and self.trajectory.has_horizontal_position:
            return max(
                self.get_trajectory(perforation.branch).position_at(perforation.bottom_md)[2]  # type: ignore[arg-type]
                for perforation in self.perforations
            )
        return max(perforation.bottom_depth for perforation in self.perforations)  # type: ignore[union-attr]

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `Well` with all dimensioned fields converted to *target*.

        :param target: Target `UnitSystem`.
        :param table: Optional explicit `UnitConversionTable` override,
            same as every other `.convert()` in this codebase.
        :returns: New `Well` in `target` units, or `self` if already there.
        """
        if self.unit_system == target:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        length_factor = factors["length"]
        connection_factor = factors["permeability"] * length_factor
        trajectory = self.trajectory.scaled(length_factor) if self.trajectory is not None else None
        laterals = tuple(
            attrs.evolve(
                lateral,
                junction_measured_depth=scale(lateral.junction_measured_depth, length_factor),
                trajectory=lateral.trajectory.scaled(length_factor),
            )
            for lateral in self.laterals
        )
        perforations = tuple(
            convert_perforation(
                perforation, length_factor=length_factor, connection_factor=connection_factor
            )
            for perforation in self.perforations
        )
        return attrs.evolve(
            self,
            surface_location=(
                scale(self.surface_location[0], length_factor),
                scale(self.surface_location[1], length_factor),
            ),
            reference_depth=scale(self.reference_depth, length_factor),
            perforations=perforations,
            trajectory=trajectory,
            laterals=laterals,
            d_factor=scale(self.d_factor, 1.0 / factors["gas_surface_rate"]),
            drainage_radius=scale(self.drainage_radius, length_factor),
            unit_system=target,
        )


class Wells:
    """Name-keyed container of `Well` objects"""

    __slots__ = ("unit_system", "wells")

    def __init__(
        self,
        wells: typing.Mapping[str, Well] | typing.Sequence[Well],
        unit_system: UnitSystem | None = None,
    ) -> None:
        """
        Creates the collection from a sequence of `Well`s or a mapping from well name to `Well`.

        :param wells: Sequence of `Well`s or a mapping from well name to `Well`.
        :param unit_system: Target unit system for every well. None
            requires all wells to already share the same unit system.
        :raises ValidationError: If wells is empty, any key doesn't match
            its value's `Well.name`, or (unit_system is None) the wells
            don't all share one unit system.
        """
        if not wells:
            raise ValidationError("`wells` must contain at least one entry.")

        if isinstance(wells, Mapping):
            mismatched = {key: well.name for key, well in wells.items() if key != well.name}
            if mismatched:
                raise ValidationError(
                    f"`wells` dict keys must match `Well.name`; mismatches "
                    f"(key -> well.name): {mismatched}."
                )
            all_wells = wells
        else:
            all_wells = {well.name: well for well in wells}

        if unit_system is None:
            unit_systems = {well.unit_system for well in all_wells.values()}
            if len(unit_systems) > 1:
                raise ValidationError(
                    "All wells must share the same unit system when "
                    "`unit_system` is not explicitly provided. Found: "
                    f"{sorted(unit_system.value for unit_system in unit_systems)}."
                )
            unit_system = unit_systems.pop()
            all_wells = dict(all_wells)
        else:
            all_wells = {
                name: well if well.unit_system == unit_system else well.convert(unit_system)
                for name, well in all_wells.items()
            }

        self.wells = all_wells
        self.unit_system = unit_system

    def get(self, name: str) -> Well:
        """
        Retrieves a registered `Well` by name.

        :param name: `Well` name.
        :returns: `Well` for that well.
        :raises KeyError: If no well with that name exists.
        """
        well = self.wells.get(name)
        if well is None:
            raise KeyError(f"No well named {name!r}. Available: {sorted(self.wells)}.")
        return well

    def add(self, well: Well) -> None:
        """
        Adds a new `Well` to the container. If a well with the same name already exists, it is replaced.

        :param well: `Well` to add.
        """
        if well.unit_system != self.unit_system:
            raise ValidationError(
                f"`Well` {well.name!r} has unit system {well.unit_system}, expected {self.unit_system}."
            )
        self.wells[well.name] = well

    def set(self, name: str, well: Well) -> None:
        """
        Sets an existing `Well` in the container by name. The name must match the `Well.name`.

        :param name: Name of the well to set.
        :param well: `Well` to set.
        """
        if name != well.name:
            raise ValidationError(
                f"Name mismatch: key {name!r} does not match Well.name {well.name!r}."
            )
        self.add(well)

    @property
    def names(self) -> tuple[str, ...]:
        """Returns all well names, in insertion order."""
        return tuple(self.wells.keys())

    @property
    def producers(self) -> tuple[Well, ...]:
        """Returns all wells with `well_type is WellType.PRODUCER`."""
        return tuple(well for well in self.wells.values() if well.well_type is WellType.PRODUCER)

    @property
    def injectors(self) -> tuple[Well, ...]:
        """Returns all wells with `well_type is WellType.INJECTOR`."""
        return tuple(well for well in self.wells.values() if well.well_type is WellType.INJECTOR)

    @property
    def active(self) -> tuple[Well, ...]:
        """Returns all wells with `schedule_status is WellStatus.ACTIVE`."""
        return tuple(well for well in self.wells.values() if well.is_active)

    @property
    def pending(self) -> tuple[Well, ...]:
        """Returns all wells with `schedule_status is WellStatus.PENDING`."""
        return tuple(well for well in self.wells.values() if not well.is_active)

    @classmethod
    def from_deck(cls, deck_file: DeckFile, *, grid: Grid, current_time: Number = 0) -> Self:
        """
        Loads the `Wells` object from a parsed `DeckFile`.

        :param deck_file: Parsed deck containing `WELSPECS`/`COMPDAT`/`WCONINJE`.
        :param grid: Grid built from the same deck.
        :param well_kwargs: Forwarded to `wells_from_records` and passed
            to the loaded `Well` instance.
        :returns: `Wells` for every well in the deck.
        """
        from bores.wells.deck import load_wells

        return typing.cast(Self, load_wells(deck_file, grid=grid, current_time=current_time))

    def __getitem__(self, name: str) -> Well:
        return self.get(name)

    def __setitem__(self, name: str, well: Well) -> None:
        self.set(name, well)

    def __iter__(self) -> typing.Iterator[str]:
        return iter(self.wells)

    def __len__(self) -> int:
        return len(self.wells)

    def __add__(self, other: Self | Well) -> Self:
        """
        Returns a new `Wells` object containing the union of this and *other*.

        :param other: Another `Wells` or a single `Well`.
        :returns: New `Wells` with all wells from both.
        :raises ValidationError: If any well names collide.
        """
        if isinstance(other, Well):
            other_wells = {other.name: other}
        elif isinstance(other, Wells):
            other_wells = other.wells
        else:
            raise TypeError(f"Cannot add {type(other).__name__} to `{type(self).__name__}`.")

        overlapping_names = set(self.wells) & set(other_wells)
        if overlapping_names:
            raise ValidationError(
                f"Cannot add `Well`s with overlapping names: {sorted(overlapping_names)}."
            )

        combined_wells = {**self.wells, **other_wells}
        return self.__class__(wells=combined_wells, unit_system=self.unit_system)

    def __iadd__(self, other: Self | Well) -> Self:
        """
        Returns in-place addition of another `Wells` or a single `Well`.

        :param other: Another `Wells` or a single `Well`.
        :returns: Self with wells from *other* added.
        :raises ValidationError: If any well names collide.
        """
        if isinstance(other, Well):
            other_wells = {other.name: other}
        elif isinstance(other, Wells):
            other_wells = other.wells
        else:
            raise TypeError(f"Cannot add {type(other).__name__} to `{type(self).__name__}`.")

        overlapping_names = set(self.wells) & set(other_wells)
        if overlapping_names:
            raise ValidationError(
                f"Cannot add `Well`s with overlapping names: {sorted(overlapping_names)}."
            )

        for name, well in other_wells.items():
            self.set(name, well)
        return self

    def __contains__(self, name: object) -> bool:
        return name in self.wells

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `Wells` object in the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `Wells` with every well converted to target.
        """
        if target == self.unit_system:
            return self

        table = resolve_unit_conversion_table(table)
        return self.__class__(
            wells={name: well.convert(target, table=table) for name, well in self.wells.items()},
            unit_system=target,
        )
