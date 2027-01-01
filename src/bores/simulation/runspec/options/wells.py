"""
How the wells of a run are solved: the options of the well pass, the way connection pressures are
spread across a well, and the unit constants a pass reads.

This module imports nothing from `bores.wells`, because `bores.wells` imports it. The two unit
constants `UnitFactors` reads are fetched from `bores.wells.hydraulics` when asked for.
"""

import enum
import math
import typing

import attrs
import numpy as np
from typing_extensions import Self

from bores.errors import ValidationError
from bores.types import Boolean, Integer, Number, UnitSystem
from bores.units import (
    UnitConversionTable,
    c,
    get_conversion_factors,
    get_minimum_valid_pressure,
)
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = [
    "DECK_CONNECTION_PRESSURE_MODE",
    "MINIMUM_WELL_TOLERANCE",
    "ConnectionPressureMode",
    "UnitFactors",
    "WellSolveOptions",
    "get_default_relaxed_well_convergence_tolerance",
    "get_default_well_convergence_tolerance",
]


MINIMUM_WELL_TOLERANCE = 1000.0 * float(np.finfo(np.float64).eps)
"""The tightest tolerance a well solve takes. A rate cannot be pinned down much tighter than
this, so a tighter one would only run every rate-controlled solve to its iteration limit."""


def get_default_well_convergence_tolerance() -> Number:
    """
    Returns the relative tolerance on a well's total rate that resolution aims for by default.

    :returns: `c.CONTROL_WELL_CONVERGENCE_TOLERANCE`.
    """
    return c.CONTROL_WELL_CONVERGENCE_TOLERANCE


def get_default_relaxed_well_convergence_tolerance(strict_tolerance: Number) -> Number:
    """
    Returns the looser relative tolerance on a well's total rate that is used late in a step.

    This is `c.CONTROL_RELAXED_WELL_CONVERGENCE_TOLERANCE`, raised if needed to the strict
    tolerance it goes with, so that the relaxed tolerance is never the tighter of the two.

    :param strict_tolerance: The strict tolerance of the same spec.
    :returns: The tolerance.
    """
    return max(c.CONTROL_RELAXED_WELL_CONVERGENCE_TOLERANCE, strict_tolerance)


class UnitFactors:
    """
    The unit-system constants a resolution pass reads, each worked out once for the pass.

    The constants are read as they are set at the time, so nothing is kept from one pass to the
    next: `resolve_wells` makes a new one every call.
    """

    def __init__(self) -> None:
        self._hydrostatic_divisors: dict[UnitSystem, Number] = {}
        """The hydrostatic divisor of each unit system asked for so far."""

        self._pressures_per_density_and_depth: dict[UnitSystem, Number] = {}
        """The pressure of a unit column of unit density of each unit system asked for so far."""

    def get_hydrostatic_divisor(self, *, unit_system: UnitSystem) -> Number:
        """
        Gives the divisor that turns density times gravity times length into a pressure.

        :param unit_system: The unit system the column is in.
        :returns: The divisor, as `get_hydrostatic_divisor` gives it.
        """
        from bores.wells.hydraulics.base import get_hydrostatic_divisor

        if unit_system not in self._hydrostatic_divisors:
            self._hydrostatic_divisors[unit_system] = get_hydrostatic_divisor(unit_system)
        return self._hydrostatic_divisors[unit_system]

    def get_pressure_per_density_and_depth(self, *, unit_system: UnitSystem) -> Number:
        """
        Gives the pressure of a column of density one and length one.

        :param unit_system: The unit system of the depths and densities.
        :returns: The pressure, as `get_pressure_per_density_and_depth` gives it.
        """
        from bores.wells.hydraulics.hydrostatic import get_pressure_per_density_and_depth

        if unit_system not in self._pressures_per_density_and_depth:
            self._pressures_per_density_and_depth[unit_system] = (
                get_pressure_per_density_and_depth(unit_system)
            )
        return self._pressures_per_density_and_depth[unit_system]


class ConnectionPressureMode(enum.Enum):
    """
    How a well's per-connection flowing pressure is derived when it has
    no `WellBoreModel`/`VFPTable` assigned.

    Only affects the connection-to-connection distribution below a
    well's reference depth. A well with no hydraulics model still can't
    resolve a THP control mode, a `THPLimit`, or THP reporting so those
    always require one, regardless of this setting.
    """

    HYDRAULIC = "hydraulic"
    """
    Require a real `WellBoreModel` for any well whose connections need pressure distributed
    across them. A VFP table relates BHP to THP at its datum only, so it can't distribute
    pressure; a well with only one raises, asking for another mode. The rigorous default.
    """

    HYDROSTATIC = "hydrostatic"
    """
    Distribute pressure across connections by the weight of the fluid between them, with no
    friction, working outward from the well's reference depth. The fluid in each segment is
    the commingled mixture of every connection beneath it: its total mass rate over its total
    volume rate, at the pressure in the wellbore, where gas has expanded and more of it has come
    out of the oil than in the cells (at the conditions of the cells if the PVT has no gas or no
    water table). A well flowing nothing uses the saturation-weighted density of the reservoir
    fluid at those connections. This is the usual choice for a well
    with a VFP table, and the simplest one that still keeps the pressure difference between
    connections.
    """

    UNIFORM_BHP = "uniform_bhp"
    """
    Apply the reference pressure unchanged at every connection, with
    no hydrostatic or friction correction between them. Matches how a
    simulator with no hydraulics model assigned treats a well's
    connections when nothing else is available.
    """

    HELD_HEADS = "held_heads"
    """
    Apply the reference pressure unchanged at every connection of every well, one with a
    `WellBoreModel` included, whose model still gives its tubing head pressure. The solver sets
    it after it has taken each well's column out of the connection pressures, as heads it holds
    over a step. A case's spec cannot ask for it: `validate` refuses it.
    """


DECK_CONNECTION_PRESSURE_MODE = ConnectionPressureMode.HYDROSTATIC
"""
The `connection_pressure_mode` of wells with no tubing model in a run that follows a deck's
conventions (see `RunSpec.deck_defaults`).
"""


def to_connection_pressure_mode(value: ConnectionPressureMode | str) -> ConnectionPressureMode:
    """
    Reads a connection pressure mode given as itself or as its name.

    :param value: A `ConnectionPressureMode`, or its value such as `"hydrostatic"`.
    :returns: The mode.
    :raises ValidationError: If there is no mode of that name.
    """
    try:
        return ConnectionPressureMode(value)
    except ValueError:
        names = ", ".join(
            repr(mode.value)
            for mode in ConnectionPressureMode
            if mode is not ConnectionPressureMode.HELD_HEADS
        )
        raise ValidationError(
            f"`connection_pressure_mode` is {value!r}; use one of {names} or a "
            "`ConnectionPressureMode`."
        ) from None


@attrs.frozen(kw_only=True, slots=True)
class WellSolveOptions:
    """The iteration limits, tolerances and bounds with which the wells of a run are solved."""

    maximum_well_iterations: Integer = attrs.field(
        factory=lambda: c.CONTROL_MAXIMUM_WELL_ITERATIONS
    )
    """
    The most fixed-point iterations of one well solve, which reconcile the flowing pressure of
    each connection with its rate at a fixed bottom-hole pressure (`MXWSIT` in a deck, which can
    only raise it).
    """

    well_convergence_tolerance: Number = attrs.field(
        factory=get_default_well_convergence_tolerance
    )
    """
    The strict tolerance of a well solve, relative to the well's total rate, for both the
    fixed-point iteration and the search for the reference pressure that meets a rate target. At
    least `MINIMUM_WELL_TOLERANCE`.
    """

    relaxed_well_convergence_tolerance: Number = attrs.field(
        default=attrs.Factory(
            lambda self: get_default_relaxed_well_convergence_tolerance(
                self.well_convergence_tolerance
            ),
            takes_self=True,
        )
    )
    """
    The looser tolerance of a well solve, in the same terms. A Newton loop uses it from iteration
    `NewtonOptions.strict_well_newton_iterations` on, and a well that does not settle at the strict
    tolerance is solved once more with it before the well is given up.
    """

    maximum_well_pressure_iterations: Integer = attrs.field(
        factory=lambda: c.CONTROL_MAXIMUM_WELL_PRESSURE_ITERATIONS
    )
    """
    The most bisection iterations of the search for the bottom-hole pressure that meets a rate
    target (`MXWPIT` in a deck, which can only raise it).
    """

    enforce_economic_limits: Boolean = attrs.field(default=True)
    """
    Whether a well's `WECON` limits and its group's `GECON` limits are checked and acted on. Turn
    off while a solver is still iterating, so that unconverged pressures neither shut a well nor
    cut a group's target, and check once on the converged state. With it off, an
    `economic_shutins` flag already set is left as it is.
    """

    parallel_chunk_size: Integer = attrs.field(default=0)
    """
    How many wells a thread takes at a time when the compiled pass spreads wells across threads.
    `0` gives every thread one equal block of wells up front. A small number lets a thread that
    finishes early take more wells, which balances wells that cost very different amounts, at the
    price of scheduling each chunk as a task of its own.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """
    The unit system of the pressure-valued options (`producer_bhp_floor`), and the one the radial
    flow constant is taken in.
    """

    producer_bhp_floor: Number = attrs.field(
        default=attrs.Factory(
            lambda self: get_minimum_valid_pressure(self.unit_system), takes_self=True
        )
    )
    """
    The lowest bottom-hole pressure a producer is held to, in `unit_system`. Defaults to the
    lowest valid pressure.
    """

    injector_bhp_bracket_multiplier: Number = attrs.field(
        factory=lambda: c.CONTROL_INJECTOR_BHP_BRACKET_MULTIPLIER
    )
    """
    The multiple of the highest connected-cell pressure that bounds from above the search for the
    bottom-hole pressure that gives an injector its rate target. It must exceed 1. A search that
    does not find the target inside the bracket answers with the closest bound it reached.
    """

    group_rate_cutback_factor: Number = attrs.field(
        factory=lambda: c.CONTROL_GROUP_RATE_CUTBACK_FACTOR
    )
    """
    The factor a group's target rate is multiplied by, per call, when a `GECON` limit with
    `WorkoverAction.RATE` is breached. It lies strictly between 0 and 1.
    """

    retire_short_group_members: Boolean = attrs.field(default=True)
    """
    Whether a group member that delivers less than its target stops being given a share of the
    group's shortfall for the rest of that redistribution, and keeps the target it delivers.
    """

    connection_pressure_mode: ConnectionPressureMode = attrs.field(
        default=ConnectionPressureMode.HYDRAULIC, converter=to_connection_pressure_mode
    )
    """
    How to distribute pressure across the connections of a well with no `WellBoreModel`. The name
    of a mode, such as `"hydrostatic"`, is taken too.
    """

    unit_factors: UnitFactors | None = attrs.field(default=None, eq=False, repr=False)
    """
    The unit-system constants of the pass being resolved, which `resolve_wells` fills in. Left out,
    a solver reads them again each time it needs them. It plays no part in what two sets of
    options equal.
    """

    @property
    def radial_flow_constant(self) -> Number:
        """
        Returns `c.RADIAL_FLOW_CONSTANT_<unit_system>` - multiplies a well index
        (`compute_peaceman_well_index`'s own units, which have no 2*pi
        built in) times mobility times drawdown to get a real
        reservoir-condition rate in this spec's own `unit_system`.
        Derived, not stored, so it always matches `unit_system` without
        needing to be recomputed by `convert()`.
        """
        return typing.cast(Number, getattr(c, f"RADIAL_FLOW_CONSTANT_{self.unit_system.name}"))

    def __attrs_post_init__(self) -> None:
        if self.maximum_well_iterations < 1:
            raise ValidationError(
                f"`maximum_well_iterations` must be >= 1; got {self.maximum_well_iterations}."
            )

        # `nan` passes here and is reported by `validate` with the other unusable numbers
        if self.well_convergence_tolerance < MINIMUM_WELL_TOLERANCE:
            raise ValidationError(
                f"`well_convergence_tolerance` must be at least {MINIMUM_WELL_TOLERANCE:.3g}, the "
                f"rounding noise of a well solve; got {self.well_convergence_tolerance}."
            )

        if self.relaxed_well_convergence_tolerance < self.well_convergence_tolerance:
            raise ValidationError(
                "`relaxed_well_convergence_tolerance` must not be below "
                f"`well_convergence_tolerance`; got {self.relaxed_well_convergence_tolerance} "
                f"against {self.well_convergence_tolerance}."
            )

        if self.maximum_well_pressure_iterations < 1:
            raise ValidationError(
                f"`maximum_well_pressure_iterations` must be >= 1; got {self.maximum_well_pressure_iterations}."
            )

        if self.producer_bhp_floor <= 0:
            raise ValidationError(
                f"`producer_bhp_floor` must be positive; got {self.producer_bhp_floor}."
            )

        if self.injector_bhp_bracket_multiplier <= 1.0:
            raise ValidationError(
                "`injector_bhp_bracket_multiplier` must be > 1.0; got "
                f"{self.injector_bhp_bracket_multiplier}."
            )

        if not (0.0 < self.group_rate_cutback_factor < 1.0):
            raise ValidationError(
                "`group_rate_cutback_factor` must be strictly between 0.0 "
                f"and 1.0; got {self.group_rate_cutback_factor}."
            )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that every setting holds a value the run can use.

        The constructor already refuses a value below or above its range. This adds what it lets
        through: values that are not finite, counts that are not whole numbers, a rate tolerance
        that accepts any rate, and settings of the wrong kind.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for name, minimum in (
            ("maximum_well_iterations", 1),
            ("maximum_well_pressure_iterations", 1),
            ("parallel_chunk_size", 0),
        ):
            value = getattr(self, name)
            report.require(
                isinstance(value, (int, np.integer)) and value >= minimum,
                source=self,
                message=f"`{name}` must be a whole number >= {minimum}; got {value!r}.",
            )

        # At a relative tolerance of 1, a rate of zero would meet any target
        for name in ("well_convergence_tolerance", "relaxed_well_convergence_tolerance"):
            value = getattr(self, name)
            report.require(
                0.0 < value < 1.0,
                source=self,
                message=f"`{name}` must be strictly between 0 and 1; got {value!r}.",
            )

        report.require(
            isinstance(self.retire_short_group_members, (bool, np.bool_)),
            source=self,
            message=(
                "`retire_short_group_members` must be a boolean; got "
                f"{self.retire_short_group_members!r}."
            ),
        )

        for name in ("producer_bhp_floor", "injector_bhp_bracket_multiplier"):
            value = getattr(self, name)
            report.require(
                math.isfinite(value),
                source=self,
                message=f"`{name}` must be finite; got {value!r}.",
            )

        report.require(
            self.connection_pressure_mode != ConnectionPressureMode.HELD_HEADS,
            source=self,
            message=(
                "`connection_pressure_mode` cannot be `HELD_HEADS`, which only the solver sets "
                "for the heads it holds."
            ),
        )
        for name, kind, description in (
            ("unit_system", UnitSystem, "a `UnitSystem`"),
            ("enforce_economic_limits", (bool, np.bool_), "`True` or `False`"),
        ):
            value = getattr(self, name)
            report.require(
                isinstance(value, kind),
                source=self,
                message=f"`{name}` must be {description}; got {value!r}.",
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `WellSolveOptions` with pressure-valued limits rescaled
        to *target*.

        `producer_bhp_floor` is converted using the pressure factor for the
        source and target unit systems. Iteration limits, tolerances, and
        dimensionless multipliers are copied unchanged.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `WellSolveOptions` in *target* units.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        return attrs.evolve(
            self,
            producer_bhp_floor=scale(self.producer_bhp_floor, factors["pressure"]),
            unit_system=target,
        )
