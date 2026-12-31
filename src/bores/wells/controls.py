"""Well control targets and secondary limits."""

import enum
import threading
import typing

import attrs
import numpy as np
from typing_extensions import Self

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.serde.base import Serializable
from bores.serde.registry import make_serializable_type_registrar
from bores.types import FluidPhase, Integer, Number, UnitConversionTable, UnitSystem
from bores.units import get_conversion_factors, resolve_unit_conversion_table
from bores.utils import scale

__all__ = [
    "BHPLimit",
    "DrawdownLimit",
    "EconomicLimit",
    "EconomicQuantity",
    "InjectorControl",
    "InjectorControlMode",
    "Limit",
    "LimitKind",
    "ProducerControl",
    "ProducerControlMode",
    "RateLimit",
    "RateQuantity",
    "ReservedLimit",
    "THPLimit",
    "WellControl",
    "WellControls",
    "WellTargetMode",
    "WorkoverAction",
]


class RateQuantity(enum.Enum):
    """What a `RateLimit`, or a rate-mode control target, is measured in."""

    OIL = "oil"
    """Surface oil production or injection rate."""

    WATER = "water"
    """Surface water production or injection rate."""

    GAS = "gas"
    """Surface gas production or injection rate."""

    LIQUID = "liquid"
    """Combined surface oil and water rate."""

    RESERVOIR = "reservoir"
    """Reservoir-volume production or injection rate."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class EconomicQuantity(enum.Enum):
    """What an `EconomicLimit` measures."""

    WATER_CUT = "water_cut"
    """The fraction of produced liquid that is water."""

    GOR = "gor"
    """The ratio of produced gas to produced oil."""

    WATER_GAS_RATIO = "wgr"
    """The ratio of produced water to produced gas."""

    OIL_RATE = "oil_rate"
    """The surface oil production rate, bounded from above."""

    GAS_RATE = "gas_rate"
    """The surface gas production rate, bounded from above."""

    LIQUID_INJECTION_RATE = "liquid_injection_rate"
    """The surface rate of an injector of oil or water, bounded from below (deck `WECONINJ`)."""

    GAS_INJECTION_RATE = "gas_injection_rate"
    """The surface rate of an injector of gas, bounded from below (deck `WECONINJ`)."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class WorkoverAction(enum.Enum):
    """What to do once an `EconomicLimit` is breached (deck `WECON`/`GECON` item 6)."""

    NONE = "none"
    """No workover action configured. `GECON`'s own default. The limit is tracked but not enforced."""

    WELL = "well"
    """Shut in the whole well."""

    PLUG = "plug"
    """
    Shut in the whole well and plug it back. Whether the well can
    later be reopened is decided outside a single control resolution, by
    whatever is driving the schedule over time.
    """

    CON = "con"
    """
    Shut in the connection responsible for the breach, leaving the
    rest of the well open.
    """

    PLUS_CON = "+con"
    """
    Shut in the worst connection, then check the well's limits again;
    repeat until the well satisfies them or has no connections left open.
    """

    RATE = "rate"
    """`GECON`-only. Cut back the group's target rate rather than shutting a well."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class ProducerControlMode(enum.Enum):
    """
    Deck `WCONPROD` item 2. Which target field on `ProducerControl`
    is the active one for this well
    """

    OIL_RATE = "oil_rate"
    """Control the producer by surface oil rate."""

    WATER_RATE = "water_rate"
    """Control the producer by surface water rate."""

    GAS_RATE = "gas_rate"
    """Control the producer by surface gas rate."""

    LIQUID_RATE = "liquid_rate"
    """Control the producer by surface total-liquid rate."""

    RESERVOIR_VOLUME_RATE = "reservoir_volume_rate"
    """Control the producer by reservoir-volume rate."""

    BHP = "bhp"
    """Control the producer by bottom-hole pressure."""

    THP = "thp"
    """Control the producer by tubing-head pressure."""

    GROUP = "group"
    """Control the producer according to a group target."""

    UNSET = "none"
    """Leave the producer control mode unset."""

    HISTORY_RESERVOIR_VOLUME_RATE = "history_reservoir_volume_rate"
    """Use the historical reservoir-volume rate as the producer target."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class InjectorControlMode(enum.Enum):
    """
    Deck `WCONINJE` item 3 - which target field on `InjectorControl`
    is the active one for this well.
    """

    RATE = "rate"
    RESERVOIR_VOLUME_RATE = "reservoir_volume_rate"
    BHP = "bhp"
    THP = "thp"
    GROUP = "group"
    UNSET = "none"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class WellTargetMode(enum.Enum):
    """
    A `WELTARG` record's own control mode, spelled out so a caller
    building `SetWellTargets` by hand doesn't need
    The abbreviated deck vocabulary (`ORAT`, `WRAT`, and so on)
    memorized. Every member's own value is that deck string.

    A `WELTARG` record doesn't itself commit to a well kind - it names
    a mode and lets whichever well it's applied to interpret it as
    either a `ProducerControlMode` or an `InjectorControlMode`, resolved
    at that point. This enum mirrors that: it's the union of every mode
    either kind of well accepts, not a stand-in for one or the other.
    `OIL_RATE`/`WATER_RATE`/`GAS_RATE`/`LIQUID_RATE` only make sense for
    a producer and `RATE` only for an injector; giving one to the wrong
    kind of well raises a validation error when the action runs, the
    same as passing the wrong string ever did.
    """

    OIL_RATE = "ORAT"
    WATER_RATE = "WRAT"
    GAS_RATE = "GRAT"
    LIQUID_RATE = "LRAT"
    RESERVOIR_VOLUME_RATE = "RESV"
    RATE = "RATE"
    BHP = "BHP"
    THP = "THP"
    GROUP = "GRUP"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        uppered = str(value).upper()
        for member in cls:
            if member.value == uppered:
                return member
        return None


class Limit(Serializable):
    """Abstract base for well-control secondary limits."""

    __abstract_serializable__ = True

    unit_system: UnitSystem

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        raise NotImplementedError


LIMIT_TYPES: dict[str, type[Limit]] = {}
limit_type = make_serializable_type_registrar(
    base_cls=Limit,
    registry=LIMIT_TYPES,
    lock=threading.Lock(),
    key_attr="__type__",
)


@limit_type
@attrs.frozen(kw_only=True, slots=True)
class RateLimit(Limit):
    """
    A secondary rate constraint (e.g. deck `WECON`/economic limits, or a
    manually-imposed cap orthogonal to the well's primary control mode).

    `quantity` is independent of the well's active `ProducerControlMode`/
    `InjectorControlMode`. A well on `BHP` control can still carry an
    `ORAT` `RateLimit` that forces a switch to rate control if exceeded.
    """

    __type__ = "rate"

    quantity: RateQuantity
    max_value: Number
    unit_system: UnitSystem = UnitSystem.FIELD

    def __attrs_post_init__(self) -> None:
        if self.max_value <= 0:
            raise ValidationError(f"`max_value` must be positive; got {self.max_value}.")

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the limit to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `RateLimit` with `max_value` converted to target.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        factor = (
            factors["gas_surface_rate"]
            if self.quantity is RateQuantity.GAS
            else factors["reservoir_rate"]
            if self.quantity is RateQuantity.RESERVOIR
            else factors["liquid_surface_rate"]
        )
        return attrs.evolve(self, max_value=scale(self.max_value, factor), unit_system=target)


@limit_type
@attrs.frozen(kw_only=True, slots=True)
class BHPLimit(Limit):
    """
    A bottom-hole pressure floor/ceiling.

    At least one of `min_value`/`max_value` must be set. For a producer
    this is typically `min_value` only (don't draw the well below this
    BHP); for an injector, typically `max_value` only (don't exceed
    fracture pressure). Both may be set to bracket a range.
    """

    __type__ = "bhp"

    min_value: Number | None = None
    max_value: Number | None = None
    unit_system: UnitSystem = UnitSystem.FIELD

    def __attrs_post_init__(self) -> None:
        if self.min_value is None and self.max_value is None:
            raise ValidationError(
                f"{self.__class__.__name__} must set at least one of `min_value`/`max_value`."
            )
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValidationError(
                f"`min_value` ({self.min_value}) must be <= `max_value` ({self.max_value})."
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the limit to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `BHPLimit` with `min_value`/`max_value` converted to target.
        """
        if target == self.unit_system:
            return self
        factor = get_conversion_factors(self.unit_system, target, table=table)["pressure"]
        return attrs.evolve(
            self,
            min_value=scale(self.min_value, factor) if self.min_value is not None else None,
            max_value=scale(self.max_value, factor) if self.max_value is not None else None,
            unit_system=target,
        )


@limit_type
@attrs.frozen(kw_only=True, slots=True)
class THPLimit(Limit):
    """A tubing-head (surface) pressure floor/ceiling."""

    __type__ = "thp"

    min_value: Number | None = None
    max_value: Number | None = None
    unit_system: UnitSystem = UnitSystem.FIELD

    def __attrs_post_init__(self) -> None:
        if self.min_value is None and self.max_value is None:
            raise ValidationError("THPLimit must set at least one of `min_value`/`max_value`.")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValidationError(
                f"`min_value` ({self.min_value}) must be <= `max_value` ({self.max_value})."
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the limit to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `THPLimit` with min_value/max_value converted to target.
        """
        if target == self.unit_system:
            return self
        factor = get_conversion_factors(self.unit_system, target, table=table)["pressure"]
        return attrs.evolve(
            self,
            min_value=scale(self.min_value, factor) if self.min_value is not None else None,
            max_value=scale(self.max_value, factor) if self.max_value is not None else None,
            unit_system=target,
        )


MINIMUM_RATE_QUANTITIES = (
    EconomicQuantity.OIL_RATE,
    EconomicQuantity.GAS_RATE,
    EconomicQuantity.LIQUID_INJECTION_RATE,
    EconomicQuantity.GAS_INJECTION_RATE,
)
"""The quantities an `EconomicLimit` bounds from below: a minimum rate, not a ceiling on a ratio."""


@limit_type
@attrs.frozen(kw_only=True, slots=True)
class DrawdownLimit(Limit):
    """
    The largest drawdown a producer is held to (deck `WELDRAW`).

    The well's rate of `quantity` at the surface may not exceed the drawdown times the sum, over
    its connections, of the connection factor and the surface mobility of that quantity, so that
    the pressure of its cells, weighed by connection factor and mobility, is never more than
    `max_value` above its bottom hole pressure.
    """

    __type__ = "drawdown"

    quantity: RateQuantity
    """What the connections' mobility is taken of: `LIQUID` or `GAS`."""

    max_value: Number
    """The largest drawdown, a pressure."""

    unit_system: UnitSystem = UnitSystem.FIELD

    def __attrs_post_init__(self) -> None:
        if self.quantity not in (RateQuantity.LIQUID, RateQuantity.GAS):
            raise ValidationError(
                f"A drawdown limit is of the liquid or gas rate, not the {self.quantity} rate."
            )
        if self.max_value <= 0:
            raise ValidationError(f"`max_value` must be positive; got {self.max_value}.")

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the limit to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `DrawdownLimit` with `max_value` converted to target.
        """
        if target == self.unit_system:
            return self
        factor = get_conversion_factors(self.unit_system, target, table=table)["pressure"]
        return attrs.evolve(self, max_value=scale(self.max_value, factor), unit_system=target)


@limit_type
@attrs.frozen(kw_only=True, slots=True)
class EconomicLimit(Limit):
    """
    An economic limit on well performance (deck `WECON`).

    For `WATER_CUT`, `GOR`, and `WATER_GAS_RATIO`, the well is shut in
    once that ratio rises above `max_value`. For `OIL_RATE` and
    `GAS_RATE`, the well is shut in once that rate falls below
    `min_value`, since these represent a minimum economic rate rather
    than an operational cap.
    """

    __type__ = "economic"

    quantity: EconomicQuantity
    """The performance quantity monitored by this limit."""

    min_value: Number | None = None
    """Minimum threshold for rate quantities, or `None` for ratio quantities."""

    max_value: Number | None = None
    """Maximum threshold for ratio quantities, or `None` for rate quantities."""

    workover_action: WorkoverAction = WorkoverAction.WELL
    """Action taken when the economic limit is breached."""

    end_run: bool = False
    """Whether to end the run when the economic limit is breached."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """The unit system of the threshold values."""

    def __attrs_post_init__(self) -> None:
        if self.quantity in MINIMUM_RATE_QUANTITIES:
            if self.min_value is None:
                raise ValidationError(f"`{self.quantity}` requires `min_value`.")
            if self.max_value is not None:
                raise ValidationError(f"`{self.quantity}` doesn't take a `max_value`.")
            if self.min_value <= 0:
                raise ValidationError(f"`min_value` must be positive; got {self.min_value}.")
        else:
            if self.max_value is None:
                raise ValidationError(f"`{self.quantity}` requires `max_value`.")
            if self.min_value is not None:
                raise ValidationError(f"`{self.quantity}` doesn't take a `min_value`.")
            if self.max_value <= 0:
                raise ValidationError(f"`max_value` must be positive; got {self.max_value}.")

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the limit to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `EconomicLimit` with its threshold converted to
            target (unchanged for the ratio quantities, which are dimensionless).
        """
        if target == self.unit_system:
            return attrs.evolve(self, unit_system=target)
        if self.quantity is EconomicQuantity.WATER_CUT:
            return attrs.evolve(self, unit_system=target)

        factors = get_conversion_factors(self.unit_system, target, table=table)
        if self.quantity is EconomicQuantity.GOR:
            factor = factors["gas_oil_ratio"]
        elif self.quantity is EconomicQuantity.WATER_GAS_RATIO:
            factor = factors["oil_gas_ratio"]  # water is dimensionally identical to oil here
        elif self.quantity in (EconomicQuantity.OIL_RATE, EconomicQuantity.LIQUID_INJECTION_RATE):
            factor = factors["liquid_surface_rate"]
        else:
            factor = factors["gas_surface_rate"]

        return attrs.evolve(
            self,
            min_value=scale(self.min_value, factor) if self.min_value is not None else None,
            max_value=scale(self.max_value, factor) if self.max_value is not None else None,
            unit_system=target,
        )


class WellControl(Serializable):
    """Abstract base for producer/injector control targets."""

    __abstract_serializable__ = True

    limits: tuple[Limit, ...]
    """The secondary limits checked while the well is held to its control target."""

    efficiency_factor: Number = 1.0
    """The fraction of time the well is on stream, in `(0, 1]`."""

    guide_rate: Number | None
    """
    Weight used by group-target allocation (deck WGRUPCON item 3).
    `None` falls back to equal-weight allocation among eligible wells.

    See `wells.resolution.groups.allocation`.
    """

    unit_system: UnitSystem
    """The unit system of the targets and limits."""

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        raise NotImplementedError


CONTROL_TYPES: dict[str, type[WellControl]] = {}
control_type = make_serializable_type_registrar(
    base_cls=WellControl,
    registry=CONTROL_TYPES,
    lock=threading.Lock(),
    key_attr="__type__",
)


PRODUCER_RATE_MODES = (
    ProducerControlMode.OIL_RATE,
    ProducerControlMode.WATER_RATE,
    ProducerControlMode.GAS_RATE,
    ProducerControlMode.LIQUID_RATE,
    ProducerControlMode.RESERVOIR_VOLUME_RATE,
)
INJECTOR_RATE_MODES = (InjectorControlMode.RATE, InjectorControlMode.RESERVOIR_VOLUME_RATE)


@control_type
@attrs.frozen(kw_only=True, slots=True)
class ProducerControl(WellControl):
    """
    A producer's control target plus its secondary limits.

    Exactly one `target_*` field is "active" determined selected by `mode`.
    Although all three may be populated at once (e.g. an `ORAT` target alongside a
    `BHP` floor as a `BHPLimit`, an `ORAT` *cap* is a `RateLimit`.

    `target_bhp` here is the value used only when `mode is ProducerControlMode.BHP`).
    Deck `WCONPROD` naturally supplies several target items at once regardless of
    which one item 2 selects, so all three are kept rather than only the active one, so
    switching `mode` at runtime (e.g. rate-to-BHP on limit violation) does
    not require re-supplying the other targets.
    """

    __type__ = "producer"

    mode: ProducerControlMode
    """The quantity the well is held to. It selects which `target_*` field is active."""

    target_rate: Number | None = None
    """
    The rate the well is held to when `mode` is a rate mode, in `unit_system`. Surface
    conditions, except for `ProducerControlMode.RESERVOIR_VOLUME_RATE`. `None` when `mode` is
    not a rate mode.
    """

    target_bhp: Number | None = None
    """The bottom-hole pressure the well is held to when `mode` is `BHP`, in `unit_system`."""

    target_thp: Number | None = None
    """The tubing head pressure the well is held to when `mode` is `THP`, in `unit_system`."""

    limits: tuple[Limit, ...] = attrs.field(factory=tuple, converter=tuple)
    """
    The secondary limits checked while the well is held to its control target. Every limit
    shares this control's `unit_system`.
    """

    efficiency_factor: Number = 1.0
    """The fraction of time the well is on stream, in `(0, 1]`."""

    guide_rate: Number | None = None
    """
    Weight used by group-target allocation (deck `WGRUPCON` item 3).
    `None` falls back to equal-weight allocation among eligible wells.
    """

    vfp_table: Integer | None = None
    """
    Number of the VFP table that converts this well's THP to a BHP (deck `WCONPROD` item 11).
    `None` when no table is assigned.
    """

    artificial_lift_quantity: Number = 0.0
    """
    Artificial lift quantity the well currently operates at (deck `WCONPROD` item 12): gas-lift
    injection rate, pump power and so on, in the units of the VFP table's own ALQ axis. A VFP
    table only defines how BHP varies with ALQ; this is the value looked up on that axis.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """The unit system of the targets, the observed rates and the limits."""

    observed_oil_rate: Number | None = None
    """Measured oil rate a history-matched well reproduces, at surface conditions."""

    observed_water_rate: Number | None = None
    """Measured water rate a history-matched well reproduces, at surface conditions."""

    observed_gas_rate: Number | None = None
    """Measured gas rate a history-matched well reproduces, at surface conditions."""

    def __attrs_post_init__(self) -> None:
        if self.mode is ProducerControlMode.HISTORY_RESERVOIR_VOLUME_RATE and None in (
            self.observed_oil_rate,
            self.observed_water_rate,
            self.observed_gas_rate,
        ):
            raise ValidationError(
                f"All three observed rates are required when `mode` is {self.mode}."
            )
        if not (
            self.artificial_lift_quantity >= 0.0 and np.isfinite(self.artificial_lift_quantity)
        ):
            raise ValidationError(
                f"`artificial_lift_quantity` must be finite and non-negative; got "
                f"{self.artificial_lift_quantity}."
            )
        if self.mode in PRODUCER_RATE_MODES and self.target_rate is None:
            raise ValidationError(f"`target_rate` is required when `mode` is {self.mode}.")
        if self.mode is ProducerControlMode.BHP and self.target_bhp is None:
            raise ValidationError(
                "`target_bhp` is required when `mode` is `ProducerControlMode.BHP`."
            )
        if self.mode is ProducerControlMode.THP and self.target_thp is None:
            raise ValidationError(
                "`target_thp` is required when `mode` is `ProducerControlMode.THP`."
            )
        if not (0 < self.efficiency_factor <= 1):
            raise ValidationError(
                f"`efficiency_factor` must be in (0, 1]; got {self.efficiency_factor}."
            )

        mismatched = [limit for limit in self.limits if limit.unit_system != self.unit_system]
        if mismatched:
            raise ValidationError(
                f"All `limits` must share this control's `unit_system` "
                f"({self.unit_system.value}); found {mismatched[0].unit_system.value}."
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the control to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `ProducerControl` with every rate/pressure field and
            every entry in limits converted to target.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)
        factors = get_conversion_factors(self.unit_system, target, table=table)
        rate_modes = {
            ProducerControlMode.OIL_RATE: "liquid_surface_rate",
            ProducerControlMode.WATER_RATE: "liquid_surface_rate",
            ProducerControlMode.GAS_RATE: "gas_surface_rate",
            ProducerControlMode.LIQUID_RATE: "liquid_surface_rate",
            ProducerControlMode.RESERVOIR_VOLUME_RATE: "reservoir_rate",
        }
        rate_factor = factors[rate_modes[self.mode]] if self.mode in rate_modes else None
        return attrs.evolve(
            self,
            target_rate=scale(self.target_rate, rate_factor)
            if rate_factor and self.target_rate is not None
            else self.target_rate,
            target_bhp=scale(self.target_bhp, factors["pressure"])
            if self.target_bhp is not None
            else None,
            target_thp=scale(self.target_thp, factors["pressure"])
            if self.target_thp is not None
            else None,
            limits=tuple(limit.convert(target, table=table) for limit in self.limits),
            observed_oil_rate=scale(self.observed_oil_rate, factors["liquid_surface_rate"])
            if self.observed_oil_rate is not None
            else None,
            observed_water_rate=scale(self.observed_water_rate, factors["liquid_surface_rate"])
            if self.observed_water_rate is not None
            else None,
            observed_gas_rate=scale(self.observed_gas_rate, factors["gas_surface_rate"])
            if self.observed_gas_rate is not None
            else None,
            unit_system=target,
        )


@control_type
@attrs.frozen(kw_only=True, slots=True)
class InjectorControl(WellControl):
    """
    An injector's control target plus its secondary limits.

    Deck `WCONINJE` item 2.
    """

    __type__ = "injector"

    injected_phase: FluidPhase
    """The phase the well injects."""

    mode: InjectorControlMode
    """The quantity the well is held to. It selects which `target_*` field is active."""

    target_rate: Number | None = None
    """
    The rate the well is held to when `mode` is a rate mode, in `unit_system`. Surface
    conditions of `injected_phase`, except for `InjectorControlMode.RESERVOIR_VOLUME_RATE`.
    `None` when `mode` is not a rate mode.
    """

    target_bhp: Number | None = None
    """The bottom-hole pressure the well is held to when `mode` is `BHP`, in `unit_system`."""

    target_thp: Number | None = None
    """The tubing head pressure the well is held to when `mode` is `THP`, in `unit_system`."""

    limits: tuple[Limit, ...] = attrs.field(factory=tuple, converter=tuple)
    """The secondary limits checked while the well is held to its control target."""

    efficiency_factor: Number = 1.0
    """The fraction of time the well is on stream, in `(0, 1]`."""

    guide_rate: Number | None = None
    """
    Weight used by group-target allocation (deck `WGRUPCON` item 3).
    `None` falls back to equal-weight allocation among eligible wells.

    See `wells.resolution.groups.allocation`.
    """

    vfp_table: Integer | None = None
    """
    Number of the VFP table that converts this well's THP to a BHP (deck `WCONINJE` item 9).
    `None` when no table is assigned.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """The unit system of the targets and the limits."""

    def __attrs_post_init__(self) -> None:
        if self.mode in INJECTOR_RATE_MODES and self.target_rate is None:
            raise ValidationError(f"`target_rate` is required when `mode` is {self.mode}.")
        if self.mode is InjectorControlMode.BHP and self.target_bhp is None:
            raise ValidationError(
                "`target_bhp` is required when `mode` is InjectorControlMode.BHP."
            )
        if self.mode is InjectorControlMode.THP and self.target_thp is None:
            raise ValidationError(
                "`target_thp` is required when `mode` is InjectorControlMode.THP."
            )
        if not (0 < self.efficiency_factor <= 1):
            raise ValidationError(
                f"`efficiency_factor` must be in (0, 1]; got {self.efficiency_factor}."
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the control to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `InjectorControl` with every rate/pressure field and
            every entry in limits converted to target.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)

        factors = get_conversion_factors(self.unit_system, target, table=table)
        rate_factor = (
            factors["gas_surface_rate"]
            if self.injected_phase is FluidPhase.GAS
            else factors["liquid_surface_rate"]
        )
        # Note: `InjectorControlMode.RESERVOIR_VOLUME_RATE` also exists and
        # we should use factors["reservoir_rate"] instead
        if self.mode is InjectorControlMode.RESERVOIR_VOLUME_RATE:
            rate_factor = factors["reservoir_rate"]

        return attrs.evolve(
            self,
            target_rate=scale(self.target_rate, rate_factor)
            if self.target_rate is not None
            else None,
            target_bhp=scale(self.target_bhp, factors["pressure"])
            if self.target_bhp is not None
            else None,
            target_thp=scale(self.target_thp, factors["pressure"])
            if self.target_thp is not None
            else None,
            limits=tuple(limit.convert(target, table=table) for limit in self.limits),
            unit_system=target,
        )


class LimitKind(enum.IntEnum):
    """Tag value for `CompiledLimits.kinds`."""

    BHP = 0
    RATE = 1
    THP = 2
    ECONOMIC = 3
    DRAWDOWN = 4


ReservedLimit: typing.TypeAlias = (
    "LimitKind | tuple[LimitKind, RateQuantity | EconomicQuantity | None]"
)
"""
A limit row a schedule fills in after the run starts, for a well (`WellControls.reserved_limits`)
or a group (`GroupControl.reserved_limits`): a `LimitKind` for a `BHP` or `THP` limit, or a
`(LimitKind, quantity)` pair for a rate or economic limit. `LimitColumns.extend` reads it.
"""


class WellControls:
    """Name-keyed, mutable mapping from well name to its current `WellControl`."""

    __slots__ = ("controls", "reserved_limits", "unit_system")

    def __init__(
        self,
        controls: typing.Mapping[str, WellControl],
        unit_system: UnitSystem | None = None,
        reserved_limits: typing.Mapping[str, typing.Iterable[ReservedLimit]] | None = None,
    ) -> None:
        """
        Creates the collection from a mapping from well name to well control.

        :param controls: Mapping from well name to WellControl.
        :param unit_system: Target unit system for every control. None
            requires all controls to already share the same unit system.
        :param reserved_limits: Mapping from well name to the limits the schedule sets after
            the start, so the compiled table has a row for each. A limit is a kind (`BHP` or
            `THP`) or a `(kind, quantity)` pair for a rate or economic limit.
        :raises ValidationError: If unit_system is None and the controls
            don't all share one unit system.
        """
        self.reserved_limits: dict[str, tuple[ReservedLimit, ...]] = {
            name: tuple(kinds) for name, kinds in (reserved_limits or {}).items()
        }
        if unit_system is None:
            systems = {control.unit_system for control in controls.values()}
            if len(systems) > 1:
                raise ValidationError(
                    "All controls must share the same unit system when "
                    "`unit_system` is not explicitly provided. Found: "
                    f"{sorted(s.value for s in systems)}."
                )
            unit_system = systems.pop() if systems else UnitSystem.FIELD
        else:
            controls = {
                name: control
                if control.unit_system == unit_system
                else control.convert(unit_system)
                for name, control in controls.items()
            }

        self.controls = dict(controls)
        self.unit_system = unit_system

    def get(self, name: str) -> WellControl | None:
        """Returns current control for `name`, or `None` if unset."""
        return self.controls.get(name)

    def set(self, name: str, control: WellControl) -> None:
        """
        Replaces the current control for `name` wholesale (say for a
        `WCONPROD`/`WCONINJE` reissue, a limit-triggered mode switch, or an
        initial assignment).

        :param name: Well name.
        :param control: New `WellControl` for that well.
        """
        self.controls[name] = control

    def modify(self, name: str, **fields: typing.Any) -> None:
        """
        Modifies, in place, one or more fields of `name`'s current control without
        replacing it wholesale. (It changes these controls; `bores.update` is what returns a
        changed copy.)

        The `WellControl` analogue of deck `WELTARG`/`WELCNTL` (single-target edits),
        once `factories.py` parses those.

        :param name: Well name.
        :raises KeyError: If `name` has no current control set.
        """
        current = self.controls.get(name)
        if current is None:
            raise KeyError(f"No control set for well {name!r}.")
        self.controls[name] = attrs.evolve(current, **fields)

    @classmethod
    def from_deck(cls, deck_file: DeckFile) -> Self:
        """
        Loads a `WellControls` object froma parsed `DeckFile`.

        :param deck_file: Parsed deck containing WCONPROD/WCONINJE/WECON.
        :returns: WellControls for every well with a control record.
        """
        from bores.wells.deck import load_well_controls

        return typing.cast(Self, load_well_controls(deck_file))

    def __getitem__(self, name: str) -> WellControl:
        control = self.get(name)
        if control is None:
            raise KeyError(f"No control set for well {name!r}.")
        return control

    def __setitem__(self, name: str, control: WellControl) -> None:
        self.set(name, control)

    def __delitem__(self, name: str) -> None:
        if name not in self.controls:
            raise KeyError(f"No control set for well {name!r}.")
        del self.controls[name]

    def __iter__(self) -> typing.Iterator[str]:
        return iter(self.controls)

    def __len__(self) -> int:
        return len(self.controls)

    def __contains__(self, name: object) -> bool:
        return name in self.controls

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts every control in this `WellControls` to the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `WellControls` with every control converted to target.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)
        return self.__class__(
            controls={
                name: control.convert(target, table=table)
                for name, control in self.controls.items()
            },
            unit_system=target,
            reserved_limits=self.reserved_limits,
        )
