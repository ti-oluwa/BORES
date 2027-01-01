import typing

from bores.types import FluidPhase, Orientation
from bores.wells.base import CompletionStatus
from bores.wells.controls import (
    EconomicQuantity,
    InjectorControlMode,
    ProducerControlMode,
    RateQuantity,
)
from bores.wells.groups import GroupInjectorControlMode, GroupProducerControlMode

DIRECTION_MAP = {"X": Orientation.X, "Y": Orientation.Y, "Z": Orientation.Z}
WELSPECS_PHASE_MAP = {
    "OIL": FluidPhase.OIL,
    "WATER": FluidPhase.WATER,
    "GAS": FluidPhase.GAS,
    "LIQ": FluidPhase.LIQUID_OIL,
}
"""Maps `WELSPECS` item 6's preferred phase to the internal `FluidPhase`."""
PRODUCER_CONTROL_MODE_MAP = {
    "ORAT": ProducerControlMode.OIL_RATE,
    "WRAT": ProducerControlMode.WATER_RATE,
    "GRAT": ProducerControlMode.GAS_RATE,
    "LRAT": ProducerControlMode.LIQUID_RATE,
    "RESV": ProducerControlMode.RESERVOIR_VOLUME_RATE,
    "BHP": ProducerControlMode.BHP,
    "THP": ProducerControlMode.THP,
    "GRUP": ProducerControlMode.GROUP,
}
"""
Maps `WCONPROD`/`WELTARG` item 2's deck-literal control mode string to the
internal `ProducerControlMode`. The deck keeps its own abbreviated
vocabulary (`ORAT`, `WRAT`, and so on); the internal enum spells things
out. This is the one place that translation happens.
"""
INJECTOR_CONTROL_MODE_MAP = {
    "RATE": InjectorControlMode.RATE,
    "RESV": InjectorControlMode.RESERVOIR_VOLUME_RATE,
    "BHP": InjectorControlMode.BHP,
    "THP": InjectorControlMode.THP,
    "GRUP": InjectorControlMode.GROUP,
}
"""Injector analogue of `PRODUCER_CONTROL_MODE_MAP`, for `WCONINJE`/`WELTARG`."""
GROUP_PRODUCER_CONTROL_MODE_MAP = {
    "ORAT": GroupProducerControlMode.OIL_RATE,
    "WRAT": GroupProducerControlMode.WATER_RATE,
    "GRAT": GroupProducerControlMode.GAS_RATE,
    "LRAT": GroupProducerControlMode.LIQUID_RATE,
    "RESV": GroupProducerControlMode.RESERVOIR_VOLUME_RATE,
    "FLD": GroupProducerControlMode.FIELD,
    "NONE": GroupProducerControlMode.NONE,
}
"""Group-control analogue of `PRODUCER_CONTROL_MODE_MAP`, for `GCONPROD`."""
GROUP_INJECTOR_CONTROL_MODE_MAP = {
    "RATE": GroupInjectorControlMode.RATE,
    "RESV": GroupInjectorControlMode.RESERVOIR_VOLUME_RATE,
    "VREP": GroupInjectorControlMode.VOIDAGE_REPLACEMENT,
    "REIN": GroupInjectorControlMode.REINJECTION,
    "FLD": GroupInjectorControlMode.FIELD,
}
"""Group-control analogue of `INJECTOR_CONTROL_MODE_MAP`, for `GCONINJE`."""
WELL_STATUS_MAP = {
    "OPEN": CompletionStatus.OPEN,
    "AUTO": CompletionStatus.OPEN,
    "SHUT": CompletionStatus.SHUT,
    "STOP": CompletionStatus.STOP,
}
"""
Used for the status item of `WELOPEN` records that name no connection, and of `WCONPROD` and
`WCONINJE`, which set a well's own status. `AUTO` (resume normal operation) is the same as `OPEN`.
"""
WELOPEN_STATUS_MAP = {
    "OPEN": CompletionStatus.OPEN,
    "AUTO": CompletionStatus.OPEN,
    "SHUT": CompletionStatus.SHUT,
    "STOP": CompletionStatus.SHUT,
}
"""
Used for the status item of `WELOPEN` records that name a connection. A connection cannot be
stopped, so `STOP` is the same as `SHUT` there, and `AUTO` (resume normal operation) is the same
as `OPEN`.
"""

WELTARG_TARGET_FIELD = {
    "ORAT": "target_rate",
    "WRAT": "target_rate",
    "GRAT": "target_rate",
    "LRAT": "target_rate",
    "RESV": "target_rate",
    "RATE": "target_rate",
    "BHP": "target_bhp",
    "THP": "target_thp",
    "GRUP": None,
}
"""
Which `ProducerControl`/`InjectorControl` field a `WELTARG` record's
`control_mode` writes to. `GRUP` takes no value, just switches the mode.
"""


ECONOMIC_QUANTITY_FIELDS = {
    EconomicQuantity.WATER_CUT: "max_water_cut",
    EconomicQuantity.GOR: "max_gor",
    EconomicQuantity.WATER_GAS_RATIO: "max_wgr",
}
ECONOMIC_MIN_RATE_QUANTITY_FIELDS = {
    EconomicQuantity.OIL_RATE: "min_oil_rate",
    EconomicQuantity.GAS_RATE: "min_gas_rate",
}


QUANTITY_GROUP_CONTROL_MODES = {
    RateQuantity.OIL: GroupProducerControlMode.OIL_RATE,
    RateQuantity.WATER: GroupProducerControlMode.WATER_RATE,
    RateQuantity.GAS: GroupProducerControlMode.GAS_RATE,
    RateQuantity.LIQUID: GroupProducerControlMode.LIQUID_RATE,
    RateQuantity.RESERVOIR: GroupProducerControlMode.RESERVOIR_VOLUME_RATE,
}


WELTARG_RATE_QUANTITY = {
    "ORAT": RateQuantity.OIL,
    "WRAT": RateQuantity.WATER,
    "GRAT": RateQuantity.GAS,
    "LRAT": RateQuantity.LIQUID,
    "RESV": RateQuantity.RESERVOIR,
}
"""The quantity of the rate limit a producer's `WELTARG` rate mode sets when it is not the well's mode."""


INJECTOR_SURFACE_RATE_MODE: typing.Final[dict[FluidPhase, str]] = {
    FluidPhase.OIL: "ORAT",
    FluidPhase.WATER: "WRAT",
    FluidPhase.GAS: "GRAT",
}
"""The `WELTARG` name of the surface rate of each injected phase, which is the injector's rate."""


def get_injector_weltarg_mode(*, deck_mode: str, injected_phase: FluidPhase | None) -> str:
    """
    Gets the mode an injector's `WELTARG` record names.

    A record may name the surface rate of the injected phase, which for an injector is its rate.

    :param deck_mode: The record's control mode, as written in the deck.
    :param injected_phase: The phase the well injects.
    :returns: `RATE` for the surface rate of the injected phase, otherwise `deck_mode`.
    """
    if injected_phase is not None and INJECTOR_SURFACE_RATE_MODE.get(injected_phase) == deck_mode:
        return "RATE"
    return deck_mode


def get_weltarg_limit(
    *, deck_mode: str, is_injector: bool
) -> tuple[str, RateQuantity | None, str] | None:
    """
    The limit a `WELTARG` record sets when it names a mode other than the well's own.

    A record names a quantity, and a well held to a different one keeps its mode: the value
    becomes the limit on the quantity named, a floor for the pressure of a producer and a ceiling
    for everything else.

    :param deck_mode: The record's control mode, as written in the deck.
    :param is_injector: Whether the well is an injector.
    :returns: `(kind, quantity, bound)` with `kind` one of `"bhp"`, `"thp"` or `"rate"`, the rate
        quantity for a rate and `bound` `"min"` or `"max"`. `None` for `GRUP`, which only changes
        the mode, and for an injector's rate, which has no limit to hold it.
    """
    if deck_mode in ("BHP", "THP"):
        return deck_mode.lower(), None, "max" if is_injector else "min"
    if is_injector:
        # A rate limit (`RateLimit`) is a ceiling on a produced surface rate, checked against the
        # producer's rates, and the compiled limit table has no kind for a cap on an injected
        # rate. The record's only meaning for an injector is then to hold that rate, so the
        # caller switches the mode: the one place a WELTARG still changes the control mode.
        return None
    quantity = WELTARG_RATE_QUANTITY.get(deck_mode)
    return None if quantity is None else ("rate", quantity, "max")
