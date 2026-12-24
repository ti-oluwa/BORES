"""
Tags, control mode tables and phase helpers the compiled passes share.
"""

import typing

import numba
import numpy as np

from bores.types import (
    Boolean,
    BooleanArray,
    IntArray,
    Integer,
    Number,
    OneDimension,
)
from bores.wells.compile import (
    STOPPED_WELL_TAG,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.hydraulics.beggs_and_brill import BeggsAndBrillWellbore
from bores.wells.hydraulics.gray import GrayWellbore
from bores.wells.hydraulics.hagedorn_brown import HagedornBrownWellbore
from bores.wells.hydraulics.homogeneous import HomogeneousWellbore
from bores.wells.hydraulics.woldesemayat_ghajar import WoldesemayatGhajarWellbore

HYDROSTATIC_PRESSURE = 1
UNIFORM_PRESSURE = 2
HELD_PRESSURE = 3
"""
The pressure kind of a run whose solver holds every well's connection heads over a step: the
pressure at each connection is the reference pressure unchanged, even for a well with a wellbore
model, whose model still gives its tubing head pressure.
"""

HOMOGENEOUS = 0
BEGGS_AND_BRILL = 1
HAGEDORN_BROWN = 2
GRAY = 3
WOLDESEMAYAT_GHAJAR = 4

CORRELATION_TAGS: dict[str, int] = {
    "homogeneous": HOMOGENEOUS,
    "beggs_brill": BEGGS_AND_BRILL,
    "beggs_and_brill": BEGGS_AND_BRILL,
    "hagedorn_brown": HAGEDORN_BROWN,
    "gray": GRAY,
    "woldesemayat_ghajar": WOLDESEMAYAT_GHAJAR,
}
"""The tag of each hydraulics correlation, by the name of its `WellBoreModel`."""

CORRELATION_CLASSES: tuple[type, ...] = (
    HomogeneousWellbore,
    BeggsAndBrillWellbore,
    HagedornBrownWellbore,
    GrayWellbore,
    WoldesemayatGhajarWellbore,
)
"""The options type of each correlation, indexed by its tag."""

PRODUCER_BHP = int(ProducerControlModeTag.BHP)
PRODUCER_RATE_MODES = (
    int(ProducerControlModeTag.OIL_RATE),
    int(ProducerControlModeTag.WATER_RATE),
    int(ProducerControlModeTag.GAS_RATE),
    int(ProducerControlModeTag.LIQUID_RATE),
    int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE),
    int(ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE),
)
PRODUCER_RESERVOIR_RATE = int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE)
PRODUCER_THP = int(ProducerControlModeTag.THP)
INJECTOR_BHP = int(InjectorControlModeTag.BHP)
INJECTOR_THP = int(InjectorControlModeTag.THP)
INJECTOR_RATE = int(InjectorControlModeTag.RATE)
INJECTOR_RESERVOIR_RATE = int(InjectorControlModeTag.RESERVOIR_VOLUME_RATE)


def make_mode_table(modes: typing.Iterable[int]) -> BooleanArray[OneDimension]:
    """
    Builds the lookup table of a set of control mode tags, `table[tag]` being whether `tag` is
    one of them.

    :param modes: The tags in the set.
    :returns: A boolean array that is long enough for every tag of either control mode enumeration.
    """
    table = np.zeros(max(len(InjectorControlModeTag), len(ProducerControlModeTag)) + 8, dtype=bool)
    table[list(modes)] = True
    return table  # type: ignore[return-value]


INJECTOR_CONTROLLABLE = make_mode_table((
    INJECTOR_RATE,
    INJECTOR_RESERVOIR_RATE,
    INJECTOR_BHP,
    INJECTOR_THP,
))
"""Injector modes the compiled resolution takes."""

PRODUCER_CONTROLLABLE = make_mode_table((*PRODUCER_RATE_MODES, PRODUCER_BHP, PRODUCER_THP))
"""Producer modes the compiled resolution takes."""


def is_mode_in(
    table: BooleanArray[OneDimension], modes: IntArray[OneDimension]
) -> BooleanArray[OneDimension]:
    """
    Looks up which of `modes` a table holds, as `np.isin` would for the set it was built from.

    :param table: A table from `make_mode_table`.
    :param modes: Control mode tags, of which one that is `UNSET` or outside the table is in no set.
    :returns: Whether each of `modes` is in the set.
    """
    inside = (modes >= 0) & (modes < table.shape[0])
    return table[np.where(inside, modes, 0)] & inside  # type: ignore[return-value]


PRODUCER_HISTORY_RATE = int(ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE)
STOPPED_WELL = int(STOPPED_WELL_TAG)
"""The open status a stopped well has."""

INJECTOR_KIND = int(WellKind.INJECTOR)
LIMIT_BHP = int(LimitKind.BHP)
LIMIT_RATE = int(LimitKind.RATE)
LIMIT_THP = int(LimitKind.THP)
LIMIT_ECONOMIC = int(LimitKind.ECONOMIC)
RESERVOIR_QUANTITY = 4


@numba.njit(cache=True, error_model="numpy")
def get_quantity_phases(quantity: Integer) -> tuple[bool, bool, bool]:
    """
    Returns which phases a rate quantity or a producer's rate control mode sums over.

    :param quantity: `RateQuantityTag` or `ProducerControlModeTag` rate mode, which share values.
    :returns: Whether oil, water and gas count.
    """
    if quantity == 0:
        return True, False, False
    if quantity == 1:
        return False, True, False
    if quantity == 2:
        return False, False, True
    if quantity == 3:
        return True, True, False
    return True, True, True


@numba.njit(cache=True, error_model="numpy")
def get_injected_phases(phase: Integer) -> tuple[bool, bool, bool]:
    """
    Returns which phase an injector's rate counts.

    :param phase: `FluidPhaseTag` of the injected phase.
    :returns: Whether oil, water and gas count.
    """
    return phase == 0, phase == 1, phase == 2


@numba.njit(cache=True, error_model="numpy")
def is_producer_rate_mode(mode: Integer) -> Boolean:
    """
    Whether a producer control mode holds the well to a rate.

    :param mode: A `ProducerControlModeTag` value.
    :returns: `True` for the oil, water, gas, liquid, reservoir volume and history modes.
    """
    return (0 <= mode <= 4) or mode == PRODUCER_HISTORY_RATE


@numba.njit(cache=True, error_model="numpy")
def is_well_stopped(
    open_status: Integer, is_injector: Boolean, mode: Integer, target_rate: Number
) -> Boolean:
    """
    Whether a well is solved as a stopped well: held to no flow in total whatever it was asked for.
    That is a well whose open status is stopped, and a producer held to a rate of zero.

    :param open_status: The well's open status.
    :param is_injector: Whether the well is an injector.
    :param mode: The control mode in effect, with a group's allocation in place.
    :param target_rate: The rate target in effect, with a group's allocation in place.
    :returns: `True` for a stopped well.
    """
    if open_status == STOPPED_WELL:
        return True
    return (not is_injector) and is_producer_rate_mode(mode) and target_rate == 0.0
