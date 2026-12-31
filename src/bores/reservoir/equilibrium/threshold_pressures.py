"""
`THPRES`: threshold pressures between equilibration regions.

The records are resolved once, when the deck is loaded, into a `RegionThresholdPressures` table
with one entry per pair of regions. The solver gives each connection that joins the two regions
of a pair that threshold when it is built, so nothing here is read while a run is going.
"""

import warnings

import attrs
import numpy as np

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.types import IntCellArray, Integer, NumberArray, OneDimension, UnitSystem
from bores.units import UnitConversionTable, get_conversion_factors

__all__ = [
    "PAIR_SHIFT",
    "RegionThresholdPressures",
    "build_region_threshold_pressures",
    "get_pair_keys",
]

PAIR_SHIFT: Integer = 32
"""Bits the smaller region number is shifted by in the key of a pair of regions."""


def get_pair_keys(*, first: IntCellArray, second: IntCellArray) -> NumberArray[OneDimension]:
    """
    The key of each pair of regions, the same whichever region of the pair is given first.

    :param first: A region number for each pair.
    :param second: The other region number for each pair.
    :returns: `(smaller << 32) | larger` of each pair, as int64.
    """
    first = np.asarray(first, dtype=np.int64)  # type: ignore[assignment]
    second = np.asarray(second, dtype=np.int64)  # type: ignore[assignment]
    return (np.minimum(first, second) << PAIR_SHIFT) | np.maximum(first, second)  # type: ignore[return-value]


@attrs.frozen(slots=True)
class RegionThresholdPressures:
    """
    The `THPRES` threshold pressures of the pairs of equilibration regions the deck names.

    Flow of a phase across a connection that joins the two regions of a pair needs a potential
    difference above the pair's threshold, whichever region the flow is towards.
    """

    pair_keys: IntCellArray
    """Shape `(n_pairs,)`, ascending. `(smaller << 32) | larger` of each pair of regions."""

    pressures: NumberArray[OneDimension]
    """
    Shape `(n_pairs,)`, the threshold of each pair in `unit_system`, `NaN` for a pair whose
    threshold the deck defaults, which is then the pressure difference between the regions at the
    start of the run.
    """

    unit_system: UnitSystem
    """The unit system of `pressures`."""

    def convert(
        self, target: UnitSystem, /, *, table: UnitConversionTable | None = None
    ) -> "RegionThresholdPressures":
        """
        Returns the thresholds in another unit system.

        :param target: The unit system to convert to.
        :param table: A custom conversion table, `None` for the default.
        :returns: The thresholds in `target` units, `self` if they are in them already.
        """
        if target == self.unit_system:
            return self
        factor = get_conversion_factors(self.unit_system, target, table=table)["pressure"]
        return attrs.evolve(self, pressures=self.pressures * factor, unit_system=target)


def build_region_threshold_pressures(deck_file: DeckFile) -> RegionThresholdPressures | None:
    """
    Resolves the deck's `THPRES` records into a table.

    A later record for the same pair of regions, in either order, replaces an earlier one. The
    records count only when the deck lists `THPRES` in `EQLOPTS`.

    :param deck_file: The deck.
    :returns: The table, or `None` if the deck has no `THPRES` records or does not switch them on.
    :raises ValidationError: If a record has a region number below one, or a negative threshold.
    :warns UserWarning: If the records are given but `EQLOPTS` does not list `THPRES`, or a record
        pairs a region with itself.
    """
    records = deck_file.get("THPRES")
    if not records:
        return None

    listed = {str(option).upper() for option in deck_file.get("EQLOPTS") or ()}
    if "THPRES" not in listed:
        warnings.warn(
            "The deck has `THPRES` records but `EQLOPTS` does not list `THPRES`, so the "
            "threshold pressures are ignored.",
            stacklevel=2,
        )
        return None

    thresholds: dict[int, float] = {}
    for record in records:
        first = record["from_region"]
        second = record["to_region"]
        if first < 1 or second < 1:
            raise ValidationError(
                f"`THPRES` names region {min(first, second)}; region numbers start at 1."
            )
        pressure = record["threshold_pressure"]
        if pressure is not None and not pressure >= 0.0:
            raise ValidationError(
                f"`THPRES` between regions {first} and {second} has the threshold {pressure}; "
                "it must not be negative."
            )
        if first == second:
            warnings.warn(
                f"`THPRES` pairs region {first} with itself, which has no connections between "
                "its regions, so the record is ignored.",
                stacklevel=2,
            )
            continue
        key = int(get_pair_keys(first=np.array([first]), second=np.array([second]))[0])  # type: ignore[arg-type]
        thresholds[key] = np.nan if pressure is None else float(pressure)

    if not thresholds:
        return None
    keys = np.array(sorted(thresholds), dtype=np.int64)
    return RegionThresholdPressures(
        pair_keys=keys,  # type: ignore[arg-type]
        pressures=np.array([thresholds[int(key)] for key in keys], dtype=np.float64),  # type: ignore[arg-type]
        unit_system=deck_file.unit_system,
    )
