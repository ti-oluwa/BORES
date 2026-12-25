"""
Parameter variations for an ensemble: a grid, uniform random draws and a Latin hypercube.

Each helper returns a list of parameter dictionaries, one per member, with plain Python numbers
so they print, compare and serialise cleanly. The random ones need a seed and use a numpy
`Generator`, so the same seed gives the same members on every machine and run.

References:
    McKay, M. D., Beckman, R. J. and Conover, W. J. (1979). A comparison of three methods for
        selecting values of input variables in the analysis of output from a computer code.
        Technometrics 21(2), 239-245.

`sample_latin_hypercube` draws the stratified form: each range is cut into `count` equal strata,
one value is drawn in each, and the strata of different parameters are paired by a random
permutation. It does not optimize the design (no maximin or correlation control).
"""

import itertools
import math
import typing

import numpy as np

from bores.errors import ValidationError
from bores.types import Integer, Number

__all__ = ["sample_grid", "sample_latin_hypercube", "sample_uniform"]

Ranges = typing.Mapping[str, tuple[Number, Number]]
"""Parameter name to its `(low, high)` bounds."""


def sample_grid(**axes: typing.Sequence[typing.Any]) -> list[dict[str, typing.Any]]:
    """
    Take every combination of the values of each axis.

    The last axis changes fastest, as in nested loops written in the order given.

    :param axes: Parameter name to the values it takes.
    :returns: One dictionary per combination. No axes gives one empty dictionary.
    :raises ValidationError: If an axis has no values.
    """
    for name, values in axes.items():
        if len(values) == 0:
            raise ValidationError(f"Axis {name!r} has no values.")

    names = list(axes)
    return [
        dict(zip(names, combination, strict=True))
        for combination in itertools.product(*axes.values())
    ]


def sample_uniform(ranges: Ranges, *, count: Integer, seed: Integer) -> list[dict[str, float]]:
    """
    Draw independent uniform values for each parameter.

    :param ranges: Parameter name to `(low, high)`.
    :param count: Members to draw.
    :param seed: Seed of the random generator.
    :returns: `count` dictionaries.
    :raises ValidationError: If `count` is below one or a range is empty or not finite.
    """
    names, lows, highs = _check_ranges(ranges=ranges, count=count)
    generator = np.random.default_rng(seed)
    unit = generator.random(size=(int(count), len(names)))
    return _scale(unit=unit, names=names, lows=lows, highs=highs)


def sample_latin_hypercube(
    ranges: Ranges, *, count: Integer, seed: Integer
) -> list[dict[str, float]]:
    """
    Draw a Latin hypercube: each parameter's range is cut into `count` equal strata and every
    stratum is used exactly once, at a random place inside it, with the strata of different
    parameters paired at random.

    :param ranges: Parameter name to `(low, high)`.
    :param count: Members to draw.
    :param seed: Seed of the random generator.
    :returns: `count` dictionaries.
    :raises ValidationError: If `count` is below one or a range is empty or not finite.
    """
    names, lows, highs = _check_ranges(ranges=ranges, count=count)
    generator = np.random.default_rng(seed)
    size = int(count)
    unit = np.empty((size, len(names)), dtype=np.float64)
    for column in range(len(names)):
        strata = generator.permutation(size)
        unit[:, column] = (strata + generator.random(size=size)) / size
    return _scale(unit=unit, names=names, lows=lows, highs=highs)


def _check_ranges(*, ranges: Ranges, count: Integer) -> tuple[list[str], np.ndarray, np.ndarray]:
    if count < 1:
        raise ValidationError(f"`count` must be at least 1, got {count}.")
    names = list(ranges)
    lows = np.empty(len(names), dtype=np.float64)
    highs = np.empty(len(names), dtype=np.float64)
    for index, name in enumerate(names):
        low, high = ranges[name]
        if not (math.isfinite(low) and math.isfinite(high)) or low > high:
            raise ValidationError(
                f"Range of {name!r} must be finite with low <= high, got ({low}, {high})."
            )
        lows[index], highs[index] = low, high
    return names, lows, highs


def _scale(
    *, unit: np.ndarray, names: list[str], lows: np.ndarray, highs: np.ndarray
) -> list[dict[str, float]]:
    values = lows + unit * (highs - lows)
    return [dict(zip(names, map(float, row), strict=True)) for row in values]
