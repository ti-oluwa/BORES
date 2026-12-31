"""Arrays whose shape NumPy loses (a reshape, a slice, a concatenation) given the shape they have."""

import typing

import numpy as np

from bores.types import (
    BooleanArray,
    IntArray,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = ["as_logical_vector", "as_matrix", "as_number_vector", "as_whole_vector"]


def as_number_vector(values: typing.Any) -> NumberArray[OneDimension]:
    """
    Gives values as a one-dimensional array of numbers, copying only if they are not an array.

    :param values: An array that is one-dimensional, or a sequence of numbers.
    :returns: The array.
    """
    return typing.cast("NumberArray[OneDimension]", np.asarray(values))


def as_whole_vector(values: typing.Any) -> IntArray[OneDimension]:
    """
    Gives values as a one-dimensional array of integers, copying only if they are not an array.

    :param values: An array that is one-dimensional and of integers, or a sequence of them.
    :returns: The array.
    """
    return typing.cast("IntArray[OneDimension]", np.asarray(values))


def as_logical_vector(values: typing.Any) -> BooleanArray[OneDimension]:
    """
    Gives values as a one-dimensional array of logicals, copying only if they are not an array.

    :param values: An array that is one-dimensional and of logicals, or a sequence of them.
    :returns: The array.
    """
    return typing.cast("BooleanArray[OneDimension]", np.asarray(values))


def as_matrix(values: typing.Any) -> NumberArray[TwoDimensions]:
    """
    Gives values as a two-dimensional array of numbers, copying only if they are not an array.

    :param values: An array that is two-dimensional, or a sequence of sequences of numbers.
    :returns: The array.
    """
    return typing.cast("NumberArray[TwoDimensions]", np.asarray(values))
