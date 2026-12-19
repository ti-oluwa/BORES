"""Helpers for checking an analytic Jacobian against finite differences."""

from collections.abc import Callable

import numpy as np

from bores.types import FloatArray, Number, OneDimension, TwoDimensions


def finite_difference_jacobian(
    *,
    residual: Callable[[FloatArray[OneDimension]], FloatArray[OneDimension]],
    x: FloatArray[OneDimension],
    relative_step: Number = 1e-7,
    absolute_steps: FloatArray[OneDimension] | None = None,
) -> FloatArray[TwoDimensions]:
    """
    Central-difference Jacobian of `residual` at `x`.

    :param residual: Maps a flat vector of unknowns to a flat vector of residuals.
    :param x: The point to differentiate at.
    :param relative_step: Step as a fraction of each unknown's magnitude, floored at the fraction
        itself so that an unknown of zero still moves.
    :param absolute_steps: Optional per-column steps that replace the relative rule, for unknowns
        whose scale is far from 1 (a ratio of 1e-5 next to a pressure of 3000).
    :returns: Shape `(len(residual(x)), len(x))`.
    """
    n = x.size
    columns = []
    for index in range(n):
        step = (
            relative_step * max(abs(x[index]), 1.0)
            if absolute_steps is None
            else absolute_steps[index]
        )
        plus, minus = x.copy(), x.copy()
        plus[index] += step
        minus[index] -= step
        columns.append((residual(plus) - residual(minus)) / (2.0 * step))
    return np.stack(columns, axis=1)


def assert_jacobian_close(
    *,
    analytic: FloatArray[TwoDimensions],
    numeric: FloatArray[TwoDimensions],
    rtol: Number = 1e-5,
    atol_fraction: Number = 1e-8,
) -> None:
    """
    Asserts two Jacobians agree entry by entry, with an absolute floor scaled to the largest entry
    so that structural zeros are not compared by ratio.

    :param analytic: The Jacobian under test.
    :param numeric: The finite-difference reference.
    :param rtol: Relative tolerance.
    :param atol_fraction: Absolute tolerance as a fraction of the largest entry of `numeric`.
    """
    np.testing.assert_allclose(
        analytic, numeric, rtol=rtol, atol=atol_fraction * np.abs(numeric).max()
    )
