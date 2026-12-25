"""
How a saturation function table is turned into the curve its kernels evaluate.

References:
    Fritsch, F. N. and Carlson, R. E. (1980). Monotone piecewise cubic interpolation. SIAM Journal
        on Numerical Analysis 17(2), 238-246.

`smooth` curves use monotone piecewise cubic (PCHIP) interpolation, which cannot overshoot the
table values; `linear` curves are plain piecewise linear interpolation.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.blackoil.interpolation import CubicCurve
from bores.blackoil.satfunc.utils import build_pchip_interpolant
from bores.errors import ValidationError
from bores.types import Integer, Number, Spacing

__all__ = [
    "CURVE_INTERPOLATIONS",
    "DEFAULT_CURVE_INTERPOLATION",
    "LINEAR_CURVE_KNOT_OFFSET",
    "CurveInterpolation",
    "build_curve_interpolant",
    "validate_curve_interpolation",
]

CurveInterpolation = typing.Literal["linear", "smooth"]
"""
How a table is interpolated between its points: `"linear"` follows the straight segments the
table gives, and `"smooth"` fits a monotone cubic through them, after adding points to it.
"""

CURVE_INTERPOLATIONS: tuple[CurveInterpolation, ...] = ("linear", "smooth")
"""Every `CurveInterpolation`."""

DEFAULT_CURVE_INTERPOLATION: CurveInterpolation = "linear"
"""The interpolation of a table that is not given one."""

LINEAR_CURVE_KNOT_OFFSET = 1e-6
"""
Distance, in saturation, either side of each table point at which a linear curve has an extra knot.
The knots round each corner over that distance, so the curve and its slope are continuous for the
kernels, and it follows the table's segments everywhere else.
"""


def validate_curve_interpolation(curve_interpolation: str) -> CurveInterpolation:
    """
    Checks a curve interpolation.

    :param curve_interpolation: The value to check.
    :returns: The same value, typed.
    :raises ValidationError: If it is not one of `CURVE_INTERPOLATIONS`.
    """
    if curve_interpolation not in CURVE_INTERPOLATIONS:
        raise ValidationError(
            f"`curve_interpolation` must be one of {list(CURVE_INTERPOLATIONS)}, "
            f"got {curve_interpolation!r}."
        )
    return typing.cast(CurveInterpolation, curve_interpolation)


def build_curve_interpolant(
    *,
    reference_saturation: npt.NDArray,
    values: npt.NDArray,
    curve_interpolation: CurveInterpolation,
    number_of_base_points: Integer,
    number_of_endpoint_extra_points: Integer,
    spacing: Spacing,
    minimum_scale_span: Number | None = None,
    dtype: npt.DTypeLike = np.float64,
) -> tuple[CubicCurve, CubicCurve]:
    """
    Builds the curve of a relative permeability or capillary pressure table and its derivative.

    A `"smooth"` curve is a monotone cubic fitted through the points of the table, after
    expanding them (see `build_pchip_interpolant`). A `"linear"` curve is not expanded: it has
    the table's points, and a knot at `LINEAR_CURVE_KNOT_OFFSET` either side of each, with the
    value of the straight segment there, so it follows the segments of the table.

    :param reference_saturation: Strictly increasing saturations of the table.
    :param values: Value of the table at each saturation.
    :param curve_interpolation: How to interpolate between the points.
    :param number_of_base_points: Target number of points of a smooth curve.
    :param number_of_endpoint_extra_points: Extra points in each end region of a smooth curve.
    :param spacing: Spacing of the added points of a smooth curve.
    :param minimum_scale_span: Smallest saturation span a smooth curve is expanded over.
    :param dtype: Floating-point dtype of the added points.
    :returns: The curve and its derivative.
    :raises ValidationError: If `curve_interpolation` is not one of `CURVE_INTERPOLATIONS`.
    """
    validate_curve_interpolation(curve_interpolation)
    if curve_interpolation == "smooth":
        return build_pchip_interpolant(
            reference_saturation=reference_saturation,
            values=values,
            number_of_base_points=number_of_base_points,
            number_of_endpoint_extra_points=number_of_endpoint_extra_points,
            spacing=spacing,
            minimum_scale_span=minimum_scale_span,
            dtype=dtype,
        )

    points = np.asarray(reference_saturation, dtype=np.float64)
    table_values = np.asarray(values, dtype=np.float64)
    offset = np.minimum(LINEAR_CURVE_KNOT_OFFSET, np.diff(points) / 4.0)
    knots = np.unique(np.concatenate((points, points[1:] - offset, points[:-1] + offset)))
    return build_pchip_interpolant(
        reference_saturation=knots,
        values=np.interp(knots, points, table_values),
        number_of_base_points=0,
        number_of_endpoint_extra_points=0,
        spacing=spacing,
        minimum_scale_span=minimum_scale_span,
        dtype=dtype,
    )
