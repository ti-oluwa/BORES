import logging
import math
import typing

import numba  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
from numba.extending import overload  # type: ignore[import-untyped]

from bores.precision import get_dtype
from bores.types import (
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
)

logger = logging.getLogger(__name__)

__all__ = ["array", "clip", "is_array"]


def array(obj: typing.Any, **kwargs: typing.Any):
    """
    Wraps `np.array` to enforce the global dtype.

    :param obj: Object to convert to numpy array
    :param kwargs: Additional keyword arguments for `np.array`
    :return: return value of `np.array`
    """
    kwargs.setdefault("dtype", get_dtype())
    return np.array(obj, **kwargs)


@numba.vectorize(cache=True)
def clip(val, min_, max_):
    return np.maximum(np.minimum(val, max_), min_)


@numba.njit(cache=True)
def clip_scalar(value: float, min_val: float, max_val: float) -> float:
    if value < min_val:
        return min_val
    elif value > max_val:
        return max_val
    return value


@typing.overload
def is_array(x: npt.NDArray) -> typing.TypeGuard[npt.NDArray]: ...
@typing.overload
def is_array(x: typing.Any) -> typing.TypeGuard[npt.NDArray]: ...
@numba.njit(cache=True)
def is_array(x: typing.Any) -> bool:
    return hasattr(x, "shape") and isinstance(x.shape, tuple)


@numba.njit(cache=True)
def _apply_mask_2d(a: npt.NDArray, mask: npt.NDArray, values: npt.NDArray) -> None:
    """
    Applies values (scalar or array) to a 2D array where mask is True (in-place).

    :param a: 2D array to modify
    :param mask: 2D boolean mask with same shape as a
    :param values: scalar or 2D array of values to assign where mask is True
    """
    nx, ny = a.shape
    for i in numba.prange(nx):  # type: ignore
        for j in range(ny):
            if mask[i, j]:
                a[i, j] = values[i, j]


@numba.njit(cache=True)
def _apply_mask_3d(a: npt.NDArray, mask: npt.NDArray, values: npt.NDArray) -> None:
    """
    Applies values (scalar or array) to a 3D array where mask is True (in-place).

    :param a: 3D array to modify
    :param mask: 3D boolean mask with same shape as a
    :param values: scalar or 3D array of values to assign where mask is True
    """
    nx, ny, nz = a.shape
    for i in numba.prange(nx):  # type: ignore
        for j in range(ny):
            for k in range(nz):
                if mask[i, j, k]:
                    a[i, j, k] = values[i, j, k]


@numba.njit(cache=True)
def _apply_mask_nd(a: npt.NDArray, mask: npt.NDArray, values: npt.NDArray) -> None:
    """
    Applies values (scalar or array) to an N-dimensional array where mask is True (in-place).

    :param a: N-dimensional array to modify
    :param mask: N-dimensional boolean mask with same shape as a
    :param values: scalar or N-dimensional array of values to assign where mask is True
    """
    for idx in np.ndindex(a.shape):
        if mask[idx]:
            a[idx] = values[idx]


@numba.njit(cache=True)
def apply_mask(a: npt.NDArray, mask: npt.NDArray, values: npt.NDArray) -> None:
    """
    Applies scalar or array values to an array where the mask is True.

    :param a: Array to modify (2D, 3D, or N-dimensional)
    :param mask: Boolean mask with same shape as a
    :param values: scalar or array of values to assign where mask is True
    """
    ndim = a.ndim
    if ndim == 2:
        _apply_mask_2d(a, mask, values)
    elif ndim == 3:
        _apply_mask_3d(a, mask, values)
    else:
        _apply_mask_nd(a, mask, values)


@numba.njit(cache=True)
def _get_mask_2d(a: npt.NDArray, mask: npt.NDArray, fill_value: float):
    """
    Returns a new 2D array where values are kept if mask is True, otherwise replaced with fill_value.

    :param a: 2D input array
    :param mask: 2D boolean mask with same shape as a
    :param fill_value: Scalar value to fill where mask is False
    :return: 2D array with masked values applied
    """
    nx, ny = a.shape
    out = np.empty_like(a)
    for i in numba.prange(nx):  # type: ignore
        for j in range(ny):
            if mask[i, j]:
                out[i, j] = a[i, j]
            else:
                out[i, j] = fill_value
    return out


@numba.njit(cache=True)
def _get_mask_3d(a: npt.NDArray, mask: npt.NDArray, fill_value: float):
    """
    Returns a new 3D array where values are kept if mask is True, otherwise replaced with fill_value.

    :param a: 3D input array
    :param mask: 3D boolean mask with same shape as a
    :param fill_value: Scalar value to fill where mask is False
    :return: 3D array with masked values applied
    """
    nx, ny, nz = a.shape
    out = np.empty_like(a)
    for i in numba.prange(nx):  # type: ignore
        for j in range(ny):
            for k in range(nz):
                if mask[i, j, k]:
                    out[i, j, k] = a[i, j, k]
                else:
                    out[i, j, k] = fill_value
    return out


@numba.njit(cache=True)
def _get_mask_nd(a: npt.NDArray, mask: npt.NDArray, fill_value: float):
    """
    Returns a new N-dimensional array where values are kept if mask is True, otherwise replaced with fill_value.

    :param a: N-dimensional input array
    :param mask: N-dimensional boolean mask with same shape as a
    :param fill_value: Scalar value to fill where mask is False
    :return: N-dimensional array with masked values applied
    """
    out = np.empty_like(a)
    for idx in np.ndindex(a.shape):
        if mask[idx]:
            out[idx] = a[idx]
        else:
            out[idx] = fill_value
    return out


@numba.njit(cache=True)
def get_mask(a: npt.NDArray, mask: npt.NDArray, fill_value: float = np.nan):
    """
    Returns a masked copy of an array.

    :param a: Input array (2D, 3D, or N-dimensional)
    :param mask: Boolean mask with same shape as a
    :param fill_value: Scalar value to fill where mask is False
    :return: Array with masked values applied
    """
    ndim = a.ndim
    if ndim == 2:
        return _get_mask_2d(a, mask, fill_value)
    elif ndim == 3:
        return _get_mask_3d(a, mask, fill_value)
    return _get_mask_nd(a, mask, fill_value)


# When used in pure-python, this called
def min_(x) -> np.floating[typing.Any]:
    if isinstance(x, float):
        return x  # type: ignore[return-value]
    return np.min(x)


def max_(x) -> np.floating[typing.Any]:
    if isinstance(x, float):
        return x  # type: ignore[return-value]
    return np.max(x)


# In numba context, these overloads are used
@overload(min_)
def min_overload(x):
    # SCALAR CASE
    if isinstance(x, numba.types.Number):

        def impl(x):
            return x

        return impl

    # ARRAY CASE
    if isinstance(x, numba.types.Array):

        def impl(x):
            return np.min(x)

        return impl


@overload(max_)
def max_overload(x):
    if isinstance(x, numba.types.Number):

        def impl(x):
            return x

        return impl

    if isinstance(x, numba.types.Array):

        def impl(x):
            return np.max(x)

        return impl


def atleast_1d(x, dtype: npt.DTypeLike = None) -> npt.NDArray:  # type: ignore
    return np.atleast_1d(x)


@overload(atleast_1d)
def overload_to_1d(x, dtype=None):

    if isinstance(dtype, numba.types.NoneType) or dtype is None:
        target_dtype = np.float64

    elif isinstance(dtype, numba.types.DTypeSpec):
        target_dtype = dtype.dtype

    else:
        return None  # no match

    # array case
    if isinstance(x, numba.types.Array):

        def impl(x, dtype=None):  # type: ignore
            return x

        return impl

    # scalar case
    if isinstance(x, (numba.types.Float, numba.types.Integer)):

        def impl(x, dtype=None):
            a = np.empty(1, dtype=target_dtype)
            a[0] = x
            return a

        return impl

    return None


def is_scalar_like(value):
    return np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0)


@typing.overload
def scale(a: NumberArray[NDimension], /, factor: Number) -> NumberArray[NDimension]: ...
@typing.overload
def scale(a: Number, /, factor: Number) -> Number: ...
@typing.overload
def scale(a: None, /, factor: Number) -> None: ...
def scale(
    a: NumberOrArray[NDimension] | None, /, factor: Number
) -> NumberOrArray[NDimension] | None:
    """Returns `a * factor` as the same dtype; identity when factor == 1."""
    if a is None or factor == 1:
        return a

    result = a * factor
    if isinstance(a, np.ndarray):
        result = result.astype(a.dtype, copy=False)  # type: ignore[attr-defined]
    return typing.cast("NumberOrArray[NDimension]", result)


@typing.overload
def scale_non_empty(a: NumberArray[NDimension], /, factor: Number) -> NumberArray[NDimension]: ...
@typing.overload
def scale_non_empty(a: Number, /, factor: Number) -> Number: ...
@typing.overload
def scale_non_empty(a: None, /, factor: Number) -> None: ...
def scale_non_empty(
    a: NumberOrArray[NDimension] | None, /, factor: Number
) -> NumberOrArray[NDimension] | None:
    """Scales only if the optional array or float is non-empty and truthy."""
    if isinstance(a, np.ndarray):
        non_empty = a is not None and a.size > 0
    else:
        non_empty = bool(a)
    return scale(a, factor) if non_empty else a


@typing.overload
def scale_and_offset(
    a: NumberArray[NDimension], /, factor: Number, offset: Number
) -> NumberArray[NDimension]: ...
@typing.overload
def scale_and_offset(a: Number, /, factor: Number, offset: Number) -> Number: ...
@typing.overload
def scale_and_offset(a: None, /, factor: Number, offset: Number) -> None: ...
def scale_and_offset(
    a: NumberOrArray[NDimension] | None, /, factor: Number, offset: Number
) -> NumberOrArray[NDimension] | None:
    """Returns `a * factor + offset` as the same dtype; identity when trivial."""
    if a is None or (factor == 1 and offset == 0):
        return a

    result = (a * factor) + offset
    if isinstance(a, np.ndarray):
        result = result.astype(a.dtype, copy=False)  # type: ignore[attr-defined]
    return typing.cast("NumberOrArray[NDimension]", result)


def none_if_nan(value: Number) -> Number | None:
    """
    Returns `value`, or `None` if it's `NaN`.

    :param value: A possibly-`NaN` number read from a compiled array.
    :returns: `value`, or `None` if it's `NaN`.
    """
    return None if math.isnan(value) else value
