"""
Arrays for setting a case up, without needing to know `numpy`.

Each function takes lists, tuples, numbers or arrays, and returns a new ordinary `numpy` array
that is checked once: a value that is not a finite number or a switch, or a length that does not
fit the grid, is refused with a message that says so.

Without a `dtype`, `True` and `False` make a boolean array and numbers make a `float64` one. Ask
for any other type with `dtype`.

```python
import bores

grid = bores.make_cartesian_grid(
    nx=10, ny=10, nz=3, dx=100.0, dy=100.0, dz=10.0, origin=(0.0, 0.0, 5000.0)
)
porosity = bores.cells(grid, 0.2)
permeability = bores.layers(grid, [500.0, 50.0, 200.0])
regions = bores.cells(grid, 1, dtype=int)
active = bores.layers(grid, [True, True, False])
compressibility = bores.regions(grid, regions, {1: 3e-6})
```
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.types import Array1D, Boolean, Number, ScalarT

__all__ = ["array", "cells", "layers", "regions"]


@typing.overload
def array(values: npt.ArrayLike, *, dtype: type[ScalarT], name: str = ...) -> Array1D[ScalarT]: ...
@typing.overload
def array(
    values: npt.ArrayLike, *, dtype: npt.DTypeLike | None = ..., name: str = ...
) -> Array1D[typing.Any]: ...
def array(
    values: npt.ArrayLike, *, dtype: npt.DTypeLike | None = None, name: str = "values"
) -> Array1D[typing.Any]:
    """
    Makes a flat array of numbers or switches.

    :param values: A list, tuple or array of finite numbers, or of `True` and `False`.
    :param dtype: The type of the array. `None` gives `bool` for switches and `float64` for
        numbers. An integer type takes whole numbers only, and `bool` takes only 0 and 1.
    :param name: What the values are, for the error message.
    :returns: A new one-dimensional array.
    :raises ValidationError: If the values are not a flat list, or do not fit the type.
    """
    try:
        given = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a flat list of values: {exc}") from exc

    if given.ndim != 1:
        raise ValidationError(
            f"{name} must be a flat list of values; got {given.ndim} dimensions."
        )
    if given.dtype.kind not in "biuf":
        raise ValidationError(f"{name} must hold numbers or switches; got {given.dtype} values.")
    if not np.all(np.isfinite(given)):
        raise ValidationError(f"{name} holds a value that is not a finite number.")

    if dtype is None:
        dtype = np.bool_ if given.dtype.kind == "b" else np.float64

    kind = np.dtype(dtype).kind
    if kind == "b" and not np.all((given == 0) | (given == 1)):
        raise ValidationError(f"{name} must hold only `True` and `False`, or 1 and 0.")
    if kind in "iu" and not np.all(given == np.round(given)):
        raise ValidationError(f"{name} must hold whole numbers.")

    # A list or tuple was just converted, so that array is nobody else's. Anything else may be
    # the caller's own memory, which the result must not share
    result = given.astype(dtype, copy=not isinstance(values, (list, tuple)))
    return typing.cast("Array1D[typing.Any]", result)


@typing.overload
def cells(
    grid: Grid, value: npt.ArrayLike, *, dtype: type[ScalarT], name: str = ...
) -> Array1D[ScalarT]: ...
@typing.overload
def cells(
    grid: Grid, value: npt.ArrayLike, *, dtype: npt.DTypeLike | None = ..., name: str = ...
) -> Array1D[typing.Any]: ...
def cells(
    grid: Grid, value: npt.ArrayLike, *, dtype: npt.DTypeLike | None = None, name: str = "value"
) -> Array1D[typing.Any]:
    """
    Gives every cell of a grid a value.

    :param grid: The grid.
    :param value: One number for all cells, or one for each cell.
    :param dtype: The type of the array, as for `array`.
    :param name: What the values are, for the error message.
    :returns: One value per cell.
    :raises ValidationError: If there are neither one nor `grid.n_cells` finite numbers.
    """
    if np.ndim(value) == 0:
        single = array(np.atleast_1d(value), dtype=dtype, name=name)
        return np.full(grid.n_cells, single[0], dtype=single.dtype)

    result = array(value, dtype=dtype, name=name)
    if result.size != grid.n_cells:
        raise ValidationError(f"{name} has {result.size} values for {grid.n_cells} cells.")
    return result


@typing.overload
def layers(
    grid: Grid, per_layer: npt.ArrayLike, *, dtype: type[ScalarT], name: str = ...
) -> Array1D[ScalarT]: ...
@typing.overload
def layers(
    grid: Grid, per_layer: npt.ArrayLike, *, dtype: npt.DTypeLike | None = ..., name: str = ...
) -> Array1D[typing.Any]: ...
def layers(
    grid: Grid,
    per_layer: npt.ArrayLike,
    *,
    dtype: npt.DTypeLike | None = None,
    name: str = "per_layer",
) -> Array1D[typing.Any]:
    """
    Gives every cell the value of its layer, on a grid with `(i, j, k)` dimensions.

    :param grid: The grid.
    :param per_layer: One value per layer, the top layer first.
    :param dtype: The type of the array, as for `array`.
    :param name: What the values are, for the error message.
    :returns: One value per cell.
    :raises ValidationError: If the grid has no layers, or the number of values is not `nz`.
    """
    if grid.dimensions is None:
        raise ValidationError("This grid has no layers; give one value per cell with `cells`.")

    nx, ny, nz = grid.dimensions
    values = array(per_layer, dtype=dtype, name=name)
    if values.size != nz:
        raise ValidationError(f"{name} has {values.size} values for {nz} layers.")
    return typing.cast("Array1D[typing.Any]", np.repeat(values, nx * ny))


@typing.overload
def regions(
    grid: Grid,
    region: npt.ArrayLike,
    values: typing.Mapping[int, Number | Boolean],
    *,
    dtype: type[ScalarT],
    name: str = ...,
) -> Array1D[ScalarT]: ...
@typing.overload
def regions(
    grid: Grid,
    region: npt.ArrayLike,
    values: typing.Mapping[int, Number | Boolean],
    *,
    dtype: npt.DTypeLike | None = ...,
    name: str = ...,
) -> Array1D[typing.Any]: ...
def regions(
    grid: Grid,
    region: npt.ArrayLike,
    values: typing.Mapping[int, Number | Boolean],
    *,
    dtype: npt.DTypeLike | None = None,
    name: str = "values",
) -> Array1D[typing.Any]:
    """
    Gives every cell the value of its region.

    :param grid: The grid.
    :param region: The region number of each cell, or one number for all.
    :param values: The value of each region number.
    :param dtype: The type of the array, as for `array`.
    :param name: What the values are, for the error message.
    :returns: One value per cell.
    :raises ValidationError: If a cell is in a region that has no value.
    """
    if isinstance(region, np.ndarray) and region.dtype.kind in "iu" and region.ndim == 1:
        # It is only read here, so the caller's own array does
        numbers = region
        if numbers.size != grid.n_cells:
            raise ValidationError(f"region has {numbers.size} values for {grid.n_cells} cells.")
    else:
        numbers = cells(grid, region, dtype=np.int64, name="region")

    keys = array(np.asarray(list(values)), dtype=np.int64, name="region numbers")
    table = array(np.asarray(list(values.values())), dtype=dtype, name=name)
    result = np.empty(numbers.size, dtype=table.dtype)
    filled = 0
    # One pass for each region: they are few, and this holds one mask besides the result
    for key, value in zip(keys, table, strict=True):
        mask = numbers == key
        result[mask] = value
        filled += np.count_nonzero(mask)

    if filled != numbers.size:
        missing = sorted(set(numbers.tolist()) - set(keys.tolist()))
        raise ValidationError(f"No value for region(s) {missing}.")
    return typing.cast("Array1D[typing.Any]", result)
