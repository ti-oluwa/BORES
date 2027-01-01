"""
Arrays for setting a case up, without needing to know `numpy`.

Each function takes lists, tuples, numbers or arrays, and returns a new ordinary `numpy` array
that is checked once: a value that is not a finite number, or a length that does not fit the grid,
is refused with a message that says so.

```python
import bores

grid = bores.make_cartesian_grid(nx=10, ny=10, nz=3, dx=100.0, dy=100.0, dz=10.0, top_depth=5000.0)
porosity = bores.cells(grid, 0.2)
permeability = bores.layers(grid, [500.0, 50.0, 200.0])
regions = bores.cells(grid, 1, dtype=int)
compressibility = bores.regions(grid, regions, {1: 3e-6})
```
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.types import Number, NumberArray, OneDimension

__all__ = ["array", "cells", "layers", "regions"]


def array(
    values: npt.ArrayLike, *, dtype: npt.DTypeLike = np.float64, name: str = "values"
) -> NumberArray[OneDimension]:
    """
    Makes a flat array of finite numbers.

    :param values: A list, tuple or array of numbers.
    :param dtype: The type of the array. An integer type takes whole numbers only.
    :param name: What the values are, for the error message.
    :returns: A new one-dimensional array.
    :raises ValidationError: If the values are not a flat list of finite numbers of that type.
    """
    try:
        given = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a flat list of numbers: {exc}") from exc
    if given.ndim != 1:
        raise ValidationError(
            f"{name} must be a flat list of numbers; got {given.ndim} dimensions."
        )
    if given.dtype.kind not in "biuf":
        raise ValidationError(f"{name} must hold numbers only; got {given.dtype} values.")
    if not np.all(np.isfinite(given)):
        raise ValidationError(f"{name} holds a value that is not a finite number.")
    kind = np.dtype(dtype).kind
    if kind in "iu" and not np.all(given == np.round(given)):
        raise ValidationError(f"{name} must hold whole numbers.")
    return np.array(given, dtype=dtype)


def cells(
    grid: Grid, value: npt.ArrayLike, *, dtype: npt.DTypeLike = np.float64, name: str = "value"
) -> NumberArray[OneDimension]:
    """
    Gives every cell of a grid a value.

    :param grid: The grid.
    :param value: One number for all cells, or one for each cell.
    :param dtype: The type of the array.
    :param name: What the values are, for the error message.
    :returns: One value per cell.
    :raises ValidationError: If there are neither one nor `grid.n_cells` finite numbers.
    """
    if np.ndim(value) == 0:
        return np.full(grid.n_cells, array([value], dtype=dtype, name=name)[0], dtype=dtype)
    result = array(value, dtype=dtype, name=name)
    if result.size != grid.n_cells:
        raise ValidationError(f"{name} has {result.size} values for {grid.n_cells} cells.")
    return result


def layers(
    grid: Grid,
    per_layer: npt.ArrayLike,
    *,
    dtype: npt.DTypeLike = np.float64,
    name: str = "per_layer",
) -> NumberArray[OneDimension]:
    """
    Gives every cell the value of its layer, on a grid with `(i, j, k)` dimensions.

    :param grid: The grid.
    :param per_layer: One value per layer, the top layer first.
    :param dtype: The type of the array.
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
    return np.repeat(values, nx * ny)


def regions(
    grid: Grid,
    region: npt.ArrayLike,
    values: typing.Mapping[int, Number],
    *,
    dtype: npt.DTypeLike = np.float64,
    name: str = "values",
) -> NumberArray[OneDimension]:
    """
    Gives every cell the value of its region.

    :param grid: The grid.
    :param region: The region number of each cell, or one number for all.
    :param values: The value of each region number.
    :param dtype: The type of the array.
    :param name: What the values are, for the error message.
    :returns: One value per cell.
    :raises ValidationError: If a cell is in a region that has no value.
    """
    numbers = cells(grid, region, dtype=np.int64, name="region")
    keys = array(list(values), dtype=np.int64, name="region numbers")
    table = array(list(values.values()), dtype=dtype, name=name)
    order = np.argsort(keys)
    keys, table = keys[order], table[order]
    positions = np.searchsorted(keys, numbers).clip(max=keys.size - 1)
    if keys.size == 0 or np.any(keys[positions] != numbers):
        missing = sorted(set(numbers.tolist()) - set(keys.tolist()))
        raise ValidationError(f"No value for region(s) {missing}.")
    return table[positions]
