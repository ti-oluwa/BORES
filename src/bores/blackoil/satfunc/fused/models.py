"""
The models backend: Brooks-Corey and LET relative permeability models, and the Brooks-Corey,
Leverett J and van Genuchten capillary pressure models, written straight into the cache fields.

A model of a region that is every cell computes its fields where the cache keeps them, instead
of in arrays of its own that are then copied over. The relative permeability models run on one
thread when the region is smaller than `SERIAL_CELLS`, where launching the threads costs more
than they save. A capillary pressure model also fills the gas-water fields with zeros, as the
tables do. End-point overrides, one value per cell of the region, and the rock of a Leverett J
model are passed on as they are.

A region that is a list of cells falls back to the tables: the inputs would be gathered and the
results scattered either way, which is what the fallback does, so a pass here would gain
nothing.
"""

import typing

import numpy as np

from bores.blackoil.satfunc.capillary_pressure.models import (
    BrooksCoreyCapillaryPressureTable,
    LeverettJCapillaryPressureTable,
    VanGenuchtenCapillaryPressureTable,
)
from bores.blackoil.satfunc.fused.common import RELPERM_FIELD_COUNT, FusedRequest
from bores.blackoil.satfunc.relperm.mixing_rules import get_builtin_rule_id
from bores.blackoil.satfunc.relperm.models.brooks_corey import BrooksCoreyRelPermTable
from bores.blackoil.satfunc.relperm.models.let import LETRelPermTable
from bores.types import Boolean

__all__ = ["evaluate_capillary_pressure_model", "evaluate_relperm_model"]

RELPERM_MODELS = (BrooksCoreyRelPermTable, LETRelPermTable)
"""The relative permeability models whose `evaluate_with_derivatives` takes the cache fields as `out`."""

CAPILLARY_PRESSURE_MODELS = (
    BrooksCoreyCapillaryPressureTable,
    LeverettJCapillaryPressureTable,
    VanGenuchtenCapillaryPressureTable,
)
"""The capillary pressure models whose `evaluate_with_derivatives` takes the cache fields as `out`."""

CAPILLARY_PRESSURE_FIELDS = slice(12, 20)
"""Where the capillary pressure fields are in the cache."""


def can_write_relperm_model_into_cache(request: FusedRequest) -> Boolean:
    """
    Tells whether a region's model computes straight into the cache fields.

    :param request: The region.
    :returns: `True` for a Brooks-Corey or LET table with a built-in mixing rule, in a region that
        is every cell and not scaled as a table is, when the saturations and the twelve leading
        fields are contiguous float64 arrays of one size.
    """
    table = request.tables.relative_permeability
    if request.cells is not None or request.endpoints is not None:
        return False
    if type(table) not in RELPERM_MODELS:
        return False

    model = typing.cast("BrooksCoreyRelPermTable | LETRelPermTable", table)
    if get_builtin_rule_id(model.mixing_rule) is None:
        return False
    arrays = (
        request.water_saturation,
        request.oil_saturation,
        request.gas_saturation,
        *request.fields[:RELPERM_FIELD_COUNT],
    )
    return all(
        isinstance(array, np.ndarray)
        and array.dtype == np.float64
        and array.ndim == 1
        and array.flags.c_contiguous
        and len(array) == len(arrays[0])
        for array in arrays
    )


def evaluate_relperm_model(request: FusedRequest) -> Boolean:
    """
    Evaluates a region's relative permeability model into the cache fields, if it can.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    """
    if not can_write_relperm_model_into_cache(request):
        return False
    request.tables.relative_permeability.evaluate_with_derivatives(
        water_saturation=request.water_saturation,
        oil_saturation=request.oil_saturation,
        gas_saturation=request.gas_saturation,
        out=tuple(request.fields[:RELPERM_FIELD_COUNT]),
        **(request.relperm_overrides or {}),
    )
    return True


def can_write_capillary_pressure_model_into_cache(request: FusedRequest) -> Boolean:
    """
    Tells whether a region's capillary pressure model computes straight into the cache fields.

    :param request: The region.
    :returns: `True` for a Brooks-Corey, Leverett J or van Genuchten model in a region that is
        every cell and not scaled as a table is, when the saturations and the capillary pressure
        fields are contiguous float64 arrays of one size.
    """
    if request.cells is not None or request.endpoints is not None:
        return False
    if type(request.tables.capillary_pressure) not in CAPILLARY_PRESSURE_MODELS:
        return False

    arrays = (
        request.water_saturation,
        request.oil_saturation,
        request.gas_saturation,
        *request.fields[CAPILLARY_PRESSURE_FIELDS],
    )
    return all(
        isinstance(array, np.ndarray)
        and array.dtype == np.float64
        and array.ndim == 1
        and array.flags.c_contiguous
        and len(array) == len(arrays[0])
        for array in arrays
    )


def evaluate_capillary_pressure_model(request: FusedRequest) -> Boolean:
    """
    Evaluates a region's capillary pressure model into the cache fields, if it can.

    :param request: The region.
    :returns: `True` if the fields were written, `False` if the table must be read the usual way,
        in which case nothing was written.
    :raises ValidationError: If a saturation is outside `[0, 1]`.
    """
    if not can_write_capillary_pressure_model_into_cache(request):
        return False

    fields = request.fields
    # The model gives the oil-water and gas-oil pressures, then its four derivatives
    outputs = (fields[12], fields[13], fields[15], fields[16], fields[18], fields[17])
    table = typing.cast("BrooksCoreyCapillaryPressureTable", request.tables.capillary_pressure)
    table.evaluate_with_derivatives(
        water_saturation=request.water_saturation,
        oil_saturation=request.oil_saturation,
        gas_saturation=request.gas_saturation,
        out=outputs,
        **(request.capillary_pressure_overrides or {}),
        **(request.capillary_pressure_rock or {}),
    )
    fields[14].fill(0.0)
    fields[19].fill(0.0)
    return True
