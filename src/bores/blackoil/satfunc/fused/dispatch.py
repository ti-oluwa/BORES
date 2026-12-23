"""
The dispatcher: picks the backend for each half of a region.

See the package docstring for the backends and what falls back.
"""

import typing

from bores.blackoil.satfunc.fused import models, tables
from bores.blackoil.satfunc.fused.common import FusedRequest, FusedResult
from bores.blackoil.satfunc.fused.hysteresis.blended import evaluate_blended_killough_relperm_table
from bores.blackoil.satfunc.fused.hysteresis.carlson import evaluate_carlson_relperm_table
from bores.blackoil.satfunc.fused.hysteresis.killough import evaluate_killough_relperm_table
from bores.types import Boolean

__all__ = [
    "CAPILLARY_PRESSURE_BACKENDS",
    "RELPERM_BACKENDS",
    "FusedRequest",
    "FusedResult",
    "evaluate",
]

Backend = typing.Callable[[FusedRequest], Boolean]
"""Writes one half of a region's cache fields and says whether it could."""

RELPERM_BACKENDS: tuple[Backend, ...] = (
    tables.evaluate_relperm_table,
    tables.evaluate_two_phase_relperm_table,
    evaluate_carlson_relperm_table,
    evaluate_killough_relperm_table,
    evaluate_blended_killough_relperm_table,
    models.evaluate_relperm_model,
)
"""The relative permeability backends, in the order they are tried."""

CAPILLARY_PRESSURE_BACKENDS: tuple[Backend, ...] = (
    tables.evaluate_capillary_pressure_table,
    tables.evaluate_two_phase_capillary_pressure_table,
    models.evaluate_capillary_pressure_model,
)
"""The capillary pressure backends, in the order they are tried."""


def evaluate(request: FusedRequest) -> FusedResult:
    """
    Writes the relative permeabilities and capillary pressures of a region into the cache fields
    with the fused backends.

    Relative permeability and capillary pressure are handled separately: each is written by the
    first backend that supports its table, and is left alone if none does.

    :param request: The region to evaluate and the cache fields to write.
    :returns: Whether the relative permeabilities and the capillary pressures were written. A
        half that was not written still has to be evaluated from the tables.
    :raises ValidationError: If a saturation is outside `[0, 1]` in a half a backend reads.
    """
    relperm_written = any(backend(request) for backend in RELPERM_BACKENDS)
    capillary_pressure_written = False
    tables = request.tables
    if request.capillary_effects_enabled and tables.capillary_pressure is not None:
        capillary_pressure_written = any(
            backend(request) for backend in CAPILLARY_PRESSURE_BACKENDS
        )
    return FusedResult(relperm=relperm_written, capillary_pressure=capillary_pressure_written)
