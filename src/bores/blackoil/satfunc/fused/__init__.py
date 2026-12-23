"""
Saturation functions read in one compiled pass over a region's cells.

`evaluate` is the one entry point. It picks a backend for the relative permeability table
and, independently, one for the capillary pressure table, so each half is fused where it can be
and only the half that cannot falls back to the tables' own `evaluate_with_derivatives`, which the
cache then calls for that half alone. The backends write the `SatFuncCache` fields and equal the
tables' results bit for bit, scaled by end-points or not.

Relative permeability backends, tried in this order:

- `tables`: a three-phase table of two plain tabular tables, with a built-in mixing rule,
  `eclipse_rule` or none.
- `tables`, too: a `TwoPhaseRelPermTable` that is the whole table of the region (oil-water,
  gas-oil or gas-water), read at the saturation of its own axis.
- `hysteresis`: tabulated Carlson, Killough and blended Killough tables, read by one reader each
  over the same packed curves.
- `models`: Brooks-Corey and LET models of a region that is every cell.

Capillary pressure backends: `tables`, a plain tabular `ThreePhaseCapillaryPressureTable` or a
`TwoPhaseCapillaryPressureTable` that is the whole table of the region, and `models`, the Brooks-Corey, Leverett J and van Genuchten models of a region that is every
cell. Capillary pressure hysteresis tables fall back.

Everything else falls back whole: custom mixing rules, other dtypes, and a gas-water relperm or
capillary pressure table whose cells have end-points of their own: the scaled point reader
(`fill_points`) has no end-points for the gas-water curve ids.

A backend is a function that takes a `FusedRequest` and returns whether it wrote its half of the
fields, having written nothing when it did not. A new backend is added to `RELPERM_BACKENDS` or
`CAPILLARY_PRESSURE_BACKENDS`.
"""

from bores.blackoil.satfunc.fused.common import FusedRequest, FusedResult
from bores.blackoil.satfunc.fused.dispatch import (
    CAPILLARY_PRESSURE_BACKENDS,
    RELPERM_BACKENDS,
    evaluate,
)

__all__ = [
    "CAPILLARY_PRESSURE_BACKENDS",
    "RELPERM_BACKENDS",
    "FusedRequest",
    "FusedResult",
    "evaluate",
]
