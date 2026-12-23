"""
The compiled passes over many wells at once.

`resolve_wells` resolves every well it can take in one parallel call and
`compute_wells_derivatives` does the same for their derivatives. The wells they leave are
resolved and differentiated one at a time by `resolve_well_control` and
`compute_well_derivatives`.
"""

from bores.wells.resolution.compiled.derivatives import compute_wells_derivatives
from bores.wells.resolution.compiled.plan import WellPlan, WellSelection, select_wells
from bores.wells.resolution.compiled.resolve import resolve_wells

__all__ = [
    "WellPlan",
    "WellSelection",
    "compute_wells_derivatives",
    "resolve_wells",
    "select_wells",
]
