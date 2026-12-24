"""
The compiled passes over many wells at once.

`resolve_wells` resolves every well in effect in one parallel call, a stopped well, a shut well and
a well that is solved again at a looser tolerance included, and `compute_wells_derivatives` does
the same for their derivatives. Both share one `WellPass`. A well that cannot be resolved has a
code in `WellsWorkspace.statuses`, and the pass raises it once every well is written.
"""

from bores.wells.resolution.compiled.derivatives import (
    compute_wells_derivatives,
    stack_connection_derivatives,
)
from bores.wells.resolution.compiled.plan import (
    WellPass,
    WellPlan,
    WellSelection,
    build_well_pass,
    refresh_well_targets,
    select_wells,
)
from bores.wells.resolution.compiled.resolve import resolve_pass, resolve_wells

__all__ = [
    "WellPass",
    "WellPlan",
    "WellSelection",
    "build_well_pass",
    "compute_wells_derivatives",
    "refresh_well_targets",
    "resolve_pass",
    "resolve_wells",
    "select_wells",
    "stack_connection_derivatives",
]
