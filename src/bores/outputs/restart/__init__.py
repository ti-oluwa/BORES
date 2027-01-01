"""
The restart file of a run: the state of the reservoir and of the wells at the steps a viewer
or a comparison needs.

One group is written for each step the cadence asks for: the number of the report step
(`SEQNUM`), three header records that say what the file holds (`INTEHEAD`, `LOGIHEAD`,
`DOUBHEAD`), the wells (`IWEL`, `SWEL`, `XWEL`, `ZWEL` for each well and `ICON`, `SCON`,
`XCON` for each connection), and the solution between `STARTSOL` and `ENDSOL`: the pressure, the
dissolved gases, the vaporized fluids and the saturations of the active cells in their natural
order (the oil saturation is the rest and is not written). Where the model has them, a group also
holds the saturation history (`SOMAX`, `SGMAX`, `SWMAX`, `SWMIN`, `SGMIN` and for the scanning
curves `SWHYREV`, `SGHYREV`, `SWHYIMB`, `SGHYIMB`), the relative permeabilities (`WATKR`,
`OILKR`, `GASKR`), the capillary pressure `SWATINIT` scaled (`PPCW`), the thresholds between
equilibration regions (`THRESHPR`) and the analytic aquifers (`aquifers`). It holds no
records of the well groups.

The file is for viewing and comparing. It does not hold all that a run needs to continue from it
(masses, frozen saturation pressures, controls and limits), and it says so: the header marks it as
written for graphics, so that nothing continues from it by mistake. A run continues
from a `RunCheckpoint`, and the files of that run are then cut back to the checkpoint and
appended to.
"""

from bores.outputs.restart.aquifers import write_aquifers
from bores.outputs.restart.details import (
    RestartAquifers,
    RestartDetails,
    build_threshold_pressure_matrix,
)
from bores.outputs.restart.file import RestartFile
from bores.outputs.restart.layout import (
    AQUIFER_ITEMS,
    RestartCadence,
    RestartLayout,
    RestartMode,
    RestartSchedule,
    build_headers,
    build_restart_layout,
    date_after,
    day_number,
    get_period_index,
)
from bores.outputs.restart.reader import (
    RestartAquiferRecord,
    RestartPoint,
    RestartStep,
    RestartWellRecord,
    read_restart,
)
from bores.outputs.restart.writer import RestartWriter, get_control_code

__all__ = [
    "AQUIFER_ITEMS",
    "RestartAquiferRecord",
    "RestartAquifers",
    "RestartCadence",
    "RestartDetails",
    "RestartFile",
    "RestartLayout",
    "RestartMode",
    "RestartPoint",
    "RestartSchedule",
    "RestartStep",
    "RestartWellRecord",
    "RestartWriter",
    "build_headers",
    "build_restart_layout",
    "build_threshold_pressure_matrix",
    "date_after",
    "day_number",
    "get_control_code",
    "get_period_index",
    "read_restart",
    "write_aquifers",
]
