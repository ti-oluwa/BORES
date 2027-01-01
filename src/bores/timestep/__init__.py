"""Simulation timestep management and control."""

import typing

from bores.exports import export_lazily
from bores.timestep.control import (
    StepMetrics as StepMetrics,
)
from bores.timestep.control import (
    Time as Time,
)
from bores.timestep.control import (
    Timer as Timer,
)
from bores.timestep.control import (
    TimerState as TimerState,
)
from bores.timestep.targets import (
    PeriodicTarget as PeriodicTarget,
)
from bores.timestep.targets import (
    SupportsReportTimes as SupportsReportTimes,
)
from bores.timestep.targets import (
    SupportsTimeTargets as SupportsTimeTargets,
)
from bores.timestep.targets import (
    TimeTargets as TimeTargets,
)
from bores.timestep.targets import (
    TimeTargetSource as TimeTargetSource,
)
from bores.timestep.targets import (
    build_time_targets as build_time_targets,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.timestep.deck import (
        load_summary_schedule as load_summary_schedule,
    )
    from bores.timestep.deck import (
        load_timer as load_timer,
    )
    from bores.timestep.deck import (
        load_timer_schedule as load_timer_schedule,
    )
    from bores.timestep.schedule import (
        RetuneTimer as RetuneTimer,
    )
    from bores.timestep.summary import (
        NewtonIterations as NewtonIterations,
    )
    from bores.timestep.summary import (
        TimeStepSize as TimeStepSize,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
