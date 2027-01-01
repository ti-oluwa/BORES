"""Simulation run configuration and orchestration."""

import typing

from bores.exports import export_lazily
from bores.simulation.runspec.base import (
    RunSpec as RunSpec,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.simulation.case.base import (
        SimulationCase as SimulationCase,
    )
    from bores.simulation.case.checkpoint import (
        RunCheckpoint as RunCheckpoint,
    )
    from bores.simulation.case.deck import (
        load_case as load_case,
    )
    from bores.simulation.case.factories import (
        build_case as build_case,
    )
    from bores.simulation.case.memory import (
        MemoryEstimate as MemoryEstimate,
    )
    from bores.simulation.case.memory import (
        estimate_memory as estimate_memory,
    )
    from bores.simulation.case.results import (
        RunSummary as RunSummary,
    )
    from bores.simulation.case.results import (
        RunUpdate as RunUpdate,
    )
    from bores.simulation.case.results import (
        YieldStates as YieldStates,
    )
    from bores.simulation.runspec.options.disable import (
        DisabledComponents as DisabledComponents,
    )
    from bores.simulation.runspec.options.memory import (
        MemoryOptions as MemoryOptions,
    )
    from bores.simulation.runspec.options.newton import (
        NewtonOptions as NewtonOptions,
    )
    from bores.simulation.runspec.options.newton import (
        StepLimitOptions as StepLimitOptions,
    )
    from bores.simulation.runspec.options.output import (
        OutputOptions as OutputOptions,
    )
    from bores.simulation.runspec.options.physics import (
        PhysicsOptions as PhysicsOptions,
    )
    from bores.simulation.runspec.options.wells import (
        ConnectionPressureMode as ConnectionPressureMode,
    )
    from bores.simulation.runspec.options.wells import (
        WellSolveOptions as WellSolveOptions,
    )
    from bores.simulation.runspec.schedule import (
        RetuneSolver as RetuneSolver,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
