"""How a run is configured: `RunSpec`, its groups of options, and reading them from a deck."""

from bores.simulation.runspec.deck import load_run_spec
from bores.simulation.runspec.options import (
    EquilibrationOptions,
    MessageLimits,
    ModelDimensions,
    NewtonOptions,
    OutputOptions,
    PhaseOptions,
    PhysicsOptions,
    ReportRequest,
    SaturationOptions,
    StepLimitOptions,
)
from bores.simulation.runspec.spec import RunSpec

__all__ = [
    "EquilibrationOptions",
    "MessageLimits",
    "ModelDimensions",
    "NewtonOptions",
    "OutputOptions",
    "PhaseOptions",
    "PhysicsOptions",
    "ReportRequest",
    "RunSpec",
    "SaturationOptions",
    "StepLimitOptions",
    "load_run_spec",
]
