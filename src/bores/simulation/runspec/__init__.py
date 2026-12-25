"""How a run is configured: `RunSpec`, its groups of options, and reading them from a deck."""

from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.deck import load_run_spec
from bores.simulation.runspec.options import (
    EquilibrationOptions,
    MessageLimits,
    ModelDimensions,
    NewtonOptions,
    NonFiniteStateAction,
    OutputOptions,
    PhaseOptions,
    PhysicsOptions,
    ReportRequest,
    SaturationOptions,
    StepLimitOptions,
)

__all__ = [
    "EquilibrationOptions",
    "MessageLimits",
    "ModelDimensions",
    "NewtonOptions",
    "NonFiniteStateAction",
    "OutputOptions",
    "PhaseOptions",
    "PhysicsOptions",
    "ReportRequest",
    "RunSpec",
    "SaturationOptions",
    "StepLimitOptions",
    "load_run_spec",
]
