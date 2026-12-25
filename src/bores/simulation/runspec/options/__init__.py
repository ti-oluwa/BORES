"""Simulation run options, grouped by what they configure."""

from bores.simulation.runspec.options.disabled import BOUNDARY_KINDS, DisabledComponents
from bores.simulation.runspec.options.model import (
    EquilibrationOptions,
    ModelDimensions,
    SaturationOptions,
)
from bores.simulation.runspec.options.newton import NewtonOptions, StepLimitOptions
from bores.simulation.runspec.options.output import (
    MessageLimits,
    NonFiniteStateAction,
    OutputOptions,
    ReportRequest,
)
from bores.simulation.runspec.options.physics import PhaseOptions, PhysicsOptions

__all__ = [
    "BOUNDARY_KINDS",
    "DisabledComponents",
    "EquilibrationOptions",
    "MessageLimits",
    "ModelDimensions",
    "NewtonOptions",
    "NonFiniteStateAction",
    "OutputOptions",
    "PhaseOptions",
    "PhysicsOptions",
    "ReportRequest",
    "SaturationOptions",
    "StepLimitOptions",
]
