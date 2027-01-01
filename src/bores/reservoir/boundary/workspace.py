"""Mutable, per-run aquifer state."""

import typing

import numpy as np

from bores.precision import COMPUTE_DTYPE
from bores.reservoir.boundary.compile import CompiledAquifers
from bores.types import Number, NumberArray, OneDimension

__all__ = ["AquiferWorkspace", "build_aquifer_workspace"]


class AquiferWorkspace(typing.NamedTuple):
    """
    Every aquifer's own evolving recursive state, one row per aquifer in
    `CompiledAquifers` order. Only the fields a row's own kind actually
    uses are load-bearing; the rest sit at `0.0`.

    Every field here is the state as of the last committed timestep,
    read (but never written) by a trial evaluation mid-iteration, and
    advanced in place, once, on acceptance (`commit_boundary_conditions`).
    """

    origin_time: NumberArray[OneDimension]
    """
    Shape `(n_aquifers,)`. Simulation time at which each aquifer starts responding, the
    run's start time. Carter-Tracy's dimensionless time is measured from here.
    """

    previous_time: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Simulation time as of the last committed state."""

    previous_cumulative_influx: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. `We` as of the last committed state. Both kinds."""

    previous_boundary_pressure: NumberArray[OneDimension]
    """
    Shape `(n_aquifers,)`. Average boundary pressure as of the last
    committed state. Kept for reporting/decompile; not read by either
    recurrence (each reads the current trial/accepted pressure directly).
    """

    previous_dimensionless_time: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. `tD` as of the last committed state. Carter-Tracy rows only."""

    previous_aquifer_pressure: NumberArray[OneDimension]
    """
    Shape `(n_aquifers,)`. The aquifer's own declining average pressure
    as of the last committed state. Fetkovich rows only, initialised to
    that row's own `initial_pressure`.
    """


def build_aquifer_workspace(
    compiled: CompiledAquifers, start_time: Number = 0.0
) -> AquiferWorkspace:
    """
    Builds a fresh `AquiferWorkspace` for `compiled`, every row at its
    initial (zero-influx, initial-pressure) state.

    :param compiled: The aquifer system to build a workspace for.
    :param start_time: Simulation time the run starts at. Aquifers start responding then,
        so a run that does not start at zero does not see a large first-step influx.
    :returns: `AquiferWorkspace` with every aquifer at its starting state.
    """
    n = compiled.kinds.shape[0]
    return AquiferWorkspace(
        origin_time=typing.cast(
            "NumberArray[OneDimension]", np.full(n, start_time, dtype=COMPUTE_DTYPE)
        ),
        previous_time=typing.cast(
            "NumberArray[OneDimension]", np.full(n, start_time, dtype=COMPUTE_DTYPE)
        ),
        previous_cumulative_influx=typing.cast(
            "NumberArray[OneDimension]", np.zeros(n, dtype=COMPUTE_DTYPE)
        ),
        previous_boundary_pressure=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(compiled.initial_pressures, dtype=COMPUTE_DTYPE).copy(),
        ),
        previous_dimensionless_time=typing.cast(
            "NumberArray[OneDimension]", np.zeros(n, dtype=COMPUTE_DTYPE)
        ),
        previous_aquifer_pressure=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(compiled.initial_pressures, dtype=COMPUTE_DTYPE).copy(),
        ),
    )
