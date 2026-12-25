"""
A quiescent start: the initial state at rest, whatever its small imbalance.

An equilibrated state is only in equilibrium to the accuracy of the equilibration, so the first
steps show a flow that no well or boundary caused. With `EQLOPTS QUIESC` the flow between cells at
the initial state is stored and taken off every residual as a constant source, so that the state
starts at rest and only what changes from it moves.
"""

import logging

import numpy as np

from bores.solvers.assembly.assembly import assemble_interior, begin_step
from bores.solvers.workspace import SolverWorkspace

logger = logging.getLogger(__name__)

__all__ = ["compute_quiescent_source"]


def compute_quiescent_source(*, workspace: SolverWorkspace) -> None:
    """
    Stores the flux imbalance of the workspace's current state as its quiescent source.

    Does nothing unless the case asked for a quiescent start. Wells and boundaries are not
    part of it: they are what is meant to disturb the state.

    :param workspace: The solver workspace, at the initial state.
    """
    source = workspace.quiescent_source
    if source is None:
        return
    source[:] = 0.0
    begin_step(workspace=workspace)
    assemble_interior(workspace=workspace, time_step_size=1.0)
    source[:] = workspace.system.residual
    pore_volumes = np.abs(workspace.properties.mass).sum(axis=1)
    relative = np.abs(source).sum(axis=1) / np.maximum(pore_volumes, np.finfo(np.float64).tiny)
    logger.info(
        f"Quiescent start: the initial state has an imbalance of up to {relative.max():.2e} "
        "of the mass of a cell per unit of time, which is taken off every residual."
    )
