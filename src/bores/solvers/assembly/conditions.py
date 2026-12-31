"""Reads the conditions of cells at the state a solver workspace holds, for the schedule's actions."""

import numpy as np

from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.workspace import SolverWorkspace
from bores.types import IntArray, OneDimension
from bores.wells.productivity import GAS, OIL, WATER, CellConditions

__all__ = ["read_cell_conditions"]


def read_cell_conditions(
    *, workspace: SolverWorkspace, cells: IntArray[OneDimension]
) -> CellConditions:
    """
    Reads the conditions of cells at the unknowns the workspace holds, which after a step are the
    ones the step accepted.

    The properties are evaluated at those unknowns first, so what was left by the last iterate is
    not read in their place.

    :param workspace: The solver workspace.
    :param cells: Shape `(n,)`. The index of each cell to read.
    :returns: The conditions of each cell. A cell that has no row in the solver (an inactive one)
        has zero mobility.
    """
    evaluate_properties(workspace=workspace)
    properties = workspace.properties
    system = workspace.phase_system
    rows = workspace.topology.active.cell_to_row[np.asarray(cells, dtype=np.intp)]
    solved = rows >= 0
    safe_rows = np.where(solved, rows, 0)

    mobilities = np.zeros((rows.shape[0], 3))
    factors = np.ones((rows.shape[0], 3))
    for phase in (OIL, WATER, GAS):
        if system.component_row[phase] < 0:
            continue

        mobilities[:, phase] = np.where(
            solved,
            properties.relative_permeabilities[safe_rows, phase]
            / properties.viscosities[safe_rows, phase],
            0.0,
        )
        factors[:, phase] = np.where(solved, properties.volume_factors[safe_rows, phase], 1.0)

    ratios = np.where(solved[:, None], properties.ratios[safe_rows], 0.0)
    return CellConditions(
        mobilities=mobilities,
        volume_factors=factors,
        solution_gas_oil_ratios=ratios[:, 0],  # type: ignore[arg-type]
        solution_gas_water_ratios=ratios[:, 1],  # type: ignore[arg-type]
        vaporized_oil_gas_ratios=ratios[:, 2],  # type: ignore[arg-type]
        vaporized_water_gas_ratios=ratios[:, 3],  # type: ignore[arg-type]
    )
