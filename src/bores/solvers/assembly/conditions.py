"""Reads the conditions of cells at the state a solver workspace holds, for the schedule's actions."""

import typing

import attrs
import numpy as np

from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.workspace import SolverWorkspace
from bores.types import IntArray, Integer, OneDimension
from bores.wells.productivity import GAS, OIL, WATER, CellConditions

__all__ = ["CellConditionsReader", "read_evaluated_conditions"]


@attrs.define(slots=True)
class CellConditionsReader:
    """
    Reads the conditions of cells for the schedule's actions, evaluating the properties of the
    whole grid once per state the run is at rather than once per reading.
    """

    workspace: SolverWorkspace
    """The solver workspace, whose unknowns after a step are the ones the step accepted."""

    get_version: typing.Callable[[], Integer]
    """Returns a number that changes whenever the state the workspace holds does, such as the
    count of accepted steps."""

    evaluated_version: Integer | None = attrs.field(default=None, init=False)
    """The version at which the properties were last evaluated, `None` before the first reading."""

    def __call__(self, cells: IntArray[OneDimension]) -> CellConditions:
        """
        Reads the conditions of cells at the unknowns the workspace holds.

        The properties are evaluated at those unknowns first, unless that was done already for the
        same version, so what was left by the last iterate is not read in their place.

        :param cells: Shape `(n,)`. The index of each cell to read.
        :returns: The conditions of each cell. A cell that has no row in the solver (an inactive
            one) has zero mobility.
        """
        version = self.get_version()
        if version != self.evaluated_version:
            evaluate_properties(workspace=self.workspace)
            self.evaluated_version = version
        return read_evaluated_conditions(workspace=self.workspace, cells=cells)


def read_evaluated_conditions(
    *, workspace: SolverWorkspace, cells: IntArray[OneDimension]
) -> CellConditions:
    """
    Reads the conditions of cells from the properties the workspace holds, without evaluating them.

    :param workspace: The solver workspace, whose properties are those of the state to read.
    :param cells: Shape `(n,)`. The index of each cell to read.
    :returns: The conditions of each cell. A cell that has no row in the solver (an inactive one)
        has zero mobility.
    """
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
