"""
The limits on how fast the dissolved gas-oil ratio `Rs` and the vaporized oil-gas ratio `Rv` may
rise (`DRSDT` and `DRVDT`).

Gas that has come out of solution does not go back into the oil at once, and oil that has dropped
out of the gas does not vaporize at once. A cell's `Rs` may be at most `Rs_n + DRSDT dt`, where
`Rs_n` is what it was at the end of the last accepted step, and likewise `Rv`. Gas leaving the
oil, or oil leaving the gas, is never limited.

The ceiling `C = R_n + rate dt` is fixed at the start of a step and does not depend on the
unknowns, so the limit only changes the saturated curve a row follows: `Rs_sat_eff(p) = min(Rs_sat(p),
C)`. A row with free gas whose curve is above `C` is evaluated as undersaturated oil at the fixed
`Rs = C` (see `solvers.properties`), and the switches between regimes use `Rs_sat_eff` too, so the
conversion between dissolved and free gas stays mass conserving.

Behaviour followed: the `DRSDT` and `DRVDT` keywords limit how fast the dissolved gas-oil ratio and
the vaporized oil-gas ratio may rise. The limit is applied here to the saturated curve a row
follows, rather than to the update. No paper is cited.
"""

import numpy as np

from bores.solvers.workspace import SolverWorkspace
from bores.types import Boolean, FloatArray, Number, OneDimension

__all__ = [
    "commit_ratios",
    "effective_curves",
    "limits_active",
    "set_ceilings",
    "start_step_ceilings",
]

OIL, GAS = 0, 2


def limits_active(*, workspace: SolverWorkspace) -> Boolean:
    """
    Whether the case sets a limit on the rise of `Rs` or `Rv`.

    :param workspace: The solver workspace.
    :returns: `True` if `DRSDT` or `DRVDT` is set.
    """
    static = workspace.static
    return bool(
        np.isfinite(static.solution_gor_rate) or np.isfinite(static.vaporized_oil_ratio_rate)
    )


def start_step_ceilings(*, workspace: SolverWorkspace) -> None:
    """
    Holds each ratio at what it was, so that the state the step starts from is evaluated as the
    last accepted step left it, whatever the limits of the step that is about to begin.

    :param workspace: The solver workspace.
    """
    static = workspace.static
    state = workspace.state
    state.solution_gor_ceiling[:] = (
        state.step_start_solution_gor if np.isfinite(static.solution_gor_rate) else np.inf
    )
    state.vaporized_oil_ratio_ceiling[:] = (
        state.step_start_vaporized_oil_ratio
        if np.isfinite(static.vaporized_oil_ratio_rate)
        else np.inf
    )


def set_ceilings(*, workspace: SolverWorkspace, time_step_size: Number) -> None:
    """
    Sets the ceilings of the step, `R_n + rate dt`. With `DRSDT` option `FREE`, the `Rs` of a cell
    that held no free gas at the start of the step is not limited.

    :param workspace: The solver workspace, evaluated at the state the step starts from.
    :param time_step_size: The step size `dt`.
    """
    static = workspace.static
    state = workspace.state
    if np.isfinite(static.solution_gor_rate):
        ceiling = state.step_start_solution_gor + static.solution_gor_rate * time_step_size
        if not static.solution_gor_limit_all_cells:
            ceiling = np.where(workspace.properties.saturations[:, GAS] > 0.0, ceiling, np.inf)
        state.solution_gor_ceiling[:] = ceiling
    else:
        state.solution_gor_ceiling[:] = np.inf
    if np.isfinite(static.vaporized_oil_ratio_rate):
        state.vaporized_oil_ratio_ceiling[:] = (
            state.step_start_vaporized_oil_ratio + static.vaporized_oil_ratio_rate * time_step_size
        )
    else:
        state.vaporized_oil_ratio_ceiling[:] = np.inf


def commit_ratios(*, workspace: SolverWorkspace) -> None:
    """
    Records the ratios of an accepted step, as evaluated (the limited value, not the saturated
    one), for the next step's ceilings.

    :param workspace: The solver workspace, evaluated at the converged state.
    """
    state = workspace.state
    ratios = workspace.properties.ratios
    state.step_start_solution_gor[:] = ratios[:, OIL]
    state.step_start_vaporized_oil_ratio[:] = ratios[:, GAS]


def effective_curves(
    *, workspace: SolverWorkspace
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
    """
    The saturated `Rs` and `Rv` curves a row follows: the PVT curve, held at the step's ceiling.

    :param workspace: The solver workspace, evaluated at the current iterate.
    :returns: `(Rs_sat_eff, Rv_sat_eff)`, shape `(n_cells,)`. These are the PVT cache arrays
        themselves when the case sets no limit, and scratch arrays of the workspace, overwritten
        by the next call, when it does.
    """
    pvt = workspace.pvt_cache
    rs_curve = pvt.saturated_solution_gas_oil_ratio
    rv_curve = pvt.saturated_vaporized_oil_gas_ratio
    if not limits_active(workspace=workspace):
        return rs_curve, rv_curve  # type: ignore[return-value]

    row_to_cell = workspace.topology.active.row_to_cell
    state = workspace.state
    np.copyto(state.effective_solution_gor_curve, rs_curve)
    np.copyto(state.effective_vaporized_curve, rv_curve)
    rs_curve = state.effective_solution_gor_curve
    rv_curve = state.effective_vaporized_curve
    rs_curve[row_to_cell] = np.minimum(rs_curve[row_to_cell], state.solution_gor_ceiling)
    rv_curve[row_to_cell] = np.minimum(rv_curve[row_to_cell], state.vaporized_oil_ratio_ceiling)
    return rs_curve, rv_curve  # type: ignore[return-value]
