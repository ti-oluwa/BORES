"""Scenarios shared by the solver tests: a tiny case, a tag and a jittered state."""

import numpy as np

from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.unknowns.formulation import VariableTag, regime_flags_from_tag
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_tiny_case

SATURATED = VariableTag.SATURATED
SINGLE_PRECISION_NOISE = 3e-7


def step_sizes(workspace: SolverWorkspace) -> np.ndarray:
    """20 psi for pressure, 1e-4 for a saturation, and 1e-3 of its size for a ratio, and a tenth of the vapor ratio of a dry row."""
    x = workspace.state.x
    scales = np.abs(x).max(axis=0)
    steps = [1e-4 if scale <= 1.0 else 1e-3 * scale for scale in scales]
    # The vapor ratio of a dry row is far below one, so a step fit for a saturation is larger than it
    dry = workspace.state.tag == VariableTag.DRY_GAS
    if dry.any():
        column = workspace.phase_system.switch_column
        steps[column] = 1e-1 * np.abs(x[dry, column]).max()
    steps[0] = 20.0
    return np.array(steps)


def move_off_the_table_knots(workspace: SolverWorkspace, *, seed: int) -> None:
    """
    Spreads the rows over the pressure and saturation range, so no row sits on a table knot.
    Saturations and a ratio that is an unknown only move down, to stay below one and below the
    saturation curve.
    """
    rng = np.random.default_rng(seed)
    x = workspace.state.x
    n_rows = x.shape[0]
    x[:, 0] *= rng.uniform(0.9, 1.1, size=n_rows)
    for column in range(1, x.shape[1]):
        is_ratio = (workspace.state.tag != SATURATED) & (
            column == workspace.phase_system.switch_column
        )
        x[:, column] *= np.where(
            is_ratio, rng.uniform(0.85, 0.99, size=n_rows), rng.uniform(0.9, 0.99, size=n_rows)
        )


def switch_to_saturated_gas(workspace: SolverWorkspace, *, gas_saturation: float) -> None:
    """Gives every row free gas: `X = Sg` with the tag `SATURATED`."""
    workspace.state.tag[:] = SATURATED
    workspace.state.x[:, workspace.phase_system.switch_column] = gas_saturation


def switch_to_undersaturated(workspace: SolverWorkspace, *, tag: VariableTag) -> None:
    """Gives every row the tag, with its ratio at half of the value on its saturation curve."""
    evaluate_properties(workspace=workspace)
    row_to_cell = workspace.topology.active.row_to_cell
    curve = {
        VariableTag.UNDERSATURATED_OIL: workspace.pvt_cache.saturated_solution_gas_oil_ratio,
        VariableTag.UNDERSATURATED_GAS: workspace.pvt_cache.saturated_vaporized_oil_gas_ratio,
        VariableTag.UNDERSATURATED_WATER: workspace.pvt_cache.water_gas_solubility_ratio,
        VariableTag.DRY_GAS: workspace.pvt_cache.vaporized_water_gas_ratio,
    }[tag]
    workspace.state.tag[:] = tag
    workspace.state.x[:, workspace.phase_system.switch_column] = 0.5 * curve[row_to_cell]


def evaluate(workspace: SolverWorkspace, x: np.ndarray) -> None:
    workspace.state.x[:] = x
    evaluate_properties(workspace=workspace)


def finite_difference(
    workspace: SolverWorkspace, name: str, column: int, step: float
) -> np.ndarray:
    x0 = workspace.state.x.copy()
    plus, minus = x0.copy(), x0.copy()
    plus[:, column] += step
    minus[:, column] -= step
    evaluate(workspace, plus)
    upper = getattr(workspace.properties, name).copy()
    evaluate(workspace, minus)
    lower = getattr(workspace.properties, name).copy()
    evaluate(workspace, x0)
    return (upper - lower) / (2.0 * step)


class Scenario:
    def __init__(
        self, case: str, tag: VariableTag | None, gas_saturation: float = 0.05, seed: int = 13
    ) -> None:
        self.seed = seed
        self.case = case
        self.tag = tag
        self.gas_saturation = gas_saturation

    def __repr__(self) -> str:
        return f"{self.case}-{self.tag.name if self.tag is not None else 'initial'}"


SCENARIOS = [
    Scenario("dead_oil_water", None),
    Scenario("three_phase", None),
    Scenario("three_phase", SATURATED),
    Scenario("three_phase_capillary", None),
    Scenario("three_phase_capillary", SATURATED),
    Scenario("three_phase_scaled", None),
    Scenario("three_phase_scaled", SATURATED),
    Scenario("gas_water", None),
    Scenario("gas_water", SATURATED),
    Scenario("wet_gas", None),
    Scenario("wet_gas", VariableTag.UNDERSATURATED_OIL),
    Scenario("wet_gas", VariableTag.UNDERSATURATED_GAS),
    Scenario("dissolved_gas_in_water", SATURATED),
    Scenario("dissolved_gas_in_water", VariableTag.UNDERSATURATED_WATER),
    Scenario("vaporized_water", SATURATED),
    Scenario("vaporized_water", VariableTag.UNDERSATURATED_WATER),
    Scenario("vaporized_water", VariableTag.DRY_GAS),
]


def prepare_workspace(scenario: Scenario) -> tuple[SolverWorkspace, tuple[np.ndarray, np.ndarray]]:
    """
    Puts the scenario's cached case into the scenario's state.

    :param scenario: The case, tag and free gas saturation.
    :returns: The workspace and the `(x, tag)` to hand back to `restore_workspace`.
    """
    _, _, shared = make_tiny_case(name=scenario.case)
    # Every row stores its intermediate properties, as the tests read them on any row
    built = shared._replace(detailed_rows=None)
    saved = (built.state.x.copy(), built.state.tag.copy())
    move_off_the_table_knots(built, seed=scenario.seed)
    if scenario.tag is SATURATED:
        switch_to_saturated_gas(built, gas_saturation=scenario.gas_saturation)
    elif scenario.tag is not None:
        switch_to_undersaturated(built, tag=scenario.tag)
    evaluate_properties(workspace=built)
    return built, saved


def restore_workspace(workspace: SolverWorkspace, saved: tuple[np.ndarray, np.ndarray]) -> None:
    """Hands the shared case back in the state `prepare_workspace` found it."""
    workspace.state.x[:] = saved[0]
    workspace.state.tag[:] = saved[1]
    flags = workspace.regime_buffers
    regime_flags_from_tag(
        tag=workspace.state.tag,
        row_to_cell=workspace.topology.active.row_to_cell,
        out_oil_is_saturated=flags.oil_is_saturated,
        out_gas_is_saturated=flags.gas_is_saturated,
        out_water_is_saturated=flags.water_is_saturated,
    )
