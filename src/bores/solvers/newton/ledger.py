"""
The material balance of a run, component by component, in surface volumes.

What was in the grid at the start, plus what the injectors put in and the boundaries brought in,
less what the producers took out, is what is in the grid at the end. The difference is the error
of the run, which the per-step closure of the Newton loop bounds.
"""

import typing

import attrs
import numpy as np

from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.workspace import SolverWorkspace
from bores.types import FloatArray, Number, OneDimension
from bores.wells.runtime.compile import WellKind

__all__ = ["MaterialBalanceLedger", "build_ledger", "compute_in_place_volumes"]


@attrs.frozen(slots=True)
class MaterialBalanceLedger:
    """What went in, what came out and what was left of every component over a run."""

    components: tuple[str, ...]
    """The components balanced, `"oil"`, `"water"` and `"gas"` over what the model has."""

    initial: tuple[Number, ...]
    """Per component, the surface volume in the grid at the start."""

    final: tuple[Number, ...]
    """Per component, the surface volume in the grid at the end."""

    injected: tuple[Number, ...]
    """Per component, the surface volume the injectors put in."""

    produced: tuple[Number, ...]
    """Per component, the surface volume the producers took out."""

    boundary_inflow: tuple[Number, ...]
    """Per component, the net surface volume the boundaries brought in, negative for a loss."""

    closure_residual: tuple[Number, ...] = ()
    """
    Per component, the residual the Newton loop left at the end of every accepted step, summed, as a
    surface volume. The loop stops within its tolerance, so every step leaves a little unbalanced,
    and `error` is minus the sum of those. Empty when the run did not record it.
    """

    @property
    def error(self) -> tuple[Number, ...]:
        """Per component, what the other columns leave unexplained: in less out less kept."""
        return tuple(
            initial + injected + boundary - produced - final
            for initial, final, injected, produced, boundary in zip(
                self.initial,
                self.final,
                self.injected,
                self.produced,
                self.boundary_inflow,
                strict=True,
            )
        )

    @property
    def error_after_residual(self) -> tuple[Number, ...]:
        """
        Per component, `error` once the residual the Newton loop left is accounted for, what the
        run's accounting leaves unexplained beyond the loop's own closure.
        """
        if not self.closure_residual:
            return self.error
        return tuple(
            error + carried
            for error, carried in zip(self.error, self.closure_residual, strict=True)
        )

    @property
    def relative_error_after_residual(self) -> tuple[Number, ...]:
        """`error_after_residual` as a fraction of the larger of what was in place at the start and the end."""
        return tuple(
            error / max(abs(initial), abs(final), np.finfo(np.float64).tiny)
            for error, initial, final in zip(
                self.error_after_residual, self.initial, self.final, strict=True
            )
        )

    @property
    def relative_error(self) -> tuple[Number, ...]:
        """`error` as a fraction of the larger of what was in place at the start and the end."""
        return tuple(
            error / max(abs(initial), abs(final), np.finfo(np.float64).tiny)
            for error, initial, final in zip(self.error, self.initial, self.final, strict=True)
        )


def compute_in_place_volumes(*, workspace: SolverWorkspace) -> FloatArray[OneDimension]:
    """
    The surface volume of every component in the grid at the workspace's current iterate.

    :param workspace: The solver workspace.
    :returns: Shape `(n_components,)`, in the order of the equations.
    """
    evaluate_properties(workspace=workspace)
    static = workspace.static
    mass = workspace.properties.mass
    volumes = np.zeros(workspace.phase_system.n_components)
    for phase, equation in enumerate(workspace.phase_system.component_row):
        if equation >= 0:
            volumes[equation] = (mass[:, equation] / static.surface_densities[:, phase]).sum()
    return typing.cast("FloatArray[OneDimension]", to_reporting_volumes(workspace, volumes))


def to_reporting_volumes(
    workspace: SolverWorkspace, volumes: FloatArray[OneDimension]
) -> FloatArray[OneDimension]:
    """
    Turns surface volumes in cubic length into the units the wells report: stock-tank barrels of
    oil and water (or cubic metres), and standard cubic length of gas.

    :param workspace: The solver workspace.
    :param volumes: Shape `(n_components,)`, in the order of the equations.
    :returns: The same, in the wells' units.
    """
    scaled = np.array(volumes, dtype=np.float64)
    for phase in (0, 1):
        equation = workspace.phase_system.component_row[phase]
        if equation >= 0:
            scaled[equation] /= workspace.static.stb_to_volume_factor
    return typing.cast("FloatArray[OneDimension]", scaled)


def build_ledger(
    *, workspace: SolverWorkspace, initial_volumes: FloatArray[OneDimension]
) -> MaterialBalanceLedger:
    """
    Closes the ledger of a run at the workspace's current state.

    :param workspace: The solver workspace, at the end of the run.
    :param initial_volumes: The in-place volumes at the start of the run, as
        `compute_in_place_volumes` gives them.
    :returns: The ledger.
    """
    components = tuple(phase.name.lower() for phase in workspace.phase_system.components)
    final = compute_in_place_volumes(workspace=workspace)
    n_components = len(components)
    injected = np.zeros(n_components)
    produced = np.zeros(n_components)
    terms = workspace.wells
    if terms is not None:
        wells = terms.workspace
        is_injector = terms.compiled.well_kinds == WellKind.INJECTOR
        for position, name in enumerate(components):
            volumes = getattr(wells, f"cumulative_{name}_volumes")
            injected[position] = volumes[is_injector].sum()
            produced[position] = volumes[~is_injector].sum()

    boundary = workspace.boundary
    inflow = (
        to_reporting_volumes(workspace, boundary.accumulated_inflow[:n_components])  # type: ignore[arg-type]
        if boundary is not None
        else np.zeros(n_components)
    )
    return MaterialBalanceLedger(
        components=components,
        initial=tuple(float(value) for value in initial_volumes),
        final=tuple(float(value) for value in final),
        injected=tuple(float(value) for value in injected),
        produced=tuple(float(value) for value in produced),
        boundary_inflow=tuple(float(value) for value in inflow),
        closure_residual=(
            ()
            if workspace.closure_residual is None
            else tuple(float(value) for value in workspace.closure_residual)
        ),
    )
