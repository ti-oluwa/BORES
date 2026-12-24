"""What a run tells its observers, as frozen data: the run, its steps, its wells."""

from __future__ import annotations

import typing

import attrs

from bores.types import Boolean, Integer, Number

if typing.TYPE_CHECKING:
    from bores.simulation.monitoring.metrics import Metric

__all__ = ["RejectionReport", "RunInfo", "StepReport", "WellReport"]

COMPONENTS = ("oil", "water", "gas")
"""The order of the entries of `StepReport.cnv` and `mass_balance`, for the phases present."""


@attrs.frozen
class RunInfo:
    """Describes the simulation passed to an observer when a run starts.

    It includes the target duration, grid and active-cell sizes, solved components, state precision,
    Newton tolerance, solver workspace size, and configured metrics. The duration is in days; the
    solve itself uses double precision regardless of the precision used for yielded states.
    """

    simulation_time: Number
    """Time the run ends at, in days."""

    n_cells: Integer
    """Cells of the grid."""

    n_active_cells: Integer
    """Cells the solver solves for."""

    components: tuple[str, ...]
    """The components solved for, in the order of the equations (`"oil"`, `"water"`, `"gas"`)."""

    precision: str
    """Name of the precision of the states the run yields (the solve itself is double)."""

    newton_tolerance: Number = 0.0
    """`NewtonOptions.newton_tolerance`, the `CNV` a step aims for, `0` if not given."""

    relaxed_newton_tolerance: Number = 0.0
    """`NewtonOptions.relaxed_newton_tolerance`, the `CNV` a step is accepted at, `0` if not given."""

    mass_balance_tolerance: Number = 0.0
    """The `MB` a step must reach (`NewtonOptions.mass_balance_tolerance`, or `newton_tolerance`
    where that is `None`), `0` if not given."""

    workspace_bytes: Integer = 0
    """Bytes of the arrays the solver holds for the run."""

    metrics: tuple[Metric, ...] = ()
    """The metrics recorded at every accepted step, for their units and formats."""

    title: str = ""
    """The case's title, shown in the live panel's header. Empty if the case has none."""

    unit_system: str = ""
    """Name of the unit system of the model (`"field"`, `"metric"`, ...). Empty if not given."""

    pressure_unit: str = ""
    """The unit pressures are reported in. Empty if not given."""

    n_wells: Integer = 0
    """Wells of the run."""

    run_id: str = ""
    """The run's id (`RunHandle.id`), to tell runs apart. Empty if not given."""


@attrs.frozen
class WellReport:
    """Reports one well's pressures and surface volumes at the end of an accepted step.

    Rates and cumulative volumes use the model's surface units and follow the well's production or
    injection direction. Cumulative volumes are counted from the start of the run; bottom-hole
    pressure is `NaN` when the well is not flowing.
    """

    name: str
    """The well's name."""

    bottom_hole_pressure: Number
    """Bottom-hole pressure, `NaN` for a well that is not flowing."""

    oil_rate: Number
    """Surface oil rate in the model's units, of the production or the injection."""

    water_rate: Number
    """Surface water rate."""

    gas_rate: Number
    """Surface gas rate."""

    cumulative_oil: Number
    """Surface oil volume the well has produced or injected since the run started."""

    cumulative_water: Number
    """Surface water volume since the run started."""

    cumulative_gas: Number
    """Surface gas volume since the run started."""

    is_injector: Boolean = False
    """Whether the well is an injector. A negative rate or volume is then fluid that came out of
    the reservoir through an injector (crossflow), and for a producer, fluid that went in."""


@attrs.frozen
class StepReport:
    """Summarizes one timestep accepted by the solver.

    Times and step sizes are in days. The report includes the step's work and pressure/saturation
    changes, convergence and mass-balance measures per component, well values, and any metrics
    recorded for that step. Its wall time includes any cut attempts before acceptance.
    """

    step: Integer
    """Accepted steps so far, this one included."""

    time: Number
    """Time at the end of the step, in days."""

    step_size: Number
    """Size of the step, in days."""

    cuts: Integer
    """Times the step was cut before it was accepted."""

    newton_iterations: Integer
    """Linear solves the step took."""

    switches: Integer
    """Cells that changed primary variable during the step."""

    maximum_pressure_change: Number
    """Largest pressure change of any cell over the step."""

    maximum_saturation_change: Number
    """Largest saturation change of any cell in any iteration."""

    cnv: tuple[Number, ...]
    """Largest `dt |R| / PV` of the converged state, per component."""

    mass_balance: tuple[Number, ...]
    """`dt |sum R| / sum PV` of the converged state, per component."""

    worst_cell: Integer | None
    """The cell with the largest convergence error, `None` if it is not defined."""

    average_pressure: Number
    """Mean pressure of the active cells."""

    minimum_pressure: Number
    """Lowest cell pressure."""

    maximum_pressure: Number
    """Highest cell pressure."""

    wall_time: Number
    """Seconds the step took, its cuts included."""

    wells: tuple[WellReport, ...] = ()
    """The wells' bottom-hole pressures, empty without wells."""

    metrics: typing.Mapping[str, Number] = attrs.field(factory=dict)
    """The value of each metric due at this step (see `bores.simulation.monitoring`)."""


@attrs.frozen
class RejectionReport:
    """Describes a timestep attempt the solver rejected before retrying with a smaller step.

    `time` is the start time, `step_size` is the rejected size, and `next_step_size` is the retry
    size; both sizes and the time are in days. The report also identifies the failure reason and
    the convergence error at which the attempt stopped.
    """

    step: Integer
    """The step that was being attempted: accepted steps so far plus one."""

    time: Number
    """Time the step started from, in days."""

    step_size: Number
    """The size that failed."""

    next_step_size: Number
    """The size it will be tried with next."""

    reason: str
    """Why it failed: the name of a `NewtonFailure`, or `"STEP_LIMIT"`."""

    newton_iterations: Integer
    """Linear solves the step took."""

    cnv: tuple[Number, ...]
    """Convergence error where the attempt stopped, per component."""

    worst_cell: Integer | None
    """The grid cell with the largest convergence error, `None` if it is not defined."""
