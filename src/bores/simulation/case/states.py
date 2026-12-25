"""Building the model states a run yields, from the workspaces of the run."""

import typing
import warnings

import numpy as np

from bores.blackoil.state import BlackOilModelState
from bores.errors import SimulationError, ValidationError
from bores.reservoir.state import ReservoirState
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.workspace import SimulationWorkspace
from bores.simulation.runspec.options.output import NON_FINITE_STATE_ACTION, NonFiniteStateAction
from bores.solvers.states import ReservoirStateBuilder
from bores.solvers.workspace import SolverWorkspace
from bores.types import Integer, Number
from bores.wells.runtime.states import WellStatesBuilder
from bores.wells.state import WellStates

__all__ = ["ModelStateBuilder"]


class ModelStateBuilder:
    """
    Builds the model states of one run, from the workspaces of the run.

    Made once, after the workspaces are built. A state is independent of the run: the arrays it
    owns are new, and the arrays that cannot change in the run are shared by every state and are
    read-only. The reservoir part of the step built last is kept, so a metric and the yield of one
    step read one reservoir state. The wells part is kept the same way until a schedule item
    fires, which changes what the wells report.
    """

    def __init__(
        self,
        *,
        case: SimulationCase,
        workspace: SolverWorkspace,
        simulation_workspace: SimulationWorkspace,
        non_finite_state_action: NonFiniteStateAction = NON_FINITE_STATE_ACTION,
    ) -> None:
        """
        :param case: The case of the run. Its model is the compiled model the workspaces were
            built for.
        :param workspace: The solver workspace of the run.
        :param simulation_workspace: The simulation workspace of the run, which holds the wells
            and the hysteresis history.
        :param non_finite_state_action: What to do with a state that holds a value that is not
            finite.
        :raises ValidationError: If the arrays of the workspaces do not fit the cells of the
            case, or only one of the rich and the compiled model has wells.
        """
        source = case.source_model
        wells = case.model.wells
        if source is not None and (source.wells is None) != (wells is None):
            raise ValidationError(
                "`source_model.wells` and `model.wells` must either both be set or both be "
                "`None`. One is set and the other is not."
            )

        self.case = case
        self.simulation_workspace = simulation_workspace
        self.non_finite_state_action = non_finite_state_action
        self.dtype = np.dtype(case.output_dtype)
        self.reservoir_builder = ReservoirStateBuilder(
            workspace=workspace,
            initial_state=case.initial_state,
            unit_system=case.model.unit_system,
            dtype=self.dtype,
            freeze_saturation_pressure=workspace.inputs.freeze_saturation_pressure,
        )
        self.reports_wells = source is not None and source.wells is not None and wells is not None
        self.wells_builder = (
            WellStatesBuilder(
                wells=typing.cast("typing.Any", source).wells.wells,
                compiled_system=typing.cast("typing.Any", wells),
                workspace=typing.cast("typing.Any", simulation_workspace.wells),
            )
            if self.reports_wells
            else None
        )
        self.kept_step: Integer | None = None
        self.kept_reservoir: ReservoirState | None = None
        self.kept_wells_step: Integer | None = None
        self.kept_wells: WellStates | None = None

    def mark_edited(self) -> None:
        """Forgets the well states of the step built last, as a schedule item changed the wells."""
        self.kept_wells = None

    def build_reservoir(self, *, time: Number, step: Integer) -> ReservoirState:
        """
        Builds the reservoir state of a step, or returns the one built for it already.

        :param time: Simulation time of the state, for the message of a state that is refused.
        :param step: The step the state is at.
        :returns: The reservoir state.
        :raises SimulationError: If a value is not finite and the action is to end the run.
        """
        if self.kept_step == step and self.kept_reservoir is not None:
            return self.kept_reservoir

        hysteresis = self.simulation_workspace.hysteresis
        state, fault = self.reservoir_builder.build(
            hysteresis=hysteresis.snapshot(dtype=self.dtype) if hysteresis is not None else None
        )
        if fault is not None:
            message = f"The state at step {step} (time {time:g}) holds a value that is not finite: {fault}."
            if self.non_finite_state_action is NonFiniteStateAction.END:
                raise SimulationError(message)
            warnings.warn(message, stacklevel=2)

        self.kept_step = step
        self.kept_reservoir = state
        return state

    def build_wells(self, *, step: Integer) -> WellStates | None:
        """
        Reads the states of the wells as they are now, or returns the ones read for the step
        already if no schedule item has fired since.

        :param step: The step the state is at.
        :returns: The well states, `None` for a case that reports none.
        """
        if self.wells_builder is None:
            return None
        if self.kept_wells_step == step and self.kept_wells is not None:
            return self.kept_wells

        self.kept_wells = self.wells_builder.build()
        self.kept_wells_step = step
        return self.kept_wells

    def build(self, *, time: Number, step: Integer) -> BlackOilModelState:
        """
        Builds the model state at the accepted iterate of the run.

        :param time: Simulation time of the state, in the unit system of the model.
        :param step: Number of accepted steps so far.
        :returns: The model state.
        :raises SimulationError: If a value is not finite and the action is to end the run.
        """
        return BlackOilModelState(
            reservoir=self.build_reservoir(time=time, step=step),
            wells=self.build_wells(step=step),
            time=time,
            step=step,
        )
