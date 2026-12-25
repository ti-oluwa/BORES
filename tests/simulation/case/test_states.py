"""Tests for `bores.simulation.case.states`."""

import attrs
import numpy as np
import pytest

from bores.errors import SimulationError, ValidationError
from bores.simulation.case.states import ModelStateBuilder
from bores.simulation.runspec.options.output import NonFiniteStateAction
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_fresh_case


def make_builder(
    *, action: NonFiniteStateAction = NonFiniteStateAction.END
) -> tuple[ModelStateBuilder, SolverWorkspace]:
    """A builder over a case without wells, and the solver workspace it reads."""
    case, simulation_workspace, workspace = make_fresh_case(name="three_phase")
    case = attrs.evolve(case, source_model=None)
    builder = ModelStateBuilder(
        case=case,
        workspace=workspace,
        simulation_workspace=simulation_workspace,
        non_finite_state_action=action,
    )
    return builder, workspace


class TestStateReuse:
    """A step has one reservoir state, whoever asks for it."""

    def test_a_second_state_of_the_same_step_shares_the_reservoir(self) -> None:
        builder, _ = make_builder()
        first = builder.build(time=1.0, step=4)
        second = builder.build(time=1.0, step=4)
        assert second.reservoir is first.reservoir

    def test_the_next_step_gets_a_new_reservoir(self) -> None:
        builder, workspace = make_builder()
        first = builder.build(time=1.0, step=4)
        workspace.state.x[:, 0] *= 0.99
        second = builder.build(time=2.0, step=5)
        assert second.reservoir is not first.reservoir
        assert second.reservoir.pressure.mean() < first.reservoir.pressure.mean()

    def test_a_state_without_a_source_model_has_no_wells(self) -> None:
        builder, _ = make_builder()
        assert builder.build(time=0.0, step=0).wells is None


class TestNonFiniteState:
    """What a run does with a state that holds a value that is not finite."""

    @staticmethod
    def poison(workspace: SolverWorkspace) -> None:
        evaluate_properties(workspace=workspace)
        workspace.properties.volume_factors[2, 0] = np.nan

    def test_the_run_ends_with_the_field_and_the_cell_named(self) -> None:
        builder, workspace = make_builder(action=NonFiniteStateAction.END)
        self.poison(workspace)
        with pytest.raises(SimulationError, match="oil_mass"):
            builder.build(time=1.0, step=3)

    def test_the_run_goes_on_with_a_warning_that_names_the_field(self) -> None:
        builder, workspace = make_builder(action=NonFiniteStateAction.WARN)
        self.poison(workspace)
        with pytest.warns(UserWarning, match="oil_mass"):
            state = builder.build(time=1.0, step=3)
        assert np.isnan(state.reservoir.oil_mass).any()


class TestBuilderChecks:
    """The workspaces must fit the cells of the case."""

    def test_arrays_of_another_size_are_named_before_the_first_step(self) -> None:
        case, simulation_workspace, workspace = make_fresh_case(name="three_phase")
        broken = workspace._replace(
            inputs=workspace.inputs._replace(pore_volumes=np.zeros(3)),
            static=workspace.static._replace(surface_densities=np.zeros((2, 3))),
        )
        with pytest.raises(ValidationError, match=r"pore volumes.*surface densities"):
            ModelStateBuilder(
                case=attrs.evolve(case, source_model=None),
                workspace=broken,
                simulation_workspace=simulation_workspace,
            )
