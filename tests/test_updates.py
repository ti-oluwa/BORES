"""Tests for `bores.updates`: changed copies of frozen objects."""

import copy
import inspect
import typing

import attrs
import numpy as np
import pytest

import bores
from bores.errors import ValidationError
from bores.reservoir.model import Reservoir
from bores.reservoir.rock import Rock
from bores.simulation.case.base import SimulationCase
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.timestep.control import Timer
from bores.types import UnitSystem
from bores.updates import get_updatable_fields
from tests.solvers.factories import make_fresh_case


@pytest.fixture
def case() -> SimulationCase:
    return make_fresh_case(name="three_phase")[0]


class TestUpdateReturnsACopy:
    """The original is left as it was."""

    def test_the_original_keeps_its_value_and_the_copy_has_the_new_one(
        self, case: SimulationCase
    ) -> None:
        updated = case.runspec.update(
            newton_options=lambda options: options.update(newton_tolerance=1e-3)
        )
        assert updated.newton_options.newton_tolerance == 1e-3
        assert case.runspec.newton_options.newton_tolerance != 1e-3
        assert updated is not case.runspec

    def test_what_is_not_changed_is_shared_not_copied(self, case: SimulationCase) -> None:
        updated = case.update(title="renamed")
        assert updated.title == "renamed"
        assert updated.model.reservoir is case.model.reservoir
        assert updated.model.fluid is case.model.fluid
        assert updated.initial_state is case.initial_state
        assert updated.schedule is case.schedule
        assert np.shares_memory(updated.initial_state.pressure, case.initial_state.pressure)

    @pytest.mark.parametrize(
        "changes",
        [
            {"newton_tolerance": 1e-3},
            {"linear_solver": "direct", "use_eisenstat_walker_forcing": False},
        ],
    )
    def test_it_gives_what_attrs_evolve_gives(self, changes: dict[str, typing.Any]) -> None:
        options = NewtonOptions()
        assert options.update(**changes) == attrs.evolve(options, **changes)
        assert bores.update(options, **changes) == attrs.evolve(options, **changes)


class TestNothingToChange:
    """An update that changes nothing returns the object itself."""

    def test_no_changes(self, case: SimulationCase) -> None:
        assert case.update() is case
        assert bores.update(case.runspec) is case.runspec

    def test_a_value_the_field_already_has(self, case: SimulationCase) -> None:
        assert case.update(title=case.title) is case
        assert case.runspec.update(newton_options=case.runspec.newton_options) is case.runspec

    def test_a_function_that_returns_the_current_value(self, case: SimulationCase) -> None:
        assert case.runspec.update(newton_options=lambda options: options) is case.runspec


class TestNestedUpdates:
    """A function given for a field reaches inside it."""

    def test_two_levels_in_one_expression(self, case: SimulationCase) -> None:
        updated = case.update(
            runspec=lambda runspec: runspec.update(
                newton_options=lambda options: options.update(newton_tolerance=1e-3),
                timer=lambda timer: timer.update(simulation_time=10.0),
            )
        )
        assert updated.runspec.newton_options.newton_tolerance == 1e-3
        assert updated.runspec.timer is not None
        assert updated.runspec.timer.simulation_time == 10.0
        assert updated.model.reservoir is case.model.reservoir

    def test_an_error_inside_a_function_says_where(self, case: SimulationCase) -> None:
        with pytest.raises(ValidationError, match=r"RunSpec.newton_options.*must be >= 1"):
            case.runspec.update(
                newton_options=lambda options: options.update(maximum_newton_iterations=0)
            )

    def test_an_object_that_can_be_called_is_a_value_not_a_function(self) -> None:
        metric = Metric(name="a", compute=lambda context: 1.0)

        def replacement(context: typing.Any) -> float:
            return 2.0

        # `compute` holds a function, so the function given is the new value, not called
        assert bores.update(metric, compute=replacement).compute is replacement


class TestFieldsThatCannotBeUpdated:
    """The mistakes it refuses."""

    def test_a_misspelt_field_suggests_the_right_one(self, case: SimulationCase) -> None:
        with pytest.raises(ValidationError, match=r"'runpsec' \(did you mean 'runspec'\?\)"):
            bores.update(case, runpsec=case.runspec)

    def test_a_typed_update_refuses_a_misspelt_field_before_it_runs(
        self, case: SimulationCase
    ) -> None:
        with pytest.raises(TypeError, match="runpsec"):
            case.update(runpsec=case.runspec)  # type: ignore[call-arg]

    def test_every_unknown_name_is_reported_at_once(self) -> None:
        with pytest.raises(ValidationError, match=r"'one'.*'two'"):
            bores.update(NewtonOptions(), one=1, two=2)

    def test_the_unit_system_is_converted_not_relabelled(self, case: SimulationCase) -> None:
        with pytest.raises(ValidationError, match=r"convert"):
            bores.update(case.runspec, unit_system=UnitSystem.METRIC)

    def test_runtime_state_of_a_timer_is_not_a_field(self, case: SimulationCase) -> None:
        timer = case.runspec.timer
        assert timer is not None
        with pytest.raises(ValidationError, match="elapsed_time"):
            timer.update(elapsed_time=5.0)

    def test_an_array_cannot_be_updated(self) -> None:
        with pytest.raises(TypeError, match="Cannot update a ndarray"):
            bores.update(np.zeros(2), x=1)


class TestValidationRuns:
    """The result is checked as if it were built by hand."""

    def test_a_value_the_class_rejects_raises(self) -> None:
        with pytest.raises(ValidationError, match="must be >= 1"):
            NewtonOptions().update(maximum_newton_iterations=0)

    def test_a_case_whose_parts_no_longer_fit_is_refused(self, case: SimulationCase) -> None:
        other = case.runspec.convert(UnitSystem.METRIC)
        with pytest.raises(bores.errors.CaseValidationError):
            case.update(runspec=other)


class TestSimulationCaseUpdate:
    """What a case does on its own when updated."""

    def test_the_copy_has_a_fresh_timer_so_it_can_be_run_again(self, case: SimulationCase) -> None:
        *_, first = bores.run(case)
        again = case.update(title="again")
        assert again.runspec.timer is not case.runspec.timer
        assert again.runspec.timer is not None and again.runspec.timer.elapsed_time == 0
        *_, second = bores.run(again)
        assert second.steps == first.steps

    def test_the_workspace_is_never_carried_over(self, case: SimulationCase) -> None:
        old = case.workspace
        updated = case.update(title="renamed")
        assert updated.workspace is not old
        assert case.workspace is old

    def test_a_new_model_without_its_source_warns_that_wells_are_lost(
        self, case: SimulationCase
    ) -> None:
        with pytest.warns(UserWarning, match="source_model"):
            updated = case.update(model=lambda model: copy.copy(model))
        assert updated.source_model is None

    def test_a_timer_edit_is_on_a_fresh_timer_with_the_same_configuration(
        self, case: SimulationCase
    ) -> None:
        timer = case.runspec.timer
        assert timer is not None
        updated = case.update(
            runspec=lambda runspec: runspec.update(timer=lambda t: t.update(simulation_time=3.0))
        )
        assert updated.runspec.timer is not None
        assert updated.runspec.timer.simulation_time == 3.0
        assert updated.runspec.timer.maximum_step_size == timer.maximum_step_size
        assert updated.runspec.timer.elapsed_time == 0


class TestTimerUpdate:
    """A timer's copy is fresh."""

    def test_the_runtime_state_starts_over(self, case: SimulationCase) -> None:
        timer = case.runspec.timer
        assert timer is not None
        timer.accept_step(step_size=timer.initial_step_size)
        assert timer.elapsed_time > 0
        fresh = timer.update(simulation_time=timer.simulation_time)
        assert fresh is timer  # nothing changed, so nothing is copied
        fresh = timer.update(maximum_cfl=timer.maximum_cfl * 0.5)
        assert fresh.elapsed_time == 0 and fresh.step == 0
        assert timer.elapsed_time > 0


class TestReservoirUpdate:
    """A reservoir is updated without applying its faults again or keeping a stale cache."""

    @pytest.fixture
    def reservoir(self, case: SimulationCase) -> Reservoir:
        assert case.source_model is not None
        return case.source_model.reservoir

    def test_the_transmissibilities_are_recomputed_for_the_new_rock(
        self, reservoir: Reservoir
    ) -> None:
        before = reservoir.transmissibilities.interior.copy()
        scaled = reservoir.update(
            rock=lambda rock: attrs.evolve(
                rock,
                absolute_permeability=attrs.evolve(
                    rock.absolute_permeability,
                    x=rock.absolute_permeability.x * 2.0,
                    y=rock.absolute_permeability.y * 2.0,
                    z=rock.absolute_permeability.z * 2.0,
                ),
            )
        )
        assert scaled._transmissibilities is None
        np.testing.assert_allclose(scaled.transmissibilities.interior, before * 2.0)
        np.testing.assert_array_equal(reservoir.transmissibilities.interior, before)

    def test_the_grid_and_the_rest_are_shared(self, reservoir: Reservoir) -> None:
        updated = reservoir.update(regions=None)
        assert updated.grid is reservoir.grid
        assert updated.rock is reservoir.rock
        assert updated.regions is None

    def test_faults_are_refused(self, reservoir: Reservoir) -> None:
        with pytest.raises(ValidationError, match="Faults are applied"):
            reservoir.update(faults=[])

    def test_a_component_in_another_unit_system_is_refused(self, reservoir: Reservoir) -> None:
        other = reservoir.rock.convert(UnitSystem.METRIC)
        with pytest.raises(ValidationError, match="Convert it first"):
            reservoir.update(rock=other)

    def test_nothing_to_change_is_the_same_reservoir(self, reservoir: Reservoir) -> None:
        assert reservoir.update() is reservoir


class TestBlackOilModelUpdate:
    """A model's components are swapped without converting or rebuilding the rest."""

    def test_wells_can_be_removed_and_the_rest_is_shared(self, case: SimulationCase) -> None:
        model = case.source_model
        assert model is not None
        updated = model.update(wells=None)
        assert updated.wells is None
        assert updated.reservoir is model.reservoir
        assert updated.fluid is model.fluid
        assert updated.unit_system == model.unit_system

    def test_a_component_in_another_unit_system_is_refused(self, case: SimulationCase) -> None:
        model = case.source_model
        assert model is not None
        with pytest.raises(ValidationError, match="Convert it first"):
            model.update(fluid=model.fluid.convert(UnitSystem.METRIC))


class TestPlainContainers:
    """Dicts and named tuples are updated too."""

    def test_a_dict_gets_a_new_dict(self) -> None:
        original = {"a": 1, "b": 2}
        updated = bores.update(original, b=lambda value: value + 1, c=3)
        assert updated == {"a": 1, "b": 3, "c": 3}
        assert original == {"a": 1, "b": 2}

    def test_a_named_tuple_is_replaced_by_field(self) -> None:
        class Point(typing.NamedTuple):
            x: int
            y: int

        assert bores.update(Point(1, 2), y=5) == Point(1, 5)

    def test_a_plain_tuple_is_refused(self) -> None:
        with pytest.raises(TypeError, match="named tuple"):
            bores.update((1, 2), x=1)


class TestTypedSignatures:
    """The typed `update` of the main classes names exactly the fields that can be updated."""

    @pytest.mark.parametrize(
        ("cls", "excluded"), [(SimulationCase, set()), (RunSpec, {"unit_system"})]
    )
    def test_its_parameters_are_the_updatable_fields(self, cls: type, excluded: set[str]) -> None:
        parameters = {
            name
            for name, parameter in inspect.signature(cls.update).parameters.items()  # type: ignore[attr-defined]
            if name != "self" and parameter.kind is inspect.Parameter.KEYWORD_ONLY
        }
        assert parameters == set(get_updatable_fields(cls)) - excluded

    def test_the_timer_runtime_fields_are_not_updatable(self) -> None:
        assert "elapsed_time" not in get_updatable_fields(Timer)
        assert "maximum_step_size" in get_updatable_fields(Timer)
        assert "absolute_permeability" in get_updatable_fields(Rock)
