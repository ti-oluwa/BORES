"""Tests for `bores.simulation.case.base`."""

import typing

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError
from bores.simulation.case.base import SimulationCase
from tests.simulation.factories import timer_of
from tests.solvers.factories import make_case_with_tubing_limit, make_tiny_case

PICKLED_CASES = [
    "dead_oil_water",
    "three_phase",
    "three_phase_capillary",
    "three_phase_scaled",
    "three_phase_hysteresis",
    "gas_water",
    "buckley_leverett",
    "five_spot",
    "faulted",
    "wet_gas",
    "dissolved_gas_in_water",
    "vaporized_water",
]


@pytest.mark.integration
class TestPickling:
    """A case pickles and comes back as an equal, working case, to be sent to another process."""

    @staticmethod
    def arrays_of(case: SimulationCase) -> dict[str, np.ndarray]:
        state = case.initial_state
        arrays = {
            "pressure": state.pressure,
            "water_saturation": state.water_saturation,
            "oil_saturation": state.oil_saturation,
            "gas_saturation": state.gas_saturation,
            "cell_volumes": case.model.reservoir.grid.cell_volumes,
        }
        assert all(array is not None for array in arrays.values())
        return typing.cast(dict[str, np.ndarray], arrays)

    @pytest.mark.parametrize("name", PICKLED_CASES)
    def test_the_copy_holds_the_same_arrays_with_the_same_layout(self, name: str) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name=name)
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        expected, actual = self.arrays_of(case), self.arrays_of(copy)
        for key, array in expected.items():
            assert actual[key].dtype == array.dtype
            assert actual[key].flags.c_contiguous == array.flags.c_contiguous
            assert np.array_equal(actual[key], array, equal_nan=True)
        assert copy.title == case.title
        assert timer_of(copy).simulation_time == timer_of(case).simulation_time

    def test_the_workspace_stays_behind_and_is_built_again(self) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        before = len(pickle.dumps(case))
        workspace = case.workspace
        content = pickle.dumps(case)
        assert len(content) == before
        assert case.workspace is workspace
        assert pickle.loads(content).workspace is not None

    def test_a_case_pickles_to_a_few_hundred_kilobytes_with_each_array_once(self) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        assert len(pickle.dumps(case, protocol=5)) < 600_000

    def test_a_case_whose_workspace_is_built_still_pickles(self) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        assert case.workspace is not None
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        assert np.array_equal(copy.initial_state.pressure, case.initial_state.pressure)

    @pytest.mark.parametrize("name", ["three_phase", "wet_gas"])
    def test_the_copy_runs_to_the_same_final_state(self, name: str) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name=name)
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        final = [
            list(each.run(display="none", yield_states=True))[-1].state for each in (case, copy)
        ]
        for field in ("pressure", "water_saturation", "gas_saturation", "oil_saturation"):
            assert np.array_equal(
                getattr(final[0].reservoir, field), getattr(final[1].reservoir, field)
            )

    def test_a_case_with_tubing_performance_runs_to_the_same_final_pressure(self) -> None:
        import pickle

        case = make_case_with_tubing_limit(thp=500.0)
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        final = [
            list(each.run(display="none", yield_states=True))[-1].state for each in (case, copy)
        ]
        assert np.array_equal(final[0].reservoir.pressure, final[1].reservoir.pressure)


@pytest.mark.integration
class TestPhases:
    """A case takes its phases from its tables when none are declared."""

    def test_undeclared_phases_are_read_from_the_tables(self) -> None:
        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        inferred = case.update(runspec=lambda runspec: runspec.update(phases=None))
        assert inferred.runspec.phases == case.model.fluid.pvt.infer_phases()
        assert inferred.runspec.phases.dissolved_gas_in_oil

    def test_declared_phases_the_tables_cannot_provide_are_refused(self) -> None:
        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        declared = attrs.evolve(case.runspec.phases, vaporized_oil=True)
        with pytest.raises(ValidationError, match="vaporized_oil=False"):
            case.update(runspec=lambda runspec: runspec.update(phases=declared))

    def test_dissolved_gas_left_out_of_the_phases_is_warned_about(self) -> None:
        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        declared = attrs.evolve(case.runspec.phases, dissolved_gas_in_oil=False)
        with pytest.warns(UserWarning, match="dissolved_gas_in_oil"):
            case.update(runspec=lambda runspec: runspec.update(phases=declared))
