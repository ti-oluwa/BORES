"""A quarter five-spot is symmetric about the diagonal between its wells, and so is its answer."""

import numpy as np
import pytest

from tests.solvers.factories import make_tiny_case

make_fresh_case = make_tiny_case.__wrapped__

pytestmark = pytest.mark.integration

SIZE = 7


class TestFiveSpotSymmetry:
    @pytest.fixture(scope="class")
    def last_state(self):
        case, _, _ = make_fresh_case(name="five_spot")
        *_, last = case.run(yield_states=True)
        return last.state

    @pytest.mark.parametrize("name", ["water_saturation", "pressure"])
    def test_swapping_the_two_horizontal_axes_leaves_the_field_unchanged(
        self, last_state, name: str
    ) -> None:
        field = np.asarray(getattr(last_state.reservoir, name)).reshape(SIZE, SIZE)
        np.testing.assert_allclose(field, field.T, rtol=1e-6, atol=1e-6)

    def test_the_flood_has_moved_water_away_from_the_injector(self, last_state) -> None:
        saturation = np.asarray(last_state.reservoir.water_saturation).reshape(SIZE, SIZE)
        assert saturation[0, 0] > saturation[SIZE // 2, SIZE // 2] > saturation[-1, -1]
        assert saturation[0, 0] > 0.5
