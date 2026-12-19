"""Tests for the finite-difference helpers the Jacobian tests rely on."""

import numpy as np
import pytest

from tests.solvers.helpers import assert_jacobian_close, finite_difference_jacobian


def residual(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] ** 2 * x[1], np.sin(x[0]) + 3.0 * x[1], 5.0])


def exact(x: np.ndarray) -> np.ndarray:
    return np.array([[2 * x[0] * x[1], x[0] ** 2], [np.cos(x[0]), 3.0], [0.0, 0.0]])


class TestFiniteDifferenceJacobian:
    """The reference the real Jacobians are judged against must itself be right."""

    @pytest.mark.parametrize("point", [[1.5, -2.0], [0.0, 0.0], [3000.0, 0.4]])
    def test_matches_the_analytic_derivative(self, point: list[float]) -> None:
        x = np.array(point)
        assert_jacobian_close(
            analytic=exact(x),
            numeric=finite_difference_jacobian(residual=residual, x=x),
            rtol=1e-6,
        )

    def test_a_wrong_entry_is_caught(self) -> None:
        x = np.array([1.5, -2.0])
        wrong = exact(x)
        wrong[1, 0] *= 1.01
        with pytest.raises(AssertionError):
            assert_jacobian_close(
                analytic=wrong, numeric=finite_difference_jacobian(residual=residual, x=x)
            )

    def test_per_column_steps_resolve_a_small_scale_unknown(self) -> None:
        def small(x: np.ndarray) -> np.ndarray:
            return np.array([x[0] ** 3 * 1e12 + x[1]])

        x = np.array([1e-5, 3000.0])
        numeric = finite_difference_jacobian(
            residual=small, x=x, absolute_steps=np.array([1e-8, 1.0])
        )
        np.testing.assert_allclose(numeric, [[3e12 * 1e-10, 1.0]], rtol=1e-4)
