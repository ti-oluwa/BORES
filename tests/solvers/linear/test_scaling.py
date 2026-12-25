"""Tests for `bores.solvers.linear.scaling`."""

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from bores.errors import ValidationError
from bores.solvers.linear import dense, scaling
from tests.solvers.linear.factories import make_grid_matrix, make_right_hand_side

SIZES = pytest.mark.parametrize("size", [1, 3])
METHODS = pytest.mark.parametrize(
    "methods", ["row", "column", "diagonal", ("row", "column"), ("row", "diagonal")]
)


def scale_copy(*, matrix, rhs, methods):
    """Scales a copy of a matrix and right-hand side, and gives the factors."""
    workspace = matrix.make_workspace()
    values = matrix.values.copy()
    scaled_rhs = rhs.copy()
    n = workspace.n_unknowns
    factors = scaling.apply_scaling(
        block=dense.get_block_tag(size=matrix.size),
        indptr=workspace.indptr,
        indices=workspace.indices,
        values=values,
        diagonal_slots=workspace.diagonal_slots,
        rhs=scaled_rhs,
        methods=scaling.get_method_codes(methods),
        row_scale=np.zeros(n),
        column_scale=np.zeros(n),
        column_work=np.zeros(n),
    )
    return values, scaled_rhs, factors


class TestScaleBlocks:
    """The scaled system has the same solution as the system it was made from."""

    @SIZES
    @METHODS
    def test_the_unscaled_solution_is_that_of_the_system(self, size: int, methods: object) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=size, seed=size, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)

        values, scaled_rhs, factors = scale_copy(matrix=matrix, rhs=rhs, methods=methods)

        scaled = matrix._replace(values=values).to_scipy()
        solution = spsolve(scaled.tocsc(), scaled_rhs) * factors.column_scale
        np.testing.assert_allclose(
            solution, spsolve(matrix.to_scipy().tocsc(), rhs), rtol=1e-8, atol=1e-10
        )

    @SIZES
    def test_the_scaled_matrix_is_the_product_of_the_factors(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=size, seed=2, heterogeneity=1.0)
        rhs = make_right_hand_side(matrix=matrix)

        values, scaled_rhs, factors = scale_copy(matrix=matrix, rhs=rhs, methods=("row", "column"))

        original = matrix.to_scipy().toarray()
        scaled = matrix._replace(values=values).to_scipy().toarray()
        expected = factors.row_scale[:, None] * original * factors.column_scale[None, :]
        np.testing.assert_allclose(scaled, expected, rtol=1e-12)
        np.testing.assert_allclose(scaled_rhs, factors.row_scale * rhs, rtol=1e-12)

    def test_row_scaling_gives_rows_of_unit_sum(self) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=3, seed=2, heterogeneity=1.0)
        values, _, _ = scale_copy(
            matrix=matrix, rhs=make_right_hand_side(matrix=matrix), methods="row"
        )
        sums = abs(matrix._replace(values=values).to_scipy()).sum(axis=1)
        np.testing.assert_allclose(np.asarray(sums).ravel(), 1.0, rtol=1e-12)

    def test_the_input_is_left_as_it_was(self) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=3, seed=2)
        before = matrix.values.copy()
        scale_copy(matrix=matrix, rhs=make_right_hand_side(matrix=matrix), methods="row")
        np.testing.assert_array_equal(matrix.values, before)


class TestMethodCodes:
    """The scaling setting as codes."""

    def test_the_methods_are_coded_in_the_order_given(self) -> None:
        codes = scaling.get_method_codes(("column", "row"))
        assert list(codes) == [scaling.COLUMN_METHOD, scaling.ROW_METHOD]

    def test_a_method_that_is_not_one_is_refused_with_the_methods(self) -> None:
        with pytest.raises(ValidationError, match="diagonal"):
            scaling.get_method_codes("rows")
