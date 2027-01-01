"""Tests for `bores.solvers.linear.preconditioners.sparse_lu`."""

import numpy as np
import pytest
from scipy import sparse  # type: ignore[import-untyped]

from bores.solvers.linear.preconditioners.sparse_lu import (
    analyze_pattern,
    factorize,
    solve_factors,
)

SHAPES = pytest.mark.parametrize("shape", [(1, 1), (7, 1), (12, 9), (30, 20)])


def make_pressure_matrix(*, shape: tuple[int, int], seed: int = 1) -> sparse.csr_matrix:
    """A diagonally dominant five-point matrix with unequal couplings, as a pressure matrix is."""
    generator = np.random.default_rng(seed)
    rows = []
    columns = []
    values = []
    columns_count, rows_count = shape
    for j in range(rows_count):
        for i in range(columns_count):
            cell = j * columns_count + i
            total = 0.1
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if 0 <= i + di < columns_count and 0 <= j + dj < rows_count:
                    coupling = generator.uniform(0.1, 10.0)
                    rows.append(cell)
                    columns.append(cell + di + dj * columns_count)
                    values.append(-coupling)
                    total += coupling
            rows.append(cell)
            columns.append(cell)
            values.append(total)

    size = columns_count * rows_count
    matrix = sparse.csr_matrix((values, (rows, columns)), (size, size))
    matrix.sort_indices()
    return matrix


class TestSolvingWithTheFactors:
    """Solving a pressure matrix exactly with its sparse factors."""

    @SHAPES
    def test_the_solution_is_that_of_the_matrix(self, shape: tuple[int, int]) -> None:
        matrix = make_pressure_matrix(shape=shape)
        expected = np.random.default_rng(2).normal(size=matrix.shape[0])
        factors = analyze_pattern(
            indptr=matrix.indptr, indices=matrix.indices, maximum_operations=10**8
        )
        solution = np.zeros_like(expected)

        assert factorize(factors=factors, values=matrix.data)
        solve_factors(factors=factors, rhs=matrix @ expected, out=solution)

        np.testing.assert_allclose(solution, expected, rtol=1e-10)

    def test_the_analysis_serves_other_values_of_the_pattern(self) -> None:
        matrix = make_pressure_matrix(shape=(12, 9), seed=1)
        other = make_pressure_matrix(shape=(12, 9), seed=5)
        expected = np.random.default_rng(2).normal(size=matrix.shape[0])
        factors = analyze_pattern(
            indptr=matrix.indptr, indices=matrix.indices, maximum_operations=10**8
        )
        solution = np.zeros_like(expected)

        factorize(factors=factors, values=matrix.data)
        factorize(factors=factors, values=other.data)
        solve_factors(factors=factors, rhs=other @ expected, out=solution)

        np.testing.assert_allclose(solution, expected, rtol=1e-10)


class TestRefusingToFactorize:
    """The cases that are left to the multigrid."""

    def test_a_pattern_that_takes_too_many_operations_has_no_factors(self) -> None:
        matrix = make_pressure_matrix(shape=(30, 20))

        factors = analyze_pattern(
            indptr=matrix.indptr, indices=matrix.indices, maximum_operations=100
        )

        assert factors.order.shape[0] == 0

    @pytest.mark.parametrize("value", [0.0, np.nan, np.inf])
    def test_a_pivot_that_cannot_be_used_is_refused(self, value: float) -> None:
        matrix = make_pressure_matrix(shape=(7, 1))
        factors = analyze_pattern(
            indptr=matrix.indptr, indices=matrix.indices, maximum_operations=10**8
        )
        values = matrix.data.copy()
        values[:] = value

        assert not factorize(factors=factors, values=values)
