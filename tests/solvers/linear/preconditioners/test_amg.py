"""Tests for `bores.solvers.linear.preconditioners.amg`."""

import itertools

import numpy as np
import pytest
from scipy import sparse

from bores.solvers.linear import dense
from bores.solvers.linear.preconditioners import amg
from tests.solvers.linear.factories import BlockMatrix, make_grid_matrix

SMOOTHERS = pytest.mark.parametrize("smoother", sorted(amg.AMG_SMOOTHERS))


def build_hierarchy(
    *,
    matrix: BlockMatrix,
    smoother: str = "gauss_seidel",
    maximum_coarse_rows: int = 20,
    cycle: str = "v",
) -> tuple[amg.AmgLevels, amg.AmgData]:
    """A refreshed hierarchy of a matrix, coarsened on its first unknown."""
    size = matrix.values.shape[1]
    parameters = amg.get_amg_parameters(
        smoother=smoother, maximum_coarse_rows=maximum_coarse_rows, cycle=cycle
    )
    levels = amg.build_levels(
        indptr=matrix.indptr,
        indices=matrix.indices,
        strengths=matrix.values[:, 0, 0],
        parameters=parameters,
    )
    data = amg.build_amg_data(levels=levels, size=size, parameters=parameters)
    data.values[: matrix.values.shape[0]] = matrix.values
    unknowns = data.coarse_inverse.shape[0]
    amg.refresh_hierarchy(
        block=dense.get_block_tag(size=size),
        data=data,
        work=np.zeros((unknowns, 2 * unknowns)),
        pivots=np.zeros(size),
    )
    return levels, data


def get_level_matrix(*, data: amg.AmgData, level: int) -> sparse.csr_array:
    """A level of a hierarchy as scipy CSR."""
    first, last = data.row_offsets[level], data.row_offsets[level + 1]
    start, stop = data.indptr[first], data.indptr[last]
    return sparse.csr_array(
        (
            data.values[start:stop, 0, 0],
            data.indices[start:stop] - first,
            data.indptr[first : last + 1] - start,
        ),
        shape=(last - first, last - first),
    )


def get_prolongation(*, levels: amg.AmgLevels, level: int) -> sparse.csr_array:
    """The injection from a level's rows to the aggregates of the next."""
    aggregate = levels.aggregates[level]
    rows = aggregate.shape[0]
    return sparse.csr_array(
        (np.ones(rows), (np.arange(rows), aggregate)), shape=(rows, int(aggregate.max()) + 1)
    )


class TestAggregation:
    """The levels of a hierarchy."""

    def test_every_row_is_in_one_aggregate_and_the_levels_shrink(self) -> None:
        matrix = make_grid_matrix(shape=(12, 10, 6), size=1, seed=1)

        levels, _ = build_hierarchy(matrix=matrix)

        rows = [level.shape[0] - 1 for level in levels.indptrs]
        assert rows[0] == 720
        assert all(later < earlier for earlier, later in itertools.pairwise(rows))
        assert rows[-1] <= 20 or rows[-1] > 0.8 * rows[-2]
        for level, aggregate in enumerate(levels.aggregates):
            assert aggregate.min() == 0
            assert aggregate.max() == rows[level + 1] - 1
            assert np.unique(aggregate).shape[0] == rows[level + 1]

    def test_the_coarse_matrix_is_the_galerkin_product_of_the_aggregates(self) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=1, seed=2, heterogeneity=1.0)

        levels, data = build_hierarchy(matrix=matrix)

        fine = get_level_matrix(data=data, level=0)
        for level in range(len(levels.aggregates)):
            prolongation = get_prolongation(levels=levels, level=level)
            expected = prolongation.T @ get_level_matrix(data=data, level=level) @ prolongation
            actual = get_level_matrix(data=data, level=level + 1)
            np.testing.assert_allclose(
                actual.toarray(), expected.toarray(), rtol=1e-12, atol=1e-12
            )
        assert fine.shape[0] == 256

    def test_a_refresh_with_new_values_gives_the_product_of_the_new_values(self) -> None:
        matrix = make_grid_matrix(shape=(8, 8, 4), size=1, seed=3)
        levels, data = build_hierarchy(matrix=matrix)
        changed = make_grid_matrix(shape=(8, 8, 4), size=1, seed=4, heterogeneity=1.0)
        data.values[: changed.values.shape[0]] = changed.values
        unknowns = data.coarse_inverse.shape[0]

        amg.refresh_hierarchy(
            block=dense.get_block_tag(size=1),
            data=data,
            work=np.zeros((unknowns, 2 * unknowns)),
            pivots=np.zeros(1),
        )

        prolongation = get_prolongation(levels=levels, level=0)
        expected = prolongation.T @ changed.to_scipy() @ prolongation
        np.testing.assert_allclose(
            get_level_matrix(data=data, level=1).toarray(), expected.toarray(), atol=1e-12
        )

    def test_a_star_of_couplings_still_coarsens_and_ends(self) -> None:
        leaves = 300
        rows = leaves + 1
        pattern = sparse.lil_array((rows, rows))
        pattern[0, 0] = float(leaves)
        for leaf in range(1, rows):
            pattern[0, leaf] = -1.0
            pattern[leaf, 0] = -1.0
            pattern[leaf, leaf] = 2.0
        csr = sparse.csr_array(pattern)
        csr.sort_indices()

        levels = amg.build_levels(
            indptr=csr.indptr,
            indices=csr.indices,
            strengths=csr.data,
            parameters=amg.get_amg_parameters(maximum_coarse_rows=20),
        )

        assert len(levels.indptrs) <= amg.MAXIMUM_LEVELS

    def test_a_coarsest_level_above_the_limit_is_swept_not_factored(self) -> None:
        matrix = make_grid_matrix(shape=(30, 30, 1), size=1, seed=5)
        parameters = amg.get_amg_parameters(maximum_coarse_rows=amg.DENSE_COARSE_LIMIT + 100)
        levels = amg.build_levels(
            indptr=matrix.indptr,
            indices=matrix.indices,
            strengths=matrix.values[:, 0, 0],
            parameters=parameters,
        )

        data = amg.build_amg_data(levels=levels, size=1, parameters=parameters)

        assert data.coarse_inverse.shape[0] == 0 or data.coarse_inverse.shape[0] <= (
            amg.DENSE_COARSE_LIMIT
        )


class TestVCycle:
    """One cycle as a stationary iteration."""

    @SMOOTHERS
    def test_it_shrinks_the_error_of_a_poisson_problem(self, smoother: str) -> None:
        matrix = make_grid_matrix(shape=(16, 16, 4), size=1, seed=6)
        _, data = build_hierarchy(matrix=matrix, smoother=smoother)
        scipy_matrix = matrix.to_scipy()
        rows = scipy_matrix.shape[0]
        exact = np.random.default_rng(7).standard_normal(rows)
        rhs = scipy_matrix @ exact
        x = np.zeros(rows)
        errors = [np.linalg.norm(x - exact)]

        for _ in range(8):
            data.rhs[:rows] = rhs - scipy_matrix @ x
            amg.apply_vcycle(block=dense.get_block_tag(size=1), data=data)
            x += data.solution[:rows]
            errors.append(np.linalg.norm(x - exact))

        assert errors[-1] < 1e-2 * errors[0]
        assert all(later < earlier for earlier, later in itertools.pairwise(errors))

    def test_the_cycle_is_a_linear_operator(self) -> None:
        matrix = make_grid_matrix(shape=(10, 10, 3), size=1, seed=8)
        _, data = build_hierarchy(matrix=matrix)
        rows = matrix.indptr.shape[0] - 1
        generator = np.random.default_rng(9)
        first, second = generator.standard_normal((2, rows))

        def apply(vector: np.ndarray) -> np.ndarray:
            data.rhs[:rows] = vector
            amg.apply_vcycle(block=dense.get_block_tag(size=1), data=data)
            return data.solution[:rows].copy()

        np.testing.assert_allclose(
            apply(2.0 * first - 3.0 * second),
            2.0 * apply(first) - 3.0 * apply(second),
            rtol=1e-10,
            atol=1e-12,
        )


class TestKCycle:
    """The cycle that solves the coarse levels by flexible Krylov steps."""

    @pytest.mark.parametrize("size", [1, 3])
    def test_it_shrinks_the_error_more_than_the_v_cycle(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(16, 16, 4), size=size, seed=6)
        scipy_matrix = matrix.to_scipy()
        rows = scipy_matrix.shape[0]
        exact = np.random.default_rng(7).standard_normal(rows)
        rhs = scipy_matrix @ exact
        errors = {}

        for cycle in ("v", "k"):
            _, data = build_hierarchy(matrix=matrix, cycle=cycle, maximum_coarse_rows=8)
            x = np.zeros(rows)
            for _ in range(3):
                data.rhs[:rows] = rhs - scipy_matrix @ x
                amg.apply_vcycle(block=dense.get_block_tag(size=size), data=data)
                x += data.solution[:rows]
            errors[cycle] = np.linalg.norm(x - exact)

        assert data.row_offsets.shape[0] > 3
        assert errors["k"] < errors["v"]
