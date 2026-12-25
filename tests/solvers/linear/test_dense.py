"""Tests for `bores.solvers.linear.dense`."""

import numba
import numpy as np
import pytest

from bores.errors import ValidationError
from bores.solvers.linear import dense
from tests.solvers.linear.factories import make_grid_matrix, make_right_hand_side, random_blocks

SIZES = pytest.mark.parametrize("size", (1, 2, 3, 4, 5))


class TestBlockTag:
    """The tag that gives a kernel its block size."""

    @SIZES
    def test_the_tag_has_the_length_of_the_size(self, size: int) -> None:
        assert len(dense.get_block_tag(size=size)) == size

    @pytest.mark.parametrize("size", [0, -1])
    def test_a_size_below_one_is_refused(self, size: int) -> None:
        with pytest.raises(ValidationError, match="unknowns per cell"):
            dense.get_block_tag(size=size)


class TestInvertBlock:
    """The inverse of one block."""

    @SIZES
    def test_it_agrees_with_numpy(self, size: int) -> None:
        source = random_blocks(count=20, size=size)
        out = np.zeros_like(source)

        codes = [
            dense.invert_block(
                block=dense.get_block_tag(size=size),
                source=source,
                source_index=k,
                out=out,
                out_index=k,
                pivots=np.zeros(size),
            )
            for k in range(20)
        ]

        assert codes == [0] * 20
        np.testing.assert_allclose(out, np.linalg.inv(source), rtol=1e-12, atol=1e-12)

    @SIZES
    def test_a_singular_block_gives_the_identity_and_a_code(self, size: int) -> None:
        source = np.zeros((1, size, size))
        out = np.full((1, size, size), np.nan)

        code = dense.invert_block(
            block=dense.get_block_tag(size=size),
            source=source,
            source_index=0,
            out=out,
            out_index=0,
            pivots=np.zeros(size),
        )

        assert code == 1
        np.testing.assert_array_equal(out[0], np.eye(size))

    @SIZES
    def test_a_block_that_is_not_finite_is_singular(self, size: int) -> None:
        source = random_blocks(count=1, size=size)
        source[0, 0, 0] = np.nan
        out = np.zeros_like(source)

        code = dense.invert_block(
            block=dense.get_block_tag(size=size),
            source=source,
            source_index=0,
            out=out,
            out_index=0,
            pivots=np.zeros(size),
        )

        assert code == 1


class TestRowRanges:
    """The cut of the rows into ranges."""

    def test_a_small_matrix_is_one_range(self) -> None:
        indptr = np.arange(0, 7 * 100 + 1, 7, dtype=np.int32)

        ranges = dense.build_row_ranges(indptr=indptr)

        np.testing.assert_array_equal(ranges, [0, 100])

    def test_a_matrix_below_the_parallel_limit_is_one_range_however_large_its_rows(self) -> None:
        rows = dense.MINIMUM_PARALLEL_ROWS - 1
        indptr = np.arange(0, 7 * rows + 1, 7, dtype=np.int32)

        np.testing.assert_array_equal(dense.build_row_ranges(indptr=indptr), [0, rows])

    def test_a_matrix_at_the_parallel_limit_is_cut_into_ranges(self) -> None:
        rows = dense.MINIMUM_PARALLEL_ROWS
        indptr = np.arange(0, 7 * rows + 1, 7, dtype=np.int32)

        assert dense.build_row_ranges(indptr=indptr).shape[0] > 2

    def test_the_ranges_cover_every_row_once_in_order(self) -> None:
        counts = np.random.default_rng(0).integers(1, 10, 20_000)
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)

        ranges = dense.build_row_ranges(indptr=indptr)

        assert ranges[0] == 0
        assert ranges[-1] == 20_000
        assert np.all(np.diff(ranges) > 0)
        assert ranges.shape[0] - 1 <= dense.MAXIMUM_RANGES

    def test_the_ranges_hold_about_equal_work(self) -> None:
        counts = np.random.default_rng(1).integers(1, 10, 20_000)
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)

        ranges = dense.build_row_ranges(indptr=indptr)
        work = np.diff(indptr[ranges] + ranges)

        assert work.max() < 1.2 * work.mean()


class TestMultiplyBlocks:
    """The product of a block matrix with a vector."""

    @SIZES
    def test_it_agrees_with_scipy(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(6, 5, 4), size=size, seed=size)
        workspace = matrix.make_workspace()
        x = make_right_hand_side(matrix=matrix, seed=9)
        out = np.zeros_like(x)

        dense.multiply_blocks(
            block=workspace.block,
            indptr=workspace.indptr,
            indices=workspace.indices,
            values=matrix.values,
            x=x,
            out=out,
            ranges=workspace.ranges,
        )

        np.testing.assert_allclose(out, matrix.to_scipy() @ x, rtol=1e-12, atol=1e-12)

    def test_the_result_is_the_same_bits_on_any_number_of_threads(self) -> None:
        matrix = make_grid_matrix(shape=(30, 30, 25), size=3, seed=2)
        workspace = matrix.make_workspace()
        assert workspace.ranges.shape[0] > 2
        x = make_right_hand_side(matrix=matrix)
        results = []
        kept = numba.get_num_threads()
        try:
            for threads in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
                numba.set_num_threads(threads)
                out = np.zeros_like(x)
                dense.multiply_blocks(
                    block=workspace.block,
                    indptr=workspace.indptr,
                    indices=workspace.indices,
                    values=matrix.values,
                    x=x,
                    out=out,
                    ranges=workspace.ranges,
                )
                results.append(out)
        finally:
            numba.set_num_threads(kept)

        np.testing.assert_array_equal(results[0], results[1])

    @SIZES
    def test_a_row_adds_the_products_of_each_block_before_adding_them_to_the_row(
        self, size: int
    ) -> None:
        matrix = make_grid_matrix(shape=(4, 3, 3), size=size, seed=size)
        workspace = matrix.make_workspace()
        x = make_right_hand_side(matrix=matrix, seed=8)
        out = np.zeros_like(x)
        dense.multiply_blocks(
            block=workspace.block,
            indptr=workspace.indptr,
            indices=workspace.indices,
            values=matrix.values,
            x=x,
            out=out,
            ranges=workspace.ranges,
        )

        expected = np.zeros_like(x)
        for row in range(workspace.n_rows):
            for entry in range(workspace.indptr[row], workspace.indptr[row + 1]):
                base = int(workspace.indices[entry]) * size
                for a in range(size):
                    total = matrix.values[entry, a, 0] * x[base]
                    for c in range(1, size):
                        total += matrix.values[entry, a, c] * x[base + c]
                    expected[row * size + a] += total

        np.testing.assert_array_equal(out, expected)

    @SIZES
    def test_the_residual_is_the_right_hand_side_minus_the_product(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(5, 5, 3), size=size, seed=3)
        workspace = matrix.make_workspace()
        x = make_right_hand_side(matrix=matrix, seed=4)
        rhs = make_right_hand_side(matrix=matrix, seed=5)
        out = np.zeros_like(x)

        dense.compute_residual(
            block=workspace.block,
            indptr=workspace.indptr,
            indices=workspace.indices,
            values=matrix.values,
            rhs=rhs,
            x=x,
            out=out,
            ranges=workspace.ranges,
        )

        np.testing.assert_allclose(out, rhs - matrix.to_scipy() @ x, rtol=1e-12, atol=1e-12)
