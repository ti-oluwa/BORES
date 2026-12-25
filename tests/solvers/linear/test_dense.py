"""Tests for `bores.solvers.linear.dense`."""

import numba
import numpy as np
import numpy.typing as npt
import pytest

from bores.errors import ValidationError
from bores.solvers.linear import dense
from tests.solvers.linear.factories import make_grid_matrix, make_right_hand_side

SIZES = pytest.mark.parametrize("size", dense.BLOCK_SIZES)


def random_blocks(*, count: int, size: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Well-conditioned random blocks."""
    generator = np.random.default_rng(seed)
    return generator.standard_normal((count, size, size)) + 3.0 * np.eye(size)


class TestBlockTag:
    """The tag that gives a kernel its block size."""

    @SIZES
    def test_the_tag_has_the_length_of_the_size(self, size: int) -> None:
        assert len(dense.get_block_tag(size=size)) == size

    @pytest.mark.parametrize("size", [0, 4, 9])
    def test_an_unsupported_size_is_refused(self, size: int) -> None:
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
        )

        assert code == 1


class TestRowRanges:
    """The cut of the rows into ranges."""

    def test_a_small_matrix_is_one_range(self) -> None:
        indptr = np.arange(0, 7 * 100 + 1, 7, dtype=np.int32)

        ranges = dense.build_row_ranges(indptr=indptr)

        np.testing.assert_array_equal(ranges, [0, 100])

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
        matrix = make_grid_matrix(shape=(20, 20, 10), size=3, seed=2)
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

        assert results[0].tobytes() == results[1].tobytes()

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


class TestDiagonalInverses:
    """The inverted diagonal blocks and the block Jacobi product."""

    @SIZES
    def test_the_inverted_diagonal_times_the_diagonal_is_the_identity(self, size: int) -> None:
        matrix = make_grid_matrix(shape=(5, 4, 3), size=size, seed=6)
        workspace = matrix.make_workspace()

        dense.invert_diagonals(
            block=workspace.block,
            values=matrix.values,
            diagonal_slots=workspace.diagonal_slots,
            inverses=workspace.inverses,
            ranges=workspace.ranges,
            failures=workspace.failures,
        )

        product = workspace.inverses @ matrix.values[workspace.diagonal_slots]
        np.testing.assert_allclose(
            product, np.broadcast_to(np.eye(size), product.shape), atol=1e-10
        )
        assert np.all(workspace.failures == -1)

    def test_a_singular_diagonal_block_is_reported_by_its_row(self) -> None:
        matrix = make_grid_matrix(shape=(4, 4, 2), size=3, seed=7)
        workspace = matrix.make_workspace()
        values = matrix.values.copy()
        values[workspace.diagonal_slots[5]] = 0.0

        dense.invert_diagonals(
            block=workspace.block,
            values=values,
            diagonal_slots=workspace.diagonal_slots,
            inverses=workspace.inverses,
            ranges=workspace.ranges,
            failures=workspace.failures,
        )

        assert workspace.failures[0] == 5
        np.testing.assert_array_equal(workspace.inverses[5], np.eye(3))

    @SIZES
    def test_block_jacobi_solves_a_block_diagonal_system(self, size: int) -> None:
        count = 40
        blocks = random_blocks(count=count, size=size, seed=8)
        inverses = np.linalg.inv(blocks)
        rhs = np.random.default_rng(9).standard_normal(count * size)
        out = np.zeros_like(rhs)

        dense.multiply_by_inverse_diagonals(
            block=dense.get_block_tag(size=size),
            inverses=inverses,
            rhs=rhs,
            out=out,
            ranges=np.array([0, count], dtype=np.int32),
        )

        expected = np.linalg.solve(
            np.block([
                [blocks[i] if i == j else np.zeros((size, size)) for j in range(count)]
                for i in range(count)
            ]),
            rhs,
        )
        np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)

