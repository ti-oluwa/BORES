"""Block matrices for the linear solver tests."""

import typing

import numpy as np
import numpy.typing as npt
from scipy import sparse

from bores.solvers.linear.workspace import LinearWorkspace, build_linear_workspace
from bores.types import Integer, Number


class BlockMatrix(typing.NamedTuple):
    """A block matrix in the form the kernels read."""

    indptr: npt.NDArray[np.int32]
    indices: npt.NDArray[np.int32]
    values: npt.NDArray[np.float64]
    size: Integer

    def to_scipy(self) -> sparse.csr_array:
        """The matrix as scipy CSR."""
        n = (self.indptr.shape[0] - 1) * self.size
        return sparse.csr_array(
            sparse.bsr_array((self.values, self.indices, self.indptr), shape=(n, n))
        )

    def make_workspace(self) -> LinearWorkspace:
        """The linear workspace of the pattern."""
        return build_linear_workspace(indptr=self.indptr, indices=self.indices, size=self.size)


def make_grid_matrix(
    *,
    shape: tuple[int, int, int],
    size: Integer,
    seed: Integer = 0,
    coupling: Number = 1.0,
    vertical: Number = 1.0,
    heterogeneity: Number = 0.0,
) -> BlockMatrix:
    """
    A block matrix on a regular grid with a seven-point pattern: a flow-like pressure coupling
    (negative off-diagonal, diagonal the sum of the couplings plus an accumulation term) in the
    first unknown, and a diagonally dominant coupling of the others. It is not symmetric.

    :param shape: The cells in each direction.
    :param size: The unknowns per cell.
    :param seed: The seed of the random part.
    :param coupling: The scale of the couplings between cells.
    :param vertical: The scale of the vertical couplings against the horizontal ones.
    :param heterogeneity: The standard deviation of the log of the cell conductivity, 0 for none.
    :returns: The matrix.
    """
    generator = np.random.default_rng(seed)
    nx, ny, nz = shape
    n = nx * ny * nz
    conductivity = np.exp(heterogeneity * generator.standard_normal(n))
    index = np.arange(n).reshape(nx, ny, nz)
    rows: list[npt.NDArray] = []
    columns: list[npt.NDArray] = []
    weights: list[npt.NDArray] = []
    for axis, scale in ((0, 1.0), (1, 1.0), (2, vertical)):
        first = np.take(index, np.arange(index.shape[axis] - 1), axis=axis).ravel()
        second = np.take(index, np.arange(1, index.shape[axis]), axis=axis).ravel()
        harmonic = 2.0 * conductivity[first] * conductivity[second]
        harmonic /= conductivity[first] + conductivity[second]
        rows += [first, second]
        columns += [second, first]
        weights += [scale * coupling * harmonic] * 2
    row = np.concatenate(rows)
    column = np.concatenate(columns)
    weight = np.concatenate(weights)
    pressure = sparse.coo_array((-weight, (row, column)), shape=(n, n)).tocsr()
    pressure.sum_duplicates()
    accumulation = 0.05 * coupling * (1.0 + generator.random(n))
    degree = -np.asarray(pressure.sum(axis=1)).ravel() + accumulation

    pattern = (pressure + sparse.identity(n, format="csr")).tocsr()
    pattern.sort_indices()
    indptr = pattern.indptr.astype(np.int32)
    indices = pattern.indices.astype(np.int32)
    values = np.zeros((indices.shape[0], size, size))
    row_of = np.repeat(np.arange(n), np.diff(indptr))
    is_diagonal = row_of == indices
    diagonal = np.flatnonzero(is_diagonal)
    off = np.flatnonzero(~is_diagonal)
    values[off, 0, 0] = pattern.data[off]
    values[diagonal, 0, 0] = degree
    if size > 1:
        values[:, 1:, 1:] = 0.0
        values[off, 0, 1:] = (
            0.1
            * generator.standard_normal((off.shape[0], size - 1))
            * (-values[off, 0, 0][:, None])
        )
        values[:, 1:, 0] = 0.1 * generator.standard_normal((indices.shape[0], size - 1))
        for a in range(1, size):
            values[diagonal, a, a] = 1.0 + generator.random(n)
        values[diagonal, 0, 1:] = 0.05 * degree[:, None] * generator.standard_normal((n, size - 1))
        values[diagonal, 1:, 0] = 0.05 * generator.standard_normal((n, size - 1))
        for a in range(1, size):
            values[off, a, a] = -0.05 * generator.random(off.shape[0])
    return BlockMatrix(indptr=indptr, indices=indices, values=values, size=int(size))


def make_right_hand_side(*, matrix: BlockMatrix, seed: Integer = 1) -> npt.NDArray[np.float64]:
    """A random right-hand side for a block matrix."""
    n = (matrix.indptr.shape[0] - 1) * matrix.size
    return np.random.default_rng(seed).standard_normal(n)
