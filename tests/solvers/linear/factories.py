"""Block matrices for the linear solver tests."""

import typing

import numpy as np
import numpy.typing as npt
from scipy import sparse

from bores.solvers.linear import status
from bores.solvers.linear.border import build_empty_border
from bores.solvers.linear.preconditioners.amg import get_amg_parameters
from bores.solvers.linear.preconditioners.data import get_preconditioner_parameters
from bores.solvers.linear.preconditioners.dispatch import (
    apply_preconditioner_to,
    setup_preconditioner,
)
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


def make_tridiagonal_matrix(*, rows: Integer, size: Integer, seed: Integer = 0) -> BlockMatrix:
    """A block tridiagonal matrix with a dominant diagonal."""
    generator = np.random.default_rng(seed)
    indptr = [0]
    indices: list[int] = []
    for row in range(rows):
        columns = [c for c in (row - 1, row, row + 1) if 0 <= c < rows]
        indices += columns
        indptr.append(len(indices))
    values = generator.standard_normal((len(indices), size, size))
    for k, column in enumerate(indices):
        row = int(np.searchsorted(indptr, k, side="right")) - 1
        if row == column:
            values[k] += 4.0 * size * np.eye(size)
    return BlockMatrix(
        indptr=np.array(indptr, dtype=np.int32),
        indices=np.array(indices, dtype=np.int32),
        values=values,
        size=int(size),
    )


def reference_block_ilu0(
    *, matrix: BlockMatrix, domains: npt.NDArray | None = None
) -> typing.Callable[[npt.NDArray], npt.NDArray]:
    """
    A block ILU(0) written with dense blocks and dictionaries, as a definition to compare the
    kernels with.

    :param matrix: The matrix.
    :param domains: Where each domain of rows starts, then the row count. Couplings between
        domains are left out. One domain for `None`.
    :returns: A function that applies the factorization to a vector.
    """
    n = matrix.indptr.shape[0] - 1
    size = matrix.size
    bounds = domains if domains is not None else np.array([0, n])
    domain_of = np.searchsorted(bounds, np.arange(n), side="right") - 1
    blocks = {}
    for row in range(n):
        for k in range(matrix.indptr[row], matrix.indptr[row + 1]):
            column = int(matrix.indices[k])
            if domain_of[column] == domain_of[row]:
                blocks[row, column] = matrix.values[k].copy()
    columns_of = {row: sorted(c for (r, c) in blocks if r == row) for row in range(n)}
    for row in range(n):
        for k in [c for c in columns_of[row] if c < row]:
            blocks[row, k] = blocks[row, k] @ np.linalg.inv(blocks[k, k])
            for j in [c for c in columns_of[k] if c > k]:
                if (row, j) in blocks:
                    blocks[row, j] = blocks[row, j] - blocks[row, k] @ blocks[k, j]

    def apply(rhs: npt.NDArray) -> npt.NDArray:
        y = rhs.reshape(n, size).copy()
        for row in range(n):
            for k in [c for c in columns_of[row] if c < row]:
                y[row] -= blocks[row, k] @ y[k]
        for row in range(n - 1, -1, -1):
            for k in [c for c in columns_of[row] if c > row]:
                y[row] -= blocks[row, k] @ y[k]
            y[row] = np.linalg.solve(blocks[row, row], y[row])
        return y.ravel()

    return apply


def make_operator(
    *, matrix: BlockMatrix, name: str, smoother: str | None = None, **options: typing.Any
) -> typing.Any:
    """
    The workspace, matrix and setup of a preconditioner, and a function that applies it. A
    `smoother` is the multigrid smoother of its parameters.
    """
    if smoother is not None:
        options["parameters"] = get_preconditioner_parameters(
            amg=get_amg_parameters(smoother=smoother)
        )
    workspace = matrix.make_workspace()
    data_matrix = workspace.get_matrix(values=matrix.values)
    result = setup_preconditioner(
        workspace=workspace,
        matrix=data_matrix,
        name=name,
        **options,  # type: ignore[arg-type]
    )
    assert result.code == status.CONVERGED

    def apply(vector: np.ndarray) -> np.ndarray:
        out = np.zeros_like(vector)
        apply_preconditioner_to(
            workspace=workspace,
            matrix=data_matrix,
            data=result.data,
            border=build_empty_border(),
            rhs=vector,
            out=out,
        )
        return out

    return workspace, data_matrix, result, apply


def random_blocks(*, count: int, size: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Well-conditioned random blocks."""
    generator = np.random.default_rng(seed)
    return generator.standard_normal((count, size, size)) + 3.0 * np.eye(size)
