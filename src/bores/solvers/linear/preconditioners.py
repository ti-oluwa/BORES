"""The preconditioners of the linear solves."""

import logging
import typing

import numpy as np
import numpy.typing as npt
import pyamg  # type: ignore[import-untyped]
from scipy.sparse import (  # type: ignore[import-untyped]
    bsr_array,
    bsr_matrix,
    csr_array,
    csr_matrix,
)
from scipy.sparse.linalg import LinearOperator, spilu  # type: ignore[import-untyped]

from bores.errors import PreconditionerError, ValidationError
from bores.solvers.linear.blocks import (
    factorize_block_ilu0,
    factorize_block_ilu0_3x3,
    gather_diagonal_blocks,
    invert_small_blocks,
    multiply_block_diagonal,
    solve_block_ilu0,
    solve_block_ilu0_3x3,
)
from bores.types import Boolean, Integer, PreconditionerStr

logger = logging.getLogger(__name__)

ILU_QUALITY_WARNING_THRESHOLD = 1e3
"""
Relative error of an ILU factorization applied to a probe vector above which a warning
is logged. The error is `||A·M·v - v|| / ||v||`, which is close to zero for an accurate
factorization.
"""

ILU_QUALITY_ERROR_THRESHOLD = 1e6
"""
Relative error of an ILU factorization applied to a probe vector above which the
factorization is rejected as numerically meaningless.
"""

RESIDUAL_VERIFICATION_FACTOR = 10.0
"""
How much larger than the requested tolerance the true residual `||b - A·x||` of an
iterative solution may be before the solution is rejected. Iterative solvers decide
convergence from internal estimates, which can differ from the true residual, so every
solution reported as converged is checked against the true residual.
"""


def _invert_diagonal(diagonal: npt.NDArray) -> npt.NDArray:
    """
    Inverts a vector of diagonal entries, leaving unusable entries unscaled.

    An entry is unusable when it is not finite or when its magnitude is below the
    floating point precision of its dtype relative to the largest entry. Such entries
    are treated as one, so that they neither amplify the residual nor divide by zero.

    :param diagonal: The diagonal entries to invert.
    :return: The element-wise inverse, with unusable entries replaced by one.
    """
    diagonal = np.asarray(diagonal)
    magnitude = np.abs(diagonal)
    finite = np.isfinite(magnitude)
    largest = magnitude[finite].max() if finite.any() else 0.0
    threshold = np.finfo(diagonal.dtype).eps * largest
    unusable = ~finite | (magnitude <= threshold)
    return 1.0 / np.where(unusable, 1.0, diagonal)


def _flatten(vector: npt.NDArray) -> npt.NDArray:
    """Returns `vector` as one dimension, accepting the `(n, 1)` shape SciPy may pass."""
    return np.asarray(vector).reshape(-1)


def _get_matrix_shape(A_csr: csr_array | csr_matrix) -> tuple[int, int]:
    """Returns the two-dimensional shape of a CSR matrix, validating its rank."""
    shape = A_csr.shape
    if len(shape) != 2:
        raise ValidationError(f"Matrix must be two-dimensional, got shape {shape}.")
    return typing.cast("tuple[int, int]", shape)


def get_square_matrix_shape(A_csr: csr_array | csr_matrix) -> tuple[int, int]:
    """Returns a CSR matrix's shape, raising if it is not square."""
    shape = _get_matrix_shape(A_csr)
    if shape[0] != shape[1]:
        raise ValidationError(f"Matrix must be square, got shape {shape}.")
    return shape


def _check_matrix_is_square(A_csr: csr_array | csr_matrix) -> None:
    """Validates that a CSR matrix is square when its shape is not otherwise needed."""
    get_square_matrix_shape(A_csr)


def invert_diagonal_blocks(
    A_csr: csr_array | csr_matrix,
    *,
    block_size: int,
) -> npt.NDArray:
    """
    Inverts every dense diagonal block of a block-structured sparse matrix.

    The matrix is split into consecutive square blocks of `block_size` rows and
    columns along its diagonal. When the matrix dimension is not a multiple of
    `block_size`, the last block is smaller, and it is padded with an identity so all
    blocks can be inverted together. A block that cannot be inverted is replaced by
    the inverse of its diagonal, with unusable diagonal entries treated as one.

    :param A_csr: The coefficient matrix in CSR format.
    :param block_size: Number of rows and columns in each diagonal block.
    :return: Array of shape `(number_of_blocks, block_size, block_size)` holding the
        inverse of each diagonal block.
    :raises ValidationError: If the matrix is not square or `block_size` is below one.
    """
    if block_size < 1:
        raise ValidationError(f"`block_size` must be at least 1, got {block_size}.")

    shape = get_square_matrix_shape(A_csr)
    n = shape[0]

    number_of_blocks = -(-n // block_size)
    padded_size = number_of_blocks * block_size

    csr = A_csr.tocsr()
    blocks = np.zeros((number_of_blocks, block_size, block_size), dtype=np.float64)
    gather_diagonal_blocks(
        indptr=csr.indptr,
        indices=csr.indices,
        data=csr.data,
        block_size=block_size,
        blocks=blocks,
    )
    for padded_row in range(n, padded_size):
        blocks[padded_row // block_size, padded_row % block_size, padded_row % block_size] = 1.0

    inverses = np.empty_like(blocks)
    failed = np.zeros(number_of_blocks, dtype=np.bool_)
    invert_small_blocks(blocks=blocks, inverses=inverses, failed=failed)
    for failed_index in np.flatnonzero(failed):
        inverses[failed_index] = np.diag(_invert_diagonal(np.diag(blocks[failed_index])))
    return inverses.astype(A_csr.dtype, copy=False)


def _apply_block_inverses(
    inverses: npt.NDArray,
    vector: npt.NDArray,
) -> npt.NDArray:
    """Multiplies `vector` by the block diagonal matrix whose blocks are `inverses`."""
    flat = np.ascontiguousarray(_flatten(vector))
    result = np.empty(flat.shape[0], dtype=np.result_type(inverses.dtype, flat.dtype))
    multiply_block_diagonal(inverses=inverses, vector=flat, out=result)
    return result.reshape(np.shape(vector))


def make_amg_preconditioner(
    A_csr: csr_array | csr_matrix, cycle: str = "V", **kwargs: typing.Any
) -> LinearOperator:
    """
    Creates an Algebraic Multigrid (AMG) preconditioner using PyAMG.

    Smoothed aggregation AMG works best for matrices that resemble a diffusion
    operator, such as the pressure block of a reservoir Jacobian. It is a poor choice
    for a full multi-variable Jacobian.

    :param A_csr: The coefficient matrix in CSR format.
    :param cycle: Multigrid cycle type ('V', 'W', 'F'). V-cycle is standard,
        W-cycle offers better convergence for difficult problems but is more expensive.
    :param kwargs: Additional arguments for `pyamg.smoothed_aggregation_solver`.
    :return: A SciPy `LinearOperator` that represents the AMG preconditioner.
    """
    _check_matrix_is_square(A_csr)
    solver = pyamg.smoothed_aggregation_solver(as_pyamg_matrix(A_csr), **kwargs)
    return solver.aspreconditioner(cycle=cycle)


def as_pyamg_matrix(A: csr_array | csr_matrix) -> csr_matrix:
    """
    Gives a matrix PyAMG's compiled routines accept: CSR with 32-bit indices, which they require.
    A matrix built from a block matrix can have 64-bit indices, which PyAMG rejects.

    :param A: The coefficient matrix.
    :return: The matrix as `csr_matrix`, sharing its values when its indices are already 32-bit.
    """
    matrix = csr_matrix(A)
    if matrix.indices.dtype != np.int32 or matrix.indptr.dtype != np.int32:
        limit = np.iinfo(np.int32).max
        if matrix.nnz > limit or matrix.shape[0] > limit or matrix.shape[1] > limit:
            raise PreconditionerError("The matrix is too large for PyAMG's 32-bit indices.")
        matrix = csr_matrix(
            (matrix.data, matrix.indices.astype(np.int32), matrix.indptr.astype(np.int32)),
            shape=matrix.shape,
        )
    return matrix


def _block_jacobi_operator(
    inverses: npt.NDArray,
    shape: tuple[int, int],
) -> LinearOperator:
    """Wraps precomputed diagonal block inverses as a Block Jacobi `LinearOperator`."""

    def matvec(x: npt.NDArray) -> npt.NDArray:
        return _apply_block_inverses(inverses, x)

    return LinearOperator(shape=shape, matvec=matvec, dtype=inverses.dtype)  # type: ignore[arg-type]


def make_block_jacobi_preconditioner(
    A_csr: csr_array | csr_matrix,
    block_size: int = 3,
) -> LinearOperator:
    """
    Creates a Block Jacobi preconditioner for block-structured systems.

    For black-oil reservoir simulation with 3 variables per cell (pressure, So, Sg),
    this preconditioner is more effective than diagonal for coupled systems. When the
    matrix dimension is not a multiple of `block_size`, the last block is smaller.
    A block that cannot be inverted is replaced by the inverse of its diagonal.

    :param A_csr: The coefficient matrix in CSR format.
    :param block_size: Size of each block (e.g., 3 for black-oil: pressure, So, Sg).
    :return: A SciPy `LinearOperator` that represents the Block Jacobi preconditioner.
    :raises ValidationError: If the matrix is not square or `block_size` is below one.
    """
    inverses = invert_diagonal_blocks(A_csr, block_size=block_size)
    return _block_jacobi_operator(inverses, _get_matrix_shape(A_csr))


def make_ilu_preconditioner(A_csr: csr_array | csr_matrix, **kwargs: typing.Any) -> LinearOperator:
    """
    Creates an Incomplete LU (ILU) preconditioner using `spilu`.

    The quality of the factorization is checked by applying it to a fixed probe vector
    `v` and measuring `||A·M·v - v|| / ||v||`. An error above
    `ILU_QUALITY_WARNING_THRESHOLD` is logged as a warning. A factorization that
    produces non-finite values, or an error above `ILU_QUALITY_ERROR_THRESHOLD`, is
    rejected, since it would only feed meaningless corrections to the iterative solver.
    Incomplete factorizations of strongly coupled, non-symmetric reservoir Jacobians
    can be unreliable, so a block Jacobi preconditioner is the safer alternative when
    this check fails.

    :param A_csr: The coefficient matrix in CSR format.
    :param kwargs: Additional arguments for `scipy.sparse.linalg.spilu`. `drop_tol`
        defaults to 1e-4 (smaller values keep more entries and are more accurate) and
        `fill_factor` defaults to 10 (the memory allowed relative to the matrix).
    :return: A SciPy `LinearOperator` that applies the incomplete factorization.
    :raises ValidationError: If the matrix is not square.
    :raises PreconditionerError: If the factorization is numerically unusable.
    """
    shape = get_square_matrix_shape(A_csr)
    A_csc = A_csr.tocsc()
    kwargs.setdefault("drop_tol", 1e-4)
    kwargs.setdefault("fill_factor", 10)
    try:
        ilu_factor = spilu(A_csc, **kwargs)
    except RuntimeError as exc:
        raise PreconditionerError(f"ILU factorization failed: {exc}") from exc

    def matvec(x: npt.NDArray) -> npt.NDArray:
        return ilu_factor.solve(_flatten(x)).reshape(np.shape(x))

    operator = LinearOperator(shape=shape, matvec=matvec, dtype=A_csc.dtype)  # type: ignore[arg-type]

    probe = np.random.default_rng(0).standard_normal(shape[0]).astype(A_csc.dtype)
    probe_norm = np.linalg.norm(probe)
    with np.errstate(all="ignore"):
        correction = operator.matvec(probe)
        error = np.linalg.norm(A_csc @ correction - probe) / probe_norm
    if not np.isfinite(error) or error > ILU_QUALITY_ERROR_THRESHOLD:
        raise PreconditionerError(
            f"ILU factorization is numerically unusable (probe error {error:.3e}). "
            f"Use a smaller `drop_tol`, a larger `fill_factor`, or a different preconditioner."
        )
    if error > ILU_QUALITY_WARNING_THRESHOLD:
        logger.warning(
            f"ILU factorization is a poor approximation of the inverse (probe error {error:.3e})."
        )
    return operator


def make_block_ilu_preconditioner(
    A_csr: csr_array | csr_matrix,
    block_size: int = 3,
    blocked: bsr_array | bsr_matrix | None = None,
    **kwargs: typing.Any,
) -> LinearOperator:
    """
    Creates a block ILU(0) preconditioner: an incomplete LU of the matrix seen as blocks of
    `block_size`, keeping the block sparsity pattern and no fill.

    It works on the 3x3 (or `block_size`) blocks of a black-oil Jacobian whole, so it needs no
    pivoting between a cell's equations and runs as a compiled kernel with no Python in the
    sweeps. Every diagonal block must be present.

    :param A_csr: The coefficient matrix in CSR format, in cell-major order.
    :param block_size: Unknowns per cell.
    :param blocked: The same matrix as blocks of `block_size`, when the caller has it, so that
        it is not rebuilt from `A_csr`. It is copied, not changed.
    :param kwargs: Ignored, so that it can be given the settings of other preconditioners.
    :return: A SciPy `LinearOperator` that applies the factorization.
    :raises ValidationError: If the matrix is not square or its size is not a multiple of
        `block_size`.
    :raises PreconditionerError: If the factorization is not finite.
    """
    shape = get_square_matrix_shape(A_csr)
    if block_size < 1 or shape[0] % block_size != 0:
        raise ValidationError(
            f"Matrix size {shape[0]} is not a positive multiple of `block_size` ({block_size})."
        )

    if blocked is None or blocked.blocksize != (block_size, block_size):
        blocked = csr_matrix(A_csr).tobsr(blocksize=(block_size, block_size))
    else:
        blocked = blocked.copy()

    blocked.sort_indices()
    indptr = blocked.indptr.astype(np.int64)
    indices = blocked.indices.astype(np.int64)
    data = np.ascontiguousarray(blocked.data, dtype=np.float64)
    inverses = np.zeros((shape[0] // block_size, block_size, block_size), dtype=np.float64)
    factorize, solve = (
        (factorize_block_ilu0_3x3, solve_block_ilu0_3x3)
        if block_size == 3
        else (factorize_block_ilu0, solve_block_ilu0)
    )
    factorize(indptr, indices, data, inverses)
    if not (np.all(np.isfinite(data)) and np.all(np.isfinite(inverses))):
        raise PreconditionerError("The block ILU(0) factorization is not finite.")

    def matvec(x: npt.NDArray) -> npt.NDArray:
        flat = np.ascontiguousarray(_flatten(x), dtype=np.float64)
        out = np.empty_like(flat)
        solve(indptr, indices, data, inverses, flat, out)
        return out.reshape(np.shape(x))

    return LinearOperator(shape=shape, matvec=matvec, dtype=np.float64)  # type: ignore[arg-type]


VariableOrdering = typing.Literal["cell_major", "variable_major"]
"""
How the entries of a multi-variable system are laid out. With "cell_major", the entries
of one cell are stored together, so entry `i` of cell `c` is at `c * n_variables_per_cell + i`.
With "variable_major", all entries of one variable are stored together, so entry `i`
of cell `c` is at `i * number_of_cells + c`.
"""


def _cell_major_permutation(
    *,
    number_of_cells: int,
    n_variables_per_cell: int,
    ordering: str,
) -> npt.NDArray | None:
    """
    Returns the permutation that lists a system's entries in cell major order.

    :return: `permutation` such that `permutation[k]` is the position, in the given
        ordering, of the entry stored at position `k` in cell major order, or None
        if the ordering already is cell major.
    :raises ValidationError: If the ordering is unknown.
    """
    if ordering == "cell_major":
        return None
    if ordering == "variable_major":
        return (
            np
            .arange(number_of_cells * n_variables_per_cell, dtype=np.int64)
            .reshape(n_variables_per_cell, number_of_cells)
            .T.reshape(-1)
        )
    raise ValidationError(f"Unknown ordering: {ordering!r}. Use 'cell_major' or 'variable_major'.")


CPR_AMG_KWARGS = {
    "max_coarse": 500,
    "presmoother": ("gauss_seidel", {"sweep": "symmetric", "iterations": 1}),
    "postsmoother": ("gauss_seidel", {"sweep": "symmetric", "iterations": 1}),
}
"""Default AMG parameters for CPR preconditioner."""
CPR_ILU_KWARGS = {
    "drop_tol": 1e-4,
    "fill_factor": 10,
}
"""Default ILU parameters for CPR preconditioner."""


def make_cpr_preconditioner(
    A_csr: csr_array | csr_matrix,
    *,
    n_variables_per_cell: int = 3,
    pressure_variable_index: int = 0,
    ordering: VariableOrdering = "cell_major",
    equation_ordering: VariableOrdering | None = None,
    decouple_pressure: Boolean = True,
    smoother: typing.Literal["block_jacobi", "ilu", "block_ilu"] = "block_jacobi",
    amg_kwargs: dict[str, typing.Any] | None = None,
    ilu_kwargs: dict[str, typing.Any] | None = None,
) -> LinearOperator:
    """
    Creates a Constrained Pressure Residual (CPR) preconditioner for a fully-implicit
    multiphase reservoir Jacobian.

    CPR is a two-stage preconditioner:

        Stage 1 (global): AMG solve of the pressure equation.
        Stage 2 (local): a smoother on the full system that removes the error the
        pressure solve leaves behind.

    This preconditioner significantly improves convergence for 3D multiphase
    reservoir simulations where the Jacobian is strongly coupled but the pressure
    equation dominates the long-range behavior.

    The unknowns and equations may be laid out cell by cell or variable by variable, see
    `ordering` and `equation_ordering`. The equations of a cell must be listed in the same
    variable order as its unknowns, so that each cell's diagonal block is square and
    invertible.

    :param A_csr: The full Jacobian matrix in CSR format.
    :param n_variables_per_cell: Number of unknowns per grid cell
        (e.g., pressure, saturation_o, saturation_g).
    :param pressure_variable_index: Index of the pressure unknown inside each cell's
        variable block. Example: if block = [pressure, So, Sg], then index = 0.
    :param ordering: Layout of the unknowns. "cell_major" stores the unknowns of each cell
        together, as in [p0, So0, Sg0, p1, So1, Sg1, ...]. "variable_major" stores each
        variable for all cells together, as in [p0, p1, ..., So0, So1, ..., Sg0, Sg1, ...].
    :param equation_ordering: Layout of the equations, with the same meaning as `ordering`.
        Defaults to the same layout as the unknowns.
    :param decouple_pressure: Whether to form the pressure equation by combining each
        cell's equations so that the dependence on saturations in the cell's own
        block is eliminated (quasi-IMPES). When False, the pressure rows and columns
        of the Jacobian are used directly, which is simpler but is a weaker pressure
        equation.
    :param smoother: The second stage smoother. "block_jacobi" inverts each cell's
        diagonal block and is robust and cheap. "ilu" uses an incomplete LU
        factorization of the full Jacobian, which is more expensive and can be
        unreliable for strongly coupled Jacobians.
    :param amg_kwargs: Keyword arguments for `pyamg.smoothed_aggregation_solver`.
        Defaults to `CPR_AMG_KWARGS`.
    :param ilu_kwargs: Keyword arguments for `scipy.sparse.linalg.spilu`, used only when
        `smoother` is "ilu". Defaults to `CPR_ILU_KWARGS`.
    :return: A SciPy `LinearOperator` implementing the CPR preconditioner M such that
        x = M @ r approximately solves J^{-1} r.
    :raises ValidationError: If the matrix is not square, its size is not a multiple of
        `n_variables_per_cell`, `pressure_variable_index` is out of range, or an ordering
        is unknown.
    :raises PreconditionerError: If AMG or smoother construction fails.
    """
    A_csr = A_csr.tocsr()
    matrix_shape = get_square_matrix_shape(A_csr)
    number_of_equations = matrix_shape[0]
    if n_variables_per_cell < 1:
        raise ValidationError(
            f"`n_variables_per_cell` must be at least 1, got {n_variables_per_cell}."
        )
    if not 0 <= pressure_variable_index < n_variables_per_cell:
        raise ValidationError(
            f"`pressure_variable_index` must be in [0, {n_variables_per_cell}), "
            f"got {pressure_variable_index}."
        )
    if number_of_equations == 0 or number_of_equations % n_variables_per_cell != 0:
        raise ValidationError(
            f"Matrix size {number_of_equations} is not a positive multiple of "
            f"`n_variables_per_cell` ({n_variables_per_cell})."
        )

    if smoother not in ("block_jacobi", "ilu", "block_ilu"):
        raise ValidationError(
            f"Unknown CPR smoother: {smoother!r}. Use 'block_jacobi', 'ilu' or 'block_ilu'."
        )

    amg_kwargs = dict(CPR_AMG_KWARGS) if amg_kwargs is None else amg_kwargs
    ilu_kwargs = dict(CPR_ILU_KWARGS) if ilu_kwargs is None else ilu_kwargs
    number_of_cells = number_of_equations // n_variables_per_cell
    unknown_permutation = _cell_major_permutation(
        number_of_cells=number_of_cells,
        n_variables_per_cell=n_variables_per_cell,
        ordering=ordering,
    )
    equation_permutation = _cell_major_permutation(
        number_of_cells=number_of_cells,
        n_variables_per_cell=n_variables_per_cell,
        ordering=ordering if equation_ordering is None else equation_ordering,
    )
    if unknown_permutation is not None or equation_permutation is not None:
        # All work below is done on the system in cell major order.
        if equation_permutation is not None:
            A_csr = A_csr[equation_permutation, :]  # type: ignore
        if unknown_permutation is not None:
            A_csr = csr_matrix(A_csr)[:, unknown_permutation]
        A_csr = A_csr.tocsr()

    pressure_dof_indices = np.arange(
        pressure_variable_index,
        number_of_equations,
        n_variables_per_cell,
        dtype=np.int64,
    )

    block_inverses = None
    if decouple_pressure or smoother == "block_jacobi":
        block_inverses = invert_diagonal_blocks(A_csr, block_size=n_variables_per_cell)

    # Restriction: maps a full residual to the pressure equation residual.
    restriction = None
    if decouple_pressure:
        assert block_inverses is not None
        weights = block_inverses[:, pressure_variable_index, :]
        restriction = csr_matrix(
            (
                weights.reshape(-1),
                (
                    np.repeat(np.arange(number_of_cells), n_variables_per_cell),
                    np.arange(number_of_equations),
                ),
            ),
            shape=(number_of_cells, number_of_equations),
        )
        pressure_matrix = (restriction @ A_csr)[:, pressure_dof_indices].tocsr()
    else:
        pressure_matrix = csr_matrix(A_csr)[pressure_dof_indices, :][
            :, pressure_dof_indices
        ].tocsr()

    try:
        M_amg = make_amg_preconditioner(pressure_matrix, **amg_kwargs)  # type: ignore
    except Exception as exc:
        raise PreconditionerError(f"AMG construction for pressure block failed: {exc}") from exc

    if smoother == "block_jacobi":
        assert block_inverses is not None
        M_smoother = _block_jacobi_operator(block_inverses, matrix_shape)
    elif smoother == "block_ilu":
        M_smoother = make_block_ilu_preconditioner(A_csr, block_size=n_variables_per_cell)
    else:
        try:
            M_smoother = make_ilu_preconditioner(A_csr, **ilu_kwargs)
        except PreconditionerError:
            raise
        except Exception as exc:
            raise PreconditionerError(f"ILU factorization failed for CPR: {exc}") from exc

    def matvec(residual: npt.NDArray) -> npt.NDArray:
        """Returns CPR preconditioner application: x = M^{-1} r"""
        flat = _flatten(residual)
        if equation_permutation is not None:
            flat = flat[equation_permutation]
        if restriction is not None:
            pressure_residual = restriction @ flat
        else:
            pressure_residual = flat[pressure_dof_indices]

        pressure_correction = M_amg.matvec(pressure_residual)
        correction = np.zeros(number_of_equations, dtype=pressure_correction.dtype)
        correction[pressure_dof_indices] = pressure_correction

        remaining = flat - A_csr @ correction
        result = correction + M_smoother.matvec(remaining)
        if unknown_permutation is not None:
            reordered = np.empty_like(result)
            reordered[unknown_permutation] = result
            result = reordered
        return result.reshape(np.shape(residual))

    return LinearOperator(  # type: ignore[arg-type]
        shape=matrix_shape, matvec=matvec, dtype=A_csr.dtype
    )


def build_preconditioner(
    *,
    name: PreconditionerStr | LinearOperator | None,
    matrix: csr_array | csr_matrix,
    block_size: Integer = 1,
    blocked: bsr_array | bsr_matrix | None = None,
) -> LinearOperator | None:
    """
    Builds the preconditioner a setting names.

    :param name: `"block_ilu"`, `"block_jacobi"`, `"cpr"`, `"amg"` or `"ilu"`; a ready
        `LinearOperator`, which is returned as it is; or `None` for none.
    :param matrix: The coefficient matrix in CSR format.
    :param block_size: The unknowns per cell, for the block and CPR preconditioners.
    :param blocked: The matrix in block form if already in hand, for `"block_ilu"`.
    :returns: The preconditioner, `None` for none.
    :raises ValidationError: If the name is unknown.
    """
    if name is None or isinstance(name, LinearOperator):
        return name
    if name == "block_ilu":
        return make_block_ilu_preconditioner(matrix, block_size=int(block_size), blocked=blocked)
    if name == "block_jacobi":
        return make_block_jacobi_preconditioner(matrix, block_size=int(block_size))
    if name == "cpr":
        return make_cpr_preconditioner(matrix, n_variables_per_cell=int(block_size))
    if name == "amg":
        return make_amg_preconditioner(matrix)
    if name == "ilu":
        return make_ilu_preconditioner(matrix)
    raise ValidationError(
        f"Unknown preconditioner: {name!r}. The preconditioners are "
        "['block_ilu', 'block_jacobi', 'cpr', 'amg', 'ilu']."
    )
