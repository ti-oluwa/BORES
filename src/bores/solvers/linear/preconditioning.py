"""
The preconditioners of the compiled solves: how each is set up from the blocks of a matrix and how it
is applied to a vector.

A preconditioner is one of `KINDS`. The arrays it holds are in `PreconditionerData`, made in the
`LinearWorkspace` once and refilled on every setup, so a setup allocates nothing once the pattern is
settled. The kernels read the data and its integer kind, so one compiled solver serves every
preconditioner.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear import status
from bores.solvers.linear.border import Border, correct_preconditioned
from bores.solvers.linear.dense import (
    invert_diagonals,
    multiply_by_inverse_diagonals,
)
from bores.solvers.linear.ilu import apply_ilu0, build_single_domain, factorize_ilu0
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Integer

__all__ = [
    "KINDS",
    "KIND_BLOCK_ILU0",
    "KIND_BLOCK_JACOBI",
    "PreconditionerData",
    "SetupResult",
    "apply_preconditioner",
    "apply_preconditioner_to",
    "setup_preconditioner",
]

KIND_BLOCK_JACOBI = 0
"""The kind of the block Jacobi preconditioner."""

KIND_BLOCK_ILU0 = 1
"""The kind of the block ILU(0) preconditioner."""

KINDS: typing.Mapping[str, int] = {
    "block_jacobi": KIND_BLOCK_JACOBI,
    "block_ilu0": KIND_BLOCK_ILU0,
}
"""The integer kind of each preconditioner name."""


class PreconditionerData(typing.NamedTuple):
    """The arrays of a preconditioner as the kernels read them. Those a kind does not use are
    empty or left as they were."""

    kind: Integer
    """The kind, one of `KINDS`."""

    inverses: npt.NDArray[np.float64]
    """Shape `(n_rows, b, b)`. The inverted diagonal blocks."""

    factors: npt.NDArray[np.float64]
    """Shape `(n_blocks, b, b)`. The ILU(0) factors."""

    ilu_inverses: npt.NDArray[np.float64]
    """Shape `(n_rows, b, b)`. The inverted diagonal blocks of the ILU(0)'s `U`."""

    domains: npt.NDArray[np.int32]
    """The row where each ILU(0) domain starts, then the row count."""

    markers: npt.NDArray[np.int32]
    """Shape `(n_rows,)`. Work space of the ILU(0) factorization."""

    scratch: npt.NDArray[np.float64]
    """Shape `(n_domains, b)`. Work space of the ILU(0) factorization and sweeps."""


class SetupResult(typing.NamedTuple):
    """How the setup of a preconditioner ended."""

    data: PreconditionerData
    """The arrays to apply."""

    code: Integer
    """`CONVERGED` for a setup that went through, or a failure code of `status`."""

    row: Integer
    """The first block row at fault, `-1` for none."""

    notices: Integer
    """The notice bits of `status` the setup set."""


def get_first_failure(failures: npt.NDArray) -> Integer:
    """
    The lowest row that failed in any range or domain.

    :param failures: The first failing row of each, `-1` for none.
    :returns: The row, `-1` if none failed.
    """
    failed = failures[failures >= 0]
    return int(failed.min()) if failed.shape[0] else -1


def setup_preconditioner(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    name: str,
    domains: npt.NDArray | None = None,
) -> SetupResult:
    """
    Sets up a preconditioner for the blocks of a matrix.

    A diagonal block that cannot be inverted is replaced by the identity in the preconditioner and
    reported in the notices: the setup does not fail for it.

    :param workspace: The workspace of the matrix's pattern, which holds the arrays.
    :param matrix: The matrix.
    :param name: The preconditioner, a key of `KINDS`.
    :param domains: Where the ILU(0) domains start, one domain for none.
    :returns: The data to apply, and how the setup ended.
    """
    n_rows = workspace.n_rows
    size = workspace.size
    kind = KINDS[name]
    shape = (n_rows, size, size)
    inverses = workspace.get_array(name="diagonal_inverses", shape=shape)
    empty_blocks = workspace.get_array(name="empty_blocks", shape=(0, size, size))
    notices = 0
    code = status.CONVERGED
    row = -1

    if domains is None:
        domains = build_single_domain(n_rows=n_rows)
    domain_count = int(domains.shape[0]) - 1
    data = PreconditionerData(
        kind=kind,
        inverses=inverses,
        factors=empty_blocks,
        ilu_inverses=empty_blocks,
        domains=domains,
        markers=workspace.get_array(name="empty_markers", shape=(0,), dtype=np.int32),
        scratch=workspace.get_array(name="ilu_scratch", shape=(domain_count, size)),
    )

    if kind == KIND_BLOCK_JACOBI:
        invert_diagonals(
            block=workspace.block,
            values=matrix.values,
            diagonal_slots=matrix.diagonal_slots,
            inverses=inverses,
            ranges=matrix.ranges,
            failures=workspace.failures,
        )
        row = get_first_failure(workspace.failures)
    elif kind == KIND_BLOCK_ILU0:
        failures = workspace.get_array(name="ilu_failures", shape=(domain_count,), dtype=np.int32)
        data = data._replace(
            factors=workspace.get_array(name="ilu_factors", shape=matrix.values.shape),
            ilu_inverses=workspace.get_array(name="ilu_inverses", shape=shape),
            markers=workspace.get_array(name="ilu_markers", shape=(n_rows,), dtype=np.int32),
        )
        factorize_ilu0(
            block=workspace.block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            values=matrix.values,
            diagonal_slots=matrix.diagonal_slots,
            factors=data.factors,
            inverses=data.ilu_inverses,
            markers=data.markers,
            scratch=data.scratch,
            domains=domains,
            failures=failures,
        )
        row = get_first_failure(failures)

    if row >= 0:
        notices |= status.NOTICE_SINGULAR_BLOCK_REPLACED
    return SetupResult(data=data, code=code, row=row, notices=notices)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_preconditioner(
    block: tuple,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes `M^-1 rhs` into `out`, with the Woodbury correction of the low-rank term.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    """
    if data.kind == KIND_BLOCK_JACOBI:
        multiply_by_inverse_diagonals(
            block=block, inverses=data.inverses, rhs=rhs, out=out, ranges=matrix.ranges
        )
    else:
        apply_ilu0(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            factors=data.factors,
            inverses=data.ilu_inverses,
            rhs=rhs,
            out=out,
            scratch=data.scratch,
            domains=data.domains,
        )
    correct_preconditioned(border=border, out=out)


def apply_preconditioner_to(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
) -> None:
    """
    Applies a preconditioner from Python.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The vector.
    :param out: The result, written.
    """
    apply_preconditioner(
        block=workspace.block, matrix=matrix, data=data, border=border, rhs=rhs, out=out
    )
