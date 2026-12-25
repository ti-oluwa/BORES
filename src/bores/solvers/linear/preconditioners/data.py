"""
The arrays of a preconditioner as the kernels read them, and the integer kind of each preconditioner.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.solvers.linear.preconditioners.amg import AmgData
from bores.types import Integer

__all__ = [
    "KINDS",
    "KIND_AMG",
    "KIND_BLOCK_ILU0",
    "KIND_BLOCK_JACOBI",
    "KIND_CPR",
    "PreconditionerData",
    "SetupResult",
]

KIND_BLOCK_JACOBI = 0
"""The kind of the block Jacobi preconditioner."""

KIND_BLOCK_ILU0 = 1
"""The kind of the block ILU(0) preconditioner."""

KIND_CPR = 2
"""The kind of the constrained pressure residual preconditioner."""

KIND_AMG = 3
"""The kind of the multigrid preconditioner of the coupled system."""

KINDS: typing.Mapping[str, int] = {
    "block_jacobi": KIND_BLOCK_JACOBI,
    "block_ilu0": KIND_BLOCK_ILU0,
    "cpr": KIND_CPR,
    "amg": KIND_AMG,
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

    weights: npt.NDArray[np.float64]
    """Shape `(n_rows, b)`. The combination of a cell's equations that makes its pressure
    equation, for CPR."""

    work: npt.NDArray[np.float64]
    """Shape `(n_unknowns,)`. Work vector of CPR."""

    amg: AmgData
    """The multigrid hierarchy of CPR and of the multigrid preconditioner."""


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
