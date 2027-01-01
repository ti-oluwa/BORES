"""
The arrays of a preconditioner as the kernels read them, and the integer kind of each preconditioner.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.solvers.linear.preconditioners.amg import (
    DEFAULT_PARAMETERS as DEFAULT_AMG_PARAMETERS,
)
from bores.solvers.linear.preconditioners.amg import AmgData, AmgParameters
from bores.solvers.linear.preconditioners.schedule import SweepSchedule
from bores.solvers.linear.preconditioners.sparse_lu import SparseFactors
from bores.types import Boolean, Integer, Number

__all__ = [
    "AMG_KIND",
    "BLOCK_ILU0_KIND",
    "BLOCK_JACOBI_KIND",
    "CPR_KIND",
    "DEFAULT_PARAMETERS",
    "KINDS",
    "SECOND_STAGES",
    "PreconditionerData",
    "PreconditionerParameters",
    "SetupResult",
    "get_preconditioner_parameters",
]

BLOCK_JACOBI_KIND = 0
"""The kind of the block Jacobi preconditioner."""

BLOCK_ILU0_KIND = 1
"""The kind of the block ILU(0) preconditioner."""

CPR_KIND = 2
"""The kind of the constrained pressure residual preconditioner."""

AMG_KIND = 3
"""The kind of the multigrid preconditioner of the coupled system."""

KINDS: typing.Mapping[str, int] = {
    "block_jacobi": BLOCK_JACOBI_KIND,
    "block_ilu0": BLOCK_ILU0_KIND,
    "cpr": CPR_KIND,
    "amg": AMG_KIND,
}
"""The integer kind of each preconditioner name."""


NO_SECOND_STAGE = 0
"""The second stage of CPR that does nothing: the pressure correction alone."""

ILU0_SECOND_STAGE = 1
"""The second stage of CPR that is a block ILU(0) sweep."""

JACOBI_SECOND_STAGE = 2
"""The second stage of CPR that is the block diagonal."""

DILU_SECOND_STAGE = 3
"""The second stage of CPR that is a block DILU sweep."""

SECOND_STAGES: typing.Mapping[str, int] = {
    "none": NO_SECOND_STAGE,
    "block_ilu0": ILU0_SECOND_STAGE,
    "block_jacobi": JACOBI_SECOND_STAGE,
    "block_dilu": DILU_SECOND_STAGE,
}
"""The integer code of each second stage of CPR."""

DEFAULT_DAMPING = 1.0
"""The factor the block Jacobi and block ILU(0) preconditioners multiply their result by."""

DEFAULT_DIRECT_PRESSURE_OPERATIONS = 3_000_000
"""The operations of a factorization of the pressure matrix up to which CPR factorizes it instead
of making a multigrid cycle."""

DIRECT_PRESSURE_MAXIMUM_ROWS = 20_000
"""The rows above which a pressure matrix is not even ordered for a factorization."""

PARALLEL_SWEEP_MINIMUM_ROWS = 8_000
"""The rows from which the ILU(0) factorization and sweeps of one domain run on several threads,
with the same result. Below it the threads cost more in waiting than they save."""

SMALL_CHUNK_ROWS = 24
"""The rows a thread takes at a time in those sweeps, below `LARGE_CHUNK_MINIMUM_ROWS`."""

LARGE_CHUNK_ROWS = 48
"""The rows a thread takes at a time from `LARGE_CHUNK_MINIMUM_ROWS` on."""

LARGE_CHUNK_MINIMUM_ROWS = 20_000

MAXIMUM_SWEEP_THREADS = 4
"""The most threads those sweeps run on. They are held back by the rate memory is read, not by the
processors, and more waiting threads only slow them."""

DEFAULT_PRESSURE_INDEX = 0
"""The position of the pressure among a cell's unknowns."""


class PreconditionerParameters(typing.NamedTuple):
    """The tunables of a preconditioner, as the kernels read them."""

    damping: float
    """The factor the result of the block Jacobi and block ILU(0) preconditioners is multiplied
    by, `1.0` for none."""

    second_stage: int
    """The second stage of CPR, a value of `SECOND_STAGES`."""

    pressure_index: int
    """The position of the pressure among a cell's unknowns, for CPR."""

    pre_sweep: int
    """1 if CPR also sweeps the second stage before the pressure solve, 0 if not."""

    amg: AmgParameters
    """The tunables of the multigrid hierarchy of CPR and of the multigrid preconditioner."""

    direct_pressure_operations: int
    """The operations of a factorization up to which CPR solves the pressure equations exactly,
    `0` to always make a multigrid cycle."""

    parallel_sweep_rows: int
    """The rows from which the ILU(0) runs on several threads, `0` for never."""


def get_preconditioner_parameters(
    *,
    damping: Number = DEFAULT_DAMPING,
    second_stage: str = "block_ilu0",
    pre_sweep: Boolean = False,
    pressure_index: Integer = DEFAULT_PRESSURE_INDEX,
    amg: AmgParameters = DEFAULT_AMG_PARAMETERS,
    direct_pressure_operations: Integer = DEFAULT_DIRECT_PRESSURE_OPERATIONS,
    parallel_sweep_rows: Integer = PARALLEL_SWEEP_MINIMUM_ROWS,
) -> PreconditionerParameters:
    """
    Makes the parameters of a preconditioner, each of the type the kernels are compiled for.

    :param damping: See `PreconditionerParameters.damping`.
    :param second_stage: A key of `SECOND_STAGES`.
    :param pre_sweep: See `PreconditionerParameters.pre_sweep`.
    :param pressure_index: See `PreconditionerParameters.pressure_index`.
    :param amg: The multigrid parameters.
    :param direct_pressure_operations: See `PreconditionerParameters.direct_pressure_operations`.
    :param parallel_sweep_rows: See `PreconditionerParameters.parallel_sweep_rows`.
    :returns: The parameters.
    :raises ValidationError: If the second stage is not a key of `SECOND_STAGES`.
    """
    if second_stage not in SECOND_STAGES:
        raise ValidationError(
            f"The second stage {second_stage!r} is unknown: the stages are {list(SECOND_STAGES)}."
        )
    return PreconditionerParameters(
        damping=float(damping),
        second_stage=int(SECOND_STAGES[second_stage]),
        pressure_index=int(pressure_index),
        pre_sweep=int(pre_sweep),
        amg=amg,
        direct_pressure_operations=int(direct_pressure_operations),
        parallel_sweep_rows=int(parallel_sweep_rows),
    )


DEFAULT_PARAMETERS = get_preconditioner_parameters()
"""The parameters of a preconditioner made with the defaults."""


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
    """Shape `(n_rows, b, b)`. The inverted diagonal blocks of the ILU(0)'s `U`, or the diagonal
    blocks of DILU."""

    domains: npt.NDArray[np.int32]
    """The row where each ILU(0) or DILU domain starts, then the row count."""

    markers: npt.NDArray[np.int32]
    """Shape `(n_rows,)`. Work space of the ILU(0) factorization."""

    scratch: npt.NDArray[np.float64]
    """Shape `(n_domains, b)`. Work space of the ILU(0) factorization and sweeps."""

    weights: npt.NDArray[np.float64]
    """Shape `(n_rows, b)`. The combination of a cell's equations that makes its pressure
    equation, for CPR."""

    work: npt.NDArray[np.float64]
    """Shape `(3, n_unknowns)`. Work vectors of CPR."""

    pressure_column: npt.NDArray[np.float64]
    """Shape `(n_blocks, b)`. The pressure column of each block, for CPR."""

    amg: AmgData
    """The multigrid hierarchy of CPR and of the multigrid preconditioner."""

    pressure_factors: SparseFactors
    """The factors of CPR's pressure matrix where it is solved exactly, empty where the multigrid
    solves it."""

    schedule: SweepSchedule
    """The chunks the ILU(0) sweeps run on several threads by, empty where they run on one."""

    parameters: PreconditionerParameters
    """The tunables."""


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
