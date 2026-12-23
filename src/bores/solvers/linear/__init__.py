"""The linear system of a Newton iteration and the registry of solvers and preconditioners."""

from bores.solvers.linear.system import (
    LinearSolveMemory,
    LinearSolveResult,
    build_coupling_matrix,
    build_jacobian_matrix,
    build_system_matrices,
    compute_forcing_term,
    solve_linear_system,
)

__all__ = [
    "LinearSolveMemory",
    "LinearSolveResult",
    "build_coupling_matrix",
    "build_jacobian_matrix",
    "build_system_matrices",
    "compute_forcing_term",
    "solve_linear_system",
]
