"""
The reservoir solver kernel.

Fully implicit Newton on a cell-centred finite-volume discretisation of the face-based `Grid`.
Everything that does not change during a run (the connection list, the sparsity pattern of the
Jacobian and the index maps into it) is built once in `bores.solvers.assembly.topology`, so the Newton loop
only overwrites preallocated arrays.
"""
