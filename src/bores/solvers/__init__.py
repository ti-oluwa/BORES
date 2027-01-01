"""
The reservoir solver: fully implicit Newton on a finite-volume grid.

You don't call this to run a case (`case.run()` does). View the code here to tune or study the solve: the
Newton settings, the linear solvers and preconditioners, and the assembly of the equations.

Everything that does not change during a run (the connection list, the sparsity pattern of the
Jacobian and the index maps into it) is built once in `bores.solvers.assembly.topology`, so the
Newton loop only overwrites preallocated arrays.

```python
import bores

options = bores.NewtonOptions(linear_tolerance=1e-4, linear_solver="bicgstab")
print(options.linear_solver)
```
"""
