# Making the linear solvers and the critical paths faster

The goal is a solver path that is very fast, with no memory allocated where the work repeats
(the Newton loop, assembly, the linear solve). Measure first, then attack the largest term. The
queue of keyword and output work in `open-work.md` is secondary: do not start it from here.

## Where the code is

- `src/bores/solvers/linear/`: `system.py` (`solve_linear_system`), `scaling.py`, `dense.py`
  (size tagged kernels), `workspace.py` (`LinearWorkspace`, `MatrixData`), `border.py` (the
  aquifer Woodbury term), `krylov/{bicgstab,gmres,matvec,dispatch}.py`,
  `preconditioners/{jacobi,ilu,amg,cpr,dispatch,data}.py` and `direct.py`.
- Assembly is in `solvers/assembly/` and the Newton loop in `solvers/newton/`. The map of the
  package is `.agents/codemap/solvers.md` (line 69 describes the linear package).
- The default chain is `block_ilu0` with BiCGSTAB. CPR needs a third of the iterations but was
  not faster on SPE9 or on the 30 thousand cell model.
- `scripts/benchmarks/linear_solve.py` and `scripts/benchmarks/step_cost.py` measure runs.

## What is known and what is not

- The share of a step spent in Python has never been profiled. The earlier performance audit was
  static reading plus micro timings.
- On the Egg model BORES is 3 to 4 times slower than the reference (82 to 117 s against 27.75 s).
  Profile it when the machine is quiet.
- SPE9_CP takes 107 steps and 301 Newton iterations where the reference takes 93 and 242.

## How to start

1. Profile the Python share of SPE1 and SPE9_CP (`cProfile` or `pyinstrument`).
2. Check allocations around one Newton iteration with `tracemalloc`, and check that workspace
   arrays keep their identity (`id`, `np.shares_memory`).
3. Split the time of an iteration into assembly, linear setup, Krylov and the well passes.
4. Attack the largest term. Look for temporaries in assembly kernels, `np.zeros` and `np.empty`
   in loops, copies of the Jacobian values, preconditioner setup on every iteration (reuse the
   pattern and refresh only the values), Krylov work vectors, and parallel regions launched for
   small systems (`MINIMUM_PARALLEL_ROWS` is 20000).

## Rules

- Batch every `@njit` edit into one recompile (it costs minutes), and after a kernel edit touch
  only the files whose jitted functions call it. Never clear the numba caches unless a kernel
  edit shows stale results.
- Run few tests, never the full suite, and run the hash gates once per batch of edits.
- A change that keeps the algorithm must keep the results bit identical. The gates hash
  `workspace.state.x.tobytes()` of every converged step after t=0:

  | Deck | Digest | Steps / Newton |
  | --- | --- | --- |
  | SPE1 | `71f047eb…` | 124 / 300 |
  | SPE3 | `23a49293…` | 180 / 394 |
  | SPE9_CP | `98c5f301…` | 107 / 301 |
  | `data/GASWATER_VAPWAT.DATA` | `69e95e8acbe969a5e5a9fd15` | 22 / 52 |
  | `data/OILGASWATER_VAPWAT.DATA` | `7fb759e7127f7b6dd51d7354` | 63 / 178 |

- A faster but different algorithm (a new default preconditioner, say) moves the digests on
  purpose. Report the old and new step and Newton counts, and wait for the owner before the new
  digests are accepted.
