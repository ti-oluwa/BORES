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
- The default chain is chosen per model (`"auto"`): CPR for the models and sizes where it paid,
  with FGMRES, and ILU0 otherwise. The measurements behind the choice are in
  `../plans/linear-performance.md`.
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

  | Deck | Digest of the states | Steps / Newton |
  | --- | --- | --- |
  | SPE1 | `e12548699bdd66b485a77cea` | 124 / 300 |
  | SPE3 | `845eedb120416a68e2dee721` | 181 / 390 |
  | SPE9_CP | `18a2f581ede9e8f1de0b14d0` | 107 / 301 |
  | `data/GASWATER_VAPWAT.DATA` | `7af9344f7211d6df23662efd` | 22 / 49 |
  | `data/OILGASWATER_VAPWAT.DATA` | `0ecb6277b16177937679bf55` | 63 / 189 |
- A faster but different algorithm (a new default preconditioner, say) moves the digests on
  purpose. Report the old and new step and Newton counts, and wait for the owner before the new
  digests are accepted.
