# Halving the time per step: SPE9 and SPE10 model 1

Measured on commit `f0bf150c` with patches applied at run time; the repo was not edited. Machine: i7-8650U, 4 cores.
The clock moves with heat: the same run took 41 to 56 s (SPE10) and 9.8 to 13.5 s (SPE9) at different times. Compare
only numbers from one process. Scripts, prototype kernels and logs: `/var/tmp/h2/src` (`drive.py` runs the
configurations, `pcpr.py` and `par.py` hold the kernels).

## Result

| Deck | Now, ms/step | Solver items (1-3) | And the iterate items (4-5) | Halved? |
| --- | --- | --- | --- | --- |
| SPE10 model 1 | 47.3 (41.2 s) | **21.7 (18.8 s), 2.2x** with item 1 alone | **17.6 (15.4 s), 2.7x** | Yes |
| SPE9 | 91.6 (9.80 s) | 67.3 (7.00 s), 1.36x | **62.2 (6.22 s), 1.47x** per step, 1.58x for the run | No |

"Now" is the mean of two runs; the others are single runs, except SPE10 with item 1 (two). SPE9's run gains more than its
step because it also takes fewer steps (107 to 100).

SPE9 can perhaps reach 1.8x with items 6-8 (an estimate, not measured). Beyond that it needs fewer Newton iterations or a
cheaper assembly: with the linear solve free, SPE9 would only be 2.1x faster today.

## Baseline (default options, built-in profile)

| | SPE10 m1 | SPE9 |
| --- | --- | --- |
| Wall, steps, cuts | 54.97 s, 872, 10 | 13.54 s, 107, 4 |
| Linear solve / setup | 72.6% / 1.3% | 51.0% / 2.8% |
| Assembly / wells / update | 5.0 / 7.7 / 9.5% | 17.4 / 9.8 / 12.7% |
| Linearizations / Newton iterations | 2907 / 2025 | 452 / 341 |
| Linear iterations (per Newton) | 51,043 (25.2) | 905 (2.7) |
| Preconditioner uses | 101,706 | 1810 |
| Wasted in cut steps (linearizations) | 3.2% | 9.7% |

## Why SPE10 needs 25 iterations

The pressure stage. Preconditioner applications to 1e-3, mean of captured systems (10 / 7 / 4 systems):

| Pressure solve in CPR | SPE10 | SPE9 | Synthetic 30,400 cells |
| --- | --- | --- | --- |
| V-cycle as now | 55.3 | 4.7 | 3.5 |
| V-cycle, correction scaled 1.6 | 96.4 | 5.4 | 19.2 |
| Two levels, coarse level exact | 53.5 | 3.9 | 2.8 |
| Classical AMG (pyamg) | 198.6 | 3.3 | 6.8 |
| Smoothed aggregation (pyamg) | 345.9 | 3.6 | 11.0 |
| **Exact** | **10.2** | 3.0 | 2.2 |

A larger direct coarse level does not help, as the two-level row shows: the loss is between the finest level and the
first coarse one. Decoupling and the ILU0 second stage are not the cause. FGMRES with the V-cycle needs 31.3
applications against BiCGSTAB's 55.3, but each costs orthogonalization and it loses clearly to the exact solve (7.6).

## Plan, in order

| # | Change | Measured gain | Results | Risk | Recompile |
| --- | --- | --- | --- | --- | --- |
| 1 | Direct pressure solve in CPR for small fill | SPE10 41.2 to 18.8 s; linear solve 30.3 to 8.6 s | move slightly | low | new kernels, `apply_cpr`, Krylov solvers |
| 2 | Parallel ILU0 and multigrid sweeps over row chunks | with 3: SPE9 9.80 to 7.96 s; alone: 30k 12.2 to 9.0 s | identical on any thread count | medium | ILU0, AMG, CPR, Krylov |
| 3 | BiCGSTAB leaves at the half step | 11% fewer applications on SPE9 | move slightly | low | `bicgstab.py` |
| 4 | `linear_tolerance` 1e-2 for three-dimensional models only | SPE9 7.96 to 7.00 s | move | medium | none |
| 5 | Start from the last step's trend; `mass_balance_tolerance` 1e-6 | SPE10 18.8 to 15.4 s; SPE9 7.00 to 6.22 s | move | medium | one small kernel |
| 6 | No Jacobian or well derivatives at the iterate that converges | not measured | identical if done right | medium | assembly, wells |
| 7 | Wells' Python work | not measured here | identical | low | little |
| 8 | SPE10 properties on two threads | update 3.9 to 3.3 s, assembly 2.0 to 1.4 s | identical | low | none |

**1. Direct pressure solve.** Order once for low fill (minimum degree), make the fill pattern once per matrix pattern, then
factor without pivoting at each setup and do two triangular sweeps per application. SPE10: 0.8 Mflop, 44,906 entries. Choose
it by a flop limit from the symbolic step (start at about 3 Mflop, to be tuned) and keep the multigrid above it. SPE9 is far
above: about 4 million entries, so one solve would cost more than the whole present application. The hierarchy need not be
refreshed while the direct solve is used, but must be before any fallback solver runs (the prototype first missed this and a
run took 194 s). Guard small pivots and fall back to the multigrid. SPE10 has more than one pattern in a run, so keep the
symbolic part per pattern.

**2. Parallel sweeps.** See the next section. The sweeps are bit-identical to today's. The prototype's factorization differs in
the last digit (3e-16) because it sums in another order; keep today's order to stay identical. Needs atomics through
llvmlite, which the code base does not use yet.

**3. Half-step exit.** `norm_s` is already computed. Test it against the target and check the true residual as now. On SPE10 it
gained nothing (18.8 s without it; the timings with it were not better), so it is for SPE9-like systems.

**4. Linear tolerance.** At 1e-2 SPE10 **fails on its first step** (rejected at 0.01 day), and 3e-3 gains nothing there. So it
cannot be a plain new default. Either leave it as advice, or loosen it only with a retry at 1e-3 when a step stalls.

**5. Starting iterate.** Rows whose regime did not change start from `x + (dt / dt_old)(x - x_old)`, pressure limited to 10% and
saturations to 0.05. Newton iterations fall 25% on SPE10 (1868 to 1419) and 15% on SPE9 (310 to 263). It costs one extra
property evaluation per step, so alone it gained little on SPE10. `mass_balance_tolerance` 1e-6 cuts SPE10's Newton
iterations by another 10% and SPE9's by 3 to 5%. `newton_tolerance` changes nothing: 1e-4, 1e-3 and 1e-2 give
bit-identical runs, as mass balance is what decides. Make the start an option first.

**6. The last linearization.** One in four (SPE9) to one in three (SPE10) only finds that the step has converged, yet builds
everything. Estimated at 3-5% of the run.

**7. Wells.** SPE10 with 10 wells: about 2.0 ms a call under the profiler, of which the three largest kernels are 0.5 ms.
The rest is Python and array checks. This is items 4 of the earlier work.

**8.** `serial_row_limit=0` with 2 threads on SPE10: bit-identical, 1 to 2 s less in properties and assembly, nothing in
the solve, and the wells do not gain. With 4 threads the wells lose 1 s. Worth it only as a limit for the property kernels.

## Do parallel solvers and preconditioners help?

Yes from about 9000 cells, by 1.2 to 1.4 times for a run. Not for SPE10 model 1.

Whole runs on today's code, threads 1 / 2 / 4:

| | 1 | 2 | 4 |
| --- | --- | --- | --- |
| SPE10 (limit off; 1 = default) | 41.2 s | 39.8 s | 41.9 s |
| SPE9 | 14.4 s | 12.6 s | 12.9 s |
| 30,400 cells, 30 steps | 16.0 s | 12.9 s | 12.2 s |

The linear solve does not gain from threads in any of them today. With items 2 and 3, SPE9's solve goes from 5.2 to 3.6 s, and
the 30,400-cell solve from 7.0 to 4.1 s (item 2 alone) or 4.6 s (both; that run took more Newton iterations).

Kernel times, ms, 1 / 2 / 4 threads (chunks of 24 rows for 2000 and 9000, 48 for 30,400):

| | 2000 rows | 9000 | 30,400 | Pays from |
| --- | --- | --- | --- | --- |
| ILU0 factorization | 0.28 / 0.22 / 0.30 | 1.41 / 0.79 / 0.73 | 6.2 / 3.9 / 3.0 | 9000 |
| ILU0 sweeps | 0.07 / 0.11 / 0.12 | 0.40 / 0.38 / 0.27 | 3.3 / 2.2 / 1.7 | 9000 |
| Multigrid V-cycle | 0.08 / 0.10 / 0.12 | 0.53 / 0.53 / 0.49 | 1.8 / 1.5 / 1.2 | 30,000 |
| Product | 0.06 / 0.06 / 0.04 | 0.36 / 0.23 / 0.23 | 1.6 / 1.0 / 0.9 | 9000 in the kernel; earlier whole runs say 20,000 |

SPE10 is a 100 x 20 section in this ordering, so only about one chunk is ready at a time: no thread count helps. From 2 to 4
threads the larger sizes gain little, which points to memory bandwidth. Parallel vector operations were not measured.

Preconditioners made parallel by weakening them, applications to 1e-3 (V-cycle pressure stage kept):

| Second stage | SPE10 | SPE9 | 30,400 |
| --- | --- | --- | --- |
| ILU0 as now, or swept by chunks | 55.3 | 4.7 | 3.5 |
| Multicolour ILU0 | 94.2 | 6.9 | 28.5 |
| ILU0 in 4 independent blocks | 104.5 | 5.0 | 20.2 |
| ILU0 in 16 independent blocks | 120.3 | 6.3 | 30.8 |
| Block Jacobi, 1 / 2 / 4 sweeps | 145.6 / 128.5 / 103.5 | 12.9 / 7.9 / 6.4 | 34.0 / 26.0 / 24.2 |

None is worth building: on four cores they lose more in iterations than they can win. Four blocks on SPE9 is the one
near tie. Chunked sweeps keep the iterations exactly.

## Accuracy against the OPM Flow results

Field rates interpolated in time; largest / mean difference in percent of the largest value.

| | Against the reference | Now, against the reference |
| --- | --- | --- |
| SPE10, item 1: pressure, oil rate | 1.07 / 0.011, 1.88 / 0.012 | 1.04 / 0.018, 1.85 / 0.012 |
| SPE10, items 1 and 5 | 0.97 / 0.011, 1.60 / 0.011 | same |
| SPE9, items 2-4: oil rate, water rate | 0.11 / 0.013, 4.28 / 0.097 | 0.11 / 0.011, 7.99 / 0.163 |
| SPE9, items 2-5 | 0.12 / 0.014, 5.86 / 0.124 | same |

No configuration is further from the reference than today's in any real way; the large SPE9 water peaks are present today.
Not checked: gas rates against the reference (the two files use different units), cell fields, and wells one by one.

## Limits of these measurements

- Norne was not run. Items 1-5 need its first steps, and a gas condensate deck, before any default changes.
- Items 6 and 7 have no measured gain.
- Order of work: 1 first (the whole SPE10 goal, low risk), then 3, 2, 5, 4.

## Done so far

| Item | Commit | Measured |
| --- | --- | --- |
| 1 direct pressure solve | 77bfd28a | SPE10 42.5 to 19.8 s, linear iterations 51,091 to 10,648; SPE9 unchanged |
| 2 parallel ILU0 | 3a094115 | kernels 1.5 to 2x on 9,000+ rows; whole runs 3 to 4%, within noise. Multigrid sweeps not built |
| 3 half-step exit | not kept | Newton and linear counts and time unchanged on SPE9, SPE10 and 30,400 cells |
| 5 extrapolated start | option `initial_guess`, default off | SPE10 about 21.7 to 18.0 s, Newton 1940 to 1481, linear 10,648 to 6,555; SPE9 no real gain (244 to 240 Newton) |

| 4 looser linear solve | default 1e-2 for decks with a 3D grid | SPE9 8.3 to 7.2 s; Norne to day 602 88 to 76 s, 91 and 92 steps, no cuts, Newton 368 to 432 |
| 6 no Jacobian at the converging iterate | not done | needs residual-only assembly and well kernels; 3 to 5% was only an estimate |
| 7 wells' Python work | not done | SPE10 has about 2 s in it, spread thinly over many small calls |
| 8 properties on two threads | not done | no gain above the timing noise on SPE10 (two runs each: 20 and 28 s both ways) |

## TODO

- Item 6 (no Jacobian at the converging iterate) and item 7 (wells' Python work): not done, marked
  with `TODO(performance)` in `solvers/newton/newton.py` and `solvers/assembly/wells.py`.
- Item 8: left out, no gain above timing noise in one check.
