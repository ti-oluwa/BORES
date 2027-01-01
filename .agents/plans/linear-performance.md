# BORES performance plan, version 2

Replaces the first version (kept as `perf-plan-v1.md`). CPR becomes the default; DILU does not.

Machine: i7-8650U, 4 physical cores, 256 KiB L2 per core, 8 MiB L3, numba 0.65, TBB. It was not quiet, and the same
kernel moved by up to 1.7 times between scripts, so compare numbers within one table only. The repo was not edited.
All scripts named here are in this directory. Captured systems: `caps/` (24) and `seq/` (45 consecutive ones).

## 1. Why large models become slow

**Norne: a defect in how the matrix pattern is built.** `collect_coupled_pairs` (`solvers/linear/merge.py:203-223`) adds every
pair of rows of every group's members, coupled or not. On Norne that is a dense square of 504 rows. In the four systems
examined about 253,000 of the 561,599 blocks are entirely zero. ILU0 work grows with the cube of such a square, so each
factorization takes 0.8-0.9 s. CPR uses ILU0 as its second stage and pays the same.

First 100-odd linear solves of Norne (whole process, `capn.py`; "fixed" = group pairs left out by a patch at run time):

| Configuration | Wall s | Preconditioner setup s | Krylov s | Iterations | Solves | Day reached |
| --- | --- | --- | --- | --- | --- | --- |
| ILU0, as now | 147 | 78.3 | 60.7 | 3497 | 100 | 71 |
| ILU0, pattern fixed | 53.2 | 1.5 | 44.1 | 3499 | 100 | 71 |
| **CPR, pattern fixed** | **25.8** | 2.5 | 14.4 | 549 | 102 | 73 |
| CPR, as now | 55.0 | 40.5 | 10.2 | 259 | only 42 | 48 |
| CPR, fixed, `linear_tolerance` 1e-3 | 21.7 | 2.6 | 10.2 | 380 | 102 | 115 |
| CPR, fixed, `reuse_preconditioner` | 93 | 1.3 | 86.4 | 4326 | 105 | 59 |

The ILU0 pair has the same steps, Newton count (55) and all but the same iterations: the fix does not change the answer path there.

**Otherwise cost grows about in line with cells.** One captured system each, `pc.py`, pattern fixed, run tolerance (1e-4), BiCGSTAB:

| System | Cells | ILU0: its / setup / apply ms / total us per cell | CPR: its / setup / apply ms / total us per cell |
| --- | --- | --- | --- |
| SPE1 #100 | 300 | 14 / 0.08 / 0.03 / 2.8 | 4 / 0.28 / 0.05 / 2.2 |
| SPE3 #150 | 324 | 11 / 0.10 / 0.03 / 2.3 | 3 / 0.60 / 0.06 / 3.0 |
| SPE10 model 1 #10 | 2,000 | fails at 100 | 14 / 1.1 / 0.23 / 5.0 |
| synthetic #60 | 4,000 | 24 / 1.4 / 0.28 / 5.2 | 6 / 1.7 / 0.56 / 3.1 |
| SPE9 #100 | 9,000 | 13 / 2.4 / 0.44 / 3.4 | 4 / 4.7 / 1.6 / 2.7 |
| synthetic #10 | 10,800 | 12 / 2.8 / 0.55 / 3.4 | 4 / 5.0 / 2.0 / 2.5 |
| synthetic #60 | 30,400 | 23 / 9.6 / 2.6 / 7.4 | 6 / 13.1 / 6.0 / 3.8 |
| Norne #20 (hard) | 44,431 | 68 / 16.3 / 4.1 / 21.4 | 12 / 23.8 / 10.2 / 7.5 |
| Norne #60 (typical) | 44,431 | 10 / 16.4 / 4.5 / 3.7 | 3 / 23.9 / 10.4 / 2.3 |
| synthetic #40 | 100,800 | 6 / 30.4 / 9.1 / 2.0 | 2 / 40.8 / 19.3 / 1.4 |

- ILU0's apply cost per cell doubles between 9,000 and 30,000 cells, when its factors leave the L3 cache.
- ILU0's iteration count depends on the model; CPR's stays between 2 and 14. That is what makes CPR the robust default.
- Whole runs, ILU0 then CPR: SPE1 1.95 / 1.94 s, SPE3 2.26 / 2.30, SPE9 15.3 / 14.3 (one run each). CPR costs nothing on small decks.

**Small systems need no separate path.** Sparse LU against CPR: 300 cells 3.7 against 0.7-1.0 ms; 2,000 cells 28-30 against 4-10;
4,000 cells 820 against 5-13; 9,000 cells 4,900-5,500 against 20-24. So the direct fallback, allowed up to 50,000 unknowns, costs
about 5 s per failed SPE9 solve. See D3.

## 2. What was tested on the linear solver

### Krylov methods (`kry.py`): same matrix, zero start, tolerance, preconditioner; true residual checked

Operator applications (one preconditioner apply plus one product), summed. CPR: 22 systems. ILU0: 13 systems.

| Method | CPR 1e-4 | CPR 1e-8 | ILU0 1e-4 | Missed target | Vectors kept |
| --- | --- | --- | --- | --- | --- |
| BiCGSTAB (have) | 198 | 406 | 698 | 0 | 9 |
| GMRES(30) (have) | 180 | 358 | 701 | 1 (ILU0) | 34 |
| GCROT(20,10) | 180 | 356 | **512** | 0 | 63 |
| IDR(4) | 193 | 386 | 614 | 0 | 16 |
| Orthomin(10) | **162** | 604 | 676 | 1 (CPR 1e-8), 1 (ILU0) | 23 |
| LGMRES(30,3) | 202 | 381 | 676 | 1 (ILU0) | 40 |
| BiCGSTAB(2) / (4) | 216 / 240 | 416 / 448 | 672 / 688 | 0 | 11 / 15 |
| TFQMR | 241 | 489 | 1059 | 0 | 10 |

GMRES, LGMRES, TFQMR and GCROT are SciPy's; the others are short prototypes. GMRES counts leave out its extra apply per cycle.

**The three to add: FGMRES, GCROT(m,k) with recycling, IDR(s).**

- **FGMRES**: GMRES's counts without the extra apply per cycle, and the only one of the three that allows a preconditioner that changes between
  applies (K-cycle). Prototype apply-plus-product time against BiCGSTAB, same CPR: SPE9 -13%, Norne -26%, 30k -17%, 100k -10%.
- **GCROT(m,k)**: strongest when the preconditioner is weak, and the only one that can recycle.
- **IDR(s)**: short recurrences and little memory; a fallback of another family when BiCGSTAB breaks down.
- Not chosen: Orthomin (fastest at 1e-4 but stalls), LGMRES, BiCGSTAB(l) (no gain), TFQMR (worst).

### Recycling between consecutive Newton systems (`recyc.py`), products / preconditioner applies

| Sequence | GCROT, no recycling | Recycling 5 vectors | Recycling 10 |
| --- | --- | --- | --- |
| Norne, CPR, 16 systems | 130 / 114 | 171 / **73** | 206 / 72 |
| Norne, ILU0, 16 | 553 / 537 | 460 / **363** | 511 / 363 |
| SPE9, CPR, 16 | 125 / 109 | 202 / 106 | 243 / 107 |
| SPE9, ILU0, 16 | 298 / 282 | 362 / 266 | 400 / 264 |
| synthetic 30k, CPR, 13 | 92 / 79 | 156 / 81 | 182 / 82 |

Each kept vector costs one product per new matrix. With CPR's costs on Norne (apply about 10 ms, product about 1.2 ms) 5 vectors save about 28%;
on SPE9 and the synthetic model recycling loses. So: an option, off by default, 5 vectors, and it must switch itself off when it does not pay.

### Preconditioners

| Idea | Evidence | Verdict |
| --- | --- | --- |
| Better pressure solve | With the pressure matrix solved exactly (`pcx.py`), BiCGSTAB iterations drop: Norne 12 to 2 and 3 to 1, SPE10 model 1 14 to 5, 30k 6 to 4, SPE9 4 to 3 | The lever that remains in CPR |
| K-cycle (`kcyc.py`) | With FGMRES against FGMRES + V-cycle: Norne -25%, 10.8k -31%, SPE9 -5%, but 30k +22%, 100k +12%, SPE10 model 1 +30%. With BiCGSTAB it fails on SPE10 model 1 | Option; needs FGMRES |
| Two V-cycles or two sweeps | Fewer iterations, no less time on most systems | No |
| Scalar AMG kernels | V-cycle -28 to -34% alone (Norne 3.5 to 2.6 ms) | Do |
| Faster setup | Prototype setup Norne 29 to 16 ms, SPE9 6.3 to 3.1, SPE1 0.34 to 0.11 (uses DILU) | Do the parts that keep ILU0 |
| DILU as second stage | Factor time less than half on Norne (6.6 ms against about 16), same sweep time, iterations equal or 1 more | Option only, D4 |
| FPF (ILU0 before and after) | Norne 12 to 8 iterations, others 0 to 2 fewer, for about 1.5 times the apply | Cheap option, not default |
| Pressure weights from column sums | Same iterations within 1 | No |
| CPR + RAS, 4 domains | Synthetic 30k 6 to 34 iterations without overlap, no convergence with it; Norne 12 to 15, apply only about 20% cheaper | Last; expected to be dropped |
| CPR + deflation | Not prototyped. The exact-pressure row bounds what it can give; the K-cycle aims at the same error | After the K-cycle, only if Norne still needs it |
| Block Schur complement | Not prototyped. The current weights already are a Schur complement with diagonal blocks; an exact pressure solve leaves 1-5 iterations | Lowest value |
| System AMG | Exists as `amg`: 5-55 iterations; Norne 188-640 ms solve against 77-309 for CPR | Keep, no work |

**`reuse_preconditioner` is unsafe with CPR.** SPE9 goes from 14.3 to 69.8 s. `stale.py` shows why: a second stage kept from the last system often fails
to converge in 100 iterations, while a kept pressure hierarchy with a fresh second stage takes 3-6 instead of 3-4 (Norne worst case 16 instead of 7).

## 3. Decisions for the owner

- **D1. CPR as default** is taken as decided. Digests of every deck move.
- **D2. `linear_tolerance` 1e-3.** With CPR: SPE9 14.3 to 12.8 s, same 306 Newton; Norne reached day 115 instead of 73 in the same
  number of solves (one run); SPE1 292 to 299 Newton, SPE3 386 to 391, no time gained. Recommended after comparing results with the reference.
- **D3. Direct fallback limit.** Lower `DIRECT_FALLBACK_ROW_LIMIT` from 50,000 to about 12,000 unknowns (0.8 s). Above it the step is cut instead.
- **D4. DILU as a second-stage option.** Offered, not default. Say no and it is simply left out.

## Decisions (owner, 2026-12-31: accepted, "implement to the T")

- CPR is the default preconditioner. The owner accepts that every digest moves; record the new ones and report old and new step and Newton counts.
- D2: `linear_tolerance` 1e-3, after checking results against the reference.
- D3: lower the direct fallback limit to about 12,000 unknowns.
- D4: DILU is left out until everything else is in. Do not add it.
- No commits unless the owner asks.

## 4. Stages

Each stage is one batched recompile. After each: the five hash gates once, `make test-<package>` for the package touched, then the harness and
`scripts/benchmarks/linear_solve.py`, three runs before and after. Update `.agents/codemap/solvers.md` in the same change.

### Rules for every solver and preconditioner added

- No allocation per iteration, and none per solve once the pattern is known: all vectors, bases and small matrices come from `LinearWorkspace`
  (`get_vector`, `get_array`), sized from the options. Kernels take arrays and scalars only. Test with numba's allocation counter over two solves.
- Return a `status` code, never raise in a kernel. Codes for breakdown, not finite, stagnation and the iteration limit, as `krylov/bicgstab.py` does.
- Accept only on the true residual, not the recursive one.
- Work with an empty and a non-empty `Border`, for every block size in use.
- Cite the source as `.agents/guides/references.md` asks.

### Stage 0: benchmark harness (no recompile)

New `scripts/benchmarks/linear_systems.py`, from `capn.py`, `pc.py`, `kry.py`, `recyc.py`:

- `capture`: save chosen or consecutive systems of a deck or synthetic model to `.npz` outside the repo.
- `compare`: every solver by preconditioner pair on the same systems, zero start, same tolerance, same true-residual stop. Columns: iterations, products, applies, setup,
  apply and total time, bytes held, true residual, failure code.
- `sequence`: consecutive systems, for reuse and recycling.
- Cases: SPE1, SPE3, SPE10 model 1, SPE9, Norne, synthetic 4k to 100k. There is no full SPE10 model 2 in `data/`; the 100k synthetic stands in.

### Stage 1: Norne's pattern (first; bit-identical is likely but not promised)

`solvers/linear/merge.py`:

- `collect_coupled_pairs:203-223`: drop the group squares. Keep each well's own square.
- Add group pairs only when `WellTerms.partner_offsets` has entries (`wells/resolution/groups/response.py:533-553` emits them only for a group with a target and both held
  and headroom members): the connections of each headroom well by those of the held wells, not the square of the group.
- `build_merged_blocks:590-612` already grows the pattern when an entry finds no block. Make growth keep the pairs added earlier (today it rebuilds from the current
  entries only), so the pattern does not alternate and rebuild the workspace and hierarchy each time.
- If a group does couple and its block count passes a limit (start with 10% of the cell pattern), carry it as a low-rank term through `linear/border.py`. Build this only
  if a deck shows it; none did in the systems captured.
- Correct codemap line 35, which says all-zero blocks are dropped. The code keeps them.
- Tests: group without a held member adds no block; one that becomes held adds only the rectangle; the matrix equals the SciPy sum.
- Expected: Norne 147 to about 53 s for the first 100 solves. No effect on decks without groups.

**L4, same stage.** `linear/system.py:189-192, 214-216`: without coupling return the BSR and convert to CSR lazily, as `build_blocked_system:218-225` does.
About 36 ms of SPE1 and most of its 196 KB per call. Bit-identical.

### Stage 2: CPR as default (digests move)

- `runspec/options/linear.py:90`: `DEFAULT_PRECONDITIONERS = ("cpr", "block_ilu0")`; correct the comment under it.
- Fallback chain: CPR with each solver, then ILU0 with each solver, then sparse LU below the limit (D3), then a cut step. A CPR setup failure goes straight to ILU0.
- `reuse_preconditioner` with CPR: keep only the pressure hierarchy, always refresh the second stage (`system.py:655-664`, `preconditioners/dispatch.py`), and refresh all when iterations
  double against the last fresh setup. It saves at most a few ms per Norne solve, so safety is the point, not speed.
- Scalar kernels for the pressure hierarchy (`preconditioners/amg.py:673-763, 1057`), sums in locals instead of `data.scratch`. Prototype: `vscalar` in `lib.py`. Last bits differ from today's.
- Build weights, the packed pressure column (3 values per block) and the pressure matrix in one pass (`cpr.py:39-225`; prototype `wkset` in `fused.py`), and use the packed column in `subtract_pressure_product`
  (Norne 1.0-1.2 to 0.4-0.6 ms).
- **L3.** Fixed-size 3x3 inverse (`dense.py:95-235`): 0.85 to 0.53 ms per 9,000 blocks, same bits.
- Expected: Norne 53 to about 26 s from the default alone. The kernel work adds about 10% on Norne and 10-20% of linear time on SPE9. In the
  whole-solve prototype (`fused.py`) results ranged from 50% faster on small systems to 49% slower on one 4,000-cell system, where DILU took one more
  iteration. That prototype also fused DILU with the product, which did **not** pay above 9,000 cells. Do not port that part.

### Stage 3: FGMRES (digests move if it becomes the first solver)

- New `krylov/fgmres.py` from `gmres.py`, storing the preconditioned basis. Register in `ITERATIVE_SOLVER_NAMES`, `krylov/dispatch.py`, an `FGMRESOptions`, `types.py`.
- Restart 20: 41 vectors, about 44 MB on Norne. CPR needs fewer than 20 steps on all but the hardest systems.
- Put it first in `"auto"`, with BiCGSTAB second, only if whole runs gain. Expected 10-25% of Krylov time. A Norne run with the existing GMRES first gave 25.1 s against 25.8.

### Stage 4: stronger CPR options

- K-cycle (Notay 2010) as `AMGOptions.cycle`: at most two flexible steps per coarse level. Prototype `cyc` in `kcyc.py`. Write it as a loop over levels, not numba
  recursion. Refuse it at validation with a solver that needs a fixed preconditioner.
- Before that, look at why Norne #20 needs 12 iterations against 2 with an exact pressure solve: three pressure steps still leave 9, which points to poor aggregates.
- FPF option, and DILU second stage if D4 is yes (`fdilu` and `dilu_apply`, in `dilu.py` and `cprv.py`).
- None of these becomes the default unless the harness shows a gain on Norne **and** no loss on the synthetic models.

### Stage 5: GCROT(m,k) with recycling, and IDR(s)

- `krylov/gcrot.py` (m=20, k=5) and `krylov/idrs.py` (s=4). IDR's shadow vectors come from a fixed seed, so runs stay deterministic.
- Recycled vectors live in `LinearWorkspace`; drop them when the pattern changes, a step is rejected or a primary variable switches in many cells.
- Switch recycling off for the rest of the step when applies saved times apply time is less than products added times product time.
- Expected: up to 28% of Krylov time on Norne, nothing or a loss elsewhere.
- Then the last fallback order is CPR with FGMRES, BiCGSTAB, IDR(s); ILU0 with GCROT.

### Stage 6: Python and allocations per iteration (bit-identical)

**W1. `update_variables`** (`unknowns/update.py:50-240`): scratch arrays for the `tag` and `x` copies; the maxima,
masks, switch count and `array_equal` in one njit kernel. Removes most of the 384 KB per call.

**W2. Well pass inputs** (`wells/resolution/sweep/plan.py:138-240, 549-664, 713-827`): under cProfile `build_well_pass`
is 83 ms of SPE1. Keep on the plan what follows from it (`counts`, `taken`, `reports_thp` where samples allow,
gathers by `flowing_rows`), refill targets, control modes and `injectivity_peaks` with `np.take(out=)`. The other
gathered arrays may be edited by schedule actions without changing the plan's compared inputs: refill them too, or
add them to the comparison. Compare arrays without `tobytes()`, but keep the bytewise meaning (NaN, -0.0).
In `assembly/wells.py:967-991, 1154-1210`: cache the relaxed options (an `attrs.evolve` per call today), reuse `response_done`.

**W3. Rock tables** (`reservoir/rock/compressibility.py:953-958`): `np.unique` and a mask per region on each of
two calls per evaluation: 43 ms SPE1, 267 ms SPE9 under cProfile. Group cells by region once in the workspace.
Expected about 0.1-0.2 s on SPE9.

**W4. Property evaluation** (`assembly/properties.py:128-138, 251-314`; `assembly.py:373-375`): saturation min, max and clip in one
kernel; keep `has_water_vapor_pair`, the `packed.places` flags and `detailed_rows` until wells or topology change; ceilings scattered in a kernel.

**W5. Summary** (`schedule/summary.py:1008-1060`, `wells/summary.py:510-560`): 51 ms SPE1, 168 ms SPE9 for the whole schedule phase.
Look up workspace and well rows once per call and use the existing gather hook where a vector has it. Keep the errors.

**W6. Border.** `linear/border.py` `build_border` allocates its dense arrays and calls `toarray` on every solve with an aquifer. Take them from `LinearWorkspace`. Not timed.

Expected (estimate, not prototyped): 10-15% of SPE1, 2-3% of SPE9. Matters most for ensembles of small cases.

### Stage 7: re-evaluate only switched rows (meant to be bit-identical)

**P1.** On SPE9, 94 of 152 full evaluations in `update_variables` are thrown away because some rows
switched (median 1 row, 90th percentile 129); on SPE1 47 of 235. Evaluate the full set in the update, then
only the switched or clipped rows. PVT kernels already take `cells`; satfunc and `build_cell_properties`
(`assembly/properties.py:351`) need a row list. Expected up to 0.4 s of SPE9 (3%), perhaps 0.6 s if the
curves-only pass also goes. Risk is the highest here: hysteresis, ceilings, clipping and the
`evaluated` / `properties_current` flags. Do it alone, with a test comparing partial and full evaluation for every tag.

### Only if still wanted

- **RAS second stage, deflation, block Schur.** In that order of remaining doubt, each as a harness prototype first. RAS deserves one more try with a partition that follows strong
  connections; mine cut the rows in four equal ranges. If a prototype does not beat Stage 4 on Norne, it does not enter the package.
- **W9. `StructRef` for the wells' bundles.** 17.5 to 0.85 us per call with 120 arrays; 3-5% of SPE1, under 1% of SPE9. Experimental API.

## 5. Answers to the five questions

1. **Data structures.** Mostly already right.
   - Summary records and history already use `array.array` columns; the ensemble scheduler a heap;
     log sinks and event queues `deque`; deck and time-target lookups `bisect`; compiled wells and
     boundaries flat arrays. Keep them.
   - Deck keywords and `Deck`: string-keyed lookup, for which dict is the right structure. Load only: SPE9 parses in
     0.04 s, Norne in 0.66 s. No change.
   - `compile` APIs: run at load or on a schedule edit; they already produce arrays. No change.
   - Observers, monitoring, profile: a short list walked once a step, and a preallocated list of ints. No change.
   - Outputs and ensemble internals: read only at the level of their structures, not timed. No evidence for a change.
   - Worth changing: the Python that re-gathers well inputs each iteration (W2), rock region masks
     (W3), summary reads (W5), and perhaps numba `StructRef` for the wells' argument bundles (W9).
   - Watchword to adopt: "arrays and flat structs where a loop runs every iteration; dict and list
     where a name is looked up or the path runs once; measure before replacing".
2. **Allocations.** Large ones are few; W1-W4 remove most of the rest. Expect a small time gain
   on SPE9 and a useful one on small cases.
3. **GC.** Nothing to gain. No `gc.freeze` or `gc.disable` in runs (ensemble workers already freeze).
4. **Cache.** ILU0's apply per cell doubles once the factors leave L3. CPR helps mainly by needing far fewer passes over memory; packed pressure data and scalar kernels help further.
5. **nogil.** Reject as a blanket change. Members run in processes, not threads. The threads
   I found beside a run are for state writing, live panels, and worker messages.
   Microbenchmark, 500 kernel calls: no other thread 0.54 s (GIL) / 0.53 s (nogil); with a
   pure-Python busy thread **1.08 s / 3.17 s**, as the solver must win the GIL back after each call;
   with a compressing thread 0.62 / 0.64 s, and the background did 7 / 12 chunks. Leave the two existing `nogil` kernels alone.

### Allocations and GC

| Per call | SPE1 peak KB | SPE9 peak KB | numba NRT allocations SPE1 / SPE9 |
| --- | --- | --- | --- |
| `assemble_interior` | 19 | 282 | 105 / 308 |
| `couple_wells` | 16 | 26 | 533 / 895 |
| `solve_linear_system` | 196 | 61 | 49 / 61 |
| `update_variables` | 61 | 384 | 306 / 297 |

- Memory kept between calls is at most 1.8 KB per call. Large buffers are already reused.
- Per step: 3380 (SPE1) and 5840 (SPE9) NRT allocations. I infer most are the small headers numba
  makes for each array argument: about 950 arrays go into kernels per linearization, 188 of them to
  `compute_wells_derivatives_kernel`, 155 to `resolve_wells_kernel`, 95 to `build_cell_properties`.
- **GC is not a cost.** After step 5: 6 (SPE1) and 4 (SPE9) generation-0 collections, none of
  generation 1 or 2, longest 0.1 ms, nothing collected.

Where a run goes (ILU0, measured for version 1): SPE1 1.58 s: wells 42%, linear solve 16%, update 16%, assembly 9%. SPE9 13.8 s: linear solve 61%, assembly 16%, wells 10%, update 8%.
Norne as now: linear solve 95%.

## 6. Rejected, with the evidence

| Idea | Why |
| --- | --- |
| DILU as default preconditioner | Owner's decision |
| Parallel product below 20,000 rows | Faster alone, slower in the run (9.3 s against 8.7-9.0 s linear solve) |
| 4 or 16 independent ILU domains | Iterations up 4 to 13 times on the synthetic models |
| float32 factors; blocks padded to 4 lanes; merged dot products | No gain or slower |
| ILU0 with a precomputed update list | 2.0 against 2.3 ms |
| Direct solve for small systems | Slower than CPR at every size measured |
| `reuse_preconditioner` as it is | No gain with ILU0, much slower with CPR |
| GC tuning, blanket nogil, new deck/log/observer structures | Section 5 |

## 7. Not verified

- No full Norne run: all Norne numbers stop within its first 115 days. A group may start to couple later; then Stage 1's growth path matters.
- The pattern fix was a patch that drops group pairs, not the code described in Stage 1.
- SPE10 model 1 does not run with either preconditioner: its first step is rejected down to the minimum size of 0.01 day. CPR solves its systems, so I think the cause is
  outside the linear solver, but did not look. Its two systems come from that failing step.
- CPR was run only on three-unknown decks: not the VAPWAT decks, a two-unknown model, or a deck with an aquifer. Do these before switching the default.
- `pc.py`, `kry.py` and the other system tests build the hierarchy from matrix values; a run uses static transmissibility strengths.
- K-cycle and FGMRES times are iterations times measured apply plus product; vector work is left out. Whole runs were done once each, except where three are named.
- Stage 6 and 7 gains are estimates. Outputs, live panel and ensemble were not profiled.
- Prototypes that call BORES kernels may have added entries to numba's cache under `src/bores/**/__pycache__`. Git ignores them; nothing was cleared.

## Queued by the owner (in this order, after stages 0-7)

Q1. GMRES memory: compressed (float32) basis and a smaller restart, only if convergence holds; same for FGMRES and GCROT.

Q2. DILU as an optional CPR second stage, not the default (this is D4's "after everything else").

Q3. Accurate solver metrics: every reported linear iteration count, matrix-vector product, preconditioner apply, residual and timing, for every solver, including restarts, fallbacks, failed attempts, direct solves and rejected steps. Define each in its docstring and test it against an independent count.

Q4. Preconditioner reuse across time steps: measure on whole runs (keep nothing, keep the pressure hierarchy, keep the whole preconditioner; refresh on iteration growth, pattern change or step cut). Adopt only what is safe and gains; report numbers.

Q5. Docstrings saying which linear solver and preconditioner suit which kind and size of system, and which combinations work or do not, from measurements only.

Q6. A robust hint system that helps a user get the best setup for a case or an ensemble run. It advises and never changes settings. Enabled or disabled only through a RunSpec option whose default comes from an environment variable. No cost on hot paths when off, and it must never fail a run.

Q7. Well resolution speed (investigation first).

Q8. Faster initialization and case loading: fewer allocations, more jitted kernels where a measured gain covers the compile cost (investigation first).

## Q6 design: setup hints

**Switch.** `RunSpec.output_options.hints: Boolean`. Its default comes from `BORES_HINTS` (`1`, `true`,
`on`, `yes` / `0`, `false`, `off`, `no`) and is off without it. Nothing else turns hints on.

**What a hint is.** A record with a code, a message, the setting it is about (the `NewtonOptions` or run
argument a user would change) and the numbers it was drawn from. A hint is logged once at `INFO` when the
run ends and kept on `RunSummary.hints`. Nothing is ever changed by it.

**Where it comes from.** A pure function of what a run already holds when it ends: the run's options, the
number of active rows and unknowns, and the run profile. No hot path reads anything for it, and with the
switch off the function is not called. An error inside it is caught and logged at `DEBUG`, so it can
never fail a run.

**Which hints.** Only those the measurements of this work support:

| Code | Evidence | Advice |
| --- | --- | --- |
| `DIRECT_SOLVES` | direct solves were used | the iterative chain failed; which systems and what to try |
| `LINEAR_FAILURES` | a preconditioner or solver other than the default is set and iterations per solve are high | go back to CPR |
| `HIGH_LINEAR_ITERATIONS` | iterations per solve above a bound while the linear solve is most of the time | the default chain; else try `pre_sweep` (L1) |
| `LOOSE_OR_TIGHT_TOLERANCE` | `linear_tolerance` far tighter than 1e-3 | the default does the same Newton work with fewer iterations |
| `MEMORY_SECOND_STAGE` | large system with CPR and ILU(0) | `second_stage="block_dilu"` holds no copy of the matrix |
| `WASTED_STEPS` | a large share of attempts cut | name the reasons; first step size and report steps |
| `PROFILE_OFF` | hints on, profiling off | the run hints need the profile; turn it on |

**Ensembles.** The same hints per member. The ensemble report adds no advice of its own until there is a
measurement to base it on.

**Not built.** Tuning a run from earlier runs, or advice that needs a trial solve.

## Added by the owner after Q6

- **L1. SPE10 model 1.** The linear solve is 82% of the run, about 25 linear iterations per Newton
  iteration. Try the K-cycle with FGMRES and the other existing options. Adopt only what gains on whole
  runs and hurts no other deck.
- **L2. Norne to the end of its schedule** on the final tree, under the memory cap. Report wall time,
  steps, cuts, Newton and linear iterations and failures. Stop and report if it reaches the cap or looks
  like taking over an hour.
- **L3. The 30,400-cell synthetic model** takes more Newton iterations with the new defaults (170
  against 123). Explain it or fix it.

## Q4 result: reuse of preconditioners

Whole runs, one process per case, wall seconds. `none` is the default (a setup for every solve), `loop`
is `reuse_preconditioner` as it is (kept within a Newton loop), `hierarchy` keeps it across steps and
`whole` keeps both stages across steps. Kept setups were dropped after a step that did not converge.

| Case | none | loop | hierarchy | whole |
| --- | --- | --- | --- | --- |
| SPE1 | 1.2 | 1.1 | 1.1 | 1.3 |
| SPE3 | 1.8 | 1.5 | 1.4 | 1.8 |
| SPE9 | 11.2 | 11.5 | 11.0 | 31.5 |
| Synthetic 30,400 | 15.7 | 15.8 | 15.5 | 20.4 |
| SPE10 model 1 | 44.0 | 48.8 | 54.1 | 61.1 |
| Norne, first 30 steps | 37.0 | 71.9 | 60.7 | 297.8 |

Nothing was adopted and reuse stays off. Only the two smallest cases gain, by 0.3 s at most, and Norne
takes up to eight times as long.

## Added by the owner after L1-L3

- **P1. Precision API redesign**, `.agents/plans/precision-api.md`, all four stages. Owner's answers:
  rename `with_precision` to `output_precision`; remove the solve-side `dtype` parameters (stage 3);
  `StateOutput` allows only single and double; refuse a well tolerance that is too tight rather than
  raise it silently. No shims. Gates after stages 1, 3 and 4. List the `docs/` pages, do not edit them.
- **P2. Ensemble workers.** Test whether the parent's custom constants and unit-system context reach
  members built in a worker, and fix it if they do not.
- **P3. Support `NONNC`** (no connections between cells that are not (i, j, k) neighbours), so its
  "not used" warning goes. First verify against a reference run on a small scratch deck what it does
  with pinch-outs and explicit `NNC` entries, and record what was found.

## L1 result: SPE10 model 1

Whole runs, wall seconds and linear iterations (`default` is CPR with BiCGSTAB, 52 to 53 s, 51,194).

| Variant | Wall | Linear iterations |
| --- | --- | --- |
| K-cycle with FGMRES | 149 | 182,019 |
| FGMRES | 110 | 120,914 |
| `pairing_passes` 1 / 3 | 61 / 59 | 54,050 / 64,255 |
| `post_sweeps` 2 | 52 | 44,835 |
| `coarse_sweeps` 4 | 55 | 51,194 |
| `block_dilu` second stage | 55 | 50,672 |
| `strength_threshold` 0.5 | 51 | 46,067 |
| `pre_sweep` | 43 to 51 | 31,423 |

The two candidates on other decks (`default` / `pre_sweep` / `strength_threshold` 0.5): SPE9 13.2 / 14.6 /
12.6 s; synthetic 30,400 18.3 / 14.8 / 17.8 s (170 / 135 / 166 Newton); Norne 30 steps 34.9 to 40.3 / 39.6
/ 35.7 s (154 / 178 / 157 Newton). Nothing was adopted: `pre_sweep` hurts SPE9 and Norne and the rest is
within noise. The `HIGH_LINEAR_ITERATIONS` hint now names `pre_sweep`, not the K-cycle.

## L3 result: Newton iterations on the synthetic 30,400-cell model

The increase comes from the looser linear solve. CPR reaches 1e-3 in two or three iterations and leaves a
less accurate update, above all in the saturations. Tightening it, or using ILU(0), which lands further
below the tolerance, brings the Newton count back, at no gain in wall time:

| Linear solve | Newton | Wall s |
| --- | --- | --- |
| CPR, 1e-3 (default) | 170 | 18.4 |
| CPR, 1e-4 | 150 | 18.7 |
| CPR, 1e-6 | 133 | 21.8 |
| ILU(0), 1e-3 | 137 | 19.1 |
| ILU(0), 1e-4 | 133 | 23.4 |
| CPR, 1e-3, Eisenstat and Walker forcing | 307 | 30.3 |

Nothing changes: the default is the fastest. `pre_sweep` also brings it to 135 Newton (14.8 s), but costs
time on SPE9 and Norne (L1).

## P3 result: `NONNC`

A reference run of a 3 x 1 x 3 deck with a fault, a pinched-out cell and two `NNC` records shows
`NONNC` removes the fault connections, the connection across the pinched-out cell and the `NNC`
connection of cells that are not neighbours. The grid does the same.

## Results of the later items

- `TUNING` regrowth and well iteration limits and `WELSPECS` auto_shut are followed (f5ef8076). On
  Norne, regrowth of 1.1 against 1.2 after a failed step reached day 421 in 109 steps, 10 cuts,
  544 Newton iterations and 156 s against 124, 16, 567 and 171 s. The deck's value is kept.
- `outputs=True` or a directory writes what the deck asks for, and `MULTOUT` writes a file for each
  report step (95221f81).
- Linear PVT tables are continued outside the deck's pressures, `pvt_extrapolation` (f0bf150c). SPE9
  moved to 107 steps and 301 Newton iterations, and `"hold"` gives the old digest. SPE10 model 1:
  872 steps, 1942 Newton, 10 cuts, against 1941 Newton with `"hold"`.
- Precision API stages 1 to 4 (79b0d9f8, dd94267c). Digests unchanged.
- Well and group control defects (c45bafff to b12131c7), checked against `flow` on the tester's
  decks, matched by date. Digests unchanged. The water-filled cell stagnation was there before this
  work (also at 55a0e5f8).

