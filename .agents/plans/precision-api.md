# Precision API: design

Status: design only, nothing in the repo was changed. Based on commit 80a9fcc7.
Everything below comes from reading the code, except the arithmetic in 1.3, which was computed. No simulation was run.

## Summary

The crudeness has one root cause. The module was written when precision was a global switch for everything.
Since then the solve was fixed at float64, but the switch, the per-function `dtype` options and the dtype-derived epsilons
were all left standing. They are choices that no longer choose anything.

1. **The ambient setting covers one thing, so name it that.** `with_precision` becomes `output_precision`, a context
   manager on the same ContextVar. It sets the precision of the states a run yields, and nothing else.
2. **Precision becomes a value.** A two-member enum, `Precision.SINGLE` / `Precision.DOUBLE`, is validated where it is made and
   used in the context, the case, the ensemble output and the worker settings.
3. **Compute precision becomes a constant.** `COMPUTE_DTYPE` replaces `get_compute_dtype()`, and the `dtype` parameters
   of solve-side functions go away.
4. **The fake dtype-aware epsilons become plain numbers.** They have the same values, so results do not change.

I recommend against a policy object covering compute, storage, output and Krylov basis (section 3).

## 1. What is wrong today

Counts are lines outside `precision.py`, imports and docstrings included.

### 1.1 The API

| Problem | Evidence |
| --- | --- |
| Ten names (eight exported, two loose aliases) for one setting and one constant | `precision.py`: `get_dtype`, `get_precision`, `set_dtype`, `set_precision`, `with_precision`, `use_32bit_precision`, `use_64bit_precision`, `get_compute_dtype`, `COMPUTE_DTYPE`, `get_floating_point_info` |
| Most have no caller in `src` | `COMPUTE_DTYPE`, `use_*`, `get_precision` and `set_precision`: 0. `with_precision`: only the `__init__` export and a docstring |
| The names promise the wrong thing | `with_precision` reads as "solve in this precision". `docs/best-practices/errors.md:79` and `docs/user-guide/simulation/solvers.md:182` tell users to switch to 64-bit to help ill-conditioned matrices. It has no effect on them |
| Nothing is validated when set | `set_dtype(np.int32)` and `with_precision("float16")` succeed. The failure comes later, at `case/base.py:64`, when a case is built |
| `get_dtype()` returns two kinds of object | The class `np.float64` by default (`precision.py:29`), an `np.dtype` once set. Callers wrap it defensively, e.g. `ensemble/executors/process.py:180` |
| `get_dtype` against `get_compute_dtype` is easy to get wrong | See 1.4 |

### 1.2 A parameter that can only have one right value

- `get_compute_dtype` appears on 189 lines in 41 files. It is a function that returns a constant.
- `np.dtype(dtype) if dtype is not None else get_compute_dtype()` or a close variant is on 78 lines.
- "`get_compute_dtype()` if not given" and similar are in 59 docstring lines.
- There are 206 `dtype: npt.DTypeLike` lines (parameters, overloads and fields) and 722 `dtype=dtype` pass-throughs.
- `solvers/workspace.py:128` has its own `FLOAT = np.float64`, a third spelling of the same constant.

This is not harmless. The options still work, so they can break the guarantee that the solve is float64:

- `TwoPhaseRelPermTable(dtype=np.float32)` rounds its knots (`relperm/tables.py:729`), and
  `satfunc/tables.py:887` and `:1242` carry a source table's dtype on into the resampled table.
- `VFPTable(dtype=np.float32)` sets `in_single_precision`, and the kernels then round every looked-up pressure through
  float32 (`wells/hydraulics/vfp.py:530, 611, 737`). The flag is carried through `sweep/inputs.py:271, 728` and `tubing/heads.py:229`.
- `SimulationCase.build_workspace(dtype=...)` (`case/base.py:526`) accepts float32 solver buffers.

### 1.3 Clamps that always collapse to one value

All use float64 epsilon, 2.22e-16. The float32 branches some descriptions quote cannot be reached.

| Where | Expression | Dtype term | Result |
| --- | --- | --- | --- |
| `constants.py:160` `SATURATION_EPSILON` | `max(8 eps, 1e-7)` | 1.8e-15 | always 1e-7 |
| `constants.py:168` `MINIMUM_MOBILE_PORE_SPACE` | calls the function above | 1.8e-15 | always 1e-7 |
| `constants.py:176` `FINITE_DIFFERENCE_EPSILON` | `max(cbrt(eps), 1e-5)` | 6.06e-6 | always 1e-5 |
| `relperm/tables.py:104` `"auto"` minimum relperm | `max(4 eps, 1e-8)` | 8.9e-16 | always 1e-8 |
| `satfunc/utils.py:235` knot merging | `max(1e-9, 16 eps)` | 3.6e-15 | 1e-9 unless a caller passes float32 |
| `runspec/options/wells.py:49` well tolerance | `max(c.CONTROL_WELL_CONVERGENCE_TOLERANCE, 1000 eps)` | 2.2e-13 | the constant (1e-6), unless a user sets it below 2.2e-13 |

- The two docstrings in `constants.py` say so themselves: "The floor applies, so it is `1e-7`".
- The descriptions at `constants.py:938-970` still call the values dtype-aware and quote float32 values. So do
  `relperm/tables.py:87, 581, 631`, `models/brooks_corey.py:2453` and `mixing_rules.py:47, 729`.
- `MINIMUM_MOBILE_PORE_SPACE` claims to be "matched to `SATURATION_EPSILON`", but it calls the default's function. If a user
  overrides `SATURATION_EPSILON`, it does not follow.
- Each read of these constants builds the value again through `np.finfo`.

Related, but not dtype clamps:

- **One name, three values.** `SATURATION_EPSILON` is 1e-7 in the constants, 1e-12 in `hysteresis/killough/scaled.py:84` and
  1e-6 in `solvers/workspace.py:124`. The last two are private thresholds with other meanings. Rename them, keep the values.
- `newton.py:233` and `runspec/deck.py:382` repeat the bound `100 * eps`. It should be one named constant.
- `models/let.py:2248` clips at a literal 1e-15 where its siblings use `c.SATURATION_EPSILON`. Changing it would change
  results, so I only list it.

These are legitimate and stay: `np.finfo(...).tiny` as a guard against dividing by zero (`pvt/tables.py:120`, `quiescence.py:39`,
`ledger.py:83, 93`, `initialization.py:2220`), the `16 eps` convergence test at `initialization.py:339`, and the rank test at `border.py:128`.

### 1.4 The storage setting leaks

- `Hysteresis.from_saturation` and `Hysteresis.advance` default to `get_dtype()` (`reservoir/state.py:319, 376`). Under
  `with_precision(np.float32)`, a user-built `Hysteresis` given to `SimulationCase.hysteresis` is rounded to float32, then cast back to
  float64 by `HysteresisWorkspace.from_state`. The solve then starts from rounded history. BORES's own two calls pass a dtype, so
  deck runs are not affected.
- `utils.array` (`utils.py:83`) also follows the storage dtype. Nothing in `src` calls it. Only its own tests do.

### 1.5 What the module says is out of date

- `COMPUTE_DTYPE`'s docstring says the default linear tolerance is 1e-8. It is **1e-3** (`newton.py:57`).
- It says the linear solve uses float64 throughout. FGMRES, GMRES and GCROT already keep their basis in **float32** when the tolerance is 1e-6 or
  looser (`krylov/dispatch.py:149`), which includes the default.
- It says float32 resolves about 5e-4 psi at 4000 psi. The spacing there is 2.4e-4.
- 22 pages under `docs/` mention the old precision names or 32-bit precision. `docs/user-guide/simulation/precision.md` says float32 is the default and
  documents `use_128bit_precision`, which does not exist. Many snippets call `bores.use_32bit_precision()`, which
  `bores/__init__.py` does not export, so they would fail.

### 1.6 Tests that test nothing

- 19 lines use `with_precision(np.float64)`, which is already the default and does not reach the solve.
- `tests/wells/resolution/solve/test_wells.py:45` and `sweep/test_plan.py:34` define a `precision` generator without
  `@pytest.fixture`, and I found no user. The float32 tolerance at `test_wells.py:53` cannot be reached.

## 2. Proposed API

### 2.1 `bores/precision.py`, complete

```python
class Precision(enum.Enum):
    """
    A floating point precision BORES can store results in.

    Made from a member, its name, or anything NumPy reads as `float32` or `float64`:
    `Precision("single")`, `Precision("float32")` and `Precision(np.float32)` are the same.
    """

    SINGLE = "float32"
    """Half the memory of double, at a relative error of about 6e-8 in each value."""

    DOUBLE = "float64"
    """The precision of the solve."""

    @property
    def dtype(self) -> np.dtype[np.floating]:
        """The NumPy dtype."""

    @classmethod
    def _missing_(cls, value: object) -> Self:
        """:raises ValidationError: If `value` is neither precision. `None` is refused."""


COMPUTE_DTYPE: typing.Final = np.dtype(np.float64)
"""The dtype of everything the solver reads or writes. A constant, not a setting."""

COMPUTE_EPSILON: typing.Final = float(np.finfo(COMPUTE_DTYPE).eps)
"""The machine epsilon of `COMPUTE_DTYPE`, for tolerances that sit at the rounding noise."""


def get_output_precision() -> Precision:
    """Returns the precision new cases yield their states in, `Precision.DOUBLE` unless set."""


def set_output_precision(precision: Precision | npt.DTypeLike) -> None:
    """Sets it for the current context, until it is set again."""


@contextmanager
def output_precision(precision: Precision | npt.DTypeLike) -> Iterator[Precision]:
    """
    Sets the precision new cases yield their states in, for a block.

    A case reads it once, when it is made, and keeps it. The solve is always double precision,
    so this changes the memory of the kept states, never the run. The previous value is restored
    on exit, after an error too.

    A new thread starts from the default, so pass `output_precision=` to a case made in one.
    Workers of an ensemble get the value of the process that runs it.
    """
```

`_missing_` must refuse `None` explicitly, because `np.dtype(None)` is float64. `ValidationError` is already a `ValueError`.

Removed with no alias: `get_dtype`, `get_precision`, `set_dtype`, `set_precision`, `with_precision`, `use_32bit_precision`,
`use_64bit_precision`, `get_compute_dtype`, `get_floating_point_info`, `utils.array` and `check_output_dtype`.

### 2.2 Use

```python
import bores

# For a block. Every case made here yields float32 states
with bores.output_precision("single"):
    case = bores.load_case(deck)

# For one case. This wins over the block
case = bores.load_case(deck, output_precision="single")
low_memory = case.update(output_precision=bores.Precision.SINGLE)

# On disk only: the run's own metrics still see double precision
bores.StateOutput(select=True, precision="single")
```

| Today | Proposed |
| --- | --- |
| `SimulationCase.output_dtype: DTypeLike` | `SimulationCase.output_precision: Precision`, with `converter=Precision` |
| `load_case(output_dtype=)`, `SimulationCase.from_deck(output_dtype=)`, `case.update(output_dtype=)` | `output_precision=` |
| `StateOutput.dtype`, any float kind, float16 included | `StateOutput.precision: Precision \| None`, with the same check as the case |
| `WorkerSettings.precision: str` and `set_dtype` in the worker | `output_precision: Precision`, sent as it is |
| `output_dtype` field of the "run started" log event | `output_precision` |

Export `Precision` and `output_precision` from `bores`, in place of `with_precision`.

### 2.3 The rule that keeps it honest

**The ambient value is only a default for a field, read once when the object is made. It never reaches the solve.**
Two readers are allowed: the default of `SimulationCase.output_precision` and the ensemble executor.
`Hysteresis` and `ReservoirState.solvent_concentration` move to `COMPUTE_DTYPE`, which closes the leak in 1.4.

### 2.4 Solve-side code

```python
# Today
dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
buffer = np.empty(n_cells, dtype=dtype)

# Proposed: no parameter
buffer = np.empty(n_cells, dtype=COMPUTE_DTYPE)
```

A `dtype` or `precision` parameter stays only where a real choice exists:

- **The states path:** `ReservoirStateBuilder` and its helpers in `solvers/states.py`, and `HysteresisWorkspace.snapshot`. The builder's argument becomes required.
- **Dataframe exports** (`blackoil/state.py`, `reservoir/state.py`), serialization and deck parsing.
- **Correlations and `elementwise`**, which follow the dtype of their inputs like any ufunc.

A shared `resolve_dtype(dtype)` helper would remove the repetition but keep the false option, so I do not recommend it.

### 2.5 Constants

`SATURATION_EPSILON` = 1e-7, `MINIMUM_MOBILE_PORE_SPACE` = 1e-7 and `FINITE_DIFFERENCE_EPSILON` = 1e-5 become plain `Constant`s, with
descriptions that say why each number was chosen. `"auto"` minimum relperm becomes a named 1e-8, and the knot tolerance 1e-9.
The well tolerance default becomes `c.CONTROL_WELL_CONVERGENCE_TOLERANCE`; a value below `1000 * COMPUTE_EPSILON` is refused by a validator instead of silently raised.
`ConstantFactory` then has no built-in user. It stays, because user constants given as callables rely on it.

## 3. What it lacks, judged one by one

| Candidate | Verdict |
| --- | --- |
| A value type with validation | **Yes.** This is the main missing piece |
| A name that says what it controls | **Yes** |
| One policy object: compute, storage, output, basis | **No.** Compute has one valid value. Storage and output are the same thing. The basis follows from the tolerance. That leaves one real field |
| Ambient control of the Krylov basis | **No.** It would let a surrounding `with` change the iterates. If it is ever a choice, it belongs in the linear solver options |
| Restoring state | **Already right.** The token reset handles nesting and errors |
| Ensemble propagation | **Works.** It only gains a typed value |
| Thread propagation | **Document it.** A new thread normally starts from the default. The result is only larger states, and the explicit argument avoids it |
| Several precisions of compute, for a GPU say | **Not now.** If it comes, it should be an explicit argument of model compilation, not ambient |

If you still want a policy object, the enum does not block it: a frozen `PrecisionPolicy(output=...)` could wrap it later.

## 4. Is float32 ever safe?

| Where | Safe? | Why |
| --- | --- | --- |
| Yielded and stored states | Yes | Never read back by the run |
| Krylov basis at loose tolerance | Yes, in use | Only directions are stored. The residual that decides convergence is float64 (`matvec.py:24`) |
| Result files | Fixed by the format | Not a setting |
| Preconditioner factors | Safe in principle, no use | Already measured as "no gain or slower" (`linear-performance.md:298`) |
| Residual, accumulation, state, Jacobian | No | A step changes a cell's mass by a relative 1e-6 to 1e-5, against a float32 epsilon of 1.2e-7. One or two digits remain |
| PVT, relperm and VFP tables, initialization | No | They feed the residual and its derivatives, and they are small, so nothing is saved |
| Checkpoints | Keep double | A restart must continue from the same state |

So the rule stands, but its stated reason should be the accumulation term, not the linear tolerance.

## 5. Migration

No shims. Each stage leaves the tree working and can be committed alone.

| Stage | Change | Main files | Recompile | Results |
| --- | --- | --- | --- | --- |
| 1 | Constants and clamps (2.5), renamed private epsilons | `constants.py`, `relperm/tables.py`, `satfunc/utils.py`, `runspec/options/wells.py`, `newton.py`, `runspec/deck.py`, `killough/scaled.py`, `solvers/workspace.py` | Small: `satfunc/utils.py`, plus the two renames | Identical |
| 2 | `Precision`, `output_precision`, the renames, the leak. `get_compute_dtype` stays until stage 3 | `precision.py`, `__init__.py`, `reservoir/state.py`, `simulation/case/{base,deck,run,states}.py`, `ensemble/executors/{process,worker}.py`, `ensemble/results/states.py`, `examples/ensemble.py`, tests | Small: `reservoir/state.py` | Identical |
| 3 | Remove solve-side `dtype` parameters, package by package, then `get_compute_dtype` and `utils.array` | Up to 59 source files (some keep a real choice, see 2.4), plus many of the 135 test files that pass a `dtype=` of some kind | Large: up to 25 files hold both kernels and a `dtype` parameter | Identical |
| 4 | Remove `in_single_precision` from the VFP kernels | `vfp.py`, `sweep/inputs.py`, `tubing/heads.py` | The well kernels, and the files whose kernels call them | Expected identical |

**Recompile cost.** Numba's cache is tied to the source file, so a Python-only edit still recompiles the kernels of that file. Your notes give about
40 minutes for the whole package; stage 3 should cost less if done in one pass. Do stage 4 together with the wells part of stage 3,
so those files recompile once.

**Why results stay identical.** Every default already resolves to float64, and the constants keep the same Python floats. I checked that `max(cbrt(eps), 1e-5)` is
exactly 1e-5. Stage 4 removes a branch that is never taken, but it changes compiled code, so it needs the gate most.

**Check.** Run the five gate digests after stages 1, 3 and 4, through `run-capped.sh`. After stage 2, run the case and ensemble tests.

**Risks**

- Stage 3 is wide and mechanical. The danger is removing a `dtype` that is a real choice, so the list in 2.4 needs checking function by function.
- `Rock` compressibility tables save a `"dtype"` entry (`compressibility.py:568, 585`). Old files should load with the entry ignored.
- The digest that identifies ensemble members reads case fields (`ensemble/results/identity.py`). A results directory made before stage 2 may not be
  recognized as the same members. Not tested.
- A user's float32 table would become float64. Results for that user change, for the better.
- The tree is shared with an agent working on solver files. Stages 3 and 4 should wait until it has finished.

**Tests to add.** `Precision` accepts and refuses the right values, `None` included. A `Hysteresis` made under `output_precision("single")` is float64. A case keeps
its precision after the block ends. **Tests to delete:** those in 1.6, `TestArray`, and the `use_*` tests.

**Docs and maps.** Update `.agents/codemap/` (`README.md`, `core.md`, `simulation.md`) in the same changes. The 22 `docs/` pages are yours to edit; `precision.md` needs a rewrite.

## 6. Questions for you

1. **Name of the context manager.** I recommend `output_precision`. Keeping `with_precision` is less work, but it is the name that misled the docs.
2. **Remove the solve-side `dtype` parameters (stage 3)?** I recommend yes. It is most of the duplication you noticed and most of the work. Stages 1 and 2 are worth doing without it.
3. **Limit `StateOutput` to single and double?** It accepts float16 today. I recommend yes: float16 overflows above 65,504, which pressures in Pa exceed.
4. **Refuse a well tolerance below 2.2e-13 instead of raising it silently?** I recommend yes.

## 7. Seen on the way, outside this design

- Workers receive the parent's precision, but I found nothing that sends its `ConstantsContext` or `UnitSystemContext`. A member built inside a
  worker would then use the defaults. This comes from a search, not a test, and matters more than precision because it could change results.
- `RunSpec.constants` defaults to a fresh `Constants()`, not the active context's (`runspec/base.py:36`). Whether that is intended is worth a look.
