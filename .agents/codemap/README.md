# BORES code map

A navigable map of `src/bores`, written so a new session doesn't have to re-read modules.
**Layout mirrors `src/bores/`**: one file per major module/package (`wells.md` ↔ `src/bores/wells/`,
`blackoil/satfunc.md` ↔ `src/bores/blackoil/satfunc/`, ...). Each file lists: purpose, files (with sizes),
key types/functions, how it connects to neighbours, conventions and gotchas.

> **Maintenance rule:** when you change a module's public shape (new/renamed/moved class, new data-flow link,
> convention change), update the matching file in the same change. Line counts are approximate (snapshot 2026-12-17).
> This map was built from signatures/docstrings plus targeted reads of the central files; where a section says
> "(skimmed)", the internals were not read line-by-line.

## What BORES is

`bores-framework` 0.1.0 (Python ≥3.10, AGPL-3.0, author ti-oluwa). Black-oil (oil/water/gas, optional dissolved gas,
vaporized oil, CO2-storage gas-water) reservoir simulation framework. **Mid-rewrite (~9 months)** from a Cartesian-only
design to a free-form face-based polyhedral grid (corner-point, Voronoi, NNC, faults), deck-first (Eclipse/GRDECL),
numba-compiled hot paths. The legacy `*.old` modules are gone.

### Status (per README + git log, Dec 2026)

| Area | State |
| --- | --- |
| Deck parser (grid/props/regions/solution/schedule/summary keywords) | working |
| Grids (Cartesian, corner-point, Voronoi, polyhedral, meshio/gmsh/vtu/grdecl IO) | working |
| PVT (correlations + tables incl. PCHIP, CO2 storage), relperm/Pc models, hysteresis | working |
| Reservoir, rock, regions, faults, boundary conds (Carter-Tracy, Fetkovich, flux, PI), initialization/EQUIL | working |
| Wells: model, deck, compile, resolution (compiled numba path), hydraulics (5 correlations) + VFP | working / being wrapped up |
| `SimulationCase.from_deck` -> compiled model + initial state + schedule | working |
| **Solver kernel (fully implicit)** | working: `solvers/` + `simulation/case/run.py` (see `solvers.md`, `simulation.md`); Norne runs but converges slowly |
| Units consolidation (`units` replacing overlaps in `constants`) | planned |
| Visualization / post-sim analysis / miscible (Todd-Longstaff) | planned |

## Architecture in one picture

```
DeckFile (deck/)  ──parse──►  keywords ──►  loaders (*.from_deck / load_*) 
      │
      ├─► Grid (grids/)  ─┐
      ├─► Rock, Regions, Faults, Salinity, Temperature (reservoir/) ─► Reservoir
      ├─► PVT + SatFunc (blackoil/pvt, blackoil/satfunc) ─► BlackOil (fluid)
      ├─► Wells (wells/) ─► WellSystem
      ├─► BoundaryConditions (reservoir/boundary/)
      └─► RunSpec (simulation/runspec/), Timer (timestep/), Schedule (schedule/ + wells/schedule)
BlackOilModel(reservoir, fluid, wells, boundary_conditions)  --compile_model-->  CompiledBlackOilModel
   (wells -> CompiledWellSystem SoA arrays; BCs -> CompiledBoundaryConditions arrays)
initialize_reservoir_state (initialization.py) ─► ReservoirState (initial)
SimulationCase(title, model: Compiled…, initial_state, runspec, schedule, time_targets, summary, salinity, hysteresis)
   └─ .workspace (lazy) -> SimulationWorkspace(reservoir arrays, PhysicsCache{pvt,satfunc,mobility}, TransmissibilityCache,
                           WellsWorkspace, HysteresisWorkspace, AquiferWorkspace, salinity, frozen sat. pressures)
[future] solver kernel: per-step Newton on workspace, wells.resolution.resolve_wells, boundary cache, schedule.advance, Timer
```

Target-structure notes the author keeps in `structure.md`: `Reservoir{Grid,Rock,Faults,Regions}`, `BlackOil{PVT,SatFunc}`,
`Simulation[ModelT,StateT]{Model,Spec,Timer,Schedule,Summary}`; finite-volume TPFA; Workspace = preallocated
residual/delta/accumulation/flux/mobility/transmissibility/jacobian arrays.

## Map index

| Map file | Source |
| --- | --- |
| [core.md](core.md) | `constants, types, units, errors, precision, utils, validation, datastructures, dataframes, elementwise` (top-level modules) |
| [grids.md](grids.md) | `grids/` |
| [reservoir.md](reservoir.md) | `reservoir/` (rock, boundary, faults, regions, state, transmissibility, summary...) |
| [blackoil/overview.md](blackoil/overview.md) | `blackoil/` model, compile, fluids, caches, pressure, state |
| [blackoil/pvt.md](blackoil/pvt.md) | `blackoil/pvt/`, `blackoil/pseudo_pressure.py` |
| [blackoil/satfunc.md](blackoil/satfunc.md) | `blackoil/satfunc/` |
| [correlations.md](correlations.md) | `correlations/` |
| [initialization.md](initialization.md) | `initialization.py` |
| [simulation.md](simulation.md) | `profiling.py` (the run profile: phases, counters, `RunProfile`, `BORES_PROFILE`; imported by `solvers/` and `simulation/`); `threads.py` (the default numba thread count: physical cores, `choose_thread_count`; imports nothing from bores but `types`) |
| [wells.md](wells.md) | `wells/` (base, model, controls, groups, compile, deck, schedule, state, summary, workspace, indices) |
| [wells/hydraulics.md](wells/hydraulics.md) | `wells/hydraulics/` |
| [wells/resolution.md](wells/resolution.md) | `wells/resolution/` |
| [deck.md](deck.md) | `deck/` |
| [simulation.md](simulation.md) | `simulation/` (runspec, case, monitoring, control, ensemble, run) |
| [schedule-timestep.md](schedule-timestep.md) | `schedule/`, `timestep/` |
| [references.md](references.md) | the published sources cited in the code, by package, and the citations still to verify |
| [serde.md](serde.md) | `serde/` |
| [solvers.md](solvers.md) | `solvers/` (the implicit solver kernel) |
| [outputs.md](outputs.md) | `outputs/` (result files: record layer, summary files; plan `.agents/plans/eclipse-output.md`) |
| [tests-docs-scripts.md](tests-docs-scripts.md) | `tests/`, `docs/`, `scripts/`, `examples/`, `data/` |

## Cross-cutting conventions (observed in code — follow them)

- **Docstrings**: third-person verb summary ("Computes…", "Builds…"); Sphinx-ish `:param x:`, `:returns:`, `:raises:`;
  attribute docstrings placed *under* the attribute. Commit "docs: give every remaining function docstring a third-person verb summary".
- **Typing**: `import typing` (not `from typing import …`); aliases from `bores.types`: `Number, Integer, Float, Boolean`
  (accept numpy scalars), `NumberArray[OneDimension|TwoDimensions…]`, `IntArray`, `CellArray`, `BooleanArray`. Python 3.10 target (ruff `py310`, line-length 99).
- **Data classes**: `attrs` (`@attrs.frozen(slots=True, kw_only=True)`, `attrs.define`), NamedTuples for compiled/array bundles
  (numba-friendly), `__slots__` classes for big models (`Reservoir`, `BlackOil`, `SatFunc`, `PVT`).
- **Every model has `convert(target: UnitSystem, /, *, table=None) -> Self`** and most have `validate(report)` via the
  `@validator` decorator (returns/raises through `ValidationReport`; `report.scope(label)`, `.error/.warn/.require/.conclude`).
- **Deck loading**: `X.from_deck(deck_file, …)` classmethods and module-level `load_*` functions; deck-specific code
  often lives in sibling `deck.py` (wells/deck.py, timestep/deck.py, simulation/runspec/deck.py, simulation/case/deck.py, reservoir/deck.py, reservoir/boundary/deck.py).
- **Persistence**: `Serializable` (cattrs-based) / `StoreSerializable` (adds `.save/.read` to HDF5/Zarr/JSON/YAML stores).
- **Constants**: read via the context-aware proxy `from bores.constants import c` -> `c.SATURATION_EPSILON` (dtype-aware factories). Don't hardcode epsilons; recent commits moved them into constants.
- **Units**: four systems `FIELD, METRIC, LAB, SI` (`types.UnitSystem`), converted with `build_unit_conversion_table()` / `UnitConversionTable`; `get_unit_system()` context var; most objects carry `unit_system`.
- **Precision**: the solve is always float64 (`COMPUTE_DTYPE`, `get_compute_dtype()`). `Precision` (`SINGLE`/`DOUBLE`) with `output_precision(...)`, `get_output_precision`, `set_output_precision` sets only the default of `SimulationCase.output_precision`, the precision of yielded states.
- **Performance style**: `@numba.njit(cache=True[, parallel=True])` kernels; **J** in these maps = a numba kernel. Structure-of-Arrays "compiled" forms (CSR-ish `*_offsets` + flat arrays) for wells/BCs. Workspaces preallocate buffers reused each step.
- **Naming** (from `structure.md`): physical fields singular (`porosity`, `pressure`), region-number fields singular (`pvt_region`, `saturation_region`), collections of tables plural (`PVTTables`, `SatFuncTables`, `RockCompressibilityTables`).
- **Errors**: everything derives `BORESError` (see core.md). Wrap loader stages in `CaseLoadError(...) from exc`.
- **Testing**: pytest, 3259 tests collected; `tests/conftest.py` just prepends `src` to `sys.path`.
- Tooling: `uv`, `ruff` (lint+format), `ty`, docs via mkdocs/zensical. `CLAUDE.md` and `.claude/` are gitignored. This map lives in `.agents/codemap/`, which `AGENTS.md` points to.
