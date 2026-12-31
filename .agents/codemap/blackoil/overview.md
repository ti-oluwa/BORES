# blackoil — the physics model layer (`src/bores/blackoil/`)

Sub-packages: `pvt/` ([pvt.md](pvt.md)), `satfunc/` ([satfunc.md](satfunc.md)), `fluids/`, `caches/`; plus `model.py`, `compile.py`, `state.py`, `pressure.py`, `pseudo_pressure.py`.

## fluids/

- `model.py` **`BlackOil(pvt: PVT, satfunc: SatFunc, unit_system=None)`** (`__slots__ pvt, satfunc, unit_system`): the fluid-physics bundle; ctor requires the two to share a unit system or converts to the given one. `validate`, `convert`.
- `simple.py` `Fluid(name, phase, pvt, pseudo_pressure)` — single-phase fluid wrapper (older/simple API); `get_pseudo_pressure_table` (cached on the fluid's name, options and a `fingerprint_gas_properties` sample of its Z and viscosity; nothing in live code calls it yet).

## model.py — `BlackOilModel(reservoir, fluid, wells=None, boundary_conditions=None, unit_system=None)`

Rich (editable, uncompiled) model; normalises all components to one unit system (raises `ValidationError` if they disagree and none given). `validate` checks each component, unit system agreement, and that every `pvt_region/saturation_region/imbibition_region` number used by cells has a table. `convert`.

## compile.py

`compile_model(model, horizontal_tolerance, intersection_method="aabb"|"exact", dtype) -> CompiledBlackOilModel` — validates, then compiles BCs (`compile_boundary_conditions`) and wells (`compile_well_system`, using permeability X/Y/Z, net_to_gross, groups). Failures wrap in `ModelCompilationError`.
`CompiledBlackOilModel(reservoir, fluid, wells: CompiledWellSystem|None, boundary_conditions: CompiledBoundaryConditions|None, unit_system)` NamedTuple. **This is the `ModelT` schedule actions mutate in place** (`Schedule[CompiledBlackOilModel]`).

## state.py

`BlackOilModelState(reservoir: ReservoirState, wells: WellStates|None, time)` + `as_dataframe`. A run builds its states in `simulation/case/states.py`.

## pressure.py

`compute_phase_pressures(reference_pressure, capillary pressures, reference_phase…)`: water/oil/gas phase pressures from a reference-phase pressure (oil by default; `FluidPhase` reference allows gas–water models).

## interpolation.py

Compiled (numba) interpolation kernels shared by `pvt/`, `satfunc/` and `pseudo_pressure.py`: linear 2D/3D, shape-preserving cubic 2D/3D, and the 1D `CubicCurve` with its inverse. Details in [pvt.md](pvt.md).

## pseudo_pressure.py (913L)

Real-gas pseudo-pressure m(P)=2∫P/(μz) dP (Al-Hussainy): `compute_gas_pseudo_pressure`, vectorized / threaded-scalar table builders, `PseudoPressureTable` (`query`, `inverse`, `gradient` run on the compiled 1D cubic kernels in `blackoil/interpolation.py`; `convert`), global cache (`build_pseudo_pressure_table`, `clear_…`, `get_…_cache_info`). Used for gas wells/IPR.

## caches/ — per-step physics evaluation, in-place refreshable NamedTuples

Convention: every `compute_*_cache(..., out=None)` allocates when `out is None`, else overwrites `out` in place and returns it. `make_new_cache` allocators.

- `pvt.py` `PVTCache`: a region without a water or a gas table gets the inert values in `INERT_WATER` / `INERT_GAS` (Bw, Bg, μ = 1, ρ = 0, no compressibility, no derivatives) instead of NaN, so its mobilities are finite; per-cell `Bo, Bw, Bg, μo, μw, μg, ρo, ρw, ρg` and their derivatives (`dbo_dp, dbo_drs, dμ…_drs/drv, …`). `compute_pvt_cache(pressure, temperature, Rs, pvt_region, pvt, salinity, Rv, freeze_saturation_pressure, frozen_*, Rsw, reference_phase, per-pair capillary pressures, capillary_effects_enabled)`: groups cells by `pvt_region`, evaluates each region's `PVTTable`s vectorised (scipy interpolators: not njit-able) **each phase at its own phase pressure** (commit "evaluate each phase's properties at its own pressure"). `compute_saturation_pressures` -> bubble/dew point per cell.
- `satfunc.py` `SatFuncCache`: `kr{w,o,g}`, all 9 `dkr/ds`, `pc{ow,go,gw}` + derivatives. `compute_satfunc_cache(saturations, saturation_region, imbibition_region, endpoint arrays, fluid, hysteresis, region_groups…)`.
- `mobility.py` `MobilityCache` (built only with `diagnostics=True`; `PhysicsCache.mobility` is `None` otherwise): phase mobilities, fractional flows, total mobility and derivatives w.r.t. P, Rs, Rv, Sw, So, Sg (`dʎw_dP`, …; Greek letters appear in field names!). Pure arithmetic in njit `update_mobility_cache`.
- `physics.py` `PhysicsCache(pvt, satfunc, mobility)`; `compute_physics_cache(...)` orders: satfunc → pvt (uses satfunc's Pc for phase pressures) → mobility.
- `transmissibility.py` `TransmissibilityCache` (built only with `diagnostics=True`): per interior connection upstream cell per phase, potential difference, face density/viscosity, phase transmissibilities (+derivatives); njit `update_transmissibility_cache`; the gravity term uses `utils.get_hydrostatic_gradient_factor(unit_system)` (pressure per density times length), not the raw acceleration due to gravity.
Consumers: `simulation/case/workspace.py` (holds one of each, refreshed every timestep), `initialization.py`, `wells` (connection samples).
Tests: `tests/satfunc/test_satfunc_cache_regions.py`, `tests/pvt/…`.
- `MobilityCache` also has `dʎg_drvw` and `dʎT_drvw` (`NaN` when the PVT cache holds no `Rvw` derivatives); water viscosity has no dependence on `Rsw`, so water mobility has no state derivative. The solver builds its own mobilities in `solvers/assembly/properties.py`, this cache is the diagnostic one. `compute_pvt_cache(ceiling_tolerance=)` defaults to `c.PVT_CEILING_TOLERANCE`.
