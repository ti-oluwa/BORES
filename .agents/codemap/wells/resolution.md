# wells/resolution — turning controls into BHP and rates (`src/bores/wells/resolution/`)

Entry point **`system.resolve_wells(compiled_system, workspace: WellsWorkspace, spec: WellControlSpec, get_tubing_performance, get_connection_fluids, get_surface_sample=None, get_connection_derivatives=None) -> {group: GroupEconomicLimitOutcome}`**. Order per timestep:
1. `groups/allocation.allocate_group_targets`: split each group's target over `GRUP`-mode members by guide rate (skip FLD/NONE/VREP/REIN).
2. Resolve every active well. The wells the compiled pass can take (fully open, BHP or rate controlled, numba-supported hydraulics) go through `compiled.resolve_wells` (**numba prange across threads**; `order_wells_for_threads` balances blocks; static scheduling default); the rest one at a time through `engine.resolve_well_control`.
3. `redistribute_group_shortfall`: move a group's unmet target to members with headroom, re-resolve boosted.
4. `groups/limits.enforce_group_economic_limits` (GECON): shut lowest-guide-rate member / cut target / both.
5. Optionally derivatives (`derivatives.compute_well_derivatives`) for the implicit Jacobian.

## Files
- `engine.py`: `resolve_well_control(...)` one well → writes into workspace rows; handles shut wells (`record_shut_well`), THP reporting, `warn_if_thp_target_missed`, names wells in `WellConvergenceError`.
- `solvers.py`: mode-specific: `solve_bhp_producer/injector` (BHP given → connection pressures & rates), `solve_rate_producer/injector` (bisect reference BHP to hit a rate target), `solve_stopped_well` (crossflow), `solve_connection_pressures_and_rates` (fixed point), `get_fixed_point_setup` (picks compiled solver per correlation), `get_pressure_bracket`.
- `fixed_point.py` (2250L): numba fixed-point iteration between connection pressures and connection rates (IPR: q = WI·λ·(p_cell − p_conn)), with relaxation/oscillation damping; one `solve_*` and `bisect_*` per hydraulics model (`homogeneous, beggs_and_brill, hagedorn_brown, gray, woldesemayat_ghajar, hydrostatic, uniform`); `Bracket` secant-ish bisection.
- `compiled/` package (the multi-well parallel passes; `__init__` exports `resolve_wells`, `compute_wells_derivatives`, `WellPlan`, `WellSelection`, `select_wells`). Dependencies run `common` <- `inputs` <- `plan` <- `resolve`, and `derivatives` uses `inputs` and `plan`:
  - `common.py`: tags (`RESOLVED/FAILED`, correlation tags, control mode and limit tags), `make_mode_table`/`is_mode_in`, `get_quantity_phases`, `get_injected_phases`.
  - `inputs.py`: `CompiledSettings`, `CompiledSurfaceSamples`, `CompiledWellbores` (correlation tag + config arrays), `CompiledWellInputs`, `CompiledWellOutputs` and their builders (`build_compiled_wellbores`, `build_compiled_surface_samples`, `stack_connection_fluids`, `build_well_outputs`, `build_settings`), `slice_connection_fluids`.
  - `plan.py`: `WellSelection`, `WellPlan`, `select_wells`, `plan_wells`, `order_wells_for_threads`, `get_compiled_wellbores`, `build_well_inputs`.
  - `resolve.py`: kernels `solve_at`, `bisect_at`, `thp_at`, `bisect_thp`, `resolve_well`, `resolve_wells_kernel`, and `resolve_wells`.
  - `derivatives.py`: `compute_wells_derivatives_kernel` / `compute_wells_derivatives` (was `compiled_derivatives.py`).
- `limits.py`: secondary-limit enforcement: `apply_limits(...)` → BHP/rate/THP bounds converted to BHP bounds; `check_economic_violation` (WECON → shut-in/workover).
- `tubing.py`: per-well resolved tubing (`WellTubing`: wellbore | vfp_table | ALQ | flowing fluid), `compute_tubing_head_pressure`, `compute_datum_pressure_shift`, `attach_flowing_fluid`.
- `derivatives.py` (2170L): derivatives of rates/THP wrt cell unknowns (P, Sw, Sg) and BHP via implicit differentiation of the well system; finite-difference of hydraulic walks (`differentiate_pressures*`), `solve_rate_derivatives`, `convert_to_surface`, `WellDerivatives`, `ControlDerivatives`.
- `spec.py`: **`WellControlSpec`** (max_fixed_point_iterations, rate_convergence_tolerance, max_bisection_iterations, `use_compiled_resolution`, `parallel_chunk_size`, producer_bhp_floor, injector_bhp_bracket_multiplier, group_rate_cutback_factor, `connection_pressure_mode: ConnectionPressureMode`). Defaults from constants (`CONTROL_*`).
- `groups/`: `allocation.py`, `limits.py` (see above).

Known pressure points (recent commits): thread scheduling & array reference counting in the parallel loop (reverted once), friction factor continuity, THP target warning tolerance `WELL_THP_TARGET_WARNING_TOLERANCE`.
