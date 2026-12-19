# solvers: fully implicit solver kernel (`src/bores/solvers/`)

Plan: `.agents/plans/implicit-solver.md` (source of truth; Opus orchestrates, Sonnet implements). Built stage by stage; only what is listed here exists.

- `topology.py` (Phase 1.3, partly done): run-long maps built once with vectorised NumPy.
  `build_active_cell_map(active_mask=)` -> `ActiveCells(row_to_cell, cell_to_row)` (int32, -1 for no row);
  `build_connections(grid=, transmissibilities=, active=, darcy_constant=, gravity_constant=)` -> `Connections(rows, transmissibility, depth_difference, kind, source)` (faces then NNCs, face T scaled by the Darcy constant, NNC T as given, inactive and zero-T dropped, NaN/negative T raises);
  `build_block_pattern(n_rows=, connections=)` -> `BlockPattern(indptr, indices, diagonal_slot)` (BSR, sorted columns, duplicate pairs share a block);
  `build_row_connections(n_rows=, connections=, pattern=)` -> `RowConnections(indptr, connection, sign, slot)` (each connection twice, `+1` owner / `-1` neighbour).
  Index arrays are int32, values float64. Not yet built: boundary-face rows and perforation rows (need Phase 1.2 B1/W1).

`build_active_mask(grid=, reservoir=, minimum_pore_volume=)` -> bool `(n_cells,)`: cell status ACTIVE, `MINPV`, positive pore volume; feed it to `build_active_cell_map`.

- `formulation.py` (Phase 1.4): `Formulation` (FULLY_IMPLICIT, IMPES reserved), `VariableTag` (int8: SATURATED=0 `X=Sg`, UNDERSATURATED_OIL=1 `X=Rs`, UNDERSATURATED_GAS=2 `X=Rv`, UNDERSATURATED_WATER=3 `X=Rsw`), `PhaseSystem` + `build_phase_system(phases=, physics_options=)` (components, compact columns `p`, `Sw`, `X`, (component, phase) pairs ww gw oo go gg og, allowed tags; refuses VAPWAT, miscibility, oil-gas without water; warns when `Rsw` is explicit in three-phase), numba `regime_flags_from_tag` (tag -> the `is_saturated` flags `compute_pvt_cache` takes).
- `variables.py`: numba `pack_variables` / `unpack_variables` between the full-grid state and `x` rows (parallel, keyword-only, outputs bound to locals).
- `workspace.py`: `SolverWorkspace` = `phase_system`, `formulation`, `topology`, `static`, `state`, `properties`, `system`, `regime_buffers`; `build_solver_workspace(case=, simulation_workspace=, formulation=)` (float64, initial tags via numba `assign_initial_tags`). Residual-filled arrays (`properties`, `system`) are allocated uninitialised until Phase 2.
- `properties.py` (Phase 2.1, first part): `evaluate_properties(workspace=)` unpacks `x`, refreshes the solver's own satfunc and PVT caches with the regimes the tags impose, pore volumes, then numba `build_cell_properties` fills `CellProperties` (saturations, phase pressures, kr, B, mu, rho, ratios, partial densities `xi_ca`, mobilities, mass, each with derivatives against `x`; pairs-indexed arrays follow `PhaseSystem.pairs`). `SolverWorkspace.inputs` (`PropertyInputs`) holds the run-constant cache inputs; `SimulationWorkspace` now exposes `pvt_region`, `saturation_region`, `region_groups`, `endpoints`, `leverett_rock`. Requires a float64 simulation workspace. The derivative tests cover every tag (decks: SPE1, a gas-water SPE1, SPE3 with VAPOIL, the OPM CO2STORE gas-water deck with DISGASW; `data/SPE3CASE1.DATA` and `data/CO2STORE_GW.DATA` are from OPM and ODbL licensed); not yet covered: Pc on/off, hysteresis and scaling variants.
- Tests: `tests/solvers/factories.py::make_tiny_case(name=)` (cached; `dead_oil_water`, `three_phase`, `gas_water`, `wet_gas`, `dissolved_gas_in_water`), `helpers.py::finite_difference_jacobian` / `assert_jacobian_close`.

`Connections.get_count()` is a method (was a property `count`).
