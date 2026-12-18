# wells/hydraulics — wellbore pressure drop (`src/bores/wells/hydraulics/`)

Relates **BHP ↔ THP** and distributes pressure among connections. Correlations (all NamedTuple config + numba kernels; each exposes a builder returning a `WellBoreModel`):
| file | correlation | builder |
|---|---|---|
| `homogeneous.py` | no-slip mixture | `homogeneous_wellbore(tubing_inner_diameter, unit_system, …)` |
| `beggs_and_brill.py` (1207L) | Beggs & Brill 1973 slip, flow pattern map + holdup | `beggs_and_brill_wellbore` |
| `hagedorn_brown.py` (1457L) | Hagedorn & Brown 1965 + Griffith bubble correction | `hagedorn_brown_wellbore` (recent: removed "the step" in HB fit, friction fixes) |
| `gray.py` | Gray 1974 (API 14B) | `gray_wellbore` (friction factor fix) |
| `woldesemayat_ghajar.py` | Woldesemayat & Ghajar 2007 void fraction | `woldesemayat_ghajar_wellbore` |
| `hydrostatic.py` | weight of fluid column between connections (no friction) | — |
- `base.py` (1141L): `WellBoreModel` (NamedTuple: which correlation + options `WellBoreModelOptions`), `PressureDrop` (split into hydrostatic/friction/acceleration; a producer's acceleration is `compute_acceleration_drop`, the `1 - Ek` correction at the segment's pressure, used by the shared kernel, Gray, Beggs-Brill and Woldesemayat-Ghajar, and added to Hagedorn-Brown's walk by `add_acceleration_drop`; the table marches of Hagedorn-Brown and the homogeneous model use an exact two-end kinetic term instead; injectors and surface-sample THP leave it out), `SurfaceSample` (surface-condition fluid for THP), `ConnectionFluids` / `ConnectionDerivatives` (per-connection reservoir fluids/derivs, one array per property, ordered like the well's perforations), `ConnectionWalk` (the connections in measured-depth order from the reference, in two branches split at `branch_split`: at or beyond the reference measured depth, then between it and the surface; each segment has its vertical extent, along-bore length and a head sign `geometric_signs`, `+1` where it ends deeper; `plan_connection_walk` is the only producer), shared `compute_friction_factor` (Colebrook; constants `COLEBROOK_*`, Reynolds limits `WELLBORE_*`), mixture density/viscosity/velocity, unit constants per unit system.
- `dispatch.py`: Protocols `PerforationPressuresSolver`, `TubingHeadPressureSolver`; routes to the configured correlation.
- `tubing_fluids.py` (965L): `TubingFluidTable` (fluid props vs pressure in the tubing from PVT; `build_tubing_fluid_table`, `…_without_oil` for gas-water models), `TubingState`, `NoSlipMixture`, `TwoPhaseFlow`, `get_pressure_axis`.
- `vfp.py` (1783L): `VFPData` (axes + BHP grid), `VFPTable` (interpolator for BHP lookup; producer (VFPPROD) & injector (VFPINJ)), `VFPTables` (number-indexed collection; `from_deck`), flow/water/gas-fraction type enums, `VFPLookupVariables`, `VFPAccuracy/VFPAxisError` (estimate how closely a table sampled from a correlation follows it).
- Tests: `tests/wells/test_vfp_*`, `test_friction_continuity`, `test_hagedorn_brown_factor`, `test_flow_pattern_blend`, `test_thp_control_solution`.
