# reservoir — static reservoir description + dynamic state (`src/bores/reservoir/`)

## model.py — `Reservoir` (`__slots__`: grid, rock, regions, faults, unit_system, `_transmissibilities` cache)
Ctor: `Reservoir(grid, rock, regions=None, faults=None, unit_system=None)`: validates array lengths vs `grid.n_cells` (`validate_rock/validate_regions`),
converts grid+rock to the target unit system, applies faults to the grid (`apply_faults`). Methods: `n_cells/n_faces/n_nnc…`, `depth/elevation`, `pore_volumes`/`compute_pore_volumes`
(pressure-dependent via rock compressibility), `hydrocarbon_pore_volumes`, `compute_flow_mask`, `transmissibilities()` (lazy `ConnectionTransmissibilities`), `invalidate_transmissibilities`,
`get_face_transmissibility`, `validate`, `convert`, `summary`.

## rock/
- `rock/scaling/jfunction.py`: `JFunctionScaling` (the deck's `JFUNC`: `curves`, surface tensions, `alpha`/`beta`, `direction`; `get_capillary_pressure_scale` gives `sigma * U * phi**beta / K**alpha` per cell, U from `c.DYNE_PER_CENTIMETER_TO_PSI`). `Rock.j_function` makes `PCW`/`PCG` follow from porosity and permeability (`satfunc.endpoints.get_jfunction_capillary_maxima` multiplies by the table's largest J) wherever the deck gives none; JFUNC switches endpoint scaling on. `Rock.validate` calls `validate` on `drainage_endpoints`, `imbibition_endpoints` and `j_function`; `satfunc.endpoints.check_capillary_keywords_have_curves` (called by `BlackOilModel.validate`) reports regions where `JFUNC`/`SWATINIT` have no tabulated curve to scale.
- `rock/scaling/drainage.py`: `DrainageEndpoints` (per-cell `KRW/KRWR/KRO/KRORW/KRORG/KRG/KRGR/PCW/PCG` of the drainage curves; `convert` scales only the Pc ones), `DRAINAGE_ENDPOINT_KEYWORDS`. `Rock` has `drainage_endpoints`, `imbibition_endpoints` (`ImbibitionEndpoints`) and `endpoint_scaling` (`None` auto: on where an end-point differs from the table's; a deck sets it from `ENDSCALE`). Design: `.agents/plans/endpoint-scaling.md`.
- `model.py` (961L): `Permeability(x,y,z,mean,unit_system)` (3 orthogonal components; `from_deck` PERMX/Y/Z, MULT-style), `Rock` (porosity, absolute_permeability, net_to_gross, connate/irreducible water, residual oil (water/gas), residual/connate/max gas, max water saturations; `get_compressibility`, pore-volume & transmissibility multipliers (+derivative), `get_saturation_endpoints`, `from_deck(deck_file, grid, satfunc, saturation_region, interpolation_method, endpoint_scaling, dtype)` — endpoints derived from satfunc tables per SATNUM, with ENDSCALE support).
- `compressibility.py` (1140L): `RockCompressibility(reference_pressure, compressibility)`, `RockCompressibilityTable` (ROCKTAB: PV & transmissibility multiplier vs pressure, piecewise cubic via `build_piecewise_coefficients`/`evaluate_piecewise_table` numba), `RockCompressibilityTables` (by ROCKNUM; `evaluate`, `from_deck`), `load_rock_compressibility_tables`.
- `imbibition.py`: `ImbibitionEndpoints` — per-cell imbibition end-points from the `I*` keywords (ISWL, ISOWCR…).

## regions.py — `Regions`
Per-cell int arrays: `pvt_region` (PVTNUM), `saturation_region` (SATNUM), `imbibition_region` (IMBNUM), `equilibrium_region` (EQLNUM), `rock_region` (the array that picks the ROCK record: ROCKNUM with ROCKTAB, else the one ROCKOPTS names, PVTNUM by default), `fluid_in_place_region` (FIPNUM). `from_deck(deck_file, n_cells, use_default, active)`; `group_saturation_cells()` -> `RegionGroups(saturation_regions, imbibition_regions, cell_indices)` (counting sort so each (SATNUM, IMBNUM) pair evaluated once per step). Region 0 = inactive cell in decks.

## equilibrium.py
`DepthTable` (depth→value lookup, used for RSVD/RVVD), `EquilibriumRegion` (datum depth/pressure, WOC/GOC depths + capillary pressures there, RSVD/RVVD tables, accuracy flag), `Equilibrium` (1-based EQLNUM → region; `from_deck` from EQUIL; also `pbvd_tables`/`pdvd_tables`). EQUIL items 7 and 8 are switches: positive takes the region's own RSVD/RVVD (or PBVD/PDVD) table. Consumed by `initialization.py`.

## temperature.py / salinity.py
`TemperatureGradient`, `TemperatureTable` (depth-indexed), `Temperature(default, regions…)` -> `as_cell_array(depths, pvt_region)`, `from_deck` (RTEMP/TEMPVD…). `resolve_salinity`, `load_salinity` (SALINITY molality → ppm).

## faults.py
`Fault(name,i1..k2,face_direction,transmissibility_multiplier)`, `apply_faults(grid, *faults)` / `remove_faults` return new Grids (face lookup by cell pair, `reclassify_faces`, numba `find_faces`).

## transmissibility.py
`ConnectionTransmissibilities(interior, boundary, nnc, unit_system)` NamedTuple. `compute_connection_transmissibilities(grid, perm, ntg, …)`: TPFA harmonic mean of half-transmissibilities `compute_half_transmissibility`, directional MULT arrays (`apply_directional_multipliers`) and MULTFLT (`apply_fault_face_multipliers`), NNC passthrough, boundary half-T. Rock transmissibility multipliers (ROCKTAB) applied separately per step.

## mass.py
`compute_masses(...)` -> `Masses(oil_mass, water_mass, free_gas_mass, dissolved_gas_mass_in_oil, dissolved_gas_mass_in_water, vaporized_oil_mass_in_gas)`.

## state.py — dynamic state
- `ReservoirState(StoreSerializable)`: per-cell `pressure, temperature, oil/water/gas_saturation, solution_gor, oil_bubble_point_pressure, vaporized_oil_gas_ratio, gas_dew_point_pressure, gas_solubility_in_water, water_bubble_point_pressure, oil_mass, water_mass, free_gas_mass, dissolved_gas_mass…, hysteresis`; `evolve`, `validate`, `convert`, `as_dataframe`, `total_gas_mass/total_oil_mass`.
- `Hysteresis`: Killough tracking arrays (max/min water & gas saturations, imbibition flags, reversal saturations) + numba `advance_phase_hysteresis_kernel`.

## workspace.py
`ReservoirWorkspace` (NamedTuple of mutable per-cell primary unknowns: pressure, saturations, Rs, Pb, Rv, Pd, Rsw, Pbw), `HysteresisWorkspace`; `build_reservoir_workspace(state)`, `load_reservoir_state(workspace…)` (snapshot back to immutable state), `load_hysteresis`.

## summary.py (917L)
Summary vectors (`Summary['CompiledBlackOilModel']` implementers): fluid-in-place `FOIP/FOIPL/FOIPG/FGIP/FGIPL/FGIPG/FWIP` + `R*` region versions, average pressure `FPR/FPRH/RPR/RPRH`, pore volume `FPORV/RPORV`, block vectors `BPR/BPORV/BGSAT/BOSAT/BWSAT/BRS/BRV/BOKR/BWKR/BGKR`. Helpers `compute_cell_in_place`, `compute_average_pressure`. `deck.py` (`load_summary_quantities/load_summary_schedule`) maps SUMMARY keywords to these.

## boundary/ (boundary conditions)
- `base.py`: `BoundaryCondition` (unit_system, condition_type), `BoundaryConditionType`, `FluxBasis`.
- `types.py`: `ConstantFluxBoundary` (Neumann; `is_no_flow`), `ConstantPressureBoundary` (Dirichlet), `ProductivityIndexBoundary` (Robin: pressure_boundary + PI).
- `aquifers/`: `CarterTracyAquifer` (1960; infinite or bounded via Bessel series, `AquiferInfluenceTable` from AQUTAB; numba pD & pD'), `FetkovichAquifer` (1971, PI-based recursion); `load_*_from_record(s)` for AQUCT/AQUFETP.
- `conditions.py`: `BoundaryRegion(name, face_positions, condition, face_weights)`, `BoundaryConditions(regions, unit_system)` (`add_region/override/remove_region/get_region/all_no_flow`).
- `aquifers/numerical.py`: numerical aquifers (`AQUNUM` + `AQUCON`) with no solver change. `NumericalAquifers.from_deck(deck_file, dimensions=)` -> `NumericalAquifer(cells=NumericalAquiferCell…, connections=AquiferConnection(lower, upper, face, multiplier, uses_face_area, allow_internal_cells))`; `.apply(grid=, rock=, regions=)` rewrites the aquifer cells (active, volume `area*length`, depth as the centroid z, porosity/permeability/NTG 1, PVT/SAT regions, all six `MULT` set to 0 so no face reaches them) and appends the chain NNCs (`compute_chain_transmissibilities`, halves `2kA/L` in series) and the AQUCON NNCs (numba `compute_reservoir_face_halves` walks the box: reservoir half `2 m k A/d`, dropped when inactive/an aquifer cell/has an active neighbour unless allowed; `compute_connection_transmissibility`) to `Grid.nnc_*` (flow T = Darcy constant x geometric); `.apply_initial_state(state)` sets Sw=1 and `PINIT`. Loaded in `simulation/case.py::from_deck` (cells made active before `Regions.from_deck`, applied after rock, initial state after equilibration; warns on `QUIESC` with a `PINIT`). Summary: `ANQT`/`ANQR`/`ANQP` (`AquiferWaterInflux/Rate/AveragePressure` in `summary.py`, loaded by `AQUIFER_SUMMARY_VECTORS` in `deck.py`) read the cells in `Regions.numerical_aquifer`, and `get_initial_water_volumes` gives the influx its start. `apply` runs one numba kernel, `compute_aquifer_connections`, for every chain link and connection. An aquifer cell gets a square section of its area and its length as its sizes, so a well completed there works from the aquifer's own permeability and sizes. Not done: `MULTREGT` (not in BORES at all).
- `deck.py`: `load_boundary_conditions` (AQUFLUX/AQUCT/AQUFETP/AQUANCON → regions; `resolve_aquancon_connections` weights faces by influx coefficient/area ratio; default aquifer pressure from equilibrium).
- `factories.py`: `make_boundary_region(grid, side, condition)`, `make_boundary_conditions({side: condition})`.
- `compile.py`: `compile_boundary_conditions(bc, reservoir, dtype)` -> `CompiledBoundaryConditions` (static pressure/flux/dirichlet arrays, `CompiledProductivityIndices`, `CompiledAquifers` SoA with region_offsets, face_weights, influence tables, Bessel roots).
- `cache.py`: per-iteration `compute_boundary_cache(...) -> BoundaryCache(pressure_values, flux_values, is_dirichlet, flux_derivatives, aquifer_rate_derivatives)`; per-step `commit_boundary_conditions` advances aquifer recursion. `workspace.py`: `AquiferWorkspace` (origin_time, previous_time, previous_cumulative_influx, previous_boundary_pressure, …), `build_aquifer_workspace`.
- Boundary faces carry a phase: `ConstantFluxBoundary.phase`, `ProductivityIndexBoundary.phase`, `ConstantPressureBoundary.inflow_phase` (default water), compiled to `static_flux_phases`, `productivity_indices.phases`, `static_inflow_phases` (int8 `PHASE_TAGS`, -1 none). `compute_boundary_cache(..., phase_pressures=(n_cells, 3))` reads each face's own phase pressure (aquifers read water); sign is positive into the reservoir, `flux_derivatives` is d flux/d p_owner.
- Rock/pore volume: `Rock.get_transmissibility_multiplier_derivative`, `Rock.has_pressure_dependent_transmissibility`, `Reservoir.compute_pore_volumes_and_derivative(pressure, reference_pore_volumes, out, out_derivative)`. `utils.get_darcy_flow_constant(unit_system)` = radial constant / 2π.
- Tests: `tests/reservoir/boundary/` (deck, cache), `tests/reservoir/` (8).
- `multregt.py`: `MULTREGT`. `build_region_multipliers(deck_file, regions=)` resolves the records (wildcards, last record per pair wins, a region written twice is a same-region record) into one `RegionMultipliers` per region array (sorted key arrays, searched, never a K x K table), kept on `Regions.transmissibility_multipliers` beside `multnum`/`fluxnum`/`opernum`. `apply_region_multipliers` runs in `compute_connection_transmissibilities(regions=)` after MULTX/MULTFLT: a `prange` kernel over interior faces (neighbour = one IJK step, axis from the index step, otherwise the normal's largest component) and a kernel over NNCs. Boundary faces are skipped. `NOAQUNNC`/`NNC` read `Regions.numerical_aquifer`. SCHEDULE-section MULTREGT is not supported.
