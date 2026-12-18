# blackoil/satfunc — relative permeability & capillary pressure (`src/bores/blackoil/satfunc/`)

## Assembly
- `SatFuncTables(relative_permeability: RelativePermeabilityTable, capillary_pressure: CapillaryPressureTable|None)` (attrs; `tables.py`).
- **`SatFunc(tables: {SATNUM → SatFuncTables}, unit_system, hysteresis: HysteresisOptions|None)`** (`regions.py`): `region(n)`, `n_regions`, `resolve(...)` (pairs a cell's SATNUM drainage + IMBNUM imbibition tables when hysteresis on), `get_hysteresis_roles`, `validate(_region_groups)`, `convert`, `from_deck(deck_file, mixing_rule="baker_linear_rule", spacing, min_wetting_relperm, min_non_wetting_relperm, include_capillary_pressure, allow_two_phase, phases, dtype)`.
- `hysteresis.py`: `HysteresisOptions` (from SATOPTS/EHYSTR), `LandParameters`.
- `utils.py` (913L): table building/resampling helpers (saturation grids with cosine/linear spacing).

## relperm/
- `tables.py` (2441L): `RelPermEndpoints`, `SaturationEndpoints` (connate/critical/maximum water, connate/maximum gas, residuals; critical saturations are where the curves stop or start, read by `get_reference_saturation_where_relperm_stops/starts`, not the axis ends; `resolve_connate/maximum_gas_saturation` and `resolve_residual_oil_saturation_gas` add the connate water of a gas-oil table indexed by oil), base **`RelativePermeabilityTable`** (`evaluate`, `derivatives`, `evaluate_with_derivatives`, endpoint getters, wetting phase getters), `TwoPhaseRelPermTable` (PCHIP-backed lookups; SWOF/SGOF), `ThreePhaseRelPermTable` (two 2-phase tables + mixing rule for oil), `DeckSaturationSystems`.
- `models/` analytic: `brooks_corey.py` (2769L, `BrooksCoreyRelPermTable`), `let.py` (3131L, `LETParameters`, `LETThreePhaseRelPermTable`), shared `kernels.py` (`CellRelPerm`, `FlatRelPermInputs`), `derivatives.py` (`WettabilitySystem`), `validation.py`. Analytical derivatives w.r.t. Sw/So/Sg for the Newton Jacobian.
- `mixing_rules.py` (1877L): `@mixing_rule`-registered `MixingRule` objects: `min_rule`, `baker_linear_rule`, `stone_I_rule`, `stone_II_rule`; registry `list_mixing_rules/get_mixing_rule`; analytic partials (`MixingRulePartialDerivatives`, 7 partials) and central-difference fallback; numba-compatible builtin ids (`get_builtin_rule_id`).
- `hysteresis/`: `base.py` `HysteresisRelPermTable` (drainage/imbibition pair plumbing, `ScanInputs`, `BoundingCurves`), models `carlson.py` (non-wetting scanning), `killough/{scaled.py (KilloughRelPermTable), blended.py (with Land trapping)}`, `land.py` (`LandTrapping`), numba `kernels.py` (`scan_relative_permeabilities`, `HistoryArrays`, `CurveSet`, `ScanOutputs`).

## capillary_pressure/
- `tables.py`: base `CapillaryPressureTable`, `TwoPhaseCapillaryPressureTable`, `ThreePhaseCapillaryPressureTable` (SWOF/SGOF Pc columns, PCHIP).
- `models/`: `brooks_corey.py`, `leverett_j.py`, `van_genuchten.py` (each ~1.6–1.8k lines: class + numba kernels + derivatives).
- `hysteresis/`: `base.py` (`HysteresisCapillaryPressureTable`, `CapillaryCurve`), `killough.py`, `curvature.py` (Killough with curvature parameter).

Conventions: `Wettability` from `types`; phase-pair naming `oil_water`, `gas_oil`, `gas_water`; `dpcow_dsw` etc. Epsilons from constants at call time (`SATURATION_EPSILON`, Land/mixing epsilons). Tests: `tests/satfunc/` (15 files).
Consumers: `blackoil/caches/satfunc.py`, `reservoir/rock/model.py` (endpoints), `initialization.py` (capillary inversion).
