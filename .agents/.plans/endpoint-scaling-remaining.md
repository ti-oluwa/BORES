# Remaining end-point scaling, multi-lateral wells phases 5-6, and three initialization findings

Executor plan. Read `AGENTS.md`, `.agents/codemap/README.md`, `.agents/codemap/blackoil/satfunc.md`,
`.agents/codemap/reservoir.md` and `.agents/.plans/endpoint-scaling.md` (semantics table, section 1)
first. Line numbers below were read at commit `7d839d2` and are approximate.

## Rules for the executor
- `AGENTS.md` applies: ruff, line length 99, `make format` before each commit, `:param:`/`:returns:`
  docstrings, the `tests/README.md` layout (one `class Test<Behaviour>` per behaviour,
  parametrize instead of copying, no tests of signatures, imports or `isinstance` of a class's own type).
- Call functions with keyword arguments about 95% of the time. Positional only for one obvious
  argument (`np.asarray(x)`, `len(x)`). This applies to tests too.
- Type every signature with the `bores.types` aliases and their dimension
  (`FloatArray[OneDimension]`, `CellArray`, `IntCellArray`, `Number`, `Boolean`, ...). Use
  `typing.Any` only where a value really can be anything.
- Each phase is one commit (two at most: feature then docs), with the named suite green before
  committing. Commit messages follow the existing style (`feat(satfunc): ...`). No
  `Co-Authored-By` or "generated with" lines.
- Performance: no per-cell Python loops. Per-call work is numba kernels or whole-array numpy.
  Anything per group that does not change between steps is built once (in `for_groups` or the
  builder), never per call. Reuse `ScalingScratch`. A value that is not scaled stays a Python
  scalar (or a length-1 array read with `element_at`/`value_at`), so the unscaled path compiles
  and runs as it does today.
- After editing an `inline="always"` numba function, clear stale caches
  (`find src -name '*.nbi' -o -name '*.nbc' | xargs rm -f`) before running tests.
- Update the codemap file of every package whose public shape changes, in the same commit.

---

# Section A: end-point scaling not done yet

## A1. Parametric models take each cell's saturation end-points (and the SWL/SWCR fix)

**Eclipse semantics.** Eclipse has no parametric curves; the design in
`endpoint-scaling.md` section 1 ("Analytical tables") is the contract and stays:
- Relative permeability models: `swc <- SWCR`, `sorw <- SOWCR`, `sorg <- SOGCR`, `sgr <- SGCR`.
- Capillary pressure models: `swc <- SWLPC` (which already defaults to `SWL`), `sgr <- SGLPC`
  (defaults to `SGL`), `sorw <- SOWCR`, `sorg <- SOGCR`.
- No axis map is applied to a parametric curve (its end-points are its parameters, so mapping
  would scale twice).

**What is wrong today.**
- `simulation/workspace.py` ~174-180 passes `rock.irreducible_water_saturation` (SWCR),
  `residual_*` as loose kwargs through `compute_physics_cache` -> `compute_satfunc_cache`
  (`blackoil/caches/satfunc.py` ~159-162, ~303-310) to every table, relperm and Pc alike, and
  always, even when `build_endpoint_scaling` returned `None` (scaling off).
- `initialization.py` passes `rock.connate_water_saturation` (SWL) as `irreducible_water_saturation`
  to the Pc model (`get_saturations_from_capillary_pressure` ~688-698 and ~816-823,
  `compute_initial_capillary_pressures` ~2224-2227, the gas-water center point ~1497-1506). So
  the initial Pc and the simulator's Pc are different curves when SWCR != SWL.
- `endpoints.warn_on_unscaled_tables` warns for every parametric region.

**Change.**
1. `blackoil/satfunc/endpoints.py`:
   - `get_relperm_overrides(*, endpoints: CellEndpoints) -> dict[str, FloatArray[OneDimension]]`
     returns `irreducible_water_saturation=endpoints.critical_water`,
     `residual_oil_saturation_water=endpoints.critical_oil_water`,
     `residual_oil_saturation_gas=endpoints.critical_oil_gas`,
     `residual_gas_saturation=endpoints.critical_gas`. Arrays are passed through (length n or 1),
     never copied.
   - `get_capillary_overrides(*, endpoints: CellEndpoints) -> dict[str, FloatArray[OneDimension]]`
     with `capillary_connate_water`, `critical_oil_water`, `critical_oil_gas`,
     `capillary_connate_gas` under the same four names.
   - `GroupedEndpoints` gains `relperm_overrides: tuple[dict[str, FloatArray[OneDimension]] | None, ...]`
     and `capillary_overrides: tuple[...]`, built once in `EndpointScaling.for_groups` for the
     groups whose table is not `is_scalable` (`None` otherwise, and `None` when the group's
     drainage end-points are `None`). Nothing is built per call.
   - `warn_on_unscaled_tables` is deleted in A3 (when hysteresis built on parametric curves is
     scaled too). In A1 it narrows to hysteresis tables whose `has_tabular_curves()` is false.
     A1 adds `warn_on_inapplicable_keywords(*, endpoints: CellEndpoints, tables: dict[int, RelativePermeabilityTable], saturation_region: IntCellArray) -> None`:
     one `UserWarning` per parametric region listing which of `SWU`, `SGU`, `SWL` (when it
     differs from `SWCR`; a parametric relperm has one water end-point), `KRWR`, `KRORW`,
     `KRORG`, `KRGR`, `PCW`, `PCG` differ from the default there, with the cell count. Vectorised:
     one `np.isnan`/compare per keyword over the region's cells, gathered with
     `iterate_regions` once at build time.
2. `blackoil/caches/satfunc.py` `compute_satfunc_cache`: delete the four loose kwargs
   (`irreducible_water_saturation`, `residual_oil_saturation_water`,
   `residual_oil_saturation_gas`, `residual_gas_saturation`) and their `state_kwargs` lines.
   For a group with overrides, spread `endpoints.relperm_overrides[group]` into the relperm
   call and `endpoints.capillary_overrides[group]` into the Pc call (replacing
   `get_scaling_kwargs`'s empty dict for non-scalable tables). Delete the same four kwargs from
   `blackoil/caches/physics.py` `compute_physics_cache` and from the `workspace.py` call.
   Grep `tests/` for the removed kwargs and update the callers.
3. `initialization.py`:
   - `get_saturations_from_capillary_pressure`: drop `residual_oil_saturation_water`,
     `residual_oil_saturation_gas`, `residual_gas_saturation` params. Keep
     `connate_water_saturation` (the saturation grid starts there). `endpoint_arguments`
     becomes `get_capillary_overrides(endpoints=scaling.select(cells).repeat(saturation_samples))`
     for a non-scalable table and `{}` when `scaling is None` (the model's own parameters). The
     distinct-curve key (`index_unique_endpoints`) is `connate_water_saturation` plus the four
     override arrays broadcast to `(n,)` (`np.broadcast_to`, no copy) plus, for a scalable table,
     `CAPILLARY_SCALING_FIELDS` as today. The `overlapping` re-evaluation (~813) uses the same
     helper on `scaling.select(overlapping)`.
   - Replace `isinstance(capillary_pressure, ThreePhaseCapillaryPressureTable)` (~656, ~2240)
     with `is_scalable(capillary_pressure)`.
   - `initialize_center_point_equilibrium`, `initialize_equilibrium_arrays`
     (`initialization_kwargs` ~1937-1955) and the subdivision helpers stop forwarding
     `residual_*`; `initialize_gas_water_center_point_equilibrium` gains
     `scaling: CellEndpoints | None = None` and uses the same overrides (its `**kwargs` swallows
     `scaling` today; make it explicit).
   - `compute_initial_capillary_pressures` (~2206-2245): overrides from
     `endpoint_scaling.select(mask)` through the same helper; no rock arrays.
4. Codemap `blackoil/satfunc.md`: replace "parametric models beyond their saturation
   parameters" with what A1 does.

**Edge cases.** `endpoint_scaling is None`: parametric models use their own parameters (a
behaviour change only for a Rock built with `endpoint_scaling=False`, which now really turns
scaling off; say so in the commit body). A model constructed with `None` saturations and no
overrides still raises `ValidationError` from `resolve_endpoint_saturations`, as today.

**Tests** (`make test-blackoil`, `make test-core` for initialization).
- `tests/blackoil/satfunc/test_endpoints.py::TestParametricOverrides`: parametrize over
  `BrooksCoreyRelPermTable`, `LETThreePhaseRelPermTable`, and the three Pc models; evaluating
  through `compute_satfunc_cache` with a group whose end-points set SWCR=0.25, SWL=0.15 equals
  calling the model with `irreducible_water_saturation=0.25` (relperm) and `=0.15` (Pc) to
  `rtol=1e-12`. Discriminates the SWL/SWCR swap (the two differ).
- `tests/blackoil/caches/test_satfunc.py::TestScalingOffLeavesParametricAlone`: a Rock with
  `endpoint_scaling=False` and SWCR far from the model's gives the model's own curve.
- `tests/test_initialization.py::TestParametricCapillaryMatchesSimulator`: a column with a
  Brooks-Corey Pc and SWCR != SWL; the initial `compute_satfunc_cache` Pcow equals the
  equilibrium target `Po - Pw` inside the transition zone (`rtol=1e-8`). Fails on today's code.
- `TestInapplicableKeywordWarning`: parametrize over `SWU`, `KRWR`, `PCW`; one warning naming
  the keyword and the region, none when the arrays are at their defaults.

## A2. Parametric models take each cell's KRW, KRO and KRG

**Eclipse semantics.** Two-point vertical scaling: the curve reaches `KRW` at its maximum
saturation, `KRO` at connate water with no gas, `KRG` at its maximum. For a Corey or LET curve,
`kr = kr_max * f(Se)`, so this is exactly replacing `kr_max` per cell. The three-point keywords
(`KRWR`, `KRORW`, `KRORG`, `KRGR`) have no counterpart in a parametric curve: warned by A1.

**Change.**
- `relperm/models/brooks_corey.py` and `relperm/models/let.py`: the `_loop`/`_cell` kernels and
  the `*_and_derivatives` kernels read `maximum_water_relperm`, `maximum_oil_relperm` and
  `maximum_gas_relperm` with `value_at(value=..., index=i)` (`satfunc/utils.py` ~479, already
  numba-overloaded), so a Python float compiles to today's code and an array is read per cell.
  The mixing rule's `kr_max` gets the same per-cell value (it is `maximum_oil_relperm`).
  Public wrappers widen the three params to `Number | FloatArray[OneDimension]`.
- Models' `evaluate`/`derivatives`/`evaluate_with_derivatives` accept
  `maximum_water_relperm`/`maximum_oil_relperm`/`maximum_gas_relperm` overrides (`None` = own),
  resolved next to `resolve_endpoint_saturations` (add a `resolve_endpoint_relperms` method in
  each model; keyword calls).
- `get_relperm_overrides` adds the three keys only when the cell array is not all NaN, filled
  once at `for_groups` time as `np.where(np.isnan(KRW), model_value, KRW)` (collapsed to length
  1 if uniform).
- Grep every caller of the models' derivative kernels (`relperm/models/derivatives.py`,
  hysteresis `kernels.py`) and keep them compiling with scalars.

**Edge cases.** `KRO` > 1 or < 0 is already rejected by `Rock`. A per-cell max of 0 gives
`kr = 0` and zero slope (no division).

**Tests** (`make test-blackoil`).
- `tests/blackoil/satfunc/relperm/test_models.py::TestPerCellRelpermMaxima`: parametrize over
  model x phase; an array of maxima gives `kr` equal, cell by cell, to separate scalar-maximum
  models (`rtol=1e-12`), and a central finite difference (h=1e-6) of all nine partials matches
  the analytic ones (`atol=1e-6`) at random interior saturations.
- `TestScalarMaximaUnchanged`: scalar maxima give `np.array_equal` results before/after (record
  a golden array in the test from a fixed seed before editing the kernels).

## A3. Parametric hysteresis curves take the drainage and imbibition end-points

**Semantics** (as phase 6 of `endpoint-scaling.md`): a parametric drainage curve takes the
drainage overrides (A1/A2 mapping of `drainage` end-points), a parametric imbibition curve takes
the same mapping of the imbibition end-points (`ISWCR`, `ISOWCR`, `ISOGCR`, `ISGCR`, `IKRW`...).
An `I*` a cell does not give is the imbibition table's own (already so in
`resolve_imbibition_endpoints`). Land's `C` is recomputed per cell from the drainage `S_max`
and the imbibition critical saturation, as for tabulated curves.

**Change.**
- `relperm/hysteresis/base.py` `get_imbibition_kwargs` (~416): gains
  `imbibition_overrides: dict[str, FloatArray[OneDimension]] | None`; for a parametric
  imbibition table it returns those (instead of dropping the drainage residuals), else as today.
  The drainage parametric table gets the drainage overrides.
- `HysteresisRelPermTable.evaluate`/`derivatives`/`evaluate_with_derivatives` accept
  `endpoints=`/`imbibition_endpoints=` when `has_tabular_curves()` is false too; derive the
  overrides there with the A1 helpers (called once per call, two dict builds, no array work).
  Land per cell: reuse `land.trap_scanning_saturation` with the per-cell arrays (it already reads
  them through `element_at`).
- Pc: `capillary_pressure/hysteresis/base.py` `query_*_curve` forwards capillary overrides of
  each frame to a parametric curve.
- `endpoints.is_scalable` returns true for every hysteresis table; delete
  `warn_on_unscaled_tables` and its call sites in `build_endpoint_scaling`. The UserWarning
  "parametric models ... are not scaled" is gone.
- `GroupedEndpoints` overrides for hysteresis groups: build both frames' dicts in `for_groups`.

**Tests** (`make test-blackoil`).
- `tests/blackoil/satfunc/relperm/hysteresis/` `TestScaledParametricHysteresis`: parametrize over
  Killough, blended Killough and Carlson on Brooks-Corey curves: no reversal equals the
  overridden drainage model; a reversal with imbibition end-points equal to the model's own
  equals the unscaled model; Land trapped Sg at a reversal from SGU equals the cell's `ISGCR`;
  finite-difference slopes match (`atol=1e-6`).
- `tests/blackoil/satfunc/test_endpoints.py::TestNoParametricWarning`: building scaling for a
  parametric region raises no `UserWarning` (`warnings.simplefilter("error")`).

## A4. Two-phase tables scale, gas-water capillary pressure included

**Eclipse semantics.**
- `PCW` is "the maximum water capillary pressure", oil-water or, in a gas-water run, gas-water.
  So `Pcgw` is a function of water saturation, mapped two-point from the cell's
  `(SWLPC or SWL, SWU)` onto the table's `(SWL_t, SWU_t)` and scaled vertically by `PCW / Pc_t,max`.
  (Fairly sure for E100 `SWFN`-based gas-water; for `SGWFN` (E300) this is the most defensible
  reading, since its Pc is the water-gas pressure.)
- Gas-water relperm (rows of the semantics table): krw on `Sw` with `(SWCR, 1-SGCR, SWU)`; krg
  on `Sg` with `(SGCR, 1-SWCR, SGU)`; vertical `KRW/KRWR` and `KRG/KRGR`.
- Two-phase oil-water and gas-oil tables (a deck with two phases) scale exactly as the
  corresponding halves of a three-phase table; today `is_scalable` is false for
  `TwoPhaseRelPermTable`/`TwoPhaseCapillaryPressureTable`, so those decks are not scaled and
  wrongly warned as "parametric".
- CO2STOR (`aqueous_slot="oil"`, table from `SGOF`): treated as gas-water (brine is the water
  frame). State this in the docstring.

**Change.**
- `blackoil/satfunc/scaling.py`: add `GAS_WATER_WATER = 6`, `GAS_WATER_GAS = 7`,
  `GAS_WATER_PC = 8` and their branches in `get_curve_points` (lo/mid/hi as above; Pc:
  `(capillary_connate_water, nan, maximum_water)`), `scale_relperm` (`GAS_WATER_WATER` reads
  `maximum_water_relperm`/`water_relperm_at_critical_oil`; `GAS_WATER_GAS` the gas pair; the
  "mid" value for GW krw is at `1-SGCR`, document that `KRWR` means kr at the critical
  non-wetting saturation), `scale_capillary_pressure` (`GAS_WATER_PC` reads
  `maximum_oil_water_capillary_pressure`). `map_to_table_axis` needs no change: the own phase is
  `Sw` for `GAS_WATER_WATER`/`GAS_WATER_PC` and `Sg` for `GAS_WATER_GAS`, queried at that
  saturation; a Sg-axis table is `axis_is_own=False`, `complement=1.0`.
- `relperm/scaled.py`: `query_scaled_gas_water_system(table, water_saturation, *, endpoints, scratch, derivative)`
  on the model of `query_scaled_oil_water_system`, returning `(krw, krg)` or their `Sw`
  derivatives. `relperm/tables.py`: `query_gas_water_system(...)` dispatching like
  `query_oil_water_system`. `TwoPhaseRelPermTable.evaluate`/`derivatives` gain
  `endpoints: CellEndpoints | None = None, scratch: ScalingScratch | None = None` and route OW
  through `query_oil_water_system`, GO through `query_gas_oil_system` (per-cell `SWL`), GW
  through the new helper, only when `endpoints is not None` (unscaled path untouched).
  Derivatives w.r.t. `Sg` for GW are `-d/dSw`.
- Verify the table end-point accessors (`get_critical_water_saturation`,
  `get_maximum_water_saturation`, ...) on a gas-water `TwoPhaseRelPermTable` give water-frame
  values (`SWL_t = 1 - max Sg axis`, `SWCR_t = 1 - Sg where krw starts`...). Add the GW branch to
  each accessor if not.
- `capillary_pressure/scaled.py`: `query_scaled_gas_water_capillary_pressure(table, water_saturation, *, endpoints, scratch, derivative)`:
  `curve_id=GAS_WATER_PC`, `low = 1 - reference[-1]`, `high = 1 - reference[0]` (Sg axis),
  `axis_is_own=False`, `complement=1.0`. Cache `float(np.max(np.abs(table.capillary_pressure)))`
  on the table (private `init=False` field set in `__attrs_post_init__`) instead of recomputing
  it in `scale_curve` on every call (applies to the existing two curves too).
- `TwoPhaseCapillaryPressureTable.evaluate`/`derivatives` take `endpoints`/`scratch` and route
  OW/GO/GW to the scaled queries when given; `dpcgw_dsg = -dPcgw/dSw`.
- `endpoints.is_scalable`: true for `TwoPhaseRelPermTable` and `TwoPhaseCapillaryPressureTable`.
- `endpoints.get_table_saturations`: correct for GW tables after the accessor check.
- `initialization.py` `initialize_gas_water_center_point_equilibrium` `build_curves`: pass
  `endpoints=scaling.select(cells).repeat(saturation_samples)` and a scratch as the three-phase
  path does, and key distinct curves on `CAPILLARY_SCALING_FIELDS`.
- Codemap `blackoil/satfunc.md`: remove "gas-water Pc" from "Not scaled yet".

**Edge cases.** GW tables have no oil: `SOWCR`/`SOGCR` are unused and must not trip the
`SWL + SOWCR >= 1` check for a GW region (skip that check where the region's table is GW). A
cell with `SWU - SWLPC <= RANGE_EPSILON` steps (existing `map_saturation` behaviour).

**Tests** (`make test-blackoil`, `make test-integration`).
- `tests/blackoil/satfunc/capillary_pressure/test_scaled.py::TestGasWaterScaling`: hand value
  (table Sg in [0, 0.8], SWL_t=0.2; cell SWL=0.3, SWU=1.0, PCW=2*max: Sw=0.65 maps to table
  Sw=0.6, Sg_axis=0.4, Pc doubled); finite-difference `dpcgw_dsg` (`atol=1e-6`);
  table-own end-points equal unscaled within `1e-12`.
- `tests/blackoil/satfunc/relperm/test_scaled.py::TestTwoPhaseScaling`: parametrize over
  system in (OW, GO, GW) x two/three-point x with/without vertical keywords: finite-difference
  check of every nonzero partial; identity end-points equal `endpoints=None`.
- `tests/integration/test_gas_water_model.py::TestScaledGasWaterInitialization`: a GW deck with
  `ENDSCALE`, `SWL` and `PCW` arrays: the initial `gas_water_capillary_pressure` from the cache
  equals the equilibrium target `Pg - Pw` in the transition zone (`rtol=1e-8`).

## A5. SWATINIT

**Eclipse semantics** (Technical Description, "Saturation table scaling", SWATINIT).
- `SWATINIT` (PROPS, per cell) is the initial water saturation to honour. It does not need
  `ENDSCALE`. After equilibration, each cell's oil-water Pc curve is rescaled vertically so that
  the cell's equilibrium Pc `P_target = Po(z) - Pw(z)` at the cell centre is reached at
  `Sw = SWATINIT`: `PCW_cell = P_target * Pc_t,max / Pc_t(a(SWATINIT))`, where `a` is the cell's
  horizontal map (SWLPC..SWU) and `Pc_t,max` the table maximum. The cell then holds
  `Sw = SWATINIT`, and the simulator uses that `PCW` from the first step, so the state is in
  equilibrium.
- Not honoured (the cell keeps its equilibrated `Sw`, `PCW` unchanged), counted and warned:
  `P_target <= 0` (at or below the free water level; Eclipse leaves those cells water-filled);
  `Pc_t(a(SWATINIT)) <= 0` (Sw on the flat/zero part of the curve, the factor is undefined);
  no capillary pressure table for the cell's region; a parametric Pc model (deliberate limit,
  warned; Eclipse has no parametric Pc).
- `SWATINIT <= SWL` (or `SWLPC`): Eclipse resets the cell's `SWL` (and, being the Pc start,
  `SWLPC`) to `SWATINIT` so the value is reachable; then `Pc_t(a(SWATINIT)) = Pc_t,max` and
  `PCW = P_target`. Unsure whether Eclipse moves `SWCR` too; the most defensible choice is to
  move only `SWL`/`SWLPC` and clamp `SWCR` up to the new `SWL` only if it falls below (existing
  clamp rule).
- Capping: `PPCWMAX` (per SATNUM: max PCW, and `YES/NO` whether to then move Sw to the capped
  curve). Parse it; when a computed `PCW` exceeds the cap, use the cap and, with `YES`, set the
  cell's `Sw` by inverting the capped curve at `P_target` (cell no longer at SWATINIT, warned
  with the count); with `NO`, keep `Sw = SWATINIT` and accept the disequilibrium (warned). The
  default with no `PPCWMAX` is no cap.
- Gas cap cells: `P_target` is still `Po - Pw` against the continuous oil column (already
  computed as `target_pcow`), so the same formula applies; afterwards `Sg = min(Sg, 1 - Sw)`
  so SWATINIT wins over the gas-oil inversion where they overlap. This is the defensible
  choice; flag it in the docstring.
- Gas-water runs: the same with `Pcgw` and `P_target = Pg - Pw`, writing `PCW` (A4 semantics).
- Explicit initial state (no `EQUIL`): `SWATINIT` is ignored with a warning (Eclipse uses it
  only with equilibration).

**Data flow.**
1. Deck: `deck/keywords/props.py` `SWATINIT = ArrayKeyword("SWATINIT", default_value=nan)` (use
   `endpoint_array`), `PPCWMAX` as a `TableKeyword` (`maximum_capillary_pressure`, `modify_saturation`
   str default `"NO"`), exported from `deck/keywords/__init__.py`, `deck/__init__.py`,
   `deck/file.py`, and listed in `docs/deck-keyword-map.md`.
2. Rock: `reservoir/rock/model.py` gains `initial_water_saturation: CellArray | None = None`
   (SWATINIT) and `maximum_capillary_pressure_caps: dict[Integer, tuple[Number, Boolean]] | None`
   (PPCWMAX by SATNUM); `from_deck` reads them (no `ENDSCALE` needed), `convert` converts the cap
   pressure, validation: SWATINIT in [0, 1] where finite.
3. Equilibrium: add `oil_water_capillary_target: CellArray` to `EquilibriumArrays`
   (`initialization.py` ~77): `Po - Pw` at the cell's depth, `NaN` where the region has no water
   profile. `initialize_center_point_equilibrium` fills it from the `target_pcow` it already
   computes (return it in `CapillarySaturations`), the GW initializer with `Pg - Pw`, the sharp
   contact path with `NaN`. Subdivision averaging uses `SAMPLE_WEIGHTS` (the target is linear in
   depth, so the plain mean of symmetric samples is the centre value).
4. New `initialization.py` function
   `scale_capillary_pressure_to_initial_water(*, initial_water_saturation: CellArray, capillary_target: CellArray, water_saturation: CellArray, gas_saturation: CellArray, endpoint_scaling: EndpointScaling | None, satfunc: SatFunc, saturation_region: IntCellArray, rock: Rock, dtype: npt.DTypeLike) -> InitialWaterScaling`
   (NamedTuple: `water_saturation`, `gas_saturation`, `maximum_water_capillary_pressure: CellArray`
   (NaN where unchanged), `connate_water_saturation: CellArray | None` (moved SWL, NaN where
   unchanged), `honoured: BooleanCellArray`). Per SATNUM group (`iterate_regions`), vectorised:
   read `Pc_t(a(SWATINIT))` with the scaled query and a copy of the end-points whose `PCW` is
   NaN (factor 1), compute `PCW` as above with `np.divide(..., where=...)`, apply caps with
   `np.minimum`, and for `PPCWMAX YES` cells invert with `invert_curves_per_cell`. No per-cell
   Python loop. Without `endpoint_scaling`, build table-own end-points with
   `get_table_endpoints` for the group (length-1 arrays) and select the honoured cells.
5. `initialize_reservoir_state` keeps its signature and return type; it reads
   `reservoir.rock.initial_water_saturation`, calls the function after
   `initialize_equilibrium_arrays`, and uses the adjusted saturations. To hand the new `PCW`
   and `SWL` to the simulator, add a public
   `initialize_state_and_rock(...) -> tuple[ReservoirState, Rock]` (same keywords) that wraps
   `initialize_reservoir_state` and also returns the rock with `endpoint_values` updated
   (`attrs.evolve(rock, endpoint_values=..., connate_water_saturation=..., capillary_connate_water_saturation=...)`,
   merging with existing `PCW` where unchanged, and `endpoint_scaling=True` when anything
   changed). `initialize_reservoir_state` called directly with a SWATINIT rock warns that the
   `PCW` it found is only kept by `initialize_state_and_rock`. `load_case` (`simulation/case.py` ~963)
   calls `initialize_state_and_rock` and rebuilds `Reservoir(grid=grid, rock=rock, regions=regions)` with the
   returned rock before building the case, so `build_simulation_workspace` ->
   `build_endpoint_scaling` sees the new `PCW` (no second code path).
6. Codemap: `initialization.md`, `reservoir.md`, `deck.md`, `blackoil/satfunc.md`.

**Tests** (`make test-core`, `make test-reservoir`, `make test-simulation`).
- `tests/test_initialization.py::TestSwatinitHonoured`: one column, tabulated Pc, SWATINIT
  set in the transition zone and above it; after `initialize_state_and_rock`, Sw equals SWATINIT
  (`atol=1e-10`) in honoured cells and the cache Pcow (built from the returned rock) equals
  `Po - Pw` there (`rtol=1e-8`).
- `TestSwatinitNotHonoured`: parametrize over below-FWL, flat-Pc, no-Pc-table, parametric-Pc;
  Sw equals the equilibrium value and one warning with the count.
- `TestSwatinitBelowConnate`: SWATINIT < SWL moves SWL, Sw = SWATINIT, `PCW = P_target`.
- `TestPpcwmax`: parametrize over `YES`/`NO`; capped PCW; Sw moved or kept as specified.
- `TestSwatinitGasCap`: gas-cap cell with SWATINIT: Sw honoured and `Sw + Sg <= 1`.
- `tests/reservoir/rock/test_model.py::TestSwatinitLoads`: SWATINIT and PPCWMAX read and the
  cap converted between units.
- `tests/simulation/test_case.py::TestSwatinitCaseStartsInEquilibrium`: a small deck with
  SWATINIT loads; the first-step cache Pcow equals the target in honoured cells.

## A6. JFUNC, and Leverett-J with each cell's porosity and permeability

**Eclipse semantics** (JFUNC, GRID section; with JFUNC the SWOF/SGOF Pc column holds the
dimensionless J).
- `JFUNC item1 item2 item3 item4 item5 item6`: item 1 `WATER`, `GAS` or `BOTH` (default `BOTH`)
  says which curves are J-functions; item 2 oil-water surface tension, item 3 gas-oil surface
  tension (dyne/cm; required for the curves item 1 selects); items 4/5 `alpha`/`beta` exponents
  (default 0.5/0.5); item 6 permeability direction `XY` (default), `X`, `Y`, `Z`.
- `Pc(Sw) = J(Sw) * sigma * U * phi^beta / K^alpha`, with `K` in mD and `U` the unit constant:
  0.318316 (METRIC, bar), 4.61678 (FIELD, psi), 0.314153 (LAB atm) (derive LAB and any other from
  the METRIC constant and the unit table instead of hard-coding). `XY` is the arithmetic mean
  `(PERMX + PERMY) / 2` (OPM's reading; the manual's wording is ambiguous, so state it).
- Gas-water runs: the gas-water Pc uses item 2 (water surface tension).
- Interaction with `PCW`/`PCG`: unclear in the manual. Most defensible: a cell's `PCW` (`PCG`),
  if given, replaces the J-derived height in that cell, warned with the count. SWATINIT (A5)
  then overrides the result in the cells it honours.
- `phi = 0` or `K = 0` cell: `Pc = 0` (inactive or no pore space), no error.

**Change** (no kernel change: a J-function is a per-cell vertical Pc factor, which `PCW`/`PCG`
already are).
1. Deck: `deck/keywords/grid.py` `JFUNC` as a `RecordKeyword` with the six items; exports and
   `docs/deck-keyword-map.md`.
2. `reservoir/rock/model.py`: `from_deck` reads JFUNC into a new attrs
   `JFunctionScaling(curves: Literal["water", "gas", "both"], oil_water_surface_tension: Number | None, gas_oil_surface_tension: Number | None, alpha: Number, beta: Number, direction: Literal["xy", "x", "y", "z"])`
   (new `reservoir/rock/jfunction.py`), stored as `Rock.j_function: JFunctionScaling | None`.
   Unit-free apart from the constant, so `convert` passes it through.
3. `blackoil/satfunc/endpoints.py` `build_endpoint_scaling`: when `rock.j_function` is set,
   compute per cell (whole-array numpy, in the rock's unit system):
   `factor = sigma * U * porosity**beta / permeability**alpha` (zero where either is zero),
   and set `maximum_oil_water_capillary_pressure = J_t,max * factor` where the deck gave no
   `PCW` (NaN), similarly `PCG` with the gas-oil table's `J_t,max`. `J_t,max` per SATNUM from the
   cached table maximum (A4), gathered with `gather_by_region`. Uniform rock collapses to
   length 1 (`collapse`). `endpoint_scaling` becomes on whenever JFUNC is given, even without
   `ENDSCALE`. SI permeability (m^2) converts to mD first.
4. Parametric `LeverettJCapillaryPressureTable`: per-cell `porosity`/`permeability` overrides
   already exist in its `evaluate*`. `GroupedEndpoints` gets `rock_overrides` per group (built
   once in `for_groups` from the rock's porosity and the mean permeability the model expects,
   length 1 when uniform), and `compute_satfunc_cache` spreads them into the Pc call for a
   Leverett-J table. Initialization: `get_saturations_from_capillary_pressure` adds them to the
   override dict and to the distinct-curve key. `EndpointScaling` gains
   `porosity: FloatArray[OneDimension] | None` and `permeability: FloatArray[OneDimension] | None`
   (collapsed), set by `build_endpoint_scaling` when any region's Pc is Leverett-J.
5. Codemap: `reservoir.md`, `deck.md`, `blackoil/satfunc.md` (remove JFUNC from not-scaled).

**Tests** (`make test-blackoil`, `make test-reservoir`, `make test-deck`).
- `tests/blackoil/satfunc/test_endpoints.py::TestJFunctionHeights`: hand value in FIELD and
  METRIC (J_t,max=1, sigma=30, phi=0.2, K=100 mD -> `30 * U * sqrt(0.002)`); parametrize over
  direction (X, Y, Z, XY with PERMX != PERMY, which discriminates mean choices) and curves
  (WATER leaves PCG NaN, GAS leaves PCW NaN); a given `PCW` wins and warns.
- `TestJFunctionUnitsAgree`: the same deck in METRIC and FIELD gives the same Pc after
  conversion (`rtol=1e-6`).
- `tests/blackoil/caches/test_satfunc.py::TestLeverettJPerCellRock`: two cells with different
  porosity/permeability give the Pc of two scalar-parameter models (`rtol=1e-12`).
- `tests/deck/keywords/` `TestJfuncParses`: defaults and all six items.

---

# Section B: open items

## B1. Multi-lateral wells phase 5: by-segment derivatives for trees

**Current.** `wells/resolution/derivatives.py` `differentiate_pressures_by_segment` (~643) plans
with `plan_connection_walk` (a chain), probes one connection (`order[below_count - 1]`), keeps
`dq_running[step] = dq_running[step - 1] + dq_segment[step]`, and fills `dpc_dq` with the
`min(row, column)` rule. The dispatch at ~1977 (`separable = ... and branch_numbers.shape[0] == 0`)
sends trees to the dense `differentiate_pressures`.

**Design** (keeps 6 rate walks, not 6 per tip).
- Plan with `plan_tree_walk(..., branches=workspace.branches)` (`wells/hydraulics/base.py` ~1064).
  Size every per-step buffer by the plan's step count `count + J` (J = laterals, each junction
  splits one parent segment), and the `segments` scratch in `wells/workspace.py` ~421 becomes
  `11 * (count + max_laterals)` where `max_laterals` comes from the compiled branch arrays.
- `parent_step[step]`: the step whose `end_nodes` equals `previous_indices[step]` (-1 for the
  first step of each side of the reference). Build with a node->step array in one pass.
- Tips: steps no other step names as parent, below the reference. Shift every tip's rate at
  once in a pass (each tip by its own `get_step`), so a below-reference segment's carried rate
  changes by the sum `D[step]` of the shifts of the tips in its subtree (accumulate tips -> root
  over `parent_step` in reverse step order), and an above-reference segment (still a chain:
  junctions above the reference raise) by the sum over all tips, sign as `get_flow_magnitudes`
  gives it. `dq_segment[phase, step] = (drop_forward - drop_backward) / D[step]`.
- `dq_running[phase, step] = dq_running[phase, parent_step] + dq_segment[phase, step]`
  (`dq_segment` alone where `parent_step < 0`).
- `dpc_dq[row, source]`, both below the reference: `dq_running` at the deepest step shared by
  the root paths of `row` and `source` (their lowest common ancestor), 0 if none. Compute per
  source: mark its path (bool scratch of size steps), then walk each row's path up to the first
  marked step. O(n * n * depth), numba, no allocation (scratch carved from `segments`).
  Above/below cross terms keep today's rules. Junction nodes are not rows or columns
  (they are not connections).
- Fluid derivatives (the `dx` walks) are per segment and need no tree change beyond iterating
  steps whose end node is a connection.
- Drop `branch_numbers.shape[0] == 0` from `separable`.

**Edge cases.** A zero-rate lateral (shift still defined via `get_step(value=0)`); a lateral with
one connection (tip = its only step); crossflow (signs come from the walk, unchanged).

**Tests** (`make test-wells`).
- `tests/wells/resolution/test_derivatives.py::TestTreeBySegmentMatchesDense`: parametrize over
  Y-well, fishbone (3 laterals off the main bore), lateral-off-lateral, crossflowing lateral,
  and each correlation kind that is separable; by-segment `dpc_dq`, `dpc_dx`, `dpc_dbhp` equal
  the dense results (`rtol=1e-5`), and both match a central finite difference of the walk.
- `TestSingleBoreUnchanged`: a chain gives `np.array_equal` results to before (golden arrays
  recorded in the test before editing).
- `TestWalkCount`: a 10-lateral fishbone runs 6 rate walks + 3 fluid walks (count calls of a
  wrapped `evaluate`).

## B2. Multi-lateral wells phase 6: deck laterals through `apply_well_segments`

**Eclipse semantics (WELSEGS/COMPSEGS).** Segment lengths (`INC`: per segment; `ABS`: the
tubing length of the range's last segment from the zero point) and depths form one tubing-length
frame for every branch: a lateral's lengths continue from its junction. A branch's first segment
has its outlet on the parent branch; that outlet's node is the junction. `COMPSEGS` items
`start_length`/`end_length` are in the same frame, and item `branch` names the branch.

**Change** (`wells/deck.py` ~596).
1. Build `node_md`/`node_tvd` for all branches in one topological pass over every `WELSEGS`
   detail (not only `branch == 1`); a detail whose outlet is unresolved waits; no progress ->
   `ValidationError` naming the segments (missing outlet or a cycle).
2. Per branch b > 1: `parent_branch` = branch of the outlet segment of b's first segment;
   `junction_measured_depth = node_md[outlet]`; trajectory stations = the junction node then
   b's nodes, sorted by MD, `x = y = 0` (as the main bore today).
3. COMPSEGS: drop the `NotSupportedError` for branch != 1; set `Perforation.branch=b` with
   `top_md`/`bottom_md` from the record; match to COMPDAT by `(i, j, k)` as today.
4. Build `WellLateral(branch=..., parent_branch=..., junction_measured_depth=..., trajectory=...)`
   (keywords) and `attrs.evolve(well, trajectory=main, perforations=..., laterals=tuple(...))`,
   then `well.validate_branches()`.
5. Still raise `NotSupportedError` (existing): junction above the reference MD (from
   `compile_well_system`), `segment_number` override, defaulted lengths, `DF` flow model.
6. Update `.agents/codemap/wells.md`, `wells/hydraulics.md` and the plan's status.

**Tests** (`make test-wells`, `make test-deck`).
- `tests/wells/test_deck.py::TestDeckLaterals`: parametrize over `INC` and `ABS`, out-of-order
  records, a lateral off a lateral: branch numbers, parents, junction MD/TVD and perforation
  branches as hand-computed; deck -> compile -> decompile keeps them.
- `TestDeckLateralErrors`: missing outlet and a cycle raise `ValidationError`.
- `TestDeckLateralWalk`: a Y-well deck's bottom-hole-to-connection pressures equal the same
  well built by hand in Python (`rtol=1e-12`).

## B3. EQUIL items 7 and 8

**Status: done.** Items 7/8 are switches, `PBVD`/`PDVD` are parsed and used, and a wet gas without `RVVD`/`PDVD` keeps its contact Rv. Without a GOC the gas is still taken as saturated.

The original finding text is not on disk (`.agents/` and git history hold only the item names).
The check is defined here from Eclipse semantics.

**Eclipse.**
- Item 7 (live oil, used only with `DISGAS`): `<= 0` -> undersaturated oil has the saturated Rs
  at the GOC (`Rs = Rs_sat(P_GOC)`, and no more than saturated at local pressure); `> 0` -> the
  `RSVD` (or `PBVD`) table *of this equilibration region* is used. Tables are one per `EQLNUM`
  (`EQLDIMS` NTEQUL); the item is a switch, not a table number.
- Item 8 (wet gas, used only with `VAPOIL`): `<= 0` -> undersaturated gas has the saturated Rv
  at the GOC (`Rv = Rv_sat(P_GOC)` capped at local saturated); `> 0` -> the region's `RVVD` (or
  `PDVD`) table.

**What BORES does** (`reservoir/equilibrium.py` `load_equilibrium_region` ~585-596,
`initialization.py` ~915-1060 and ~1296-1330): item 7/8 values are used as table numbers
(`rsvd_table=equil_record["rsvd_table"]`), so region 3 with item 7 = 1 reads RSVD table 1;
`PBVD`/`PDVD` are not parsed; with item 8 <= 0 a wet gas is saturated at every depth
(`Rv = Rv_sat(P)`) instead of the GOC value. Item 7 <= 0 already follows Eclipse (contact Rs,
fixed point at ~1039).

**Change.**
1. `load_equilibrium_region`: `rsvd_table = eqlnum if (item7 or 0) > 0 else 0`, same for item 8
   with `rvvd_table`. Keep the `EquilibriumRegion` field names (a Python user still names a
   table explicitly). A positive switch with no table for that region -> `ValidationError`
   (already raised by `Equilibrium.__init__`); with neither `DISGAS`/`VAPOIL` declared, warn
   and ignore.
2. Parse `PBVD` (`depth`, `bubble_point_pressure`) and `PDVD` (`depth`, `dew_point_pressure`)
   in `deck/keywords/solution.py` like `RSVD`/`RVVD`; `Equilibrium.from_deck` loads them with
   `load_depth_tables` into `pbvd_tables`/`pdvd_tables`. In `initialize_center_point_equilibrium`
   an `RSVD` table wins; else a `PBVD` table gives `Rs(z) = Rs_sat(Pb(z), T)` (the same
   `oil_table.solution_gas_to_oil_ratio(pressure=pb, bubble_point_pressure=pb, ...)` call used at
   ~1066), then the existing supersaturation cap. `PDVD` likewise through the saturated-Rv call
   used at ~1325.
3. Item 8 <= 0 with a wet gas: compute `Rv_contact = Rv_sat(P_GOC, T_GOC)` at the converged
   contact pressure (the same fixed point as Rs; the gas density then uses that Rv in
   `bind_gas_density`), and set `Rv = min(Rv_contact, Rv_sat(P))` per cell. With no GOC in the
   region keep the datum as the contact (as the Rs path does; document).

**Tests** (`make test-core`, `make test-reservoir`).
- `tests/reservoir/test_equilibrium.py` (create if absent; or `tests/reservoir/test_deck.py`)
  `TestEquilItemsAreSwitches`: two EQUIL records both with item 7 = 1 and two RSVD tables;
  region 2 uses table 2. Fails today.
- `tests/test_initialization.py::TestPbvdInitialization`: a PBVD deck gives the Rs of
  `Rs_sat(Pb(z))`; `TestWetGasContactRv`: item 8 = 0 gives a constant Rv in an undersaturated gas
  cap equal to `Rv_sat(P_GOC)` and saturated where local pressure is lower. Fails today.

## B4. Default ROCK region by PVTNUM, and ROCKOPTS

**Status: done.** `Regions.rock_region` is resolved once in `from_deck` (`get_rock_region_keyword`); no new field, so callers are unchanged.

Original finding text is not on disk; defined from Eclipse.

**Eclipse.** `ROCK` has one record per PVT region (`TABDIMS` NTPVT) and is indexed by `PVTNUM`
by default. `ROCKOPTS` item 3 selects the region array for `ROCK`: `PVTNUM` (default),
`SATNUM` or `ROCKNUM`. `ROCKTAB` tables are always indexed by `ROCKNUM`. (Items 1 `STRESS`/
`PRESSURE`, 2 `STORE`/`NOSTORE` and 4 change compaction physics: parse them, warn if
non-default and unsupported.)

**What BORES does.** `RockCompressibilityTables` is keyed by record position, and
`Reservoir.compute_pore_volumes` (`reservoir/model.py` ~263) passes `regions.rock_region`
(ROCKNUM, default 1). A deck with PVTNUM regions and several ROCK records gives every cell ROCK
record 1.

**Change.**
1. `deck/keywords/props.py`: `ROCKOPTS` `RecordKeyword` (four items, defaults `PRESSURE`,
   `NOSTORE`, `PVTNUM`, `NOEQLNUM`); exports, keyword map.
2. `reservoir/regions.py`: `Regions` gains `rock_table_region: IntCellArray | None`, resolved
   in `from_deck` once: `ROCKTAB` present -> ROCKNUM; otherwise the array ROCKOPTS item 3 names
   (default PVTNUM). `get_rock_region` unchanged.
3. `reservoir/model.py` `compute_pore_volumes` and any other `rock_region=` caller
   (`reservoir/rock/model.py` ~438-523) pass `rock_table_region`. A Python-built `Regions`
   with only `rock_region` keeps working (fallback to `rock_region`).
4. Validate: every region number used has a ROCK record (`ValidationError` naming the region and
   the array). Codemap `reservoir.md`.

**Tests** (`make test-reservoir`).
- `tests/reservoir/test_regions.py::TestRockTableRegion`: parametrize over (no ROCKOPTS,
  PVTNUM), (ROCKOPTS SATNUM, SATNUM), (ROCKOPTS ROCKNUM, ROCKNUM), (ROCKTAB, ROCKNUM).
- `tests/reservoir/rock/test_model.py::TestPoreVolumeByPvtRegion`: two PVT regions with
  different ROCK compressibility give different pore volume multipliers at the same pressure.
  Fails today.

## B5. One-sided contact mixing in initialization

**Status: did not reproduce.** `TestOneSidedContact` (12 cases: GOC only and WOC only, center-point and 5/10 subdivisions, with and without Pc) passes against the current code, so no fix was made. The tests stay as the guard.

Original finding text is not on disk. Defined from Eclipse: a region with only one contact
inside or near the grid (GOC only, or WOC only), and cells that straddle that one contact, must
(a) take the transition zone of that contact even when it lies just outside the grid,
(b) not invent the other contact's transition, and (c) average a straddling cell's saturations
by sample volume and its dissolved ratios by the content of their own phase
(`average_equilibrium_samples`), with pressure that of the phase present.

**Do first: a characterisation test set** (`tests/test_initialization.py::TestOneSidedContact`),
parametrized over (GOC only, WOC only) x (accuracy flag 0, 5, -5) x (with Pc, sharp):
1. WOC below the grid bottom by less than the Pc transition height: bottom cells have
   `Sw > SWL` and `Sw` equal to the inversion at `Po - Pw`.
2. GOC only, three-phase deck: no cell has `Sw` above `SWL` from a water profile that does not
   exist (`water_profile is None` path), and gas-cap cells have `Sg = 1 - SWL`.
3. A straddling cell (contact at its centre, 5 subdivisions): `Sw`/`Sg` equal the sample mean;
   `solution_gor` equals the mean over the oil-bearing samples only; `pressure` equals the mean
   oil-phase pressure.
4. The `Sw + Sg > 1` gas-water fallback (`get_saturations_from_capillary_pressure` ~800) only
   runs with both profiles; with one contact no cell exceeds 1.

Fix only what fails, in `initialization.py` (`initialize_center_point_equilibrium` ~893-1240,
`average_samples` ~1560), each failure with its own commit and the test that showed it. If all
pass, commit the tests alone (`test(initialization): ...`) and record in this file that the
finding did not reproduce.

---

## Phase list (in order; each commits on its own with the suite named)
1. A1 Parametric models take the cell saturation end-points; SWL/SWCR fix (`make test-blackoil`, `make test-core`)
2. A2 Parametric models take per-cell KRW/KRO/KRG (`make test-blackoil`)
3. A3 Parametric hysteresis scales; parametric warning removed (`make test-blackoil`)
4. A4 Two-phase tables scale, gas-water Pc included (`make test-blackoil`, `make test-integration`)
5. A5 SWATINIT (`make test-core`, `make test-reservoir`, `make test-simulation`)
6. A6 JFUNC and per-cell Leverett-J (`make test-blackoil`, `make test-reservoir`, `make test-deck`)
7. A7 Docs: README "Work in progress", `endpoint-scaling.md` status, codemaps (`make check`)
8. B1 Multi-lateral phase 5, by-segment tree derivatives (`make test-wells`)
9. B2 Multi-lateral phase 6, deck laterals (`make test-wells`, `make test-deck`)
10. B3 EQUIL items 7/8 as switches, PBVD/PDVD, wet-gas contact Rv (`make test-core`, `make test-reservoir`)
11. B4 ROCK by PVTNUM and ROCKOPTS (`make test-reservoir`)
12. B5 One-sided contact characterisation, then fixes (`make test-core`)

Run `make test` and `make check` before the last commit of each section.
