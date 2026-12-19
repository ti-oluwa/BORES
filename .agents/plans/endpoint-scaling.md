# Saturation-function endpoint scaling (ENDSCALE)

## Status
Done: phases 1–7, and the follow-up (per-cell KRW/KRO/KRG on parametric models, blended Killough on parametric curves, two-phase and gas-water tables, `SWATINIT`, `JFUNC` and per-cell Leverett-J). Still open: plain Killough and Carlson on parametric curves (warned), parametric hysteresis capillary pressure, `PPCWMAX`, `DIRECT` (refused). The "Today" notes below describe the code before phase 1.

- Today: `Rock.from_deck` reads `SWL/SWCR/SWU/SGL/SGCR/SGU/SOWCR/SOGCR/SWLPC/SGLPC` when `ENDSCALE`
  is on. `workspace.py` passes four of them (`irreducible_water_saturation` = SWCR, sorw, sorg,
  sgr) to `compute_satfunc_cache`. Tabular tables ignore them. Analytical models take them as
  overrides. `initialization.py` passes SWL as `irreducible_water_saturation`, so an analytical
  Pc at the initial state is evaluated on a different curve than the simulator's when SWCR != SWL.
- The drainage `KRW/KRWR/KRO/KRORW/KRORG/KRG/KRGR/PCW/PCG` arrays are not parsed. Only the `I*`
  ones are (`deck/keywords/props.py`), and `ImbibitionEndpoints` (`reservoir/rock/scaling/imbibition.py`)
  loads them, but nothing uses it.
- Bug to fix first: `Rock.get_saturation_endpoints` sets the table-derived SWCR to a copy of SWL
  (`model.py` ~658). Its docstring says SWCR comes from the table's critical water, but the
  code does not do that. `SGU` defaults to `1 - SWL` instead of the table's largest Sg.

## 1. Semantics
Notation: `S` is a cell saturation (cell frame) and `S'` is the saturation the table is read
at (table frame). Cell endpoints come from the deck arrays. A `NaN` (unset) cell takes its
table's value. Table endpoints `X_t` are read from each table once (phase 1).

**Table reference endpoints** (relperm tables, from `relperm/tables.py`): `SWL_t` is
`get_connate_water_saturation` (start of the water axis). `SWCR_t` is new
`get_critical_water_saturation`, the last Sw where krw <= `RELPERM_ZERO_TOLERANCE` (the
`get_reference_saturation_where_relperm_starts` helper). `SWU_t` is new
`get_maximum_water_saturation` (end of the water axis). `SOWCR_t` is
`get_residual_oil_saturation_water` (where kro stops). `SGL_t` is new `get_connate_gas_saturation`
(start of the Sg axis, or `1 - SWL_t - So_max` on an So axis). `SGCR_t` is
`get_residual_gas_saturation`. `SGU_t` is new `get_maximum_gas_saturation`. `SOGCR_t` is
`get_residual_oil_saturation_gas`, which already uses `resolve_residual_oil_saturation_gas`.
Pc tables use their own axes: `SWL_t/SWU_t` of the oil-water Pc table and `SGL_t/SGU_t` of the
gas-oil one.

**Horizontal (saturation) scaling.** Each curve has an own-phase saturation `s` (cell frame)
and a piecewise-linear map `m` through the cell points `(lo, [mid], hi)` onto the table points
`(lo_t, [mid_t], hi_t)`:
- Two-point: `s' = lo_t + (s - lo) * (hi_t - lo_t) / (hi - lo)`, with slope `m' = (hi_t - lo_t)/(hi - lo)`.
- Three-point (`SCALECRS YES`): the same formula on `[lo, mid]` -> `[lo_t, mid_t]` when `s < mid`,
  and on `[mid, hi]` -> `[mid_t, hi_t]` otherwise. The slope is one-sided at `mid` (taken from
  the upper segment).
- The map is not clamped. The table's constant extrapolation already returns kr = 0 below the
  critical point and the maximum above `hi_t`, and returns a zero slope there.

| curve | own `s` from input | lo | mid (3-pt) | hi |
|---|---|---|---|---|
| krw (OW, GW) | `Sw` | SWCR | `1-SOWCR` (GW: `1-SGCR`) | SWU |
| krow | `So=1-Sw` | SOWCR | `1-SWCR` | `1-SWL` |
| krg (GO, GW) | `Sg` | SGCR | `1-SOGCR-SWL` (GW: `1-SWCR`) | SGU |
| krog | `So=1-SWL-Sg` | SOGCR | `1-SGCR-SWL` | `1-SWL-SGL` |
| Pcow, Pcgw | `Sw` | SWLPC, else SWL | - | SWU |
| Pcgo | `Sg` | SGLPC, else SGL | - | SGU |

Pc is always two-point (Eclipse). The table points use the same formulas with `_t` endpoints.
**This settles the SWL/SWCR question everywhere: kr curves use the critical endpoints
(SWCR/SGCR/SOWCR/SOGCR) and the maxima, and Pc curves use the connate ones (SWL(PC)/SGL(PC)) and
the maxima. Pc never uses SWCR.**

**Table axis.** After `s'`, the kernel converts to the table's reference axis. On the same phase,
`a = s'`. Otherwise it takes the complement: `1 - s'` for OW, and `1 - SWL_t - s'` for GO (the
table-frame connate water). Then `da/ds' = ±1`.

**Vertical (kr value) scaling**, applied after the lookup to `kr_t = kr_t(a)`:
- Two-point, when only the maximum keyword is given: `kr = kr_t * KRmax / kr_t(hi_t)`.
- Three-point, when the mid keyword (`KRWR/KRORW/KRORG/KRGR`) is given, independent of
  `SCALECRS`: `kr = kr_t * KRmid / kr_t(mid_t)` when `a'` is at or below `mid_t`, and
  `KRmid + (kr_t - kr_t(mid_t)) * (KRmax - KRmid) / (kr_t(hi_t) - kr_t(mid_t))` above it.
  `KRmax` falls back to `kr_t(hi_t)`.
- The keywords are `KRW/KRWR` for krw, `KRO` (with `KRORW` for krow and `KRORG` for krog), and
  `KRG/KRGR` for krg.

**Pc scaling**: `Pc = Pc_t(a) * PCW / Pc_t,max`, where `Pc_t,max` is the largest absolute value in
the Pc column. `PCG` works the same way for Pcgo. An unset value gives a factor of 1.

**Derivative chain**, per curve and per cell, where `S` is the saturation the query is
differentiated by (Sw for OW/Pcow/GW, Sg for GO/Pcgo):
`dkr/dS = V'(kr_t) * dkr_t/da * (da/ds') * m'(s) * (ds/dS)`. Here `ds/dS = -1` for krow
(`So=1-Sw`) and krog (`So=1-SWL-Sg`). `V'` is the vertical factor of the active segment
(`KRmax/kr_t(hi_t)`, `KRmid/kr_t(mid_t)` or `(KRmax-KRmid)/(kr_t(hi_t)-kr_t(mid_t))`). For Pc,
`V'` is the PCW (PCG) factor. Both the min-relperm clamp zeroing and the three-phase
normalisation factor stay outside this chain, unchanged.

**Edge cases** (checked once by the builder, never per call):
- Endpoint outside `[0,1]`: `Rock` already raises.
- `SWCR < SWL` (or `SGCR < SGL`): clamp the critical value up to the connate one and warn with
  the cell count. Water below SWL cannot occur, so kr is unchanged wherever saturations can go.
- `SGU > 1 - SWL`: clamp and warn. `SWL + SGL >= 1`, `SWL + SOWCR >= 1` and
  `SWL + SGL + SOGCR >= 1` are errors.
- Zero-width cell range (`hi - lo <= c.SATURATION_EPSILON`): a step, `s' = lo_t` if `s <= lo`,
  else `hi_t`, with `m' = 0`, plus a validation warning. Zero-width table range: `s' = lo_t`,
  `m' = 0`.
- Three-point mid not strictly inside `(lo, hi)`, in either frame: that cell falls back to
  two-point, and the builder warns with the count.
- Scaled endpoint beyond the table's axis (for example SWU = 1 against a table ending at 0.9):
  nothing special is needed, because the map sends SWU to `SWU_t` and the table extrapolates.
- `kr_t(hi_t) == 0` or `kr_t(mid_t) == 0` with a vertical keyword given: error. The factor is
  undefined.

**Analytical tables** (Brooks-Corey, LET, Leverett-J, Van Genuchten) have no axis to map. Their
endpoints are the curve, so for them "scaling" means overriding parameters, and the axis map
is never applied (no double scaling). Each model's existing `resolve_endpoint_saturations`
gains `endpoints: CellEndpoints | None`. Explicit override kwargs and `endpoints` together raise
`ValidationError`.
- Relperm models take `swc <- SWCR`, `sorw <- SOWCR`, `sorg <- SOGCR`, `sgr <- SGCR`, and apply
  the vertical two-point factor against `get_*_relperm_endpoint()`.
- Pc models take `swc <- SWL(PC)`, `sgr <- SGL(PC)`, `sorw <- SOWCR`, `sorg <- SOGCR`.
- SWU, SGU, PCW, PCG and the three-point keywords do not apply to parametric models. The builder
  warns once per SATNUM where any of them differs from the default.

## 2. Architecture
- **New `blackoil/satfunc/scaling/endpoints.py` and `scaling/factories.py`** (data and builder, no numba):
  - `CellEndpoints(typing.NamedTuple)`: 21 `FloatArray[OneDimension]` fields, one per keyword
    (`connate_water`, `critical_water`, `maximum_water`, `connate_gas`, `critical_gas`,
    `maximum_gas`, `critical_oil_water`, `critical_oil_gas`, `capillary_connate_water`,
    `capillary_connate_gas`, `maximum_water_relperm`, `water_relperm_at_critical_oil`,
    `maximum_oil_relperm`, `oil_relperm_at_critical_water`, `oil_relperm_at_critical_gas`,
    `maximum_gas_relperm`, `gas_relperm_at_critical_oil`,
    `maximum_oil_water_capillary_pressure`, `maximum_gas_oil_capillary_pressure`), plus
    `three_point: bool`.
  - **Every array is length `n` or length 1** and is read with `element_at`. A uniform keyword,
    or an absent one, costs one float. Saturations are resolved (no NaN), while an absent
    kr or Pc value is a single `NaN`, meaning "no vertical scaling". Method `select(cells) ->
    CellEndpoints` gathers the length-n arrays and passes the length-1 ones through.
  - `RelPermTableEndpoints` and `CapillaryTableEndpoints` (NamedTuples of floats). They hold the
    `_t` saturations plus `kr_t(hi_t)`/`kr_t(mid_t)` per curve, or `Pc_t,max`.
  - `EndpointScaling` (attrs frozen, case-level, immutable) has `drainage: CellEndpoints`
    (full grid), `imbibition: CellEndpoints | None` and `saturation_region: IntCellArray`. It
    has `for_groups(region_groups) -> GroupedEndpoints`.
  - `GroupedEndpoints(typing.NamedTuple)` (workspace-level) has `region_groups`,
    `drainage: tuple[CellEndpoints | None, ...]`, `imbibition: tuple[CellEndpoints | None, ...]`,
    and `axis_buffers: TableAxisBuffers`. **A group whose endpoints are all length 1, equal to its
    table's, and carry no kr/Pc values gets `None`.** It then takes today's code path and the
    result is bit-identical.
  - `TableAxisBuffers(axis_saturation, slope)`: two `FloatArray[OneDimension]` sized to the
    largest group, allocated once and sliced `[:size]`. Each curve is mapped, looked up,
    differentiated and has its slope multiplied in place before the next curve reuses the
    axis_buffers, so there are no per-call temporaries beyond what the PCHIP lookup allocates today.
  - `build_endpoint_scaling(*, rock: Rock, satfunc: SatFunc, saturation_region: IntCellArray, imbibition_region: IntCellArray | None = None, three_point: Boolean = False, dtype: npt.DTypeLike = None) -> EndpointScaling | None`.
    It returns `None` when `rock.endpoint_scaling` is False. It fills NaN from each cell's SATNUM
    (or IMBNUM) table, collapses uniform arrays to length 1, and runs the edge-case checks above.
- **New `blackoil/satfunc/scaling/kernels.py`** (numba kernels shared by relperm, Pc and hysteresis). Curve
  ids are module ints (`WATER = 0, OIL_WATER = 1, GAS = 2, OIL_GAS = 3, GAS_WATER_WATER = 4,
  GAS_WATER_GAS = 5, OIL_WATER_PC = 6, GAS_OIL_PC = 7, GAS_WATER_PC = 8`). An inline
  `curve_points(curve, endpoints, index)` gives `(lo, mid, hi)`, so breakpoints such as
  `1 - SOWCR` are computed per cell and never stored.
  - `map_to_table_axis(*, curve: int, saturation: FloatArray[OneDimension], endpoints: CellEndpoints, table: RelPermTableEndpoints | CapillaryTableEndpoints, axis_is_own_phase: Boolean, epsilon: Float, out_axis: FloatArray[OneDimension], out_slope: FloatArray[OneDimension]) -> None`
    writes the table-axis saturation `a` and the total slope `da/dS`, sign included.
  - `scale_relperm_values(*, curve: int, relperm: FloatArray[OneDimension], derivative: FloatArray[OneDimension], endpoints: CellEndpoints, table: RelPermTableEndpoints, axis_value: FloatArray[OneDimension]) -> None`
    applies the vertical factor in place (`derivative` may be a length-1 dummy).
  - `scale_capillary_pressure(*, curve: int, capillary_pressure: FloatArray[OneDimension], derivative: FloatArray[OneDimension], endpoints: CellEndpoints, table: CapillaryTableEndpoints) -> None`.
- **Tables own their reference endpoints.** `TwoPhaseRelPermTable`, `ThreePhaseRelPermTable` and
  the two Pc table classes compute `get_table_endpoints()` once in `__attrs_post_init__` (private
  `init=False` field), so a cell set can never be paired with another table's `_t` values.
- **Choke points.** Every tabular lookup already goes through `query_oil_water_system`,
  `query_gas_oil_system` (relperm), `query_oil_water_capillary_pressure` and
  `query_gas_oil_capillary_pressure` (Pc), including the hysteresis `query_*_curves`. Each gains
  `endpoints: CellEndpoints | None = None, axis_buffers: TableAxisBuffers | None = None`. With `None`,
  the current body runs untouched. With endpoints, each phase is queried at its own mapped axis
  value through the existing `get_(non_)wetting_phase_relative_permeability[_derivative]`, and
  the gas-oil system uses the per-cell `SWL` in place of the table's connate water. Table
  `evaluate`/`derivatives`/`evaluate_with_derivatives` accept `endpoints=` and `axis_buffers=` kwargs.
  The mixing rule receives the per-cell `SWL`, `SOWCR`, `SOGCR` and `kr_max = KRO` (or the
  table's), all arrays, which the rules already accept.
- **One object, shared.** `load_case` builds `EndpointScaling` once, right after `Rock` and
  `SatFunc`. It passes it to `initialize_reservoir_state(endpoint_scaling=...)`, stores it on
  `SimulationCase.endpoint_scaling`, and `build_simulation_workspace` turns it into
  `GroupedEndpoints` for `compute_physics_cache`/`compute_satfunc_cache(endpoints=...)`. When
  `compute_satfunc_cache` receives `endpoints`, it uses `endpoints.region_groups`, which also
  ends today's regrouping on every call. `initialize_reservoir_state` calls
  `build_endpoint_scaling` itself when it is given none, so a standalone call still goes through
  the same resolver. The four loose kwargs (`irreducible_water_saturation`, ...) are removed from
  `compute_satfunc_cache`, `compute_physics_cache` and the initialization helpers. The
  mismatch is gone because neither side chooses an endpoint any more; the tables do, by curve.
- **Rock storage.**
  - Keep the resolved saturation fields as they are, since other code uses them.
  - Add `drainage_endpoints: DrainageEndpoints | None`, an attrs class with the 7 kr and 2 Pc optional
    arrays and a `convert` that scales only Pc.
  - Add `imbibition_endpoints: ImbibitionEndpoints | None`.
  - Add `endpoint_scaling: Boolean | None = None`. `None` means auto: on when any cell differs
    from its table, which keeps per-cell overrides working for Python-built Rocks. `from_deck`
    sets it from `ENDSCALE` or `SaturationOptions.endpoint_scaling_enabled`.

## 3. Phases (each one commits and tests on its own)
1. **Table reference endpoints and the Rock fix.**
   - `relperm/tables.py`: add the `get_critical_water_saturation`, `get_maximum_water_saturation`,
     `get_connate_gas_saturation` and `get_maximum_gas_saturation` accessors on the base class
     (defaults 0, 1, 0, 1), `TwoPhaseRelPermTable`, `ThreePhaseRelPermTable` and
     `HysteresisRelPermTable` (from the drainage table). Add
     `get_table_endpoints() -> RelPermTableEndpoints`.
   - `capillary_pressure/tables.py`: `get_table_endpoints() -> CapillaryTableEndpoints`.
   - `rock/model.py`: `get_saturation_endpoints` uses the new accessors, so the table-derived
     SWCR is the critical water and SGU is the table's. An absent keyword takes the table value,
     per keyword independently (Eclipse).
   - Codemap: update `blackoil/satfunc.md` and `reservoir.md`.
2. **Deck and Rock.**
   - `deck/keywords/props.py`: add `KRW/KRWR/KRO/KRORW/KRORG/KRG/KRGR/PCW/PCG` through
     `endpoint_array`, exported from `deck/__init__.py`.
   - `rock/`: add `DrainageEndpoints` (new `rock/scaling/drainage.py`), and the Rock fields
     `drainage_endpoints`, `imbibition_endpoints` and `endpoint_scaling`. `from_deck` loads them.
   - `simulation/case.py`: `load_case` raises `CaseLoadError` for `directional_endpoint_scaling`
     or `irreversible_endpoint_scaling`, which are not supported.
3. **Data and kernels.** Add `satfunc/endpoints.py` and `satfunc/scaling.py` as specified. Nothing
   calls them yet.
4. **Tables.** The four query helpers take `endpoints`. `TwoPhase`/`ThreePhase` relperm and Pc
   tables, including the gas-water dispatch, forward it. The analytical models translate it in
   `resolve_endpoint_saturations`.
5. **Wiring and initialization.**
   - `caches/satfunc.py`: `compute_satfunc_cache(..., endpoints: GroupedEndpoints | None = None)`.
   - `caches/physics.py`: forwards it.
   - `simulation/workspace.py`: builds it from `case.endpoint_scaling`.
   - `simulation/case.py`: adds the field and builds it in `load_case`.
   - `initialization.py`: `get_saturations_from_capillary_pressure`,
     `initialize_center_point_equilibrium`, the gas-water variant,
     `initialize_equilibrium_arrays` and `compute_initial_capillary_pressures` take
     `endpoints: CellEndpoints | None` (from `endpoint_scaling.select(mask)`) and evaluate Pc
     through it.
   - `index_unique_endpoints` keys the distinct curves on the Pc-relevant arrays (`SWL`, `SWU`,
     `SWLPC`, `SGL`, `SGU`, `SGLPC`, `PCW`, `PCG`, plus `SOWCR`/`SOGCR` for analytical Pc).
   - The saturation grids stay `[SWL, 1]` and `[0, 1-SWL]`, so the unscaled path keeps its
     samples.
6. **Hysteresis.**
   - Drainage curves are scaled with `drainage` endpoints, and imbibition curves with
     `imbibition` ones. A NaN `I*` cell takes the imbibition table's own value (Eclipse), not
     the drainage cell value.
   - **All hysteresis arithmetic runs in the cell frame**, and the axis map is the last step
     before a lookup. `rescale_scanning_saturation` takes per-cell `table_start`/`table_end`
     arrays (the cell's scaled imbibition span, through `element_at`), and its output goes
     through `map_to_table_axis`. The slopes multiply.
   - Land's `S_t_max` per cell is the table value mapped to the cell frame through the inverse
     two-point map, and `C` is recomputed per cell. `compute_land_residual_from_reversal` reads
     arrays through `element_at`.
   - The `scan_relative_permeabilities*` kernels take `swc/sorw/sorg/kr_max` as arrays (length
     1 when unscaled).
   - Pc hysteresis (`capillary_pressure/hysteresis/base.py` `query_*_curve`) forwards the
     drainage and imbibition endpoints.
7. **Codemap and README "Work in progress".** Mark ENDSCALE as supported with its limits
   (no DIRECT/IRREVERS, SWATINIT or JFUNC).

## 4. Tests (one `class Test<Behaviour>` each, parametrized, keyword calls)
- `tests/blackoil/satfunc/test_scaling.py`:
  - `TestSaturationMap`: a hand-computed two-point and three-point value, for example SWCR=0.3,
    SWU=0.9 on a table with SWCR_t=0.2, SWU_t=1.0, where Sw=0.6 maps to 0.6 exactly.
  - The map is continuous at `mid`, monotonic, steps on a zero-width range, and falls back when
    `mid` is out of order.
  - `TestVerticalScaling`: the closed form at `hi`, at `mid`, and between them.
- `tests/blackoil/satfunc/test_endpoints.py`:
  - `TestBuildEndpointScaling`: NaN fills from the cell's SATNUM table, uniform arrays collapse
    to length 1, the SWCR<SWL clamp warns, the `SWL+SGL>=1` error is raised, and an identity
    group becomes `None`.
- `tests/blackoil/satfunc/relperm/test_tables.py` and `capillary_pressure/test_tables.py`:
  - `TestScaledDerivatives`: a central finite difference matches all nine kr partials and the Pc
    slopes, for OW, GO, GW, SWOF/SGOF (Sg axis) and SOF3/SGFN (So axis), two- and three-point,
    with and without vertical keywords. Points are sampled away from the kinks.
  - `TestScaledIdentity`: endpoints equal to the table's give results within `1e-12` of
    `endpoints=None`.
  - `TestScaledMonotonicity`: krw rises and Pcow falls in Sw over a grid of random valid
    endpoints.
  - `TestTableEndpoints`: the new accessors on tables that start at Sw=0 with a krw=0 run.
- Analytical models: `TestEndpointOverrides`, where the endpoints give the same result as the
  explicit kwargs, and passing both raises.
- `tests/blackoil/caches/test_satfunc.py`:
  - `TestUnscaledPathUnchanged`: with `endpoints=None`, `np.array_equal` against a direct
    `evaluate_with_derivatives` per region.
  - An SPE1 workspace (no ENDSCALE) gives `GroupedEndpoints` of all-`None` groups.
- `tests/test_initialization.py`:
  - `TestCapillaryEquilibriumWithScaling`: SWCR != SWL and SWU < 1 in a two-cell-type deck. The
    initial `compute_satfunc_cache` Pcow and Pcgo equal the equilibrium targets `Po - Pw` and
    `Pg - Po` inside the transition zone (`rtol=1e-8`).
  - In the same deck, the cells with SWCR > Sw > SWL have krw = 0 and nonzero Pc.
- Hysteresis (`relperm/hysteresis/`, `capillary_pressure/hysteresis/`):
  - `TestScaledHysteresis`: with no reversal, results equal the scaled drainage curve.
  - A reversal at drainage endpoints that equal the imbibition table's matches the unscaled
    model.
  - A finite difference checks the scanning-curve slopes with scaling on.
  - Land's trapped Sg lands on the scaled ISGCR at a reversal from SGU.
- `tests/reservoir/rock/test_model.py`:
  - `TestSaturationEndpointDefaults`: SWCR comes from the table's critical water.
  - `TestDrainageEndpoints`: KRW and the rest load, and PCW converts units.
- `tests/integration/`: an SPE1 copy with `ENDSCALE` and identity arrays loads to the same initial
  state as SPE1, and a scaled copy initializes without warnings.

## 5. Risks and open questions (with the recommended answer)
- *SWCR absent while SWL is given*: Eclipse takes the table's SWCR, but BORES today copies SWL.
  **Follow Eclipse** (phase 1). This changes behaviour only for decks with ENDSCALE, and is noted
  in the commit.
- *Bit-identity*: the identity map is not exact in floating point, so identity groups are
  detected and skipped. Analytical decks lose the four override arrays they get today, which
  equal the model's own values, so results are identical in float64. Float32 may differ in the
  last bit, which is accepted.
- *A user-built Rock with custom endpoints and analytical tables*: auto mode keeps them, now
  split by role (SWCR for kr and SWL for Pc). This is a deliberate fix, so document it.
- *DIRECT/IRREVERS, SWATINIT, JFUNC*: these are out of scope. Reject the first two. SWATINIT
  later writes a per-cell PCW into `DrainageEndpoints`, and the design already carries it.
- *Wells and other consumers of `get_relperm_endpoints()`* (scalar per table): the injector
  mobility still uses the table's maximum. A follow-up should read `KRW/KRG` per cell. Grep
  `get_relperm_endpoints` before phase 5.
- *Performance*: each call adds at most 8 O(n) kernel passes per group (no allocation), which is
  negligible next to the PCHIP lookups. Memory is one float per uniform keyword. A varying
  keyword costs its full-grid array plus a per-group gather, made once, and with a single
  region the groups are views.
- *Three-point slope at `mid`*: the slope is one-sided there, so the Jacobian has a kink exactly
  as Eclipse's does. Newton tolerates it, and the tests avoid it.


## Phase 6 decisions (hysteresis)

- A hysteresis region scales its drainage curves to the drainage end-points (`SWL`...) and its
  imbibition curves to the imbibition end-points (`ISWL`...`IPCG`, from `Rock.imbibition_endpoints`).
  An `I*` value a cell does not give is the imbibition (`IMBNUM`) table's own; `ISWLPC`/`ISGLPC`
  default to the resolved `ISWL`/`ISGL`. A group gets both frames or neither (`GroupedEndpoints.imbibition`).
- `ENDSCALE` item 2 `IRREVERS` is the directional +/- split (`SWLX-`), meaningful only with `DIRECT`;
  it has nothing to do with `I*`. `DIRECT` stays refused (`CaseLoadError`), `IRREVERS` without
  `DIRECT` is ignored with a warning, as Eclipse ignores it.
- Land (blended Killough): per cell, `S_t_max` = imbibition critical (`ISGCR`/`ISOWCR`), `S_max` =
  `1 - SWL` (oil) or `1 - SWL - SOGCR` (gas) from the drainage frame; the rescaled span runs gas
  `ISGCR .. 1 - SWL - ISOGCR`, water `ISWL .. 1 - ISOWCR`, as the unscaled formula with cell values.
- Killough (Eclipse): critical/maximum saturations and the curve values there are per cell,
  read off the scaled curves, cached per frame on the table (`remember`).
- Carlson: the translation is found per cell by inverting the cell's vertical scaling, reading a
  tabulated rising envelope of the imbibition table, and unmapping its saturation into the cell
  frame (`unmap_saturation`). Table-own end-points match unscaled to ~1e-5 (envelope sampling), not
  bit for bit; without end-points the old path runs unchanged.
- Pc hysteresis: drainage curve read with the drainage frame, imbibition with the imbibition
  frame. The same table scaled to other end-points counts as a distinct imbibition curve.
- Known, pre-existing: the blended scheme with tabulated curves raises for gas below its Land
  trapped saturation (the rescaled axis leaves [0, 1]); unchanged here.
