# BORES fully implicit solver kernel: plan

Status: draft for owner review. Read-only planning pass, nothing in the repository was changed.
Scope: the main black-oil solver kernel (fully implicit Newton first, laid out so that IMPES and
sequential implicit can be added later), its coupling to wells, boundaries and aquifers, the
linear solve, timestep control, and the run driver that yields states.

## 0. Summary of decisions taken in this plan

- Formulation: cell-centred finite volume, TPFA on the existing face-based `Grid`, backward Euler,
  phase-potential upwinding, fully implicit in all primary variables, one conservation equation per
  component (oil, water, gas), written in mass (see open question Q1).
- Primary variables per cell: reference-phase pressure `p`, water saturation `Sw`, and one switching
  variable `X` whose meaning is `Sg`, `Rs`, `Rv` or `Rsw` according to a per-cell state tag (section 2).
- Wells: each Newton iteration solves every well locally with the existing `wells.resolution`
  machinery, then couples it to the reservoir through a Schur complement applied matrix-free. Wells
  never change the matrix sparsity (Q2).
- Jacobian: block CSR (BSR), block size `nv` (1, 2 or 3), sparsity pattern and every
  connection-to-slot index map built once per run. Assembly is row-centric and race-free under
  `prange`; no COO, no scipy assembly, no allocation in the Newton loop.
- Linear solve: right-preconditioned GMRES on the Schur operator; CPR preconditioner with a numba
  pressure-reduction kernel, a pyamg classical AMG pressure stage whose setup is reused across Newton
  iterations, and a numba block ILU(0) second stage. Direct `splu` for small systems and tests.
- Run driver: keep the generator that yields states (I agree with it). It works with `DataStream`,
  needs no callbacks for the common case, and the caller sets the memory policy. Keep material
  balance bookkeeping too, computed from the kernel's own residual (exact and cheap) instead of
  recomputing masses.
- Package: new `src/bores/solvers/` with small single-purpose submodules. `simulation/run.py` only
  composes them (Q3).

## 1. Readiness audit: what exists, what is missing

Every item below names the file and function, and says whether it blocks Stage 1 (B) or is an
optimisation or extension (O). "Verify" items need a test that settles them before the kernel
relies on them.

### 1.1 PVT: `blackoil/caches/pvt.py`, `blackoil/pvt/tables.py`

Present: per-cell `Bo, Bw, Bg, μo, μw, μg, ρo, ρw, ρg` and their pressure derivatives; `dBo/dRs,
dμo/dRs, dρo/dRs`; `dBg/dRv, dμg/dRv, dρg/dRv`; `dBw/dRsw, dρw/dRsw`; `Rs_sat, dRs/dp, Rv_sat,
dRv/dp, Rsw, dRsw/dp`; `Pb, dPb/dRs, Pdew`; `is_saturated` (oil). Each phase is evaluated at its own
phase pressure, and derivatives are taken against the reference pressure. Inert water and gas exist
for regions without a table. Cubic lookups are numba (`pvt/interpolation.py`); linear ones go through
scipy `RegularGridInterpolator`.

Missing or to change:

- P1 (B) The caller must be able to impose the regime. `compute_pvt_cache` decides saturated or
  undersaturated itself by comparing the `Rs` it is given with `Rs_sat(p)`, and clips to the bubble
  curve. A Newton iterate whose tag says "undersaturated, `X = Rs`" can carry `Rs > Rs_sat(p)`
  before the switching step. The cache would then return `Rs_sat` and NaN `dBo/dRs`, and Newton
  breaks. Add a keyword `oil_regime: Int8CellArray | None` (and `gas_regime`, `water_regime`) to
  `compute_pvt_cache`. With it, an undersaturated cell is always evaluated on its undersaturated
  branch at the given `Rs`/`Rv`/`Rsw` (extrapolated past the curve with the branch's own slope), and
  a saturated cell always on the curve. `None` keeps today's behaviour for initialization, summary
  and wells.
- P2 (B, verify) Saturated-cell derivative convention. The kernel needs, for a saturated cell, the
  total derivative along the saturation curve (`dBo/dp` with `Rs = Rs_sat(p)`), and for an
  undersaturated cell the partial at constant `Rs`. Document both in the `PVTCache` field docstrings
  and add finite-difference tests (`tests/blackoil/caches/test_pvt.py`) for both regimes, for PVTO,
  PVDO, PVCDO, PVTG wet gas, PVDG, PVTW and CO2STORE.
- P3 (B) Gas regime flag: `is_saturated` covers oil only. Add `is_gas_saturated` (wet gas, Rv) and
  `is_water_saturated` (Rsw), or remove regime deciding from the cache once P1 lands. P1 makes these
  outputs informational only.
- P4 (B for gas-water with Rsw) `dμw/dRsw` is absent. Add it (CO2STORE brine viscosity depends on
  dissolved CO2), or document that it is zero for every supported table and assert that in a test.
- P5 (B) Water-vapour-in-gas (`Phases.vaporized_water`, VAPWAT) has a flag and nothing in PVT. Have
  the kernel refuse it with a clear `ValidationError` at workspace build. Do not fake it (Q5).
- P6 (O) `compute_pvt_cache` builds `mask = pvt_region == region` on every call. Precompute the cell
  indices per region once per run (as `RegionGroups` already does for satfunc) and pass them in.
- P7 (O) Linear-interpolation tables go through scipy. Add a numba linear path so that every PVT
  lookup in the Newton loop is compiled (Stage 4).
- P8 (B, kernel-side rule) NaN marks a quantity that does not apply. The chain-rule kernel must
  branch on the state tag and never multiply a NaN derivative by zero (`NaN * 0 = NaN`). Covered in
  Phase 2.1.

### 1.2 Saturation functions: `blackoil/caches/satfunc.py`, `blackoil/satfunc/**`

Present: `krw, kro, krg`, all nine `dkr/dS`, `Pcow, Pcgo, Pcgw` and `dPcow/dSw, dPcow/dSo,
dPcgo/dSo, dPcgo/dSg, dPcgw/dSg`. Endpoint scaling, both two-point and three-point. Tabulated
Killough/Land and Carlson hysteresis, with derivatives along the scanning curves. Leverett J. Region
grouping is built once.

Missing or to change:

- S1 (B for gas-water) `dPcgw/dSw` is absent. Gas-water curves are queried at `Sw` (see the
  endpoint-scaling notes), so their natural derivative is against `Sw`. Add the field and state the
  sign convention against `dPcgw/dSg` in the docstring, with a finite-difference test.
- S2 (B, verify) Hysteresis during Newton. History arrays (`max/min_*_saturation`, flags, reversal
  saturations) must be read-only during a step and advanced only on acceptance
  (`reservoir/state.py: advance_phase_hysteresis_kernel`). Verify that scanning curves are
  continuous where they meet the bounding curves at the reversal point. A jump there makes Newton
  oscillate. Add an FD derivative test across the reversal point for Killough, Carlson and blended
  Killough.
- S3 (B, verify) FD derivative audit of endpoint-scaled curves (`scaling/kernels.py` slopes),
  two-phase and three-phase, with SCALECRS on and off.
- S4 (O) `compute_satfunc_cache` allocates on every call (fancy-index gathers, kwargs dicts, table
  returns). Acceptable for Stages 1-3. Stage 4 makes the gathers write into preallocated buffers and
  adds compiled evaluators for the tabulated two-phase curves.
- S5 (B, kernel-side) Derivatives at the ends of the curves are one-sided. Appleyard-style chopping
  (Phase 2.3) deals with crossing critical saturations.

### 1.3 Mobility and transmissibility caches: `blackoil/caches/mobility.py`, `transmissibility.py`

- These hold volumetric `λ = kr/μ` and per-interior-face upwinded transmissibilities with
  derivatives against `(P, Sw, So, Sg, Rs, Rv)`.
- They do not fit the kernel. There is no `b = 1/B` and no component weighting. NNCs, boundary
  faces and ROCKTAB transmissibility multipliers are left out. Derivatives are against `So`, which is
  not a primary variable. And the face cache alone costs about 30 floats per face (about 90 per
  cell).
- Decision: the kernel does not use them. It computes its own per-cell properties (Phase 2.1) and
  fuses upwinding into assembly (Phase 2.2). `SimulationWorkspace.transmissibilities` and `.physics.mobility`
  become lazily built, for summaries and diagnostics only (Q7). Wells keep using whatever they read
  today, through the gather kernel (W1).

### 1.4 Rock: `reservoir/model.py`, `reservoir/rock/model.py`, `reservoir/rock/compressibility.py`

- Present: `Reservoir.compute_pore_volumes(pressure)`, `Rock.get_pore_volume_multiplier`,
  `get_pore_volume_multiplier_derivative` and `get_transmissibility_multiplier` (plus the ROCKTAB
  `_dp` methods), with numba `evaluate_piecewise_table`.
- R1 (B) Add `Reservoir.compute_pore_volumes_and_derivative(pressure, *, out, out_derivative)`, which
  writes into buffers and returns `(PV, dPV/dp)`.
- R2 (B when ROCKTAB transmissibility multipliers exist) Add a per-cell transmissibility multiplier
  and its derivative (`Rock.get_transmissibility_multiplier_and_derivative`). The face multiplier
  is the arithmetic mean of the two cells' multipliers (state this in the docstring; it is
  differentiable).
- R3 (O) A compiled pore-volume evaluator (compressibility form plus ROCKTAB table ids per cell) for
  Stage 4.

### 1.5 Grid and transmissibility: `grids/base.py`, `reservoir/transmissibility.py`

- Present: interior TPFA transmissibility (geometric, mD·ft, without the Darcy constant), boundary
  half-transmissibilities, NNC transmissibilities ("already includes the Darcy unit conversion
  constant"), directional MULT and MULTFLT, face and cell geometry, `cell_centroids`,
  `cell_center_depths`, cell statuses.
- G1 (B) Units differ between the interior and NNC arrays. The kernel builds one connection list
  (phase 1.3) with `T_k = c_D * T_geom` for faces and `T_nnc` as given. Add
  `utils.get_darcy_flow_constant(unit_system)` defined as `RADIAL_FLOW_CONSTANT_<SYSTEM> / (2π)`,
  so wells and connections share one constant. Add a test that a Cartesian NNC reproducing a face
  connection gives the same flux as the face.
- G2 (B, verify) Depth source. `TransmissibilityCache` uses `grid.cell_centroids[:, 2]`, while
  initialization with accuracy 0 uses centroid depth and with accuracy > 0 integrates sub-cells. The
  kernel uses centroid depth everywhere: connections, boundary faces (face centroid depth) and well
  perforation corrections. Add a test that an EQUIL accuracy-0 state has zero TPFA flux to
  round-off.
- G3 (B) Active-cell compaction. Inactive cells (`cell_statuses`, MINPV from
  `PhysicsOptions.minimum_pore_volume`) do not get Jacobian rows. Build the `cell_to_row` and
  `row_to_cell` int32 maps once, and drop connections that touch an inactive cell.
- G4 (B) Duplicate cell pairs. A face connection and an NNC, or two partial faces from
  `connect_unmatched_faces`, can join the same pair of cells. They stay separate connections, each
  with its own flux, but share one off-diagonal BSR slot. The slot map is built for that (phase 1.3).

### 1.6 Boundary conditions and aquifers: `reservoir/boundary/*`

- Present: compiled Dirichlet, flux and productivity-index faces; Carter-Tracy and Fetkovich
  aquifers; per-iteration `compute_boundary_cache` (values, `dflux/dp_owner`, aquifer
  `drate/dp_boundary`); per-step `commit_boundary_conditions`; `AquiferWorkspace`.
- B1 (B) The phase and basis of a prescribed flux are undefined. `ConstantFluxBoundary` and
  `ProductivityIndexBoundary` carry a number with no phase and no reservoir-or-surface basis. Add
  `phase: FluidPhase = WATER` and `rate_basis: RateBasis = RESERVOIR` (new enum) and compile them to
  per-face int8 arrays. Aquifers are water at reservoir conditions, converted to mass with the owner
  cell's water `b` and `ρw_sc`.
- B2 (B) Inflow composition at Dirichlet faces. `ConstantPressureBoundary` has no boundary
  saturations. Add `inflow_phase: FluidPhase = WATER` (single-phase inflow, the common aquifer-like
  case) and optionally `saturations`. Outflow uses the cell's own mobilities (upstream is the cell).
  Gravity uses the face centroid depth.
- B3 (B) Aquifer coupling between owner cells,
  `d flux_i / d p_j = w_i · drate/dp · w_j`, is rank one per aquifer. A dense block would cost
  `n_faces²` slots. The kernel puts the diagonal `w_i²` part into the matrix and applies the rank-one
  part matrix-free in the operator (phase 3.1). No pattern change.
- B4 (O) Per-step aquifer coefficients. For a fixed step, Carter-Tracy and Fetkovich influx is
  affine in the boundary pressure. Split `evaluate_aquifer_step` into `prepare_aquifer_step(dt)`,
  once per attempt, and a per-iteration affine evaluation.
- B5 (verify) Sign convention of `flux_values` (positive into the reservoir?). Write it down once in
  `boundary/cache.py` and test it against a tank.

### 1.7 Wells: `wells/resolution/*`, `wells/workspace.py`, `wells/hydraulics/base.py`

- Present: `resolve_wells` (groups, compiled parallel path, limits, economic limits, THP and VFP,
  crossflow, stopped wells). `compute_well_derivatives` gives `dq/dx` (3n × 3n, through wellbore
  hydraulics), `dq/dbhp`, surface-rate versions and `dthp`. `get_control_derivatives` gives the row
  of the control equation. `ConnectionFluids` and `ConnectionDerivatives` take the third unknown
  generically ("gas saturation, or the variable the solver switches to"), which fits our `X`.
- W1 (B) Gather kernel. `resolve_wells` takes per-well callbacks. Add a numba kernel that fills one
  preallocated flat buffer for all connections from the kernel's cell properties, plus a
  `WellCouplingBuffers` NamedTuple whose per-well `ConnectionFluids` and `ConnectionDerivatives` are
  views (slices). The callbacks return views and allocate nothing.
- W2 (B for DISGASW/CO2) `ConnectionFluids` has no `Rsw`. Gas dissolved in produced water is
  missing from the surface gas rate. Add `water_gas_solubility_ratios` and its derivative row.
- W3 (B, verify) Perforation hydrostatics. Check that "reservoir pressure at the connection"
  includes the cell-centre-to-perforation-depth correction `ρ_mix γ (d_perf − d_cell)`. If it does
  not, add it in the gather kernel using connection-depth arrays precomputed once.
- W4 (B) Snapshot and restore. A rejected step must restore every `WellsWorkspace` field that
  `resolve_wells` mutates (BHPs, rates, active control and limit rows, economic shut-ins, group
  modes and targets, connection pressures and rates). Add
  `snapshot_wells_workspace(workspace, out)` and `restore_wells_workspace(workspace, snapshot)` with
  preallocated `out`.
- W5 (O) Fast path for wells without friction (hydrostatic or uniform). `dq/dx` is then block
  diagonal (own cell only), so skip the dense 3n × 3n solve and write the diagonal blocks directly.
- W6 (B, policy) Group allocation and control switching run every iteration. Freeze group
  allocation and well control modes after `NewtonOptions.well_control_freeze_iteration` iterations
  (default 4) to stop ping-pong. A frozen well that violates a limit at convergence forces one more
  Newton pass with the switch applied.
- W7 (known, accept) The THP derivative omits the VFP datum shift (documented in `derivatives.py`).
  The Jacobian is inexact for THP-controlled wells. Newton still converges, just more slowly. Note
  it in the kernel docs.
- W8 (B, verify) `compute_perforation_drawdown` clips the drawdown at zero and adds crossflow
  separately. Verify that rate and derivative are continuous through zero drawdown when crossflow is
  allowed. A jump there stalls Newton.

### 1.8 Options, timer, schedule, workspace

- Present: `NewtonOptions` (`maximum_newton_iterations`, `newton_tolerance`,
  `maximum_line_search_cuts`, `saturation_jacobian_assembly_method`,
  `maximum_newton_saturation_change`, `newton_stagnation_patience`); `SolverOptions`
  (pressure/transport solver and preconditioner names, a sequential heritage); `StepLimitOptions`;
  `PhysicsOptions` (`capillary_effects_enabled`, `gravity_enabled`,
  `freeze_saturation_pressure`, DRSDT/DRVDT limits, `minimum_pore_volume`); `PhaseOptions`
  (`phase_appearance_tolerance`, presence saturations); `Timer` (`propose_step_size`, `accept_step`,
  `reject_step`, `is_acceptable`, `check_mbe_violations`; CFL-oriented but CFL is optional);
  `Schedule.advance(model, context)`.
- O1 (B) Extend `NewtonOptions`, with defaults in `constants`. Fields: `cnv_tolerance` (1e-2),
  `mb_tolerance` (1e-7), `relaxed_cnv_tolerance` (1.0), `relaxed_pore_volume_fraction` (0.03),
  `strict_iterations` (8), `minimum_newton_iterations` (1), `maximum_pressure_change_relative`
  (0.3), `maximum_saturation_change` (0.2), `maximum_ratio_change_relative` (1.0),
  `switch_tolerance` (1e-6), `maximum_switches_per_step` (3), `relaxation_minimum` (0.5),
  `relaxation_step` (0.1), `oscillation_tolerance` (0.2), `line_search: Literal["none",
  "backtracking"] = "none"`, `well_control_freeze_iteration` (4). Deprecate
  `saturation_jacobian_assembly_method` and keep "numerical" only as a debug FD-Jacobian switch.
- O2 (B) Add a `LinearSolverOptions` group (or extend `SolverOptions`). Fields:
  `krylov: Literal["gmres","bicgstab"]`, `preconditioner: Literal["cpr","bilu0","ilu","amg","direct"]`,
  `rtol` (1e-3), `maximum_iterations` (150), `restart` (40), `direct_threshold` (20 000 unknowns),
  `cpr_weights: Literal["quasi_impes","true_impes"]`, `amg_reuse: Literal["step","iteration"]`.
- O3 (O) Map TUNING record 2 (TRGCNV, XXXCNV, TRGMBE, XXXMBE) and record 3 (NEWTMX, NEWTMN, LITMAX,
  DDPLIM, DDSLIM) onto these fields in `timestep/deck.py`, next to `tuning_to_timer_settings`.
- O4 (B) `Timer.accept_step` and `reject_step` get `cfl=None`, `newton_iterations`, the maximum dp
  and dS of the step, and MBEs. Verify that growth works without CFL (a target number of Newton
  iterations through `target_utilization`).
- O5 (B) Schedule edits mid-run. Actions mutate `CompiledBlackOilModel` in place: well controls,
  WI multipliers and completion statuses keep fixed sizes (all future perforations are compiled), so
  no structural change. Give the kernel a cheap revision check: a `model_revision` counter bumped
  by actions that change transmissibility or pore volume, after which `refresh_static_terms`
  recomputes `T_k`. Static terms are never recomputed otherwise.

### 1.9 Precision and units

- U1 (B) The kernel computes in float64 whatever `bores.precision` says. Cast inputs once at
  workspace build. Property caches stay in the case dtype but are float64 for runs (Q6).
- U2 (B) Units. The kernel works in the case's own unit system (FIELD: psi, ft, day, lbm, cP) with
  three scalars precomputed once: `c_D` (Darcy flow constant), `γ` (hydrostatic gradient factor)
  and `f` (`get_stb_to_volume_factor`, ft³/STB in FIELD, 1 otherwise). No conversions happen inside
  kernels. Time comes from `Timer` in the system's time unit.

## 2. Equations, variables and switching

### 2.1 Conservation equations (mass basis)

For cell `i`, component `c ∈ {o, w, g}` (oil, water, gas order, as in `wells`):

`R_c,i = (M_c,i(x) − M_c,i^n) / Δt + Σ_k s_ik F_c,k + Q_c,i^well + Q_c,i^bc = 0`

- Here `s_ik = +1` if `i` is the owner of connection `k` and `−1` otherwise. Sources are positive
  out of the reservoir, so production is positive.
- Accumulation `M_c,i = PV_i(p) Σ_α ξ_cα S_α`, with partial densities (mass of component c per
  reservoir volume of phase α):
  - `ξ_ww = ρw_sc / Bw`, `ξ_gw = Rsw ρg_sc / (f Bw)`
  - `ξ_oo = ρo_sc / Bo`, `ξ_go = Rs ρg_sc / (f Bo)`
  - `ξ_gg = ρg_sc / Bg`, `ξ_og = Rv ρo_sc f / Bg`
  - These match `ρo = (ρo_sc + Rs ρg_sc / f) / Bo` and `ρg = (ρg_sc + Rv ρo_sc f) / Bg` as
    `pvt/data.py` defines them, so `Σ_c ξ_cα = ρ_α`. Test this identity.
- Flux on connection `k = (a, b)` (owner a, neighbour b): `F_c,k = T_k Σ_α Λ_cα[u_α] ΔΦ_α,k`
  - `Λ_cα = ξ_cα kr_α / μ_α`
  - `ΔΦ_α,k = (p_α,a − p_α,b) − ρ̄_α,k γ (d_a − d_b)` with `ρ̄ = ½(ρ_α,a + ρ_α,b)`. This is the same
    convention as today's cache. Hydrostatic means zero.
  - Upwind `u_α = a if ΔΦ_α,k ≥ 0 else b`, deterministic tie-break toward the owner.
  - `T_k = c_D · T_geom,k · m_k(p)` for faces, and `T_nnc,k · m_k(p)` for NNCs.
- Phase pressures: oil reference `p_w = p − Pcow`, `p_g = p + Pcgo`. Gas-water (water reference)
  `p_g = p + Pcgw`. All are zero when capillary effects are
  off.
- Absent phases and components are not stored. Each run picks a compact component index map
  `component_row[3]` and a list of active (component, phase) pairs, `PAIRS` (up to six:
  `ww, gw, oo, go, gg, og`), so kernels loop only over what exists.
- Scaling for norms and linear solve: divide equation c by a run-constant reference density
  `ρ_ref,c` (the PV-weighted initial `ξ_cc`). This keeps component residuals comparable across gas,
  oil and water without changing the solution.

### 2.2 Primary variables and equation sets per phase combination

Variables are ordered `(p, Sw, X)` and truncated for fewer phases. Equations are ordered by the
compact component order. `nv = nc` always.

- Three-phase, oil/water/gas (any of DISGAS, VAPOIL): `x = (p_o, Sw, X)`, equations
  `(oil, water, gas)`. Tags:
  - `GAS_PRESENT_OIL_PRESENT` (`X = Sg`; `So = 1 − Sw − Sg`; `Rs = Rs_max(p)` if DISGAS else
    constant; `Rv = Rv_max(p)` if VAPOIL else 0)
  - `GAS_ABSENT` (`X = Rs`, needs DISGAS; `Sg = 0`)
  - `OIL_ABSENT` (`X = Rv`, needs VAPOIL; `So = 0`, `Sg = 1 − Sw`)
- Oil-water (dead oil): `x = (p_o, Sw)`, equations `(oil, water)`, no tags.
- Oil-gas (no water): `x = (p_o, X)`, with `Sw` fixed at the cell's connate value given by the
  tables, equations `(oil, gas)`, the same three tags as three-phase. (Verify that satfunc supports
  this combination. If it does not, refuse it in Stage 1 and lift that in Stage 4.)
- Gas-water (including CO2STORE): `x = (p_w, X)`, equations `(water, gas)`. Tags:
  - `GAS_PRESENT` (`X = Sg`; `Sw = 1 − Sg`; `Rsw = Rsw_sat(p_w)` if DISGASW)
  - `GAS_ABSENT` (`X = Rsw`, needs DISGASW; `Sg = 0`)
- Single phase (water, oil or dry gas): `x = (p)`, one equation, no tags.
- Rsw in three-phase models: Rsw is saturated where gas is present and frozen at its step-start value
  where gas is absent (explicit), with a warning at build. Q4 explains why a fourth unknown is not
  added.
- Not supported (refused at build): VAPWAT (P5), and miscible Todd-Longstaff (`PhysicsOptions.miscibility
  != "immiscible"`) until its own stage.
- Frozen saturation pressure (`freeze_saturation_pressure`): `Rs` and `Rv` come from the frozen
  `Pb`/`Pd` and are never variables. The `GAS_ABSENT` and `OIL_ABSENT` tags are disabled, and
  `X = Sg` is clamped at zero.
- DRSDT and DRVDT: `Rs_max(p) = min(Rs_sat(p), Rs^n + DRSDT·Δt)` (and the same for Rv). Every
  saturated relation and switching test uses `Rs_max`. Its derivative is `dRs_sat/dp` where the
  curve binds and 0 where the cap binds.

The derivatives of the derived quantities against `x` are fixed by the tag. The chain-rule kernel
(Phase 2.1) applies them by branching:

- `dSw/dx = (0, 1, 0)` and `dSg/dx = (0, 0, 1)` under `X = Sg`, else 0.
- `dSo/dx = −dSw/dx − dSg/dx`, except under `OIL_ABSENT`, where it is 0 and `dSg/dx = (0, −1, 0)`.
- `dRs/dx = (dRs_max/dp, 0, 0)` when saturated and `(0, 0, 1)` under `GAS_ABSENT`.

### 2.3 Switching logic

Switching is one parallel numba kernel `apply_variable_switching` run after each chopped update.
It is race-free (each cell writes only itself). It counts switches per cell in an int8 array that
is reset at step start. With `ε = switch_tolerance` and a per-cell lock once
`switch_count ≥ maximum_switches_per_step`:

- `X = Sg`, `Sg < −ε`:
  - With DISGAS and `So > s_min` (`PhaseOptions.oil_presence_saturation`, default 1e-6): switch to
    `GAS_ABSENT` with `Rs = Rs_max(p)`. The gas that was there is about zero. The negative `Sg`
    undershoot is discarded, and the next residual restores its mass.
  - Otherwise clamp `Sg = 0` and keep the tag. Water-zone cells with `So ≈ 0` must not take
    `X = Rs`, because there `∂M_g/∂Rs = PV ξ' So ≈ 0` and the gas row is singular.
- `X = Sg`, `So < −ε` with VAPOIL and `Sg > s_min`: switch to `OIL_ABSENT` with `Rv = Rv_max(p)` and
  `Sg = 1 − Sw`.
- `X = Rs`, `Rs > Rs_max(p)(1 + ε)`: gas appears. Switch to `X = Sg`. The excess dissolved gas
  becomes free gas, so the gas mass is unchanged:
  `Sg = (Rs − Rs_max) · ρg_sc So / (f Bo ξ_gg)`, clipped to `[0, 1 − Sw]`. Then `So = 1 − Sw − Sg`
  and `Rs = Rs_max`.
- `X = Rs`, `Rs < 0`: clamp to 0.
- `X = Rv`, `Rv > Rv_max(p)(1 + ε)`: oil drops out. Switch to `X = Sg` with
  `So = (Rv − Rv_max) ρo_sc f Sg / (Bg ξ_oo)` (mass preserving), clipped, then `Sg = 1 − Sw − So`.
- Gas-water: `X = Sg`, `Sg < −ε` → `GAS_ABSENT` with `Rsw = Rsw_sat(p_w)`.
  `X = Rsw`, `Rsw > Rsw_sat(1 + ε)` → `X = Sg` with the mass-preserving `Sg`.
- Threshold hysteresis: leaving a state needs a violation by `ε` on the far side, and entering puts
  the new variable strictly inside its region (the mass-preserving value). One iterate cannot flip a
  cell back and forth around a single threshold.
- The kernel returns the number of switches this iteration. A step whose last two iterations
  switched more than `0.1%` of the cells and did not converge counts as oscillating (phase 3.2).

## 3. Package layout

New package `src/bores/solvers/`, about 300-700 lines per module. Shared modules live at package
level so that IMPES and sequential implicit can reuse them. FIM-specific control lives in
`implicit/`.

- `solvers/__init__.py`: public API (`build_solver_workspace`, `solve_timestep`, `Formulation`).
- `solvers/formulation.py`: `PhaseSystem` (compact component order, `PAIRS`, `nv`, which tags are
  allowed, built from `Phases` and `PhysicsOptions`), `VariableTag` (int8 IntEnum), and
  `Formulation` (FIM now; `IMPES` and `SEQUENTIAL` reserved). Refusals for unsupported physics.
- `solvers/topology.py`: active-cell maps, unified connections, row-connection CSR, BSR pattern,
  slot maps, boundary-face rows, perforation rows. Built once.
- `solvers/workspace.py`: `SolverWorkspace` (NamedTuple of NamedTuples, all preallocated),
  `build_solver_workspace(case, simulation_workspace)`.
- `solvers/variables.py`: unpack `x` and tag to physical arrays (written into
  `ReservoirWorkspace`), the update kernel with chopping, switching, clamping, and snapshot/restore.
- `solvers/properties.py`: calls the existing `compute_satfunc_cache` and `compute_pvt_cache` (with
  P1 regimes), then the numba chain-rule kernel to the `CellProperties` arrays.
- `solvers/accumulation.py`: numba accumulation and step-start mass.
- `solvers/flux.py`: numba inline phase-flux functions (value and owner/neighbour derivatives).
- `solvers/boundary.py`: numba boundary-face and aquifer contributions, and the aquifer rank-one
  operator data.
- `solvers/wells.py`: gather (W1), the local well solve call, mass-rate conversion, residual scatter
  and diagonal blocks, and the Schur data `(B, C, D, W)` per well.
- `solvers/assembly.py`: `assemble_system(workspace, dt)`, the fused row kernel plus the well and
  boundary passes.
- `solvers/convergence.py`: numba CNV/MB partial reductions and the `ConvergenceReport` NamedTuple.
- `solvers/linear/operator.py`: `SchurOperator` (BSR matvec plus well and aquifer terms, numba)
  wrapped as a scipy `LinearOperator`, and `materialize` (explicit CSR, small systems and tests).
- `solvers/linear/bsr.py`: numba BSR matvec, block-diagonal inversion, row scaling.
- `solvers/linear/ilu.py`: block ILU(0) with symbolic factorisation once and numeric per iteration.
- `solvers/linear/cpr.py`: numba pressure-weight and reduced-matrix kernels into a fixed CSR
  pattern, pyamg setup and reuse, the two-stage apply.
- `solvers/linear/solve.py`: `solve_newton_system(...)` (Krylov choice, fallbacks, direct
  threshold), reusing the registries in `solvers/linear/registry.py`.
- `solvers/implicit/newton.py`: the Newton loop, relaxation, line search, oscillation and stagnation
  detection, `NewtonResult`.
- `solvers/implicit/step.py`: `solve_timestep`, which snapshots, runs Newton, then on acceptance
  commits (hysteresis, aquifers, well volumes, MBE) or restores on failure.
- `solvers/diagnostics.py`: `IterationRecord` and `StepRecord` NamedTuples, a fixed-size ring
  buffer, logging helpers.
- `simulation/run.py`: `run(case, *, ...) -> Generator[BlackOilModelState, None, RunSummary]` and
  `stream(case, store, ...) -> DataStream`. Composition only.
- Codemap: add `.agents/codemap/solvers.md`, update `simulation.md`, `blackoil/overview.md`,
  `wells.md`, `reservoir.md` and the README "Work in progress" section as each stage lands.

## 4. Memory layout and ownership

Sizes use `n` active cells, `m` connections (about 3n for hexahedral grids), `nb = n + 2·(unique
neighbour pairs)` BSR blocks and `nv ≤ 3`. Everything is float64 unless marked int32, and no int64
is used unless nnz exceeds 2³¹.

Run-long, allocated once in `build_solver_workspace`:

- Topology (int32):
  - `row_to_cell (n)`, `cell_to_row (n_cells_total)` (−1 for inactive)
  - `conn_cells (m, 2)` as rows, `conn_T (m)`, `conn_gdz (m) = γ (d_a − d_b)`
  - `row_conn_ptr (n+1)`, `row_conn_id (2m)`, `row_conn_sign (2m, int8)`, `row_conn_slot (2m)`
    (BSR block of (row, other row)), `diag_slot (n)`
  - BSR `indptr (n+1)`, `indices (nb)`
  - boundary faces: `bface_row`, `bface_T`, `bface_gdz`, `row_bface_ptr/ids`
  - perforations: `perf_row (n_perf)`, `row_perf_ptr/ids`
- Static physics:
  - `pv_ref (n)`, `inv_pv_ref (n)`
  - `rho_sc (n, 3)` gathered from each cell's PVT region
  - `rho_ref (nc)`
  - scalars `c_D, γ, f`
- State:
  - `x (n, nv)`, `tag (n, int8)`, `switch_count (n, int8)`
  - step-start copies `x_n, tag_n`, `M_n (n, nc)`, `Rs_n, Rv_n` for DRSDT
- `CellProperties`, C-contiguous AoS per cell, because the row kernel gathers neighbours at random
  and wants one cell's data in one or two cache lines:
  - `p_phase (n, 3)`, `dp_phase (n, 3, nv)`
  - `rho (n, 3)`, `drho (n, 3, nv)`
  - `Lam (n, P)`, `dLam (n, P, nv)` (P = number of active pairs, ≤ 6)
  - `M (n, nc)`, `dM (n, nc, nv)`
  - About 60 floats per cell for three phases.
- System:
  - BSR `values (nb, nv, nv)`, row-major blocks with equation then variable
  - `residual (n, nc)`, `dx (n, nv)`, `scaled residual` view
- Linear:
  - ILU(0) `factor_values (nb, nv, nv)` plus the precomputed update triplet CSR
  - CPR `weights (n, nv)` and pressure CSR `values (nb)`, sharing `indptr`/`indices` with the BSR
    pattern
  - pyamg hierarchy (owned by pyamg, rebuilt per policy)
- Wells:
  - `WellCouplingBuffers`: flat connection fluids and derivatives sized to all compiled
    perforations
  - per-well Schur data: `B (n_perf, nv)`, `C (n_perf, nc)`, `D (n_wells)`, and the dense
    `W` blocks stored CSR by well only for friction wells
  - wells snapshot (W4)
- Aquifers: `w_face`, `owner_row` and per-iteration `drate_dp (n_aq)` for the rank-one term.
- Diagnostics: ring buffer of `IterationRecord` (fixed capacity).
- Footprint for three phases: about 500 B per cell for properties, 500 B for the Jacobian, 500 B
  for ILU, about 150 B for CPR, plus the existing PVT and satfunc caches (about 900 B). That is about
  2.5 KB per cell, about 250 MB at 100k cells. Dropping the face transmissibility cache from the run
  path (1.3) saves about 700 B per cell.

Per step: `M_n`, the snapshots and the aquifer step coefficients (B4) are computed into run-long
arrays. `Δt` is a scalar.

Per iteration: every `CellProperties` array, `values`, `residual`, the Schur data, the CPR values
and the ILU factors are overwritten in place. The only allocations left in the loop are inside
scipy Krylov, pyamg setup, and the Python-level PVT and satfunc cache layers (S4 and P6 shrink
these).

## 5. Numba policy

- `@numba.njit(cache=True, error_model="numpy", boundscheck=False)` on every kernel.
  `parallel=True` only on row-, cell- or connection-parallel kernels whose writes are disjoint.
  Small device functions get `inline="always"` (one phase's flux, a 3×3 solve).
- fastmath is off in residual, property and switching kernels: NaN checks must survive and both
  rows of a connection must produce bitwise-identical flux. `fastmath={"contract", "reassoc"}` is
  allowed only in BSR matvec and ILU triangular solves.
- Exact conservation: row `i` evaluates every incident connection in its canonical (owner,
  neighbour) orientation through the same function and applies `s_ik`. Both rows compute identical
  values, so interior fluxes cancel bitwise in `Σ_i R_c,i`. A test checks this.
- Race-free parallel assembly is row-centric. Each row computes its own accumulation, its incident
  connection fluxes and its boundary faces, and writes only its residual row, its diagonal block and
  its off-diagonal slots. Every flux is computed twice (once per row). That is cheaper than storing
  per-connection derivative blocks (2·m·nc·nv floats, about 54 floats per cell) and needs no colouring.
  Wells and aquifers scatter in a serial numba loop over perforations and faces, which are few.
- Deterministic reductions: CNV and MB norms reduce over fixed-size chunks (4096 rows) into a
  preallocated `(n_chunks, nc)` partials array, then serially. Results do not depend on the thread
  count.
- Arguments: hot kernels take plain arrays or small NamedTuples (≤ 20 fields) and unpack to locals
  at the top. The existing cache style works, but very large tuples slow compilation and fragment
  the cache. Dtypes are fixed (float64, int32, int8) so each kernel has exactly one specialisation.
- Generic kernels take `nv`, `nc` and `P` from array shapes. Loops of length ≤ 3 cost nothing.
  Specialise per phase system only if profiling demands it.
- Threading layer: read `numba.threading_layer()` at workspace build and warn on `workqueue`
  (unsafe for concurrent use and nested `prange`). Never call a `parallel=True` kernel from inside
  another parallel region. The compiled wells pass is already parallel, so call it from the Python
  level. Note the MKL numpy plus numba OpenMP runtime clash (libiomp vs libgomp) in the docs, and
  prefer `tbb` or `omp` through `NUMBA_THREADING_LAYER`.
- Compile time: `warm_up_kernels(workspace)` runs every kernel once on a 2-cell problem at
  workspace build so that the first step's timing is honest. With `cache=True` later runs load
  from cache.
- Debug: a `make test-solvers-checked` target runs the kernel tests with `NUMBA_BOUNDSCHECK=1`.

## 6. Stage 1: foundations (prerequisites, topology, workspace)

Goal: every value and derivative the Jacobian needs exists and is verified. The run-long
structures are built, and no residual exists yet. Phases 1.1, 1.2 and 1.3 are independent. Phase
1.4 needs 1.3. Phase 1.5 needs 1.1.

### Phase 1.1: PVT and saturation function gaps

- Implement P1 (regime keywords on `compute_pvt_cache` and `compute_physics_cache`), P2 (docstrings
  and FD tests), P3, P4, P6 (region indices), S1 (`dpcgw_dsw`).
- Tests (`tests/blackoil/caches/test_pvt.py`, `test_satfunc.py`, new parametrised classes):
  - `TestImposedRegime`: an undersaturated cell with `Rs` above `Rs_sat` keeps its `Rs` and gets
    finite derivatives.
  - `TestSaturatedDerivatives` and `TestUndersaturatedDerivatives`: central FD against the
    cache per table kind, at mid-interval points (C¹ PCHIP; linear tables avoid knots).
  - `TestHysteresisDerivatives` across the reversal point (S2).
  - `TestScaledDerivatives` (S3).
- Done when every derivative field the kernel reads has an FD test for every table kind it
  supports, and P1 leaves current behaviour unchanged when no regime is given (existing tests
  pass).

### Phase 1.2: boundary, rock, wells and units gaps

- B1 and B2 (fields, compile to int8 arrays, deck defaults: aquifers WATER, reservoir basis), B5
  (sign doc and test).
- R1 and R2 (pore volume and transmissibility multiplier with derivatives, into `out`).
- G1 (`get_darcy_flow_constant`, NNC versus face test), G2 test.
- W1 (gather kernel and `WellCouplingBuffers`), W2 (Rsw in well fluids), W3 and W8 (verify, fix if
  needed), W4 (snapshot and restore).
- Done when all have tests. In particular, `TestDarcyFlowConstant`: a well and a connection between
  the same two pressures with matched geometry give rates in the same units.

### Phase 1.3: topology (`solvers/topology.py`)

- `build_active_cell_map(grid, pore_volumes, minimum_pore_volume) -> ActiveCells(row_to_cell,
  cell_to_row)`.
- `build_connections(grid, transmissibilities, active, darcy_constant, gamma) -> Connections(cells,
  T, gdz, kind)`: interior faces then NNCs, inactive ones dropped, `T == 0` connections dropped (log
  the count).
- `build_block_pattern(n_rows, connections) -> BlockPattern(indptr, indices, diag_slot)`:
  numba counting sort of the unique (row, col) pairs plus the diagonal, sorted columns per row.
- `build_row_connections(pattern, connections) -> RowConnections(ptr, conn_id, sign, slot)`: each
  connection appears twice. Duplicate pairs (G4) map to the same slot.
- `build_boundary_rows(grid, compiled_bc, active)` and `build_perforation_rows(compiled_wells,
  active)`. A perforation in an inactive cell is shut, with a warning.
- Tests (`tests/solvers/test_topology.py`):
  - Every connection appears exactly twice, with opposite signs.
  - Slot `(i, j)` exists if and only if `(j, i)` does.
  - Duplicate pairs share a slot.
  - The pattern matches `scipy` built from the connections.
  - Inactive cells have no row.
  - Grids: Cartesian, corner-point with faults (`data/cart2d_fault.grdecl`), Voronoi, NNC deck.

### Phase 1.4: formulation and workspace (`formulation.py`, `workspace.py`, `variables.py` part 1)

- `PhaseSystem.from_phases(phases, physics_options)` sets `nc`, `PAIRS`, allowed tags, and raises
  for unsupported physics.
- `build_solver_workspace` allocates everything in section 4, computes static terms, sets initial
  `x` and `tag` from `ReservoirWorkspace` (tag from `Sg > s_min` and `Rs` against `Rs_sat`), and
  warms up kernels.
- `unpack_variables(x, tag, ..., out_reservoir_workspace)` (numba) writes `Sw, So, Sg, Rs, Rv, Rsw`
  into the existing `ReservoirWorkspace` arrays. That one copy is the physical state, so nothing is
  duplicated.
- Tests:
  - `x → physical → x` round trip per tag and phase system.
  - Initial tags agree with the initial state for SPE1 (undersaturated) and for a gas-cap case.
  - Refusals (VAPWAT, miscible) raise `ValidationError` naming the option.

### Phase 1.5: verification harness

- `tests/solvers/factories.py`: tiny cases per phase system (3×1×1, 3×3×2, a 2-cell NNC, a
  Voronoi 6-cell), built from `tests/factories.py` (`make_grid`, `make_phases`,
  `DEAD_OIL_WATER_DECK`, the SPE1 gas-water variant).
- `tests/solvers/helpers.py`: `finite_difference_jacobian(residual_fn, x, tag, step)` (central,
  with per-variable relative steps).
- Done when the harness builds every phase system in under a second each.

## 7. Stage 2: residual and Jacobian

Goal: `assemble_system` produces an exact residual and analytic Jacobian (BSR plus Schur data) for
every phase system, with wells and boundaries, verified against finite differences. Phases 2.1-2.3
are sequential. Phases 2.5 and 2.6 can run in parallel after 2.4.

### Phase 2.1: properties and chain rule (`solvers/properties.py`)

- `evaluate_properties(workspace)`:
  1. unpack (1.4)
  2. `compute_satfunc_cache(..., out=)` with history read-only
  3. `compute_pvt_cache(..., oil_regime=, gas_regime=, water_regime=, out=)` from the tags (P1)
  4. `R1` pore volumes
  5. numba `build_cell_properties(...)`
- `build_cell_properties` (parallel over rows) computes, per cell:
  - `dS/dx` from the tag (2.2)
  - `dkr/dx = dkr/dS · dS/dx`
  - `dPc/dx`, and from it `p_α` and `dp_α/dx` (pressure column 1 plus Pc terms)
  - PVT properties at phase pressures: `dq/dx = dq/dp · dp_α/dx + dq/dR · dR/dx`, where `R` is the
    cell's Rs, Rv or Rsw and is used only where the tag makes it a variable (P8)
  - `ξ_cα` and derivatives
  - `Λ_cα = ξ_cα kr_α/μ_α` and derivatives
  - `ρ_α` and derivatives
  - `M_c = PV Σ ξ_cα S_α` and `dM/dx` (with `dPV/dp`)
- Tests: `TestCellPropertyDerivatives`, parametrised over phase system × tag × {Pc on, off} ×
  {hysteresis on, off} × {scaling on, off}, central FD of every `CellProperties` output against `x`
  (rtol 1e-6, atol scaled). Also `Σ_c ξ_cα = ρ_α` (identity) and `M` against
  `reservoir/mass.compute_masses` (an independent implementation).

### Phase 2.2: accumulation and the fused row kernel (`accumulation.py`, `flux.py`, `assembly.py`)

- `compute_step_start_mass(workspace)` fills `M_n` once per attempt.
- `assemble_rows(...)` (parallel over rows) does, for row `i`:
  - `R[i] = (M[i] − M_n[i]) / Δt`, `diag = dM[i] / Δt`
  - for each incident connection, for each phase: `ΔΦ`, upwind, then
    - `F_c += T Λ_cα[u] ΔΦ`
    - `dF/dx_a = T (δ_ua dΛ[u] ΔΦ + Λ[u] (dp_α[a] − ½ drho_α[a] gdz))`
    - `dF/dx_b` likewise with signs
  - scatter `s·F` to `R[i]`, `s·dF/dx_i` to the diagonal, `s·dF/dx_j` to the slot
  - the ROCKTAB transmissibility multiplier derivative is added when present
- `flux.py` holds `phase_flux(...)` as an `inline="always"` function returning the value and two
  derivative rows, so IMPES can reuse it with only its pressure columns.
- Tests (`tests/solvers/test_assembly.py`):
  - `TestInteriorConservation`: `Σ_i R_c,i·Δt` equals the total change in mass to round-off, with
    no wells and no-flow boundaries.
  - `TestFluxAntisymmetry`: bitwise equal and opposite.
  - `TestHydrostaticRest`: a single-phase column at constant density gives zero residual. A
    two-phase EQUIL accuracy-0 column gives `|R| < 1e-10·scale`.
  - `TestJacobianMatchesFiniteDifference`: all phase systems and tags on the tiny cases, away from
    `ΔΦ = 0`.

### Phase 2.3: switching, update, chopping (`variables.py` part 2)

- `apply_newton_update(x, dx, tag, ω, limits, ...)` (parallel):
  - relaxation `ω`
  - pressure chop `|Δp| ≤ maximum_pressure_change_relative·p`
  - per-cell saturation scaling, so that `max(|ΔSw|, |ΔSg|) ≤ maximum_saturation_change` with both
    scaled by the same factor
  - ratio chop
  - Appleyard rule: a saturation that starts above a critical or connate end point
    (`SWCR`/`SGCR` from the endpoint arrays) and would cross it stops at the end point plus 1e-6 in
    this iteration
  - clamps (`p > MINIMUM_VALID_PRESSURE`, `0 ≤ Sw ≤ 1`)
  - then `apply_variable_switching` (2.3)
- Returns the maximum chopped `|Δp|` and `|ΔS|` and the number of switches.
- Tests:
  - `TestVariableSwitching`: every transition in 2.3 per phase system; mass preserved to 1e-12
    relative at the instant of switching; locked cells stop switching; water-zone cells never
    take `X = Rs`.
  - `TestUpdateChopping`: the limits hold and directions are preserved.

### Phase 2.4: boundary conditions and aquifers (`solvers/boundary.py`)

- `assemble_boundary(...)` serial numba over boundary faces:
  - Dirichlet: TPFA with the half-transmissibility, gravity to the face, the inflow phase and `ξ` at
    face pressure taken from the cell (documented approximation), outflow upwinded from the cell
  - flux and PI faces: phase and basis from B1, converted to mass with the cell's `ξ` and their
    derivatives
  - aquifers: water mass rate, diagonal derivative, and the per-aquifer `drate_dp` and weights
    stored for the operator
- `compute_boundary_cache(...)` is called per iteration with `out=`. B4 moves the step-constant part
  to the step start.
- Tests:
  - 1D single-phase steady state between two Dirichlet ends gives a linear pressure profile
    (analytic, to 1e-10).
  - The mass of a flux boundary equals `flux·ρ·Δt`.
  - A 0D Fetkovich tank against the analytic exponential.
  - Carter-Tracy against `AquiferInfluenceTable` influx over several steps.
  - FD Jacobian including the aquifer rank-one term (through `materialize`).

### Phase 2.5: well coupling (`solvers/wells.py`)

- `couple_wells(workspace, iteration)`:
  1. gather (W1) connection fluids and derivatives from `CellProperties`, chain-ruled into
     `(p, Sw, X)` (zeros in absent slots for two-phase systems)
  2. `resolve_wells(...)` with view-returning callbacks (control and group freeze after iteration
     `well_control_freeze_iteration`, W6)
  3. `compute_well_derivatives` (fast path W5)
  4. convert surface component rates to mass (`ρ_sc` per component, `f` for oil in FIELD) and
     scatter `Q` into `R`
  5. own-cell derivative blocks at fixed BHP into the diagonal
  6. store `C = dQ/dBHP (n_perf, nc)`, `B = d(control)/dx (n_perf, nv)`, `D = d(control)/dBHP`, and
     the off-diagonal friction coupling `W` (friction wells only)
  7. add `−C_i D⁻¹ B_i` (the well's own-cell part of the Schur term) into the diagonal used by the
     preconditioner only, kept in a separate `diag_correction (n, nv, nv)` so the true operator
     stays exact
- Because wells are solved locally, the well residual is zero at each linearisation point. The
  Newton step therefore needs only the Schur operator, and `ΔBHP` is not carried (the next local
  solve recomputes BHP).
- BHP-controlled wells have `B = 0`, so there is no coupling term. Shut and stopped wells without
  flow contribute nothing.
- Tests:
  - `TestWellMassRates`: the scattered `Q` equals the workspace surface rates × `ρ_sc`.
  - `TestRadialInflow`: a single-phase BHP producer in a large homogeneous cell against
    `q = c_D·2π·WI·λ·Δp` (closed form).
  - `TestWellJacobian`: `S·v` against the FD directional derivative of the residual with wells
    re-solved, for BHP, ORAT, LRAT, RESV and THP producers, a gas injector and a crossflowing
    stopped well.
  - `TestWellSnapshot`: restore gives a bitwise-identical workspace.

### Phase 2.6: convergence measures (`solvers/convergence.py`)

- `compute_convergence(residual, inv_pv_ref, rho_ref, dt, partials) -> ConvergenceReport(cnv (nc),
  mb (nc), cnv_worst_row (nc), relaxed_pv_fraction_over (nc), residual_norm_2, finite: bool)`:
  - `CNV_c = Δt · max_i |R_c,i| / (ρ_ref,c · PV_i)`
  - `MB_c = Δt · |Σ_i R_c,i| / (ρ_ref,c · Σ PV)`
  - the pore-volume fraction of cells with `CNV > cnv_tolerance`, for the relaxed rule
- Tests: handcrafted residuals with known norms. A NaN anywhere sets `finite = False`. Results are
  identical across thread counts 1 and 4.

Stage 2 is done when every phase system assembles with wells, boundaries and aquifers, every
Jacobian piece matches FD, interior conservation is bitwise, and an assembly of a 100k-cell three-phase
case in steady state performs no NumPy allocation outside the PVT and satfunc layers (checked
by `scripts/benchmarks/assembly.py` with `tracemalloc`, not a unit test).

## 8. Stage 3: Newton, linear solve, timestep and run driver

Goal: end-to-end runs that yield states, for every phase system, with wells and aquifers. Phase 3.1
can start alongside Stage 2 (it needs only the pattern). Phase 3.2 needs 2.x and 3.1. Phase 3.3 needs
3.2. Phase 3.4 needs 3.3.

### Phase 3.1: linear solve (`solvers/linear/*`)

- `bsr.py`:
  - `bsr_matvec(indptr, indices, values, x, out)` (parallel over rows)
  - `invert_diagonal_blocks(values, diag_slot, out)`
  - `scale_rows(values, residual, rho_ref)`
- `operator.py`: `SchurOperator(workspace)` with `matvec(v) = A v + Σ_w (well term) + Σ_aq
  (rank-one term)`, all numba. `materialize()` returns an explicit scipy CSR (dense well outer
  products) for direct solves and tests.
- `ilu.py`:
  - `build_ilu0_symbolic(pattern) -> ILU0Plan` stores, for each row `i` and each `k < i` in row
    `i`, the list of `(slot_ik, slot_kj, slot_ij)` triplets (CSR), computed once.
  - `factor_ilu0(values, plan, out)`: block ILU(0), with `nv×nv` inverses of the pivots stored.
  - `solve_ilu0(factors, plan, r, out)`: forward and backward block substitution, serial (the
    level-scheduled parallel version is Stage 4).
- `cpr.py`:
  - `compute_pressure_weights(values, diag_slot, mode, out)`: quasi-IMPES `w_i = D_iiᵀ⁻¹ e_p`, or
    true-IMPES from `dM/dx` blocks
  - `reduce_pressure_matrix(values, weights, out_values)`: scalar CSR on the BSR pattern
  - AMG: pyamg `ruge_stuben_solver` (classical AMG suits M-matrix-like pressure systems), setup
    reused per `amg_reuse` (default: rebuild at Newton iteration 0 of each step, and when Krylov
    iterations exceed 1.5× the previous count), one V-cycle per apply
  - stage 2: block ILU(0) on the full matrix
  - `apply = x_p ← AMG(W r)`, `r' = r − A·prolong(x_p)`, `x = prolong(x_p) + ILU(r')`
- `solve.py`: `solve_newton_system(operator, rhs, preconditioner, options) -> LinearSolveResult(x,
  iterations, converged, residual)`:
  - right-preconditioned scipy `gmres` (`rtol`, `restart`, `maxiter`, a callback counting
    iterations)
  - fallbacks: CPR → block ILU0 → direct `splu(materialize())` if `n·nv ≤ direct_threshold`
  - direct solve straight away when the system is below `direct_threshold`
  - reuses `solvers/linear/registry.py` registries for named solvers, and its residual verification
- Tests:
  - BSR matvec against scipy `bsr_array`.
  - ILU(0) against a dense reference ILU(0) on random diagonally dominant block matrices.
  - The Schur operator against `materialize()`.
  - CPR+GMRES solves a heterogeneous 2D three-phase Jacobian (from a 30×30 SPE10 slice) in fewer
    iterations than ILU0+GMRES (a discriminating check, with fixed seed and a margin).
  - Fallback order is honoured when the first preconditioner fails.

### Phase 3.2: Newton loop (`solvers/implicit/newton.py`)

- `run_newton(workspace, dt, options) -> NewtonResult(converged, iterations, linear_iterations,
  reason: NewtonFailure | None, report: ConvergenceReport, max_dp, max_ds, switches)`. Each
  iteration:
  1. `evaluate_properties`
  2. `assemble_rows`
  3. `assemble_boundary`
  4. `couple_wells`
  5. `compute_convergence`
  6. stop if converged (CNV ≤ tol everywhere, or ≤ relaxed tol with the over-tolerance PV
     fraction ≤ `relaxed_pore_volume_fraction` after `strict_iterations`; MB ≤ tol; iteration ≥
     `minimum_newton_iterations`; wells settled with no switch in this iteration)
  7. fail if not finite
  8. linear solve of `S dx = −R` (scaled)
  9. `apply_newton_update` with the current `ω`
  10. oscillation and stagnation update
- Oscillation detection (OPM style): component `c` oscillates when `|r_k − r_{k−2}| < tol_osc·r_k`
  and `|r_k − r_{k−1}| > tol_osc·r_k`, using the CNV histories. If two or more components oscillate,
  or the switch count stays high (2.3), set `ω ← max(ω − relaxation_step, relaxation_minimum)`.
- Stagnation: `r_k > (1 − 1e-3)·r_{k−1}` for `newton_stagnation_patience` iterations with
  `ω = ω_min` → fail with `STAGNATED`.
- Optional backtracking line search (`line_search="backtracking"`): halve `ω` until the scaled
  2-norm of the residual decreases, up to `maximum_line_search_cuts`. Each trial costs one
  residual-only assembly (`assemble_rows(..., jacobian=False)`, a compile-time flag argument).
- Failures (`NewtonFailure` IntEnum): `MAX_ITERATIONS`, `NOT_FINITE`, `LINEAR_SOLVE`,
  `STAGNATED`, `WELL_FAILURE` (a `WellConvergenceError` from resolution).
- Tests:
  - Quadratic convergence on single-phase compressible flow: the ratio
    `log r_{k+1}/log r_k → ≈ 2` over the last iterations.
  - The oscillation detector fires on a synthetic history and not on a monotone one.
  - A NaN injected into PVT gives `NOT_FINITE` at the first iteration.
  - The relaxed CNV rule accepts only when the PV fraction is under the limit.

### Phase 3.3: timestep (`solvers/implicit/step.py`)

- `solve_timestep(workspace, model, timer, schedule_context) -> StepRecord`:
  1. `compute_step_start_mass`; snapshot `x, tag`, wells (W4)
  2. B4 aquifer step coefficients
  3. `run_newton`
  4. on success: `timer.is_acceptable(...)` with max dp and dS against `StepLimitOptions`, and MBE
     `= Δt·Σ R` per component in mass (exact)
  5. on acceptance:
     - `advance_phase_hysteresis_kernel`
     - `commit_boundary_conditions`
     - `accumulate_well_volumes`
     - cumulative component in/out totals (wells, boundaries, aquifers) for the material balance
       ledger
     - `timer.accept_step(...)`
  6. on failure or rejection: restore the snapshots, `timer.reject_step(...)` with the reason, retry
     until `Timer.maximum_rejections`, then raise `SimulationError` with the last
     `ConvergenceReport` and the worst cells (cell index, ijk if structured, component)
- Material balance ledger (`MaterialBalance` NamedTuple, cumulative per component): initial mass,
  current mass, cumulative well production and injection, boundary and aquifer influx, and the error
  `= (current − initial) + out − in`. It is checked to drift no more than `Σ` of the per-step MBEs.
  This replaces `simulation.old/material_balance.py`.
- Tests:
  - A step that fails at a large `Δt` is cut and succeeds at a smaller one, and the state after the
    retry equals a direct small-`Δt` run bitwise.
  - The ledger closes to 1e-10 relative over 20 steps with wells and an aquifer.

### Phase 3.4: run driver (`simulation/run.py`)

- `run(case, *, on_step: Callable[[StepRecord], None] | None = None, output: OutputOptions |
  None = None) -> Generator[BlackOilModelState, None, RunSummary]`:
  1. `case.sync_timer()`, build or reuse `case.workspace`, `build_solver_workspace`
  2. yield the initial state
  3. loop while `not timer.done`:
     - `schedule.advance(model, context)` at the step start
     - `refresh_static_terms` if `model_revision` changed
     - `solve_timestep`
     - schedule threshold events after acceptance
     - yield `load_model_state(workspace)` at report times (`time_targets`) and every
       `output_frequency` steps
  4. return a `RunSummary` (steps, cuts, Newton and linear totals, wall time per phase, the material
     balance ledger)
- `EndRun` actions stop cleanly.
- `stream(case, store=None, **kwargs) -> DataStream[BlackOilModelState]` wraps `run` for
  persistence and memory-bounded iteration.
- Timing: `time.perf_counter` around properties, assembly, wells, linear and update, accumulated in
  `RunSummary` (cheap, always on).
- Tests (integration, `tests/integration/test_fully_implicit.py`):
  - `TestPhaseSystemsRun`: oil-water, gas-water, three-phase, oil-gas and single-phase each run 10
    steps with total MBE < 1e-8 relative.
  - `TestYieldedStates`: states come at the report times, and the initial state is first.
  - `TestRunStopsOnEndRun`.

Stage 3 is done when SPE1 case 1 runs to completion in default settings, all integration tests
pass, and the run module stays under 300 lines.

## 9. Stage 4: robustness, physics completion, performance, validation

Goal: production quality. The sub-phases are independent of each other unless noted.

### Phase 4.1: validation against analytic and reference solutions (slow-marked where needed)

- 1D slightly compressible single-phase diffusion against the analytic `erfc` (semi-infinite) or
  the series solution (bounded). The error falls first order in `Δt` and second order in `Δx`
  (backward Euler and TPFA): check the observed order within ±0.3.
- 1D Buckley-Leverett waterflood (no Pc, no gravity, weak compressibility) against Welge's tangent
  construction: front saturation and position. The L1 error falls under refinement.
- Gravity segregation in a closed column: final state segregated, mass conserved to 1e-10.
- Solution-gas drive in 0D (one cell, one producer) against a Tarner/Havlena-Odeh material
  balance from the same PVT: the pressure where gas appears equals `Pb`, and the cumulative-production
  curve agrees within 1%.
- CO2 into brine (gas-water, DISGASW): dissolved plus free CO2 mass equals the injected mass, and
  `Rsw ≤ Rsw_sat` everywhere.
- Symmetry: a quarter five-spot on a symmetric grid gives fields symmetric about the diagonal to
  1e-8.
- Threads: results with 1 and 4 threads agree to 1e-12 relative (deterministic row assembly).
- SPE1 case 1 against OPM Flow's published summary (producer BHP, GOR, field pressure) within an
  agreed tolerance (needs Q7's reference data).
- A regression against the old solver has little value (IMPES heritage and Cartesian only). Do not
  gate on it. Use the v0 `examples/runs/spe1/results/spe1.h5` only as a qualitative check.

### Phase 4.2: robustness extras

- Upwind freezing: if a connection's upwind direction flips more than twice in a step, hold it for
  the rest of the step (a counter per connection, int8, run-long).
- Well-aware CPR: add each well's BHP row to the reduced pressure system ("CPRW") when Krylov
  iterations exceed a threshold on rate-controlled wells.
- Equilibration quiescence (`EQLOPTS QUIESC`): store the initial residual of an EQUIL state with
  accuracy > 0 and subtract it as a constant source, so that the initial state is at rest. Keep it
  optional and logged.
- Eisenstat-Walker forcing for `rtol`.
- Oil-gas without water, if refused in Stage 1. Rsw in three-phase, if Q4 says so.

### Phase 4.3: performance

- Profile with `scripts/benchmarks/fim.py` (SPE1, SPE9-like, Norne grid with synthetic PVT) and
  report the time split across properties, assembly, wells, linear and update.
- Compile the property layer: P6 region indices, P7 numba linear PVT, S4 write-into-buffer satfunc
  gathers and compiled tabulated two-phase relperm and Pc evaluators, R3 compiled pore volume.
  Target: no per-iteration NumPy allocation.
- Fuse `build_cell_properties` with the compiled property evaluators into one pass per cell when
  the tables allow it.
- Level-scheduled parallel ILU(0) triangular solves, with levels computed once from the pattern.
- AMG reuse policy tuning, and pyamg `keep=True` to reuse the aggregation.
- Optional reverse Cuthill-McKee row ordering, computed once at topology build and applied through
  `row_to_cell`, for cache locality and ILU quality.

### Phase 4.4: documentation

- Each module docstring states its equations and conventions. Add a `docs/user-guide/simulation/`
  page for the FIM kernel (equations, variables, switching, convergence, options), update the
  codemap and README.

## 10. Order of work and parallelism

1. Stage 1: phases 1.1, 1.2 and 1.3 in parallel, then 1.4, then 1.5.
2. Stage 2: phases 2.1 → 2.2 → 2.3, then 2.4, 2.5 and 2.6 in parallel. Phase 3.1 can start once
   1.3 exists.
3. Stage 3: 3.2 → 3.3 → 3.4.
4. Stage 4: 4.1 starts as soon as 3.4 runs anything. 4.2, 4.3 and 4.4 are independent.

Each phase lands as its own commit series with its tests, and its codemap update in the same change.

## 11. Risk register

- R-1 PVT regime conflict (P1) breaks Newton at bubble-point crossings. Likelihood high if
  ignored. Mitigated by imposed regimes and by tests across the bubble point.
- R-2 Singular rows in water-zone cells or cells without gas (X = Rs with So ≈ 0). Mitigated by the
  switching rule `So > s_min` before `X = Rs`, and a block-diagonal condition check in debug mode.
- R-3 Spurious initial flow from EQUIL with accuracy > 0 or a mismatched depth source. Mitigated
  by one depth convention (G2), the hydrostatic rest test, and optional quiescence (4.2).
- R-4 Well control and group ping-pong inside Newton. Mitigated by freezing after N iterations
  (W6), limits checked once more at convergence, and the oscillation relaxation.
- R-5 Non-smooth drawdown at zero or crossflow (W8), and upwind flips. Mitigated by the continuity
  test, upwind freezing (4.2) and relaxation.
- R-6 Hysteresis discontinuity at the reversal (S2). Mitigated by the continuity test, with history
  frozen within the step.
- R-7 Linear solver weakness with rate-controlled wells (the Schur term is not in the
  preconditioner). Mitigated by the diagonal correction, CPRW (4.2) and direct solve for small
  systems.
- R-8 Python overhead in the PVT and satfunc layers dominating small and medium cases. Mitigated by
  Stage 4.3 compilation. Measure first.
- R-9 Memory at 1M cells (about 2.5 GB). Mitigated by dropping the face caches from the run path,
  int32 indices, and no per-connection derivative storage.
- R-10 Numba compile time and cache fragmentation (many kernels, many dtypes). Mitigated by fixed
  dtypes, small argument tuples, warm-up and `cache=True`.
- R-11 Threading-layer conflicts (MKL OpenMP vs numba) and nested parallelism. Mitigated by the
  build-time check and no nested `prange`.
- R-12 Unit inconsistency (interior T versus NNC T, `f` factor, Darcy constant). Mitigated by G1
  tests and one source of constants.
- R-13 Schedule edits that change static terms silently. Mitigated by the `model_revision` check.
- R-14 Scope creep (VAPWAT, miscible, multisegment wells). Mitigated by explicit refusals and Stage
  4 or later items.

## 12. Open questions for the owner (with recommendations)

- Q1 Conservation basis. Recommend mass (lbm or kg). It is uniform across all unit systems and
  CO2STORE, matches the existing `compute_masses` and Timer MBE limits, and the surface-volume form
  differs only by a constant factor per component.
- Q2 Well coupling. Recommend solving wells locally every Newton iteration plus a matrix-free Schur
  complement. This reuses the wells module whole and keeps the matrix pattern fixed. The
  alternative, BHP unknowns in the global matrix, adds rows but needs a CPR variant and duplicates
  control logic.
- Q3 Package. Recommend `src/bores/solvers/` (FIM under `solvers/implicit/`), with new linear
  kernels in `solvers/linear/` and `solvers/linear/registry.py` kept as the generic registry.
- Q4 Rsw in three-phase models. Recommend saturated-or-frozen (explicit) until there is demand,
  matching OPM, which supports dissolved gas in water only with gas-water. Full support needs a
  fourth unknown and a partition rule.
- Q5 VAPWAT. Recommend refusing it with an error until PVT carries water-vapour data.
- Q6 Precision. Recommend forcing float64 in the kernel and property caches during runs,
  whatever `bores.precision` says.
- Q7 Reference data and caches. Recommend committing OPM Flow's SPE1 summary as a CSV under
  `data/reference/` for the slow regression test, and making
  `SimulationWorkspace.transmissibilities` and `physics.mobility` lazy, built only for summaries.

## Deferred: DISGASW together with oil (decided, not built)

Dissolved gas in water in a three-phase (oil, water, gas) model is deferred. Until it is built the
solver refuses the combination, or treats `Rsw` as saturated or frozen (Q4). It is not part of the
work in this plan and is not to be started without the owner asking.

- Closure chosen by the owner: equal degree of saturation, `Rsw = Rsw_sat(p) * Rs / Rs_sat(p)` when
  there is no free gas, with three unknowns per cell.
- It also needs the dissolved gas of produced water in the wells' reported surface gas (W2:
  `ConnectionFluids` carries no `Rsw`), which touches `ConnectionFluids`, the sample, the
  perforation workspace and the derivatives.
- Open owner decisions: Q4 and Q5.

## Status of the remaining items (latest)

Done: group targets (`GCONPROD`) under group control, THP limits through a surface sample, a full
run that shuts and reopens a well, well failures that cut the step, the `yield_states` run
generator with `bores.stop` and `bores.running`, an assembly that allocates nothing (tested), the
component masses against `reservoir.mass`, the linear solver chosen by system size (benchmark in
`scripts/benchmarks/step_cost.py`), capillary pressure and endpoint-scaled scenarios in the
Jacobian tests, and the validations Buckley-Leverett, solution gas drive, five-spot symmetry,
thread determinism and a non-neighbour connection.

Also done since: SPE1 against OPM Flow (`data/reference/spe1_opm_flow.csv`, `tests/validation/test_spe1_reference.py`),
a faulted corner-point grid end to end (cells across a fault are joined by the face area they
share, so no NNCs are generated from geometry and none are needed), the material balance ledger
(`RunSummary.ledger`: in place, injected, produced, boundary inflow, error), a computed gas-liquid
surface tension (Baker and Swerdloff, a numba kernel), and Eisenstat-Walker forcing for iterative
linear solves (`NewtonOptions.eisenstat_walker`), a block ILU(0) preconditioner as the default, and
upwind freezing (`SolverWorkspace.upwind`, held after more than two direction changes in a step),
and a quiescent start (`EQLOPTS QUIESC`, `SolverWorkspace.quiescent_source`).

Not done, and why:
- CO2 into brine (the one xfail): the injector cell flips between dissolving and free gas and
  Newton stalls above a step of about 1e-3 day. A backtracking line search and a lagged injector
  mobility derivative did not help. See `.agents/codemap/solvers.md`.
- GMRES with CPR stalls below a relative tolerance of 1e-5 on large systems; BiCGSTAB with CPR
  does not. The block ILU(0) kernel is built and is the default preconditioner (`"block_ilu"`). A
  BSR matvec (scipy's is already compiled) and float32 preconditioner factors are not built.
- Rsw in the wells' reported surface gas: it touches `ConnectionFluids`, the perforation
  workspace and the well derivatives, and belongs with the deferred DISGASW work. The solver's
  own component balance already counts gas dissolved in water.
- Nothing from Phase 4.2 is left. Well-aware CPR (CPRW) is met by the formulation: a well's
  bottom-hole pressure is condensed into its cells' equations (`dbhp/dx` in `bhp_response`), so the
  matrix every preconditioner is built from, the pressure stage of CPR included, already carries the
  wells' coupling as the cross entries. A test checks that.
