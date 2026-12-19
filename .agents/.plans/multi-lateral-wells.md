# Multi-lateral wells (WELSEGS/COMPSEGS branch != 1)

## Status
- Done and committed: phase 1 (friction follows the walk direction, `walk_signs`,
  `combine_segment_drop`), phase 2 (main-bore deck fixes) and phase 3 (data model and compile).
- Phase 3 as built: `Perforation.branch`, `WellLateral` and `Well.laterals`, with
  `Well.get_trajectory(branch)` and `Well.validate_branches`. Compiled: `branch_indices` per
  connection, and per well `branch_offsets`, `branch_numbers`, `branch_parents`,
  `junction_measured_depths` and `junction_depths`. Decompile needed no change, since it evolves
  the original `Well`.
- Not done in phase 3: the branch column in `build_perforation_dataframe`. That frame is built
  from per-perforation state, not the compiled arrays, and nothing reads the column yet.
- Decisions made: branch-level model only (no per-segment nodes); junctions shallower than the
  reference MD keep raising `NotSupportedError`; deck laterals need no x/y, since `COMPDAT` owns
  their cells.
- Phase 4 as built: `BranchTree` (per-connection `branch_indices` plus the lateral arrays) travels in
  `PerforationWorkspace.branches`; `plan_tree_walk` (numba) plans the walk, delegating to
  `plan_connection_walk` when there are no laterals, so a single bore is unchanged. Nodes are the
  connections and then one junction per lateral; `ConnectionWalk` gained `end_nodes` and
  `node_count`, and every correlation's two walk kernels read fluids at `connection_indices`, the
  previous pressure at `previous_indices` and write at `end_nodes`. The hydrostatic walk moved
  onto the same plan (it used to sort by true vertical depth and treat everything deeper as flow
  beneath). `compile_well_system` refuses a lateral whose main-bore junction is above the
  reference (`NotSupportedError`). Trees use the dense derivatives (the by-segment fast path is
  skipped when a well has laterals).
- Phase 6 done: `apply_well_segments` reads every branch (`get_trajectory_stations`), builds `WellLateral`s, sets `Perforation.branch` and the well's reference depth from `WELSEGS` item 2. Tests: `tests/wells/test_deck.py::TestDeckLaterals`, `TestDeckLateralsCompile`.
- Done: phase 5 (by-segment derivatives for trees). Every correlation's walk writes all `node_count` pressures when given a node-sized buffer; `differentiate_pressures_by_segment` shifts the tips of the tree together and gives each segment's drop, so a lateral well takes twelve walks like a single bore. `TestDifferencingByBranch` checks it against exhaustive differencing.

## Phase 4 design, simplified
- Number junctions as extra nodes after the connections: nodes `0..n-1` are connections and
  `n..n+J-1` are junctions. Each kernel holds one `node_pressures` array of size `n + J` and
  copies the first `n` into `pressures` at the end.
- `ConnectionWalk` gains `fluid_indices` (the connection whose fluids and inclination a step
  uses), `end_nodes` (the node whose pressure the step finds) and a junction count.
  `previous_indices` then names a node, with no negative-index encoding. For a single bore,
  `fluid_indices` and `end_nodes` equal `connection_indices`, so results stay bit-for-bit
  identical.
- Each kernel changes in three places: fluids are read at `fluid_indices[step]`, the previous
  pressure is read from `node_pressures[previous]`, and the result is written to
  `node_pressures[end_nodes[step]]`.
- Bundle the branch arrays into one NamedTuple, `BranchTree`, passed wherever
  `representative_measured_depths` goes today (about 40 call sites: `fixed_point.py`,
  `derivatives.py`, `engine.py`, `compiled.py`, `workspace.py`, and the ten kernels with their
  wrappers). A single bore gets an all-ones branch array and no laterals.
- A parent segment that a junction splits uses the fluids of the connection at its far end for
  both halves.

Rejected shortcut: treating a lateral as part of the main bore. Lateral MDs continue from the
junction and overlap main-bore MDs, so `plan_connection_walk` would interleave the two. Segments
would join lateral to main-bore connections and sum rates across branches, with no error raised.

## Data model
- Add `Perforation.branch: int = 1` (deck numbering). Its MD is measured along its own branch.
- In `trajectory.py`, add `WellLateral(branch, parent_branch, junction_measured_depth,
  trajectory)` and add `Well.laterals: tuple[WellLateral, ...] = ()`. A new
  `Well.get_trajectory(branch)` serves `convert`, `min/max_perforation_depth` and
  `indices/perforations.py`. Validation covers unique branches, acyclic parents, and every MD
  inside its branch.
- Compiled: add `CompiledPerforations.branch_indices` (0 = main bore). Add a per-well CSR
  (`branch_offsets`, `branch_parents`, `junction_measured_depths`, `junction_depths`) to
  `CompiledWellSystem` and `PerforationWorkspace`. `decompile.py` restores the branch, and
  `build_perforation_dataframe` gains a branch column.
- Serialisation: `Well` and `Perforation` are not `Serializable`, and the compiled tuples are not
  persisted, so nothing needs migrating. `WellLateral` is frozen attrs, like `WellTrajectory`.

## Tree walk and junction condition
- `plan_connection_walk` stays as it is. A new `plan_tree_walk` calls it for a single branch, so
  single-bore results stay bit-for-bit identical.
- Each junction becomes a node. The parent segment that crosses it is split in two, and both
  halves use the fluids of that segment's end connection. Parents are walked before their
  laterals.
- One pressure per junction means both branches see the same value by construction, with no
  iteration.
- New `ConnectionWalk` fields:
  - `fluid_indices`, the connection whose fluids and inclination each segment uses;
  - `junction_pressures`;
  - `walk_signs`.
- Superseded by the node numbering in the status section: `previous_indices` names a node.
- Carried rate is the signed sum over the subtree beyond a segment's end. Above the reference on
  the main bore, it is the total minus that sum. `get_flow_magnitudes` sets the direction.
- An injecting lateral therefore reverses only the segments it dominates. Rate is conserved at
  junctions by construction.
- Existing bug to fix first: all ten kernels use `friction_sign * flow_directions *
  geometric_sign`. Depth stands in for walk direction, so friction and acceleration take the
  wrong sign on a toe-up bore or a rising lateral. `walk_signs` (+1 where walking outward goes
  against the well's flow) replaces it.

## Kernels and derivatives
- New shared helpers in `base.py`: `read_start_pressure`, `write_end_pressure` and
  `apply_segment_drop`. They replace the update line repeated in all ten
  `walk_perforation_pressures(_from_table)` kernels. Each kernel then only reads its fluids at
  `walk.fluid_indices[step]`, which keeps the five correlations in step.
- `derivatives.py`: the dense `differentiate_pressures` already handles trees, so trees go
  there first.
- `differentiate_pressures_by_segment` assumes a chain: one probe carried by every segment, and
  `dq_running` restarting at `below_count`. Generalise it:
  - one probe per branch tip;
  - `dq_running[step] = dq_running[parent_step] + dq_segment[step]`;
  - `dpc_dq[row, source]` taken at the deepest segment the two paths share.
- The `segments` scratch (`11 * count`, `workspace.py`) grows by two per junction.

## Deck (`apply_well_segments`)
- Resolve outlets topologically and raise `ValidationError` on a missing outlet or a cycle.
  Today these are skipped.
- INC: every segment in a range adds the increment. Today the whole range shares one node.
- ABS: values are absolute for a range's last segment, and the ones between are interpolated.
  Today `tubing_length_to_first_segment` is added to them.
- COMPSEGS lengths look already measured from zero tubing length, yet the loader adds the same
  offset. Confirm this and the ABS reading against the manual before changing either.
- A branch's junction is the node of its first segment's outlet, and that segment's branch is
  the parent.
- These still raise `NotSupportedError`: junctions shallower than the reference MD, the
  `segment_number` override, defaulted lengths and `flow_model` `DF`. Per-segment diameter and
  roughness only warn.

## Phases (each committed and tested alone)
1. `walk_signs` and the shared update helper, with a sign test on a toe-up bore.
2. Main-bore deck fixes (INC ranges, ABS, outlet order, COMPSEGS offset).
3. Data model, compile and decompile. Laterals still raise at walk time.
4. `plan_tree_walk` and the kernels; trees use dense derivatives.
5. By-segment derivatives for trees.
6. Deck laterals, plus updates to `wells.md` and `wells/hydraulics.md`.

## Tests
- `test_base.py`:
  - a one-branch tree plan `np.array_equal` to `plan_connection_walk`;
  - Y-well carried rates equal subtree sums;
  - junctions conserve rate;
  - an injecting lateral flips only its own segments.
- A single-phase laminar Y-well checked against a hand calculation (head plus Hagen-Poiseuille),
  for every correlation and every `_from_table` variant. A lateral with zero rate leaves
  main-bore pressures unchanged.
- Single bores: existing tests pass, plus a golden array recorded before phase 4.
- `test_derivatives.py`: finite-difference checks parametrized over a Y-well, a fishbone and a
  crossflowing lateral, with dense and by-segment results agreeing.
- `test_deck.py`: INC, ABS and out-of-order records, the unsupported-item errors, and a round
  trip from deck through compile and decompile keeping branch and junction MD/TVD.

## Risks
- The new `ConnectionWalk` fields retype ten kernels plus derivatives, so the first compile
  takes longer.
- Editing `inline="always"` functions (`compute_acceleration_drop`, the new helpers) can leave
  stale caches that segfault. Clear `__pycache__/*.nbi,*.nbc`.
- Per step, the planner allocates on every walk, and by-segment derivatives take 6 walks per
  tip, so about 60 for a ten-lateral fishbone.

## Open questions
- Is a branch-level model enough, or should it have per-segment nodes now (diameter, valves)?
- Should phase 1 ship first? It changes toe-up results today.
- Support junctions above the reference MD, or keep rejecting them?
- Hand-built laterals need x/y for `resolve_md_perforations_indices`, which deck laterals do
  not have. Is that acceptable?
