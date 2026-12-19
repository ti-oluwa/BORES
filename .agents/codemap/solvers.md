# solvers: fully implicit solver kernel (`src/bores/solvers/`)

Plan: `.agents/plans/implicit-solver.md` (source of truth; Opus orchestrates, Sonnet implements). Built stage by stage; only what is listed here exists.

- `topology.py` (Phase 1.3, partly done): run-long maps built once with vectorised NumPy.
  `build_active_cell_map(active_mask=)` -> `ActiveCells(row_to_cell, cell_to_row)` (int32, -1 for no row);
  `build_connections(grid=, transmissibilities=, active=, darcy_constant=, gravity_constant=)` -> `Connections(rows, transmissibility, depth_difference, kind, source)` (faces then NNCs, face T scaled by the Darcy constant, NNC T as given, inactive and zero-T dropped, NaN/negative T raises);
  `build_block_pattern(n_rows=, connections=)` -> `BlockPattern(indptr, indices, diagonal_slot)` (BSR, sorted columns, duplicate pairs share a block);
  `build_row_connections(n_rows=, connections=, pattern=)` -> `RowConnections(indptr, connection, sign, slot)` (each connection twice, `+1` owner / `-1` neighbour).
  Index arrays are int32, values float64. Not yet built: boundary-face rows and perforation rows (need Phase 1.2 B1/W1).
