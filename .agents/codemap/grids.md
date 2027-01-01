# grids — face-based polyhedral grid (`src/bores/grids/`)

Everything (Cartesian, corner-point, Voronoi, imported meshes) is stored in **one** immutable structure: `Grid`.
Cells are defined by faces; faces by vertex loops. TPFA works on `face_cell_indices` (owner, neighbour; neighbour = -1 on boundary presumably).

## base.py (2451L) — `Grid`

- `@attrs.frozen(slots, kw_only)` `Grid`. **Primary arrays**: `vertex_coordinates (nv,3)`, `face_vertex_indices` + `face_vertex_offsets` (CSR),
  `face_cell_indices (nf,2)`, `unit_system`, optional `dimensions: GridDimensions` (structured i,j,k), `metadata`, `cell_statuses` (`CellStatus` IntEnum),
  `face_connection_types` (`ConnectionType` IntEnum), `cell_volumes`, `cell_centroids`.
- `face_side_offsets` `(n_faces, 2, 3)`: per face and cell, the vector from the cell's 8-corner centre to the centre of its own side that holds the face. Built by the corner-point factory (`compute_face_side_offsets`, jitted) only; `None` for Cartesian, Voronoi and imported meshes. Used by `reservoir/transmissibility/connections.py`.
- **Non-neighbour connections / faults**: `neighboring_connections_only` (deck `NONNC`, set by `load_grdecl`) keeps only connections between cells one apart in `(i, j, k)`, so fault, pinch-out and `NNC` pairs of other cells go; `nnc_cell_indices`, `nnc_transmissibilities`, `fault_face_indices{name: faces}`, `fault_transmissibility_multipliers{name: m}`,
  and six directional MULT arrays `positive/negative_{x,y,z}_transmissibility_multipliers` (per cell; from MULTX/MULTX-… keywords).
- **Derived (computed in init, numba)**: `cell_face_indices/offsets`, `cell_neighbor_indices/offsets` (CSR), `boundary_face_indices`, `interior_face_indices`,
  `face_centroids/areas/unit_normals`, `cell_min_xyz/max_xyz`, `bounding_box`, `cell_length_x/y/z`, `cell_thickness` (volume over the larger of the upward and downward projected areas, so a removed face on one side does not halve the divisor), `cell_center_depths`, `cell_center_elevations`.
- Query API: `n_cells/n_faces/n_vertices/n_boundary_faces/n_interior_faces/n_nnc/n_connections/n_faults`, `flat_index(i,j,k)/ijk_index`, vectorised `*_indices` versions,
  `get_cell_face_indices`, `get_cells_face_indices -> RaggedRows`, `find_nearest_cell(s)`, `find_cell_at_position`, `find_cells_in_radius`, `get_cell_top_bottom_faces`,
  fault helpers, `compute_pore_volume(porosity, net_to_gross)`, `validate()/validate_geometry()`, **`Grid.from_deck(deck_file, unit_system=…, on_inverted_cells=…)`**, `convert(unit_system)`.
- Kernels: `build_cell_face_csr`, `build_cell_neighbor_csr`, `compute_face_geometry`, `compute_cell_volumes_and_centroids(_by_cell)`, `compute_cell_bounding_boxes(_by_cell)`.
- `map_axes` / `orientation` come back from `metadata`. Depth convention: z increases downward in decks (see `cell_center_depths` vs `elevations`).

## containment.py / traversal.py

Point-in-cell tests from a cell's own face polygons (solid-angle fraction, triangle-distance), used for well-perforation location.
`traversal.walk_segment_cells(grid, start, end)` returns the active cells a straight segment passes through, in order, with the fractions at which it enters and leaves each (measured-depth perforations, deviated wells). It tests every active cell whose bounding box the segment's box touches, by cutting the segment at the cell's face triangles (the same fan as `containment.py`) and keeping the pieces whose middle is inside. So the segment may start on a face or outside the grid, run through edges and corners, and come back in after an inactive cell; stretches outside active cells are left out. The wrapper only unpacks the grid; the kernel is `walk_cells` = `get_cells_near_segment` → `clip_segment_to_cells` → `order_stretches`.

## utils.py (1025L)

`classify_boundary_faces/cells` into the six `Side`s, `resolve_side`, `resolve_boundary_faces_for_box` (AQUANCON-style IJK box + face dir; boundary positions only) over `resolve_faces_for_box(include_interior=)` (returns `BoxFaces`: positions plus the interior faces with the box cell that owns each), `get_cells_on_side`,
`make_pyvista_mesh` (+ exposed-cell filtering, VTK hexahedron ordering) — PyVista is an optional extra.

## factories/

| file | function | notes |
| --- | --- | --- |
| `base.py` | `build_csr_face_arrays(_from_entries)`, `deduplicate_faces` (numba), `FaultRecord`, `validate_map_axes`, `map_xy_to_map_space` | shared face dedupe |
| `cartesian.py` | `make_cartesian_grid(nx,ny,nz,dx,dy,dz,origin,…, faults…)` | structured hexahedra; validates `map_axes` and winds faces the other way for mirrored (Y-south) axes; `resolve_spacing`, `build_vertex_coordinates`, `build_face_arrays`, `resolve_fault_face_indices` |
| `corner_point.py` (2737L) | `make_corner_point_grid(coord, zcorn, actnum, vertex_tolerance, pinch…, on_inverted_cells)` (flips `mirrored` when most active cells come out inverted, i.e. `j` toward -y or `k` upward; records `metadata['mirrored_frame']`) | COORD/ZCORN pillar grid → polyhedra; `InvertedCellPolicy` (RAISE/…); pinch-out handling; **unmatched face connection** via 2-D polygon clipping (`connect_unmatched_faces`) so fault juxtapositions get exact partial faces, and collapsed side faces nothing overlaps (a layer pinching out at the grid edge) become boundary faces; the overlap clipping sizes its scratch rows by `polygon_capacity` (`polygon_to_pillar_points` returns -1 when a polygon does not fit, which grows the capacity) and refuses growth past `MAX_POLYGON_CAPACITY` / `MAXIMUM_POLYGON_BUFFER_BYTES` (`InvalidGridError`); face vertex entries are limited to `MAXIMUM_FACE_VERTEX_ENTRIES` (32-bit offsets); FAULTS boxes are clamped to the grid with one warning per fault; non-finite `coord`/`zcorn` are refused; numba `compute_corner_bounds` / `compute_corner_centers` replace numpy reductions over the corner array; `FaceRegistry`, `NewFaces`; the face and point hash tables use `mix_hash` (splitmix64) seeded per call by `new_hash_seed()`, so coordinates cannot be chosen to collide (numbering does not depend on the seed); `rederive_corner_point_arrays(grid)`; MAPAXES helpers |
| `voronoi.py` | `make_voronoi_grid(seeds, bounding_box, z_top, layer_thickness…)` | 2-D extruded (PEBI) or native 3-D via scipy Voronoi + mirror seeds |
| `seeds.py` | `make_hexagonal_seeds(bounding_box, spacing)`, `make_radial_seeds(center, inner_radius=, outer_radius=, n_rings=, n_sectors=)`, `merge_seeds(*sets, minimum_distance=)` (earlier sets win), `refine_seeds_around_wells(seeds, well_locations, …)` | 2-D seed points for `make_voronoi_grid` |
| `polyhedral.py` | `make_polyhedral_grid(vertex_coordinates, cell_blocks, …)` | mixed-element meshes (used by meshio/gmsh readers); face entries are built per block by one fancy index, not per cell |

## io/

- `grdecl.py` (1396L): the **deck ↔ grid bridge**. `load_grdecl`, `assemble_grid` / `assemble_cartesian_grid` / `assemble_corner_point_grid` (from `DeckFile`; uses TOPS/DX/DY/DZ(+V), COORD/ZCORN/ACTNUM, SPECGRID, MAPAXES, GDORIENT, FAULTS, MULTFLT, NNC, MULT*, PINCH), `dump_grdecl`/`build_grdecl_text` (numbers are written with `repr`, so the text reads back exactly; fault names are checked by `check_name`; the file is written through `atomic_write`; `load_grdecl(include_root=, maximum_grid_cells=)`). Block-centred decks (DX/DY/DZ/TOPS) keep each cell's own top and thickness (`cartesian_corner_point_arrays`) and connect offset cells by overlap, a single INFO log when a TOPS step is at least DZ (the loaded geometry's own consequence, not a deviation from the deck; `count_laterally_disconnected_pairs` returns `LateralPairCounts(disconnected, total)` and the message gives both counts); `check_declared_orientation` warns only when `GDORIENT` handedness contradicts the geometry (`grid.metadata['mirrored_frame']`) or depth is declared UP.
  `get_deck_nnc_volume_factor` converts NNC transmissibility into internal volume basis. `apply_zcorn_shifts` adds the `ADDZCORN` records (box, shift, continuity flags at the box sides: a flag one cell outside moves that neighbour's shared corner column too) to the flat `ZCORN` before the grid is made, on a corner-point deck and on a block-centred one (which then becomes a corner-point grid); `resolve_shift_range` turns one axis's bounds and flags into the corner positions (`2n`, `2n+1` per cell `n`). The reference simulator ignores `ADDZCORN`, so it has no reference run. GDORIENT non-default is recorded but **not applied** (`warn_orientation_not_applied`).
- `meshio.py` (`load_mesh(allow_external_files=False)/dump_mesh`, optional dep; `SELF_CONTAINED_FORMATS` are read freely, Abaqus, XDMF, MED and TetGen need `allow_external_files=True`; a file is read once through `read_regular_file` within `MAXIMUM_MESH_BYTES`; compressed `.vtu` sizes are checked by `check_decompressed_size`; point numbers are range-checked before the 32-bit cast; `use_stored_geometry=False` ignores the volumes a `.vtu` states; the format name must be one of meshio's; a self-contained format is written to a temporary file and moved in with `atomic_write`), `gmsh.py` (`load_msh` MSH 2.2 ASCII; `MAXIMUM_MESH_BYTES`; sections are found by exact name), `vtu.py` (`dump_polyhedral/load_polyhedral` VTK XML).

## Used by

`reservoir/` (transmissibility, boundary resolve, faults), `wells/indices` (perforation→cell), `initialization.py`, `deck`, `simulation/case/deck.py`. Tests: `tests/grids/` (19 files).
