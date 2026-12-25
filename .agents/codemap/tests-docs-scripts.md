# tests, docs, scripts, examples, data

## tests/ (pytest; 4444 collected as of 2026-12-18)
Mirrors `src/bores`: `blackoil/ (caches, pvt, satfunc) correlations/ deck/ (keywords) grids/ (factories, io) integration/ reservoir/ (boundary, rock) schedule/ serde/ (stores) simulation/ timestep/ wells/ (hydraulics, indices, resolution)`, plus top-level `test_*.py` for single-module sources (`constants, units, utils, precision, datastructures, types, initialization, dataframes, validation`). Shared builders live in `tests/factories.py`, `tests/wells/factories.py` and the per-package `conftest.py`; tests never import from other test modules.
Markers (auto-applied from the directory in `tests/conftest.py`): one per package, `core` (top-level files), `integration` (`tests/integration/` and tests that build a whole `SimulationCase`), `unit` (everything not integration); `slow` is opt-in with `--run-slow`.
Run with `make test` (no slow), `make test-all`, `make test-<package>`, `ARGS="-x -k name"` for pytest args, `make check` for ruff. Full non-slow run about 2 minutes (numba compile). Conventions are in `tests/README.md`.
Gaps worth knowing: `serde/registry`, `schedule/events`, most `reservoir/boundary/*`, `blackoil/pvt/regions` and the relperm `models/*` internals are only exercised indirectly.

## docs/ (mkdocs/zensical; **stale vs main** — written for the old Cartesian API; README says so)
`index.md, getting-started/, fundamentals/, user-guide/ (grids, relperm, capillary, rock, fluids, config, constants, advanced/*, simulation/*, wells/), tutorials/ (01–05), best-practices/, api-reference/, visualization/, reference/ (glossary, units)`, plus **`deck-keyword-map.md`** (generated, current). Config `mkdocs.yml`.

## scripts/
`keyword_map.py` (generates docs/deck-keyword-map.md). The earlier numba and thread-scaling investigation scripts for the well-resolution kernel were removed; they are in git history.

## examples/ & data/
`examples/case.py, main.py, grid/{cartesian,grdecl,voronoi}.py` (small demos; README says see `examples/` for the PyVista grid visualization). `data/`: `SPE1CASE1.DATA`, `Norne.grdecl`, `norne_pvt.data`, `spe10b.grdecl`, `Johansen.grdecl` (CO2 storage), `cp/dome/snarkgrid/pillar_36x48/cart2d_fault/40X48X13_faults/Simple10x10x3_FlatCross_Fault` GRDECL grids.

## Repo hygiene
`structure.md` (author's target structure notes), `pyproject.toml` (deps: attrs, cattrs, numba, numpy≥2, scipy, pyamg, orjson, rich, tqdm, plotly, cachetools…; extras: pyvista, zarr, hdf5, yaml, meshio, coolprop, pandas, polars, tbb), `uv.lock`. `.gitignore` excludes `CLAUDE.md`, `.claude/`, `site/`, `.cache`, png/gif/mp4.

## Known state (2026-12-18)
- Suite green: 4315 passed, 129 skipped (polars not installed, slow opt-in).
- A numba `ReferenceError: underlying object has vanished` was seen once in `tests/wells/resolution/derivatives/test_connections.py` under `--run-slow`; it did not reproduce.

- `scripts/docker/network/` (`run.sh`, `compose.yaml`, `Dockerfile`, `server.sh`): NFS 4, NFS 3, `nolock`, SMB and `nobrl` mounts on two privileged clients, runs `pytest -m network` (`tests/filesystem/test_network.py`, skipped unless `BORES_NETWORK_DIRECTORIES` is set). Not run in CI; written from the platform review and not yet run.
