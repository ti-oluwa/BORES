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

Three click scripts. Tables need pandas, 3D plots pyvista, graphs matplotlib, CO2 decks coolprop (click and matplotlib are in the `dev` group).

- `case.py [DECK] --options`: runs one deck (SPE1 case 1 by default) with solver, display and log options. After the run: `--plot`/`--plot-step`/`--screenshot` show a cell property in 3D (through `grid.show_grid`); `--summary KEY` (repeatable, one graph each; `WBHP`, `WBHP:PROD`, `W*PR:*`), `--list-summary`, `--summary-file` graph the recorded summary vectors, only for a run that succeeds. Exports `DATA_DIRECTORY` and `fallback_temperature` (for decks with no temperature).
- `ensemble.py`: every deck of its `DECKS` table as it is plus `--variants` sampled variants (porosity factor, permeability factor, Newton tolerance). Members are `functools.partial(build_case, deck_path=...)`, which loads the deck again with the scaled `Rock`. The ensemble has a random name (`happy-otter`) and writes to `results/ensembles/<name>`; `--name` resumes it, `--fresh` deletes it first.
- `grid.py FILE`: shows the grid of a deck or GRDECL file in 3D, coloured by depth or a cell keyword. A file that declares no units is taken as METRIC.

`data/` is not in the repository (GitHub size limit). The examples expect `spe1/SPE1CASE{1,2}.DATA`, `spe3/SPE3CASE{1,2}.DATA`, `spe5/SPE5CASE1.DATA`, `spe9/SPE9_CP.DATA`, `spe10model1/SPE10_MODEL1.DATA` and `CO2STORE_GW.DATA` (with their include files), besides Norne, Sleipner and standalone GRDECL grids. Tests still name `data/SPE1CASE1.DATA` and `data/SPE3CASE1.DATA` directly. Sleipner is too large to run on the owner's laptop, so the ensemble leaves it out.

## Repo hygiene

`structure.md` (author's target structure notes), `pyproject.toml` (deps: attrs, cattrs, numba, numpy≥2, scipy, orjson, rich, tqdm, plotly, cachetools…; extras: pyvista, zarr, hdf5, yaml, meshio, coolprop, pandas, polars, tbb), `uv.lock`. `.gitignore` excludes `CLAUDE.md`, `.claude/`, `site/`, `.cache`, png/gif/mp4.

## Known state (2026-12-18)

- Suite green: 4315 passed, 129 skipped (polars not installed, slow opt-in).
- A numba `ReferenceError: underlying object has vanished` was seen once in `tests/wells/resolution/derivatives/test_connections.py` under `--run-slow`; it did not reproduce.

- `scripts/docker/network/` (`run.sh`, `compose.yaml`, `Dockerfile`, `server.sh`): NFS 4, NFS 3, `nolock`, SMB and `nobrl` mounts on two privileged clients, runs `pytest -m network` (`tests/filesystem/test_network.py`, skipped unless `BORES_NETWORK_DIRECTORIES` is set). Not run in CI; written from the platform review and not yet run.
