# BORES test refactor plan

## What the two reference projects do
- Tests mirror the source: one test file per source module, subpackage folders mirror subpackages (slb-glossary `local/`, `mcp/`; traffik `unit/strategies/`, `unit/backends/`).
- Markers are registered in pyproject with `--strict-markers`, applied by directory in `conftest.py` (`pytest_collection_modifyitems`) plus `pytestmark` per module.
- Slow or external tests are opt-in (`--run-slow`, `--run-live`), skipped by default with a clear reason.
- Each module starts with a one-line docstring, then one `Test<Thing>` class per unit with a short docstring, and descriptive behaviour-style test names.
- Shared helpers live in `factories.py` (`make_*(**overrides)` builders) and `mocks.py` (controller classes exposed as fixtures via monkeypatch).
- A `TESTING.md` and Makefile targets document how to run each marker.

## What I found in BORES
- About 25.6k lines of tests, 3,259 cases, no markers and no pytest config at all.
- Names follow features or past fixes, not modules (`test_grid_fixes`, `test_convert_regressions`, `test_cells_without_faces`).
- Some files are huge: `wells/test_vfp_alq_summary_deck.py` is 3,485 lines, `initialization/test_equilibrium.py` 970.
- `pvt/synthetic_tables.py` and `dataframes/helpers.py` are ad hoc helpers with no shared `factories`/`mocks`.
- The full suite is slow, one known failure is in `dataframes`, and two more appeared around 39% of the run.

## Plan, in order
1. Finish the audit: per-file test counts and durations, failing tests, duplicated setup, and overlap between files. Nothing is changed until this is done.
2. Triage the failures and fix or delete each one, with a short written reason. Time-boxed.
3. Add the infrastructure: pytest config in pyproject (strict markers, testpaths, `-ra`), markers `unit`, `integration`, `slow`, `numba`, `deck_data`, plus domain markers (grids, wells, pvt, satfunc, deck, reservoir, initialization). Directory auto-marking and `--run-slow` in `tests/conftest.py`.
4. Add shared `tests/factories.py` (small grid, rock, PVT, satfunc, well builders) and `tests/mocks.py`, and move the duplicated setup out of individual files.
5. Restructure to mirror `src/bores/`, for example `tests/wells/hydraulics/test_vfp.py` and `tests/blackoil/satfunc/relperm/test_mixing_rules.py`. Split the giant files by source module and class. Rename by behaviour, not by history.
6. Prune: remove redundant or overlapping cases, duplicated parametrizations, and tests that only restate implementation. Keep unique behaviour, edge cases, and finite-difference/physics checks. Report the before and after counts per package.
7. Write `tests/README.md` (the test-writing guide: layout, naming, docstrings, fixtures, markers, mocking rules, what to test and what not to) and Makefile or uv run targets.
8. Do the work one package at a time (small packages first, wells last), running that package's tests after each step, and commit per package.

## Decisions I need from you
- Should the mirrored layout drop the `bores` prefix, as `tests/wells/...` does now? I plan to keep it.
- Is it fine to delete tests that duplicate coverage, if I list every deletion in each commit message?
- Should slow numba-heavy tests become opt-in via `--run-slow`?

## Decisions (user, 2026-12-17)
- Keep `tests/<package>/...` mirroring `src/bores/` (no `bores` prefix).
- Duplicate/redundant tests may be deleted; list deletions in the commit message.
- Slow tests: opt-in via `--run-slow` only where genuinely slow ("maybe").
- Plans live in `.plans/`.

## Progress log
- 2026-12-17: every package now mirrors `src/bores` (grids, reservoir, blackoil, wells, deck, simulation,
  schedule, timestep, initialization, dataframes, integration).
- Shared helpers: `tests/factories.py`, `tests/wells/factories.py`, `tests/wells/hydraulics/sampling.py`.
- Whole suite type-annotated from runtime-observed types; `tests/README.md` written; Makefile added.
- Removed 61 meaningless tests (introspection / plumbing); see the commit message.
- Count: 3259 at the start, 3185 now. `wells/resolution/test_derivatives.py` is `slow`.
- Left: deeper pruning of overlapping parametrisations (correlations, satfunc), and a pass to move
  cross-module helper imports in `tests/blackoil/satfunc` into a `factories.py`.
