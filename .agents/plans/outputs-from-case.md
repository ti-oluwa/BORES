# Outputs from the case, and separate per-step files

I read "ununified" as summary and restart files written one per report step. BORES can read those, but only writes single (unified) files.

## 1. `case.run(outputs=...)`
- `None` (default) or `False`: write nothing, as today.
- `True`: use the deck's output settings and the default directory.
- A path: the deck's settings, written there.
- An `OutputPlan`: used exactly as given.

## 2. Where files go
- First match wins: the path you pass, then `BORES_OUTPUT_DIR/<case>/`, then `./outputs/<case>/`.
- Never directly beside the deck by default: `data/` holds reference results with the same file names.
- The environment variable only chooses the place. It never turns writing on by itself.
- Existing files are still refused unless `overwrite` is set, and the error says how to set it.

## 3. The case remembers the deck's settings
- `load_case` reads `RPTRST`, `FMTOUT`, `INIT`, `GRIDFILE`, `RPTSCHED`, `UNIFOUT` and `MULTOUT` once and keeps them on the case, so you don't read the deck again.
- A case built without a deck uses the `OutputPlan` defaults.
- `examples/case.py` gets `--output-dir` and `--overwrite`.

## 4. Separate files
- New `OutputPlan.unified`, default `True`.
- When `False`: `.S0001` and `.X0001` per report step (`.A0001` and `.F0001` in text form).
- `MULTOUT` in the deck turns it off, and the current "one file holds them all" warning goes.
- Resuming from a checkpoint removes only this case's later step files, under the run's lock.
- A step file that fails to write is logged and recorded; the run carries on.

## Checks
- Reading our separate files back gives the same values as the unified ones.
- A killed and resumed run writes the same bytes as a whole run.
- Cross-check with `resfo`; hash gates unchanged; no new files when `outputs` is off.
- Not in scope: ensembles (they keep `EnsembleOutput`) and the text reports.

## Decisions for you
- **A. Default directory `./outputs/<case>/`?** I recommend it over the bare current directory, which gets cluttered.
- **B. A deck with neither `UNIFOUT` nor `MULTOUT`:** keep writing single files? I recommend yes. The strict deck convention is separate files, but single files are easier to handle.

Once approved, this goes to the implementer's queue after the current items.

## Owner decisions
Approved with the recommendations: A, default directory ./outputs/<case>/. B, a deck with neither UNIFOUT nor MULTOUT keeps single files.

## Implemented

All of sections 1 to 4. Notes:

- A continued run with no files yet and `unified=False` puts what the checkpoint recorded in `.S0001`, as the report step of each row is not recorded.
- `OutputOptions.write_extended_grid_file` is now on unless `GRIDFILE` turns it off.
