# What is still open

What is left after the keyword, output and well work of December 2026. Read it before you pick
the next piece of work, and take an item off the list in the change that closes it.

## Next session

The goal is the speed of the linear solvers, and cutting or removing memory allocation on the
critical paths (Newton loop, assembly, linear solve). Profile first. The Python share of a step
has never been measured, and the Egg model runs 3 to 4 times slower than the reference.

## Pages to write in `docs/`

Agents never edit `docs/`. These pages are missing or stale.

- Result files, restart and summary: report numbering, `RPTRST` cadence and `FREQ`, `RPTONLY`,
  `MULTOUT`, `RUNSUM`, `attach_sinks`, `OutputPlan.from_deck`, `EnsembleOutput(case_files=)`, the
  well table units, "RUN CONTINUED", and the region flow vectors `ROFR`, `ROFT`, `RGFR`, `RGFT`,
  `RWFR`, `RWFT` and their liquid and gas parts (they read `FIPNUM` only).
- Keywords: `WLIST`, `WELPI`, `WTMULT`, `FBHPDEF`, `AQUFET`, `CSKIN`, `CECON`, `WELDRAW`,
  `WINJMULT`, `WDFACCOR`, `WECONINJ`, `SOURCE`, `STONE1`, `STONE2`, `STONE1EX`, `THPRES`,
  `TRANX`, `TRANY`, `TRANZ`, `EDITNNC`, `MULTPV`, `MINPORV`, `MINPVV`, `MULTFLT` in `EDIT`.
- Schedule actions `SetProductivityIndex`, `MultiplyWellTargets`, `SetConnectionSkins`.
- Behaviour: `AQUANCON YES` and `BoundaryRegion` (`n_faces`, interior fields), bridging of
  pinched out cells with `PINCH`, the injector net-zero rule, the zero-area aquifer face error.
- Renames: `bores.filesystem` is `bores.files`, `limit_log` is `changes`, `apply_disabled` is
  `strip_disabled`, `bores.numerics` is `bores.elementwise`, `build_output_plan` is
  `load_output_plan`.
- Installation: pandas is a default dependency now, so drop the `[pandas]` and `[dataframes]`
  extras (lines 145 to 147 of `getting-started/installation.md`).
- Regenerate `docs/deck-keyword-map.md` with `scripts/keyword_map.py`.
- Say where the `data/*.grdecl` decks come from. `NOTICE` was deleted, so the licenses of the
  sample data are listed nowhere.

## Keywords not built

Each stays refused by `deck/support.py` until it is built.

- `IRREVERS` (one way threshold pressures) and `THPRESFT` (threshold pressures across faults).
  Thresholds that change during a run are not covered either.
- `OLDTRAN`, `VAPPARS`, `DRSDTR`, `DRSDTCON`, `WTEST`, `WCYCLE`, `ROCKTABH`, `ROCK2D`,
  `WSEGSICD`, `WSEGVALV`, `BCCON`, `BCPROP`.
- User defined quantities, then `ACTIONX`, then `RESTART`.
- Group keywords `GUIDERAT`, `WEFAC`, `GCONSALE`, `GPMAINT`.
- `DISGASW` with the oil closure. Decided and deferred: do not build it unless asked.

## Known gaps

- `WELDRAW` with `GRID_BLOCKS MAX` raises `NotSupportedError`. `WDFACCOR` leaves 25 to 30% of
  the D effect unexplained. `WECONINJ` `POTN` is unsupported with a warning. `WINJMULT` is about
  1% off, mostly not from the multiplier.
- The edge aquifer control deck disagrees with the reference, and the `AQUNUM-01` late decline
  gap is not understood.
- The restart file does not hold the per connection `XCON` items 0 to 2, nor `SCON` item 3.
- The `three_phase_capillary_hysteresis` deck stagnates after one step.
- `resolve_faces_for_box` dropped its face connectivity check without a test for it.
- The `initialization.md` codemap does not mention the `SWATINIT` change.
- SPE9_CP takes 107 steps and 301 Newton iterations where the reference takes 93 and 242.
- The injector reversal residual (REV-23) and the dry gas density (REV-14) are old and open.
- Norne has never been run.
