# outputs (`src/bores/outputs/`)

Result files of a run in the formats that reservoir simulators and their viewers exchange. Plan:
`.agents/plans/eclipse-output.md` (stages 1 and 2 built: records and summary files; stage 3 built: the run hook, restart files, column summary, lock and resume; stage 4 built: grid and static properties files; text reports are not). The package is written from the file-format facts of the plan, not from any
other implementation (BORES is AGPL-3.0), and nothing outside `bores.types`, `bores.errors`,
`bores.files` and `bores.serde.limits` is imported by `outputs/records/`.

## records/ (stage 1)

Every binary file is a sequence of records (name of 8 characters, count, 4-character type, data);
every formatted file is the same records as text. One layer serves SMSPEC, UNSMRY, UNRST, EGRID, INIT.

- `types.py`: `ElementType` (`INTEGER`=INTE, `REAL`, `DOUBLE`=DOUB, `LOGICAL`=LOGI, `CHARACTER`=CHAR,
  `STRING`=C0nn, `MESSAGE`=MESS), `RecordEntry` (name, type, element size, count, header offset,
  data offset, end, `regular`), `Record` (what `write_records` takes), the sizes (`HEADER_BYTES` 24,
  blocks of 1000 numbers or 105 strings, `MAXIMUM_RECORDS`), `parse_tag/format_tag/data_bytes`.
- `binary.py`: header encode/decode, block encode (a reused buffer of 256 blocks through a structured
  dtype, so float64 to float32 happens in the assignment; `REAL` overflow, `INTE` range and string
  length raise `ValidationError`), block decode with the markers of all blocks of a buffer checked at
  once (`decode_numeric`), `join_blocks` for strings and for records cut into odd blocks.
- `formatted.py`: the text twin: header line of 30 characters, fields of fixed width, `0.123E+01`
  mantissas, a three-digit exponent drops its letter, line breaks after 1000 (105) elements.
  `formatted_data_bytes` gives the size of a record, so text is indexed by hops as binary is.
- `source.py`: `PositionalFile` (`pread`, never `mmap`; every read goes through `read_bytes` and
  `read_into`, which a test can wrap to count reads).
- `index.py`: `RecordIndex` (columns of NumPy arrays; a `RecordEntry` is built on access; `positions(name)`),
  `scan_records` (hops from header to header, checks the first and last markers, follows every block
  of a record whose blocks have other sizes, stops at a cut-off record, handles `X231` for counts above
  2^31-1, bounded by `MAXIMUM_RECORDS`).
- `reader.py`: `RecordFile(path, formatted=None)` (detects text, big and little endian; `entries`,
  `find(name, occurrence=)`, `read(entry, start=, stop=, out=)` reading only the blocks of the slice in
  buffers of about 1 MB, `refresh()` for a live file, `is_complete`, `valid_end`; a cut-off tail serves
  the whole records and logs one warning), `RecordView` (`read()`, `view[a:b]`, `len`).
- `writer.py`: `RecordWriter(path, formatted=, append=, keep_until=, group_end=, overwrite=, sync_interval=)`
  with `add(name=, values=, element_type=, element_size=)`, `commit()` (flush; `fsync` every
  `sync_interval` s; a failed commit cuts the file back to the last group), `close()`; `append=True` cuts
  the file to the last record named `group_end` (or to the last whole record) and to `keep_until` (a byte
  offset where a record ends). `write_records(path=, records=, formatted=)` writes a whole file through
  `atomic_write`. The element type is always given by the caller, never guessed from the dtype.

## Summary files (stage 2)

- `units.py`: `FileQuantity` (TIME, PRESSURE, LIQUID_VOLUME/RATE, IN_PLACE_LIQUID_VOLUME, GAS and
  RESERVOIR volume and rate, GAS_OIL_RATIO, SOLUTION_GAS_OIL_RATIO, OIL_GAS_RATIO, FRACTION), `get_units`,
  `unit_label`, `to_file_factor` (model unit to file unit), `from_file_factor`, `unit_code`,
  `infer_unit_system`. Every factor is an SI size taken from the constants in force (`c.*`) each time it
  is asked for, never at import, so a user's conversion factors are respected on writing and on reading.
  The file side keeps the conventional labels. `FIELD` model: well oil and water rates and totals are STB
  (file STB), gas is scf (file MSCF), fluids in place and reservoir volumes are ft3 (file STB for liquids in
  place, RB for pore volumes). SI is written as METRIC.
- `keywords.py`: `VECTOR_QUANTITIES` (mnemonic to quantity, every vector BORES records), `VectorScope`
  (first letter), `parse_key`/`build_key` (`WBHP:PROD`, `ROIP:2`, `BPR:7,7,4` to keyword, name and number,
  a cell is `i + nx*(j-1) + nx*ny*(k-1)`; the flow between two regions is `ROFR:1-2`, numbered `first + 32768*(second+10)` as the reference numbers it, `REGION_FLOW_MNEMONICS`; the rates are `LIQUID_RATE`/`GAS_RATE` and the totals `LIQUID_VOLUME`/`GAS_VOLUME`, in the units of the wells).
- `naming.py`: `to_file_text` (a name as printable ASCII: marks dropped, the rest `?`; used for the vector names of the specification and the keys of the ESMRY, and the well names of the restart file), `OutputFile` (extension and text twin), `SeparateFile` (`.S0001`/`.A0001`, `.X0001`/`.F0001`),
  `CaseFiles(directory, name)` with `path`, `step_path`, `separate_steps`, `from_path`.
- `summary/` (a package; public names are imported from `bores.outputs.summary`: `layout.py` the specification, `writer.py`, `reader.py`): `write_summary_files(report=, directory=, name=, unit_system=, dimensions=, start_date=, keys=, formatted=, column_summary=, overwrite=, batch_steps=)` (`batch_steps`, at least 1: steps handed to the system together), and `SummaryFile(path, maximum_open_files=MAXIMUM_OPEN_FILES)` (the most values files held open, for a case with one per report step)
  writes SMSPEC and UNSMRY (and ESMRY with `column_summary=True`); every time of the report is a report step;
  an unknown vector is left out with a warning; NaN and a vector not recorded at a time are written as 0.
  `SummaryWriter` appends steps to an UNSMRY for a live run (`add_step`, `commit`, `append=True` cuts a
  step that was cut off). `SummaryFile(path)` (`read_records(columns=)` reads words of every `PARAMS` by place, which the ESMRY of two wells with the same first 8 characters needs) reads an SMSPEC with UNSMRY, FUNSMRY or the separate
  `.S0001` files, or an ESMRY: `keys`, `units`, `read(key)` (file units, bulk read of one vector in 8 MB
  pieces), `to_report(unit_system=)` (converts to the model's units, keeps the last of steps at one
  float32 time and drops steps that do not rise, with one warning). `SummaryReport.from_columns(keys=,
  times=, values=, time_steps=, dates=)` (in `schedule/summary.py`) is the bulk constructor it uses.
- Not confirmed against a file: the rate at a report time (plan 5.1), and ESMRY written by BORES was
  checked against the layout of one OPM wrote, not opened by another tool.

## Restart file and resume (stage 3)

- `restart/` (a package; everything public is imported from `bores.outputs.restart`): `layout.py` (record sizes, `HeaderItem` and the aquifer item enums, cadence, `RestartLayout`, header records), `writer.py` (`RestartWriter`), `file.py` (`RestartFile`, records of one group), `details.py` and `aquifers.py` (below). `RestartCadence(mode=RestartMode.REPORT_STEPS|EVERY_STEP|YEARLY|MONTHLY, frequency=1)`, `build_restart_layout` (grid dimensions, active cells, phases, wells'
  heads and connections, unit factors), `RestartWriter.add_group(sequence=, time=, time_steps=, reservoir=, wells=, well_workspace=)` (SEQNUM, INTEHEAD 411, LOGIHEAD 121, DOUBHEAD 229,
  then for a group with wells IWEL SWEL XWEL ZWEL ICON SCON XCON, then STARTSOL, PRESSURE RS RV SGAS SWAT over the active cells, ENDSOL; a group is whole or cut off; header item 94 = 100 and
  102 = 1 mark a file that cannot be restarted from; the well head is the first connection, a connection reads as vertical; `build_restart_layout(phases=Phases, ...)`: `LOGIHEAD` 0 and 1 and the `RS` and `RV`
  arrays follow `dissolved_gas_in_oil` and `vaporized_oil`; the control code of a well (`get_control_code`) is the binding limit's (`BHP` 7, `THP` 6, a rate by its quantity), else -1 on group control, else its own
  (bottom-hole pressure 7 and gas rate 3 are checked against a file, the others follow the conventional numbering); `SCON` items 0 and 11 hold the connection factor of the file (`RestartLayout.connection_factor_scale`
  times the well index, 10.61 for SPE1), and `XCON` holds the pressure (34), the reservoir rate (49) and, for a well with one connection only, the surface rates (0 to 2; with more connections they stay 0, as the
  workspace has no surface rate of a connection), `RestartFile` (`sequences`, `times`, `read(name, group=)`, `cut_after(time=)`), `day_number`, `date_after` (a date past the year 9999 becomes the last date there is, with one warning; `DOUBHEAD` keeps the exact time).
- `restart/reader.py`: `RestartPoint(path, step=None)`, `read_restart(point, unit_system=, dimensions=, active_cells=, phases=) -> RestartStep` (cell arrays of the active cells in model units, `THRESHPR`, well totals and open flags, aquifer state); refuses another unit system, grid, active count or phases, and a missing needed array; reads only that group; a missing, short or non-finite record and an impossible saturation are `OutputFormatError`s, and a file ending in a cut step warns when its last step is asked for.
- `restart/details.py`, `restart/aquifers.py` (`write_aquifers`, one `RestartAquiferRecord` per analytic aquifer): what a group holds beyond the solution and the wells. `RestartDetails` (relative permeabilities, `PPCW`, threshold matrix, `RestartAquifers`) is passed to `RestartWriter.add_group(details=)`; `simulation/case/restart.py: RestartGatherer` fills it only when a group is due (`PPCW` and `THRESHPR` once). The writer itself adds the history arrays from `reservoir.hysteresis` (`SOMAX SGMAX SWMAX SWMIN SGMIN SWHYREV SGHYREV SWHYIMB SGHYIMB`), `RSW`, `RVW`. Analytic aquifers: `IAAQ SAAQ XAAQ` and per aquifer `ICAQNUM ICAQ SCAQNUM SCAQ` (item layout in the module docstring), from `CompiledBoundaryConditions.aquifer_sources`. Not written: `IGRP SGRP XGRP ZGRP IWLS ZWLS ACAQ`.
- `resume.py`: `find_summary_cut(path=, time=)` (the steps up to a time and the byte offset they end at).
- `run.py` adds `OutputPlan.restart` (default every report step; `None` for none), `column_summary`, `ResumePoint`, `count_report_steps` (the report step number is the count of distinct times the case lands on up to a time, a
  recurring target counting each occurrence and times within the tolerance counting once; `RunOutputs.count_reports` keeps the list and extends it), the rows of UNSMRY are written under the
  report step they end (`SEQHDR` only where the number changes; the start row and the rows after the last report time go under the next one), ESMRY `RSTEP` holds the number at the last row of each report step
  and 0 elsewhere (`SummaryFile.read_report_numbers`), `SummaryWriter.add_step(report=)`, `SummaryCut.last_report`, and a run that continues drops a last restart group that is not at a report time, and `RunOutputs(plan=, resume=)`: a lock `.NAME.outputs.writer` in the directory (`FileLockError`), `write_restart`, `is_restart_due`, ESMRY written in `finish` from the UNSMRY read back.
  With `restart=` a run checks the SMSPEC against its vectors (`ValidationError`), cuts UNSMRY and UNRST back to the checkpoint's time and appends; files that are not there start new (the summary
  with what the checkpoint recorded). A killed and continued run writes the same bytes as a whole one.

## Grid and static properties files (stage 4)

- `connections.py`: `sort_connections(rows=, transmissibility=, row_to_cell=, dimensions=, minimum_pair_transmissibility=)` splits the solver's connections into `TRANX/Y/Z` (the flow transmissibility to the next cell along each
  axis, summed over faces) and the list of other pairs (faults, deck NNCs) with their summed transmissibility, ascending by the cell numbers. Two cells of one column with only inactive cells between
  them count as neighbours along `k` (the upper cell holds the value in `TRANZ`, not a listed pair), and a listed pair under `MINIMUM_PAIR_TRANSMISSIBILITY` (1e-6 in the unit of the files) is left out.
  The solver bridges the cells that `MINPV` removes in a deck with `PINCH` (`solvers/assembly/bridging.py`), so those pairs reach this sorting as ordinary connections and land in `TRANZ`; on MINPV300 24 `TRANZ` cells differ from the reference by under 1% and one (a cell the deck gives no porosity) is missing.
- `grid.py`: `write_grid_file`, `build_grid_records` (FILEHEAD, MAPUNITS/MAPAXES if the grid has them, GRIDUNIT, GRIDHEAD, COORD, ZCORN, ACTNUM from the solver's active cells, ENDGRID, then NNCHEAD/NNC1/NNC2 for the
  pairs), `get_corner_point_arrays` (the `COORD`/`ZCORN` the grid keeps in `grid.metadata`; boxes of a Cartesian grid are rebuilt; any other grid raises `GridExportError`), `get_cell_thickness` (`DZ`: the mean of the four corner
  distances, not the bounding box).
- `initial.py`: `write_initial_file`, `build_initial_records` (the three headers, PORV over all cells in RB, then over the active cells DEPTH DX DY DZ PORO PERMX/Y/Z NTG TRANX/Y/Z MULTX/Y/Z EQLNUM FIPNUM PVTNUM SATNUM, then TRANNNC in
  the order of NNC1; the tables are not written). `PERMX/Y/Z` are in millidarcies and `TRANX/Y/Z`, `TRANNNC` in the transmissibility unit of the file (`FileQuantity.PERMEABILITY`, `TRANSMISSIBILITY`) for every unit system, SI included.
- Not written, by decision: `TABDIMS` and the `TAB` table arrays of the static file (a tool that rebuilds fluid properties from the file would need them; every per-cell array matches the reference without them), and the group arrays of the restart file unless the output review decided otherwise (see its fix plan). A whole-file compare against the reference therefore flags those records only. Add them if a tool refuses our files for lacking them.
- `OutputPlan.grid` and `.initial` (both on) write the files in `RunOutputs.start`, once, atomically; a failure goes to `output_errors`. Checked with the OPM tools on SPE3, SPE9_CP_SHORT and NNC_AND_EDITNNC: dimensions, active cells,
  coordinates and every property array agree; only the order of the NNC list differs from a reference run (ours is by cell numbers, theirs by the deck).

## The run hook (stage 3)

- `run.py`: `OutputPlan(directory, name="CASE", formats=(OutputFormat.BINARY,), overwrite=False,
  flush_interval=30.0)` (frozen; `files` gives the `CaseFiles`), `OutputFormat` (`BINARY`, `FORMATTED`),
  `OutputError` (step, time, target, kind, message, count, last_step: one for each distinct failure),
  `collect_summary_quantities(items)` (the vectors of every `RecordSummary` action of a schedule, by key)
  and `RunOutputs(plan=)`: the constructor refuses existing files without `overwrite` (`FileExistsError`)
  and makes the directory; `start(quantities=, unit_system=, dimensions=, start_date=)` builds the layout
  and writes SMSPEC and opens UNSMRY for each format; `get_extra(extra=)` gives the run's context extras with the dict the vectors share within a row (made once, so a row's context is not copied; the run builds each row's context with it); `step(model=, context=, step=)` reads every vector
  once (sharing values as `RecordSummary` does) and appends one row; `finish(step=, time=)` closes (never
  raises, idempotent) and `release()` lets go of the claim on the files, which the run does after the reports have written its end. Nothing after the constructor raises: a failure is an `OutputError`, logged once
  as a warning; a file that could not be opened is tried again at the next step, a row that could not be written is left out and the next one is written. A vector that raises is written as
  0 (NaN), and recorded as an error except at step 0, where wells have no rates yet (rates are 0 there).
- `evaluation.py`: `RowReader(quantities=)` reads a row. At its first row it finds each block vector's cell and each
  well vector's row once, groups block vectors by class (one `np.take` from `get_cells` into a reused buffer, then one
  assignment into the row), groups well vectors by class too (a class with `gathers` and `get_values(well_rows=, workspace=, out=)`: the rates, totals, `WBHP`, `WTHP`, `WLPR`, `WWCT`, `WGOR`; one gather into a reused buffer, the vectors of a well of the other kind set to 0, and a group with a `NaN` rate read one by one with `WellVector.read` so a well not in effect reads 0 and an unresolved one raises as its call does), and everything else (field, region, aquifer, a
  block vector with no `get_cells`, a vector whose cell or well is not found) with its own call, so errors are the
  ones the call gives. The values are the calls' to the last bit. Measured on SPE9_CP with 4398 vectors (26 wells x 17
  well vectors, 400 blocks x 10 block vectors, field and region vectors): 14.0 ms a row before, 4.5 ms after, and the 442 well vectors of that case 0.81 ms a row read one by one, 0.13 to 0.16 ms gathered; a step
  of that case is about 150 ms.
- The run loop (`simulation/case/run.py`) takes `outputs` (`None`/`False`, `True`, a directory or an `OutputPlan`, resolved by `resolve_output_plan`): `run_case` makes the
  `RunOutputs` (so the refusal comes before any step), `_run` calls `start` after the workspaces are
  built, `write_outputs(0.0)` after the first `advance_schedule`, and `write_outputs(time)` after every
  accepted step's `advance_schedule` (the same point where the schedule records, so the row holds the
  step's rates and the totals up to and including it); `run_case`'s `finally` calls `finish`, so a run
  that breaks or is closed leaves readable files. `RunSummary.output_errors` is the live list. The time
  goes to the `OUTPUT` phase. `outputs=None` costs one comparison a step. `outputs` with `restart` continues the files, and an ensemble refuses `outputs`.
- The first row (time 0) holds what the reference runs hold in theirs (SPE1, SPE3, SPE9_CP): every rate and
  total `0`, the pressures and fluids in place of the initial state, and for a well in effect with an open
  connection `WBHP` equal to the pressure of the cell of its first open connection (SPE1: the injector 4782.3
  psia, the producer 4800, which are the `BPR` of their cells). The wells are not resolved before the first
  step, so this is read from the initial pressures by `RunOutputs.fill_initial_well_pressures`; nothing is
  solved and the run is unchanged (SPE1, SPE3, SPE9_CP step hashes are the same with `outputs` on and off).
- The rows are written at every accepted step, which is not what the case records in `RunSummary.report`
  (its schedule's report times): the hook reads the same vectors, and writes nothing into the report.
- `SummaryWriter.add_step` drops a step that failed to add or commit, and its step number is reused.

Support in other packages: `errors.OutputFormatError(StorageError)` (damaged file or not this format),
`files/operations.py:open_regular_file(path) -> (descriptor, size)` (the opening part of
`read_regular_file`), `files/safety.py:open_binary_file_for_update` (`O_RDWR|O_CREAT|O_NOFOLLOW`).

Tests: `tests/outputs/` (marker `outputs`, `make test-outputs`). Round trips are exact by bits; files
other simulators wrote (`/home/tioluwa/Projects/opm-tests/spe3`) read and write back to the same
bytes where the directory exists. `test_resfo.py` cross-checks against `resfo` (LGPL, only in the `test` dependency group, `importorskip`).

Conventions confirmed against reference runs (SPE1, SPE3, SPE9_CP; Eclipse and OPM Flow agree within solver
tolerance): a summary row at time `t` holds the rates of the step that ends at `t`, and the cumulative totals
up to and including that step, so `(cum[n] - cum[n-1]) / dt` equals the rate at `t[n]` (median error under
1e-5 on SPE1 and SPE3). The run hook must record after an accepted step, once its volumes are accumulated.
A specification file holds names cut to 8 characters (a reference run does the same); the ESMRY holds them
whole. A specification with a `STARTDAT` of 3 items (day, month, year) reads, and one with no units reads
as metric with a warning.

## Text reports, plans from a deck, ensembles (stages 5 and 6)

- `reports/`: `ReportFormat` (hooks `start`, `step`, `reject`, `event`, `finish`; `extension` is an `OutputFile`, `log_level`
  says which log records it wants) and the shipped `RunReport` (`.PRT`: header, warnings once each with a count, end status,
  profile, written by its `conclude` hook after every other format), `periods.ReportStepTable` (`.PRT`, in the defaults: by report step, a line per accepted and per cut step, well events, wells, groups, field and region tables; the wells of the last step are written when a run ends within a report step), `StepTable` (`.PRT`, one line per accepted step, heading every 50), `WellTable(every=)` (`.PRT`), `BalanceReport`
  (`.PRT`, the ledger at the end), `ConvergenceLog` (`.DBG`, one table row per Newton iteration of each attempt at a step, from the `newton_iteration` and `linear_solve` records) and `MessageLog` (`.MSG`, INFO and
  up). Formats of one extension share a file in the order given. `tables.py` formats the lines, `sinks.py` has `CappedFileSink`
  (a `FileSink` that stops with one line saying so, or rotates; `write_last` still writes the end), and `observer.py`
  `ReportObserver(outputs=)`: a run adds it to its observers when `OutputPlan.reports` is not empty. It deep-copies the formats,
  so a plan serves several runs, writes through a function that keeps a failure in `RunOutputs.errors` and never raises, and
  listens to the log through `bores.logs.attach_sinks` narrowed to `run_id=<id>`, so two runs in a process keep apart.
  `header.py`: every report file starts with `BANNER`, then the program, the machine, the start time with its zone, the case
  (`RunInfo.dimensions`, `deck_path` from `SimulationCase.deck_path`) and the options that are not the default; a file a run
  continues gets one line instead; `ReportObserver.on_run_end` adds the end time and elapsed. Written once for each file, read
  once at the start of the run; a value the system cannot give is left out.
  `OutputPlan.reports` defaults to `DEFAULT_REPORTS` (`RunReport`, `ReportStepTable`, `BalanceReport`); `()` writes none.
  A write that the disk refuses raises from the sink (`flush`, `close`) and is kept in `RunOutputs.errors`; the observer flushes every
  `FLUSH_EVERY` steps or `plan.flush_interval` seconds, so a file has its header after the first step. A continued run appends to the
  files of the run it continues: `ReportFormat.start(resumed_at=ResumePoint(time=, steps=, summary=), appended=)`; `RunReport` writes a
  "RUN CONTINUED from step N" line (no second header), the well table gives its values in the units of the files, with a units line.
- `logs/capture.py`: `capture_messages()` collects the warnings of loading a case (`SimulationCase.load_messages`), which `RunReport` lists before the run.
- `logs/attach.py`: `attach_sinks(sinks=, level=, match=)` / `SinkAttachment.open/close` add a second `SinkHandler` beside the
  one `configure_logging` made. The `bores` logger is lowered to the lowest level an open attachment asks for, and each handler that
  was on it is held at the level it had, so a console does not fill up. Nested attachments share the lowering, the last to close restores it.
- `deck.py`: `OutputPlan.from_deck(deck_file, directory=, name=None, **changes)` (`load_output_plan`). The restart file follows the
  `RPTRST`s (`BASIC` 0 none, 1 and 2 every report step, 3 every `FREQ`th, 4 first of each year, 5 first of each month, each of those two
  at every `FREQ`th period, 6 every step; old positional form read too; no `RPTRST` means none). `BASIC` and `FREQ` carry over to a later
  `RPTRST` that leaves them out; a cadence that changes is a `RestartSchedule(entries=((time, cadence-or-None), ...))` in `OutputPlan.restart`
  (`OutputPlan.get_restart_cadence(time=)`, `writes_restart`), and the cadence in force when a step began decides whether it is written, `FMTOUT` the text form, `INIT` the static file, `GRIDFILE` item 2 off
  turns the grid file off, `RPTSCHED WELLS` adds `WellTable`, the file name is the case name. Mnemonics that ask for more arrays,
  `GRIDFILE` item 1 are warned about, not applied. `RPTONLY` (not turned off by `RPTONLYO`) sets `OutputPlan.report_steps_only`: rows only at the start, at report steps and at the end, the vectors still read at every step (`RunOutputs.held_row`). `MULTOUT` is warned about once (the file is unified) and `RUNSUM` logged once (`SummaryReport.as_dataframe()` gives the table).
- `EnsembleOutput(case_files=OutputPlan)`: each member runs with that plan's files in its own `members/<id>` directory
  (`MemberJob.case_files`, `attrs.evolve(plan, directory=..., overwrite=True)` in `executors/attempts.py`); needs a `directory`.
- `records/shapes.py`: `as_number_vector`, `as_whole_vector`, `as_logical_vector`, `as_matrix` give an array the shape NumPy lost, so a
  value reaching a `Record` or a reader needs no cast or ignore.

## RFT file

- `rft.py`: `RFTSchedule(requests=, names=)` (`get_due(time=, tolerance=, is_open=)` gives the rows of the wells due at a report step, once per
  time; modes `YES`, `REPT`, `TIMESTEP` (written at report steps), `FOPN`, `WRFT`, `NO`; `skip_to` for a continued run), `RFTWriter.add_date`
  (per well `TIME DATE WELLETC CONIPOS CONJPOS CONKPOS HOSTGRID DEPTH PRESSURE SWAT SGAS`, open connections only), `find_rft_cut`.
- `OutputPlan.rft`: `True` follows the deck (`RunSpec.output_options.rft_requests`, from `WRFT`/`WRFTPLT`), `False` never, or `RFTRequest`s.
  Nothing is made for a run that asks for none. Dates and wells match flow on two small decks; Norne is not compared.

## Where a run writes, and files for each report step

- `run.py`: `resolve_output_plan(outputs, options=, title=)`. `True` writes under `BORES_OUTPUT_DIR/<case>/` or `./outputs/<case>/`, a path writes there; both use `deck.make_output_plan(options=)`, which follows the deck's keywords when `OutputOptions.from_deck` and takes `OutputPlan` defaults otherwise. `<case>` is `OutputOptions.file_name` (the deck file's stem), else the title.
- `OutputPlan.unified=False` (deck `MULTOUT`): `separate.py` has `SeparateSummaryWriter` (`.S0001` per report step), `SeparateRestartWriter` (`.X0000`, ... one group each, no `SEQNUM`), and the cuts a continued run makes. `RestartFile` reads a file without `SEQNUM`, its number taken from the name.
- `overwrite` also removes the case's files of single report steps, which a reader would take for its own.
