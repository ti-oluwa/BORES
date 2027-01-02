# Review of the outputs package

Measured on a `git archive` export of `df510a02`. No code was changed. ResInsight is 2026.06.1. "Flow" is OPM Flow, whose files
are in `data/`. Line numbers are those of `df510a02`.

## Fix list, in order

| # | What | Where | Size |
| --- | --- | --- | --- |
| 1 | `overwrite=True` leaves files of the old run that the new one does not write | `outputs/run.py:672` | small |
| 2 | The files are checked before the lock is taken | `outputs/run.py:627-656` | small |
| 3 | `MAPAXES` without `MAPUNITS` is read as feet, in metric decks too | `grids/io/grdecl.py:137` | small |
| 4 | Remove the lock file at the end of a run | `files/locks.py`, `outputs/run.py:654` | medium |
| 5 | Say how to open the files in ResInsight | docs, `examples/case.py` | small |
| 6 | PRT: messages, cut steps, report step tables, order | `outputs/reports/` | medium |
| 7 | DBG: one table row per iteration | `outputs/reports/` | medium |
| 8 | Cost: unit tables, well records, ESMRY memory | `units.py`, `restart.py`, `run.py` | small |

## 1. ResInsight

**Our files load. The command line was the problem, in two ways.**

- `resinsight FILE.EGRID` prints "Unknown command line options detected" and the help. A file needs `--case`.
- `/usr/local/bin/resinsight` changes to ResInsight's own folder before it starts it, so a **relative** path after `--case` is
  not found. Nothing is said about it. This will work:

```bash
resinsight --case "$(realpath outputs/SPE3CASE1.EGRID)"     # the grid, its results and its summary
resinsight --openplotwindow --case "$(realpath outputs/SPE3CASE1.SMSPEC)"   # the summary only
```

The wrapper can be made to accept relative paths by turning existing file arguments into full ones before its `cd`.

What was tested:

| Files | `--case FILE.EGRID`, console, readers `RESDATA` and `OPM_COMMON` | In the window (snapshots) |
| --- | --- | --- |
| SPE3 (the owner's own files and new ones) | loads | grid and oil rate plot drawn, as with flow's files |
| SPE1, SPE9, SPE10 model 1 (150 steps) | loads | SPE9's oil rate plot drawn |
| Norne (3 steps) | loads, 44,431 active cells | grid drawn |
| Cut-off EGRID and SMSPEC (the negative control) | no result | no grid, empty plot |

Exported through ResInsight, porosity equals flow's in every cell of SPE1, SPE3, SPE9 and SPE10. Initial pressure does too, except
on SPE9, where the text differs (size of the difference not examined). `--console --case FILE.SMSPEC` stops with an assertion for flow's files as well, so a summary can only be tested in
the window. One of the first window starts, with our SPE3 summary, ran into its 50 s limit; four later starts with the same file took
2 s each, so it is not put down to the file.

Record by record against flow (the compared Norne run has 3 steps): EGRID has the same records (plus `MAPUNITS` on Norne). SMSPEC lacks only the record `RUNTIMEI`, but lists fewer vectors on two decks: 488 against 2,652 on Norne and 17 against 19 on SPE10. Why was not examined. INIT lacks `TABDIMS` and `TAB`, and on Norne the
end-point, `MULTX-`, `ENDNUM`, `IMBNUM` and `FLUXNUM` arrays. None of these stops ResInsight.

**A real defect found on the way (fix 3).** `grdecl.py:137` takes feet when `MAPUNITS` is absent. Norne is metric, so its `MAPAXES` 100 is
written as 30.48. Norne's origin is zero, so nothing moves. A metric deck with a real map origin would have that origin scaled by 0.3048.
Take the deck's unit system instead, and add a test with a metric deck whose origin is not zero.

**For the solver side to look at, not an output matter:** in Norne's INIT, 22 `TRANX` values are not flow's (those shown are 10 times larger) and 274 `TRANZ` values
differ; several are 0 in ours where flow has 50 to 115. `MULTX` and `MULTY` are written as 1 where the deck has multipliers.

## 2. The lock file

**Leaving it was a deliberate and correct choice for the present code, but it is not necessary.** Simply deleting it is unsafe: with four processes taking the lock
16,000 times, 1,313 times two of them held it at once. A process can lock the old file after another has deleted it. With a check
after locking, the same test gave 0, and the file was gone at the end.

Change in `FileLock.acquire`, for every user of the class, inside the wait loop:

```python
file = open_lock_file(self.path)  # again at each try, not once before the loop
if self._try(file=file) and self._is_current(file=file):
    break
file.close()  # held, or the file was replaced: try again until the deadline


def _is_current(self, *, file) -> Boolean:
    """Whether the path still names the file that was locked, and not one made after it was removed."""
    try:
        there = os.stat(self.path, follow_symlinks=False)
    except FileNotFoundError:
        return False
    mine = os.fstat(file.fileno())
    return (there.st_dev, there.st_ino) == (mine.st_dev, mine.st_ino)
```

and a `remove: Boolean = False` option, which only the outputs turn on. In `release`, on POSIX: unlink **while the lock is held**, then close. On Windows: close, then try to
unlink and ignore a refusal, as Windows does not delete an open file.

- `open_lock_file` must treat `st_nlink == 0` as "try again". Today it raises `UnsafePathError` ("a file with another name too"), which the test hit 6,069 times.
- **Crash:** the system drops the lock and the file stays. The next run takes it and removes it when it ends.
- **Network drives:** another machine may see the old file for some seconds, so the check can be fooled. Keep the file wherever `get_local_locks_reason` or the mount type
  says it is not a local disk, and where locking is not supported.
- **Mixed versions:** an older BORES does not make the check, so do not run both in one directory.
- The Windows and network cases were reasoned, not run.

## 3. Bugs

**Old files survive an overwrite (fix 1).** SPE1 was run for 20 steps with everything on, then again for 5 steps with `overwrite=True` and only the summary. The old `EGRID`, `INIT`, `UNRST`,
`ESMRY`, `PRT`, `DBG` and `MSG` stayed beside the new `UNSMRY`. A viewer then shows two runs as one. `remove_replaced_files` should remove every
`OutputFile` of the case name that the plan does not write. Do that in the directories BORES made or that hold its files only by this exact name, and never touch the deck's `.DATA`.

**Check before lock (fix 2).** A second run that started and finished between the check and the lock was not refused. Its `SMSPEC` was replaced, while `UNSMRY` and `UNRST` were
reported as output errors and the run went on without them. Take the lock first, check second, and release it if the check refuses.

**Smaller ones**
- Warnings in the PRT keep only their first line (`formats.py`, `RunReport.finish`), so a list of items is lost.
- Warnings given while the deck loads never reach the PRT: they are Python warnings, and given before the run starts.
- `WellTable` counts steps, so its tables do not fall on report dates.

## 4. Cost

Time in "Output and observers" (wall clock, single runs; repeats differ by about 10%):

| Deck | No files | Default files | All reports, ESMRY, DBG, MSG |
| --- | --- | --- | --- |
| SPE1, 124 steps | 75 ms (4%) | 408 ms (17%) | 413 ms (17%) |
| SPE3, 181 steps | 146 ms (5%) | 703 ms (19%) | 661 ms (18%) |
| SPE9, 107 steps | 243 ms (2%) | 837 ms (5%) | 871 ms (5%) |
| SPE10 model 1, 150 steps | 127 ms (1%) | 584 ms (3%) | 606 ms (3%) |

So files cost 3 to 6 ms a step. The reports, even the DBG, cost nothing that can be seen. Most of it is the restart groups (SPE9: 626 ms for about 90, under the profiler).

- **Unit tables.** `get_units` builds the table of all quantities at every call: 178 microseconds, 416 calls on SPE3 and 734 on SPE9, so 0.07 and 0.13 s. Build only the
  quantity asked for, or work out the factors once in `start`. In whole runs the gain was 0.07 s on SPE3 and lost in the noise on SPE9.
- **Well records.** `write_wells` loops over wells and connections and calls `np.isfinite` on one number at a time: 76,140 calls on SPE9, over half the restart time there. Replace
  it with array operations (`np.nan_to_num` into the reused buffers).
- **ESMRY.** It is made at the end from the whole summary in memory: 164 MB at peak for 40 MB of values (2,000 vectors, 5,000 steps). Read and write it in groups of columns, and
  apply no factor twice (it divides by the factors only to multiply by them again).
- **Syncs.** 8 calls, 65 to 117 ms a run. They are there for resilience. Keep them.
- Appending a row is 0.28 ms for 2,000 vectors and does not grow with the run. No file is read again during a run, and no buffer grows with the steps, other than the PRT's list of warnings (limited to 200).
- By reading only: `write_recorded` looks up each vector with `keys.index`, which is slow for thousands of vectors, and only when a continued run has no summary file. Use a dictionary.

## 5. PRT

Flow's file is long: SPE3's has over 900 lines of parameters before the first step, then 5 lines a step. Ours already has things it lacks: a table of steps, the material balance and the mass balance error of each step.
What ours lacks:

| Add | Flow has it | Where the data is |
| --- | --- | --- |
| Messages: deck items ignored, warnings, with file and line, and a count by kind at the end | yes | keep the findings of the deck load on the case |
| Each cut step: time, size, reason, next size, worst cell | as text | `RejectionReport`, already passed to `reject` |
| Well tables at report dates: rates, control, BHP, THP, water cut, GOR, then totals, with groups and field | yes | `WellReport` needs the control, THP and groups |
| Well events: opened, shut, control changed | yes | not logged now; compare the control of two steps |
| Fluids in place by region, with what moved in and out | yes | the `ROIP` family of vectors |
| Options that are not the default, not all of them | all of them | `RunSpec` |
| BORES version, machine, threads, files written | partly | start of the run |

Reshape: put the result first (status, time reached, warnings) where a reader looks, material balance before the profile, and add linear iterations to each step's row. A well table for each report date is large on Norne (flow's file is 5 MB), so give connections only
when `RPTSCHED` asks.

```
RUN      SPE 3 - CASE 1        BORES 0.x   4 threads   2015-01-01 to 2029-12-28   field
GRID     9 x 9 x 4, 324 active of 324     PHASES oil, water, gas (vaporized oil)     WELLS 2
OPTIONS  not default: linear_tolerance 1e-3 (TUNING, SCHEDULE line 812)
FILES    EGRID INIT SMSPEC UNSMRY UNRST PRT

MESSAGES BEFORE THE RUN
  WARNING  WELSPECS auto_shut, line 442228: not used, the well takes its standard behaviour

REPORT 7   2015-07-28   day 208.57
  STEP      TIME        DT  CUTS NEWTON LINEAR    P AVG     DP MAX   MASS BAL
     7    130.36     26.07     1      2      5  3452.30      15.6   9.6e-10
          cut at day 104.29: 52.14 days, STAGNATED after 8 iterations, worst cell (7,7,4); next 26.07
  EVENTS   PROD: control GRAT to BHP
  WELL     CTRL        OIL      WATER        GAS     WCUT      GOR      BHP
  PROD     GRAT        ...

END      COMPLETED   181 steps, 2 cuts, 390 Newton     warnings 1, errors 0
BALANCE  ...
PROFILE  ...
```

(The values in the sketch are only an illustration.) Keep `StepTable` as a compact form, and make the report step layout the default.

## 6. DBG

Flow writes one row for each Newton iteration, with the mass balance and CNV of every component, and a line for each well solve. Ours writes two log lines of about 270 characters for each
iteration. Every value is there twice, once in the sentence and once as `key=value`, and only the worst component is given.

```
STEP 7  ATTEMPT 1  day 104.29  dt 52.14
  IT    MB(O)     MB(W)     MB(G)    CNV(O)    CNV(W)    CNV(G)  WORST CELL  SWITCH  LINEAR   RESIDUAL  WELLS
   0  7.0e-05   1.2e-09   6.1e-05   3.1e-02   4.0e-06   2.2e-02   (7,7,4)        0       2    9.3e-05      1
   1  ...
  CUT  STAGNATED after 8 iterations; next dt 26.07
```

- Take the numbers from the event fields, not from its text. The per component values and the worst cell must be added to the `newton_iteration` event.
- Name a well only when it took more than one pass, changed its control or did not settle. Flow's line for every well at every iteration fills most of its file.
- Mark the component that fails its limit with `*`. Drop the clock, run id and module name from the rows; the MSG file keeps them.
- Keep it off by default, as now, and have the PRT's failure text name it.

## Not tested

Continued runs, `MULTOUT`, formatted files, network drives and Windows.
