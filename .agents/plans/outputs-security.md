# Security and robustness of the outputs API

Audit of `src/bores/outputs` at `d7978ad6`. Line numbers are of that commit; paths are below
`src/bores/`. Every item marked "shown" was run under a 3 to 4 GB cap. `files/` was only looked at
where an outputs path relies on it. Items already in `outputs-review.md` (stale files, the lock
taken after the check, the lock file left behind) are not repeated.

Threat model: a result file from someone else is opened (a viewer, a service, a resumed run), a deck
from someone else is run, or a long run meets a full or shared disk.

## Order of work

| # | Severity | What | Cost of the fix |
|---|---|---|---|
| 1 | High | A small text file allocates gigabytes | 13 ms for 500,000 numbers (read takes 415 ms) |
| 2 | High | `PARAMS` of the wrong type or block shape is read as wrong numbers | none measurable |
| 3 | High | String, text and odd-block records ignore the array limit | none |
| 4 | Medium | A restart file that lacks one record serves the wrong time for a group | none |
| 5 | Medium | Damaged files raise raw Python errors, not `OutputFormatError` | none |
| 6 | Medium | Titles, paths and errors are written raw into `.PRT` | 0.3 us a line |
| 7 | Medium | Over about 1,000 separate step files cannot be read | one open and close a file |
| 8 | Medium | Output files written whole follow a link, and `overwrite=False` misses a dangling one | none |
| 9 | Medium | A well called `O'B` leaves no text summary | none |
| 10 | Low | Distinct failures grow without end; one report line can pass the size cap | none |
| 11 | Low | Whole-summary reads take about 10 times the file | faster if done by column |
| 12 | Low | The plan accepts values that fail later | none |
| 13 | Low | Smaller points | |

## 1. Text file bomb (high, shown)

`outputs/records/formatted.py:310-314`. The reader checks the total width of the fields and the
number of tokens, not the length of each. `np.array(tokens, dtype="S")` makes every element as wide
as the longest, so one long token among short ones costs `count x longest`, quadratic in the file.

| File | Ordinary | One long token |
|---|---|---|
| 17 KB | 0 MB | 16 MB |
| 69 KB | 0 MB | 220 MB |
| 138 KB | 1 MB | 701 MB |

By the same formula a 1 MB file asks for about 50 GB. `load_limits` does not help, and a `.FUNSMRY`,
`.FSMSPEC` or `.FUNRST` all reach it.

Fix, after the count check. `DROPPED_EXPONENT` adds one character, hence the `+ 1`:

```python
if tokens and max(map(len, tokens)) > width + 1:
    raise OutputFormatError(f"The record {name!r} has a number wider than its field.")
```

## 2. `PARAMS` read as the wrong numbers (high, shown)

`outputs/summary.py:742-748` checks only the count of a `PARAMS` record, and `read_params`
(`summary.py:1104-1160`) then reads 4-byte words at fixed places. It never looks at the type, at
`regular`, or at the block markers.

| `PARAMS` holds `1, 2, 3, 4000, 5` | What `SummaryFile` gives for `WBHP:PROD` (true 4000) |
|---|---|
| `REAL` | 4000 |
| `DOUB` | time 1.875, value 0 |
| `INTE` | 5.6e-42 |
| `CHAR` | 1.4e-19 |
| `REAL` cut into blocks of one (legal, and `RecordFile` reads it) | 5.6e-45 for one vector, a neighbour's value for another |

Nothing is raised. Fix, in `open_steps` next to the count check, from columns the index has already:

```python
if (entries.codes[positions] != TYPE_CODES[ElementType.REAL]).any():
    raise OutputFormatError(...)
```

and in `read_params`, send a file with any `~entries.regular[positions]` down the path the text files
use (`handle.read` record by record). Markers between blocks stay unchecked on the fast path: check
the first and last word of each record in the piece already in memory (vectorised, no extra read).

## 3. Limit not applied to strings, text and odd blocks (high, shown)

`outputs/records/reader.py:239-240` returns through `read_whole` (`:263`) before the
`get_array_limit()` check at `:243`. A sparse file of 8 KB on disk that declares a 770 MB `KEYWORDS`:

- under `load_limits(array_bytes=1 MB)` the read still took 770 MB, as did `view[0:1]`;
- declaring 3 GB gave `MemoryError` under a 3 GB cap. Without one it would take what it declares.
- A `REAL` record with the same limits was refused at once, as it should be.

An honest string record also grows: 4 MB on disk became 37 MB of `str`.

Fix, at the top of `read_whole`, counting what it will really hold:

```python
declared = entry.end - entry.data_offset
held = entry.count * (64 + entry.element_size) if text_type else declared  # a str and its slot
if max(declared, held) > get_array_limit():
    raise UnsafeDataError(...)
```

For numbers in text, `held` is about 60 bytes an element (the tokens). A string record should also
get a much lower default of its own, such as 256 MB: no real specification comes near it. Reading
`view[a:b]` of a regular string record can use the block arithmetic `read_blocks` has, which makes
it both safe and fast, but that is optional.

## 4. Restart groups paired by position (medium, shown)

`outputs/restart.py:885-892` pairs the n-th `SEQNUM`, `DOUBHEAD` and `ENDSOL`, and when the counts
differ keeps the first few of each. With groups 1, 2, 3 where group 2 has no `DOUBHEAD`, group 2 is
served with the time of group 3 (30 instead of 20), and group 3 disappears. `cut_after` then resumes
from a wrong place. Fix: for each start, take the first `DOUBHEAD` and `ENDSOL` before the next start
(`np.searchsorted`). A last group without an end is dropped as now; a hole anywhere else raises
`OutputFormatError`.

## 5. Raw errors from damaged files (medium, shown)

3,000 random changes to each of six small cases: no crash, hang or growth, the slowest took 8 ms, and
most gave `OutputFormatError`. These did not:

| Input | Raised | Where |
|---|---|---|
| ESMRY without `V0` or `Vn` | `KeyError` (557 of 3,000) | `summary.py:805` |
| ESMRY `V` of another length or type | `ValueError` | `summary.py:806` |
| ESMRY `START` of strings, or too large | `AttributeError`, `OverflowError` | `summary.py:771-778` |
| SMSPEC `NUMS`, `DIMENS`, `STARTDAT`, `INTEHEAD` of strings | `AttributeError` | `read_layout`, `summary.py:987-1005` |
| SMSPEC `NUMS` with `NaN` | `ValueError` | `read_layout` |
| `TIME` of NaN, inf or 1e30 | `ValueError`, `OverflowError` | `summary.py:948` |
| Empty or string `SEQNUM` | `IndexError`, `ValueError` | `restart.py:900` |
| Empty `SEQHDR` on resume | `IndexError` | `resume.py:65` |

Fix: one helper on `RecordFile`, used by all of these, rather than a `try` around each:

```python
def require(self, name, *, types, at_least=1, occurrence=0) -> RecordElements:
    """Reads a record of one of `types` with at least so many elements, or raises OutputFormatError."""
```

For ESMRY, `open_columns` checks once from the index that `V0..Vn` exist, are `REAL` and have equal
counts. For times, refuse a non-finite one in `read_matrix`'s callers, and use the existing
`date_after` (`restart.py:291`) in `to_report`, which already handles a date past the year 9999.
`find_summary_cut` should require rising finite times: `searchsorted` needs sorted input, and
its answer otherwise decides where a file is cut.

## 6. Report injection (medium, shown)

`outputs/reports/formats.py:177,203,205`, `outputs/reports/header.py:161-199`. The title, the deck
path and the error text go into `.PRT` as they are. A title with line feeds wrote a second
`Status               COMPLETED` block, and escape sequences reached the file, so `cat` on the report
can change the terminal. An error text with a line feed did the same in the last lines of a failed
run. Deck titles are one line, so from a deck only escapes get through; `title=` and error texts take
both. Well names (`reports/tables.py`, `format_well_rows`) and the first line of each warning have the
same gap.

Fix: the log already has `escape_control_characters` (`logs/utils.py:26`). Apply it in two places:
in `ReportObserver.writer`, for every line (`line if line.isprintable() else escape(line)`, 0.26 us a
line), which covers escapes from all formats, also those of users; and with `keep_line_feeds=False`
on the title, deck path, well name, stop reason and error, where a line feed must not start a line.
Also open the sink with `errors="backslashreplace"`: a path with a byte that is not UTF-8 now raises
`UnicodeEncodeError` and loses the line (shown).

## 7. Separate step files and open files (medium, shown)

`outputs/summary.py:734-748` opens every `.S0001` file and keeps them all open. With 1,500 steps and
the usual limit of 1,024 descriptors it fails at `.S1019` (`EMFILE`). Nothing leaks after the
failure. A `unified=False` run with `column_summary` reaches this at its end, so its ESMRY is never
written. Fix: index each file, then close its descriptor, and open it again for its read (the
`RecordIndex` does not need the descriptor). Keep at most, say, 64 open.

## 8. Links in the output directory (medium, shown)

An outputs misuse more than a fault of `files/`: `atomic_write` follows links on purpose, while
`RecordWriter` and the report sinks refuse or replace them. So in a directory others can write to:

- `C.SMSPEC -> ../outside/precious.txt`: the target was overwritten (with `overwrite=True` or on
  resume). `EGRID`, `INIT` and `ESMRY` go the same way, `UNSMRY`, `UNRST` and `.PRT` do not.
- `C.EGRID ->` a file that does not exist: `overwrite=False` accepts it, because `path.exists()`
  (`outputs/run.py:635-648`) is false for a dangling link, and the target is then created.

Fix in outputs only: use `os.path.lexists` in the check, and in `write_records`
(`records/writer.py:446`) unlink a destination that is a link before writing, as `RecordWriter` does
on overwrite. Leave `atomic_write` as it is for its other users.

## 9. Quote in a name (medium, shown)

`outputs/naming.py:21`. `to_file_text` keeps `'`, which the text form refuses
(`records/formatted.py:212`), so a case with a well `O'B` and `FMTOUT` fails to write its
specification: a text summary nobody can read. Binary is fine. Fix: replace `'` by `?` for the text
form only, under the warning that exists.

## 10. Growth in a long run (low, shown)

- `outputs/run.py:1407-1432`: failures are keyed by their whole text. A message with a number in it
  is new each step, and each is kept and logged: 100,000 kept, 35 MB. Keep at most 200 distinct
  ones, as the report does for warnings, and count the rest in a last entry.
- `outputs/reports/sinks.py:56`: the cap is checked before a line and not against its length. A cap of
  1,000 bytes took one line of 5 MB. Cut a line at, say, 64 KB. `RunReport.warnings`
  (`formats.py:196`) keeps 200 texts of any length: cut those to their first line when stored.

## 11. Large reads (performance)

Good already: 20 MB of `REAL` in 4 ms with no extra memory; a 10,000-element slice of it in under
0.1 ms; one vector of 4,000 steps x 2,000 vectors (32 MB) in 16 ms and 14 MB.

- `to_report` of that file: 0.48 s and 341 MB, over 10 times the file. `read_matrix` is float64, then
  `matrix[:, 1:] * factors`, `values[kept]` and the report each copy it. Scale in place
  (`np.multiply(..., out=...)`) and skip the `kept` copy when every step stays (the usual case):
  about half the peak by that reasoning, not measured.
- `RunOutputs.write_columns` (`run.py:1489`) does the same at the end of a run. Divide in place.
- `steps x vectors x 8` should be checked against `get_array_limit()` in `read_params`, `summary.py:1122`.
- Text records are always read whole (a slice of 10 took as long as all 500,000: 0.43 s). Fields have a
  fixed width, so a slice could be read alone. Low value, since text is for tests.
- A record in blocks of one element is read whole for each element asked for (0.3 s for 300,000).
  Leave it.

## 12. Plan values (low, shown)

`OutputPlan` (`run.py:243`) accepts `formats=("x",)`, `reports=("x",)`, `restart=("x",)` and
`flush_interval=True`, which fail later or not at all, and `flush_interval="3"` gives a `TypeError`.
Add `attrs.validators.deep_iterable(instance_of(...))`. A case name of 240 bytes passes and then fails
with `OSError` on the lock file: limit the base name to 255 less the longest thing added to it (the
lock's `.` and `.outputs.writer`, or the temporary name of `atomic_write`).

## 13. Smaller points (low)

- A run killed inside a whole-file write leaves `.C.EGRID.xxxxxxxx.tmp` for good (shown). Under the
  lock, `remove_replaced_files` can remove those of its own case name.
- If the constructor of `RunOutputs` fails after it takes the lock (`run.py:656-658`), the lock stays
  held while the error is referenced, so a retry in the same `except` is refused (shown). Release it
  in an `except BaseException`.
- The index takes 77 bytes and 4 us a record (2 million empty records: 154 MB, 8.4 s), and the cap
  is 50 million, so a 1.2 GB file of empty headers asks for about 3.9 GB and minutes. Lower
  `MAXIMUM_RECORDS` (`records/types.py:68`) to 5 million, or make it a field of `load_limits`.
- `NaN` is written as `0` in the summary on purpose, `inf` goes through as `inf`. In the restart
  file both go through. A viewer shows that as a real value, so count them once in a warning.

## Checked and sound

- No `pickle`, `eval`, `exec`, `np.load`, memory maps or decompression in `outputs/` or `files/`.
- `evaluation.py` evaluates no expressions: `RowReader` calls typed `Summary` objects that
  the program made, by position, and turns a failure into `NaN` and a kept error. No text from
  a deck or file is ever run or used to look up an attribute, so there is no recursion, power or
  attribute surface. Its buffers are made once and remade only when the wells change.
- There is no RFT reader or writer, only the name of the extension (`naming.py:63`). `EGRID` and
  `INIT` are written only; reading them is `RecordFile`, covered above.
- Headers: negative counts, `C000`, bad tags, and bad extended counts are refused, and a record larger
  than the file is treated as a cut-off end.
- Case names: `..`, separators and control characters are refused.
- A summary file cut at 248 places was continued correctly from every one.
- 60 opens and full reads of a 200-well summary: no descriptor left, 0.1 MB growth.
- An observer that fails is still closed, so the log attachment and files do not stay open.
- Repeated runs: 20 runs of SPE1 case 1, 25 steps each, with every file and all six reports: 0.0 MB
  growth, no descriptor or log handler left, and nothing of `outputs/` among the largest Python
  allocations that stayed. (Run from the working tree, not the export.) The files cost 0.3 s a run
  (0.66 s against 0.34 s), which was not split further.

## Not tested

Windows and network file systems, a disk that really fills, a file changed by another program while
it is read, and ensembles with `case_files` (their paths come from the store's own member
directories).

## Tests to add

One class for each of 1 to 9: a parametrized table of damaged records that must raise
`OutputFormatError` or `UnsafeDataError`, and the fuzz loop above with a fixed seed and a few hundred
changes (under 1 s).
