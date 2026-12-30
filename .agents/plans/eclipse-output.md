# Eclipse-style output files, and the text reports of a run: plan

Status: draft for owner review. Planning pass only, nothing in `src/`, `tests/` or `docs/` changed. Scope:
write and read the binary (and formatted) result files that Eclipse-family tools exchange, write a run's text
reports, and connect both to `run_case`. Implementation is staged so that each stage ships alone.

## 0. Start here (for the implementer)

- Read `AGENTS.md`, `.agents/codemap/README.md`, then the map files `core.md`, `serde.md`, `simulation.md` and
  `schedule-timestep.md`. Then sections 2, 3 and 4 here, and the stage you do.
- Do the stages in order. Stage 1 is the foundation, and every other binary stage only calls it.
- Facts carry a mark. **[file]** was read out of real files that OPM Flow 2026.04 wrote, which are in the
  owner's untracked `data/test/` (`SPE3CASE1.*`). **[OPM]** was read in the opm-common source. **[resfo]** is
  in the resfo format page. **[memory]** and **UNCONFIRMED** are not backed by anything read for this plan:
  check them before the code relies on them.
- OPM Flow and its file tools are on the owner's machine (`/usr/local/bin/flow`, Docker image
  `openporousmedia/opmreleases:2026.04_amd64`, with `compareECL`, `convertECL`, `arraylist`, `summary`).
  Eclipse itself is not. Use them to check by hand, never in the test suite.
- opm-common is GPL-3. Work from the facts here and from the files, and do not copy or translate its code (see
  Q1).
- Nothing here really needs numba (unless it would benefit greatly). It is I/O and NumPy. Do not add a kernel.
- Use the most optimize datastrutures from the stdlib, numpy, etc, like structs, array, ctypes, if possible. We need this PERFORMANT, FAULT-TOLERANT, AND MEMORY RESILIENT AS FUCKK!!! Writing should be greedily memory efficient but fast as fuck too

## 1. Decisions in this plan

- One record layer. Every binary file below is the same sequence of (name, count, type, data) records, and
  every formatted file is the same records as text. So the package is split by what a file holds, not into
  `binary/` and `text/`: `UNRST` and `FUNRST` differ only in the codec.
- BORES implements the format itself. It is small, and the libraries are LGPL or GPL.
- Writes are synchronous by default, with no writer thread. A prototype wrote float64 to big-endian float32
  records at about 1.6 GB/s, so a Norne-size report step (113,000 cells, 5 arrays, 2.3 MB) costs a few
  milliseconds. A thread adds a failure mode to save nothing (measure in stage 3).
- Reads use positioned reads into NumPy arrays, not `mmap`. If another process shortens a mapped file the
  reader dies of `SIGBUS`, which Python cannot catch, and Windows refuses to replace a mapped file. The
  prototype read 2.3 GB/s without it. Memory stays bounded either way.
- `run_case` gets one new argument, `outputs=`. A `RunObserver` alone is not enough (section 5).
- Restart files are written for viewing and comparing, and say so in their header. Starting a run from one is
  not planned yet. `RunCheckpoint` stays the exact restart for now, we will add the restart option later.
- The text reports take their numbers from `StepReport` and their messages from the log.

## 2. Every file type

"Now" is in the stages below, "later" is wanted but deferred, "never" is not planned. Extensions are for a
case called `CASE`.

Binary, each with a formatted (text) twin:

- **SMSPEC** (`.SMSPEC`, formatted `.FSMSPEC`). Which summary vectors exist, with their names, wells, numbers
  and units. Read by every plotting tool. Now: useless without it, cheap.
- **UNSMRY** (`.UNSMRY`, `.FUNSMRY`). The summary values of all time steps, appended as the run goes. Now: the
  most used result file.
- **Separate summary files** (`.S0001`.., formatted `.A0001`..). The same records, one file for each report
  step. Read now, written later: a deck without `UNIFOUT` asks for them, but every reader takes the unified
  file.
- **ESMRY** (`.ESMRY`). OPM's own column-wise summary: one record per vector, so a tool plots one vector
  without reading the rest. It is not an Eclipse file. Now, as an export at the end of a run.
- **UNRST** (`.UNRST`, `.FUNRST`). Per-cell solution and wells at the report steps asked for, in one file.
  Read by ResInsight, Petrel, resdata. Now.
- **Separate restart files** (`.X0001`.., formatted `.F0001`..). The same, one file for each report step. Now:
  only the naming differs.
- **EGRID** (`.EGRID`, `.FEGRID`). Corner-point geometry, active cells, NNC pairs. Now: no viewer shows a
  UNRST without it.
- **INIT** (`.INIT`, `.FINIT`). Static properties: pore volume, permeability, transmissibility, regions. Now,
  with EGRID.
- **RFT** (`.RFT`, `.FRFT`). Pressure, saturation and rates along each well at asked times. Later: it needs
  `WRFT`/`WRFTPLT`, which the deck reader does not know.
- **GRID** (`.GRID`, `.FGRID`). The older geometry file with one record group per cell. Never written,
  superseded by EGRID. Reading it: only on request.
- **RSSPEC / INSPEC** (`.RSSPEC`, `.INSPEC`). Index of what is in the restart and INIT files. Never: the
  reader here builds its own index in milliseconds, and the contents are UNCONFIRMED.
- **SAVE, FLUX, RFLUX, LGR and dual-porosity content**. Never, no matching feature in BORES. Records that
  BORES does not know are skipped on reading, never an error.

The appends and single-step & single-file (X*) writes should be done in intelligent batches (size configurable), but resilient and fault-tolerant

Text only:

- **PRT** (`.PRT`). The human report of a run. Now, in formats of our own.
- **DBG** (`.DBG`). Convergence details and debug messages. Now.
- **MSG** (`.MSG`). Messages alone. Now, as a route of the same sink.
- **RSM** (`.RSM`). Summary vectors as a fixed-width table (`RUNSUM`). Later: `as_dataframe().to_csv` covers
  most of the need. The column layout is UNCONFIRMED.
- **GRDECL**. Already written and read by `grids/io/grdecl.py`. Out of scope, but see section 7.

## 3. The formats

### 3.1 The record (all binary files)

- A Fortran sequential unformatted file. Every block is `int32 n`, `n` bytes, `int32 n`. All numbers are
  big-endian. [resfo, OPM, file]
- A record is a header block of 16 bytes: 8 characters of name padded with blanks, `int32` count, 4 characters
  of type. So the header is 24 bytes on disk. The data blocks follow it. [resfo, OPM, file]
- Types: `INTE` int32, `REAL` float32, `DOUB` float64, `LOGI` int32, `CHAR` 8 characters, `C0nn` nn characters
  (for example `C011`), `MESS` no data (a marker such as `STARTSOL`). [OPM, file]
- Data is split into blocks of at most 1000 elements for numbers and logicals and 105 for `CHAR` and `C0nn`. A
  2592 element `REAL` record has blocks of 4000, 4000 and 2368 bytes. [OPM, file]
- A count of zero has no data block. [file: `ENDGRID`]
- Logical true is `0xFFFFFFFF` (-1) in Eclipse style and `1` in Intersect style. False is 0. Write -1, and
  read anything that is not 0 as true. [OPM, file for -1]
- A count above 2^31 - 1 has an extra header first, same name, count `-(count // 2^31)`, type `X231`. The next
  header holds `count % 2^31`. [resfo, OPM] Read it, and refuse to write it: no BORES array comes near.
- Strings are ASCII, blank padded, and stripped on the right when read.
- Little-endian files are not standard, but some tools write them. The first 4 bytes are 16 in one byte order
  or the other, so detection is free. Read both, write big-endian only.

### 3.2 The formatted twin

- Header line: `(1X, "'", A8, "'", 1X, I11, 1X, "'", A4, "'")`. [resfo, OPM]
- Values per line and width: `INTE` 6 of 12, `REAL` 4 of 17, `DOUB` 3 of 23, `LOGI` 25 of 3 (`T`/`F`), `CHAR`
  7 of 11 in quotes, `C0nn` `80 // (nn + 3)` of `nn + 3`. The line also breaks after every 1000 (105)
  elements. [OPM]
- `REAL` is `0.12345678E+01`, `DOUB` is `0.12345678901234D+01`: the mantissa starts with `0.`, and a
  three-digit exponent drops the letter `D`. [OPM] The width is fixed, so the offsets of the next record can
  be computed as in the binary file.
- 8 digits hold a float32 only just: not every value survives the text. Round trips of `REAL` through
  formatted files are tested to 1 unit in the 8th digit, not for equality. `DOUB` likewise at 14.

### 3.3 SMSPEC and UNSMRY

Records of SMSPEC, in this order [file, OPM]:

- `INTEHEAD` 2 `INTE`: unit code (1 metric, 2 field, 3 lab), simulator code (100).
- `RESTART` 9 `CHAR`: root name of the run this one restarts from, blank without. 17 words when it is longer
  than 72 characters.
- `DIMENS` 6 `INTE`: number of vectors, nx, ny, nz, 0, report step restarted from (0 without in the file read,
  -1 is also written by OPM code paths).
- `KEYWORDS` `CHAR`, `WGNAMES` `CHAR`, `NUMS` `INTE`, `UNITS` `CHAR`: one element per vector. `:+:+:+:+` is
  the name when there is no well. Older files call `WGNAMES` `NAMES`.
- `STARTDAT` 6 `INTE`: day, month, year, hour, minute, seconds in microseconds.
- `RUNTIMEI` 50 `INTE`, optional: OPM's progress record. Not written by BORES.
- `NUMS` of a block vector is `i + nx*(j-1) + nx*ny*(k-1)`, all 1-based (cell 7,7,4 of 9x9x4 is 304, checked),
  of a region vector the region number, 0 for field and well vectors. [file] Aquifer vectors: the aquifer
  number. [memory]
- `TIME` is the first vector and `YEARS` the second. [file]

UNSMRY [file, OPM]:

- `SEQHDR` 1 `INTE` once before the first step of each report step, then for each time step `MINISTEP` 1
  `INTE` (a running number) and `PARAMS` `REAL` with one value per vector, in the order of SMSPEC.
- What `SEQHDR` holds differs between writers. OPM writes the report step. Its source says the real meaning is
  not known. Use it as a separator on reading and do not trust the number.

### 3.4 ESMRY

[file, OPM] Records: `START` 7 `INTE` (day, month, year, hour, minute, second, millisecond), optional
`RESTART` and `RSTNUM`, `KEYCHECK` strings (`C0nn`, keys such as `WBHP:INJ` and `BRS:1,9,1`), `UNITS`, `RSTEP`
`INTE` per time step (the report step number at the last time step of a report step, else 0), `TSTEP` `INTE`
(0, 1, 2, ...), then `V0`, `V1`, ... `REAL`, one per key, one value per time step. It cannot be appended to.
OPM rewrites the whole file every so often during a run. BORES writes it once at the end from `SummaryReport`,
which is already stored by column.

### 3.5 Restart files

One group per report step written [file, OPM]:

- `SEQNUM` 1 `INTE`, the report step (unified file only), 0 for the initial state.
- `INTEHEAD` 411 `INTE`, `LOGIHEAD` 121 `LOGI`, `DOUBHEAD` 229 `DOUB`.
- Groups and wells: `IGRP SGRP XGRP ZGRP`, `IWEL SWEL XWEL ZWEL`, `ICON SCON XCON`. Absent at step 0.
- `STARTSOL` `MESS`, then `REAL` arrays over the active cells in natural order (`PRESSURE`, `RS`, `RV`,
  `SGAS`, `SWAT`), then `ENDSOL` `MESS`. Oil saturation is not stored: it is the rest.

Header items to fill (0-based indices) [OPM, the values checked in the file]:

- `INTEHEAD`: 1 version, 2 unit code, 8/9/10 nx/ny/nz, 11 active cells, 14 phases (1 oil + 2 water + 4 gas),
  16 wells, 17 most completions per well, 18 groups, 19 most wells per group, 20 most groups, 24/25/26/27
  items per well in `IWEL`/`SWEL`/`XWEL`/`ZWEL` (155/122/131/3 in the file), 32/33/34 items per connection in
  `ICON`/`SCON`/`XCON` (26/42/58), 36..39 the same for groups, 64/65/66 day, month, year, 67 time steps so
  far, 68 report step, 94 simulator (100, OPM writes that too), 102 above 0 when the file is for graphics only
  and cannot be restarted from, 206/207 hour, minute, 410 seconds in microseconds.
- `LOGIHEAD`: 0 dissolved gas, 1 vaporized oil (both true in the SPE3 file, which has both; index 0 and 1 are
  UNCONFIRMED in words), 16 end-point scaling, 14 dual porosity.
- `DOUBHEAD`: 0 time in days, 160 start date and 161 current date as a day number, which is `floor(365.25 *
  year) + day_of_year` counted in a non-leap year (2015-01-01 is 735979, checked).
- `IWEL` per well: 0/1 head i/j, 2/3 first and last k, 4 connections, 5 group, 6 type, 7 active control, 10
  status. Read the codes for type (producer 1, then water, oil and gas injectors) from a Flow file:
  UNCONFIRMED here.
- `XWEL` per well: 0 oil, 1 water, 2 gas, 3 liquid, 4 reservoir rate, 5 THP, 6 BHP, 7 water cut, 8 GOR,
  18/19/20 produced and 22/23/24 injected totals of oil, water, gas.
- `ICON` per connection: 0 sequence, 1/2/3 i, j, k, 5 status (above 0 open), 13 direction. The arrays are
  sized for the most connections per well, so short wells have blank entries.
- `ZWEL`: 3 words of 8 characters per well, the name first.

### 3.6 EGRID and INIT

EGRID [file, OPM]: `FILEHEAD` 100 `INTE` (0: 3, 1: 2007, 5: 0 single porosity, 6: 1 corner point), optional
`MAPUNITS` and `MAPAXES` (6 `REAL`), `GRIDUNIT` 2 `CHAR` (`METRES`/`FEET`/`CM`, blank), `GRIDHEAD` 100 `INTE`
(0: 1, 1/2/3: nx/ny/nz, 24: 1), `COORD` `REAL`, `ZCORN` `REAL`, `ACTNUM` `INTE`, `ENDGRID` empty `INTE`. With
NNCs: `NNCHEAD` 10 `INTE` (0: count, 1: grid 0), `NNC1`, `NNC2` 1-based natural cell numbers. `ACTNUM` may be
left out when all cells are active [memory]: write it always.

INIT [file, OPM]: `INTEHEAD LOGIHEAD DOUBHEAD`, then `PORV` over **all** cells (0 for inactive), and every
other array over the active cells: `DEPTH DX DY DZ PORO PERMX PERMY PERMZ NTG TRANX TRANY TRANZ MULTX.. EQLNUM
FIPNUM PVTNUM SATNUM`. `TRANNNC` `REAL` in the order of `NNC1`. The tables (`TABDIMS`, `TAB`) are not written.
`TRANX` of a cell is its connection to the next cell in +x [memory; the SPE3 values agree with the hand
formula `0.001127 k A / L`]. Connections that are not to the i+1, j+1 or k+1 neighbour (faults) are NNCs in
these files.

### 3.7 RFT

[OPM] One group per well and time: `TIME`, `DATE`, `WELLETC` (16 `CHAR`: name, type, units), the connection
cells `CONIPOS CONJPOS CONKPOS`, then `DEPTH PRESSURE SWAT SGAS` and, for flow, `CON*` arrays.

### 3.8 Units

The labels are part of the file. BORES counts FIELD gas in scf and FIELD reservoir volume in ft3, and the
files use Mscf and rb, so a plain copy is wrong by 1000 or 5.6146. This is the most likely silent error of the
whole plan. Labels from [OPM], field ones also from [file]:

- Pressure: `PSIA`, `BARSA`, `ATMA`. Time: `DAYS`, `DAYS`, `HOURS`. Length: `FT`, `M`, `CM`.
- Liquid surface rate: `STB/DAY`, `SM3/DAY`, `SCC/HR`. Gas rate: `MSCF/DAY`, `SM3/DAY`, `SCC/HR`.
- Volumes: `STB`, `SM3`, `SCC`. Gas: `MSCF`, `SM3`, `SCC`. Reservoir: `RB`, `RM3`, `RCC`.
- GOR: `MSCF/STB`, `SM3/SM3`, `SCC/SCC`. OGR: `STB/MSCF`, `SM3/SM3`, `SCC/SCC`.
- Transmissibility: `CPRB/DAY/PSI`, `CPM3/D/B`, `CPRCC/HR/ATM`. BORES's interior transmissibilities are
  geometric (mD ft) and need `get_darcy_flow_constant`; NNC ones already have it.
- A model in `UnitSystem.SI` has no code here: its files are written in METRIC.

## 4. Grouping and design

### 4.1 What shares what

- Group A, the record stream: all the binary files and their formatted twins. Shared: codec, index, reader,
  writer, recovery of a cut-off tail.
- Group B, streams of steps inside A, which are appended to: UNSMRY (`MINISTEP` groups), UNRST (`SEQNUM`
  groups), RFT (`TIME` groups). Shared: a step table, cutting back to a step, append.
- Group C, written once and whole inside A: SMSPEC, ESMRY, EGRID, INIT, separate restart files. Shared:
  `atomic_write`.
- Group D, line-oriented text: PRT, DBG, MSG. Shared with `bores.logs`, nothing with A.

### 4.2 Package

    src/bores/outputs/
      __init__.py       exports
      naming.py         CaseFiles, OutputFile (every extension, unified or separate, formatted or not)
      units.py          FileQuantity: label and factor for each kind of quantity and unit system
      records/
        types.py        ElementType, RecordHeader, limits
        binary.py       encode and decode blocks (NumPy)
        formatted.py    the same for text
        index.py        RecordEntry, scan_records
        reader.py       RecordFile, RecordView
        writer.py       RecordWriter (append), write_records (whole file, atomic)
      summary.py        SMSPEC, UNSMRY, ESMRY: writer, reader, SummaryReport both ways
      restart.py        UNRST and separate files: writer, reader
      grid.py           EGRID
      initial.py        INIT
      reports/
        sinks.py        CappedFileSink, RunRoute
        tables.py       the text formats
      run.py            OutputPlan, CaseOutputs (what run_case calls)

`outputs/records` imports only `errors`, `types`, `filesystem` and `serde/limits`. `outputs/run.py` is the
only module that knows `simulation`. It is not called `results`, a name the ensemble already has.

### 4.3 Signatures

```python
class ElementType(enum.Enum):
    INTEGER = "INTE"
    REAL = "REAL"
    DOUBLE = "DOUB"
    LOGICAL = "LOGI"
    CHARACTER = "CHAR"
    STRING = "C0"
    MESSAGE = "MESS"


@attrs.frozen(kw_only=True, slots=True)
class RecordEntry:
    """Where one record of a file is, and what it holds."""

    name: str
    """The name, without its trailing blanks."""

    element_type: ElementType
    """The type of its elements."""

    element_size: Integer
    """Bytes of one element. Only a `STRING` record chooses its own."""

    count: Integer
    """How many elements it has."""

    offset: Integer
    """Byte offset of its header."""

    data_offset: Integer
    """Byte offset of its first data block."""

    end: Integer
    """Byte offset just after the record."""


class RecordFile:
    """A record file open for reading. It holds one descriptor and an index, never the data."""

    def __init__(self, path: str | Path, *, formatted: Boolean | None = None) -> None: ...
    @property
    def entries(self) -> RecordIndex: ...
    @property
    def is_complete(self) -> Boolean: ...  # False when the last record was cut off
    def __getitem__(self, name: str) -> "RecordView": ...  # the first of that name
    def find(self, name: str, *, occurrence: Integer = 0) -> "RecordView": ...
    def read(
        self,
        entry: RecordEntry,
        *,
        start: Integer = 0,
        stop: Integer | None = None,
        out: NumberArray[OneDimension] | None = None,
    ) -> NumberArray[OneDimension]: ...
    def refresh(self) -> Integer: ...  # indexes what a live run has added since
    def close(self) -> None: ...  # and a context manager


class RecordView:
    """One record that is read when asked for: `view.read()`, `view[10:20]`, `len(view)`."""


class RecordWriter:
    """Appends records to a file in whole groups, so that a killed run loses at most the last one."""

    def __init__(
        self,
        path: str | Path,
        *,
        formatted: Boolean = False,
        append: Boolean = False,
        keep_until: Integer | None = None,
        sync_interval: Number = 30.0,
    ) -> None: ...
    def add(
        self,
        name: str,
        values: npt.ArrayLike | typing.Sequence[str] | None = None,
        *,
        element_type: ElementType,
        element_size: Integer | None = None,
    ) -> None: ...
    def commit(self) -> None: ...  # writes the group added so far, then flushes
    def close(self) -> None: ...


def write_records(
    path: str | Path, records: typing.Iterable[Record], *, formatted: Boolean = False
) -> None: ...  # whole file, atomic
```

`RecordIndex` keeps its columns in NumPy arrays (name as `S8`, type code, count, offsets) and builds a
`RecordEntry` only on access, like `SummaryRecords` does. A long UNSMRY has 100,000 records, and one object
each would cost more than the data.

The element type is always given by the caller. Guessing it from the dtype would let a float64 array become
`DOUB` where every reader expects `REAL`.

Above it:

```python
class SummaryFile:  # SMSPEC with UNSMRY, separate files or ESMRY
    keys: tuple[str, ...]
    units: Mapping[str, str]

    def read(self, key: str) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]: ...
    def to_report(self, *, unit_system: UnitSystem | None = None) -> SummaryReport: ...


class RestartFile:  # UNRST or a directory of separate files
    report_steps: tuple[Integer, ...]

    def at(self, report_step: Integer) -> "RestartStep": ...
    def __iter__(self) -> Iterator["RestartStep"]: ...


class RestartStep:  # lazy: header, wells and arrays on demand
    time: Number
    date: datetime.datetime

    def read(self, name: str) -> CellArray: ...  # over the active cells, as in the file
    def to_solution(self, *, unit_system: UnitSystem) -> "Solution": ...
```

### 4.4 Encoding without a Python loop

- Whole blocks: a structured dtype `[("head", ">i4"), ("data", ">f4", (1000,)), ("tail", ">i4")]`. Fill a
  reused buffer of 256 blocks (1 MB), write it, repeat, then one short block. The conversion float64 to
  float32 happens in that assignment, so there is no second copy of the array.
- Reading is the reverse, and checks `head` and `tail` of all blocks in the buffer at once.
- The byte offset of element `e` in a numeric record is `data_offset + 4 + e * size + (e // 1000) * 8`, so a
  slice reads only its own blocks.
- Overflow: a finite float64 beyond float32 range becomes infinite. Check once per buffer and raise
  `ValidationError` naming the record. `NaN` is written as it is, except in `PARAMS`, where BORES uses it for
  a shut well's BHP: write 0 there, as the reference does.

### 4.5 Finding a spot without scanning everything

- Building the index hops from header to header: 24 bytes read, the size computed, the next header. The data
  is not read. A UNRST with 250 report steps of 30 records is 7,500 short reads.
- The hop trusts the standard block sizes, and checks the trailing marker of the last block. If it does not
  fit, the slow path follows every block marker, so odd block sizes still read.
- From the index a step table is made: `SEQNUM` value to first record. Then any array of any step is one seek
  and one read.
- One vector over all steps of UNSMRY: every size there is a multiple of 4 bytes, so with the data offsets of
  all `PARAMS` in an array, the word position of vector `v` is known for every step at once. Read the file in
  8 MB pieces and pick those words (prototype: reading all of a 33 MB file of 20,000 steps took 9 ms from the
  page cache). When a step is larger than 64 KB, read just the words with one positioned read each.
- No side index file. It would have to be kept in step with a file other programs also write, and it saves
  milliseconds. Reconsider only if stage 3 measures an index above 1 s.

### 4.6 Crash safety

- `RecordWriter` gathers a group (one time step, one report step) and hands it to the OS in order on `commit`.
  A killed process can leave only the last group partial, and never touches earlier ones.
- `flush` every commit. `fsync` when `sync_interval` seconds passed since the last, and on close. A power cut
  then costs at most that much of the run.
- A cut-off tail on reading: whole groups are served, `is_complete` is `False`, and one warning says how many
  bytes were left out. A UNRST step without its `ENDSOL` is not served.
- Opening with `append=True` cuts the tail to the last whole group first. After a restart from a
  `RunCheckpoint` at time T, it also cuts the steps after T. OPM truncates in the same way.
- SMSPEC, ESMRY, EGRID and INIT go through `atomic_write`. OPM rewrites SMSPEC in place, which a reader can
  catch half done.
- One writer: a `FileLock` on `.CASE.outputs.writer` in the directory for the life of the run, as the stores
  do. Readers take nothing, so a live run can be plotted. On Windows the file is opened so that others can
  read it.

### 4.7 Hostile and broken files

Same stance as serde. Refusals are `UnsafeDataError`, and a new `OutputFormatError(StorageError)` in
`bores/errors.py` is for a file that is damaged or not of this format.

- Open regular files only, through the checks of `read_regular_file` (split its opening part out as
  `open_regular_file` in `filesystem/files.py`). Writers do not follow links: share the opening code of
  `FileSink._open_without_following_links` in `filesystem/safety.py`.
- A header must have length 16 at both ends, a known type and a count that is not negative (except `X231`).
  Its size is compared with the bytes the file still has **before** anything is allocated, and with
  `get_array_limit()`. So a file can never ask for more memory than its own size.
- `C0nn` needs 1 to 99 [resfo; OPM's reader takes three digits]. `X231` must be followed by a header of the
  same name, and its size is computed in Python integers.
- `MAXIMUM_RECORDS` (50,000,000) bounds the index of a file made of empty records.
- Counts from SMSPEC (`DIMENS`) and INTEHEAD (`nx*ny*nz`, wells times items) are claims. Check them against
  the lengths of the real records, never allocate from them.
- Names from a file are never used as paths. The `RESTART` root in SMSPEC is given back as text and not
  opened, unlike in OPM.
- Formatted numbers are parsed with a strict pattern, with a limit on line length.

## 5. How a run writes them

### 5.1 The hook

A `RunObserver` cannot do it: it gets a `StepReport`, no state, and it is called **before** the schedule
advances, while the summary vectors are recorded **during** that advance. An observer that fails is dropped,
which is right for a display and wrong for results.

So `run_case`, `run` and `SimulationCase.run` take `outputs: OutputPlan | None = None`:

```python
@attrs.frozen(kw_only=True)
class OutputPlan:
    """Which files a run writes, where, and how often."""

    directory: Path
    name: str = "CASE"
    """The base name of the files. `OutputPlan.from_deck` takes it from the deck's file name."""

    summary: Boolean = True
    column_summary: Boolean = False
    """Whether to also write the `ESMRY` when the run ends."""

    restart: RestartCadence | None = RestartCadence()
    grid: Boolean = True
    initial: Boolean = True
    reports: tuple[ReportFormat, ...] = (RunReport(), StepTable())
    formatted: Boolean = False
    unified: Boolean = True
    overwrite: Boolean = False
    on_error: OutputErrorAction = OutputErrorAction.WARN
```

`CaseOutputs` is what the plan opens for one run. The loop calls it in four places:

- `start(case, run_info, checkpoint)` after `on_run_start`: writes EGRID, INIT, SMSPEC, and the initial state
  as step 0.
- `step(report, time, report_step, build_state)` right after `advance_schedule`: appends the new summary
  moments, and calls `build_state` only if the cadence wants this step. `build_state` is the loop's own
  closure, so no state is built twice: share the result with the `yield` below.
- `reject(report)` where the observers hear of a cut step.
- `finish(summary, error)` in the `finally` of `run_case`: ESMRY, the end of the reports, sync, close. It runs
  for failed and stopped runs too.

The time goes to the `OUTPUT` phase of the profile. With `outputs=None` the loop does one comparison.

Verify in stage 2 (this is the likeliest physics mistake): a rate at report time T must be that of the step
that ended at T, not of the controls that start at T. The recording happens inside `Schedule.advance` at T,
next to the well actions of the same time. Compare with Flow on a deck with a rate change at a report time.

### 5.2 Cadence

- Summary: a group for each new moment in `case.summary`. Today a deck records only at report times. The files
  of other simulators hold every time step unless `RPTONLY` is given. See Q2.
- Report step number: the position of the time in `case.time_targets.times`, counted from 1, found with the
  same `snap` as the loop uses. A time added by the user shifts the numbers, which is allowed: they only have
  to rise.
- Restart: `RPTRST BASIC=n`. 0 none, 1 and 2 every report step, 3 every `FREQ`th, 4 the first report of each
  year, 5 the first of each month, 6 every time step. 0 to 2 are [OPM], 4 agrees with the SPE3 file (`BASIC=4`
  gave steps 0, 8, 20, 32), 3, 5 and 6 are [memory]. Without `RPTRST` a deck gets no restart file.
  `OutputPlan` built by hand defaults to every report step.

### 5.3 Failures

The run is worth more than its files. With `WARN` a failed write (full disk, lost mount) is logged at ERROR
once, that file is closed at its last whole group, the others go on, and `RunSummary.output_errors` lists it,
so it cannot pass unseen. `RAISE` ends the run with `SimulationCaseError`. Everything that can be checked
early (directory writable, names, existing files, a grid that cannot be an EGRID) raises before the first step
under both.

### 5.4 Checkpoints and ensembles

- `run_case(case, restart=checkpoint, outputs=plan)` with files of that name present: cut back to the
  checkpoint's time and append. The vectors must match SMSPEC, otherwise raise. Without files present, start
  new ones holding what the checkpoint's summary has.
- `RunCheckpoint` does not change. The writer's position is in the files themselves.
- Ensemble: `EnsembleOutput(case_files=OutputPlan-without-directory)`. Each member writes into its own
  directory, in its own process, so nothing is shared. Every member writes the same EGRID and INIT unless
  `grid=False, initial=False`. The default is no case files, as now.

### 5.5 Reading a run back

- `SummaryFile.to_report()` gives a `SummaryReport`, so `as_dataframe`, `series` and `at` work. It needs a
  bulk constructor, `SummaryReport.from_columns(times=, time_steps=, dates=, values=)`: `record_all` in a loop
  is per-record Python work. Keys follow BORES (`WBHP:PROD`, `BPR:7,7,4`, `ROIP:1`).
- Values were float32 in the file and `TIME` too, so two very small steps can have the same time.
  `SummaryReport` wants rising times: keep the last of equal ones, and say how many were dropped.
- `RestartStep.to_solution()` gives `Solution(StoreSerializable)`: pressure, the three saturations, Rs and Rv
  over all grid cells, `NaN` where inactive, with `as_dataframe` through `bores.dataframes`.
  `DataStream(RestartFile(...).solutions())` then works unchanged.
- It is not a `ReservoirState`. That has bubble points, masses, water-dissolved gas and hysteresis, which the
  file does not hold and which must not be invented.

### 5.6 What a restart from UNRST would need (not planned)

Masses and saturation pressures recomputed from PVT, Rsw and hysteresis arrays (`SOMAX`, `SGMAX` and the
like), well controls, limits and totals from `IWEL/SWEL/XWEL` mapped back to `WellControls`, the schedule
replayed to that date, and float32 pressures accepted. It would restart near the state, not on it. Weeks of
work with Flow as the check. The deck's `RESTART` stays refused as it is now.

## 6. Text reports and the log

### 6.1 Two sources

You suggested a sink that captures logs from chosen APIs and writes them in its own format. That is right for
messages, warnings and convergence details. It is not right for tables of numbers: the background queue drops
records when full, `step_accepted` is a DEBUG record with four fields, and the user's level would decide what
the report contains. `StepReport` already has all the numbers. So a report format is an object that may listen
to both:

```python
class ReportFormat(typing.Protocol):
    """One kind of text report. Every hook is optional."""

    extension: str
    route: RouteMatch | None  # which log records it wants, None for none

    def start(self, info: RunInfo, write: typing.Callable[[str], None]) -> None: ...
    def step(self, report: StepReport, write: ...) -> None: ...
    def reject(self, report: RejectionReport, write: ...) -> None: ...
    def event(self, event: LogEvent, write: ...) -> None: ...
    def finish(self, summary: RunSummary, error: BaseException | None, write: ...) -> None: ...
```

### 6.2 The formats to ship

- `RunReport` (`.PRT`): what was run (title, grid, phases, wells, options), warnings once each, then the end:
  status, steps, cuts, iterations, material balance ledger, profile (`describe_profile`).
- `StepTable` (`.PRT`): one line per step: number, time, date, size, cuts, Newton iterations, pressure range,
  worst balance. A header again every 50 lines.
- `WellReport` (`.PRT`, at report steps): rates, totals and BHP per well, with a field line. There is already
  a `WellReport` in `monitoring/reports.py`, so name this one `WellTable`.
- `BalanceReport` (`.PRT`, at the end): the ledger by component. Per report step only if the ledger can be
  taken during a run, which it cannot today: `build_ledger` runs once at the end.
- `ConvergenceLog` (`.DBG`): `newton_iteration`, `linear_solve`, `well_not_settled` and `step_rejected` events
  as columns.
- `MessageLog` (`.MSG`): `level>=INFO`, one per line.

Formats that share an extension share one file, in the order given.

### 6.3 Attaching to the log

- `configure_logging` replaces the one handler BORES has, so a run must not call it. Add to `bores.logs` a
  context manager `attach_sinks(sinks=, level=, match=)` that adds a second `SinkHandler` for its length and
  removes it after.
- Records of a run carry `run_id`, so the match is always narrowed to this run. Two runs in one process do not
  write into each other's files.
- Level: DBG needs DEBUG records, and the `bores` logger's level stops them at the source. While attached, the
  logger's level is lowered, and the handlers already there keep their old effective level, so the user's
  console does not fill up. Count nested attachments, and restore on the last.
- Cost: with DEBUG on, every guarded call formats. Measure in stage 5: `ConvergenceLog` is off by default, and
  the plan's docstring says what it costs.

### 6.4 File policy

- `CappedFileSink(FileSink)`: `maximum_bytes` (64 MB for DBG, 256 MB for PRT). At the cap, DBG rotates as
  `FileSink` does and keeps the newest. PRT stops the step table, writes one line that says so, and still
  writes the end.
- Flush at each report step and on a warning. `fsync` only on close. A log is not worth more.
- Never into the run: `SinkHandler` swallows and reports sink errors once already. `CaseOutputs` does the same
  for the formats.
- Text is escaped as `TextFormatter` does (`escape_control_characters`), since well names come from decks.
  UTF-8, `\n` on every system.

## 7. The deck

Relation to `DeckFile`: none in code. A deck is free-format text of keywords with operators and includes, and
these are fixed records. What is worth taking over is the shape of the API (`has`, `get`, lazy parsing,
`strict`), the unit handling, and for EGRID the `rederive_corner_point_arrays` path of `dump_grdecl`.
`OutputPlan.from_deck` reads `OutputOptions`, which `load_output_options` already fills and which nothing uses
yet.

Keywords and what they will do:

- `UNIFOUT`: one unified file. Without it Eclipse writes separate files. Take it for restart. For the summary
  always write the unified one (Q3).
- `MULTOUT`: separate files. Not read today: add as a flag.
- `FMTOUT`: formatted files. `FMTIN`, `UNIFIN`: how to read input restarts. Not used, the reader detects both.
- `INIT`: write INIT. `GRIDFILE`: second item writes EGRID (default 1, also without the keyword). First item
  asks for GRID: warn that it is not written.
- `RPTRST`: cadence (5.2) and extra arrays. Support `BASIC`, `FREQ`, `ALLPROPS`, `DEN`, `VISC`, `KRO`, `KRW`,
  `KRG`, `PCOW`, `PCOG`, `PBPD`, `NORST`. Others: one warning naming them all.
- `RPTRST` as integers: positions 1 `BASIC`, 6 `FREQ`, 16 `NORST` [OPM]. `ReportRequest.flags` is typed
  `tuple[str, ...]` but holds integers and `None`: correct the annotation in stage 3.
- `RPTSCHED`: also takes `RESTART=n` [memory]. Otherwise it names tables of the PRT. Map `WELLS` to
  `WellTable` and `NEWTON`/`SUMMARY` to `StepTable` [names from memory], ignore the rest with one warning.
- `RPTSOL`: `RESTART=n` above 1 writes step 0 [memory]. `RPTPROPS`: not used.
- `SUMMARY` section: already gives the vectors. `RPTONLY`: record at report times only. Not read today: add
  (Q2). `ALL`: UNCONFIRMED list, not planned.
- `RUNSUM`: a table of the summary in text. Log that `as_dataframe` does it until RSM exists. `SEPARATE` (to
  its own file), `EXCEL`, `LOTUS`: not read.
- `MESSAGES`: print limits apply to `MessageLog`. The stop limits: not applied, warn when set.
- `OUTSOL`, `RPTSMRY`, `SAVE`, `NOECHO`/`ECHO`: no effect.
- `RESTART`: not supported, as now.

Nothing is written because a deck has these keywords. A run writes only when it is given `outputs=`.

## 8. Things in BORES that must change first

- **EGRID geometry.** `Grid` does not keep `COORD` and `ZCORN`. `rederive_corner_point_arrays` rebuilds them
  from bounding boxes and documents that sloping pillars are lost, so Norne would be written wrong without a
  sign. Have `make_corner_point_grid` keep the two input arrays as float32 in
  `grid.metadata["corner_point_geometry"]` (36 bytes a cell, 4 MB for Norne), and convert them in
  `Grid.convert`. Without them: write a Cartesian grid from its spacing, and refuse the rest with
  `GridExportError`. Voronoi and mesh grids have no EGRID. (Q4)
- **Inactive cells.** Check that `Grid.cell_statuses`, and not only `metadata["actnum"]`, is what the solver
  treats as active (MINPV removes cells too). The active order must be the same in EGRID, INIT and UNRST, or
  every map is shifted.
- **Fault connections.** BORES joins cells across a fault as faces. EGRID and INIT want them as NNC pairs with
  `TRANNNC`. Build that list once from the interior faces whose cells are not i, j, k neighbours.
- **Well totals** are in `StepReport.wells`, not in `WellState`. The restart writer takes both.
- **`start_date`** can be `None`. The files need a date: use 1 January 1983, Eclipse's default [memory], and
  log it.
- **Well names over 8 characters.** `CHAR` cuts them, and two wells can become one. Write `WGNAMES` as `C0nn`
  if any is longer (UNCONFIRMED that every reader takes it), and in `ZWEL` use its 24 characters.

## 9. Verification

Tests in `tests/outputs/`, with a marker `outputs` and `make test-outputs`.

- **Fixtures.** Write a 5x4x3 deck with two wells, one inactive cell and one rate change, run it with `flow`,
  once per unit system, and commit the results (a few tens of KB). They must be our own deck: do not commit
  `data/test`. A `README` beside them gives the command and the version. Also 5 or 6 files built by hand from
  hex, for the record layer, so it is not tested against itself.
- **Round trips.** Exact for `INTE`, `REAL`, `DOUB`, `LOGI`, strings, including -0.0, NaN, infinities and
  denormals, compared by bits. Counts 0, 1, 999, 1000, 1001, 2000, 104, 105, 106, 210, in both byte orders for
  reading.
- **Byte identity.** Read a Flow file and write its records again: the bytes must be the same. This is the
  strongest single test, and it covers the whole record layer.
- **Slices.** `view[a:b]` equals `view.read()[a:b]` for all pairs around the block edges.
- **Cut-off files.** Cut a small file at every byte. It must open or raise `OutputFormatError`, serve only
  whole groups, and append correctly afterwards. This takes under a second.
- **Killed writer.** A subprocess writes and is killed at random points. The file must open, and the resumed
  file must equal an uninterrupted one.
- **Hostile headers.** Negative counts, 2^31 - 1 elements in a 100 byte file, wrong tail markers, `C000`,
  `X231` chains, a million empty records, a FIFO, a link. With `tracemalloc`: peak under 1 MB. Add a seeded
  random byte-flip test. `hypothesis` is not a dependency, so use parametrized seeds.
- **Units.** For each `FileQuantity` and unit system, a number checked by hand. PORV of an SPE3 cell is
  59,754.58 rb and its TRANX 4.39575: both can be worked out from the deck.
- **Against Flow by hand, once per stage.** `arraylist` and `summary` open our files. `convertECL` to
  formatted and back gives our bytes. `compareECL -t EGRID` and `-t INIT` agree on SPE3 within float32.
  Results differ as the simulators do, so UNRST and UNSMRY are compared for structure. Then ResInsight, by the
  owner: grid, properties, wells and plots. No test can replace that look.
- **Optional reader.** `resfo` in the dev extra, behind `pytest.importorskip`: it reads what we write and
  gives the same arrays.
- **The run is not disturbed.** The results of a run with `outputs=` are bit for bit those without.

Performance, in `scripts/benchmarks/outputs.py` and not in the tests, since times vary:

- Record write at least 500 MB/s from float64 to a local disk's page cache, read at least 800 MB/s (prototype:
  1,600 and 2,300 on the owner's machine).
- Writing a 400 MB array, and reading it into a given `out`, needs under 8 MB beyond it. This one is also a
  test, at 40 MB, with `tracemalloc`.
- Index of a 10,000 record file under 100 ms. One array of the last of 500 steps: two reads after the index,
  counted by a wrapper around the file, so the test proves random access without a clock.
- All output on Norne under 1% of the run's time. Above it, reconsider the writer thread.

## 10. Stages

A session is one Sonnet agent with one context. The estimates are guesses from the size of the modules, not
measurements. Each stage ends with `make check`, `make test-outputs`, the packages it touched, a map file
`.agents/codemap/outputs.md`, and a review by the planner of the points named.

**Stage 1: records.** `outputs/records/`, `OutputFormatError`, `open_regular_file`, the no-follow opener.
Binary and formatted codec, index, reader, writer, recovery. 2 sessions.
Exit: byte identity on the fixtures, cut-off, hostile, memory and slice tests. Useful alone, as a reader of
any such file. Review: 4.5 to 4.7.

**Stage 2: summary.** `naming.py`, `units.py`, `summary.py`, `SummaryReport.from_columns`, reading all three
kinds, writing SMSPEC and UNSMRY from a finished `SummaryReport`, ESMRY export. 2 sessions.
Exit: `report` to files to `report` equal within float32. `summary` prints our file. Flow's SPE3 files read
into a report with its 25 vectors and 179 steps. Shippable as `SummaryReport.to_eclipse(...)` before any run
hook. Review: units, and the rate at a report time (5.1).

**Stage 3: the run hook and restart files.** `outputs/run.py`, `outputs=` in `run_case` and its callers, live
UNSMRY, `restart.py` with headers, solution, `IWEL/XWEL/ZWEL/ICON`, cadence, truncation on resume, lock,
`RunSummary.output_errors`. 3 sessions: hook with summary, restart writer, reader and resume.
Exit: a killed and resumed run gives the same files as a whole one. States unchanged bit for bit. Off costs
nothing. Review: the edit of the run loop.

**Stage 4: EGRID and INIT.** The changes of section 8, `grid.py`, `initial.py`. 2 sessions.
Exit: `compareECL` agrees with Flow on SPE3 and on a corner-point deck. The owner sees a case with faults and
wells right in ResInsight. Review: cell order, NNC list, TRAN directions. Stage 3 is only fully useful after
this one, so do not stop between them if it can be avoided.

**Stage 5: text reports.** `attach_sinks`, `reports/`. 2 sessions. It needs only the hook of stage 3.
Exit: two runs in one process keep apart. The user's console level is unchanged during and after. A full disk
does not stop a run. Review: the level handling, and one read of the formats by the owner.

**Stage 6: ensemble, deck defaults, documentation.** `EnsembleOutput.case_files`, `OutputPlan.from_deck`, the
added deck keywords, `keyword_map.py`, README section by its guide. 1 to 2 sessions.

Later, each by itself: RFT (with `WRFTPLT`, 1 to 2 sessions), RSM, separate summary files, group arrays, extra
vectors every time step for solver diagnostics.

If tokens run out: stages 1 and 2 are the best value for the least, about 4 sessions.

## 11. Risks

- R-1 Wrong units that look plausible. One table in `units.py`, hand-checked numbers, comparison with Flow's
  labels.
- R-2 Wrong cell order or active mask, which shows only as a shifted map. The inactive cell in the fixture,
  and the look in ResInsight.
- R-3 A viewer needs header items that BORES leaves 0. OPM's own files are the pattern: start with the items
  in 3.5, add what ResInsight or resdata fails on.
- R-4 Header facts taken from OPM are its reading of the format, not Eclipse's manual, which could not be read
  for this plan. Files are aimed at tools that read OPM's.
- R-5 The run loop grows. Four calls, no logic in the loop.
- R-6 Log level changes leak. The nested count, and a test that breaks inside the block.
- R-7 Windows: a reader that holds a file blocks truncation on resume. Retry with `retry_while_open`, then an
  error that says who may hold it.

## 12. Questions for the owner

- Q1 Licence. BORES is Apache 2.0 since commit 87b1768e, which allows our own implementation and no code from
  opm-common or resdata (GPL-3). resfo is LGPL-3 or later, not MIT. Recommend: own code, resfo only as an
  optional test dependency. The code map still says AGPL-3 and should be corrected.
- Q2 Summary at every time step, as other simulators do, or at report times, as BORES does now? Recommend
  every step when `outputs` is given and the deck has no `RPTONLY`, as a setting of the plan. It changes how
  long `SummaryReport` gets, about 16 bytes per value.
- Q3 A deck without `UNIFOUT` asks for hundreds of separate files. Recommend unified always for the summary,
  and the deck's choice for restart.
- Q4 Keep `COORD` and `ZCORN` on the grid (36 bytes a cell), or read the deck again when writing? Recommend
  keeping them: grids without a deck work too.
- Q5 Existing files: refuse or overwrite? Recommend refusing unless `overwrite=True`, since the files may be
  another simulator's results under the same name, as in your `data/test`.
- Q6 A failed write: go on or stop? Recommend going on, with `RunSummary.output_errors`.
- Q7 `INTEHEAD` item 94 names the simulator. Recommend 100, as OPM does, because readers branch on it, with
  item 102 set so that nobody restarts from our file.
- Q8 Should `outputs=` in the first version be off by default, even for a deck that asks for files? Recommend
  yes: a library call should not write into a directory nobody named.

## 13. Sources

- resfo, "The File Format", <https://resfo.readthedocs.io/en/latest/the_file_format.html>. Confirmed the record
  layout, big-endian, the types (its list leaves out `DOUB`, which its format list has), 1000 and 105, `X231`,
  the Fortran formats of the text files.
- opm-common, master, read for facts: <https://github.com/OPM/opm-common>. `EclIOdata.hpp`, `EclUtil.cpp` and
  `EclOutput.cpp` (blocks, logical values, text widths), `OutputStream.cpp` (extensions, SMSPEC, truncating a
  restart file), `ExtSmryOutput.cpp` and `ESmry.cpp` (ESMRY, reading UNSMRY), `Summary.cpp` (`SEQHDR`),
  `ERst.cpp`, `RestartIO.cpp`, `InteHEAD.cpp`, `DoubHEAD.cpp`, `VectorItems/*.hpp` (headers and wells),
  `EclipseGrid.cpp` (EGRID), `WriteInit.cpp`, `WriteRFT.cpp`, `RSTConfig.cpp` (`RPTRST`), `UnitSystem.cpp`
  (labels).
- Files written by OPM Flow 2026.04 on the owner's machine, `data/test/SPE3CASE1.*`, decoded with a throwaway
  script. Confirmed record order, sizes, values and labels where marked [file].
- PyPI metadata, for licences: resfo 5.0.4 LGPL-3.0-or-later, resfo-utilities LGPL-3.0-or-later, resdata 7.0.2
  GPL-3.0-only, pyscal LGPL-3.0-or-later (makes saturation tables, not relevant here), opm 2026.10
  GPL-3.0-or-later.
- ResInsight discussion, <https://github.com/OPM/ResInsight/discussions/11223>, seen only as a search extract:
  ESMRY exists to load single vectors fast.
- The Eclipse "File Formats Reference Manual" is SLB's. Only a Scribd page without its text was found, so
  nothing here comes from it.
- The throughput figures come from one run of a prototype on this machine, files in the page cache.
