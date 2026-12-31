# outputs (`src/bores/outputs/`)

Result files of a run in the formats that reservoir simulators and their viewers exchange. Plan:
`.agents/plans/eclipse-output.md` (stages 1 and 2 built; the run hook, restart, grid and text
reports are not). The package is written from the file-format facts of the plan, not from any
other implementation (BORES is Apache-2.0), and nothing outside `bores.types`, `bores.errors`,
`bores.filesystem` and `bores.serde.limits` is imported by `outputs/records/`.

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

Support in other packages: `errors.OutputFormatError(StorageError)` (damaged file or not this format),
`filesystem/files.py:open_regular_file(path) -> (descriptor, size)` (the opening part of
`read_regular_file`), `filesystem/safety.py:open_binary_file_for_update` (`O_RDWR|O_CREAT|O_NOFOLLOW`).

Tests: `tests/outputs/` (marker `outputs`, `make test-outputs`). Round trips are exact by bits; files
other simulators wrote (`/home/tioluwa/Projects/opm-tests/spe3`) read and write back to the same
bytes where the directory exists. `test_resfo.py` cross-checks against `resfo` (LGPL, only in the `test` dependency group, `importorskip`).
