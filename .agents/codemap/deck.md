# deck — Eclipse/GRDECL deck parsing (`src/bores/deck/`, ~9k lines incl. keywords)

Docs: `docs/deck-keyword-map.md` is **generated** by `scripts/keyword_map.py` (keyword → defining file → modules that read it → unread fields). Regenerate, don't hand-edit.

## Safety

`core.py`: `MAXIMUM_DECK_BYTES` (4 GiB), `MAXIMUM_INCLUDE_COUNT` (10 000), `MAXIMUM_GRID_CELLS` (100 000 000; `DeckFile(maximum_grid_cells=)` raises it, an extent below 1 is refused), `MAXIMUM_RECORD_TOKENS`, `MAXIMUM_DECK_RECORDS`, `MAXIMUM_INCLUDE_NAME_LENGTH`; a NUL character is refused; numbers must be finite (`parse_floats`, `parse_numeric_runs`, `Field.parse`, `allow_infinite`, TSTEP); `INCLUDE` is read only at the start of a line and a drive or UNC name is refused under a root; `IncludeBudget` counts bytes and includes over one deck; `resolve_includes(..., include_root=, budget=)` refuses (`DeckParseError`) an include outside `include_root` before it checks the file exists, naming the directive and not the contents; `read_deck_file` opens a regular file only (`O_NONBLOCK`, `fstat`) and caps its size (through `bores.filesystem.files.read_regular_file`). In `keywords/base.py`, a `COPY` chain is bounded (`MAXIMUM_COPY_DEPTH`, `MAXIMUM_COPY_BYTES`, and the off-by-default `core.MAXIMUM_COPY_OPERATIONS` / `Deck(maximum_copy_operations=)`), and its sources are resolved through one shared `CopyWork` (timelines built once, a source read again starts from its earlier array), so the work is linear in the chain, `expand_well_patterns` by `MAXIMUM_EXPANDED_RECORDS`, and an integer `ArrayKeyword` takes only whole numbers in range (`minimum_value=0` for region numbers and ACTNUM). `DeckFile(include_root=) /`from_file` keep it as an absolute path; `DeckMember.include_root` and `maximum_grid_cells`, and the identity digest, carry them.

## Pipeline

`DeckFile(path|text, keywords=DEFAULT_KEYWORDS, strict=False, encoding=…)` (`file.py`, 1134L; also `from_file/from_text/from_bytes`; `DeckFile.path` is the absolute path it was read from, `None` for raw text or bytes, and `DeckFile.encoding` the encoding, so another process can read the same deck again)
→ `Deck` (`core.py`): one linear scan of comment-stripped, `INCLUDE`-resolved text (an include path with backslashes is tried with `/` when the literal name is not a file) into `Record`s (keyword name + raw body, with locations for error messages); tokenizer `tokenize`, repeat tokens `3*0.1` via `parse_repeat_token`, `NumericRun`/`parse_numeric_runs`.
→ lazy `DeckFile.get(keyword|"NAME")` parses via the matching `Keyword` object (cached), after resolving **operators** (`operators.py`: `BOX/ENDBOX/EQUALS/ADD/MULTIPLY/COPY/MAXVALUE/MINVALUE` applied to array keywords, `Operation`).
API: `has/has_many/has_any/has_after/missing`, `get/get_shared/get_many`, `keywords`, `add_keywords`, `register_tracer_keywords`, `report_times()` (report times from schedule), `.unit_system` (FIELD/METRIC/LAB from RUNSPEC), `.dimensions` (`GridDimensions` from SPECGRID/DIMENS).
`DeckParseError(ValidationError)`; `strict=True` raises on malformed/ambiguous input instead of warning. `dimensions.py` warns when a deck exceeds its own declared DIMENS-style sizes (`DeckDimensionWarning`); `precheck.py` verifies a loader's required keywords up front (`find_keywords` style; tests/deck/test_precheck.py); `phases.py` `DeckPhases(Phases)` + `read_deck_phases/declares_phases` (OIL/GAS/WATER/DISGAS/DISGASW/VAPOIL/VAPWAT/GASWAT/CO2STORE; VAPWAT is kept for CO2STORE, a gas-water deck and a deck with oil (its `PVTGW` is read beside `PVTG`, see `blackoil/pvt.md`)).

## keywords/ (definitions only; typed `Keyword` subclasses instantiated as module constants)

`base.py` (1528L) keyword kinds: `Field` (positional typed field with defaults), `Keyword`(ABC), `RecordKeyword` (one record), `RepeatedRecordKeyword` (many `/`-terminated records), `ArrayKeyword` (per-cell flat array, honors `n*value`), `FlagKeyword`, `OptionListKeyword` (SATOPTS/EQLOPTS), `DateKeyword`/`DatesKeyword`, `TableKeyword` (per-region tables), `ScheduledRecordKeyword` (stamps `schedule_time` from preceding DATES/TSTEP), `HeaderedScheduledRecordKeyword` (WELSEGS/COMPSEGS), `SettingsKeyword`, `MultiRecordScheduledKeyword`. `parsers.py` value parsers.
Per-section files:

- `sections.py`: RUNSPEC GRID EDIT PROPS REGIONS SOLUTION SUMMARY SCHEDULE
- `runspec.py`: phases, unit systems, TITLE, START, TABDIMS, WELLDIMS, EQLDIMS, REGDIMS, ENDSCALE, SATOPTS, EQLOPTS, VFPIDIMS/VFPPDIMS, FAULTDIM, PIMTDIMS, NSTACK, MESSAGES, formatting flags…
- `grid.py`: SPECGRID DIMENS COORD ZCORN MAPAXES GRIDUNIT MAPUNITS GDORIENT MINPV JFUNC PINCH(OUT) TOPS DX/DY/DZ(+V) ACTNUM MULT{X,Y,Z}(±) PORO PERMX/Y/Z NTG PORV FAULTS MULTFLT NNC MULTREGT AQUNUM AQUCON (numerical aquifers; AQUCON is not the SOLUTION-section AQUANCON)
- `props.py`: DENSITY GRAVITY EHYSTR PVTW PVDO PVTO PVCDO PVCO PVDG PVTG PVTGW SALINITY STCOND ROCK ROCKOPTS ROCKTAB SWOF SGOF SWFN SGFN SGWFN SOF2 SOF3 AQUTAB SCALECRS TRACER + endpoint scaling arrays (SWL SWCR SWU SGL SGCR SGU SOWCR SOGCR …) + imbibition `I*` arrays
- `regions.py`: SATNUM PVTNUM EQLNUM FIPNUM MULTNUM FLUXNUM OPERNUM ROCKNUM IMBNUM
- `solution.py`: SWAT SOIL SGAS PRESSURE RS RSW RV RVW EQUIL RTEMP TEMPVD RSVD RVVD RVW RVWVD PBVD PDVD AQUCT AQUFETP AQUANCON AQUFLUX RESTART
- `schedule.py` (1814L): DATES TSTEP WELSPECS COMPDAT WELSEGS COMPSEGS WCONPROD WCONINJE WELOPEN WELTARG DRSDT DRVDT WPIMULT GRUPTREE GCONPROD GCONINJE WECON GECON WTEST WGRUPCON WELPI WPAVE WCONHIST WCONINJH WDFAC WLIFT VFPPROD VFPINJ TUNING (+ZIPPY2)
- `summary.py`: field/well/region/block mnemonics (FOPR…, WBHP, BPR, ROIP, …), report requests RPTRST/RPTSCHED/RPTPROPS/RPTSOL, NEWTON, TIMESTEP, MLINEARS, RUNSUM

## Who reads what

Grid → `grids/io/grdecl.py`; rock/regions → `reservoir/rock/model.py`, `reservoir/regions.py`; PVT → `blackoil/pvt/regions.py`; sat funcs → `blackoil/satfunc/{regions,tables…}`; EQUIL/state → `reservoir/equilibrium.py`, `initialization.py`; wells/schedule → `wells/deck.py`; run options → `simulation/runspec/deck.py`; TUNING → `timestep/deck.py`; aquifers → `reservoir/boundary/deck.py`; SUMMARY → each package's `deck.py` (`load_summary_quantities`).
Unsupported-but-recognised keywords are listed in `docs/deck-keyword-map.md` ("feature not built" notes). Test data decks in `data/` (Norne, SPE1, SPE10b, assorted GRDECL).
Tests: `tests/deck/` (19 files; includes Norne keyword coverage, OPM alignment, strictness, table defaults).
- `file.py` `DEFAULT_KEYWORDS` is the union of one frozenset per section (`SECTION_KEYWORDS`, `RUNSPEC_KEYWORDS`, `GRID_KEYWORDS`, `REGIONS_KEYWORDS`, `PROPS_KEYWORDS`, `SOLUTION_KEYWORDS`, `SCHEDULE_KEYWORDS`, `SUMMARY_KEYWORDS`).
