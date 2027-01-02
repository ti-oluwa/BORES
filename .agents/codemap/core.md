# core — top-level foundation modules (`src/bores/*.py`)

`bores/__init__.py` offers the names a case is built and run with (`from bores import *` works): a few are imported with the package, most on first use. The other public packages (`blackoil`, `deck`, `logs`, `outputs`, `reservoir`, `schedule`, `serde`, `simulation`, `timestep`, `wells`) offer theirs the same way.

`exports.py` is the mechanism: each name is declared once, as `from x import y as y` in an `__init__.py` (under `if typing.TYPE_CHECKING:` for one imported on first use), and `export_lazily(__name__, private=())` in the `else:` branch makes `__getattr__`, `__dir__` and `__all__` from those lines. `__all__` is not written by hand. `tests/test_exports.py` checks every listed name resolves and that `import bores` loads no optional heavy module.
Import from submodules: `from bores.deck import DeckFile`, `from bores.simulation.case import SimulationCase`.

## files/ (`operations.py`, `locks.py` and `mounts.py`, shared by serde and simulation, which may not import each other)

- `files/safety.py`: `check_name(name, what=)` (`ValidationError`: empty, `.`/`..`, a separator, control characters, `[` `]`, over 255 bytes), `join_below(root, *names)` (lstat each part, `UnsafePathError` on a symlink or reparse point; the root may be a link), `open_new_binary_file` / `open_new_text_file` (`O_EXCL|O_NOFOLLOW`). `open_binary_file_for_update` (`O_RDWR|O_CREAT|O_NOFOLLOW`, for appending to a result file). `errors.py`: `UnsafePathError` and `UnsafeDataError`, both `StorageError`, neither a `ValueError` nor an `OSError`; `OutputFormatError(StorageError)` is a damaged result file or one that is not of the format it is read as. `files/operations.py:open_regular_file(path)` opens a regular file read-only (refuses a pipe or device) and gives `(descriptor, size)`; `read_regular_file` is built on it.
- `files/operations.py`: `atomic_write` and `keep_mode` (moved from `serde/stores/base.py`) and other helpers (`retry_while_open`, `read_file_bytes` (retries a refused read on Windows), `exists_now` / `refresh_directory` (open the parent directory so an NFS client that remembers a missing name asks again; nothing on Windows), `sync_directory`, `sync_file`).
- `files/names.py`: `is_reserved_name` (Windows device names, moved from `results/files.py`), `are_long_paths_enabled` (ctypes `RtlAreLongPathsEnabled`), `get_path_length_problem(path, extra=)` (sentence with length, limit 259 and advice, `None` off Windows); used by `validate_path` (stores) and `ResultsDirectory._check_path_length`. `to_path(path)` is the one cast of a caller's `PathOrStr` (a `str` or any path-like, `bytes` names included) to `Path`, done at each public entry point; everything behind holds a `Path`. `types.TextOrPath` is `str | bytes | os.PathLike`: a `str` or `bytes` may be deck or mesh text.
- `files/mounts.py`: `list_mounts()` (psutil, `[]` if it fails), `find_mount(path)` (longest mount point, last wins a tie), `get_local_locks_reason(path)` / `has_local_locks_only(path)`, `is_on_smb(path)`: NFS with `nolock`/`local_lock=flock|all` (macOS `nolocks`/`locallocks`), SMB with `nobrl`, sshfs; unknown mounts and Windows report nothing; the answer is kept for each directory.
- `files/locks.py`: `FileLock(path=, wait=, platform=, refuse_local_locks=False)`: OS lock (`fcntl.flock` / `msvcrt.locking`) on a file that is left in place; `acquire(wait=)` (0 tries once) raises `FileLockError` (a `TimeoutError` too, `.holder` = pid) , `release()` idempotent, `open_lock_file(path)` (refuses a link, a directory, a file with `st_nlink != 1` or over 1024 bytes with `UnsafePathError`; the holder text is read at most 1024 bytes, a pid of up to 10 digits and a host of `[A-Za-z0-9._-]`), `holder`, `is_held`, context manager; writes `<pid>@<host>` after byte 0 and reads it unbuffered from that offset (`holder`, `holder_host`); only `ENOSYS`/`EOPNOTSUPP`/`ENOTSUP`/`EINVAL` mean "no locks here" (warning), `ENOLCK` and a mount of `mounts.py` warn once for each directory or raise `LocalLocksError` when `refuse_local_locks=True` (the results directory); any other `OSError` is raised. Used by the stores' writer claim (`serde/stores/base.py`) and the ensemble (results directory, member locks). Not used by `executors/cache_lock.py`, which has its own blocking, re-entrant lock.

## constants.py (1824L)

- `Constant(value, description, unit, aliases)`, `ConstantFactory(factory, …)` (lazy, evaluated on access – used for dtype-aware values),
  `Constants` (dict-backed, attribute access, aliases), `ConstantsContext` (temporary override, context-var based),
  `CONSTANTS = c = __ConstantsProxy()`, `get_constants/get_constant/set_constants`.
- `DEFAULT_CONSTANTS` (line ~176 on) groups: standard conditions (pressure/temperature, hydrostatic gradient factors per unit system),
  thermal expansion/compressibility of water/oil, molecular weights, **unit conversion factors** (PSI_TO_PASCAL, STB_TO_CUBIC_METER, …),
  gas constants, time constants, Darcy-unit factors (`MILLIDARCIES_PER_CENTIPOISE_TO_*`), gravity factors per system (`GRAVITATIONAL_FACTOR_*`,
  `HYDROSTATIC_AREA_FACTOR_*`, `RATE_TIME_FACTOR_*`, `VISCOSITY_SCALE_*`, `RADIAL_FLOW_CONSTANT_*`), validity ranges
  (`MINIMUM/MAXIMUM_VALID_PRESSURE/TEMPERATURE`), numerics (`SATURATION_EPSILON`, `MINIMUM_MOBILE_PORE_SPACE`, `FINITE_DIFFERENCE_EPSILON`,
  `MINIMUM_TRANSMISSIBILITY_FACTOR`), pseudo-pressure params, wellbore tunables (`WELLBORE_*_REYNOLDS_LIMIT`, `TUBING_SEGMENT_COUNT`,
  `COLEBROOK_*`, `GRIFFITH_*`, `CONTROL_MAXIMUM_WELL_ITERATIONS`, `CONTROL_WELL_CONVERGENCE_TOLERANCE`), CO2/Z-factor/Henry/initialization tunables
  (`CAPILLARY_INVERSION_SATURATION_SAMPLES`, …).
- Plan: retire the overlapping *unit conversion* part into `units.py`.
- Tests: `tests/test_constant_defaults.py`.

## types.py (1065L)

- Enums: `UnitSystem{FIELD,METRIC,LAB,SI}` (case-insensitive `_missing_`), `Orientation{X,Y,Z}`, `FluidPhase{WATER,GAS,DISSOLVED_GAS,OIL,LIQUID_OIL,VAPOURIZED_OIL}`,
  `Side` (six bbox flanks), `Wettability`, `RelPermHysteresisModel`, `WellFluidType`(exported).
- `Phases` (attrs frozen): flags `oil,water,gas,dissolved_gas_in_oil,vaporized_oil,dissolved_gas_in_water,vaporized_water,co2_storage` (the exchanges default to `False`, the phases are required); helpers
  `phases, phase_count, is_three_phase, is_gas_water, is_single_phase, reference_phase`. (`deck/phases.py: DeckPhases(Phases)` reads them from RUNSPEC.)
- Numeric aliases (`Number, Integer, Float, Boolean, NumberArray, IntArray, FloatArray, BooleanArray, CellArray, OneDimension/TwoDimensions/ThreeDimensions/AnyDimension, NDimension TypeVar`),
  `InterpolationMethod = "linear"|"cubic"`, `Spacing = "cosine"|"linear"`, `GridIntersectionMethod = "aabb"|"exact"`.
- Protocols/TypedDicts: `MixingRuleFunc`, `MixingRuleDFunc`, `MixingRulePartialDerivatives`, `PhaseValues(oil,water,gas)`,
  `RelativePermeabilities(+Derivatives)`, `CapillaryPressures(+Derivatives)`, `UnitConversionFactors` (pressure, length, area, volume, time, mass, temperature(+offset), density, viscosity, permeability, compressibility, liquid/gas surface volume, FVFs, GOR/OGR, surface/reservoir rates), `SupportsUnitSystem`.

## units.py (708L)

`UnitSystemContext` (temporary process-local override), `get_unit_system()/set_unit_system()` (+ proxy; also top-level `bores` exports), `build_unit_conversion_table(constants=None)`,
`resolve_unit_conversion_table(table)`, `get_conversion_factors(from, to, table=)` -> `UnitConversionFactors`. `UnitConversionTable` is the per-pair table
type everything's `.convert(target, table=)` takes. Reservoir/BlackOilModel constructors build one table and share it. Also `get_hydrostatic_gradient_factor`, `get_darcy_flow_constant` (unit-system constants) and `get_current_date`/`get_current_time` (elapsed time <-> calendar date, `TIME_UNIT_PER_UNIT_SYSTEM`).

## errors.py (272L)  — all derive `BORESError`

`ValidationError(ValueError)`, `NotSupportedError`, `PreconditionerError`, `SolverError` -> `WellConvergenceError`, `ComputationError`,
`SimulationError` -> `SimulationCaseError` (`summary`: the `RunSummary` of a run that failed) -> `CaseLoadError` / `CaseValidationError(+ValidationError)` / `MemoryLimitError` (`step`, `time`; a run over its memory limit); `TimingError`, `StopSimulation` (plain Exception, graceful stop), `StreamError`;
`SerializableError` -> `SerializationError/DeserializationError`; `StorageError`; grid tree: `GridError` -> `InvalidGridError`(+ValidationError) ->
`InvalidPointArrayError, InvalidCellConnectivityError, InvalidFaceConnectivityError, InvalidGeometryError -> InvalidVolumeError/InvalidFaceAreaError/InvalidNormalVectorError`;
`CellNotFoundError, FaceNotFoundError, PointNotFoundError`; `GridIOError -> GridImportError/GridExportError/UnsupportedGridFormatError`;
`CompilationError -> ModelCompilationError`; `ScheduleError -> EventError/ActionError/SummaryError`. `DeckParseError(ValidationError)` lives in `deck/core.py`.

## validation.py (227L)

`Severity`, `ValidationIssue(severity, source, message)`, `ValidationReport` (`errors/warnings/passed`, `add/info/warn/error/require`, `scope(label)` ctx manager,
`conclude(error_type=ValidationError)`), decorator **`@validator`** (turns `def validate(self, report)` into a method that creates a report when none passed and raises on errors).
Pattern: `thing.validate(report=report)` composes into parents (see `BlackOilModel.validate`, `Reservoir.validate`).

## precision.py (84L)

`precision.py`: `Precision.SINGLE`/`DOUBLE` (made from the name or a NumPy dtype, `None` refused), `output_precision(...)` (context manager), `get_output_precision`, `set_output_precision`. They set only the default of `SimulationCase.output_precision`, read once when a case is made. `get_compute_dtype()`/`COMPUTE_DTYPE` is always float64, `COMPUTE_EPSILON` its machine epsilon: everything solved uses it.

## updates.py

`arrays.py` (also `bores.array`, `bores.cells`, `bores.layers`, `bores.regions`): flat checked arrays for setup from lists, numbers or arrays; not for hot paths. `True`/`False` give a boolean array, numbers `float64`, `dtype=` anything else (typed `Array1D` in `types.py`, with `ScalarT`). `make_pvt`'s columns go through `array`.

`bores.update(obj, **changes)` (singledispatch) returns a changed copy of a frozen attrs object, `Reservoir`, `BlackOilModel`, dict or named tuple (`CompiledBlackOilModel`); `x.update(...)` is the same as a method (typed explicit keywords on `SimulationCase` and `RunSpec`, `**changes` elsewhere: options classes, `Timer`, `Rock`, `Regions`, `WellSystem`, `Schedule`, `ReservoirState`, `BlackOilModelState`). A value is a new value, or a plain function/lambda/method/partial of the current one (a callable object, or a field typed `Callable`, is the value). Rules: only `init=True` public fields, unknown names raise with a did-you-mean, `unit_system` refused (use `convert`), unchanged -> returns the same object, validators re-run, errors are `ValidationError` naming the path. `SimulationCase.update` takes `load_messages` and `restart` too, and gives the copy a fresh timer and an empty summary (a run mutates both) and warns if `model` changes without `source_model`. `Reservoir.update`/`BlackOilModel.update` build via `object.__new__` (no fault re-application, no conversion; transmissibility cache dropped). `UNSET`/`Unset`/`Change`/`collect_changes`/`resolve_changes` are for writing a typed `update`; `tests/test_updates.py` has a drift test for the typed signatures. `WellControls.update` (mutating) was renamed `modify`.

## utils.py

Generic array helpers only: `array()` (dtype-enforcing np.array), numba helpers (`clip`, `clip_scalar`, overloaded `min_/max_/atleast_1d`), `scale/scale_non_empty/scale_and_offset` (dtype-preserving multiplies used by `convert`), `is_array`, `is_scalar_like`, `none_if_nan`, `render_table` (a `rich` table as text, within `width`, default `TABLE_WIDTH`) for the `table=True` of the `describe*` methods.
Moved out: `get_hydrostatic_gradient_factor`, `get_darcy_flow_constant`, `get_current_date/get_current_time`, `TIME_UNIT_PER_UNIT_SYSTEM` -> `units.py`; `safe_json_dumps/loads`, `close_iterator` -> `serde/utils.py`; `RegionSelector`, `iterate_regions` -> `reservoir/regions.py`; `any_positive` -> `reservoir/mass.py`.

## datastructures.py (340L)

`GridDimensions(nx,ny,nz)` NamedTuple (flat_index/ijk_index with Fortran i-fastest convention), `MapAxes` (GRDECL MAPAXES with rotation_matrix),
`GridOrientation` (GDORIENT: `IndexDirection`, `DepthDirection`, `Handedness`), `ContextFlag[T]` (context-local flag).

## elementwise.py

Numerical building block shared by the compiled parts of BORES. Tests: `tests/test_elementwise.py`, `make test-elementwise`.

- `elementwise.py`: the `@elementwise` decorator and `Elementwise(DUFunc)`. Write a scalar numba function once and call it on numbers (dispatch through the DUFunc, returns `np.float64`) or on arrays of any shape (dtype promotion, optional `target="parallel"`). Checks (`positive`, `non_negative`, `bounds`, `validators`) are planned once when the function is defined (`ArgumentCheck`, `Limit`, `build_argument_checks`), reject NaN in a checked argument, and are skipped by `unchecked()` or `validate=False`. The parallel and float32 loops compile lazily under a lock and fall back with one warning. Also `resolve_result_dtype`. Used by `correlations/` only; imported as `from bores.elementwise import elementwise`.

## dataframes.py (309L)

Shared plumbing for `as_dataframe` on result models: `Column(name, values, kind, missing_is_null, categorical)`, `build_dataframe(columns, backend="pandas"|"polars"|None)`. If `backend=None`, `BORES_DATAFRAME_BACKEND` selects `"pandas"` or `"polars"` and defaults to pandas. An explicit backend wins.
`select_cells`, `get_grid_columns`, `resolve_times`, `get_label_column`. Used by `ReservoirState`, `WellStates`, `BlackOilModelState`, `SummaryReport`. (pandas/polars are optional extras.) `Column.values` may be used by the frame as it is (polars does not copy a NumPy array), so callers pass arrays nothing else holds. An empty text column is object/String, a bool column with `None` is pandas `boolean`. Tests: `tests/test_dataframes.py`.

## `logs/` - logging

Stdlib `logging` under the `bores` logger; importing bores installs no handler, reads no env and registers nothing (a `NullHandler` keeps it silent). Modules: `context` (constants, fields, `bind`, `log_event`, `ContextFilter`), `events` (`LogEvent`, formatters), `sinks`, `routing` (matchers, `SinkHandler`), `background` (queue writer), `configure`, `attach` (`attach_sinks`: sinks for a block or a run, beside the application's own logging, level lowered and the old handlers held), `utils` (`warn_once`, `timed`; `warn_once` keys live in a context var, a run enters its own set per step via `new/enter/leave_warn_once_scope`, `reset_warn_once` clears the current context's); `__init__` re-exports. `configure_logging(sinks=, level=, format="text"|"json", background=, from_environment=)` installs one `SinkHandler`; `sinks` is a sink, a list, or `{match: sink(s)}` where a match is a logger-name glob, a field glob `"well=INJ-*"`, `"level>=WARNING"`, or a function of the record. A sink receives a `LogEvent` (record, fields, event, `line(format)`); `LineSink` is the base for text sinks (`FileSink` lazy with size rotation, `MemorySink`, `CallbackSink`, `StderrSink`/`StdoutSink`). Structured data is fields only: `bind(logger, well=..)`, `log_context(step=..)`, `log_event(logger, level, "event_name", msg, *args, **fields)`; the run loop sets `step` and `time_days`. JSON is schema 1 (`schema, ts, level, logger, event, msg, fields, process, thread, exc`); events are tabled in the `bores.logs` docstring. `background=True` writes off a bounded queue, freezing each message, dropping when full and reporting the count at shutdown. `ContextFilter`/`JsonFormatter` attach to an application's own handlers. Optional `logs/integrations/loguru.py` (`LoguruSink`, `sinks="loguru"`, `pip install 'bores[loguru]'`, imported lazily). The default text line is `time  LEVEL  channel  message  field=value ...`; a `StreamSink` on a terminal uses the `"color"` formatter (`TextFormatter(color=True)`) unless `NO_COLOR` is set (`FORCE_COLOR` forces it, `supports_color` in `sinks.py`); files stay plain. Rule: log per step/well/solve, never per cell or in a kernel; `%`-args, not f-strings. Tests `tests/logs/`.
