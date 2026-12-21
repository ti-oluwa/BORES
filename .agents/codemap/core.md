# core — top-level foundation modules (`src/bores/*.py`)

`bores/__init__.py` is **almost empty** (docstring only; every old re-export is commented out, `__version__` not set).
Import from submodules: `from bores.deck import DeckFile`, `from bores.simulation.case import SimulationCase`.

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
  `COLEBROOK_*`, `GRIFFITH_*`, `CONTROL_MAX_FIXED_POINT_ITERATIONS`, `CONTROL_RATE_CONVERGENCE_TOLERANCE`), CO2/Z-factor/Henry/initialization tunables
  (`CAPILLARY_INVERSION_SATURATION_SAMPLES`, …).
- Plan: retire the overlapping *unit conversion* part into `units.py`.
- Tests: `tests/test_constant_defaults.py`.

## types.py (1065L)
- Enums: `UnitSystem{FIELD,METRIC,LAB,SI}` (case-insensitive `_missing_`), `Orientation{X,Y,Z}`, `FluidPhase{WATER,GAS,DISSOLVED_GAS,OIL,LIQUID_OIL,VAPOURIZED_OIL}`,
  `Side` (six bbox flanks), `Wettability`, `RelPermHysteresisModel`, `WellFluidType`(exported).
- `Phases` (attrs frozen): flags `oil,water,gas,dissolved_gas_in_oil,vaporized_oil,dissolved_gas_in_water,vaporized_water,co2_storage`; helpers
  `phases, phase_count, is_three_phase, is_gas_water, is_single_phase, reference_phase`. (`deck/phases.py: DeckPhases(Phases)` reads them from RUNSPEC.)
- Numeric aliases (`Number, Integer, Float, Boolean, NumberArray, IntArray, FloatArray, BooleanArray, CellArray, OneDimension/TwoDimensions/ThreeDimensions/AnyDimension, NDimension TypeVar`),
  `InterpolationMethod = "linear"|"cubic"`, `Spacing = "cosine"|"linear"`, `GridIntersectionMethod = "aabb"|"exact"`.
- Protocols/TypedDicts: `SolverFunction`, `MixingRuleFunc`, `MixingRuleDFunc`, `MixingRulePartialDerivatives`, `PhaseValues(oil,water,gas)`,
  `RelativePermeabilities(+Derivatives)`, `CapillaryPressures(+Derivatives)`, `UnitConversionFactors` (pressure, length, area, volume, time, mass, temperature(+offset), density, viscosity, permeability, compressibility, liquid/gas surface volume, FVFs, GOR/OGR, surface/reservoir rates), `SupportsUnitSystem`.

## units.py (708L)
`UnitSystemContext` (temporary process-local override), `get_unit_system()/set_unit_system()` (+ proxy), `build_unit_conversion_table(constants=None)`,
`resolve_unit_conversion_table(table)`, `get_conversion_factors(from, to, table=)` -> `UnitConversionFactors`. `UnitConversionTable` is the per-pair table
type everything's `.convert(target, table=)` takes. Reservoir/BlackOilModel constructors build one table and share it.

## errors.py (272L)  — all derive `BORESError`
`ValidationError(ValueError)`, `NotSupportedError`, `PreconditionerError`, `SolverError` -> `WellConvergenceError`, `ComputationError`,
`SimulationError` -> `SimulationCaseError` -> `CaseLoadError` / `CaseValidationError(+ValidationError)`; `TimingError`, `StopSimulation` (plain Exception, graceful stop), `StreamError`;
`SerializableError` -> `SerializationError/DeserializationError`; `StorageError`; grid tree: `GridError` -> `InvalidGridError`(+ValidationError) ->
`InvalidPointArrayError, InvalidCellConnectivityError, InvalidFaceConnectivityError, InvalidGeometryError -> InvalidVolumeError/InvalidFaceAreaError/InvalidNormalVectorError`;
`CellNotFoundError, FaceNotFoundError, PointNotFoundError`; `GridIOError -> GridImportError/GridExportError/UnsupportedGridFormatError`;
`CompilationError -> ModelCompilationError`; `ScheduleError -> EventError/ActionError/SummaryError`. `DeckParseError(ValidationError)` lives in `deck/core.py`.

## validation.py (227L)
`Severity`, `ValidationIssue(severity, source, message)`, `ValidationReport` (`errors/warnings/passed`, `add/info/warn/error/require`, `scope(label)` ctx manager,
`conclude(error_type=ValidationError)`), decorator **`@validator`** (turns `def validate(self, report)` into a method that creates a report when none passed and raises on errors).
Pattern: `thing.validate(report=report)` composes into parents (see `BlackOilModel.validate`, `Reservoir.validate`).

## precision.py (84L)
`get_dtype/set_dtype/with_precision(ctx)/use_64bit_precision/use_32bit_precision/get_floating_point_info`. Global default dtype; `constants` epsilons depend on it.

## utils.py (532L)
`array()` (dtype-enforcing np.array), numba helpers (`clip`, `clip_scalar`, `apply_mask`, `get_mask`, overloaded `min_/max_/atleast_1d`, `any_positive`),
`safe_json_dumps/loads` (orjson + ndarray encoding), `scale/scale_non_empty/scale_and_offset` (dtype-preserving multiplies used by `convert`),
`get_hydrostatic_gradient_factor(unit_system)`, `get_darcy_flow_constant(unit_system)` (radial constant / 2π), `get_current_date/get_current_time` (elapsed ↔ calendar), `iterate_regions(region_index)`, `none_if_nan`, `close_iterator`.

## datastructures.py (340L)
`GridDimensions(nx,ny,nz)` NamedTuple (flat_index/ijk_index with Fortran i-fastest convention), `MapAxes` (GRDECL MAPAXES with rotation_matrix),
`GridOrientation` (GDORIENT: `IndexDirection`, `DepthDirection`, `Handedness`), `ContextFlag[T]` (context-local flag).

## dataframes.py (309L)
Shared plumbing for `as_dataframe` on result models: `Column(name, values, kind, missing_is_null, categorical)`, `build_dataframe(columns, backend="pandas"|"polars")`,
`select_cells`, `get_grid_columns`, `resolve_times`, `get_label_column`. Used by `ReservoirState`, `WellStates`, `BlackOilModelState`, `SummaryReport`. (pandas/polars are optional extras.) Tests: `tests/dataframes/`.

## `logs.py` - logging
Stdlib `logging` under the `bores` logger (a `NullHandler` keeps an unconfigured library silent). `configure_logging(sinks=, level=, format="text"|"json", background=)` installs one `SinkHandler`; `sinks` is a sink, a list, or `{match: sink(s)}` where a match is a logger-name glob, `"tag:<name>"` (channel prefixes like `wells`/`wells.resolution` are tags automatically, `tagged(logger, "well:X", well="X")` and `log_tags(...)` add more) or `"level:<NAME>"`, or a function of the record. Sinks: `StderrSink`, `StdoutSink`, `FileSink` (lazy, size rotation), `MemorySink` (ring), `CallbackSink`, or any `write/flush/close` object; a sink may set `format`. `log_context`/`set_log_fields` stamp every record with fields (the run loop sets `step` and `time`, in days). `background=True` writes off a bounded queue and drops when full. Helpers: `warn_once`, `timed` (free when the level is off). Env: `BORES_LOG`, `BORES_LOG_FILE`, `BORES_LOG_FORMAT`. Rule: log per step/well/solve, never per cell or in a kernel. Tests `tests/test_logs.py`.

