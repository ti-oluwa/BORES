"""A black-oil simulation case: a model, its initial state, and everything needed to run it."""

import logging
import time as clock
import typing
import warnings

import attrs
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.blackoil.compile import CompiledBlackOilModel, compile_model
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.model import BlackOilModel
from bores.blackoil.pvt.regions import OIL_PVT_KEYWORDS, PVT, pvt_requirements
from bores.blackoil.satfunc.regions import SATFUNC_KEYWORDS, SatFunc
from bores.blackoil.satfunc.relperm.tables import MinimumRelPerm
from bores.constants import c
from bores.deck.dimensions import warn_deck_dimensions
from bores.deck.file import DeckFile
from bores.deck.keywords.runspec import START
from bores.deck.phases import declares_phases, read_deck_phases
from bores.deck.precheck import find_missing
from bores.errors import CaseLoadError, CaseValidationError, ValidationError
from bores.grids.base import CellStatus, Grid
from bores.grids.factories.corner_point import InvertedCellPolicy
from bores.grids.io.grdecl import grid_geometry_requirements
from bores.initialization import (
    compute_water_phase_pressure,
    initial_state_needs_equilibration,
    initialize_state_and_rock,
)
from bores.logs.utils import format_duration
from bores.precision import get_compute_dtype, get_dtype
from bores.reservoir.boundary.aquifers.numerical import NumericalAquifers
from bores.reservoir.boundary.conditions import BoundaryConditions
from bores.reservoir.boundary.deck import load_boundary_conditions
from bores.reservoir.deck import load_summary_quantities as load_reservoir_summary_quantities
from bores.reservoir.equilibrium import Equilibrium
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import Regions
from bores.reservoir.rock.model import ROCK_POROSITY_KEYWORDS, ROCK_REQUIRED_KEYWORDS, Rock
from bores.reservoir.salinity import load_salinity, resolve_salinity
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.reservoir.temperature import TEMPERATURE_KEYWORDS, Temperature
from bores.schedule.base import Schedule
from bores.schedule.summary import Summary, SummaryReport, build_summary_schedule
from bores.simulation.runspec.deck import load_run_spec
from bores.simulation.runspec.spec import RunSpec
from bores.simulation.workspace import SimulationWorkspace, build_simulation_workspace
from bores.timestep import TimeTargets, TimeTargetSource, build_time_targets
from bores.timestep.deck import load_summary_quantities as load_timestep_summary_quantities
from bores.types import (
    Boolean,
    CellArray,
    GridIntersectionMethod,
    Integer,
    InterpolationMethod,
    Number,
    Phases,
    Spacing,
    UnitSystem,
)
from bores.units import get_conversion_factors
from bores.updates import UNSET, Change, Unset, collect_changes, rebuild, resolve_changes
from bores.validation import ValidationReport, validator
from bores.wells.deck import (
    deck_defines_wells,
    find_well_keyword_problem,
    get_item_start_time,
    load_well_schedule,
)
from bores.wells.deck import (
    load_summary_quantities as load_well_summary_quantities,
)
from bores.wells.model import TubingPerformance, WellSystem
from bores.wells.schedule import check_vfp_references

if typing.TYPE_CHECKING:
    from bores.simulation.control import RunHandle
    from bores.simulation.metrics import Metric
    from bores.simulation.observers import Display, RunObserver, StepReport
    from bores.simulation.run import RunSummary, RunUpdate, YieldStates
    from bores.simulation.runspec.options.newton import NewtonOptions

__all__ = ["SimulationCase", "load_case", "load_summary_schedule"]

logger = logging.getLogger(__name__)


def check_output_dtype(dtype: npt.DTypeLike) -> None:
    """
    Checks a case's output dtype.

    :param dtype: The dtype given.
    :raises ValidationError: If it is not `float32` or `float64`.
    """
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValidationError(
            f"`output_dtype` must be float32 or float64, not {np.dtype(dtype).name}. The solve is "
            "always float64: this is the precision of the states a run yields."
        )


@attrs.define(kw_only=True, slots=True, frozen=True)
class SimulationCase:
    """A black-oil simulation case."""

    title: str
    """A label for the case, such as the deck's `TITLE` or a name given when loading."""

    model: CompiledBlackOilModel
    """The black-oil model this case runs against."""

    initial_state: ReservoirState
    """The reservoir's state at the start of the run."""

    runspec: RunSpec = attrs.field(factory=RunSpec)
    """Run configuration - unit system, constants, timer, start date, resolver tuning."""

    schedule: Schedule[CompiledBlackOilModel] = attrs.field(
        factory=Schedule[CompiledBlackOilModel]
    )
    """Every scheduled well/model edit for the run."""

    time_targets: TimeTargets = attrs.field(factory=TimeTargets)
    """
    Times the run must land on that do not come from the schedule: the deck's report times and
    any custom ones, in the case's own time unit. The schedule's own event times are added by
    `sync_timer`, since they change whenever the schedule does.
    """

    summary: SummaryReport = attrs.field(factory=SummaryReport)
    """
    Summary-vector report for the run, from the schedule of `RecordSummary` actions. 
    """

    salinity: CellArray | None = None
    """
    Optional salinity values for the reservoir cells.
    
    Leaves `None` if salinity is not used in the simulation. If provided, 
    it must be a 1D array of length equal to the number of cells in the reservoir grid, 
    representing the salinity in each cell.
    """

    hysteresis: Hysteresis | None = None
    """
    Optional hysteresis configuration for the simulation. 

    Only used if `RunSpec.enable_hysteresis` is `True`. If so, the case's initial state
    must have been initialized with `hysteresis_enabled=True` and `saturation_samples>0`.
    If `hysteresis` is `None`, the case's initial state's hysteresis configuration is used.
    """

    source_model: BlackOilModel | None = attrs.field(default=None, repr=False, eq=False)
    """
    The model `model` was compiled from. 
    
    Its wells are what `load_model_state` needs to give the states of a run their well states. 
    `None` for a case built from a compiled model alone, whose states then carry no well information.
    """

    output_dtype: npt.DTypeLike = attrs.field(
        factory=get_dtype,
        converter=np.dtype,
        validator=lambda _, __, value: check_output_dtype(value),
    )
    """
    Floating-point dtype of the arrays in the states a run yields, `float64` or `float32`.
    `bores.precision.get_dtype()` (`float64` unless changed) if not given. It never reaches the solve, which always runs in `float64`: `float32` only halves
    the memory of the states that are kept, at a relative error of about `6e-8` in each value.
    """

    _workspace: SimulationWorkspace | None = attrs.field(default=None, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.model.unit_system != self.runspec.unit_system:
            raise CaseValidationError(
                "Simulation case's model and runspec must share the same unit system."
            )
        if self.model.unit_system != self.initial_state.unit_system:
            raise CaseValidationError(
                "Simulation case's model and initial state must share the same unit system."
            )
        timer = self.runspec.timer
        if timer is not None and timer.unit_system != self.runspec.unit_system:
            raise CaseValidationError(
                "Simulation case's timer and runspec must share the same unit system."
            )

    @validator(error_type=CaseValidationError)
    def validate(self, report: ValidationReport) -> None:
        """
        Validates everything the case runs on: the model, the run spec, the schedule and the
        initial state, and checks that they fit together. Call it once before the run starts.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises CaseValidationError: If no report is given and any error is found.
        """
        self.model.validate(report=report)
        self.runspec.validate(report=report)
        self.schedule.validate(report=report)
        self.initial_state.validate(report=report)

        n_cells = self.model.reservoir.n_cells
        if self.initial_state.pressure.shape == (n_cells,):
            return
        report.error(
            source=self,
            message=f"The initial state has {self.initial_state.pressure.shape[0]} cell(s) but the "
            f"reservoir has {n_cells}.",
        )

    def sync_timer(self) -> Boolean:
        """
        Makes the run's timer land on this case's schedule events, report times and custom
        times. It does nothing if the run has no timer, or if neither the schedule nor the
        times have changed since the last call, so it is cheap to call before every step. A run
        that swaps in an edited schedule, for example with `attrs.evolve(case, schedule=...)`,
        only needs to call it again on the new case.

        :returns: `True` if the timer's targets were rebuilt, `False` if nothing needed doing.
        """
        timer = self.runspec.timer
        if timer is None:
            return False
        return timer.update_time_targets(
            self.schedule, self.time_targets, start_date=self.runspec.start_date
        )

    @property
    def unit_system(self) -> UnitSystem:
        """
        Returns the simulation case's unit system.

        :returns: The case's unit system.
        """
        return self.model.unit_system

    @property
    def workspace(self) -> SimulationWorkspace:
        """
        Returns the simulation case's workspace, building it on first access.

        :returns: The case's `SimulationWorkspace`.
        """
        if self._workspace is None:
            object.__setattr__(self, "_workspace", self.build_workspace())
        return typing.cast(SimulationWorkspace, self._workspace)

    @typing.overload
    def run(
        self,
        *,
        yield_states: "typing.Literal[False]" = False,
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        handle: "RunHandle | None" = None,
    ) -> "typing.Generator[RunSummary, None, None]": ...
    @typing.overload
    def run(
        self,
        *,
        yield_states: "typing.Literal[True]",
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        handle: "RunHandle | None" = None,
    ) -> "typing.Generator[RunUpdate, None, None]": ...
    @typing.overload
    def run(
        self,
        *,
        yield_states: "typing.Collection[int] | typing.Callable[[StepReport], bool]",
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        handle: "RunHandle | None" = None,
    ) -> "typing.Generator[RunUpdate, None, None]": ...
    @typing.overload
    def run(
        self,
        *,
        yield_states: "YieldStates",
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        handle: "RunHandle | None" = None,
    ) -> "typing.Generator[RunUpdate | RunSummary, None, None]": ...

    def run(
        self,
        *,
        yield_states: "YieldStates" = False,
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        handle: "RunHandle | None" = None,
    ) -> "typing.Generator[RunUpdate | RunSummary, None, None]":
        """
        Runs the case to the end of its timer with the fully implicit solver, yielding progress.

        Takes the arguments of `bores.simulation.run.run`. The case's timer is advanced, so a case
        is run once.

        :param yield_states: `False` (the default) builds no states and yields the `RunSummary`
            after every accepted step. `True` yields a `RunUpdate` (state and summary so far)
            every `output_frequency` accepted steps and at report times. A collection of accepted
            step numbers (0 is the initial state) or a predicate of the step's `StepReport` yields
            only the states chosen, and the last.
        :param newton_options: Overrides `runspec.newton_options`.
        :param observers: Observers of the run, see `bores.simulation.observers`.
        :param metrics: Metrics recorded at every accepted step, see `bores.simulation.metrics`.
        :param display: How to show progress: `"panel"` for a live terminal panel, `"bar"` for a
            progress bar, `"log"` for a line per step in the log, or `"none"` (the default).
        :param every: Refreshes the panel or writes a log line every this many accepted steps.
        :param validate: Whether to validate the case (`validate`) before the run starts, which is
            logged with its time. Turn it off for a case that is already known to be valid.
        :param handle: The run's `RunHandle`, to stop it from elsewhere. Made if not given.
        :returns: A generator of `RunUpdate` or `RunSummary`, by `yield_states`. The summary is one
            live object, final after the last item.
        :raises SimulationError: If a step cannot be solved at the smallest step the timer allows.
        :raises CaseValidationError: If `validate` is set and the case is not valid.
        """
        from bores.simulation.run import run

        return run(
            self,
            yield_states=yield_states,
            newton_options=newton_options,
            observers=observers,
            metrics=metrics,
            display=display,
            every=every,
            validate=validate,
            handle=handle,
        )

    def update(
        self,
        *,
        title: Change[str] | Unset = UNSET,
        model: Change[CompiledBlackOilModel] | Unset = UNSET,
        initial_state: Change[ReservoirState] | Unset = UNSET,
        runspec: Change[RunSpec] | Unset = UNSET,
        schedule: Change[Schedule[CompiledBlackOilModel]] | Unset = UNSET,
        time_targets: Change[TimeTargets] | Unset = UNSET,
        summary: Change[SummaryReport] | Unset = UNSET,
        salinity: Change[CellArray | None] | Unset = UNSET,
        hysteresis: Change[Hysteresis | None] | Unset = UNSET,
        source_model: Change[BlackOilModel | None] | Unset = UNSET,
        output_dtype: Change[npt.DTypeLike] | Unset = UNSET,
    ) -> Self:
        """
        Returns a copy of the case with the fields given changed. Each is a new value, or a function
        of the current one:

        ```python
        case = case.update(
            runspec=lambda runspec: runspec.update(
                newton_options=lambda options: options.update(newton_tolerance=1e-4)
            ),
            schedule=new_schedule,
        )
        ```

        Everything not named is shared with this case, not copied, except what a run or a schedule
        action writes. The copy starts from scratch where a run would otherwise clash with this
        case: it has a fresh timer and an empty summary (so it can be run even if this case already
        was, whatever `summary` this case holds), its own copy of the compiled wells' mutable
        arrays (statuses, controls, targets, limits; the geometry stays shared), and builds its own
        workspace the first time it needs one.

        :param model: A new compiled model. Pass `source_model` with it, or the states of a run
            will carry no well states, which is warned about.
        :returns: The new case, or this one if nothing changes.
        :raises ValidationError: If a field is not valid.
        :raises CaseValidationError: If the fields no longer fit together.
        """
        changes = collect_changes(locals())
        resolved = resolve_changes(self, changes)
        if not resolved:
            return self

        if (
            "model" in resolved
            and "source_model" not in resolved
            and self.source_model is not None
        ):
            warnings.warn(
                "The model was replaced but `source_model` was not, so the states of a run will "
                "carry no well states. Pass the `BlackOilModel` the new model was compiled from "
                "as `source_model`.",
                stacklevel=2,
            )
            resolved["source_model"] = None

        if "summary" not in resolved:
            # A run records into its summary, so the copy needs its own, empty one
            resolved["summary"] = SummaryReport()

        new_model = resolved.get("model", self.model)
        if new_model is self.model and new_model.wells is not None:
            # A schedule action or a run writes the compiled wells in place, so the copy gets its
            # own mutable arrays. The geometry stays shared.
            resolved["model"] = new_model._replace(wells=new_model.wells.copy_mutable())

        new_runspec = resolved.get("runspec", self.runspec)
        timer = new_runspec.timer
        if timer is not None and timer is self.runspec.timer:
            # A timer is advanced by a run. Sharing it would start the copy where this case ended.
            resolved["runspec"] = attrs.evolve(new_runspec, timer=attrs.evolve(timer))
        return rebuild(self, resolved)

    def build_workspace(
        self, *, dtype: npt.DTypeLike = None, diagnostics: Boolean = False
    ) -> SimulationWorkspace:
        """
        Builds a workspace for the case, which a run takes its buffers from.

        :param dtype: The dtype of every buffer, `float64` (the compute dtype) if not given.
        :param diagnostics: Whether to build the mobility and transmissibility caches of the
            initial state, which the solver does not read. They are `None` without it.
        :returns: The workspace.
        """
        dtype = np.dtype(dtype) if dtype is not None else np.dtype(get_compute_dtype())
        model = self.model
        wells = model.wells
        n_wells = len(wells.names) if wells is not None else 0
        n_connections = wells.perforations.well_offsets[-1] if wells is not None else 0
        regions = model.reservoir.regions
        initial_state = self.initial_state
        if regions is None:
            regions = Regions()

        hysteresis = self.hysteresis
        hysteresis_enabled = self.runspec.saturation_options.hysteresis_enabled
        if not hysteresis_enabled:
            hysteresis = None
        elif hysteresis_enabled and hysteresis is None:
            if initial_state.hysteresis is not None:
                hysteresis = initial_state.hysteresis
            else:
                hysteresis = Hysteresis.from_saturation(
                    water_saturation=initial_state.water_saturation,
                    gas_saturation=initial_state.gas_saturation,
                    dtype=dtype,
                )

        return build_simulation_workspace(
            reservoir=model.reservoir,
            regions=regions,
            fluid=model.fluid,
            initial_state=initial_state,
            n_wells=n_wells,
            n_connections=n_connections,
            well_offsets=wells.perforations.well_offsets if wells is not None else None,
            runspec=self.runspec,
            boundary_conditions=model.boundary_conditions,
            hysteresis=hysteresis,
            salinity=self.salinity,
            dtype=dtype,
            diagnostics=diagnostics,
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        title: str | None = None,
        tubing_performance: TubingPerformance
        | typing.Mapping[str, TubingPerformance | None]
        | None = None,
        temperature: Temperature | Number | None = None,
        mixing_rule: str | None = None,
        compiled_at: float = 0.0,
        load_summary: Boolean = True,
        spacing: Spacing = "cosine",
        warn_on_extrapolation: bool = False,
        horizontal_tolerance: Number | None = None,
        intersection_method: GridIntersectionMethod = "aabb",
        search_radius: Number | None = None,
        grid: Grid | None = None,
        regions: Regions | None = None,
        satfunc: SatFunc | None = None,
        rock: Rock | None = None,
        pvt: PVT | None = None,
        equilibrium: Equilibrium | None = None,
        initial_state: ReservoirState | None = None,
        wells: WellSystem | None = None,
        schedule: Schedule[CompiledBlackOilModel] | None = None,
        runspec: RunSpec | None = None,
        summary: SummaryReport | None = None,
        minimum_wetting_relperm: MinimumRelPerm = None,
        minimum_non_wetting_relperm: MinimumRelPerm = None,
        include_capillary_pressure: Boolean = True,
        allow_two_phase_satfunc: Boolean = False,
        hysteresis_enabled: Boolean | None = None,
        saturation_samples: Integer | None = None,
        interpolation_method: InterpolationMethod = "linear",
        boundary_conditions: BoundaryConditions | None = None,
        salinity: Number | CellArray | None = None,
        hysteresis: Hysteresis | None = None,
        unit_system: UnitSystem | None = None,
        on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
        extra_time_targets: typing.Iterable[TimeTargetSource] = (),
        output_dtype: npt.DTypeLike = None,
    ) -> Self:
        """
        Loads a `SimulationCase` from a deck. See `load_case`.

        :param deck_file: The deck to load from.
        :param title: A label for the case. The deck's `TITLE` is used if not given. Required
            when the deck has no `TITLE`.
        :param tubing_performance: What relates each well's BHP to its THP: a `WellBoreModel` or
            `VFPTables` for every well, or a per-well mapping of them. Omit if nothing in the
            deck needs one; the deck's own `VFPPROD`/`VFPINJ` tables are then used if it has
            any. See `WellSystem.from_deck`.
        :param temperature: Reservoir temperature, either a `Temperature` or
            a constant value in the deck's own unit system.
        :param mixing_rule: Three-phase relative permeability mixing rule for `SatFunc.from_deck`, `eclipse_rule` (or `baker_linear_rule` with hysteresis) when not given.
        :param compiled_at: The point on the schedule clock this case's
            model reflects. Forwarded to `bores.wells.deck.load_well_schedule`.
            Only schedule events strictly after this remain as actions.
        :param load_summary: Whether to add summary-vector recording items
            from the deck's `SUMMARY` section to the schedule.
        :param spacing: Saturation-function table grid spacing passed to `SatFunc.from_deck`.
        :param warn_on_extrapolation: Whether PVT table extrapolation logs warnings.
            Forwarded to `PVT.from_deck`.
        :param horizontal_tolerance: Optional horizontal tolerance for well-grid intersection.
            Forwarded to `compile_model`.
        :param intersection_method: Well-grid intersection strategy passed to `compile_model`.
        :param search_radius: Optional search radius for well-grid intersection.
            Forwarded to `compile_model`.
        :param grid: The grid to use in place of the deck's. Everything read from the deck that has one
            value per cell (rock properties, regions, the initial state) must have the same number of
            cells and the same cell ordering as this grid. Converted to the deck's unit system.
        :param regions: The region assignments to use in place of the deck's. Each array must have one
            entry per grid cell.
        :param satfunc: The saturation functions to use in place of the deck's. `mixing_rule`, `spacing`,
            `include_capillary_pressure`, and `allow_two_phase_satfunc` are then not used, and `minimum_wetting_relperm` and
            `minimum_non_wetting_relperm` must not be given. Converted to the deck's unit system.
        :param rock: The rock properties to use in place of the deck's. They must have one value per
            grid cell, and must have been built against the same saturation functions and saturation
            regions that the case uses. `interpolation_method` is then not used for the rock. Converted
            to the deck's unit system.
        :param pvt: The PVT tables to use in place of the deck's. Converted to the deck's unit system.
        :param equilibrium: The equilibration data to use in place of the deck's when computing the
            initial state. Not allowed together with `initial_state`. Converted to the deck's unit system.
        :param initial_state: The reservoir state to start the run from, in place of one computed from
            the deck's equilibration data. It must have one value per grid cell. Its pressures and
            saturations should be consistent with the PVT tables and saturation functions the case uses.
            `equilibrium`, `hysteresis_enabled`, and `saturation_samples` are then not used. Converted
            to the deck's unit system.
        :param wells: The wells, their controls, and their groups to use in place of those in the deck.
            Its own tubing performance is used, so `tubing_performance` must not be given. The schedule
            is still checked for references to VFP tables this system does not have.
        :param schedule: The schedule of well and model edits to use in place of the deck's. `compiled_at`
            and `load_summary` are then not used. It must already be expressed in the case's unit system.
        :param runspec: Run configuration. `RunSpec`'s own defaults if not given. If it has no
            `start_date`, the deck's `START` is used. If it has a timer, the timer is set up to land
            on the deck's report times, the schedule's events and `extra_time_targets`.
        :param summary: Summary-vector reports for the run. Empty if not given.
        :param minimum_wetting_relperm: Minimum wetting-phase relative permeability for `SatFunc.from_deck`.
        :param minimum_non_wetting_relperm: Minimum non-wetting-phase relative permeability for `SatFunc.from_deck`.
        :param include_capillary_pressure: Whether to include capillary pressure in the saturation functions.
            Forwarded to `SatFunc.from_deck`.
        :param allow_two_phase_satfunc: Whether a saturation region whose deck defines only one of the
            oil-water and gas-oil systems may be given a two-phase saturation function, instead of the
            load failing. It covers relative permeability and capillary pressure together. The phase
            that the region has no system for gets zero relative permeability and capillary pressure.
            Regions that define both systems are unaffected. Forwarded to `SatFunc.from_deck` as
            `allow_two_phase`.
        :param hysteresis_enabled: Whether to include hysteresis in the initial state.
            Forwarded to `initialize_reservoir_state`.
        :param saturation_samples: Number of saturation samples for the initial state.
            Forwarded to `initialize_reservoir_state`.
            Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.
        :param interpolation_method: Interpolation method for `Rock.from_deck` and `PVT.from_deck`.
        :param salinity: Water salinity in ppm by weight of salt, which is the same in every unit
            system. A single value applies to every cell, or give one value per cell. When omitted
            it is read from the deck's `SALINITY` keyword, given there as a molality, and without
            one the PVT tables' own default salinity applies. A CO2 storage model builds its brine
            tables over the range of salinities given.
        :param hysteresis: Optional hysteresis history/configuration for the simulation workspace.
        :param unit_system: Unit system the case is expressed in: the model, the initial state, the
            run spec, the schedule's event times and values, and the time targets. Defaults to the
            deck's unit system. A different one converts everything read from the deck. Values you
            pass in that are plain numbers, namely `temperature` and `compiled_at`, stay in the
            deck's unit system. Objects that carry their own unit system are converted as needed.
        :param on_inverted_cells: Policy to apply when the deck grid contains inverted cells.
            Forwarded to `Grid.from_deck`.
        :param extra_time_targets: Custom times the run must land on, besides the deck's report
            times and the schedule's event times. Elapsed times in the case's time unit, dates
            (which need a start date), `PeriodicTarget`, or lists of those. See `build_time_targets`.
        :param output_dtype: Dtype of the arrays in the states a run yields, `float64` or
            `float32`. Defaults to `bores.precision.get_dtype()`. Everything is loaded and solved in
            `float64` whatever it is.
        :returns: The loaded `SimulationCase`.
        """
        if saturation_samples is None:
            saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES
        case = load_case(
            deck_file,
            title=title,
            tubing_performance=tubing_performance,
            temperature=temperature,
            mixing_rule=mixing_rule,
            compiled_at=compiled_at,
            load_summary=load_summary,
            spacing=spacing,
            warn_on_extrapolation=warn_on_extrapolation,
            horizontal_tolerance=horizontal_tolerance,
            intersection_method=intersection_method,
            search_radius=search_radius,
            grid=grid,
            regions=regions,
            satfunc=satfunc,
            rock=rock,
            pvt=pvt,
            equilibrium=equilibrium,
            initial_state=initial_state,
            wells=wells,
            schedule=schedule,
            runspec=runspec,
            summary=summary,
            minimum_wetting_relperm=minimum_wetting_relperm,
            minimum_non_wetting_relperm=minimum_non_wetting_relperm,
            include_capillary_pressure=include_capillary_pressure,
            allow_two_phase_satfunc=allow_two_phase_satfunc,
            hysteresis_enabled=hysteresis_enabled,
            saturation_samples=saturation_samples,
            interpolation_method=interpolation_method,
            boundary_conditions=boundary_conditions,
            salinity=salinity,
            hysteresis=hysteresis,
            unit_system=unit_system,
            on_inverted_cells=on_inverted_cells,
            extra_time_targets=extra_time_targets,
            output_dtype=output_dtype,
        )
        return typing.cast(Self, case)


def load_summary_schedule(
    deck_file: DeckFile,
    *,
    compiled_at: Number = 0.0,
    unit_system: UnitSystem | None = None,
    aquifer_water: typing.Mapping[Integer, Number] | None = None,
) -> Schedule[CompiledBlackOilModel]:
    """
    Loads a schedule that records every summary vector a deck requests.

    Each module that has summary vectors loads its own (`bores.wells.deck` for wells and field
    rates, `bores.reservoir.deck` for fluids in place, average pressure and per-cell values,
    `bores.timestep.deck` for step size and Newton iterations) and they are assembled here. Every
    requested vector is recorded together at every report time of the deck (a `TSTEP` or `DATES`
    boundary), since the `SUMMARY` section has no cadence of its own.

    :param deck_file: The deck to read the `SUMMARY` section from.
    :param compiled_at: The point on the schedule clock the model was compiled at, in the deck's
        time unit. Only report times strictly after this are recorded.
    :param unit_system: The unit system the schedule's times are expressed in. Defaults to the
        deck's own.
    :param aquifer_water: The water each numerical aquifer holds at the start, by aquifer number,
        in `unit_system`'s volume. Its influx (`ANQT`, `ANQR`) is measured from it.
    :returns: A `Schedule` with one item per qualifying report time, each recording every
        requested vector. Empty if the deck requests none.
    :raises DeckParseError: If a block vector lists a cell outside the deck's grid.
    """
    quantities: list[Summary[CompiledBlackOilModel]] = [
        *load_well_summary_quantities(deck_file),
        *load_reservoir_summary_quantities(deck_file, aquifer_water=aquifer_water),
        *load_timestep_summary_quantities(deck_file),
    ]
    return build_summary_schedule(
        quantities,
        deck_file=deck_file,
        compiled_at=compiled_at,
        unit_system=unit_system,
    )


def check_cell_counts(
    *,
    n_cells: int,
    regions: Regions | None,
    rock: Rock | None,
    initial_state: ReservoirState | None,
) -> None:
    """
    Checks that every supplied per-cell component has one entry per grid cell.

    :param n_cells: Number of cells in the grid.
    :param regions: Supplied region assignments, if any.
    :param rock: Supplied rock properties, if any.
    :param initial_state: Supplied initial state, if any.
    :raises CaseLoadError: If any supplied component has a different number of cells.
    """
    mismatches: list[str] = []
    if regions is not None:
        for field in attrs.fields(Regions):
            values = getattr(regions, field.name)
            if isinstance(values, np.ndarray) and values.size != n_cells:
                mismatches.append(f"regions.{field.name} has {values.size}")
    if rock is not None and np.size(rock.porosity) != n_cells:
        mismatches.append(f"rock has {np.size(rock.porosity)}")
    if initial_state is not None and np.size(initial_state.pressure) != n_cells:
        mismatches.append(f"initial_state has {np.size(initial_state.pressure)}")
    if mismatches:
        raise CaseLoadError(
            f"The grid has {n_cells} cells but a supplied component does not match: "
            + ", ".join(mismatches)
            + "."
        )


def check_deck_requirements(
    deck_file: DeckFile,
    *,
    title: str,
    needs_temperature: Boolean,
    needs_grid: Boolean,
    needs_satfunc: Boolean,
    needs_rock: Boolean,
    needs_pvt: Boolean,
    needs_equilibrium: Boolean,
    needs_wells: Boolean,
    phases: Phases | None = None,
) -> None:
    """
    Checks that the deck has what every stage still to be loaded from it cannot do without.

    Loading the grid, saturation functions and rock parses large arrays and tables, so a deck
    that lacks (say) its `EQUIL` would otherwise only be reported after all of that work. This
    looks at the deck's keyword index only, reports every missing requirement at once, and leaves
    out the stages whose component the caller supplied. Optional keywords (wells, schedule,
    boundary conditions, regions, ...) are never required here.

    :param deck_file: The deck the case is being loaded from.
    :param title: The case title, for the error message.
    :param needs_temperature: Whether a `Temperature` has to be read from the deck.
    :param needs_grid: Whether the grid has to be read from the deck.
    :param needs_satfunc: Whether the saturation functions have to be read from the deck.
    :param needs_rock: Whether the rock properties have to be read from the deck.
    :param needs_pvt: Whether the PVT tables have to be read from the deck.
    :param needs_equilibrium: Whether the equilibration data has to be read from the deck.
    :param needs_wells: Whether the wells have to be read from the deck.
    :param phases: The phases the deck declares, if it declares any. Decides which PVT keywords
        are needed; without it, any oil PVT will do.
    :raises CaseLoadError: If any needed keyword is missing, naming each one by the stage that
        needs it.
    """
    all_of: list[str] = []
    any_of: list[tuple[str, ...]] = []
    stage_of: dict[str, str] = {}

    def require(
        stage: str,
        *,
        all_of_keywords: tuple[str, ...] = (),
        any_of_keywords: typing.Sequence[tuple[str, ...]] = (),
    ) -> None:
        for keyword in all_of_keywords:
            all_of.append(keyword)
            stage_of.setdefault(f"`{keyword}`", stage)
        for group in any_of_keywords:
            any_of.append(tuple(group))
            stage_of.setdefault("one of " + ", ".join(f"`{k}`" for k in group), stage)

    problems: list[str] = []
    if needs_grid:
        if deck_file.dimensions is None:
            problems.append("grid: `SPECGRID` or `DIMENS`")
        geometry = grid_geometry_requirements(deck_file.has("COORD"))
        require(
            "grid",
            all_of_keywords=geometry.get("all_of", ()),
            any_of_keywords=geometry.get("any_of", ()),
        )

    if needs_temperature:
        require("temperature", any_of_keywords=(TEMPERATURE_KEYWORDS,))
    if needs_satfunc:
        # Which systems a model needs is left to `SatFunc.from_deck`, which can accept a single
        # one (`allow_two_phase`), so only the presence of some saturation function is checked.
        require("saturation functions", any_of_keywords=(SATFUNC_KEYWORDS,))

    if needs_rock:
        require(
            "rock",
            all_of_keywords=ROCK_REQUIRED_KEYWORDS,
            any_of_keywords=(ROCK_POROSITY_KEYWORDS,),
        )
    if needs_pvt:
        if phases is None:
            require("PVT", any_of_keywords=(OIL_PVT_KEYWORDS,))
        else:
            requirements = pvt_requirements(phases)
            require(
                "PVT",
                all_of_keywords=requirements["all_of"],
                any_of_keywords=requirements["any_of"],
            )

    if needs_equilibrium:
        require("initial state", all_of_keywords=("EQUIL",))
    if needs_wells:
        well_problem = find_well_keyword_problem(deck_file)
        if well_problem is not None:
            problems.append(f"wells: {well_problem.rstrip('.')}")

    for entry in find_missing(deck_file, all_of=all_of, any_of=any_of):
        problems.append(f"{stage_of[entry]}: {entry}")

    if problems:
        raise CaseLoadError(
            f"The deck for case {title!r} is missing what is needed to load it: "
            + "; ".join(problems)
            + ". Supply the component to `load_case` directly, or add the keyword to the deck."
        )


def load_case(
    deck_file: DeckFile,
    *,
    title: str | None = None,
    tubing_performance: TubingPerformance
    | typing.Mapping[str, TubingPerformance | None]
    | None = None,
    temperature: Temperature | Number | None = None,
    mixing_rule: str | None = None,
    compiled_at: float = 0.0,
    load_summary: Boolean = True,
    spacing: Spacing = "cosine",
    warn_on_extrapolation: Boolean = False,
    horizontal_tolerance: Number | None = None,
    intersection_method: GridIntersectionMethod = "aabb",
    search_radius: Number | None = None,
    grid: Grid | None = None,
    regions: Regions | None = None,
    satfunc: SatFunc | None = None,
    rock: Rock | None = None,
    pvt: PVT | None = None,
    equilibrium: Equilibrium | None = None,
    initial_state: ReservoirState | None = None,
    wells: WellSystem | None = None,
    schedule: Schedule[CompiledBlackOilModel] | None = None,
    runspec: RunSpec | None = None,
    summary: SummaryReport | None = None,
    minimum_wetting_relperm: MinimumRelPerm = None,
    minimum_non_wetting_relperm: MinimumRelPerm = None,
    include_capillary_pressure: Boolean = True,
    allow_two_phase_satfunc: Boolean = False,
    hysteresis_enabled: Boolean | None = None,
    saturation_samples: Integer | None = None,
    interpolation_method: InterpolationMethod = "linear",
    boundary_conditions: BoundaryConditions | None = None,
    salinity: Number | CellArray | None = None,
    hysteresis: Hysteresis | None = None,
    unit_system: UnitSystem | None = None,
    on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
    extra_time_targets: typing.Iterable[TimeTargetSource] = (),
    output_dtype: npt.DTypeLike = None,
) -> SimulationCase:
    """
    Loads a full `SimulationCase` from a deck: grid, rock, fluid, initial
    state, wells, and schedule.

    :param deck_file: The deck to load from.
    :param title: A label for the case. The deck's `TITLE` is used if not given. Required when
        the deck has no `TITLE`.
    :param tubing_performance: What relates each well's BHP to its THP: a `WellBoreModel` or
        `VFPTables` for every well, or a per-well mapping of them. Omit if nothing in the deck
        needs one; the deck's own `VFPPROD`/`VFPINJ` tables are then used if it has any.
        See `WellSystem.from_deck`.
    :param temperature: Reservoir temperature, either a `Temperature` or
        a constant value in the deck's own unit system.
    :param mixing_rule: Three-phase relative permeability mixing rule for `SatFunc.from_deck`, `eclipse_rule` (or `baker_linear_rule` with hysteresis) when not given.
    :param compiled_at: The point on the schedule clock this case's
        model reflects. Forwarded to `bores.wells.deck.load_well_schedule`.
        Only schedule events strictly after this remain as actions.
    :param load_summary: Whether to add summary-vector recording items
        from the deck's `SUMMARY` section to the schedule.
    :param spacing: Saturation-function table grid spacing passed to `SatFunc.from_deck`.
    :param warn_on_extrapolation: Whether PVT table extrapolation logs warnings.
        Forwarded to `PVT.from_deck`.
    :param horizontal_tolerance: Optional horizontal tolerance for well-grid intersection.
        Forwarded to `compile_model`.
    :param intersection_method: Well-grid intersection strategy passed to `compile_model`.
    :param search_radius: Optional search radius for well-grid intersection.
        Forwarded to `compile_model`.
    :param grid: The grid to use in place of the deck's. Everything read from the deck that has one
        value per cell (rock properties, regions, the initial state) must have the same number of
        cells and the same cell ordering as this grid. Converted to the deck's unit system.
    :param regions: The region assignments to use in place of the deck's. Each array must have one
        entry per grid cell.
    :param satfunc: The saturation functions to use in place of the deck's. `mixing_rule`, `spacing`,
        `include_capillary_pressure`, and `allow_two_phase_satfunc` are then not used, and `minimum_wetting_relperm` and
        `minimum_non_wetting_relperm` must not be given. Converted to the deck's unit system.
    :param rock: The rock properties to use in place of the deck's. They must have one value per
        grid cell, and must have been built against the same saturation functions and saturation
        regions that the case uses. `interpolation_method` is then not used for the rock. Converted
        to the deck's unit system.
    :param pvt: The PVT tables to use in place of the deck's. Converted to the deck's unit system.
    :param equilibrium: The equilibration data to use in place of the deck's when computing the
        initial state. Not allowed together with `initial_state`. Converted to the deck's unit system.
    :param initial_state: The reservoir state to start the run from, in place of one computed from
        the deck's equilibration data. It must have one value per grid cell. Its pressures and
        saturations should be consistent with the PVT tables and saturation functions the case uses.
        `equilibrium`, `hysteresis_enabled`, and `saturation_samples` are then not used. Converted
        to the deck's unit system.
    :param wells: The wells, their controls, and their groups to use in place of those in the deck.
        Its own tubing performance is used, so `tubing_performance` must not be given. The schedule
        is still checked for references to VFP tables this system does not have.
    :param schedule: The schedule of well and model edits to use in place of the deck's. `compiled_at`
        and `load_summary` are then not used. It must already be expressed in the case's unit system.
    :param runspec: Run configuration. `RunSpec`'s own defaults if not given.
    :param summary: Summary-vector reports for the run. Empty if not given.
    :param minimum_wetting_relperm: Minimum wetting-phase relative permeability for `SatFunc.from_deck`.
    :param minimum_non_wetting_relperm: Minimum non-wetting-phase relative permeability for `SatFunc.from_deck`.
    :param include_capillary_pressure: Whether to include capillary pressure in the saturation functions.
        Forwarded to `SatFunc.from_deck`.
    :param allow_two_phase_satfunc: Whether a saturation region whose deck defines only one of the
        oil-water and gas-oil systems may be given a two-phase saturation function, instead of the
        load failing. It covers relative permeability and capillary pressure together. The phase
        that the region has no system for gets zero relative permeability and capillary pressure.
        Regions that define both systems are unaffected. Forwarded to `SatFunc.from_deck` as
        `allow_two_phase`.
    :param hysteresis_enabled: Whether to include hysteresis in the initial state.
        Forwarded to `initialize_reservoir_state`.
    :param saturation_samples: Number of saturation samples for the initial state.
        Forwarded to `initialize_reservoir_state`.
        Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.
    :param interpolation_method: Interpolation method for `Rock.from_deck` and `PVT.from_deck`.
    :param salinity: Water salinity in ppm by weight of salt, which is the same in every unit
        system. A single value applies to every cell, or give one value per cell. When omitted it
        is read from the deck's `SALINITY` keyword, given there as a molality, and without one the
        PVT tables' own default salinity applies.
    :param hysteresis: Optional hysteresis history/configuration for the simulation workspace.
    :param unit_system: Unit system the case is expressed in: the model, the initial state, the
        run spec, the schedule's event times and values, and the time targets. Defaults to the
        deck's unit system. A different one converts everything read from the deck. Values you
        pass in that are plain numbers, namely `temperature` and `compiled_at`, stay in the
        deck's unit system. Objects that carry their own unit system are converted as needed.
    :param on_inverted_cells: Policy to apply when the deck grid contains inverted cells.
        Forwarded to `Grid.from_deck`.
    :param output_dtype: Dtype of the arrays in the states a run yields, `float64` or `float32`.
        Defaults to `bores.precision.get_dtype()`. Everything is loaded and solved in `float64`
        whatever it is.
    :param boundary_conditions: Updates or overrides the boundary conditions
        loaded from the deck's `AQUCT`/`AQUFETP`/`AQUFLUX`/`AQUANCON` keywords.
        A region here replaces a same-named deck-loaded region, and a
        region with a new name is added; see `BoundaryConditions.override`.
        Converted to `unit_system` if given in a different one. If the
        deck defines no boundary conditions, this is used as-is.
    :returns: The loaded `SimulationCase`.
    :raises CaseLoadError: If the deck has no `TITLE` and no `title` is given, if an option is
        given that has no effect because the component it configures was supplied instead (see
        `satfunc`, `equilibrium`, `initial_state`, and `wells`), if a supplied component does not
        match the grid's cell count, or if any loading stage fails. For a failed stage, the
        original exception is chained as the cause.
    """
    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES

    dtype = get_compute_dtype()
    raw_deck_title = deck_file.get("TITLE")
    raw_deck_title = raw_deck_title.strip() if isinstance(raw_deck_title, str) else None

    if title is not None and not title.strip():
        raise CaseLoadError("`title` must not be empty. Omit it to use the deck's `TITLE`.")

    if title is not None:
        title = title.strip()
    elif raw_deck_title:
        title = raw_deck_title
    else:
        raise CaseLoadError(
            "The deck has no `TITLE`, so a case title is required. Pass `title` to name the case."
        )

    if satfunc is not None and (
        minimum_wetting_relperm is not None or minimum_non_wetting_relperm is not None
    ):
        raise CaseLoadError(
            "`minimum_wetting_relperm` and `minimum_non_wetting_relperm` only apply to saturation "
            "functions loaded from the deck, so they cannot be given together with `satfunc`."
        )
    if wells is not None and tubing_performance is not None:
        raise CaseLoadError(
            "`tubing_performance` only applies to wells loaded from the deck. Set it on the "
            "`WellSystem` given as `wells` instead."
        )
    if initial_state is not None and equilibrium is not None:
        raise CaseLoadError(
            "`equilibrium` is only used to compute the initial state, so it cannot be given "
            "together with `initial_state`."
        )
    if initial_state is not None and hysteresis_enabled is not None:
        raise CaseLoadError(
            "`hysteresis_enabled` only applies to an initial state computed from the deck. "
            "Build the `initial_state` given with the hysteresis tracking it needs instead."
        )

    try:
        phases = read_deck_phases(deck_file) if declares_phases(deck_file) else None
    except ValidationError as exc:
        raise CaseLoadError(f"Invalid phases in deck file: {title!r}: {exc}") from exc

    check_deck_requirements(
        deck_file,
        phases=phases,
        title=title,
        needs_temperature=temperature is None and (pvt is None or initial_state is None),
        needs_grid=grid is None,
        needs_satfunc=satfunc is None,
        needs_rock=rock is None,
        needs_pvt=pvt is None,
        needs_equilibrium=initial_state is None
        and equilibrium is None
        and initial_state_needs_equilibration(deck_file, phases=phases),
        needs_wells=wells is None,
    )
    warn_deck_dimensions(deck_file)

    deck_unit_system = deck_file.unit_system
    unit_system = unit_system if unit_system is not None else deck_unit_system
    if runspec is None:
        try:
            runspec = load_run_spec(deck_file).convert(unit_system)
        except ValidationError as exc:
            raise CaseLoadError(f"Invalid run settings in deck file: {title!r}: {exc}") from exc
    else:
        runspec = runspec.convert(unit_system)
        if runspec.phases is None and phases is not None:
            runspec = attrs.evolve(runspec, phases=phases.to_phases())

    if temperature is None:
        # Only the PVT tables and the initial state need a temperature.
        if pvt is None or initial_state is None:
            temperature = Temperature.from_deck(deck_file, dtype=dtype)
    else:
        temperature = (
            temperature.convert(deck_unit_system)
            if isinstance(temperature, Temperature)
            else Temperature(temperature, unit_system=deck_unit_system)
        )

    # Components that are supplied are expressed in the deck's unit system from here on, as the
    # ones loaded from the deck are, since the stages below combine them.
    if grid is None:
        try:
            stage_started = clock.perf_counter()
            grid = Grid.from_deck(deck_file, on_inverted_cells=on_inverted_cells)
            logger.info(
                "Loaded grid in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(f"Failed to load grid from deck file: {title!r}.") from exc
    else:
        grid = grid.convert(deck_unit_system)

    numerical_aquifers = None
    if grid.dimensions is not None:
        try:
            numerical_aquifers = NumericalAquifers.from_deck(deck_file, dimensions=grid.dimensions)
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to load numerical aquifers from deck file: {title!r}."
            ) from exc

    if regions is None:
        try:
            stage_started = clock.perf_counter()
            # Decks write 0 as the region of inactive cells, which are ignored.
            active = (
                grid.cell_statuses != int(CellStatus.INACTIVE)
                if grid.cell_statuses is not None
                else None
            )
            if active is not None and numerical_aquifers is not None:
                # A numerical aquifer's cells are active whatever `ACTNUM` says
                active = active.copy()
                active[numerical_aquifers.cells] = True
            regions = Regions.from_deck(
                deck_file,
                n_cells=grid.n_cells,
                use_default=True,
                active=active,
            )
            logger.info(
                "Loaded regions in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(f"Failed to load regions from deck file: {title!r}.") from exc

    if satfunc is None:
        try:
            stage_started = clock.perf_counter()
            satfunc = SatFunc.from_deck(
                deck_file,
                mixing_rule=mixing_rule,
                spacing=spacing,
                minimum_wetting_relperm=minimum_wetting_relperm,
                minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                include_capillary_pressure=include_capillary_pressure,
                allow_two_phase=allow_two_phase_satfunc,
                phases=phases,
                dtype=dtype,
            )
            logger.info(
                "Loaded satfunc in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to load saturation functions from deck file: {title!r}."
            ) from exc
    else:
        satfunc = satfunc.convert(deck_unit_system)

    saturation_options = runspec.saturation_options
    if saturation_options.endpoint_scaling_enabled is not False:
        # `DIRECT` gives each face direction its own end-points (`SWLX`, ...), so relative
        # permeability would have to be read per face, not per cell. `IRREVERS` splits those
        # again by the sign of the flow (`SWLX-`), and means nothing without `DIRECT`.
        if saturation_options.directional_endpoint_scaling:
            raise CaseLoadError(
                f"The deck {title!r} asks for directional end point scaling (`ENDSCALE` with "
                "`DIRECT`), which needs the relative permeability of each face direction and is "
                "not supported. Use `NODIR`."
            )
        if saturation_options.irreversible_endpoint_scaling:
            warnings.warn(
                f"The deck {title!r} asks for irreversible end point scaling (`ENDSCALE` with "
                "`IRREVERS`) without `DIRECT`. It only splits directional end-points by the sign "
                "of the flow, so it is ignored, as Eclipse ignores it.",
                UserWarning,
                stacklevel=2,
            )

    if rock is None:
        try:
            stage_started = clock.perf_counter()
            rock = Rock.from_deck(
                deck_file,
                grid=grid,
                satfunc=satfunc,
                saturation_region=regions.saturation_region,
                interpolation_method=interpolation_method,
                dtype=dtype,
                endpoint_scaling=runspec.saturation_options.endpoint_scaling_enabled,
                scale_critical_saturations=runspec.saturation_options.scale_critical_saturations,
            )
            logger.info(
                "Loaded rock in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to load rock properties from deck file: {title!r}."
            ) from exc
    else:
        rock = rock.convert(deck_unit_system)

    if numerical_aquifers is not None:
        try:
            grid, rock, regions = numerical_aquifers.apply(grid=grid, rock=rock, regions=regions)
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to apply the numerical aquifers of deck file: {title!r}."
            ) from exc
        if runspec.equilibration_options.quiescent_start and any(
            cell.initial_pressure is not None
            for aquifer in numerical_aquifers.aquifers
            for cell in aquifer.cells
        ):
            warnings.warn(
                f"The deck {title!r} asks for a quiescent start (`EQLOPTS QUIESC`) and gives a "
                "numerical aquifer an initial pressure (`AQUNUM`). The flow that pressure drives "
                "at the start is stored as an imbalance and cancelled, so the aquifer would not "
                "move until the state changes. Leave the aquifer's pressure to equilibration, or "
                "drop `QUIESC`.",
                UserWarning,
                stacklevel=2,
            )
        logger.info(
            "Applied %d numerical aquifer(s) of %d cell(s).",
            len(numerical_aquifers.aquifers),
            len(numerical_aquifers.cells),
        )

    if initial_state is not None:
        initial_state = initial_state.convert(deck_unit_system)

    check_cell_counts(
        n_cells=grid.n_cells,
        regions=regions,
        rock=rock,
        initial_state=initial_state,
    )
    reservoir = Reservoir(grid=grid, rock=rock, regions=regions)

    resolved_salinity = (
        load_salinity(deck_file, n_cells=reservoir.n_cells, dtype=dtype)
        if salinity is None
        else resolve_salinity(salinity, n_cells=reservoir.n_cells, dtype=dtype)
    )

    if pvt is None:
        try:
            stage_started = clock.perf_counter()
            pvt = PVT.from_deck(
                deck_file,
                temperature=typing.cast(Temperature, temperature),
                interpolation_method=interpolation_method,
                warn_on_extrapolation=warn_on_extrapolation,
                phases=phases,
                salinity=resolved_salinity,
            )
            logger.info("Loaded PVT in %s.", format_duration(clock.perf_counter() - stage_started))
        except Exception as exc:
            raise CaseLoadError(f"Failed to load PVT tables from deck file: {title!r}.") from exc
    else:
        pvt = pvt.convert(deck_unit_system)

    fluid = BlackOil(pvt=pvt, satfunc=satfunc)

    if initial_state is None:
        try:
            stage_started = clock.perf_counter()
            if equilibrium is not None:
                equilibrium = equilibrium.convert(deck_unit_system)
            elif deck_file.has("EQUIL"):
                equilibrium = Equilibrium.from_deck(deck_file)

            initial_state, equilibrated_rock = initialize_state_and_rock(
                reservoir=reservoir,
                pvt=pvt,
                deck_file=deck_file,
                equilibrium=equilibrium,
                satfunc=satfunc,
                temperature=typing.cast(Temperature, temperature),
                hysteresis_enabled=hysteresis_enabled
                if hysteresis_enabled is not None
                else runspec.saturation_options.hysteresis_enabled,
                water_salinity=resolved_salinity,
                saturation_samples=saturation_samples,
                dtype=dtype,
                oil_presence_saturation=runspec.phase_options.oil_presence_saturation,
                gas_presence_saturation=runspec.phase_options.gas_presence_saturation,
                free_phase_saturation=runspec.phase_options.phase_appearance_tolerance,
                pressure_consistency_tolerance=runspec.phase_options.pressure_consistency_tolerance,
                phases=phases,
                capillary_effects_enabled=runspec.physics_options.capillary_effects_enabled,
            )
            if numerical_aquifers is not None:
                initial_state = numerical_aquifers.apply_initial_state(initial_state)
            if equilibrated_rock is not reservoir.rock:
                # `SWATINIT` scaled the capillary pressure curves, which the simulator must use
                rock = equilibrated_rock
                reservoir = Reservoir(grid=grid, rock=rock, regions=regions)
            logger.info(
                "Loaded state in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to initialize reservoir state from deck file: {title!r}."
            ) from exc

    if wells is None and deck_defines_wells(deck_file):
        try:
            stage_started = clock.perf_counter()
            wells = WellSystem.from_deck(
                deck_file,
                grid=grid,
                tubing_performance=tubing_performance,
            )
            logger.info(
                "Loaded wells in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(f"Failed to load wells from deck file: {title!r}.") from exc

    try:
        resolved_boundary_conditions = load_boundary_conditions(
            deck_file,
            grid,
            pvt=pvt,
            reservoir_pressure=compute_water_phase_pressure(reservoir, initial_state, satfunc),
        )
    except Exception as exc:
        raise CaseLoadError(
            f"Failed to load boundary conditions from deck file: {title!r}."
        ) from exc

    if boundary_conditions is not None:
        boundary_conditions = boundary_conditions.convert(deck_unit_system)
        resolved_boundary_conditions = (
            resolved_boundary_conditions.override(boundary_conditions)
            if resolved_boundary_conditions is not None
            else boundary_conditions
        )

    aquifer_water = None
    if numerical_aquifers is not None:
        volume_factor = get_conversion_factors(deck_unit_system, unit_system)["volume"]
        aquifer_water = {
            aquifer: volume * volume_factor
            for aquifer, volume in numerical_aquifers.get_initial_water_volumes(
                pore_volumes=reservoir.compute_pore_volumes(initial_state.pressure)
            ).items()
        }

    model = BlackOilModel(
        reservoir=reservoir,
        fluid=fluid,
        wells=wells,
        boundary_conditions=resolved_boundary_conditions,
        unit_system=unit_system,
    )

    if schedule is None:
        try:
            schedule = load_well_schedule(
                deck_file,
                compiled_at=compiled_at,
                unit_system=unit_system,
            )
            if load_summary:
                summary_schedule = load_summary_schedule(
                    deck_file,
                    compiled_at=compiled_at,
                    unit_system=unit_system,
                    aquifer_water=aquifer_water,
                )
                # Sorting is stable, so a vector is recorded before any well change at its time. It
                # reads the step that just ended, and a well that opens now has no rates yet.
                schedule = Schedule(
                    items=sorted(
                        [*summary_schedule.items, *schedule.items], key=get_item_start_time
                    )
                )
        except Exception as exc:
            raise CaseLoadError(f"Failed to load schedule from deck file: {title!r}.") from exc

    if wells is not None:
        try:
            check_vfp_references(well_system=wells, schedule=schedule)
        except ValidationError as exc:
            raise CaseLoadError(
                f"Invalid VFP table reference in deck file: {title!r}: {exc}"
            ) from exc

    start_date = runspec.start_date
    if start_date is None:
        start_date = deck_file.get(START)
        if start_date is not None:
            runspec = attrs.evolve(runspec, start_date=start_date)

    try:
        time_targets = build_time_targets(
            deck_file,
            list(extra_time_targets),
            start_date=start_date,
            unit_system=unit_system,
        )
    except Exception as exc:
        raise CaseLoadError(f"Failed to load time targets from deck file: {title!r}.") from exc

    case = SimulationCase(
        title=title,
        model=compile_model(
            model,
            horizontal_tolerance=horizontal_tolerance,
            intersection_method=intersection_method,
            search_radius=search_radius,
            dtype=dtype,
        ),
        initial_state=initial_state.convert(unit_system),
        runspec=runspec,
        schedule=schedule,
        time_targets=time_targets,
        summary=summary if summary is not None else SummaryReport(),
        salinity=resolved_salinity,
        hysteresis=hysteresis,
        output_dtype=np.dtype(output_dtype) if output_dtype is not None else get_dtype(),
        source_model=model,
    )
    try:
        case.sync_timer()
    except Exception as exc:
        raise CaseLoadError(
            f"Failed to set up the timer's time targets for deck file: {title!r}."
        ) from exc

    logger.info(
        "Loaded case %r: %d cells, %d active, %d wells, %s units.",
        title,
        grid.n_cells,
        int(np.count_nonzero(grid.cell_statuses != int(CellStatus.INACTIVE)))
        if grid.cell_statuses is not None
        else grid.n_cells,
        len(case.model.wells.names) if case.model.wells else 0,
        unit_system.name,
    )
    return case
