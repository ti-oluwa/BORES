"""A black-oil simulation case: a model, its initial state, and everything needed to run it."""

import typing
import warnings
from pathlib import Path

import attrs
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.blackoil.compile import CompiledBlackOilModel
from bores.blackoil.model import BlackOilModel
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.satfunc.curves import DEFAULT_CURVE_INTERPOLATION, CurveInterpolation
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import MinimumRelPerm
from bores.constants import c
from bores.deck.file import DeckFile
from bores.deck.support import KeywordStrictness
from bores.errors import CaseValidationError, ValidationError
from bores.grids.base import Grid
from bores.grids.factories.corner_point import InvertedCellPolicy
from bores.precision import Precision, get_output_precision
from bores.reservoir.boundary.conditions import BoundaryConditions
from bores.reservoir.equilibrium.regions import Equilibrium
from bores.reservoir.regions import Regions
from bores.reservoir.rock.model import Rock
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.reservoir.temperature import Temperature
from bores.schedule.base import Schedule
from bores.schedule.summary import SummaryReport
from bores.simulation.case.disable import check_disabled, strip_disabled
from bores.simulation.case.workspace import SimulationWorkspace, build_simulation_workspace
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.disable import DisabledComponents
from bores.timestep import TimeTargets, TimeTargetSource
from bores.types import (
    Boolean,
    CellArray,
    GridIntersectionMethod,
    Integer,
    InterpolationMethod,
    Number,
    PathOrStr,
    PVTExtrapolation,
    Spacing,
    TextOrPath,
    UnitSystem,
)
from bores.updates import UNSET, Change, Unset, collect_changes, rebuild, resolve_changes
from bores.validation import ValidationReport, validator
from bores.wells.model import TubingPerformance, WellSystem
from bores.wells.resolution.validation import validate_well_resolution

if typing.TYPE_CHECKING:
    from bores.outputs.restart import RestartPoint
    from bores.outputs.run import OutputRequest
    from bores.simulation.case.checkpoint import RunCheckpoint
    from bores.simulation.case.restart import RestartStart
    from bores.simulation.case.results import RunSummary, RunUpdate, YieldStates
    from bores.simulation.control import RunHandle
    from bores.simulation.monitoring.displays import Display
    from bores.simulation.monitoring.metrics import Metric
    from bores.simulation.monitoring.observers import RunObserver
    from bores.simulation.monitoring.reports import StepReport
    from bores.simulation.runspec.options.newton import NewtonOptions
    from bores.wells.runtime.compile import CompiledWellSystem

__all__ = ["SimulationCase"]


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
    
    Its wells are what a run reads to give its states their well states.
    `None` for a case built from a compiled model alone, whose states then carry no well information.
    """

    output_precision: Precision = attrs.field(factory=get_output_precision, converter=Precision)
    """
    The precision of the arrays in the states a run yields, `get_output_precision()` (double
    unless set) if not given. Anything `Precision` is made from is taken. It never reaches the
    solve, which is always double precision: single only halves the memory of the states kept.
    """

    deck_path: Path | None = attrs.field(default=None, repr=False, eq=False)
    """The `DATA` file the case was loaded from, which the reports of a run name. `None` for a case
    that was not loaded from a file."""

    load_messages: tuple[str, ...] = attrs.field(default=(), repr=False, eq=False)
    """The warnings of loading the case from a deck, which the reports of a run hold."""

    restart: "RestartStart | None" = attrs.field(default=None, repr=False, eq=False)
    """Where the case starts from, if it starts from a step of a restart file (`load_case` with
    `restart=`, or a deck with `RESTART`): its run begins at that date, with the schedule up to it
    applied. `initial_state` is then the state of the step."""

    _workspace: SimulationWorkspace | None = attrs.field(default=None, init=False, repr=False)

    _has_run: Boolean = attrs.field(default=False, init=False, repr=False, eq=False)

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
        self._resolve_phases()

    def _resolve_phases(self) -> None:
        """
        Fills in `runspec.phases` from the PVT tables if it has none, and otherwise checks the
        phases given against them.

        :raises CaseValidationError: If the phases given declare what the tables cannot provide.
        """
        pvt = self.model.fluid.pvt
        phases = self.runspec.phases
        if phases is None:
            runspec = attrs.evolve(self.runspec, phases=pvt.infer_phases())
            object.__setattr__(self, "runspec", runspec)
            return

        problems = pvt.check_phases(phases)
        if problems:
            raise CaseValidationError(
                "`runspec.phases` contradicts the PVT tables. " + " ".join(problems)
            )

        if (
            phases.oil
            and phases.gas
            and not phases.dissolved_gas_in_oil
            and np.any(self.initial_state.solution_gor > 0)
        ):
            warnings.warn(
                "The initial state has gas dissolved in the oil, but "
                "`runspec.phases.dissolved_gas_in_oil` is False, so the run leaves that gas out. "
                "Set it to True, or leave `phases` unset to have it inferred.",
                UserWarning,
                stacklevel=3,
            )

    def __getstate__(self) -> dict[str, typing.Any]:
        """
        What a pickle of the case has: every field but the workspace, which can be larger than all
        the rest and is built again when it is asked for.
        """
        state = {field.name: getattr(self, field.name) for field in attrs.fields(type(self))}
        state["_workspace"] = None
        return state

    def __setstate__(self, state: typing.Mapping[str, typing.Any]) -> None:
        for name, value in state.items():
            object.__setattr__(self, name, value)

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
        problems = check_disabled(case=self)
        for problem in problems:
            report.error(source=self, message=problem)
        if not problems:
            self._check_wells_resolve(report)

        n_cells = self.model.reservoir.n_cells
        if self.initial_state.pressure.shape == (n_cells,):
            return
        report.error(
            source=self,
            message=f"The initial state has {self.initial_state.pressure.shape[0]} cell(s) but the "
            f"reservoir has {n_cells}.",
        )

    def _check_wells_resolve(self, report: ValidationReport) -> None:
        """
        Reports the first well the run could not solve, such as one with no tubing model while
        `connection_pressure_mode` is `HYDRAULIC`, so that it is known before the run starts.

        :param report: Report to add findings to.
        """
        case = self
        wells = case.model.wells
        if wells is None:
            return
        if not case.runspec.disabled.is_empty:
            # Disabling writes the compiled wells, so it is given a copy
            case = strip_disabled(
                case=attrs.evolve(case, model=case.model._replace(wells=wells.copy_mutable()))
            )
            wells = typing.cast("CompiledWellSystem", case.model.wells)

        source = case.source_model.wells if case.source_model is not None else None
        names = tuple(wells.names)
        try:
            validate_well_resolution(
                compiled_system=wells,
                get_tubing_performance=lambda row: (
                    None if source is None else source.get_tubing_performance(names[row])
                ),
                options=case.runspec.well_solve,
            )
        except ValidationError as exc:
            report.error(source=self, message=str(exc))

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
    def has_run(self) -> Boolean:
        """
        Whether a run of the case has started. Its summary holds what that run recorded, so the case
        cannot be run again. `update` gives a copy that can.

        :returns: `True` from the start of the first run on.
        """
        return self._has_run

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
        profile: "Boolean | None" = None,
        handle: "RunHandle | None" = None,
        restart: "RunCheckpoint | RestartPoint | PathOrStr | None" = None,
        outputs: "OutputRequest" = None,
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
        profile: "Boolean | None" = None,
        handle: "RunHandle | None" = None,
        restart: "RunCheckpoint | RestartPoint | PathOrStr | None" = None,
        outputs: "OutputRequest" = None,
    ) -> "typing.Generator[RunUpdate, None, None]": ...
    @typing.overload
    def run(
        self,
        *,
        yield_states: "typing.Collection[int] | typing.Callable[[StepReport], Boolean]",
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        profile: "Boolean | None" = None,
        handle: "RunHandle | None" = None,
        restart: "RunCheckpoint | RestartPoint | PathOrStr | None" = None,
        outputs: "OutputRequest" = None,
    ) -> "typing.Generator[RunUpdate, None, None]": ...
    @typing.overload
    def run(
        self,
        *,
        yield_states: "Boolean",
        newton_options: "NewtonOptions | None" = None,
        observers: "typing.Sequence[RunObserver]" = (),
        metrics: "typing.Sequence[Metric]" = (),
        display: "Display" = "none",
        every: "Integer" = 1,
        validate: "Boolean" = True,
        profile: "Boolean | None" = None,
        handle: "RunHandle | None" = None,
        restart: "RunCheckpoint | RestartPoint | PathOrStr | None" = None,
        outputs: "OutputRequest" = None,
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
        profile: "Boolean | None" = None,
        handle: "RunHandle | None" = None,
        restart: "RunCheckpoint | RestartPoint | PathOrStr | None" = None,
        outputs: "OutputRequest" = None,
    ) -> "typing.Generator[RunUpdate | RunSummary, None, None]":
        """
        Runs the case to the end of its timer with the fully implicit solver, yielding progress.

        The case's summary report is filled, so a case is run once. `case.update(...)`, with any
        change, gives a copy to run again. The timer and the wells are left as they are: the run
        works on its own.

        :param yield_states: Whether, and when, to build model states. `False` (the default) builds
            none and yields the `RunSummary` after every accepted step. `True` yields a `RunUpdate`
            (state and summary) for the initial state, at every `output_frequency`-th accepted
            step, at the report times and at the end. A collection of accepted step numbers, such
            as `{0, 10, 50}` with 0 for the initial state, or a predicate of the accepted step's
            `StepReport`, such as `lambda report: report.time >= 365` (days), yields a `RunUpdate`
            at the steps chosen and at the last one; `output_frequency` and the report times do not apply to them.
        :param newton_options: Newton options that take the place of `runspec.newton_options` for
            this run. `None` (the default) uses the case's.
        :param observers: `RunObserver`s told of the start of the run, of every accepted and every
            cut step and of the end. One that raises is logged and dropped, and the run goes on.
            None by default.
        :param metrics: `Metric`s evaluated at accepted steps, each as often as its `every` says,
            and handed to the observers in `StepReport.metrics`. One that raises is recorded as
            `NaN`. None by default.
        :param display: How to show progress: `"panel"` for a live terminal panel, `"bar"` for a
            progress bar, `"log"` for a line per step in the log, or `"none"` (the default).
        :param every: Accepted steps between two refreshes of the panel or two lines of the log, 1
            by default. The bar ignores it.
        :param validate: Whether to check the case with `validate` before it runs. `True` by
            default. Turn it off for a case that is already known to be valid.
        :param profile: Whether the run times its phases and counts its work (`RunSummary.profile`,
            `StepReport.profile`). `None` (the default) takes `output_options.profile` of the run
            spec, which the environment variable `BORES_PROFILE` sets (on without it).
        :param handle: The `RunHandle` of the run, to stop it from another thread or by its id. It
            serves one run, and its id must differ from that of every run going. `None` (the
            default) makes one.
        :param restart: A checkpoint of an earlier run of this case to continue it, or a restart
            file (its path, or a `RestartPoint(path, step)`) to start from. See `run_case`.
        :param outputs: The summary files to write while the run goes, a row for each accepted
            step (an `OutputPlan`, a directory or `True`, see `run_case`). `None` (the default)
            writes none. A write that fails does not
            stop the run: it is listed in `RunSummary.output_errors`.
        :returns: A generator that runs the case as it is iterated over. What it yields follows
            from `yield_states`: `RunSummary` for `False`, `RunUpdate` for `True`, `RunUpdate` for
            a collection or a predicate, and one or the other for a `bool` known only at run time.
            The summary is one object, updated in place, so it is final after the last item.
        :raises SimulationCaseError: If the run fails, such as when a step cannot be solved at the
            smallest step the timer allows or a schedule action raises. Its `summary` is what the
            run did until then, and its `__cause__` the error that broke it. Observers get that
            error.
        :raises CaseValidationError: If `validate` is set and the case is not valid, if it has no
            timer, or if it was run before.
        :raises ValidationError: If an observer has none of the hooks of a `RunObserver`, `display`
            is not one of the names above, two metrics share a name, `handle` was used already, or
            a run with its id is going.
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
            profile=profile,
            handle=handle,
            restart=restart,
            outputs=outputs,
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
        output_precision: Change[Precision | npt.DTypeLike] | Unset = UNSET,
        deck_path: Change[Path | None] | Unset = UNSET,
        load_messages: Change[tuple[str, ...]] | Unset = UNSET,
        restart: Change["RestartStart | None"] | Unset = UNSET,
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
            # Whoever tunes the timer of one case does not mean the other
            resolved["runspec"] = attrs.evolve(new_runspec, timer=attrs.evolve(timer))
        return rebuild(self, resolved)

    def disable(
        self,
        *,
        wells: "Boolean | str | typing.Collection[str]" = False,
        connections: "Boolean | typing.Mapping[str, Boolean | Integer | typing.Collection[Integer]]" = False,
        schedule: "Boolean | str | typing.Collection[str]" = False,
        aquifers: "Boolean | str | typing.Collection[str]" = False,
        boundaries: "Boolean | str | typing.Collection[str]" = False,
    ) -> Self:
        """
        Returns a copy of the case that leaves parts out of its run, as if it had been built
        without them. Each argument is `True` (all of it), or the names of what to leave out. What
        the case already disables stays disabled.

        ```python
        case = case.disable(wells="INJ", aquifers=True)
        case = case.disable(connections={"PROD": [1, 2]}, boundaries=["constant_flux"])
        ```

        :param wells: Wells to switch off. They flow nothing, and no schedule item brings them back.
        :param connections: A mapping of a well name to the 1-based layers whose connections to
            shut, or `True` for all of its connections. The well stays on.
        :param schedule: Names of the schedule items to drop, or `True` for all. The report times
            stay.
        :param aquifers: Names of the aquifers to take out, or `True` for all.
        :param boundaries: Kinds of boundary condition to take out (`"aquifers"`,
            `"constant_pressure"`, `"constant_flux"`, `"productivity_index"`), or `True` for all.
        :returns: The new case.
        :raises ValidationError: If a name or a kind is not one the case has. The error lists the
            valid ones.
        """
        addition = DisabledComponents(
            wells=wells,
            connections=connections,
            schedule=schedule,
            aquifers=aquifers,
            boundaries=boundaries,
        )
        if addition.is_empty:
            raise ValidationError(
                "Choose what to disable: `wells`, `connections`, `schedule`, `aquifers` or "
                "`boundaries`."
            )
        changed = self.update(
            runspec=lambda runspec: runspec.update(
                disabled=lambda current: current.merge(addition)
            )
        )
        problems = check_disabled(case=changed)
        if problems:
            raise ValidationError(" ".join(problems))
        return changed

    def build_workspace(self, *, diagnostics: Boolean = False) -> SimulationWorkspace:
        """
        Builds a workspace for the case, which a run takes its buffers from.

        :param diagnostics: Whether to build the mobility and transmissibility caches of the
            initial state, which the solver does not read. They are `None` without it.
        :returns: The workspace.
        """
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
            diagnostics=diagnostics,
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile | TextOrPath,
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
        curve_interpolation: CurveInterpolation = DEFAULT_CURVE_INTERPOLATION,
        warn_on_extrapolation: bool = False,
        horizontal_tolerance: Number | None = None,
        intersection_method: GridIntersectionMethod = "aabb",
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
        pvt_extrapolation: PVTExtrapolation = "linear",
        boundary_conditions: BoundaryConditions | None = None,
        salinity: Number | CellArray | None = None,
        hysteresis: Hysteresis | None = None,
        unit_system: UnitSystem | None = None,
        on_inverted_cells: InvertedCellPolicy | str = InvertedCellPolicy.RAISE,
        extra_time_targets: typing.Iterable[TimeTargetSource] = (),
        output_precision: Precision | npt.DTypeLike | None = None,
        strictness: KeywordStrictness = "high",
    ) -> Self:
        """
        Loads a `SimulationCase` from a deck.

        :param deck_file: The deck to load from: a `DeckFile`, or what one is made from (the path
            of its `DATA` file, or deck text), as `load_case` takes it.
        :param title: A label for the case. The deck's `TITLE` is used if not given. Required
            when the deck has no `TITLE`.
        :param tubing_performance: What relates each well's BHP to its THP: a `WellBoreModel` or
            `VFPTables` for every well, or a per-well mapping of them. Omit if nothing in the
            deck needs one; the deck's own `VFPPROD`/`VFPINJ` tables are then used if it has
            any. See `WellSystem.from_deck`.
        :param temperature: Reservoir temperature, either a `Temperature` or
            a constant value in the deck's own unit system.
        :param mixing_rule: Three-phase relative permeability mixing rule for `SatFunc.from_deck`, `eclipse_rule` (or `baker_linear_rule` with a hysteresis model other than Carlson's) when not given.
        :param compiled_at: The point on the schedule clock this case's
            model reflects. Forwarded to `bores.wells.deck.load_well_schedule`.
            Only schedule events strictly after this remain as actions.
        :param load_summary: Whether to add summary-vector recording items
            from the deck's `SUMMARY` section to the schedule.
        :param spacing: Saturation-function table grid spacing passed to `SatFunc.from_deck`.
        :param curve_interpolation: How the saturation-function curves are interpolated between the
            tables' points, `"linear"` for the straight segments of the tables or `"smooth"` for a
            monotone cubic through them. Passed to `SatFunc.from_deck`.
        :param warn_on_extrapolation: Whether PVT table extrapolation logs warnings.
            Forwarded to `PVT.from_deck`.
        :param horizontal_tolerance: Optional horizontal tolerance for well-grid intersection.
            Forwarded to `compile_model`.
        :param intersection_method: Well-grid intersection strategy passed to `compile_model`.
        :param grid: The grid to use in place of the deck's. Everything read from the deck that has one
            value per cell (rock properties, regions, the initial state) must have the same number of
            cells and the same cell ordering as this grid. Converted to the deck's unit system.
        :param regions: The region assignments to use in place of the deck's. Each array must have one
            entry per grid cell.
        :param satfunc: The saturation functions to use in place of the deck's. `mixing_rule`, `spacing`, `curve_interpolation`,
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
        :param pvt_extrapolation: What the linear PVT tables do outside their pressures, see
            `load_case`.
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
        :param output_precision: Precision of the arrays in the states a run yields, double or
            single. Defaults to `get_output_precision()`. Everything is loaded and solved in
            `float64` whatever it is.
        :param strictness: What to do about deck keywords that are not supported and
            would change the results if they were. `"high"` stops the load and names all of them
            at once, `"low"` warns instead and goes on. Partly supported and unknown keywords are
            warned about either way. See `bores.deck.support.describe_keyword_support`.
        :returns: The loaded `SimulationCase`.
        :raises UnsupportedKeywordError: If `strictness` is `"high"` and the deck holds a
            keyword that is not supported and would change the results.
        """
        if saturation_samples is None:
            saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES
        from bores.simulation.case.deck import load_case

        case = load_case(
            deck_file,
            title=title,
            tubing_performance=tubing_performance,
            temperature=temperature,
            mixing_rule=mixing_rule,
            compiled_at=compiled_at,
            load_summary=load_summary,
            spacing=spacing,
            curve_interpolation=curve_interpolation,
            warn_on_extrapolation=warn_on_extrapolation,
            horizontal_tolerance=horizontal_tolerance,
            intersection_method=intersection_method,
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
            pvt_extrapolation=pvt_extrapolation,
            boundary_conditions=boundary_conditions,
            salinity=salinity,
            hysteresis=hysteresis,
            unit_system=unit_system,
            on_inverted_cells=on_inverted_cells,
            extra_time_targets=extra_time_targets,
            output_precision=output_precision,
            strictness=strictness,
        )
        return typing.cast(Self, case)
