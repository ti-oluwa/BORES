"""Building a `SimulationCase` from a deck, with the checks of what the deck has to give."""

import functools
import logging
import os
import time as clock
import typing
import warnings

import attrs
import numpy as np
import numpy.typing as npt

from bores.blackoil.compile import CompiledBlackOilModel, compile_model
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.model import BlackOilModel
from bores.blackoil.pvt.regions import OIL_PVT_KEYWORDS, PVT, pvt_requirements
from bores.blackoil.satfunc.curves import DEFAULT_CURVE_INTERPOLATION, CurveInterpolation
from bores.blackoil.satfunc.regions import SATFUNC_KEYWORDS, SatFunc, deck_mixing_rule_name
from bores.blackoil.satfunc.relperm.tables import MinimumRelPerm
from bores.constants import c
from bores.deck.dimensions import warn_deck_dimensions
from bores.deck.file import DeckFile
from bores.deck.keywords.runspec import START
from bores.deck.phases import declares_phases, read_deck_phases
from bores.deck.precheck import find_missing
from bores.deck.support import KeywordStrictness, check_keyword_support
from bores.errors import BORESError, CaseLoadError, ValidationError
from bores.grids.base import CellStatus, Grid
from bores.grids.factories.corner_point import InvertedCellPolicy
from bores.grids.io.grdecl import grid_geometry_requirements
from bores.initialization import (
    compute_water_phase_pressure,
    describe_phases,
    initial_state_needs_equilibration,
    initialize_state_and_rock,
    missing_initial_state_arrays,
)
from bores.logs.capture import capture_messages
from bores.outputs.restart import RestartFile, RestartPoint
from bores.outputs.units import FileQuantity, to_file_factor
from bores.precision import Precision, get_output_precision
from bores.reservoir.boundary.aquifers.numerical import NumericalAquifers
from bores.reservoir.boundary.conditions import BoundaryConditions
from bores.reservoir.boundary.deck import load_boundary_conditions
from bores.reservoir.deck import load_summary_quantities as load_reservoir_summary_quantities
from bores.reservoir.equilibrium.regions import Equilibrium
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import Regions
from bores.reservoir.rock.model import ROCK_POROSITY_KEYWORDS, ROCK_REQUIRED_KEYWORDS, Rock
from bores.reservoir.salinity import load_salinity, resolve_salinity
from bores.reservoir.schedule import load_region_multiplier_schedule, load_source_schedule
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.reservoir.temperature import TEMPERATURE_KEYWORDS, Temperature
from bores.schedule.base import Schedule
from bores.schedule.summary import Summary, SummaryReport, build_summary_schedule
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.memory import LoadMemoryGuard
from bores.simulation.case.restart import load_restart_state, start_from_restart
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.deck import load_run_spec
from bores.simulation.runspec.options.memory import MemoryOptions
from bores.simulation.runspec.schedule import load_solver_schedule
from bores.timestep import TimeTargetSource, build_time_targets
from bores.timestep.deck import load_summary_quantities as load_timestep_summary_quantities
from bores.timestep.deck import load_timer_schedule
from bores.types import (
    Boolean,
    CellArray,
    GridIntersectionMethod,
    IntCellArray,
    Integer,
    InterpolationMethod,
    Number,
    P,
    PathOrStr,
    Phases,
    PVTExtrapolation,
    Spacing,
    TextOrPath,
    UnitSystem,
)
from bores.units import get_conversion_factors
from bores.utils import format_duration
from bores.wells.deck import (
    deck_defines_wells,
    find_well_keyword_problem,
    get_item_start_time,
    load_well_schedule,
)
from bores.wells.deck import load_summary_quantities as load_well_summary_quantities
from bores.wells.model import TubingPerformance, WellSystem
from bores.wells.schedule import check_thp_references, check_vfp_references

__all__ = ["check_cell_counts", "check_deck_requirements", "load_case", "load_summary_schedule"]

logger = logging.getLogger(__name__)

R = typing.TypeVar("R", bound=SimulationCase)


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


def get_initial_water_formation_volume_factors(
    *,
    pvt: PVT,
    pvt_region: IntCellArray | None,
    state: ReservoirState,
    salinity: CellArray | None,
    cells: IntCellArray,
    n_cells: Integer,
) -> CellArray:
    """
    Reads the water formation volume factor at the initial pressure of the given cells.

    :param pvt: The PVT regions, in the unit system of `state`.
    :param pvt_region: Shape `(n_cells,)` PVT region of every cell, or `None` for region 1.
    :param state: The initial state.
    :param salinity: Water salinity, per cell or one value, or `None` for the tables' default.
    :param cells: The cells to read.
    :param n_cells: Number of cells in the grid.
    :returns: Shape `(n_cells,)` factor, 1 in the cells that were not asked for.
    """
    factors = np.ones(n_cells, dtype=np.float64)
    regions = np.ones(n_cells, dtype=np.int64) if pvt_region is None else np.asarray(pvt_region)
    pressure = np.asarray(state.pressure)
    temperature = np.asarray(state.temperature)
    salinities = None if salinity is None else np.asarray(salinity)
    for number in np.unique(regions[cells]):
        water = pvt.region(int(number)).tables.water
        if water is None:
            continue
        picked = cells[regions[cells] == number]
        picked_salinity = (
            salinities[picked] if salinities is not None and salinities.ndim else salinities
        )
        factors[picked] = water.formation_volume_factor(
            pressure[picked], temperature[picked], salinity=picked_salinity
        )
    return factors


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

    if needs_equilibrium and not deck_file.has("EQUIL"):
        missing_arrays = missing_initial_state_arrays(deck_file, phases=phases)
        problems.append(
            f"initial state: the {describe_phases(phases)} model needs `EQUIL` or explicit arrays "
            "in `SOLUTION` for the whole state, and the deck lacks " + "; ".join(missing_arrays)
        )
    if needs_wells:
        well_problem = find_well_keyword_problem(deck_file)
        if well_problem is not None:
            problems.append(f"wells: {well_problem.rstrip('.')}")

    for entry in find_missing(deck_file, all_of=all_of, any_of=any_of):
        problems.append(f"{stage_of[entry]}: {entry}")

    unread = [f"`{name}`" for name in ("GSF", "WSF") if deck_file.has(name)]
    if needs_satfunc and unread and not deck_file.has_any(*SATFUNC_KEYWORDS):
        problems.append(
            f"saturation functions: the deck gives them as {' and '.join(unread)}, which are not "
            "read; write the same curves as `SGFN` with `SWFN`, or as `SGWFN`"
        )

    if problems:
        raise CaseLoadError(
            f"The deck for case {title!r} is missing what is needed to load it: "
            + "; ".join(problems)
            + ". Supply the component to `load_case` directly, or add the keyword to the deck."
        )


def find_deck_restart(deck_file: DeckFile) -> RestartPoint | None:
    """
    Finds the restart file and report step a deck's `RESTART` record names. The file is looked for
    beside the deck, or where the record's path leads from there: the unified file first and then
    that of the one report step.

    :param deck_file: The deck.
    :returns: The step, `None` for a deck without `RESTART`.
    :raises CaseLoadError: If there is no such file, or the deck was not read from a file.
    """
    if not deck_file.has("RESTART"):
        return None

    record = deck_file.get("RESTART")
    assert record is not None
    root, step = record["root_name"], record["report_step"]
    if deck_file.path is None:
        raise CaseLoadError(
            f"The deck restarts from {root!r}, which is looked for beside the deck, but the deck "
            "was not read from a file. Pass `restart=` to `load_case`."
        )

    base = deck_file.path.parent / root
    names = [
        f"{base.name}{suffix}"
        for suffix in (".UNRST", ".FUNRST", f".X{step:04d}", f".F{step:04d}")
    ]
    for name in names:
        for candidate in (base.parent / name, base.parent / name.upper()):
            if candidate.is_file():
                return RestartPoint(candidate, step)

    raise CaseLoadError(
        f"The deck restarts from {root!r}, but none of {', '.join(names)} is in "
        f"{str(base.parent)!r}."
    )


UNIT_LABELS = {
    UnitSystem.FIELD: ("ft3", "lb/ft3", "psia", "F"),
    UnitSystem.METRIC: ("m3", "kg/m3", "bar", "C"),
    UnitSystem.LAB: ("cm3", "g/cm3", "atm", "C"),
    UnitSystem.SI: ("m3", "kg/m3", "Pa", "K"),
}
"""The labels of volume, density, pressure and temperature in each unit system."""


def log_co2_storage(case: SimulationCase) -> None:
    """
    Logs the size of a CO2 storage model and the surface densities it computes with.

    :param case: The loaded case.
    """
    if not logger.isEnabledFor(logging.INFO) or case.source_model is None:
        return

    # The model's tables are in the units of the case, whatever those of the deck
    pvt = case.source_model.fluid.pvt
    unit_system = case.model.reservoir.unit_system
    volume, density, pressure, temperature = UNIT_LABELS[unit_system]
    pore_volumes = case.model.reservoir.pore_volumes
    statuses = case.model.reservoir.grid.cell_statuses
    if statuses is not None:
        pore_volumes = pore_volumes[statuses != int(CellStatus.INACTIVE)]

    factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
    logger.info("CO2 storage (`CO2STORE`) is enabled.")
    logger.info(
        "Active cells: %d, total pore volume: %.10g %s.",
        pore_volumes.size,
        float(pore_volumes.sum()),
        volume,
    )
    for number, region in sorted(pvt.regions.items()):
        logger.info(
            "PVT region %d: surface density of CO2 %.7g %s, of brine %.7g %s.",
            number,
            region.static.stock_tank_gas_density,
            density,
            region.static.stock_tank_water_density,
            density,
        )

    logger.info(
        "The surface densities are computed at the reference pressure (%.4g %s) and temperature "
        "(%.4g %s).",
        c.STANDARD_PRESSURE_PSI * factors["pressure"],
        pressure,
        c.STANDARD_TEMPERATURE_FAHRENHEIT * factors["temperature"] + factors["temperature_offset"],
        temperature,
    )


def count_from_restart(deck_file: DeckFile, *, restart: RestartPoint) -> DeckFile:
    """
    Gives a deck that restarts without `SKIPREST` with its `TSTEP` counting from the date of the
    restart, which is read from the restart file.

    :param deck_file: The deck.
    :param restart: The step the deck restarts from.
    :returns: The deck with those times. The deck itself if the file has no such step, which the
        read of the state then reports.
    :raises CaseLoadError: If the file cannot be read.
    """
    try:
        with RestartFile(restart.path) as file:
            groups = (
                np.arange(len(file))
                if restart.step is None
                else np.flatnonzero(file.sequences == restart.step)
            )
            if not groups.shape[0]:
                return deck_file

            time = file.times[groups[-1]]
            step = file.sequences[groups[-1]]
    except (OSError, BORESError) as exc:
        raise CaseLoadError(f"Failed to read the restart file: {exc}") from exc

    factor = to_file_factor(quantity=FileQuantity.TIME, unit_system=deck_file.unit_system)
    return deck_file.count_from_restart(time=time / factor, report_step=step)  # type: ignore[arg-type]


def keeps_load_messages(load: typing.Callable[P, R]) -> typing.Callable[P, R]:
    """Keeps the warnings of loading a case on the case, for the reports of its runs."""

    @functools.wraps(load)
    def load_and_keep(*args: P.args, **kwargs: P.kwargs) -> R:
        with capture_messages() as messages:
            case = load(*args, **kwargs)
        return attrs.evolve(case, load_messages=tuple(messages))

    return load_and_keep


@keeps_load_messages
def load_case(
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
    warn_on_extrapolation: Boolean = False,
    horizontal_tolerance: Number | None = None,
    intersection_method: GridIntersectionMethod = "aabb",
    grid: Grid | None = None,
    regions: Regions | None = None,
    satfunc: SatFunc | None = None,
    rock: Rock | None = None,
    pvt: PVT | None = None,
    equilibrium: Equilibrium | None = None,
    initial_state: ReservoirState | None = None,
    restart: RestartPoint | PathOrStr | None = None,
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
) -> SimulationCase:
    """
    Loads a full `SimulationCase` from a deck: grid, rock, fluid, initial
    state, wells, and schedule.

    :param deck_file: The deck to load from: a `DeckFile`, or what one is made from (the path of
        its `DATA` file, or the text of a deck, as a `str` or `bytes`). A `str` of one line is a
        path where a file exists there. It is read with `DeckFile`'s default encoding; make the
        `DeckFile` yourself to give another.
    :param title: A label for the case. The deck's `TITLE` is used if not given. Required when
        the deck has no `TITLE`.
    :param tubing_performance: What relates each well's BHP to its THP: a `WellBoreModel` or
        `VFPTables` for every well, or a per-well mapping of them. Omit if nothing in the deck
        needs one; the deck's own `VFPPROD`/`VFPINJ` tables are then used if it has any.
        See `WellSystem.from_deck`.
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
    :param restart: The restart file to start from, in place of the initial state the deck gives:
        the path of one, for its last report step, or a `RestartPoint(path, step)`. The file has
        to be of this grid, these active cells and phases and the case's unit system. The wells,
        the fluids and the schedule are the deck's, and a run applies the schedule up to the date
        of the step and goes on from there. A deck's own `RESTART` does the same, with the file
        beside the deck, and this takes its place. A restart file does not hold all that a
        checkpoint does, so the run is close to the uninterrupted one and not the same. Not
        allowed together with `initial_state`.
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
    :param pvt_extrapolation: What the linear PVT tables do outside their pressures:
        `"linear"` (default) continues them from their two end rows, `"hold"` keeps the end
        values.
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
    :param output_precision: Precision of the arrays in the states a run yields, double or
        single. Defaults to `get_output_precision()`. Everything is loaded and solved in `float64`
        whatever it is.
    :param boundary_conditions: Updates or overrides the boundary conditions
        loaded from the deck's `AQUCT`/`AQUFETP`/`AQUFLUX`/`AQUANCON` keywords.
        A region here replaces a same-named deck-loaded region, and a
        region with a new name is added; see `BoundaryConditions.override`.
        Converted to `unit_system` if given in a different one. If the
        deck defines no boundary conditions, this is used as-is.
    :param strictness: What to do about deck keywords that are not supported and would
        change the results if they were (`bores.deck.support.KEYWORD_SUPPORT`). `"high"` stops the
        load and names all of them at once, so a deck is never run with part of it silently
        dropped. `"low"` warns instead and goes on. Keywords that are only partly supported or not
        known are warned about either way. `describe_keyword_support` lists them all.
    :returns: The loaded `SimulationCase`.
    :raises MemoryLimitError: If loading the grid is expected to need more memory than
        `runspec.memory_options` (or its defaults) allows, or the process grows past it while
        the deck is loaded.
    :raises UnsupportedKeywordError: If `strictness` is `"high"` and the deck holds a
        keyword that is not supported and would change the results.
    :raises CaseLoadError: If the deck has no `TITLE` and no `title` is given, if an option is
        given that has no effect because the component it configures was supplied instead (see
        `satfunc`, `equilibrium`, `initial_state`, and `wells`), if a supplied component does not
        match the grid's cell count, or if any loading stage fails. For a failed stage, the
        original exception is chained as the cause.
    """
    if isinstance(deck_file, (str, bytes, os.PathLike)):
        try:
            deck_file = DeckFile(deck_file)
        except Exception as exc:
            raise CaseLoadError(f"Failed to read the deck: {exc}") from exc
    elif not isinstance(deck_file, DeckFile):
        raise CaseLoadError(
            f"`deck_file` must be a `DeckFile`, a path or deck text, not a "
            f"{type(deck_file).__name__}."
        )

    # A grid that cannot fit is refused before any of its arrays are made
    if grid is not None:
        cell_count = int(grid.n_cells)
    elif deck_file.dimensions is not None:
        dimensions = deck_file.dimensions
        cell_count = int(dimensions.nx * dimensions.ny * dimensions.nz)
    else:
        cell_count = 0
    memory_guard = LoadMemoryGuard.start(
        cell_count=cell_count,
        options=MemoryOptions() if runspec is None else runspec.memory_options,
    )

    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES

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
    if initial_state is not None and restart is not None:
        raise CaseLoadError(
            "`initial_state` and `restart` both give the state the run starts from. Give one."
        )
    if restart is None and initial_state is None:
        restart = find_deck_restart(deck_file)

    # Without `SKIPREST` the schedule of a restart deck is written from the restart on
    if restart is not None and deck_file.has("RESTART") and not deck_file.has("SKIPREST"):
        if not isinstance(restart, RestartPoint):
            restart = RestartPoint(restart)

        deck_file = count_from_restart(deck_file, restart=restart)
    if initial_state is not None and hysteresis_enabled is not None:
        raise CaseLoadError(
            "`hysteresis_enabled` only applies to an initial state computed from the deck. "
            "Build the `initial_state` given with the hysteresis tracking it needs instead."
        )

    try:
        phases = read_deck_phases(deck_file) if declares_phases(deck_file) else None
    except ValidationError as exc:
        raise CaseLoadError(f"Invalid phases in deck file: {title!r}: {exc}") from exc

    # Where nothing but the restart file gives the state, it is read in place of equilibration
    state_from_restart = (
        restart is not None
        and equilibrium is None
        and not deck_file.has("EQUIL")
        and initial_state_needs_equilibration(deck_file, phases=phases)
    )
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
        and not state_from_restart
        and initial_state_needs_equilibration(deck_file, phases=phases),
        needs_wells=wells is None,
    )
    warn_deck_dimensions(deck_file)
    check_keyword_support(deck_file, strictness=strictness, stacklevel=3)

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

    if phases is not None and phases.aqueous_slot == "oil":
        runspec = attrs.evolve(
            runspec, output_options=attrs.evolve(runspec.output_options, brine_as_oil=True)
        )

    if temperature is None:
        # Only the PVT tables and the initial state need a temperature.
        if pvt is None or initial_state is None:
            temperature = Temperature.from_deck(deck_file)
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

    if memory_guard is not None:
        memory_guard.check(stage="grid")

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

    if memory_guard is not None:
        memory_guard.check(stage="regions")

    if satfunc is None:
        try:
            stage_started = clock.perf_counter()
            satfunc = SatFunc.from_deck(
                deck_file,
                mixing_rule=mixing_rule,
                spacing=spacing,
                curve_interpolation=curve_interpolation,
                minimum_wetting_relperm=minimum_wetting_relperm,
                minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                include_capillary_pressure=include_capillary_pressure,
                allow_two_phase=allow_two_phase_satfunc,
                phases=phases,
            )
            logger.info(
                "Loaded satfunc in %s.", format_duration(clock.perf_counter() - stage_started)
            )
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to load saturation functions from deck file: {title!r}."
            ) from exc
    else:
        deck_rule = deck_mixing_rule_name(deck_file)
        if deck_rule is not None:
            logger.info(
                "The deck's three-phase oil model `%s` is overridden by the given saturation functions.",
                deck_rule,
            )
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
        load_salinity(deck_file, n_cells=reservoir.n_cells)
        if salinity is None
        else resolve_salinity(salinity, n_cells=reservoir.n_cells)
    )

    if pvt is None:
        try:
            stage_started = clock.perf_counter()
            pvt = PVT.from_deck(
                deck_file,
                temperature=typing.cast(Temperature, temperature),
                interpolation_method=interpolation_method,
                pvt_extrapolation=pvt_extrapolation,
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

    if state_from_restart:
        assert restart is not None
        try:
            initial_state, reservoir = load_restart_state(
                restart,
                reservoir=reservoir,
                pvt=pvt,
                satfunc=satfunc,
                temperature=typing.cast(Temperature, temperature),
                runspec=runspec,
                salinity=resolved_salinity,
            )
            rock = reservoir.rock
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to read the state of deck file {title!r} from its restart file: {exc}"
            ) from exc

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
                pore_volumes=reservoir.compute_pore_volumes(initial_state.pressure),
                water_formation_volume_factors=get_initial_water_formation_volume_factors(
                    pvt=pvt,
                    pvt_region=regions.pvt_region if regions is not None else None,
                    state=initial_state,
                    salinity=resolved_salinity,
                    cells=numerical_aquifers.cells,
                    n_cells=reservoir.n_cells,
                ),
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

            multiplier_items = load_region_multiplier_schedule(
                deck_file, regions=regions, unit_system=unit_system
            )
            source_items = load_source_schedule(
                deck_file, grid=reservoir.grid, unit_system=unit_system
            )
            # A `TUNING` after the start retunes the timer and the solver from its date
            tuning_items = (*load_timer_schedule(deck_file), *load_solver_schedule(deck_file))
            if multiplier_items or tuning_items or source_items:
                schedule = Schedule(
                    items=sorted(
                        [*schedule.items, *multiplier_items, *source_items, *tuning_items],
                        key=get_item_start_time,
                    )
                )
        except Exception as exc:
            raise CaseLoadError(f"Failed to load schedule from deck file: {title!r}.") from exc

    if wells is not None:
        try:
            check_vfp_references(well_system=wells, schedule=schedule)
            check_thp_references(well_system=wells, schedule=schedule)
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

    if memory_guard is not None:
        memory_guard.check(stage="initial state and wells")

    case = SimulationCase(
        title=title,
        model=compile_model(
            model,
            horizontal_tolerance=horizontal_tolerance,
            intersection_method=intersection_method,
        ),
        initial_state=initial_state.convert(unit_system),
        runspec=runspec,
        schedule=schedule,
        time_targets=time_targets,
        summary=summary if summary is not None else SummaryReport(),
        salinity=resolved_salinity,
        hysteresis=hysteresis,
        output_precision=(
            Precision(output_precision) if output_precision is not None else get_output_precision()
        ),
        source_model=model,
        deck_path=deck_file.path,
    )
    if restart is not None:
        try:
            case = start_from_restart(case, restart, equilibrated=not state_from_restart)
        except Exception as exc:
            raise CaseLoadError(
                f"Failed to start deck file {title!r} from its restart file: {exc}"
            ) from exc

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
    if case.runspec.phases is not None and case.runspec.phases.co2_storage:
        log_co2_storage(case)

    return case
