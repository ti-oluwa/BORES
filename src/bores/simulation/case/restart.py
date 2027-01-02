"""
What a case has to do with restart files: what a run gives to a group it writes
(`RestartGatherer`), and how a case starts from a step read back.

Starting takes three parts. `start_from_restart` gives a case the state, history and thresholds
of the step, before it runs. When it runs, `replay_schedule` applies every edit of the schedule up
to the step's date without taking time steps, and `restore_run_state` puts back the totals of the
wells and the aquifers.

A restart file does not hold all that a run holds (a checkpoint does), so a run started from one
is close to the uninterrupted run and not the same bit for bit. What a file lacks is warned by
name.
"""

import logging
import typing
import warnings

import attrs
import numpy as np

from bores.blackoil.caches.satfunc import compute_satfunc_cache
from bores.errors import ValidationError
from bores.initialization import initialize_reservoir_state
from bores.outputs.naming import to_file_text
from bores.outputs.restart import (
    RestartAquifers,
    RestartDetails,
    RestartPoint,
    RestartStep,
    build_threshold_pressure_matrix,
    read_restart,
)
from bores.reservoir.boundary.compile import CARTER_TRACY_AQUIFER_KIND
from bores.reservoir.rock.scaling.drainage import DrainageEndpoints
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.schedule.base import Firings, Schedule
from bores.schedule.events import TimeEvent
from bores.solvers.assembly.topology import build_active_mask
from bores.timestep.control import Time
from bores.types import (
    CellArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PathOrStr,
    Phases,
    TwoDimensions,
    UnitSystem,
)

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel
    from bores.blackoil.pvt.regions import PVT
    from bores.blackoil.satfunc.regions import SatFunc
    from bores.reservoir.model import Reservoir
    from bores.reservoir.rock.model import Rock
    from bores.reservoir.temperature import Temperature
    from bores.simulation.case.base import SimulationCase
    from bores.simulation.case.workspace import SimulationWorkspace
    from bores.simulation.runspec.base import RunSpec
    from bores.solvers.workspace import SolverWorkspace

__all__ = [
    "RestartGatherer",
    "RestartStart",
    "get_active_rows",
    "load_restart_state",
    "read_case_restart",
    "replay_schedule",
    "restore_run_state",
    "spread_restart_arrays",
    "start_from_restart",
]

logger = logging.getLogger(__name__)


@attrs.frozen(kw_only=True, slots=True)
class RestartStart:
    """Where a case starts from: the step of a restart file and the time it is at in the case."""

    step: RestartStep
    """The step that was read."""

    time: Number
    """The elapsed time of the step from the case's start date, in the case's time unit."""


def get_active_rows(*, reservoir: "Reservoir", runspec: "RunSpec") -> IntArray[OneDimension]:
    """
    Gives the cells the solver will solve for, which are those a restart file holds.

    :param reservoir: The reservoir of the case.
    :param runspec: Its run spec.
    :returns: The natural index of each active cell, ascending.
    """
    mask = build_active_mask(
        grid=reservoir.grid,
        reservoir=reservoir,
        minimum_pore_volume=runspec.physics_options.minimum_pore_volume,
    )
    return np.flatnonzero(mask)  # type: ignore[return-value]


def read_case_restart(
    point: RestartPoint | PathOrStr,
    *,
    reservoir: "Reservoir",
    runspec: "RunSpec",
) -> RestartStep:
    """
    Reads a step of a restart file for a model.

    :param point: The step, or the path of a file for its last step.
    :param reservoir: The reservoir of the model.
    :param runspec: The run spec of the model.
    :returns: The step.
    :raises ValidationError: If the model has no phases, or the file is not of this model.
    """
    if runspec.phases is None:
        raise ValidationError("The run spec has no `phases`, which a restart is checked against.")

    dimensions = reservoir.grid.dimensions  # type: ignore[attr-defined]
    return read_restart(
        point,
        unit_system=reservoir.unit_system,
        dimensions=(None if dimensions is None else (dimensions.nx, dimensions.ny, dimensions.nz)),
        active_cells=get_active_rows(reservoir=reservoir, runspec=runspec).shape[0],
        phases=runspec.phases,
    )


def spread_restart_arrays(
    *,
    step: RestartStep,
    rows: IntArray[OneDimension],
    n_cells: Integer,
    phases: Phases,
    base: ReservoirState | None = None,
) -> dict[str, CellArray]:
    """
    Lays the arrays of a step out over every cell of the grid, as the arguments of
    `initialize_reservoir_state`.

    :param step: The step.
    :param rows: The natural index of each active cell.
    :param n_cells: The number of cells of the grid.
    :param phases: The phases of the model.
    :param base: A state whose values the inactive cells keep. Without one they hold the median
        pressure and no saturation but that of water in a model without oil.
    :returns: The arrays by argument name.
    """
    arrays = step.arrays

    def spread(values: NumberArray[OneDimension], inactive: typing.Any) -> CellArray:
        full = np.empty(n_cells, dtype=np.float64)
        full[:] = inactive
        full[rows] = values
        return full  # type: ignore[return-value]

    pressure = arrays["PRESSURE"]
    zeros = np.zeros_like(pressure)
    water = np.clip(arrays["SWAT"], 0.0, 1.0) if "SWAT" in arrays else None
    gas = np.clip(arrays["SGAS"], 0.0, 1.0) if "SGAS" in arrays else None
    # The file holds all saturations but the last, which is what the others leave
    if water is None:
        water = zeros
    if gas is None:
        gas = 1.0 - water if phases.gas and not phases.oil else zeros

    # The numbers of the file are single precision, and their sum may round past 1
    gas = np.minimum(gas, 1.0 - water)
    fields = {
        "pressure": (pressure, None if base is None else base.pressure),
        "water_saturation": (water, None if base is None else base.water_saturation),
        "gas_saturation": (gas, None if base is None else base.gas_saturation),
        "solution_gor": (arrays.get("RS", zeros), None if base is None else base.solution_gor),
        "vaporized_oil_gas_ratio": (
            arrays.get("RV", zeros),
            None if base is None else base.vaporized_oil_gas_ratio,
        ),
    }
    if phases.dissolved_gas_in_water:
        fields["gas_solubility_in_water"] = (
            arrays["RSW"],
            None if base is None else base.gas_solubility_in_water,
        )
    if phases.vaporized_water:
        fields["vaporized_water_gas_ratio"] = (
            arrays["RVW"],
            None if base is None else base.vaporized_water_gas_ratio,
        )

    inactive = {
        "pressure": np.median(pressure),
        "water_saturation": 0.0 if phases.oil else 1.0,
    }
    return {
        name: spread(values, inactive.get(name, 0.0) if held is None else held)
        for name, (values, held) in fields.items()
    }


def build_restart_history(
    *, step: RestartStep, rows: IntArray[OneDimension], state: ReservoirState, phases: Phases
) -> Hysteresis:
    """
    Makes the saturation history of a state from what a step holds of it. What the step lacks
    starts at the state's saturations, and is warned by name.

    :param step: The step.
    :param rows: The natural index of each active cell.
    :param state: The state of the step over every cell.
    :param phases: The phases of the model.
    :returns: The history.
    """
    history = Hysteresis.from_saturation(
        water_saturation=state.water_saturation, gas_saturation=state.gas_saturation
    )
    arrays = dict(step.arrays)
    if "SWMIN" not in arrays and "SOMAX" in arrays:
        arrays["SWMIN"] = 1.0 - arrays["SOMAX"]  # type: ignore[assignment]

    kept: list[tuple[str, str, CellArray]] = []
    if phases.water:
        kept.extend((
            ("SWMAX", "maximum", history.max_water_saturation),
            ("SWMIN", "maximum", history.min_water_saturation),
            ("SWHYREV", "scanning", history.water_reversal_saturation),
            ("SWHYIMB", "scanning", history.water_imbibition_flag),  # type: ignore[arg-type]
        ))
    if phases.gas:
        kept.extend((
            ("SGMAX", "maximum", history.max_gas_saturation),
            ("SGMIN", "maximum", history.min_gas_saturation),
            ("SGHYREV", "scanning", history.gas_reversal_saturation),
            ("SGHYIMB", "scanning", history.gas_imbibition_flag),  # type: ignore[arg-type]
        ))

    missing: list[str] = []
    for keyword, _, target in kept:
        if keyword in arrays:
            values = arrays[keyword]
            target[rows] = values > 0.5 if target.dtype == np.bool_ else values
        else:
            missing.append(keyword)

    if missing:
        warnings.warn(
            f"The restart file lacks the saturation history {', '.join(missing)}, so hysteresis "
            "starts anew there from the saturations of the step, as if they had only just been "
            "reached.",
            UserWarning,
            stacklevel=3,
        )
    return history


def fill_default_thresholds(
    *, model: "CompiledBlackOilModel", step: RestartStep
) -> "CompiledBlackOilModel":
    """
    Gives the threshold pressures the deck defaulted the values the step holds for them. A
    defaulted one is worked out from the initial state, which a restarted run does not have.

    :param model: The model.
    :param step: The step.
    :returns: The model, with the thresholds filled in.
    """
    regions = model.reservoir.regions
    table = None if regions is None else regions.threshold_pressures
    if table is None or not np.isnan(table.pressures).any():
        return model

    matrix = step.threshold_pressures
    if matrix is None:
        warnings.warn(
            "The restart file has no `THRESHPR`, so the threshold pressures the deck defaults are "
            "worked out from the state of the restart and not from the initial state.",
            UserWarning,
            stacklevel=3,
        )
        return model

    table = table.convert(model.unit_system)
    pressures = np.array(table.pressures, dtype=np.float64)
    first, second = table.pair_keys >> 32, table.pair_keys & 0xFFFFFFFF
    known = np.isnan(pressures) & (second <= matrix.shape[0])
    pressures[known] = matrix[first[known] - 1, second[known] - 1]
    regions = attrs.evolve(regions, threshold_pressures=attrs.evolve(table, pressures=pressures))
    return model._replace(reservoir=model.reservoir.update(regions=regions))


def set_aquifer_initial_pressures(
    *, model: "CompiledBlackOilModel", step: RestartStep
) -> "CompiledBlackOilModel":
    """
    Gives the analytic aquifers the initial pressures the step states. A deck without `EQUIL`
    may default them, and the state of the restart is not the initial one.

    :param model: The model.
    :param step: The step.
    :returns: The model, with the pressures of the aquifers the step has.
    """
    boundary = model.boundary_conditions
    records = {record.number: record for record in step.aquifers}
    if boundary is None or not records:
        return model

    pressures = boundary.aquifers.initial_pressures.copy()
    sources = dict(boundary.aquifer_sources)
    for row, name in enumerate(boundary.aquifer_names):
        source = sources.get(name)
        record = None if source is None else records.get(source.condition.aquifer_id)  # type: ignore[arg-type]
        if source is None or record is None or source.condition.initial_pressure is None:
            continue

        pressures[row] += record.initial_pressure - source.condition.initial_pressure
        condition = attrs.evolve(source.condition, initial_pressure=record.initial_pressure)
        sources[name] = source._replace(condition=condition)

    return model._replace(
        boundary_conditions=boundary._replace(
            aquifers=boundary.aquifers._replace(initial_pressures=pressures),
            aquifer_sources=sources,
        )
    )


def warn_on_missing_records(*, model: "CompiledBlackOilModel", step: RestartStep) -> None:
    """
    Warns of the wells and aquifers of a model that a step says nothing of.

    :param model: The model.
    :param step: The step.
    """
    if model.wells is not None:
        found = {record.name for record in step.wells}
        missing = [name for name in model.wells.names if to_file_text(name)[:24] not in found]
        if missing:
            warnings.warn(
                f"The restart file has no record of the wells {', '.join(missing)}, so their "
                "totals start at 0.",
                UserWarning,
                stacklevel=3,
            )

    boundary = model.boundary_conditions
    if boundary is None:
        return

    numbers = {record.number for record in step.aquifers}
    missing = [
        name
        for name in boundary.aquifer_names
        if (source := boundary.aquifer_sources.get(name)) is None
        or source.condition.aquifer_id not in numbers
    ]
    if missing:
        warnings.warn(
            f"The restart file has no state of the aquifers {', '.join(missing)}, so they start "
            "to respond at the time of the restart, with no influx before it.",
            UserWarning,
            stacklevel=3,
        )


def start_from_restart(
    case: "SimulationCase",
    point: RestartPoint | PathOrStr,
    *,
    equilibrated: bool = True,
) -> "SimulationCase":
    """
    Gives a case that starts from a step of a restart file in place of its initial state. The
    wells, the schedule and the fluids stay the case's own.

    :param case: The case, whose run spec states a start date and phases.
    :param point: The step, or the path of a restart file for its last step.
    :param equilibrated: Whether the case's initial state and aquifers come from the deck's own
        initial data, and not from the step itself.
    :returns: The case. Running it applies the schedule up to the date of the step and goes on
        from there.
    :raises ValidationError: If the file is not of this model (see `read_restart`), the case has
        no start date, or the date of the step is not within the time the case runs.
    """
    runspec, model = case.runspec, case.model
    if runspec.start_date is None:
        raise ValidationError(
            "The case has no start date, so the date of a restart file cannot be placed in it."
        )

    step = read_case_restart(point, reservoir=model.reservoir, runspec=runspec)
    days = (step.date - runspec.start_date).total_seconds() / 86400.0
    time = Time(days=days, unit_system=model.unit_system)
    simulation_time = None if runspec.timer is None else runspec.timer.simulation_time
    if days < 0 or (simulation_time is not None and time >= simulation_time):
        raise ValidationError(
            f"Report step {step.point.step} of {str(step.point.path)!r} is at "
            f"{step.date:%d %b %Y}, which is not within the time the case runs from "
            f"{runspec.start_date:%d %b %Y}."
        )

    phases = runspec.phases
    assert phases is not None
    rows = get_active_rows(reservoir=model.reservoir, runspec=runspec)
    arrays = spread_restart_arrays(
        step=step,
        rows=rows,
        n_cells=model.reservoir.n_cells,
        phases=phases,
        base=case.initial_state,
    )
    state = build_restart_state(
        reservoir=model.reservoir,
        pvt=model.fluid.pvt,
        satfunc=model.fluid.satfunc,
        temperature=case.initial_state.temperature,
        runspec=runspec,
        salinity=case.salinity,
        arrays=arrays,
    )
    if runspec.saturation_options.hysteresis_enabled:
        state = attrs.evolve(
            state,
            hysteresis=build_restart_history(step=step, rows=rows, state=state, phases=phases),
        )

    model = fill_default_thresholds(model=model, step=step)
    if not equilibrated:
        model = set_aquifer_initial_pressures(model=model, step=step)

    warn_on_missing_records(model=model, step=step)
    if runspec.physics_options.freeze_saturation_pressure:
        warnings.warn(
            "Saturation pressures are frozen at those of the state of the restart, not those of "
            "the initial state, which a restart file does not hold.",
            UserWarning,
            stacklevel=2,
        )

    if runspec.equilibration_options.quiescent_start:
        # The imbalance of a state that has flowed is not one to cancel
        warnings.warn(
            "`QUIESC` is ignored for a restart: the imbalance it cancels is that of the initial "
            "state, which a restart file does not hold.",
            UserWarning,
            stacklevel=2,
        )
        runspec = attrs.evolve(
            runspec,
            equilibration_options=attrs.evolve(
                runspec.equilibration_options, quiescent_start=False
            ),
        )

    logger.info(
        "Starting from report step %s of %r (%s).",
        step.point.step,
        str(step.point.path),
        f"{step.date:%d %b %Y}",
    )
    return attrs.evolve(
        case,
        model=model,
        runspec=runspec,
        initial_state=state,
        hysteresis=None,
        restart=RestartStart(step=step, time=time),
    )


def load_restart_state(
    point: RestartPoint | PathOrStr,
    *,
    reservoir: "Reservoir",
    pvt: "PVT",
    satfunc: "SatFunc",
    temperature: "Temperature",
    runspec: "RunSpec",
    salinity: CellArray | None,
) -> tuple[ReservoirState, "Reservoir"]:
    """
    Builds the initial state of a deck that has no initial data of its own from a step of a
    restart file, and the reservoir with the capillary pressure curves the file holds (`PPCW`).

    :param point: The step, or the path of a restart file for its last step.
    :param reservoir: The reservoir, in the unit system of the file.
    :param pvt: The PVT tables.
    :param satfunc: The saturation functions.
    :param temperature: The temperature.
    :param runspec: The run spec.
    :param salinity: The water salinity of every cell, if the model has one.
    :returns: The state and the reservoir.
    """
    step = read_case_restart(point, reservoir=reservoir, runspec=runspec)
    phases = runspec.phases
    assert phases is not None
    rows = get_active_rows(reservoir=reservoir, runspec=runspec)
    if "PPCW" in step.arrays and reservoir.rock.initial_water_saturation is not None:
        reservoir = reservoir.update(
            rock=scale_rock_to_capillary_maximum(
                rock=reservoir.rock, rows=rows, maximum=step.arrays["PPCW"]
            )
        )

    arrays = spread_restart_arrays(step=step, rows=rows, n_cells=reservoir.n_cells, phases=phases)
    return (
        build_restart_state(
            reservoir=reservoir,
            pvt=pvt,
            satfunc=satfunc,
            temperature=temperature,
            runspec=runspec,
            salinity=salinity,
            arrays=arrays,
        ),
        reservoir,
    )


def scale_rock_to_capillary_maximum(
    *, rock: "Rock", rows: IntArray[OneDimension], maximum: NumberArray[OneDimension]
) -> "Rock":
    """
    Gives a rock whose oil-water capillary pressure curves reach what a restart file states, as
    `SWATINIT` had scaled them.

    :param rock: The rock.
    :param rows: The natural index of each active cell.
    :param maximum: The largest capillary pressure of each active cell's curve.
    :returns: The rock.
    """
    values = rock.drainage_endpoints or DrainageEndpoints(unit_system=rock.unit_system)
    current = values.maximum_oil_water_capillary_pressure
    scaled = (
        np.full(rock.porosity.shape[0], np.nan)
        if current is None
        else np.array(current, dtype=np.float64)
    )
    given = maximum > 0.0
    scaled[rows[given]] = maximum[given]
    return attrs.evolve(
        rock,
        drainage_endpoints=attrs.evolve(values, maximum_oil_water_capillary_pressure=scaled),
        endpoint_scaling=True,
    )


def build_restart_state(
    *,
    reservoir: "Reservoir",
    pvt: "PVT",
    satfunc: "SatFunc",
    temperature: "Temperature | CellArray",
    runspec: "RunSpec",
    salinity: CellArray | None,
    arrays: typing.Mapping[str, CellArray],
) -> ReservoirState:
    """
    Builds a state from arrays that give every field, with the rest worked out from them.

    :param reservoir: The reservoir.
    :param pvt: The PVT tables.
    :param satfunc: The saturation functions.
    :param temperature: The temperature, or that of every cell.
    :param runspec: The run spec.
    :param salinity: The water salinity of every cell, if the model has one.
    :param arrays: The arrays, by argument name of `initialize_reservoir_state`.
    :returns: The state.
    """
    # The saturation `SWATINIT` asks for is honoured by the curves already, not by this state
    reservoir = reservoir.update(rock=attrs.evolve(reservoir.rock, initial_water_saturation=None))
    options = runspec.phase_options
    return initialize_reservoir_state(
        reservoir,
        pvt,
        satfunc=satfunc,
        temperature=temperature,  # type: ignore[arg-type]
        water_salinity=salinity,
        phases=runspec.phases,  # type: ignore[arg-type]
        oil_presence_saturation=options.oil_presence_saturation,
        gas_presence_saturation=options.gas_presence_saturation,
        free_phase_saturation=options.phase_appearance_tolerance,
        pressure_consistency_tolerance=options.pressure_consistency_tolerance,
        capillary_effects_enabled=runspec.physics_options.capillary_effects_enabled,
        # A run solved this state, and `DRSDT` can leave its free gas and oil apart
        check_consistency=False,
        **arrays,  # type: ignore[arg-type]
    )


def replay_schedule(
    *,
    schedule: Schedule["CompiledBlackOilModel"],
    model: "CompiledBlackOilModel",
    until: Number,
    unit_system: UnitSystem,
    start_date: typing.Any,
    extra: typing.Mapping[str, object],
    firings: Firings,
) -> None:
    """
    Applies every edit the schedule makes at a fixed time up to one time, in order, without
    taking a time step. Actions that only record and `EndRun` are left out. An event that
    depends on the state is not looked at: the run checks it from `until` on.

    :param schedule: The schedule.
    :param model: The model, edited in place.
    :param until: The elapsed time to apply the edits up to, that time included.
    :param unit_system: The unit system of the times.
    :param start_date: The date of time 0.
    :param extra: What the actions read of the run.
    :param firings: The run's record of firings.
    """
    items = [
        item
        for item in schedule.items
        if isinstance(item.event, TimeEvent)
        and item.event.at <= until
        and getattr(item.action, "edits_model", True)
    ]
    past: Schedule[CompiledBlackOilModel] = Schedule(items=items)
    previous: Number | None = None
    for at in sorted({item.event.at for item in items}):  # type: ignore[attr-defined]
        past.advance(
            model,
            time=at,
            previous_time=previous,
            unit_system=unit_system,
            start_date=start_date,
            extra=extra,
            firings=firings,
        )
        previous = at


def restore_run_state(
    *,
    start: RestartStart,
    simulation_workspace: "SimulationWorkspace",
    solver_workspace: "SolverWorkspace",
    model: "CompiledBlackOilModel",
) -> None:
    """
    Puts the totals of the wells and the state of the aquifers of a step into the workspaces of a
    run. A well the schedule has open that the step has shut is warned by name, as a run does not
    shut it from the file.

    :param start: Where the run starts from.
    :param simulation_workspace: The run's workspace.
    :param solver_workspace: The solver workspace of the run.
    :param model: The run's model, after the schedule was replayed.
    """
    step = start.step
    wells = model.wells
    if wells is not None:
        records = {record.name: record for record in step.wells}
        totals = simulation_workspace.wells
        shut: list[str] = []
        for row, name in enumerate(wells.names):
            record = records.get(to_file_text(name)[:24])
            if record is None:
                continue

            totals.cumulative_oil_volumes[row] = record.cumulative_oil
            totals.cumulative_water_volumes[row] = record.cumulative_water
            totals.cumulative_gas_volumes[row] = record.cumulative_gas
            if (
                not record.is_open
                and wells.schedule_statuses[row] == 1 == wells.open_statuses[row]
            ):
                shut.append(name)

        if shut:
            warnings.warn(
                f"The restart file has the wells {', '.join(shut)} shut, which the schedule has "
                "open. They are opened, and may be shut again by their limits.",
                UserWarning,
                stacklevel=2,
            )

    boundary = solver_workspace.boundary
    if boundary is None:
        return

    compiled, workspace = boundary.compiled, boundary.aquifer_workspace
    aquifers = compiled.aquifers
    records_by_number = {record.number: record for record in step.aquifers}
    for row, name in enumerate(compiled.aquifer_names):
        source = compiled.aquifer_sources.get(name)
        record = None if source is None else records_by_number.get(source.condition.aquifer_id)  # type: ignore[arg-type]
        workspace.previous_time[row] = start.time
        carter_tracy = aquifers.kinds[row] == CARTER_TRACY_AQUIFER_KIND
        if record is None or source is None:
            workspace.origin_time[row] = start.time
            continue

        workspace.previous_cumulative_influx[row] = record.cumulative_influx
        if carter_tracy:
            workspace.previous_dimensionless_time[row] = record.dimensionless_time
        else:
            # The state holds the pressure at the connections, the file that at the datum
            offset = aquifers.initial_pressures[row] - source.condition.initial_pressure
            workspace.previous_aquifer_pressure[row] = record.pressure + offset


class RestartGatherer:
    """
    Gathers what a restart group holds beyond the state of the reservoir and the wells. What
    does not change in a run (`PPCW`, `THRESHPR`) is worked out for the first group and kept.
    """

    def __init__(self, *, case: "SimulationCase", workspace: "SolverWorkspace") -> None:
        """
        :param case: The case that runs.
        :param workspace: The solver workspace of the run.
        """
        self.case = case
        self.workspace = workspace
        self.gathered_statics = False
        self.capillary_maximum: NumberArray[OneDimension] | None = None
        self.thresholds: NumberArray[TwoDimensions] | None = None

    def gather_statics(self) -> None:
        """Works out what does not change in a run."""
        self.gathered_statics = True
        reservoir = self.case.model.reservoir
        inputs = self.workspace.inputs
        if (
            reservoir.rock.initial_water_saturation is not None
            and inputs.capillary_effects_enabled
        ):
            saturation = np.zeros_like(inputs.reservoir.water_saturation)
            curves = compute_satfunc_cache(
                water_saturation=saturation,
                oil_saturation=saturation + 1.0,  # type: ignore[arg-type]
                gas_saturation=saturation,
                saturation_region=inputs.saturation_region,
                satfunc=inputs.fluid.satfunc,
                region_groups=inputs.region_groups,
                endpoints=inputs.endpoints,
                leverett_rock=inputs.leverett_rock,
                capillary_effects_enabled=True,
            )
            self.capillary_maximum = np.array(curves.oil_water_capillary_pressure)  # type: ignore[assignment]

        regions = reservoir.regions
        table = regions.threshold_pressures if regions is not None else None
        if table is None or regions is None or regions.equilibrium_region is None:
            return

        table = table.convert(self.case.model.unit_system)
        connections = self.workspace.topology.connections
        numbers = np.asarray(regions.equilibrium_region)
        row_numbers = numbers[self.workspace.topology.active.row_to_cell]
        self.thresholds = build_threshold_pressure_matrix(
            regions=numbers,  # type: ignore[arg-type]
            pair_keys=table.pair_keys,  # type: ignore[arg-type]
            pair_pressures=table.pressures,
            connection_regions=row_numbers[connections.rows],  # type: ignore[arg-type]
            connection_thresholds=connections.threshold_pressure,
        )

    def gather(self) -> RestartDetails:
        """
        Gathers what a group holds at the state the run is at.

        :returns: The details of the group.
        """
        if not self.gathered_statics:
            self.gather_statics()

        workspace = self.workspace
        curves = workspace.satfunc_cache
        boundary = workspace.boundary
        aquifers = None
        if boundary is not None and boundary.compiled.aquifer_names:
            aquifers = RestartAquifers(
                compiled=boundary.compiled,
                workspace=boundary.aquifer_workspace,
                flux_values=boundary.cache.flux_values,
            )
        return RestartDetails(
            water_relative_permeability=curves.water_relative_permeability,
            oil_relative_permeability=curves.oil_relative_permeability,
            gas_relative_permeability=curves.gas_relative_permeability,
            maximum_water_capillary_pressure=self.capillary_maximum,
            threshold_pressures=self.thresholds,
            aquifers=aquifers,
        )
