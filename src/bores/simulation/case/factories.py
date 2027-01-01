"""A case from its reservoir, fluids, wells and what to record, without a deck."""

import typing

import numpy.typing as npt

from bores.arrays import array
from bores.blackoil.compile import compile_model
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.model import BlackOilModel
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.satfunc.regions import SatFunc
from bores.errors import ValidationError
from bores.initialization import initialize_reservoir_state
from bores.reservoir.equilibrium.regions import Equilibrium
from bores.reservoir.model import Reservoir
from bores.reservoir.state import ReservoirState
from bores.schedule.base import Schedule
from bores.schedule.summary import SummaryRecord, record_at
from bores.simulation.case.base import SimulationCase
from bores.simulation.runspec.base import RunSpec
from bores.timestep.control import Time, Timer
from bores.types import Number
from bores.wells.model import WellSystem

__all__ = ["build_case"]


def build_case(
    *,
    title: str,
    reservoir: Reservoir,
    pvt: PVT,
    satfunc: SatFunc,
    temperature: Number | npt.ArrayLike,
    wells: WellSystem | None = None,
    equilibrium: Equilibrium | None = None,
    initial_state: ReservoirState | None = None,
    report_times: npt.ArrayLike | None = None,
    quantities: typing.Sequence[SummaryRecord] = (),
    schedule: Schedule | None = None,
    runspec: RunSpec | typing.Mapping[str, typing.Any] | None = None,
) -> SimulationCase:
    """
    Puts a case together, doing the steps that are the same for every case.

    It builds the `BlackOilModel` and compiles it, equilibrates the reservoir unless you give a
    state, records `quantities` at `report_times`, and takes the settings a deck applies
    (`RunSpec.deck_defaults`) with a timer that runs to the last report time.

    :param title: The name of the case.
    :param reservoir: The reservoir.
    :param pvt: The PVT of each region.
    :param satfunc: The saturation functions.
    :param temperature: Reservoir temperature, one number or one per cell.
    :param wells: The wells.
    :param equilibrium: What the reservoir starts in equilibrium with.
    :param initial_state: The starting state, in place of `equilibrium`.
    :param report_times: Times to record at and stop on, in days for FIELD, increasing.
    :param quantities: Summary quantities to record at each report time.
    :param schedule: Events to apply besides the records.
    :param runspec: A `RunSpec` used as it is (so it needs its own timer), or settings that
        override the deck's, such as `{"phases": ..., "newton_options": {...}}`.
    :returns: The case. Change it with `case.update(...)`.
    :raises ValidationError: If neither or both of `equilibrium` and `initial_state` are given, or
        there is no way to know how long to run.
    """
    if (equilibrium is None) == (initial_state is None):
        raise ValidationError("Give one of `equilibrium` and `initial_state`.")

    times = None
    if report_times is not None:
        times = array(report_times, name="report_times")
        if times.size == 0:
            raise ValidationError("`report_times` is empty.")
    elif quantities:
        raise ValidationError("`quantities` are recorded at `report_times`; give them.")

    unit_system = reservoir.unit_system
    if not isinstance(runspec, RunSpec):
        settings = dict(runspec or {})
        if "timer" not in settings:
            if times is None:
                raise ValidationError("Give `report_times`, or a `timer` in `runspec`.")
            settings["timer"] = Timer(
                initial_step_size=Time(days=1, unit_system=unit_system),
                maximum_step_size=Time(days=365, unit_system=unit_system),
                minimum_step_size=Time(days=0.01, unit_system=unit_system),
                simulation_time=float(times[-1]),
                unit_system=unit_system,
            )
        settings.setdefault("unit_system", unit_system)
        settings.setdefault("grid_dimensions", reservoir.grid.dimensions)
        runspec = RunSpec.deck_defaults(**settings)

    model = BlackOilModel(
        reservoir=reservoir,
        fluid=BlackOil(pvt=pvt, satfunc=satfunc),
        wells=wells,
    )
    if initial_state is None:
        initial_state = initialize_reservoir_state(
            reservoir,
            pvt,
            equilibrium=equilibrium,
            satfunc=satfunc,
            temperature=temperature,  # type: ignore[arg-type]
        )

    items = [] if schedule is None else list(schedule.items)
    if times is not None and quantities:
        items += [record_at(time=float(time), quantities=list(quantities)) for time in times]  # type: ignore[arg-type]
    return SimulationCase(
        title=title,
        model=compile_model(model),
        source_model=model,
        initial_state=initial_state,
        schedule=Schedule(items=items),
        runspec=runspec,
    )
