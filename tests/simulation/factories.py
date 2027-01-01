"""
Members and helpers for the ensemble tests.

A worker process finds a function by importing its module, so what a member needs is defined here at
the top level. `tests` is a package and the test run's `sys.path` is passed to the workers.
"""

import faulthandler
import multiprocessing
import os
import signal
import sys
import threading
import typing
from multiprocessing.connection import Client
from pathlib import Path

import attrs
import numba
import numpy as np
import psutil

import bores
from bores.blackoil.compile import CompiledBlackOilModel
from bores.constants import c
from bores.precision import get_output_precision
from bores.schedule.base import Schedule, ScheduleContext
from bores.schedule.utils import at
from bores.simulation.case.base import SimulationCase
from bores.simulation.control import RunHandle, get_current
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.results.base import EnsembleSummary, EnsembleUpdate
from bores.simulation.monitoring.metrics import MetricContext
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import StepReport
from bores.timestep.control import Timer
from bores.types import Integer, Number, UnitSystem
from bores.units import UnitSystemContext, get_unit_system
from tests.solvers.factories import make_aquifer, make_bounded_case, make_tiny_case

DAYS = 35.0
"""Days the members simulate: a handful of steps, and the first monthly report."""


def timer_of(case: SimulationCase) -> Timer:
    """The timer of a case that has one."""
    assert case.runspec.timer is not None
    return case.runspec.timer


def build_case(*, days: Number = DAYS, title: str = "member") -> SimulationCase:
    """SPE1 cut short."""
    case, _, _ = make_tiny_case(name="three_phase")
    return case.update(
        title=title,
        runspec=lambda runspec: runspec.update(
            timer=lambda timer: timer and timer.update(simulation_time=days)
        ),
    )


def with_action(*, case: SimulationCase, action: typing.Any) -> SimulationCase:
    """`case` with an action at day 5."""
    return case.update(
        schedule=Schedule(items=(*case.schedule.items, at(time=5.0, action=action)))
    )


def build_case_in_the_parents_context() -> SimulationCase:
    """A case that is only built where the parent's constant and unit system are in force."""
    seen = (c.SATURATION_EPSILON, get_unit_system())
    if seen != (3e-7, UnitSystem.SI):
        raise RuntimeError(f"the factory saw {seen}")
    with UnitSystemContext(UnitSystem.FIELD):
        return build_case()


def fail_to_build() -> SimulationCase:
    raise RuntimeError("no such case")


def raise_in_the_schedule(
    model: CompiledBlackOilModel, context: ScheduleContext
) -> CompiledBlackOilModel:
    raise RuntimeError("the schedule broke")


def kill_in_the_schedule(
    model: CompiledBlackOilModel, context: ScheduleContext
) -> CompiledBlackOilModel:
    """Ends the process of the run, as the system does for a lack of memory."""
    os.kill(os.getpid(), signal.SIGKILL)
    raise AssertionError("still alive")


def build_killed_case() -> SimulationCase:
    """A case whose process is killed at day 5, after some states are written."""
    return with_action(case=build_case(), action=kill_in_the_schedule)


def build_single_precision_case() -> SimulationCase:
    """A case whose states are in single precision."""
    return build_case().update(output_precision="single")


def refuse_step_three(state: typing.Any) -> typing.Any:
    """A validator that refuses the state of step 3."""
    if state.step == 3:
        raise ValueError("step 3 is refused")
    return state


def keep_even_steps(state: typing.Any) -> bool:
    """A `save` predicate."""
    return state.step % 2 == 0


def is_step_four(report: StepReport) -> bool:
    """A `select` predicate."""
    return report.step == 4


def write_states_until_killed(
    *, directory: str, state_bytes: bytes, connection: typing.Any
) -> None:
    """Writes states of growing steps, each told to `connection` once it is written, for ever."""
    import pickle

    from bores.simulation.ensemble.results.states import StateOutput, StateWriter

    state = pickle.loads(state_bytes)
    writer = StateWriter(output=StateOutput(background_io=False), directory=Path(directory))
    step = 0
    while True:
        writer.write(state=attrs.evolve(state, step=step))
        connection.send(step)
        step += 1


def build_failing_case() -> SimulationCase:
    return with_action(case=build_case(), action=raise_in_the_schedule)


def compute_step(context: MetricContext) -> Number:
    return context.report.step


def drain(
    ensemble: Ensemble | typing.Iterable[typing.Any], **options: typing.Any
) -> tuple[list[EnsembleUpdate], EnsembleSummary]:
    """Runs an ensemble to its end."""
    updates = list(bores.run(ensemble, **options))
    return updates, updates[-1].summary


def exit_at_once() -> SimulationCase:
    os._exit(3)


def leave_with_sys_exit() -> SimulationCase:
    """Ends its function as a script does, with an exception that is not an `Exception`."""
    sys.exit("no licence")


def raise_access_violation() -> SimulationCase:
    """Ends its process as a crash in native code does. For Windows only."""
    faulthandler._raise_exception(0xC0000005)  # type: ignore[attr-defined]
    raise AssertionError("still alive")


def kill_own_process() -> SimulationCase:
    os.kill(os.getpid(), signal.SIGKILL)
    raise AssertionError("still alive")


def run_out_of_memory() -> SimulationCase:
    """Meets a real `MemoryError`. The limit stays on the process, so it is of no more use."""
    import resource

    used = psutil.Process().memory_info().vms
    resource.setrlimit(resource.RLIMIT_AS, (used + 64 * MEBIBYTE, resource.RLIM_INFINITY))
    np.ones(2**30)
    raise AssertionError("the limit does not hold")


def crash_the_first_time(*, marker: str) -> SimulationCase:
    """Ends its process unless `marker`, a file it makes, is there."""
    if not Path(marker).exists():
        Path(marker).touch()
        os._exit(3)
    return build_case()


def start_an_ensemble() -> SimulationCase:
    drain(Ensemble([build_case], executor="process"))
    return build_case()


def read_process_id(context: MetricContext) -> Number:
    return os.getpid()


def read_worker_number(context: MetricContext) -> Number:
    """The number in the name of the process, if its threads are named after it."""
    name = multiprocessing.current_process().name
    threads = {thread.name for thread in threading.enumerate()}
    assert {f"{name}-receiver", f"{name}-sender"} <= threads
    prefix, _, number = name.rpartition("-worker-")
    assert prefix == "kv"
    return int(number)


def read_storage_bytes(context: MetricContext) -> Number:
    """Bytes of a number in the output precision this process has."""
    return get_output_precision().dtype.itemsize


def read_thread_count(context: MetricContext) -> Number:
    return numba.get_num_threads()


def sum_pressure(context: MetricContext) -> Number:
    """Every bit of the pressures counts, so it tells two states apart."""
    return float(context.state().reservoir.pressure.sum(dtype=np.float64))


def sum_gas_saturation(context: MetricContext) -> Number:
    return float(context.state().reservoir.gas_saturation.sum(dtype=np.float64))


@attrs.define
class StopWaiter(RunObserver):
    """Holds its run in one step until somebody asks the run to stop."""

    step: Integer
    """The step."""

    address: tuple[str, int] | None = None
    """Where a `multiprocessing.connection.Listener` hears that the run is held."""

    ignores_stop: bool = False
    """Whether to go on holding the run, and print `stopping` when the stop comes."""

    def on_step_accepted(self, report: StepReport) -> None:
        if report.step != self.step:
            return
        stopped = threading.Event()
        handle = get_current()
        assert isinstance(handle, RunHandle)
        handle.set_stop_callback(lambda reason: stopped.set())
        if self.address is not None:
            with Client(self.address) as connection:
                connection.send("held")
        assert stopped.wait(timeout=60.0)
        if self.ignores_stop:
            print("stopping", flush=True)
            threading.Event().wait()


def make_stop_waiter(
    member: str, *, members: typing.Collection[str] | None = None, **options: typing.Any
) -> list[RunObserver]:
    """A `member_observers` that gives a `StopWaiter` to some members, or all of them."""
    return [StopWaiter(**options)] if members is None or member in members else []


def build_disabled_case() -> SimulationCase:
    """A case that leaves its injector and its east aquifer out of the run."""
    case, _ = make_bounded_case(
        name="layered_five_spot",
        sides={
            "east": make_aquifer(model="fetkovich", initial_pressure=4650.0, strength=0.01),
        },
        with_wells=True,
    )
    return case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=5.0)
        )
    ).disable(wells="INJ", aquifers="east")
