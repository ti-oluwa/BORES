"""
How much memory a run needs and may use: an estimate made before anything is allocated, the limit
the run spec and the machine set, and the check that holds a running process to it.

The estimate is calibrated on SPE1 (300 cells) and SPE9 (9,000 cells), three components each,
measured as the growth of the resident memory of a fresh process from the loaded case to the end of
12 steps. It is a planning figure, not an accounting of every array.
"""

import logging
import math
import typing

import attrs
import numpy as np

from bores.constants import c
from bores.errors import MemoryLimitError
from bores.grids.base import CellStatus
from bores.simulation.monitoring.metrics import read_process_rss
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.memory import MemoryOptions
from bores.solvers.unknowns.formulation import build_phase_system
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.simulation.case.base import SimulationCase
    from bores.simulation.case.results import RunSummary

__all__ = [
    "MemoryEstimate",
    "MemoryGuard",
    "MemoryLimit",
    "estimate_memory",
    "read_available_memory",
    "resolve_memory_limit",
    "start_memory_guard",
]

logger = logging.getLogger(__name__)

MEBIBYTE = 1024**2
"""Bytes in a mebibyte, the unit the memory is described in."""

DOUBLE_BYTES = 8
"""Bytes of a double, the type of every array the solve holds."""

CODE_BYTES = 93 * MEBIBYTE
"""
Resident memory a first run adds before it holds any data: the compiled kernels loaded from the
cache and the first-call buffers. A process that has run before adds less, so it is an upper bound
for it.
"""

CELL_BYTES = 400
"""Bytes a solved cell holds whatever the number of components: topology maps, static terms, flags."""

CELL_BYTES_PER_COMPONENT = 700
"""Bytes a solved cell holds for each component: the state, the properties, the caches, the packed rows."""

RESERVOIR_BYTES_PER_COMPONENT = 190
"""Bytes of the simulation workspace (the reservoir arrays the case is run from) for a cell and a component."""

CONNECTION_BYTES = 80
"""Bytes of one connection in the topology: its rows, transmissibility, depth difference and slots."""

LINEAR_MATRIX_COPIES = 2
"""Copies of the Jacobian the linear solver keeps beside it: the factorization and the merged blocks."""

KRYLOV_VECTORS = 12
"""Vectors of the unknowns the Krylov method and its preconditioner keep."""

WELL_BYTES = 48 * 1024
"""Bytes of the workspace of one well."""

HISTORY_BYTES_PER_STEP = 3 * 1024
"""Bytes the summary report and the history keep for one accepted step."""


@attrs.frozen(kw_only=True, slots=True)
class MemoryEstimate:
    """
    What a run is expected to add to the memory of the process, in bytes, by component. The
    solve is in double precision whatever the precision of the case. The sparse direct solver the
    linear solve falls back to for a small system is not counted, and neither are the states a
    caller keeps from the run.
    """

    active_cells: Integer
    """Cells the run solves."""

    connections: Integer
    """Connections between solved cells, faces and non-neighbouring connections."""

    components: Integer
    """Components the model balances: the unknowns of a cell."""

    code: Integer
    """The compiled kernels and first-call buffers."""

    cell_arrays: Integer
    """The solver's arrays that have a value for each cell: state, properties, caches."""

    reservoir: Integer
    """The simulation workspace the solver starts from."""

    topology: Integer
    """The connections and the block pattern of the matrix."""

    jacobian: Integer
    """The block Jacobian and its residual and update vectors."""

    linear_solver: Integer
    """What the linear solver keeps: copies of the matrix and the Krylov vectors."""

    wells: Integer
    """The wells' workspace."""

    history: Integer
    """What the summary report and the history keep, for the steps the timer's largest step allows at least."""

    @property
    def total(self) -> Integer:
        """The sum of every component, in bytes."""
        return (
            self.code
            + self.cell_arrays
            + self.reservoir
            + self.topology
            + self.jacobian
            + self.linear_solver
            + self.wells
            + self.history
        )

    def describe(self) -> str:
        """
        :returns: One line for each component in MiB and the total, to put in a message.
        """
        rows = (
            ("compiled code", self.code),
            ("cell arrays", self.cell_arrays),
            ("reservoir arrays", self.reservoir),
            ("topology", self.topology),
            ("Jacobian", self.jacobian),
            ("linear solver", self.linear_solver),
            ("wells", self.wells),
            ("history", self.history),
            ("total", self.total),
        )
        return "\n".join(f"  {name}: {size / MEBIBYTE:,.1f} MiB" for name, size in rows)


def count_connections(*, case: "SimulationCase", active_fraction: Number) -> int:
    """
    Counts the connections the solve will have, without building them.

    :param case: The case.
    :param active_fraction: The part of the cells that are solved, which the connections between
        them are taken to follow.
    :returns: The interior faces and the non-neighbouring connections of the grid, scaled by the
        part of the cells that are solved.
    """
    grid = case.model.reservoir.grid
    faces = len(grid.interior_face_indices)
    nnc = 0 if grid.nnc_cell_indices is None else len(grid.nnc_cell_indices)
    return math.ceil((faces + nnc) * active_fraction)


def estimate_memory(*, case: "SimulationCase", runspec: RunSpec) -> MemoryEstimate:
    """
    Estimates the memory a run of the case adds to the process, before the workspace is built.

    Measured against runs of SPE1 and SPE9 (see the module), the figure is the growth of the
    resident memory to within 10 per cent. It is conservative for a process that has run before,
    which does not load the kernels again, and for a case whose steps are far larger than the
    timer's largest step.

    :param case: The case to run.
    :param runspec: The run spec of the run, which says the phases, the physics and the timer.
    :returns: The estimate, by component.
    """
    grid = case.model.reservoir.grid
    cell_count = int(grid.n_cells)
    if grid.cell_statuses is None:
        active_cells = cell_count
    else:
        active_cells = int(np.count_nonzero(grid.cell_statuses == CellStatus.ACTIVE))
    active_fraction = active_cells / cell_count if cell_count else 0.0
    connections = count_connections(case=case, active_fraction=active_fraction)

    components = 3
    if runspec.phases is not None:
        components = int(
            build_phase_system(
                phases=runspec.phases, physics_options=runspec.physics_options
            ).n_components
        )

    blocks = active_cells + 2 * connections
    matrix = blocks * components * components * DOUBLE_BYTES
    vectors = active_cells * components * DOUBLE_BYTES
    wells = case.model.wells
    well_count = 0 if wells is None else len(wells.names)

    timer = runspec.timer
    steps = 0
    if timer is not None and timer.maximum_step_size > 0:
        steps = math.ceil(timer.simulation_time / timer.maximum_step_size)

    return MemoryEstimate(
        active_cells=active_cells,
        connections=connections,
        components=components,
        code=CODE_BYTES,
        cell_arrays=active_cells * (CELL_BYTES + CELL_BYTES_PER_COMPONENT * components),
        reservoir=active_cells * RESERVOIR_BYTES_PER_COMPONENT * components,
        topology=connections * CONNECTION_BYTES,
        jacobian=matrix + 2 * vectors,
        linear_solver=LINEAR_MATRIX_COPIES * matrix + KRYLOV_VECTORS * vectors,
        wells=well_count * WELL_BYTES,
        history=steps * HISTORY_BYTES_PER_STEP,
    )


def read_available_memory() -> int | None:
    """
    Reads the memory the process could still take: what the system has free without swapping,
    held down by the limit of the container the process runs in (control groups, tightest level).

    :returns: Bytes, or `None` where the system cannot say.
    """
    # Imported here: the ensemble package imports the cases, which import this module
    from bores.simulation.ensemble.resources.system import available_memory, detect_system_info

    try:
        return int(available_memory(info=detect_system_info()))
    except Exception as error:
        logger.debug("The available memory cannot be read: %s", error)
        return None


@attrs.frozen(kw_only=True, slots=True)
class MemoryLimit:
    """The most memory the process may hold in a run, and what it came from."""

    limit: Integer
    """The most resident memory of the process, in bytes."""

    process_bytes: Integer | None
    """The resident memory of the process when the limit was worked out, `None` if it cannot be read."""

    available: Integer | None
    """The memory the system, or its container, had free then, `None` if it cannot be read."""

    source: str
    """What set the limit: `"maximum_memory"` or `"memory_fraction"`."""


def resolve_memory_limit(*, options: MemoryOptions) -> MemoryLimit | None:
    """
    Works out the limit on the memory of the process from the options and the machine.

    The fraction applies to what the process could hold: what it holds now plus what is free. The
    smaller of that and `maximum_memory` is the limit.

    :param options: The memory options of the run spec.
    :returns: The limit, or `None` if the options set none or the machine does not say how much
        memory there is and no `maximum_memory` is given.
    """
    if not options.limit_memory:
        return None

    rss = read_process_rss()
    process_bytes = None if rss is None else int(rss * MEBIBYTE)
    available = read_available_memory()
    candidates: list[tuple[int, str]] = []
    if options.maximum_memory is not None:
        candidates.append((int(options.maximum_memory), "maximum_memory"))

    if available is None or process_bytes is None:
        logger.debug("The memory fraction is not applied: the available memory is not known.")
    else:
        fraction = (
            c.MEMORY_FRACTION if options.memory_fraction is None else options.memory_fraction
        )
        candidates.append((int(fraction * (process_bytes + available)), "memory_fraction"))

    if not candidates:
        return None

    limit, source = min(candidates)
    return MemoryLimit(
        limit=limit, process_bytes=process_bytes, available=available, source=source
    )


def describe_limit(limit: MemoryLimit) -> str:
    """
    :param limit: The limit.
    :returns: The limit, what set it, what the process holds and what is free, in MiB.
    """
    held = (
        "unknown" if limit.process_bytes is None else f"{limit.process_bytes / MEBIBYTE:,.0f} MiB"
    )
    free = "unknown" if limit.available is None else f"{limit.available / MEBIBYTE:,.0f} MiB"
    return (
        f"The limit is {limit.limit / MEBIBYTE:,.0f} MiB (from `{limit.source}`); the process "
        f"holds {held} and {free} is free."
    )


ADVICE = (
    "Reduce the grid or the number of runs at once, raise `maximum_memory` or `memory_fraction` "
    "in `RunSpec.memory_options`, or turn the check off with `limit_memory=False`."
)
"""What a message of `MemoryLimitError` tells the user to change."""


@attrs.define(kw_only=True, slots=True)
class MemoryGuard:
    """Holds a running process to its memory limit, reading the memory every few steps."""

    limit: MemoryLimit
    """The limit."""

    interval: Integer
    """Accepted steps between two readings."""

    def is_due(self, *, step: Integer) -> bool:
        """
        :param step: The number of accepted steps so far.
        :returns: Whether the memory is to be read after this step.
        """
        return step % self.interval == 0

    def check(self, *, summary: "RunSummary", time: Number) -> None:
        """
        Reads the memory of the process and stops the run if it is over the limit.

        :param summary: What the run did so far, which the error carries and which records why it
            stopped.
        :param time: The simulation time reached, in days.
        :raises MemoryLimitError: If the process holds more than the limit.
        """
        rss = read_process_rss()
        if rss is None or rss * MEBIBYTE <= self.limit.limit:
            return

        step = summary.steps
        message = (
            f"The run was stopped after {step} steps at {time:g} days: the process holds "
            f"{rss:,.0f} MiB, over its limit. {describe_limit(self.limit)} {ADVICE}"
        )
        summary.stop_reason = message
        raise MemoryLimitError(message, summary=summary, step=step, time=time)


def start_memory_guard(*, case: "SimulationCase", runspec: RunSpec) -> MemoryGuard | None:
    """
    Refuses a run that is expected to need more than its limit, before it allocates anything, and
    gives the guard that holds it to the limit as it goes.

    :param case: The case to run.
    :param runspec: The run spec of the run.
    :returns: The guard, or `None` where the run has no limit.
    :raises MemoryLimitError: If the estimate and the memory the process holds are over the limit.
    """
    limit = resolve_memory_limit(options=runspec.memory_options)
    if limit is None:
        return None

    estimate = estimate_memory(case=case, runspec=runspec)
    needed = estimate.total + (limit.process_bytes or 0)
    if needed > limit.limit:
        raise MemoryLimitError(
            f"The run is expected to need {needed / MEBIBYTE:,.0f} MiB, over its limit. "
            f"{describe_limit(limit)} What it adds ({estimate.active_cells:,} cells, "
            f"{estimate.components} components):\n{estimate.describe()}\n{ADVICE}"
        )

    logger.debug(
        "Memory: the run is expected to add %.0f MiB; the limit is %.0f MiB.",
        estimate.total / MEBIBYTE,
        limit.limit / MEBIBYTE,
    )
    return MemoryGuard(limit=limit, interval=int(c.MEMORY_CHECK_INTERVAL))
