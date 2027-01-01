"""
The restart file of a run: the state of the reservoir and of the wells at the steps a viewer
or a comparison needs.

One group is written for each step the cadence asks for: the number of the report step
(`SEQNUM`), three header records that say what the file holds (`INTEHEAD`, `LOGIHEAD`,
`DOUBHEAD`), the wells (`IWEL`, `SWEL`, `XWEL`, `ZWEL` for each well and `ICON`, `SCON`,
`XCON` for each connection), and the solution between `STARTSOL` and `ENDSOL`: the pressure, the
dissolved gases, the vaporized fluids and the saturations of the active cells in their natural
order (the oil saturation is the rest and is not written). Where the model has them, a group also
holds the saturation history (`SOMAX`, `SGMAX`, `SWMAX`, `SWMIN`, `SGMIN` and for the scanning
curves `SWHYREV`, `SGHYREV`, `SWHYIMB`, `SGHYIMB`), the relative permeabilities (`WATKR`,
`OILKR`, `GASKR`), the capillary pressure `SWATINIT` scaled (`PPCW`), the thresholds between
equilibration regions (`THRESHPR`) and the analytic aquifers (`restart_records`). It holds no
records of the well groups.

The file is for viewing and comparing. It does not hold all that a run needs to continue from it
(masses, frozen saturation pressures, controls and limits), and it says so: the header marks it as
written for graphics, so that nothing continues from it by mistake. A run continues
from a `RunCheckpoint`, and the files of that run are then cut back to the checkpoint and
appended to.
"""

import datetime
import enum
import logging
import math
import typing
from pathlib import Path

import attrs
import numpy as np
from typing_extensions import Self

from bores.errors import OutputFormatError, ValidationError
from bores.files.names import to_path
from bores.logs.utils import warn_once
from bores.outputs.naming import to_file_text
from bores.outputs.records import ElementType, RecordFile, RecordWriter
from bores.outputs.records.shapes import as_whole_vector
from bores.outputs.restart_records import (
    AQUIFER_ITEMS,
    RestartDetails,
    write_aquifers,
)
from bores.outputs.units import (
    FileQuantity,
    to_file_factor,
    unit_code,
)
from bores.types import (
    Boolean,
    BooleanArray,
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
from bores.units import get_darcy_flow_constant
from bores.wells.controls import LimitKind
from bores.wells.runtime.compile import (
    UNSET_INT,
    InjectorControlModeTag,
    ProducerControlModeTag,
)

__all__ = [
    "RestartCadence",
    "RestartFile",
    "RestartLayout",
    "RestartMode",
    "RestartWriter",
    "build_headers",
    "build_restart_layout",
    "date_after",
    "day_number",
]

if typing.TYPE_CHECKING:
    from bores.reservoir.state import ReservoirState
    from bores.wells.runtime.compile import CompiledLimits, CompiledWellSystem
    from bores.wells.runtime.workspace import WellsWorkspace

logger = logging.getLogger(__name__)

HEADER_ITEMS = (411, 121, 229)
"""How many items the `INTEHEAD`, `LOGIHEAD` and `DOUBHEAD` records hold."""

WELL_ITEMS = (155, 122, 131, 3)
"""Items of each well in `IWEL`, `SWEL`, `XWEL` and `ZWEL`."""

CONNECTION_ITEMS = (26, 42, 58)
"""Items of each connection in `ICON`, `SCON` and `XCON`."""

UNSET = 1.0e20
"""What a target or limit that is not set holds in `SWEL`."""

FILE_VERSION = 2007
"""The number `INTEHEAD` gives for the version of the layout of the file."""

SIMULATOR_CODE = 100
"""What `INTEHEAD` item 94 holds."""

NOT_FOR_RESTART = 1
"""What `INTEHEAD` item 102 holds: above zero marks a file that was written to look at and that
cannot be restarted from."""

HOURS_PER_DAY: Number = 24.0
"""Hours in one day."""

SECONDS_PER_DAY: Number = 86400.0
"""Seconds in one day."""

PRODUCER_CONTROL_CODES: dict[int, int] = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 7, 6: 6, 9: 5}
"""The code of a producer's control by the tag of the compiled control mode: oil, water, gas,
liquid and reservoir volume rates 1 to 5, a pressure at the bottom 7 and at the tubing head 6.
The bottom-hole pressure (7) and the gas rate (3) have been checked against a file, the others
follow the conventional numbering. Control by a group has no entry: it is written as
`GROUP_CONTROL_CODE`."""

INJECTOR_RATE_CODES: dict[int, int] = {0: 1, 1: 2, 2: 3}
"""The code of an injector's rate control by the tag of its injected phase: oil 1, water 2, gas 3."""

INJECTOR_OTHER_CODES: dict[int, int] = {1: 5, 2: 7, 3: 6}
"""The code of an injector's other controls by the tag of its mode: reservoir volume rate 5, a
pressure at the bottom 7 and at the tubing head 6. Control by a group is `GROUP_CONTROL_CODE`."""

GROUP_CONTROL_CODE = -1
"""The code of a well that is on group control, which is the same for a producer and an injector."""

LIMIT_RATE_CODES: dict[int, int] = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
"""The code of the control a well is held at when a limit on a rate binds, by the tag of the rate's
quantity: oil, water, gas, liquid and reservoir volume rates 1 to 5."""

BOTTOM_HOLE_PRESSURE_CODE = 7
"""The code of control by the pressure at the bottom of the well."""

TUBING_HEAD_PRESSURE_CODE = 6
"""The code of control by the pressure at the tubing head."""

WELL_TYPE_PRODUCER = 1
"""The code of a producer in `IWEL`."""

WELL_TYPE_INJECTORS: dict[int, int] = {0: 2, 1: 3, 2: 4}
"""The code of an injector by the tag of what it injects: oil 2, water 3, gas 4."""

PRODUCER_TARGET_ITEMS: dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
"""The item of `SWEL` that holds a producer's target, by the tag of its control mode: the oil,
water, gas, liquid and reservoir volume rates."""

CELL_RECORDS: tuple[str, ...] = (
    "GASKR",
    "OILKR",
    "PPCW",
    "PRESSURE",
    "RS",
    "RSW",
    "RV",
    "RVW",
    "SGAS",
    "SGMAX",
    "SGMIN",
    "SGHYIMB",
    "SGHYREV",
    "SOMAX",
    "SWAT",
    "SWHYIMB",
    "SWHYREV",
    "SWMAX",
    "SWMIN",
    "WATKR",
)
"""The solution arrays a group can hold, in the order they are written."""


class RestartMode(enum.Enum):
    """Which steps get a group in the restart file."""

    REPORT_STEPS = "report_steps"
    """Every `frequency`th report step: the times the case lands on."""

    EVERY_STEP = "every_step"
    """Every accepted step."""

    YEARLY = "yearly"
    """The first report step of each year."""

    MONTHLY = "monthly"
    """The first report step of each month."""


@attrs.frozen(kw_only=True, slots=True)
class RestartCadence:
    """How often a run writes a group to its restart file. The state at the start is always
    written, and so is the state at the end of the run."""

    mode: RestartMode = RestartMode.REPORT_STEPS
    """Which steps are written."""

    frequency: Integer = 1
    """With `REPORT_STEPS`, one report step in this many is written. With `YEARLY` and `MONTHLY`,
    one year or month in this many has its first report step written."""

    def __attrs_post_init__(self) -> None:
        if self.frequency < 1:
            raise ValidationError(
                f"`frequency` counts report steps and is at least 1, not {self.frequency}."
            )


def get_period_index(*, date: datetime.datetime, mode: RestartMode) -> Integer:
    """
    Numbers the year or the month a date is in, so that periods are told apart and counted.

    :param date: The date.
    :param mode: `YEARLY` for the year, `MONTHLY` for the month.
    :returns: The year, or the months since the year 0.
    """
    return date.year if mode is RestartMode.YEARLY else 12 * date.year + date.month - 1


@attrs.frozen(slots=True)
class RestartSchedule:
    """How often a run writes a group to its restart file when the deck changes that as the
    run goes: the cadence in force from each time on."""

    entries: tuple[tuple[Number, RestartCadence | None], ...]
    """The time each cadence takes effect at, ascending, and the cadence from then on. `None`
    for no groups. Before the first time, none are written."""

    def at(self, *, time: Number) -> RestartCadence | None:
        """
        Gives the cadence in force at a time.

        :param time: The elapsed time, in the unit of the model.
        :returns: The cadence of the last entry at or before `time`, `None` if there is none.
        """
        cadence: RestartCadence | None = None
        for start, entry in self.entries:
            if start > time:
                break
            cadence = entry
        return cadence

    @property
    def is_written(self) -> Boolean:
        """Whether any entry writes groups."""
        return any(cadence is not None for _, cadence in self.entries)


@attrs.frozen(kw_only=True, slots=True)
class RestartLayout:
    """What the groups of a restart file have in common: the grid, the phases and the wells."""

    dimensions: tuple[Integer, Integer, Integer]
    """The cells of the grid along `i`, `j` and `k`."""

    active_cells: IntArray[OneDimension]
    """The natural index of each active cell, ascending. The solution arrays hold these cells."""

    unit_system: UnitSystem
    """The unit system the values to write are in."""

    start_date: datetime.datetime
    """The date that elapsed time `0` stands for."""

    phases: Phases
    """The phases of the model and the components that move between them."""

    well_names: tuple[str, ...]
    """The names of the wells, in the order of the compiled wells."""

    well_connections: tuple[IntArray[OneDimension], ...]
    """For each well, the rows of its connections in the compiled connections."""

    well_heads: IntArray[TwoDimensions]
    """Shape `(wells, 4)`: for each well, the `i` and `j` of its first connection and the first and
    last `k` of its connections, counted from 1. The compiled wells keep no head of their own."""

    connection_ijk: IntArray[OneDimension]
    """Shape `(connections, 3)` flattened: the `i`, `j` and `k` of each connection's cell, from 1."""

    connection_directions: IntArray[OneDimension]
    """The direction of each connection: 1 along `i`, 2 along `j`, 3 along `k`. The compiled wells
    keep none, so it is the axis along which the cells of the connection's well are spread the
    most, and 3 for a well that spans one cell."""

    most_connections: Integer
    """The most connections any well has, which sizes the connection records."""

    factors: dict[FileQuantity, Number] = attrs.field(factory=dict)
    """The number to multiply each kind of quantity of the model by to get the file's value."""

    connection_factor_scale: Number = 1.0
    """The number to multiply the well index of a connection, as the model holds it, by to get the
    connection transmissibility factor of the file: the well index times the flow constant of the
    model's unit system, in the unit of the file."""

    @property
    def n_wells(self) -> Integer:
        """The number of wells."""
        return len(self.well_names)


def day_number(date: datetime.datetime) -> Number:
    """
    Gives a date as the number of days a restart file states: `365.25` for each year, cut to a
    whole number, and the day of the year counted in a year of 365 days.

    :param date: The date.
    :returns: The day number, with the time of day as a fraction.
    """
    cumulative = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    day_of_year = cumulative[date.month - 1] + date.day
    seconds = date.hour * 3600 + date.minute * 60 + date.second + date.microsecond * 1e-6
    return float(int(365.25 * date.year) + day_of_year) + seconds / 86400.0


def date_after(*, start: datetime.datetime, seconds: Number) -> datetime.datetime:
    """
    Gives the date a time after a start. A date past the year 9999 cannot be written in a file's
    header, so the last date there is stands in for it, and a warning is logged once for the run.
    The exact time stays in the `DOUBHEAD` record. With a yearly or monthly cadence no group
    is written after the last date, as the period of every later step is the same.

    :param start: The date of time zero.
    :param seconds: The time after the start, in seconds.
    :returns: The date, or `datetime.datetime.max` if it is past it.
    """
    try:
        return start + datetime.timedelta(seconds=float(seconds))
    except (OverflowError, ValueError):
        warn_once(
            logger,
            "date-past-the-last",
            "A time of %g seconds after the start is past the year 9999, so the files give the "
            "date as 9999-12-31. Their elapsed time is exact, and a yearly or monthly restart "
            "cadence writes no group after that date.",
            float(seconds),
        )
        return datetime.datetime.max


def get_control_code(
    *,
    mode: Integer,
    is_injector: Boolean,
    phase: Integer,
    limits: "CompiledLimits",
    limit_row: Integer,
) -> Integer:
    """
    Gives the code of the control a well is held at: the limit that binds if one does, otherwise
    group control, otherwise the control the well was given.

    :param mode: The tag of the control mode the well was given.
    :param is_injector: Whether the well is an injector.
    :param phase: The tag of the phase an injector injects.
    :param limits: The compiled limits of the wells.
    :param limit_row: The row in `limits` of the limit that binds, `UNSET_INT` if none does.
    :returns: The code, `0` if the control is not known.
    """
    if is_injector:
        own = (
            INJECTOR_RATE_CODES.get(int(phase), 0)
            if mode == InjectorControlModeTag.RATE
            else INJECTOR_OTHER_CODES.get(int(mode), 0)
        )
        on_group = mode == InjectorControlModeTag.GROUP
    else:
        own = PRODUCER_CONTROL_CODES.get(int(mode), 0)
        on_group = mode == ProducerControlModeTag.GROUP

    if limit_row != UNSET_INT:
        kind = int(limits.kinds[limit_row])
        if kind == LimitKind.BHP:
            return BOTTOM_HOLE_PRESSURE_CODE
        if kind == LimitKind.THP:
            return TUBING_HEAD_PRESSURE_CODE
        if kind == LimitKind.RATE:
            return LIMIT_RATE_CODES.get(int(limits.quantities[limit_row]), own)
    return GROUP_CONTROL_CODE if on_group else own


def build_restart_layout(
    *,
    dimensions: tuple[Integer, Integer, Integer],
    active_cells: IntArray[OneDimension],
    unit_system: UnitSystem,
    start_date: datetime.datetime,
    phases: Phases,
    wells: "CompiledWellSystem | None",
) -> RestartLayout:
    """
    Works out what every group of a run's restart file shares.

    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param active_cells: The natural index of each active cell, ascending.
    :param unit_system: The unit system the values to write are in.
    :param start_date: The date that elapsed time `0` stands for.
    :param phases: The phases of the model and the components that move between them.
    :param wells: The compiled wells, `None` for a case without.
    :returns: The layout.
    """
    nx, ny, _ = dimensions
    names: tuple[str, ...] = ()
    connections: list[IntArray[OneDimension]] = []
    heads = np.zeros((0, 4), dtype=np.int32)
    ijk = np.zeros(0, dtype=np.int32)
    directions = np.zeros(0, dtype=np.int32)
    most = 0
    if wells is not None:
        names = tuple(wells.names)
        perforations = wells.perforations
        cells = np.asarray(perforations.cell_indices, dtype=np.int64)
        ijk = np.empty((cells.shape[0], 3), dtype=np.int32)
        ijk[:, 0] = cells % nx + 1
        ijk[:, 1] = (cells // nx) % ny + 1
        ijk[:, 2] = cells // (nx * ny) + 1
        offsets = perforations.well_offsets
        heads = np.zeros((len(names), 4), dtype=np.int32)
        directions = np.full(cells.shape[0], 3, dtype=np.int32)
        for row in range(len(names)):
            rows = np.arange(offsets[row], offsets[row + 1], dtype=np.int64)
            connections.append(rows)
            most = max(most, rows.shape[0])
            if rows.shape[0]:
                spread = ijk[rows].max(axis=0) - ijk[rows].min(axis=0)
                if spread.any():
                    # `k` wins a tie, as a vertical well is the common one
                    directions[rows] = 3 - np.argmax(spread[::-1])
                heads[row] = (
                    ijk[rows[0], 0],
                    ijk[rows[0], 1],
                    ijk[rows, 2].min(),
                    ijk[rows, 2].max(),
                )
        ijk = ijk.reshape(-1)

    factors = {
        quantity: to_file_factor(quantity=quantity, unit_system=unit_system)
        for quantity in (
            FileQuantity.TIME,
            FileQuantity.PRESSURE,
            FileQuantity.LIQUID_RATE,
            FileQuantity.GAS_RATE,
            FileQuantity.RESERVOIR_RATE,
            FileQuantity.RESERVOIR_VOLUME,
            FileQuantity.LIQUID_VOLUME,
            FileQuantity.GAS_VOLUME,
            FileQuantity.GAS_OIL_RATIO,
            FileQuantity.SOLUTION_GAS_OIL_RATIO,
            FileQuantity.OIL_GAS_RATIO,
        )
    }
    return RestartLayout(
        dimensions=(int(dimensions[0]), int(dimensions[1]), int(dimensions[2])),
        active_cells=as_whole_vector(np.asarray(active_cells, dtype=np.int64)),
        unit_system=unit_system,
        start_date=start_date,
        phases=phases,
        well_names=names,
        well_connections=tuple(connections),
        well_heads=typing.cast("IntArray[TwoDimensions]", heads),
        connection_ijk=ijk,
        connection_directions=directions,
        most_connections=most,
        factors=factors,
        connection_factor_scale=(
            2.0
            * np.pi
            * get_darcy_flow_constant(unit_system)
            * to_file_factor(quantity=FileQuantity.TRANSMISSIBILITY, unit_system=unit_system)
        ),
    )


def build_headers(
    *,
    layout: RestartLayout,
    sequence: Integer,
    time: Number,
    time_steps: Integer,
    with_wells: Boolean,
) -> tuple[IntArray[OneDimension], BooleanArray[OneDimension], NumberArray[OneDimension]]:
    """
    Fills the three header records every restart group and the static properties file start with.

    :param layout: What the groups share.
    :param sequence: The number of the report step, `0` for the start.
    :param time: The elapsed time, in the unit of the model.
    :param time_steps: The accepted steps so far.
    :param with_wells: Whether the file holds the records of the wells.
    :returns: The integer, logical and double header records.
    """
    factors = layout.factors
    file_time = time * factors[FileQuantity.TIME]
    days = file_time if layout.unit_system is not UnitSystem.LAB else file_time / HOURS_PER_DAY
    date = date_after(start=layout.start_date, seconds=float(days) * SECONDS_PER_DAY)
    nx, ny, nz = layout.dimensions
    n_wells = layout.n_wells if with_wells else 0

    integers = np.zeros(HEADER_ITEMS[0], dtype=np.int32)
    integers[1] = FILE_VERSION
    integers[2] = unit_code(layout.unit_system)
    integers[8:11] = (nx, ny, nz)
    integers[11] = layout.active_cells.shape[0]
    oil, water, gas = layout.phases.oil, layout.phases.water, layout.phases.gas
    integers[14] = (1 if oil else 0) + (2 if water else 0) + (4 if gas else 0)
    integers[16] = n_wells
    integers[17] = layout.most_connections if with_wells else 0
    integers[24:28] = WELL_ITEMS
    integers[32:35] = CONNECTION_ITEMS
    integers[64:67] = (date.day, date.month, date.year)
    integers[67] = time_steps
    integers[68] = sequence
    integers[94] = SIMULATOR_CODE
    integers[102] = NOT_FOR_RESTART
    integers[163] = n_wells
    integers[206:208] = (date.hour, date.minute)
    integers[410] = date.second * 1_000_000 + date.microsecond

    logicals = np.zeros(HEADER_ITEMS[1], dtype=np.bool_)
    logicals[0] = layout.phases.dissolved_gas_in_oil
    logicals[1] = layout.phases.vaporized_oil

    doubles = np.zeros(HEADER_ITEMS[2], dtype=np.float64)
    doubles[0] = file_time
    start_days = day_number(layout.start_date)
    doubles[160] = start_days
    doubles[161] = start_days + float(days)
    return integers, logicals, doubles


class RestartWriter:
    """
    Appends the groups of a restart file. A group is written whole or not at all, so a killed
    run leaves a file that ends at a group, and a write that fails leaves the file as it was.
    """

    def __init__(
        self,
        *,
        layout: RestartLayout,
        path: Path,
        formatted: Boolean = False,
        append: Boolean = False,
        keep_until: Integer | None = None,
        overwrite: Boolean = False,
        sync_interval: Number = 30.0,
        numbered: Boolean = True,
    ) -> None:
        """
        :param layout: What the groups share.
        :param path: The restart file.
        :param formatted: Whether to write text.
        :param append: Continue a file that is there, after cutting off a group that was cut off.
        :param keep_until: With `append`, a byte offset at the end of a record to cut back to.
        :param overwrite: Without `append`, replace a file that is there.
        :param sync_interval: Seconds between the times the file is forced to disk.
        :param numbered: Whether each group starts with its number (`SEQNUM`), which the file of
            one report step leaves out, its number being in the name.
        """
        self.layout = layout
        """What the groups share."""

        self.numbered = numbered
        """Whether each group starts with `SEQNUM`."""

        self.writer = RecordWriter(
            path,
            formatted=formatted,
            append=append,
            keep_until=keep_until,
            group_end="ENDSOL",
            overwrite=overwrite,
            sync_interval=sync_interval,
        )
        """The writer of the records."""

        self.solution: dict[str, NumberArray[OneDimension]] = {}
        """Where each solution array is gathered and converted before it is written, reused by
        every group."""

        count = layout.n_wells
        most = layout.most_connections
        self.well_integers = np.zeros(count * WELL_ITEMS[0], dtype=np.int32)
        """`IWEL`, reused by every group."""

        self.well_targets = np.zeros(count * WELL_ITEMS[1], dtype=np.float64)
        """`SWEL`, reused by every group."""

        self.well_values = np.zeros(count * WELL_ITEMS[2], dtype=np.float64)
        """`XWEL`, reused by every group."""

        self.connection_integers = np.zeros(count * most * CONNECTION_ITEMS[0], dtype=np.int32)
        """`ICON`, reused by every group."""

        self.connection_constants = np.zeros(count * most * CONNECTION_ITEMS[1], dtype=np.float64)
        """`SCON`, reused by every group."""

        self.connection_values = np.zeros(count * most * CONNECTION_ITEMS[2], dtype=np.float64)
        """`XCON`, reused by every group."""

        counts = np.array([rows.shape[0] for rows in layout.well_connections], dtype=np.int64)
        self.connection_rows = np.concatenate([
            np.zeros(0, dtype=np.int64),
            *layout.well_connections,
        ])
        """The compiled row of each connection, well by well."""

        self.connection_wells = np.repeat(np.arange(counts.shape[0]), counts)
        """The well of each of `connection_rows`."""

        self.connection_numbers = np.arange(self.connection_rows.shape[0]) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        """The place of each connection among its well's, from 0."""

        slots = self.connection_wells * most + self.connection_numbers
        self.integer_slots = slots * CONNECTION_ITEMS[0]
        """Where each connection starts in `ICON`."""

        self.constant_slots = slots * CONNECTION_ITEMS[1]
        """Where each connection starts in `SCON`."""

        self.value_slots = slots * CONNECTION_ITEMS[2]
        """Where each connection starts in `XCON`."""

        single = counts[self.connection_wells] == 1
        items = np.arange(3)
        self.single_values = self.value_slots[single, None] + items
        """The surface rate places in `XCON` of the connections of wells that have one."""

        self.single_wells = self.connection_wells[single, None] * WELL_ITEMS[2] + items
        """The surface rate places in `XWEL` of the wells of `single_values`."""

        self.signs = np.ones(count, dtype=np.float64)
        """-1 for each injector and 1 for each producer, filled for each group."""

        self.gathered = np.empty(self.connection_rows.shape[0], dtype=np.float64)
        """Where a per-connection array is gathered before it is placed, reused."""

        self.summed = np.empty(self.connection_rows.shape[0], dtype=np.float64)
        """Where the rates of the three phases of each connection are added, reused."""

    def add_group(
        self,
        *,
        sequence: Integer,
        time: Number,
        time_steps: Integer,
        reservoir: "ReservoirState",
        wells: "CompiledWellSystem | None" = None,
        well_workspace: "WellsWorkspace | None" = None,
        connection_rates: NumberArray[TwoDimensions] | None = None,
        details: RestartDetails | None = None,
    ) -> None:
        """
        Writes one group: the state of the reservoir and of the wells at one time.

        :param sequence: The number of the report step, `0` for the state at the start.
        :param time: The elapsed time, in the unit of the model.
        :param time_steps: The accepted steps so far.
        :param reservoir: The state of every cell.
        :param wells: The compiled wells, with `well_workspace`. Left out at the start, when the
            wells have not flowed.
        :param well_workspace: The rates and totals of the wells.
        :param connection_rates: The surface oil, water and gas rates of each compiled
            connection, one row each.
        :param details: What the run knows beyond the state, `None` to write none of it.
        :raises ValidationError: If a value does not fit its type in the file.
        :raises OSError: If the disk refuses the write. The file is cut back to the last group.
        """
        pending = self.writer.pending
        queued = len(pending)
        try:
            writing_wells = (
                wells is not None and well_workspace is not None and self.layout.n_wells > 0
            )
            self.write_headers(
                sequence=sequence, time=time, time_steps=time_steps, with_wells=writing_wells
            )
            if writing_wells:
                assert wells is not None and well_workspace is not None
                self.write_wells(
                    wells=wells, workspace=well_workspace, surface_rates=connection_rates
                )

            if details is not None and details.aquifers is not None:
                self.write_aquifer_records(details=details)

            self.writer.add(name="STARTSOL", element_type=ElementType.MESSAGE)
            self.write_solution(reservoir=reservoir, details=details)
            self.writer.add(name="ENDSOL", element_type=ElementType.MESSAGE)
            self.writer.commit()
        except BaseException:
            del pending[queued:]
            raise

    def write_headers(
        self, *, sequence: Integer, time: Number, time_steps: Integer, with_wells: Boolean
    ) -> None:
        """
        Adds `SEQNUM` and the three header records of a group.

        :param sequence: The number of the report step.
        :param time: The elapsed time, in the unit of the model.
        :param time_steps: The accepted steps so far.
        :param with_wells: Whether the group holds the records of the wells.
        """
        integers, logicals, doubles = build_headers(
            layout=self.layout,
            sequence=sequence,
            time=time,
            time_steps=time_steps,
            with_wells=with_wells,
        )
        add = self.writer.add
        if self.numbered:
            add(name="SEQNUM", values=[sequence], element_type=ElementType.INTEGER)
        add(name="INTEHEAD", values=integers, element_type=ElementType.INTEGER)
        add(name="LOGIHEAD", values=logicals, element_type=ElementType.LOGICAL)
        add(name="DOUBHEAD", values=doubles, element_type=ElementType.DOUBLE)

    def write_aquifer_records(self, *, details: RestartDetails) -> None:
        """
        Adds the records of the analytic aquifers, and notes their sizes in `INTEHEAD`.

        :param details: What the run knows beyond the state, with its aquifers.
        """
        assert details.aquifers is not None
        headers = next(
            record for record in reversed(self.writer.pending) if record.name == "INTEHEAD"
        )
        count, most = write_aquifers(
            writer=self.writer,
            aquifers=details.aquifers,
            dimensions=self.layout.dimensions,
            factors=self.layout.factors,
        )
        if count:
            # The writer reads the values when the group is committed
            integers = typing.cast("IntArray[OneDimension]", headers.values)
            integers[40:47] = (count, most, *AQUIFER_ITEMS)

    def write_solution(
        self, *, reservoir: "ReservoirState", details: RestartDetails | None = None
    ) -> None:
        """
        Adds the solution arrays between `STARTSOL` and `ENDSOL` for the phases that flow.

        :param reservoir: The state of every cell.
        :param details: What the run knows beyond the state.
        """
        layout = self.layout
        phases = layout.phases
        factors = layout.factors
        arrays: list[tuple[str, typing.Any, Number]] = [
            ("PRESSURE", reservoir.pressure, factors[FileQuantity.PRESSURE])
        ]
        if phases.dissolved_gas_in_oil:
            arrays.append((
                "RS",
                reservoir.solution_gor,
                factors[FileQuantity.SOLUTION_GAS_OIL_RATIO],
            ))
        if phases.vaporized_oil:
            arrays.append((
                "RV",
                reservoir.vaporized_oil_gas_ratio,
                factors[FileQuantity.OIL_GAS_RATIO],
            ))

        if phases.gas:
            arrays.append(("SGAS", reservoir.gas_saturation, 1.0))
        if phases.water:
            arrays.append(("SWAT", reservoir.water_saturation, 1.0))
        if phases.dissolved_gas_in_water:
            arrays.append((
                "RSW",
                reservoir.gas_solubility_in_water,
                factors[FileQuantity.SOLUTION_GAS_OIL_RATIO],
            ))
        if phases.vaporized_water:
            arrays.append((
                "RVW",
                reservoir.vaporized_water_gas_ratio,
                factors[FileQuantity.OIL_GAS_RATIO],
            ))

        history = reservoir.hysteresis
        if history is not None:
            if phases.water:
                if phases.oil:
                    # The highest oil saturation of the oil-water system is what the lowest
                    # water saturation leaves
                    arrays.append(("SOMAX", 1.0 - history.min_water_saturation, 1.0))
                arrays.extend((
                    ("SWMAX", history.max_water_saturation, 1.0),
                    ("SWMIN", history.min_water_saturation, 1.0),
                    ("SWHYREV", history.water_reversal_saturation, 1.0),
                    ("SWHYIMB", history.water_imbibition_flag, 1.0),
                ))
            if phases.gas:
                arrays.extend((
                    ("SGMAX", history.max_gas_saturation, 1.0),
                    ("SGMIN", history.min_gas_saturation, 1.0),
                    ("SGHYREV", history.gas_reversal_saturation, 1.0),
                    ("SGHYIMB", history.gas_imbibition_flag, 1.0),
                ))

        if details is not None:
            for name, present, values in (
                ("WATKR", phases.water, details.water_relative_permeability),
                ("OILKR", phases.oil, details.oil_relative_permeability),
                ("GASKR", phases.gas, details.gas_relative_permeability),
            ):
                if present and values is not None:
                    arrays.append((name, values, 1.0))
            if details.maximum_water_capillary_pressure is not None:
                arrays.append((
                    "PPCW",
                    details.maximum_water_capillary_pressure,
                    factors[FileQuantity.PRESSURE],
                ))

        arrays.sort(key=lambda item: CELL_RECORDS.index(item[0]))
        for name, array, factor in arrays:
            # The writer reads the values when the group is committed, so each array has its own
            values = self.solution.get(name)
            if values is None:
                values = self.solution[name] = np.empty(layout.active_cells.shape[0])
            np.take(
                np.asarray(array, dtype=np.float64), layout.active_cells, out=values, mode="clip"
            )
            if factor != 1.0:
                np.multiply(values, factor, out=values)
            # A viewer shows these as real values
            if not np.isfinite(values).all():
                warn_once(
                    logger,
                    "restart-not-finite",
                    "The array %s of a restart group holds values that are not finite.",
                    name,
                )
            self.writer.add(name=name, values=values, element_type=ElementType.REAL)

        if details is not None and details.threshold_pressures is not None:
            self.writer.add(
                name="THRESHPR",
                values=details.threshold_pressures.reshape(-1) * factors[FileQuantity.PRESSURE],
                element_type=ElementType.REAL,
            )

    def write_wells(
        self,
        *,
        wells: "CompiledWellSystem",
        workspace: "WellsWorkspace",
        surface_rates: NumberArray[TwoDimensions] | None = None,
    ) -> None:
        """
        Adds the records of the wells and of their connections.

        :param wells: The compiled wells.
        :param workspace: The rates and totals of the wells.
        """
        layout = self.layout
        factors = layout.factors
        count = layout.n_wells
        iwel, swel, xwel = self.well_integers, self.well_targets, self.well_values
        iwel.fill(0)
        swel.fill(UNSET)
        xwel.fill(0.0)
        self.connection_integers.fill(0)
        self.connection_constants.fill(0.0)
        self.connection_values.fill(0.0)

        controls = wells.controls
        liquid_rate = factors[FileQuantity.LIQUID_RATE]
        gas_rate = factors[FileQuantity.GAS_RATE]
        reservoir_rate = factors[FileQuantity.RESERVOIR_RATE]
        liquid_volume = factors[FileQuantity.LIQUID_VOLUME]
        gas_volume = factors[FileQuantity.GAS_VOLUME]
        pressure = factors[FileQuantity.PRESSURE]
        injector = 1

        def finite(value: Number) -> Number:
            return float(value) if math.isfinite(value) else 0.0

        for row in range(count):
            first = row * WELL_ITEMS[0]
            kind = wells.well_kinds[row]
            is_injector = kind == injector
            rows = layout.well_connections[row]
            head = layout.well_heads[row]
            open_well = wells.schedule_statuses[row] == 1 and wells.open_statuses[row] == 1
            mode = int(controls.control_modes[row])
            phase = int(controls.injected_phases[row]) if is_injector else 0
            sign = -1.0 if is_injector else 1.0
            self.signs[row] = sign

            iwel[first : first + 5] = (head[0], head[1], head[2], head[3], rows.shape[0])
            iwel[first + 6] = (
                WELL_TYPE_INJECTORS.get(phase, 4) if is_injector else WELL_TYPE_PRODUCER
            )
            code = get_control_code(
                mode=mode,
                is_injector=is_injector,
                phase=phase,
                limits=controls.limits,
                limit_row=workspace.active_limit_rows[row],
            )
            iwel[first + 7] = code
            iwel[first + 8] = code
            iwel[first + 10] = 1 if open_well else 0

            target = controls.target_rates[row]
            if np.isfinite(target):
                if is_injector and mode == 0:
                    swel[row * WELL_ITEMS[1] + min(phase, 2)] = target * (
                        gas_rate if phase == 2 else liquid_rate
                    )
                elif not is_injector and mode in PRODUCER_TARGET_ITEMS:
                    item = PRODUCER_TARGET_ITEMS[mode]
                    swel[row * WELL_ITEMS[1] + item] = target * (
                        gas_rate if mode == 2 else reservoir_rate if mode == 4 else liquid_rate
                    )

            limit = controls.target_bhps[row]
            if np.isfinite(limit):
                swel[row * WELL_ITEMS[1] + 6] = limit * pressure

            oil = finite(workspace.surface_oil_rates[row]) * sign
            water = finite(workspace.surface_water_rates[row]) * sign
            gas = finite(workspace.surface_gas_rates[row]) * sign
            total = (
                finite(workspace.oil_rates[row])
                + finite(workspace.water_rates[row])
                + finite(workspace.gas_rates[row])
            ) * sign
            offset = row * WELL_ITEMS[2]
            xwel[offset + 0] = oil * liquid_rate
            xwel[offset + 1] = water * liquid_rate
            xwel[offset + 2] = gas * gas_rate
            xwel[offset + 3] = (oil + water) * liquid_rate
            xwel[offset + 4] = total * reservoir_rate
            xwel[offset + 6] = finite(workspace.bhps[row]) * pressure
            xwel[offset + 5] = finite(workspace.thps[row]) * pressure
            if not is_injector:
                liquid = abs(oil) + abs(water)
                xwel[offset + 7] = abs(water) / liquid if liquid > 0 else 0.0
                xwel[offset + 8] = (
                    abs(gas) / abs(oil) * factors[FileQuantity.GAS_OIL_RATIO] if oil else 0.0
                )

            first_total = 22 if is_injector else 18
            xwel[offset + first_total] = (
                finite(workspace.cumulative_oil_volumes[row]) * liquid_volume
            )
            xwel[offset + first_total + 1] = (
                finite(workspace.cumulative_water_volumes[row]) * liquid_volume
            )
            xwel[offset + first_total + 2] = (
                finite(workspace.cumulative_gas_volumes[row]) * gas_volume
            )

        self.write_connections(wells=wells, workspace=workspace, surface_rates=surface_rates)

        add = self.writer.add
        names: list[str] = []
        for name in layout.well_names:
            text = to_file_text(name, formatted=self.writer.formatted)
            if text != name:
                warn_once(
                    logger,
                    "well-names-changed",
                    "A well name holds characters a file cannot hold (%r), so the restart file "
                    "holds it as plain ASCII.",
                    name,
                )
            # Three words of 8 characters hold a name of up to 24, the first piece first
            names.extend(text[at : at + 8] for at in (0, 8, 16))

        add(name="IWEL", values=iwel, element_type=ElementType.INTEGER)
        add(name="SWEL", values=swel, element_type=ElementType.REAL)
        add(name="XWEL", values=xwel, element_type=ElementType.DOUBLE)
        add(name="ZWEL", values=names, element_type=ElementType.CHARACTER)
        add(name="ICON", values=self.connection_integers, element_type=ElementType.INTEGER)
        add(name="SCON", values=self.connection_constants, element_type=ElementType.REAL)
        add(name="XCON", values=self.connection_values, element_type=ElementType.DOUBLE)

    def gather(self, values: NumberArray[OneDimension]) -> NumberArray[OneDimension]:
        """
        Gathers the values of each connection into a reused buffer, with a value that is not
        finite as 0.

        :param values: One value for each compiled connection.
        :returns: One value for each of `connection_rows`.
        """
        gathered = self.gathered
        np.take(values, self.connection_rows, out=gathered, mode="clip")
        np.nan_to_num(gathered, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return gathered

    def write_connections(
        self,
        *,
        wells: "CompiledWellSystem",
        workspace: "WellsWorkspace",
        surface_rates: NumberArray[TwoDimensions] | None = None,
    ) -> None:
        """
        Fills `ICON`, `SCON` and `XCON`. `XWEL` and `signs` are filled first, as a well with one
        connection gives it all it produces or takes, which is exact.

        :param wells: The compiled wells.
        :param workspace: The rates and totals of the wells.
        :param surface_rates: The surface oil, water and gas rates of each compiled connection.
            Without them those of a well with more than one connection are 0.
        """
        layout = self.layout
        rows = self.connection_rows
        perforations = wells.perforations
        pressure = layout.factors[FileQuantity.PRESSURE]
        reservoir_rate = layout.factors[FileQuantity.RESERVOIR_RATE]
        icon, scon, xcon = (
            self.connection_integers,
            self.connection_constants,
            self.connection_values,
        )

        at = self.integer_slots
        icon[at] = self.connection_numbers + 1
        icon[at[:, None] + np.arange(1, 4)] = layout.connection_ijk.reshape(-1, 3)[rows]
        icon[at + 5] = (perforations.completion_statuses[rows] == 1) & (
            perforations.row_statuses[rows] == 1
        )
        icon[at + 13] = layout.connection_directions[rows]

        shift = self.constant_slots
        factor = self.gather(perforations.well_indices)
        factor *= layout.connection_factor_scale
        scon[shift] = factor
        scon[shift + 11] = factor
        scon[shift + 1] = self.gather(perforations.representative_depths)
        diameter = self.gather(perforations.wellbore_radii)
        diameter *= 2.0
        scon[shift + 2] = diameter

        level = self.value_slots
        connection_pressure = self.gather(workspace.connection_pressures)
        connection_pressure *= pressure
        xcon[level + 34] = connection_pressure
        self.summed[:] = self.gather(workspace.connection_oil_rates)
        self.summed += self.gather(workspace.connection_water_rates)
        self.summed += self.gather(workspace.connection_gas_rates)
        self.summed *= self.signs[self.connection_wells]
        self.summed *= reservoir_rate
        xcon[level + 49] = self.summed
        if surface_rates is not None:
            liquid = layout.factors[FileQuantity.LIQUID_RATE]
            factors = (liquid, liquid, layout.factors[FileQuantity.GAS_RATE])
            signs = self.signs[self.connection_wells]
            for phase, factor in enumerate(factors):
                values = self.gather(surface_rates[:, phase])  # type: ignore[arg-type]
                values *= signs
                values *= factor
                xcon[level + phase] = values

        xcon[self.single_values] = self.well_values[self.single_wells]

    def close(self) -> None:
        """Forces the file to disk and closes it."""
        self.writer.close()


class RestartFile:
    """
    A restart file read back: the groups it holds, found by the numbers of their report steps,
    and the arrays of each read when they are asked for. Close it when done.
    """

    def __init__(self, path: PathOrStr) -> None:
        """
        :param path: The restart file, binary or text.
        :raises OutputFormatError: If the file is damaged or a group has no `DOUBHEAD`.
        """
        self.file = RecordFile(path)
        """The records of the file."""

        try:
            self.starts = self.file.entries.positions("SEQNUM")
            """The position of the first record of each group."""

            # The file of one report step has no `SEQNUM`, and its number is in its name
            numbered = self.starts.shape[0] > 0
            if not numbered:
                self.starts = self.file.entries.positions("INTEHEAD")

            # Each group's records are those between its first and that of the next, so that a
            # group that lacks one cannot be given that of another
            following = np.append(self.starts[1:], len(self.file.entries))
            head_places, complete = self.find_in_groups("DOUBHEAD", following=following)  # type: ignore[arg-type]
            end_places, ended = self.find_in_groups("ENDSOL", following=following)  # type: ignore[arg-type]
            complete &= ended  # type: ignore[operator]

            # The last group is not served if it was cut off before its end
            if complete.shape[0] and not complete[-1]:
                self.starts = self.starts[:-1]
                head_places, end_places = head_places[:-1], end_places[:-1]
                complete = complete[:-1]

            if not complete.all():
                raise OutputFormatError(
                    f"A group of {str(path)!r} has no `DOUBHEAD` or no `ENDSOL`."
                )

            self.ends = self.file.entries.positions("ENDSOL")[end_places]
            """The position of the last record of each group."""

            suffix = to_path(path).suffix[2:]
            if numbered:
                found = [
                    self.file.require("SEQNUM", types=(ElementType.INTEGER,), position=position)
                    for position in self.starts
                ]
                numbers = [self.file.read(entry)[0] for entry in found]
            else:
                numbers = [int(suffix) if suffix.isdigit() else 0] * self.starts.shape[0]

            self.sequences = np.array(numbers, dtype=np.int64)
            """The number of the report step of each group."""

            heads = [
                self.file.require("DOUBHEAD", types=(ElementType.DOUBLE,), position=position)
                for position in self.file.entries.positions("DOUBHEAD")[head_places]
            ]
            self.times = np.array(
                [self.file.read(entry, start=0, stop=1)[0] for entry in heads], dtype=np.float64
            )
            """The elapsed time of each group, in the unit of the file."""
        except BaseException:
            self.file.close()
            raise

    def find_in_groups(
        self, name: str, *, following: IntArray[OneDimension]
    ) -> tuple[IntArray[OneDimension], NumberArray[OneDimension]]:
        """
        Finds the first record of a name in each group.

        :param name: The name.
        :param following: The position of the first record after each group.
        :returns: Which of the records of that name each group's is, and whether it has one.
        """
        positions = self.file.entries.positions(name)
        places = np.searchsorted(positions, self.starts)
        # A place past the last record is given one that is in no group
        padded = np.append(positions, len(self.file.entries))
        return places, padded[places] < following  # type: ignore[return-value]

    def __len__(self) -> int:
        return int(self.starts.shape[0])

    def find(self, name: str, *, group: Integer) -> Integer | None:
        """
        Finds a record of one group.

        :param name: The name of the record.
        :param group: The position of the group in the file, from 0.
        :returns: The position of the record among the records, `None` if the group has none.
        """
        positions = self.file.entries.positions(name)
        low, high = (self.starts[group]), (self.ends[group])
        inside = positions[(positions >= low) & (positions <= high)]
        return (inside[0]) if inside.shape[0] else None

    def read(self, name: str, *, group: Integer) -> typing.Any:
        """
        Reads one record of one group.

        :param name: The name of the record.
        :param group: The position of the group in the file, from 0.
        :returns: The elements of the record.
        :raises KeyError: If the group has no such record.
        """
        position = self.find(name, group=group)
        if position is None:
            raise KeyError(f"Group {group} of the restart file has no record {name!r}.")
        return self.file.read(self.file.entries[position])

    def cut_after(
        self, *, time: Number, tolerance: Number = 1e-9
    ) -> tuple[Integer, Integer, Integer]:
        """
        Finds where to cut the file back to keep the groups up to a time.

        :param time: The elapsed time to keep up to, in the unit of the file.
        :param tolerance: How much later than `time`, relatively, a group may be and be kept.
        :returns: The number of groups kept, the number of the report step of the last of them
            (`-1` if none), and the byte offset where the last kept group ends (`0` if none).
        """
        limit = time + abs(time) * tolerance + 1e-12
        kept = np.searchsorted(self.times, limit, side="right")
        if kept == 0:
            return 0, -1, 0

        end = self.file.entries.ends[self.ends[kept - 1]]
        return kept, self.sequences[kept - 1], int(end)

    def cut_at(self, *, kept: Integer) -> tuple[Integer, Integer]:
        """
        Finds where to cut the file back to keep a number of its groups.

        :param kept: How many groups to keep.
        :returns: The number of the report step of the last of them (`-1` if none), and the byte
            offset where it ends (`0` if none).
        """
        if kept <= 0:
            return -1, 0
        end = self.file.entries.ends[self.ends[kept - 1]]
        return int(self.sequences[kept - 1]), int(end)

    def close(self) -> None:
        """Closes the file."""
        self.file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()
