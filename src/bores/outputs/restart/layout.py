"""
What every group of a restart file shares: the sizes of the records, the cadence of the
groups, the layout of a run and the header records.
"""

import datetime
import enum
import logging
import typing

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.logs.utils import warn_once
from bores.outputs.records.shapes import as_whole_vector
from bores.outputs.units import FileQuantity, to_file_factor, unit_code
from bores.types import (
    Boolean,
    BooleanArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    Phases,
    TwoDimensions,
    UnitSystem,
)
from bores.units import get_darcy_flow_constant

if typing.TYPE_CHECKING:
    from bores.wells.runtime.compile import CompiledWellSystem

__all__ = [
    "AQUIFER_ITEMS",
    "AquiferConstantItem",
    "AquiferIntegerItem",
    "AquiferValueItem",
    "HeaderItem",
    "RestartCadence",
    "RestartLayout",
    "RestartMode",
    "RestartSchedule",
    "WellIntegerItem",
    "WellValueItem",
    "build_headers",
    "build_restart_layout",
    "date_after",
    "day_number",
    "get_phase_code",
]

logger = logging.getLogger(__name__)


HEADER_ITEMS = (411, 121, 229)
"""How many items the `INTEHEAD`, `LOGIHEAD` and `DOUBHEAD` records hold."""


WELL_ITEMS = (155, 122, 131, 3)
"""Items of each well in `IWEL`, `SWEL`, `XWEL` and `ZWEL`."""


CONNECTION_ITEMS = (26, 42, 58)
"""Items of each connection in `ICON`, `SCON` and `XCON`."""


AQUIFER_ITEMS = (18, 24, 10, 7, 2)
"""Items of `IAAQ`, `SAAQ` and `XAAQ` for each aquifer, and of `ICAQ` and `SCAQ` for each
connection."""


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


class HeaderItem(enum.IntEnum):
    """Where `INTEHEAD` holds what is written and read back, counted from 0."""

    FILE_VERSION = 1
    UNIT_SYSTEM = 2
    NX = 8
    NY = 9
    NZ = 10
    ACTIVE_CELLS = 11
    PHASES = 14
    """1 for oil, 2 for water and 4 for gas, added up."""

    WELLS = 16
    MOST_CONNECTIONS = 17
    DAY = 64
    MONTH = 65
    YEAR = 66
    TIME_STEPS = 67
    SEQUENCE = 68
    SIMULATOR = 94
    NOT_FOR_RESTART = 102
    AQUIFERS = 40
    """The number of analytic aquifers, then the most connections of one and the items of each
    aquifer record (`AQUIFER_ITEMS`)."""

    WELLS_AGAIN = 163
    HOUR = 206
    MINUTE = 207
    MICROSECOND = 410
    """The seconds of the date, in microseconds."""


class AquiferIntegerItem(enum.IntEnum):
    """The items of `IAAQ` that hold something."""

    CONNECTIONS = 0
    PVT_TABLE = 1
    CARTER_TRACY = 9
    BUILT_IN_INFLUENCE_TABLE = 10
    ONE = 11


class AquiferConstantItem(enum.IntEnum):
    """The items of `SAAQ`. Where Fetkovich and Carter-Tracy differ, both names are given."""

    COMPRESSIBILITY = 0
    WATER_VOLUME = 1
    INNER_RADIUS = 1
    PRODUCTIVITY_INDEX = 2
    PERMEABILITY = 2
    TIME_CONSTANT = 3
    POROSITY = 3
    INITIAL_PRESSURE = 4
    DATUM_DEPTH = 5
    THICKNESS = 6
    ANGLE_FRACTION = 7
    WATER_DENSITY = 8
    WATER_VISCOSITY = 9


class AquiferValueItem(enum.IntEnum):
    """The items of `XAAQ`."""

    RATE = 0
    PRESSURE = 1
    CUMULATIVE_INFLUX = 2
    AREA = 3
    DIMENSIONLESS_TIME_SCALE = 4
    INFLUX_CONSTANT = 5
    DIMENSIONLESS_TIME = 8
    DIMENSIONLESS_PRESSURE = 9


class WellIntegerItem(enum.IntEnum):
    """The items of `IWEL` that are read back."""

    TYPE = 6
    """1 for a producer, 2 to 4 for an injector of oil, water or gas."""

    OPEN = 10


class WellValueItem(enum.IntEnum):
    """Where `XWEL` holds the totals: oil, then water, then gas."""

    PRODUCTION_TOTALS = 18
    INJECTION_TOTALS = 22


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


def get_phase_code(phases: Phases) -> Integer:
    """
    Gives the code `INTEHEAD` states for the phases that flow.

    :param phases: The phases of the model.
    :returns: 1 for oil, 2 for water and 4 for gas, added up.
    """
    return (1 if phases.oil else 0) + (2 if phases.water else 0) + (4 if phases.gas else 0)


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
    integers[HeaderItem.FILE_VERSION] = FILE_VERSION
    integers[HeaderItem.UNIT_SYSTEM] = unit_code(layout.unit_system)
    integers[HeaderItem.NX : HeaderItem.NZ + 1] = (nx, ny, nz)
    integers[HeaderItem.ACTIVE_CELLS] = layout.active_cells.shape[0]
    integers[HeaderItem.PHASES] = get_phase_code(layout.phases)
    integers[HeaderItem.WELLS] = n_wells
    integers[HeaderItem.MOST_CONNECTIONS] = layout.most_connections if with_wells else 0
    integers[24:28] = WELL_ITEMS
    integers[32:35] = CONNECTION_ITEMS
    integers[HeaderItem.DAY] = date.day
    integers[HeaderItem.MONTH] = date.month
    integers[HeaderItem.YEAR] = date.year
    integers[HeaderItem.TIME_STEPS] = time_steps
    integers[HeaderItem.SEQUENCE] = sequence
    integers[HeaderItem.SIMULATOR] = SIMULATOR_CODE
    integers[HeaderItem.NOT_FOR_RESTART] = NOT_FOR_RESTART
    integers[HeaderItem.WELLS_AGAIN] = n_wells
    integers[HeaderItem.HOUR] = date.hour
    integers[HeaderItem.MINUTE] = date.minute
    integers[HeaderItem.MICROSECOND] = date.second * 1_000_000 + date.microsecond

    logicals = np.zeros(HEADER_ITEMS[1], dtype=np.bool_)
    logicals[0] = layout.phases.dissolved_gas_in_oil
    logicals[1] = layout.phases.vaporized_oil

    doubles = np.zeros(HEADER_ITEMS[2], dtype=np.float64)
    doubles[0] = file_time
    start_days = day_number(layout.start_date)
    doubles[160] = start_days
    doubles[161] = start_days + float(days)
    return integers, logicals, doubles
