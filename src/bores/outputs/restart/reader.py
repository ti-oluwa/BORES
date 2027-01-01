"""
Reads one report step of a restart file: what a run needs to start from it.

The step is read into the units of the model that will use it, after checking that the file is
of that model: its unit system, its grid, the number of its active cells and the phases that
flow. Only the records of the step are read from the disk.

The file may be one this package wrote or one a reference simulator wrote. A record that a
writer leaves out is `None` or absent here, and what cannot do without it says so.
"""

import datetime
import logging
import typing
import warnings
from pathlib import Path

import attrs
import numpy as np

from bores.errors import OutputFormatError, ValidationError
from bores.files.names import to_path
from bores.outputs.restart.file import RestartFile
from bores.outputs.restart.layout import (
    AquiferConstantItem,
    AquiferValueItem,
    HeaderItem,
    WellIntegerItem,
    WellValueItem,
    get_phase_code,
)
from bores.outputs.units import FileQuantity, to_file_factor, unit_code
from bores.types import (
    Boolean,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PathOrStr,
    Phases,
    TwoDimensions,
    UnitSystem,
)

__all__ = [
    "RestartAquiferRecord",
    "RestartPoint",
    "RestartStep",
    "RestartWellRecord",
    "read_restart",
]

CELL_QUANTITIES: typing.Mapping[str, FileQuantity | None] = {
    "PRESSURE": FileQuantity.PRESSURE,
    "SWAT": None,
    "SGAS": None,
    "RS": FileQuantity.SOLUTION_GAS_OIL_RATIO,
    "RV": FileQuantity.OIL_GAS_RATIO,
    "RSW": FileQuantity.SOLUTION_GAS_OIL_RATIO,
    "RVW": FileQuantity.OIL_GAS_RATIO,
    "PPCW": FileQuantity.PRESSURE,
    "SWMAX": None,
    "SWMIN": None,
    "SGMAX": None,
    "SGMIN": None,
    "SWHYREV": None,
    "SGHYREV": None,
    "SWHYIMB": None,
    "SGHYIMB": None,
}
"""The cell arrays that are read, and what kind of quantity each is, `None` for one without
units."""

UNSET_THRESHOLD = 1.0e19
"""A `THRESHPR` value of this or more stands for no threshold."""

SATURATION_ROUNDING = 1.0e-3
"""How far outside 0 to 1 a saturation of a file may be and be taken as rounding. A file holds
single precision numbers, and some writers hold small negative ones."""

logger = logging.getLogger(__name__)


@attrs.frozen(slots=True)
class RestartPoint:
    """One report step of a restart file."""

    path: Path = attrs.field(converter=to_path)
    """The restart file, unified (`.UNRST`) or of one report step (`.X0010`)."""

    step: Integer | None = None
    """The report step (`SEQNUM`), `None` for the last one of the file."""


@attrs.frozen(kw_only=True, slots=True)
class RestartWellRecord:
    """What a restart file says of one well."""

    name: str
    """The name of the well."""

    is_open: Boolean
    """Whether the well was open."""

    cumulative_oil: Number
    """The oil produced or injected up to the step, at surface conditions."""

    cumulative_water: Number
    """The water produced or injected up to the step, at surface conditions."""

    cumulative_gas: Number
    """The gas produced or injected up to the step, at surface conditions."""


@attrs.frozen(kw_only=True, slots=True)
class RestartAquiferRecord:
    """What a restart file says of one analytic aquifer."""

    number: Integer
    """The number the deck gives the aquifer."""

    initial_pressure: Number
    """The initial pressure at its datum."""

    pressure: Number
    """The pressure of the aquifer at its datum."""

    cumulative_influx: Number
    """The water it has given the reservoir."""

    dimensionless_time: Number
    """The dimensionless time of a Carter-Tracy aquifer, 0 for another."""


@attrs.frozen(kw_only=True, slots=True)
class RestartStep:
    """One report step of a restart file, in the unit system of the model that reads it."""

    point: RestartPoint
    """The file and the report step that was read."""

    date: datetime.datetime
    """The date the step stands for."""

    unit_system: UnitSystem
    """The unit system of the values here."""

    arrays: typing.Mapping[str, NumberArray[OneDimension]]
    """The cell arrays of the step, one value for each active cell in natural order."""

    threshold_pressures: NumberArray[TwoDimensions] | None = None
    """Shape `(regions, regions)`, the threshold between each two equilibration regions, `None`
    if the file has none."""

    wells: tuple[RestartWellRecord, ...] = ()
    """The wells of the step."""

    aquifers: tuple[RestartAquiferRecord, ...] = ()
    """The analytic aquifers of the step."""


def read_restart(
    point: RestartPoint | PathOrStr,
    *,
    unit_system: UnitSystem,
    dimensions: tuple[Integer, Integer, Integer] | None,
    active_cells: Integer,
    phases: Phases,
) -> RestartStep:
    """
    Reads one report step of a restart file and checks that it is of the model that reads it.

    :param point: The step to read, or the path of a file for its last step.
    :param unit_system: The unit system of the model, which the file has to be in.
    :param dimensions: The cells of the grid along `i`, `j` and `k`, `None` for a grid that has
        no such numbering, whose file dimensions are not checked.
    :param active_cells: The number of active cells of the model.
    :param phases: The phases of the model and the components that move between them.
    :returns: The step.
    :raises FileNotFoundError: If there is no such file.
    :raises OutputFormatError: If the file is damaged: a record is missing, short or holds a
        value that is not finite or not possible.
    :warns UserWarning: If the last step is asked for and the file ends in a step that was cut
        off, which is left out.
    :raises ValidationError: If the file has no such step, or is of another unit system, grid,
        number of active cells or set of phases, or lacks an array the model needs.
    """
    if not isinstance(point, RestartPoint):
        point = RestartPoint(point)

    name = str(point.path)
    with RestartFile(point.path) as file:
        if not len(file):
            raise ValidationError(f"The restart file {name!r} holds no report step.")

        if point.step is None:
            group = len(file) - 1
            cut = not file.file.is_complete or file.file.entries.positions("SEQNUM").shape[
                0
            ] > len(file)
            if cut:
                warnings.warn(
                    f"The restart file {name!r} ends in a step that was cut off, so the last whole "
                    f"one, report step {file.sequences[group]}, is read.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            found = np.flatnonzero(file.sequences == point.step)
            if not found.shape[0]:
                raise ValidationError(
                    f"The restart file {name!r} has no report step {point.step}. It holds the "
                    f"steps {describe_steps(file.sequences.tolist())}."
                )
            # A continued run may have written a step again, and the later one is the one in force
            group = found[-1]

        header = read_record(
            file=file,
            keyword="INTEHEAD",
            group=group,
            name=name,
            length=HeaderItem.MICROSECOND + 1,
        )
        check_header(
            header=header,
            name=name,
            unit_system=unit_system,
            dimensions=dimensions,
            active_cells=active_cells,
            phases=phases,
        )
        arrays = read_cell_arrays(
            file=file,
            group=group,
            name=name,
            unit_system=unit_system,
            active_cells=active_cells,
            phases=phases,
        )
        try:
            date = datetime.datetime(
                int(header[HeaderItem.YEAR]),
                int(header[HeaderItem.MONTH]),
                int(header[HeaderItem.DAY]),
                int(header[HeaderItem.HOUR]),
                int(header[HeaderItem.MINUTE]),
            ) + datetime.timedelta(microseconds=int(header[HeaderItem.MICROSECOND]))
        except ValueError as exc:
            raise OutputFormatError(f"A step of {name!r} has no valid date: {exc}.") from exc

        return RestartStep(
            point=RestartPoint(point.path, int(file.sequences[group])),
            date=date,
            unit_system=unit_system,
            arrays=arrays,
            threshold_pressures=read_threshold_pressures(
                file=file, group=group, name=name, unit_system=unit_system
            ),
            wells=read_wells(
                file=file, group=group, name=name, header=header, unit_system=unit_system
            ),
            aquifers=read_aquifers(
                file=file, group=group, name=name, header=header, unit_system=unit_system
            ),
        )


def read_record(
    *,
    file: RestartFile,
    keyword: str,
    group: Integer,
    name: str,
    length: Integer = 0,
    rows: Integer = 0,
) -> typing.Any:
    """
    Reads a record a step has to hold.

    :param file: The file.
    :param keyword: The name of the record.
    :param group: The position of the group in the file.
    :param name: The file, for the message.
    :param length: The fewest elements it may have.
    :param rows: If given, the elements have to divide into this many rows of the same length,
        and are returned as them.
    :returns: The elements.
    :raises OutputFormatError: If the record is missing, too short or not of that many rows, or
        holds a number that is not finite.
    """
    if file.find(keyword, group=group) is None:
        raise OutputFormatError(f"A step of {name!r} has no `{keyword}`.")

    values = file.read(keyword, group=group)
    if len(values) < max(length, rows) or (rows and len(values) % rows):
        raise OutputFormatError(f"`{keyword}` of {name!r} does not have the length it should.")

    if isinstance(values, np.ndarray):
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise OutputFormatError(f"`{keyword}` of {name!r} holds a value that is not finite.")
        if rows:
            return values.reshape(rows, -1)
    return values


def describe_steps(steps: typing.Sequence[Integer]) -> str:
    """
    Writes the report steps of a file for a message, a long list cut in the middle.

    :param steps: The steps, in the order of the file.
    :returns: The text.
    """
    if len(steps) <= 10:
        return ", ".join(map(str, steps))
    return f"{', '.join(map(str, steps[:4]))}, ..., {', '.join(map(str, steps[-4:]))}"


def check_header(
    *,
    header: NumberArray[OneDimension],
    name: str,
    unit_system: UnitSystem,
    dimensions: tuple[Integer, Integer, Integer] | None,
    active_cells: Integer,
    phases: Phases,
) -> None:
    """
    Checks that a step is of the model that reads it.

    :param header: The `INTEHEAD` of the step.
    :param name: The file, for the message.
    :param unit_system: The unit system of the model.
    :param dimensions: The cells of the grid along `i`, `j` and `k`, `None` to not check them.
    :param active_cells: The number of active cells of the model.
    :param phases: The phases of the model.
    :raises ValidationError: Naming everything that differs.
    """
    problems: list[str] = []
    if header[HeaderItem.UNIT_SYSTEM] != unit_code(unit_system):
        codes = {1: "METRIC", 2: "FIELD", 3: "LAB"}
        code = int(header[HeaderItem.UNIT_SYSTEM])
        problems.append(
            f"it is in {codes.get(code, code)} units and the model in {unit_system.value}"
        )
    found = tuple(header[HeaderItem.NX : HeaderItem.NZ + 1].tolist())
    if dimensions is not None and found != tuple(dimensions):
        problems.append(f"its grid is {found} and the model's {tuple(dimensions)}")

    if header[HeaderItem.ACTIVE_CELLS] != active_cells:
        problems.append(
            f"it has {header[HeaderItem.ACTIVE_CELLS]} active cells and the model {active_cells}"
        )
    if header[HeaderItem.PHASES] != get_phase_code(phases):
        problems.append(
            f"its phases are {describe_phase_code(header[HeaderItem.PHASES])} and the model's "
            f"{describe_phase_code(get_phase_code(phases))}"
        )
    if problems:
        raise ValidationError(
            f"The restart file {name!r} is not of this model: {'; '.join(problems)}."
        )


def describe_phase_code(code: Integer) -> str:
    """
    Names the phases a code of `INTEHEAD` stands for.

    :param code: 1 for oil, 2 for water and 4 for gas, added up.
    :returns: The names.
    """
    return ", ".join(
        phase for bit, phase in ((1, "oil"), (2, "water"), (4, "gas")) if code & bit
    ) or str(code)


def read_cell_arrays(
    *,
    file: RestartFile,
    group: Integer,
    name: str,
    unit_system: UnitSystem,
    active_cells: Integer,
    phases: Phases,
) -> dict[str, NumberArray[OneDimension]]:
    """
    Reads the cell arrays of a step that it holds.

    :param file: The file.
    :param group: The position of the step in the file.
    :param name: The file, for the message.
    :param unit_system: The unit system to give the values in.
    :param active_cells: The number of values each array has to hold.
    :param phases: The phases of the model.
    :returns: The arrays by name.
    :raises ValidationError: If an array the model needs is not there.
    :raises OutputFormatError: If an array has another length or holds a value that is not
        finite.
    """
    arrays: dict[str, NumberArray[OneDimension]] = {}
    for keyword, quantity in CELL_QUANTITIES.items():
        if file.find(keyword, group=group) is None:
            continue

        values = np.array(file.read(keyword, group=group), dtype=np.float64)
        if values.shape[0] != active_cells or not np.isfinite(values).all():
            raise OutputFormatError(
                f"{keyword} of {name!r} does not hold a finite value for each of the "
                f"{active_cells} active cells."
            )
        if keyword.startswith(("SW", "SG", "SO")) and (
            values.min() < -SATURATION_ROUNDING or values.max() > 1.0 + SATURATION_ROUNDING
        ):
            raise OutputFormatError(
                f"{keyword} of {name!r} holds values from {values.min():g} to {values.max():g}, "
                "which are not saturations."
            )
        if quantity is not None:
            values /= to_file_factor(quantity=quantity, unit_system=unit_system)
        arrays[keyword] = values  # type: ignore[assignment]

    # The saturation of the last phase is what the others leave
    needed = ["PRESSURE"]
    if phases.water and (phases.oil or phases.gas):
        needed.append("SWAT")
    if phases.gas and phases.oil:
        needed.append("SGAS")
    needed.extend(
        keyword
        for keyword, present in (
            ("RS", phases.dissolved_gas_in_oil),
            ("RV", phases.vaporized_oil),
            ("RSW", phases.dissolved_gas_in_water),
            ("RVW", phases.vaporized_water),
        )
        if present
    )
    missing = [keyword for keyword in needed if keyword not in arrays]
    if missing:
        raise ValidationError(
            f"The restart file {name!r} lacks {', '.join(missing)}, which this model needs."
        )
    return arrays


def read_threshold_pressures(
    *, file: RestartFile, group: Integer, name: str, unit_system: UnitSystem
) -> NumberArray[TwoDimensions] | None:
    """
    Reads the thresholds between equilibration regions.

    :param file: The file.
    :param group: The position of the step in the file.
    :param name: The file, for the message.
    :param unit_system: The unit system to give the values in.
    :returns: Shape `(regions, regions)`, 0 where there is no threshold, `None` if the step has
        no `THRESHPR`.
    """
    if file.find("THRESHPR", group=group) is None:
        return None

    record = read_record(file=file, keyword="THRESHPR", group=group, name=name)
    values = np.array(record, dtype=np.float64)
    count = round(values.shape[0] ** 0.5)
    if count * count != values.shape[0]:
        raise OutputFormatError(f"`THRESHPR` of {name!r} is not a square of the regions.")

    values[values >= UNSET_THRESHOLD] = 0.0
    values /= to_file_factor(quantity=FileQuantity.PRESSURE, unit_system=unit_system)
    return values.reshape(count, count)  # type: ignore[return-value]


def read_wells(
    *,
    file: RestartFile,
    group: Integer,
    name: str,
    header: NumberArray[OneDimension],
    unit_system: UnitSystem,
) -> tuple[RestartWellRecord, ...]:
    """
    Reads the wells of a step.

    :param file: The file.
    :param group: The position of the step in the file.
    :param name: The file, for the message.
    :param header: The `INTEHEAD` of the step.
    :param unit_system: The unit system to give the volumes in.
    :returns: The wells, none if the step holds no well records.
    """
    count = header[HeaderItem.WELLS]
    if not count or any(file.find(keyword, group=group) is None for keyword in ("IWEL", "XWEL")):
        return ()

    integers = read_record(file=file, keyword="IWEL", group=group, name=name, rows=count)
    values = read_record(file=file, keyword="XWEL", group=group, name=name, rows=count)
    words = read_record(file=file, keyword="ZWEL", group=group, name=name, rows=count)
    if (
        integers.shape[1] <= WellIntegerItem.OPEN
        or values.shape[1] < WellValueItem.INJECTION_TOTALS + 3
    ):
        raise OutputFormatError(
            f"The well records of {name!r} do not have the length they should."
        )
    words_per_well = len(words) // count
    liquid = to_file_factor(quantity=FileQuantity.LIQUID_VOLUME, unit_system=unit_system)
    gas = to_file_factor(quantity=FileQuantity.GAS_VOLUME, unit_system=unit_system)
    wells: list[RestartWellRecord] = []
    for row in range(count):
        totals = (
            WellValueItem.PRODUCTION_TOTALS
            if integers[row, WellIntegerItem.TYPE] == 1
            else WellValueItem.INJECTION_TOTALS
        )
        first = row * words_per_well
        wells.append(
            RestartWellRecord(
                name="".join(
                    word.ljust(8) for word in words[first : first + words_per_well]
                ).strip(),
                is_open=bool(integers[row, WellIntegerItem.OPEN] > 0),
                cumulative_oil=values[row, totals] / liquid,
                cumulative_water=values[row, totals + 1] / liquid,
                cumulative_gas=values[row, totals + 2] / gas,
            )
        )
    return tuple(wells)


def read_aquifers(
    *,
    file: RestartFile,
    group: Integer,
    name: str,
    header: NumberArray[OneDimension],
    unit_system: UnitSystem,
) -> tuple[RestartAquiferRecord, ...]:
    """
    Reads the analytic aquifers of a step.

    :param file: The file.
    :param group: The position of the step in the file.
    :param name: The file, for the message.
    :param header: The `INTEHEAD` of the step.
    :param unit_system: The unit system to give the values in.
    :returns: The aquifers, none if the step holds no aquifer records.
    """
    count = header[HeaderItem.AQUIFERS]
    if not count or any(file.find(keyword, group=group) is None for keyword in ("SAAQ", "XAAQ")):
        return ()

    constants = read_record(file=file, keyword="SAAQ", group=group, name=name, rows=count)
    values = read_record(file=file, keyword="XAAQ", group=group, name=name, rows=count)
    if (
        constants.shape[1] <= AquiferConstantItem.INITIAL_PRESSURE
        or values.shape[1] <= AquiferValueItem.DIMENSIONLESS_TIME
    ):
        raise OutputFormatError(
            f"The aquifer records of {name!r} do not have the length they should."
        )
    numbers = [
        int(file.file.read(file.file.entries[position])[0])
        for position in file.find_all("ICAQNUM", group=group)
    ]
    if len(numbers) != count:
        numbers = list(range(1, count + 1))

    pressure = to_file_factor(quantity=FileQuantity.PRESSURE, unit_system=unit_system)
    volume = to_file_factor(quantity=FileQuantity.RESERVOIR_VOLUME, unit_system=unit_system)
    return tuple(
        RestartAquiferRecord(
            number=number,
            initial_pressure=constants[row, AquiferConstantItem.INITIAL_PRESSURE] / pressure,
            pressure=values[row, AquiferValueItem.PRESSURE] / pressure,
            cumulative_influx=values[row, AquiferValueItem.CUMULATIVE_INFLUX] / volume,
            dimensionless_time=values[row, AquiferValueItem.DIMENSIONLESS_TIME],
        )
        for row, number in enumerate(numbers)
    )
