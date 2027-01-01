"""
The `RFT` file of a run: the pressure and saturations of the cells of each well's open
connections, at the dates the plan asks.

Each well at each date is a group of records: `TIME`, `DATE`, `WELLETC`, the `i`, `j` and `k` of
the connections, `HOSTGRID`, `DEPTH`, `PRESSURE`, `SWAT` and `SGAS`. The layout and the choice of
dates follow what OPM Flow writes: a request takes effect at its time, and what is written is the
state at that time.
"""

import datetime
import fnmatch
import typing
from pathlib import Path

import numpy as np

from bores.outputs.records import ElementType, RecordFile, RecordWriter
from bores.outputs.units import FileQuantity, file_unit_system, to_file_factor
from bores.simulation.runspec.options.output import RFTRequest
from bores.types import Boolean, Integer, Number, NumberArray, OneDimension, UnitSystem

if typing.TYPE_CHECKING:
    from bores.wells.runtime.compile import CompiledWellSystem

__all__ = ["RFTSchedule", "RFTWriter", "find_rft_cut"]

WELL_LABELS: dict[UnitSystem, tuple[str, ...]] = {
    UnitSystem.FIELD: (
        "  FEET",
        "  PSIA",
        " STB/DAY",
        "MSCF/DAY",
        " RB/DAY",
        " FT/SEC",
        "",
        "   CP",
        " LB/STB",
        " LB/DAY",
        "  LB/LB",
    ),
    UnitSystem.METRIC: (
        "METRES",
        " BARSA",
        "SM3/DAY",
        "SM3/DAY",
        "RM3/DAY",
        " M/SEC",
        "",
        "   CP",
        " KG/SM3",
        " KG/DAY",
        "  KG/KG",
    ),
    UnitSystem.LAB: (
        "    CM",
        "  ATMA",
        "SCC/HR",
        "SCC/HR",
        "RCC/HR",
        " CM/SEC",
        "",
        "   CP",
        " GM/SCC",
        " GM/HR",
        "  GM/GM",
    ),
}
"""The unit labels of `WELLETC` after the well's name, without the unit of time."""

TIME_LABELS: dict[UnitSystem, str] = {
    UnitSystem.FIELD: "  DAYS",
    UnitSystem.METRIC: "  DAYS",
    UnitSystem.LAB: " HOURS",
}
"""The unit of time as `WELLETC` names it."""


class RFTSchedule:
    """
    Which wells get an RFT at a time, from the requests in the order they take effect.

    A request takes effect at its time: `YES` writes once at that time, `REPT` and `TIMESTEP`
    at every report step from then, `FOPN` when the well first opens, `WRFT` once at that time
    and, for a well not open then, when it first opens (with no names, every well that is not
    open then), and `NO` stops them. `TIMESTEP` is written at report steps, as Flow writes it.
    """

    def __init__(self, *, requests: typing.Sequence[RFTRequest], names: typing.Sequence[str]):
        """
        :param requests: The requests, in the order they take effect.
        :param names: The names of the wells, in the order of the compiled wells.
        """
        self.requests = sorted(requests, key=lambda request: request.time)
        """The requests, ascending by time."""

        self.names = tuple(names)
        """The names of the wells."""

        self.next = 0
        """The first request that has not taken effect."""

        count = len(self.names)
        self.once = np.zeros(count, dtype=np.bool_)
        """Wells written at the next report step only."""

        self.repeated = np.zeros(count, dtype=np.bool_)
        """Wells written at every report step."""

        self.first = np.zeros(count, dtype=np.bool_)
        """Wells written when they first open."""

        self.opened = np.zeros(count, dtype=np.bool_)
        """Wells that have been seen open."""

    def rows_of(self, wells: typing.Sequence[str]) -> NumberArray[OneDimension]:
        """
        :param wells: Names or patterns, empty for every well.
        :returns: A mask of the wells they name.
        """
        if not wells:
            return typing.cast(
                "NumberArray[OneDimension]", np.ones(len(self.names), dtype=np.bool_)
            )
        return typing.cast(
            "NumberArray[OneDimension]",
            np.array(
                [
                    any(fnmatch.fnmatchcase(name, pattern) for pattern in wells)
                    for name in self.names
                ],
                dtype=np.bool_,
            ),
        )

    def get_due(
        self, *, time: Number, tolerance: Number, is_open: NumberArray[OneDimension]
    ) -> list[int]:
        """
        Gives the wells to write at a report step, and records that they are written.

        :param time: The elapsed time of the report step, in the unit of the model.
        :param tolerance: How close a time must be to count as reached.
        :param is_open: Whether each well is in effect and open.
        :returns: The rows of the wells to write, ascending.
        """
        while self.next < len(self.requests) and self.requests[self.next].time <= time + tolerance:
            request = self.requests[self.next]
            self.next += 1
            named = self.rows_of(request.wells)
            if request.mode == "NO":
                self.once[named] = self.repeated[named] = self.first[named] = False  # type: ignore[call-arg]
            elif request.mode in ("REPT", "TIMESTEP"):
                self.repeated[named] = True  # type: ignore[call-arg]
            elif request.mode == "YES":
                self.once[named] = True  # type: ignore[call-arg]
            elif request.mode == "FOPN":
                self.first[named & ~self.opened] = True  # type: ignore[operator]
            else:
                # `WRFT`: with no names only the wells that have not opened yet
                if request.wells:
                    self.once[named & is_open] = True  # type: ignore[operator]
                self.first[named & ~is_open & ~self.opened] = True  # type: ignore[operator]

        due = is_open & (self.once | self.repeated | self.first)  # type: ignore[operator]
        self.once[:] = False
        self.first[is_open] = False  # type: ignore[call-arg]
        self.opened |= is_open  # type: ignore[operator]
        return np.flatnonzero(due).tolist()

    def skip_to(
        self, *, time: Number, tolerance: Number, is_open: NumberArray[OneDimension]
    ) -> None:
        """
        Takes the requests up to the time of a checkpoint, which the run before it wrote.

        :param time: The time of the checkpoint.
        :param tolerance: How close a time must be to count as reached.
        :param is_open: Whether each well is in effect and open.
        """
        self.get_due(time=time, tolerance=tolerance, is_open=is_open)


def find_rft_cut(*, path: Path, time: Number) -> Integer:
    """
    Finds where an RFT file is cut back to, to continue a run from a checkpoint.

    :param path: The file.
    :param time: The time of the checkpoint, in the unit of the file.
    :returns: The byte offset of the first group after the time, or the end of the whole records.
    """
    with RecordFile(path) as file:
        entries = file.entries
        for position in entries.positions("TIME"):
            entry = entries[int(position)]
            if file.read(entry)[0] > time * (1 + 1e-6) + 1e-6:  # type: ignore[operator]
                return entry.offset
        return file.valid_end


class RFTWriter:
    """Appends the groups of an RFT file. A date is written whole or not at all."""

    def __init__(
        self,
        *,
        path: Path,
        dimensions: tuple[Integer, Integer, Integer],
        unit_system: UnitSystem,
        formatted: Boolean = False,
        append: Boolean = False,
        keep_until: Integer | None = None,
        overwrite: Boolean = False,
        sync_interval: Number = 30.0,
    ) -> None:
        """
        :param path: The file.
        :param dimensions: The cells of the grid along `i`, `j` and `k`.
        :param unit_system: The unit system of the model.
        :param formatted: Whether to write text.
        :param append: Continue a file that is there.
        :param keep_until: With `append`, a byte offset at the end of a record to cut back to.
        :param overwrite: Without `append`, replace a file that is there.
        :param sync_interval: Seconds between the times the file is forced to disk.
        """
        self.dimensions = dimensions
        """The cells of the grid."""

        system = file_unit_system(unit_system)
        self.time_label = TIME_LABELS[system]
        """The unit of time in `WELLETC`."""

        self.labels = WELL_LABELS[system]
        """The other unit labels of `WELLETC`."""

        self.time_factor = to_file_factor(quantity=FileQuantity.TIME, unit_system=unit_system)
        """Takes a time of the model to the file."""

        self.pressure_factor = to_file_factor(
            quantity=FileQuantity.PRESSURE, unit_system=unit_system
        )
        """Takes a pressure of the model to the file."""

        self.writer = RecordWriter(
            path,
            formatted=formatted,
            append=append,
            keep_until=keep_until,
            group_end="SGAS",
            overwrite=overwrite,
            sync_interval=sync_interval,
        )
        """The writer of the records."""

    def add_date(
        self,
        *,
        time: Number,
        date: datetime.datetime,
        rows: typing.Sequence[int],
        wells: "CompiledWellSystem",
        pressure: NumberArray[OneDimension],
        water_saturation: NumberArray[OneDimension],
        gas_saturation: NumberArray[OneDimension],
        depths: NumberArray[OneDimension],
    ) -> None:
        """
        Adds the groups of the wells at one date and commits them.

        :param time: The elapsed time, in the unit of the model.
        :param date: The date of the time.
        :param rows: The rows of the wells to write.
        :param wells: The compiled wells.
        :param pressure: The pressure of each cell of the grid.
        :param water_saturation: The water saturation of each cell.
        :param gas_saturation: The gas saturation of each cell.
        :param depths: The depth of the centre of each cell.
        """
        nx, ny, _ = self.dimensions
        perforations = wells.perforations
        offsets = perforations.well_offsets
        add = self.writer.add
        written = False
        for row in rows:
            connections = np.arange(offsets[row], offsets[row + 1])
            connections = connections[
                (perforations.completion_statuses[connections] == 1)
                & (perforations.row_statuses[connections] == 1)
            ]
            if not connections.shape[0]:
                continue

            cells = perforations.cell_indices[connections]
            written = True
            add(
                name="TIME",
                values=[time * self.time_factor],
                element_type=ElementType.REAL,
            )
            add(
                name="DATE",
                values=[date.day, date.month, date.year],
                element_type=ElementType.INTEGER,
            )
            add(
                name="WELLETC",
                values=[
                    self.time_label,
                    str(wells.names[row])[:8],
                    "",
                    *self.labels[:2],
                    "R",
                    "STANDARD",
                    *self.labels[2:],
                ],
                element_type=ElementType.CHARACTER,
            )
            for name, numbers in (
                ("CONIPOS", cells % nx + 1),
                ("CONJPOS", (cells // nx) % ny + 1),
                ("CONKPOS", cells // (nx * ny) + 1),
            ):
                add(name=name, values=numbers, element_type=ElementType.INTEGER)  # type: ignore[arg-type]

            add(
                name="HOSTGRID",
                values=[""] * connections.shape[0],
                element_type=ElementType.CHARACTER,
            )
            for name, values in (
                ("DEPTH", depths[cells]),
                ("PRESSURE", pressure[cells] * self.pressure_factor),
                ("SWAT", water_saturation[cells]),
                ("SGAS", gas_saturation[cells]),
            ):
                add(name=name, values=values, element_type=ElementType.REAL)  # type: ignore[arg-type]

        if written:
            self.writer.commit()

    def close(self) -> None:
        """Forces the file to disk and closes it."""
        self.writer.close()
