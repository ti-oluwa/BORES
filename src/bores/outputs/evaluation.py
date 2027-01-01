"""
Reading the vectors of a summary row.

A summary file has one value for each vector at each step, and a case can record thousands of
vectors. Reading each through its own call looks the well, the cell and the workspace up again
every time. `RowReader` looks them up once, when it first reads a row, and then reads each kind
of vector together: the block vectors of one kind with one gather from the array they all read,
the well vectors of one kind with one gather from the arrays of the wells, and the rest, which are
few (the field and region vectors share what they compute through the context), one by one. The
values are the ones a call of each vector gives, to the last bit.
"""

import typing

import attrs
import numpy as np

from bores.outputs.records.shapes import as_whole_vector
from bores.reservoir.summary import BlockVector
from bores.schedule.base import ScheduleContext
from bores.schedule.summary import Summary, get_workspace
from bores.types import Boolean, IntArray, Integer, NumberArray, OneDimension
from bores.wells.summary import WellVector

__all__ = ["RowReader"]

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel
    from bores.simulation.case.workspace import SimulationWorkspace
    from bores.wells.runtime.compile import CompiledWellSystem

OnError = typing.Callable[["Summary[CompiledBlackOilModel]", Exception], None]
"""What `RowReader.read` calls with a vector it could not read and the error."""


@attrs.define(slots=True)
class BlockGroup:
    """The block vectors of one kind, which read one array of every cell."""

    prototype: BlockVector
    """One of the vectors, which says how the array is found."""

    members: list[BlockVector]
    """The vectors, in the order of `positions`."""

    positions: IntArray[OneDimension]
    """Where each vector's value goes in the row."""

    cells: IntArray[OneDimension]
    """The flat index of each vector's cell."""

    buffer: NumberArray[OneDimension]
    """Where the gathered values are put before they go into the row, reused at every row."""

    gathers: Boolean = True
    """Whether the vectors read an array of every cell. `False` once one is found that does not."""


@attrs.define(slots=True)
class WellGroup:
    """The well vectors of one kind, which read the arrays of the wells together."""

    kind: type[WellVector]
    """The class of the vectors, which reads many wells in `get_values`."""

    members: list[WellVector]
    """The vectors, in the order of `positions`."""

    positions: IntArray[OneDimension]
    """Where each vector's value goes in the row."""

    well_rows: IntArray[OneDimension]
    """The row of each vector's well in the compiled wells."""

    other_kind: IntArray[OneDimension]
    """Which of the vectors are of a well of the other kind (a producer's rate of an injector),
    which read `0`."""

    buffer: NumberArray[OneDimension]
    """Where the values are put before they go into the row, reused at every row."""


@attrs.define(slots=True)
class WellEntry:
    """A well vector with the row of its well found."""

    position: Integer
    """Where the vector's value goes in the row."""

    quantity: WellVector
    """The vector."""

    well_row: Integer
    """The row of the vector's well in the compiled wells."""


@attrs.define(slots=True)
class SingleEntry:
    """A vector that is read with a call of its own."""

    position: Integer
    """Where the vector's value goes in the row."""

    quantity: "Summary[CompiledBlackOilModel]"
    """The vector."""


class RowReader:
    """
    Reads the vectors of a summary row into an array. Make it with the vectors in the order of
    the row, and call `read` for each row. Nothing is made for a row beyond the temporary arrays
    of a gather.
    """

    def __init__(self, *, quantities: typing.Sequence["Summary[CompiledBlackOilModel]"]) -> None:
        """
        :param quantities: The vectors, in the order of the row.
        """
        self.quantities = list(quantities)
        """The vectors, in the order of the row."""

        self.wells_names: tuple[str, ...] | None = None
        """The names of the wells the entries were found in, `None` for a model with none."""

        self.blocks: list[BlockGroup] = []
        """The block vectors that are read together."""

        self.well_groups: list[WellGroup] = []
        """The well vectors that are read together."""

        self.wells: list[WellEntry] = []
        """The well vectors that are read one by one."""

        self.singles: list[SingleEntry] = []
        """The vectors that are read one by one."""

        self.prepared = False
        """Whether the entries have been found."""

    def prepare(self, *, model: "CompiledBlackOilModel") -> None:
        """
        Finds the wells and cells of the vectors in the model, and groups the vectors by kind.

        :param model: The model the vectors are read from.
        """
        wells = model.wells
        self.wells_names = wells.names if wells is not None else None
        self.prepared = True
        self.blocks = []
        self.well_groups = []
        self.wells = []
        self.singles = []
        members: dict[type[BlockVector], list[tuple[int, BlockVector, Integer]]] = {}
        well_members: dict[type[WellVector], list[tuple[int, WellVector, Integer]]] = {}
        for position, quantity in enumerate(self.quantities):
            if isinstance(quantity, BlockVector):
                try:
                    cell = quantity.locate_cell(model=model)
                except Exception:
                    # Read on its own, so that the vector raises and is recorded as it would be
                    self.singles.append(SingleEntry(position=position, quantity=quantity))
                else:
                    members.setdefault(type(quantity), []).append((position, quantity, cell))
            elif isinstance(quantity, WellVector) and wells is not None:
                try:
                    well_row = wells.well_row(name=quantity.well_name)
                except Exception:
                    self.singles.append(SingleEntry(position=position, quantity=quantity))
                else:
                    if type(quantity).gathers:
                        well_members.setdefault(type(quantity), []).append((
                            position,
                            quantity,
                            well_row,
                        ))
                    else:
                        self.wells.append(
                            WellEntry(position=position, quantity=quantity, well_row=well_row)
                        )
            else:
                self.singles.append(SingleEntry(position=position, quantity=quantity))

        for kind, found_wells in well_members.items():
            assert wells is not None
            kinds = wells.well_kinds
            well_rows = as_whole_vector(
                np.array([row for _, _, row in found_wells], dtype=np.intp)
            )
            wanted = kind.kind
            self.well_groups.append(
                WellGroup(
                    kind=kind,
                    members=[quantity for _, quantity, _ in found_wells],
                    positions=as_whole_vector(
                        np.array([position for position, _, _ in found_wells], dtype=np.intp)
                    ),
                    well_rows=well_rows,
                    other_kind=as_whole_vector(
                        np.flatnonzero(kinds[well_rows] != wanted.value).astype(np.intp)
                    )
                    if wanted is not None
                    else as_whole_vector(np.empty(0, dtype=np.intp)),
                    buffer=np.empty(len(found_wells), dtype=np.float64),
                )
            )

        for found in members.values():
            self.blocks.append(
                BlockGroup(
                    prototype=found[0][1],
                    members=[quantity for _, quantity, _ in found],
                    positions=as_whole_vector(
                        np.array([position for position, _, _ in found], dtype=np.intp)
                    ),
                    cells=as_whole_vector(np.array([cell for _, _, cell in found], dtype=np.intp)),
                    buffer=np.empty(len(found), dtype=np.float64),
                )
            )

    def read(
        self,
        *,
        model: "CompiledBlackOilModel",
        context: ScheduleContext,
        out: NumberArray[OneDimension],
        on_error: OnError,
    ) -> None:
        """
        Reads every vector into `out`. A vector that raises is `NaN` there, and `on_error` is
        called with it and the error.

        :param model: The model the vectors are read from.
        :param context: The context of the row, which carries the run's workspace and what the
            vectors share.
        :param out: Shape `(len(quantities),)`. Where the values go.
        :param on_error: Called for each vector that could not be read.
        """
        wells = model.wells
        if (
            not self.prepared
            or (wells.names if wells is not None else None) is not self.wells_names
        ):
            self.prepare(model=model)

        try:
            workspace = get_workspace(context=context)
        except Exception:
            # Each vector reports the same failure as its own call would
            for position, quantity in enumerate(self.quantities):
                self.read_alone(
                    position=position,
                    quantity=quantity,
                    model=model,
                    context=context,
                    out=out,
                    on_error=on_error,
                )
            return

        for group in self.blocks:
            if group.gathers:
                try:
                    cells = group.prototype.get_cells(
                        model=model, workspace=workspace, context=context
                    )
                    if cells is None:
                        group.gathers = False
                    else:
                        np.take(cells, group.cells, out=group.buffer, mode="clip")
                        if group.prototype.fills_unknown_with_zero:
                            np.copyto(group.buffer, 0.0, where=np.isnan(group.buffer))
                        out[group.positions] = group.buffer
                        continue
                except Exception:
                    # Read one by one below, so each vector raises as its own call would
                    pass

            for position, quantity in zip(group.positions.tolist(), group.members, strict=True):
                self.read_alone(
                    position=position,
                    quantity=quantity,
                    model=model,
                    context=context,
                    out=out,
                    on_error=on_error,
                )

        if wells is not None:
            for group in self.well_groups:
                if self.read_well_group(group=group, workspace=workspace, out=out):
                    continue

                for position, quantity, well_row in zip(
                    group.positions.tolist(), group.members, group.well_rows.tolist(), strict=True
                ):
                    self.read_well(
                        entry=WellEntry(position=position, quantity=quantity, well_row=well_row),
                        wells=wells,
                        workspace=workspace,
                        out=out,
                        on_error=on_error,
                    )

            for entry in self.wells:
                self.read_well(
                    entry=entry, wells=wells, workspace=workspace, out=out, on_error=on_error
                )

        for entry in self.singles:
            self.read_alone(
                position=entry.position,
                quantity=entry.quantity,
                model=model,
                context=context,
                out=out,
                on_error=on_error,
            )

    @staticmethod
    def read_well_group(
        *, group: WellGroup, workspace: "SimulationWorkspace", out: NumberArray[OneDimension]
    ) -> Boolean:
        """
        Reads the well vectors of one kind with one gather.

        :param group: The vectors.
        :param workspace: The run's workspace.
        :param out: The row.
        :returns: Whether the values are in the row. `False` if a rate vector is `NaN` or the
            gather raised, in which case nothing is written and each vector is read on its own,
            where it is `0` or raises as its own call would.
        """
        try:
            group.kind.get_values(well_rows=group.well_rows, workspace=workspace, out=group.buffer)
            if group.other_kind.size:
                group.buffer[group.other_kind] = 0.0

            if group.kind.is_rate and np.isnan(group.buffer.sum()):
                return False
        except Exception:
            return False

        out[group.positions] = group.buffer
        return True

    @staticmethod
    def read_well(
        *,
        entry: WellEntry,
        wells: "CompiledWellSystem",
        workspace: "SimulationWorkspace",
        out: NumberArray[OneDimension],
        on_error: OnError,
    ) -> None:
        """
        Reads one well vector with the well already found.

        :param entry: The vector, its place in the row and its well's row.
        :param wells: The model's compiled wells.
        :param workspace: The run's workspace.
        :param out: The row.
        :param on_error: Called if the vector raises.
        """
        try:
            out[entry.position] = entry.quantity.read(
                wells=wells, well_row=entry.well_row, workspace=workspace
            )
        except Exception as error:
            out[entry.position] = np.nan
            on_error(entry.quantity, error)

    @staticmethod
    def read_alone(
        *,
        position: Integer,
        quantity: "Summary[CompiledBlackOilModel]",
        model: "CompiledBlackOilModel",
        context: ScheduleContext,
        out: NumberArray[OneDimension],
        on_error: OnError,
    ) -> None:
        """
        Reads one vector with a call of its own.

        :param position: Where the value goes in `out`.
        :param quantity: The vector.
        :param model: The model the vector is read from.
        :param context: The context of the row.
        :param out: The row.
        :param on_error: Called if the vector raises.
        """
        try:
            out[position] = quantity(model, context)
        except Exception as error:
            out[position] = np.nan
            on_error(quantity, error)
