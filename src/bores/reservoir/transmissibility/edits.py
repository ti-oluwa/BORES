"""
The transmissibilities a deck gives or edits: `TRANX`, `TRANY`, `TRANZ`, `EDITNNC` and `EDITNNCR`.

A deck's transmissibility is a flow transmissibility: it already holds the Darcy constant, so it
multiplies mobility and pressure difference directly, as the `NNC` transmissibilities do. The
faces of a grid hold the geometric one (permeability times area over length), so a deck value is
divided by the Darcy constant before it replaces a face.

`TRANX`, `TRANY` and `TRANZ` give the transmissibility between a cell and its neighbour in the
positive direction of the grid's indices. They are the transmissibility of the connection: they
replace what is computed from the grid and the permeability, and no multiplier is applied to them.
A `MULTIPLY` on them for cells the deck gives no value for multiplies what is computed, after every
other multiplier.
`EDITNNC` and `EDITNNCR` act on the connections between cells that are not neighbours in the
grid's indices: the ones `NNC` gives and the ones the grid makes across a fault. A multiplier
applies after every other multiplier, and a replacement is the final value.
"""

import typing
import warnings

import attrs
import numba
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.datastructures import GridDimensions
from bores.deck.core import DeckParseError
from bores.deck.file import DeckFile
from bores.deck.keywords.base import ArrayKeyword
from bores.errors import ValidationError
from bores.types import (
    BooleanArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import get_conversion_factors
from bores.utils import scale

__all__ = [
    "TransmissibilityEdits",
    "classify_connections",
    "edit_connections",
    "replace_face_transmissibilities",
]

CELL_KEYWORDS: tuple[str, str, str] = ("TRANX", "TRANY", "TRANZ")
"""The keywords that give the transmissibility toward the positive x, y and z neighbour."""


class Connections(typing.NamedTuple):
    """How a list of connections between two cells each sits in the grid's indices."""

    axis: IntArray[OneDimension]
    """
    For each connection, `0`, `1` or `2` when the two cells are neighbours along x, y or z, and
    `-1` when they are not neighbours.
    """

    low: IntArray[OneDimension]
    """The cell on the lower side of the connection (the one with the smaller index along `axis`)."""

    high: IntArray[OneDimension]
    """The cell on the higher side of the connection."""


@attrs.frozen(slots=True)
class TransmissibilityEdits:
    """The transmissibilities that a deck gives or edits, as flow transmissibilities."""

    unit_system: UnitSystem
    """Unit system of the transmissibilities."""

    x_transmissibilities: NumberArray[OneDimension] | None = None
    """
    Shape `(n_cells,)` - the transmissibility between each cell and its neighbour along the
    positive x direction (`TRANX`), `NaN` where the deck gives none. `None` when the deck has no
    `TRANX`.
    """

    y_transmissibilities: NumberArray[OneDimension] | None = None
    """The same along the positive y direction (`TRANY`)."""

    z_transmissibilities: NumberArray[OneDimension] | None = None
    """The same along the positive z direction (`TRANZ`), toward the next layer down."""

    x_multipliers: NumberArray[OneDimension] | None = None
    """
    Shape `(n_cells,)` - what a `MULTIPLY` on `TRANX` makes of the transmissibility computed for
    a cell that `TRANX` gives no value for, `1` where there is none. `None` when no `MULTIPLY`
    names `TRANX`.
    """

    y_multipliers: NumberArray[OneDimension] | None = None
    """The same along the positive y direction (`MULTIPLY` on `TRANY`)."""

    z_multipliers: NumberArray[OneDimension] | None = None
    """The same along the positive z direction (`MULTIPLY` on `TRANZ`)."""

    edited_cells: IntArray[TwoDimensions] = attrs.field(
        factory=lambda: np.empty((0, 2), dtype=np.int64)
    )
    """
    Shape `(n_edits, 2)` - the flat indices of the two cells of each connection edited, the
    multiplications (`EDITNNC`) first and the replacements (`EDITNNCR`) after them, each in the
    order the deck gives them.
    """

    edit_values: NumberArray[OneDimension] = attrs.field(factory=lambda: np.empty(0))
    """Shape `(n_edits,)` - the multiplier or the replacing transmissibility of each edit."""

    edit_replaces: BooleanArray[OneDimension] = attrs.field(
        factory=lambda: np.empty(0, dtype=np.bool_)
    )
    """Shape `(n_edits,)` - whether the edit sets the transmissibility, rather than multiplies it."""

    @property
    def has_cell_transmissibilities(self) -> bool:
        """Whether the deck gives `TRANX`, `TRANY` or `TRANZ`."""
        return any(
            array is not None
            for array in (
                self.x_transmissibilities,
                self.y_transmissibilities,
                self.z_transmissibilities,
                self.x_multipliers,
                self.y_multipliers,
                self.z_multipliers,
            )
        )

    @property
    def n_edits(self) -> int:
        """Number of connection edits (`EDITNNC` and `EDITNNCR` records)."""
        return len(self.edit_values)

    def get_cell_transmissibilities(
        self,
    ) -> tuple[
        NumberArray[OneDimension] | None,
        NumberArray[OneDimension] | None,
        NumberArray[OneDimension] | None,
    ]:
        """Returns the arrays of `TRANX`, `TRANY` and `TRANZ`, in that order."""
        return (
            self.x_transmissibilities,
            self.y_transmissibilities,
            self.z_transmissibilities,
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        dimensions: GridDimensions | None,
        unit_system: UnitSystem,
    ) -> Self | None:
        """
        Reads `TRANX`, `TRANY`, `TRANZ`, `EDITNNC` and `EDITNNCR` from a deck.

        :param deck_file: The deck to read.
        :param dimensions: The grid's extent, which gives the flat index of a cell. `None` when
            the grid is not structured.
        :param unit_system: The deck's unit system, which its transmissibilities are given in.
        :returns: The edits, or `None` if the deck has none of the keywords.
        :raises DeckParseError: If a record names a cell outside the grid.
        :raises ValidationError: If the deck gives a negative transmissibility, or the keywords
            need a grid with indices and `dimensions` is `None`.
        """
        names = (*CELL_KEYWORDS, "EDITNNC", "EDITNNCR")
        if not deck_file.has_any(*names):
            return None
        if dimensions is None:
            raise ValidationError(
                "`TRANX`, `TRANY`, `TRANZ`, `EDITNNC` and `EDITNNCR` name cells by their "
                "indices, so they need a grid that has them."
            )

        volume_factor = get_deck_volume_factor(unit_system)

        cell_arrays: list[NumberArray[OneDimension] | None] = []
        multiplier_arrays: list[NumberArray[OneDimension] | None] = []
        for name in CELL_KEYWORDS:
            values = deck_file.get(name)
            if values is None:
                cell_arrays.append(None)
                multiplier_arrays.append(None)
                continue

            if (values < 0.0).any():
                raise ValidationError(f"`{name}` has a negative transmissibility.")
            cell_arrays.append(typing.cast("NumberArray[OneDimension]", values * volume_factor))
            # Cells the deck gives no value for start at 1, so what the operators made of them
            # is a multiplier of what is computed
            multipliers = deck_file.get(ArrayKeyword(name, default_value=1.0))
            multiplier_arrays.append(
                None
                if multipliers is None or bool(np.all(multipliers[np.isnan(values)] == 1.0))
                else typing.cast("NumberArray[OneDimension]", multipliers)
            )

        cells: list[tuple[Integer, Integer]] = []
        values_list: list[Number] = []
        replaces: list[bool] = []
        for name, item, replace in (
            ("EDITNNC", "transmissibility_multiplier", False),
            ("EDITNNCR", "transmissibility", True),
        ):
            for index, record in enumerate(deck_file.get(name) or (), start=1):
                pair = []
                for suffix in ("1", "2"):
                    i, j, k = record[f"i{suffix}"], record[f"j{suffix}"], record[f"k{suffix}"]
                    if not (
                        1 <= i <= dimensions.nx
                        and 1 <= j <= dimensions.ny
                        and 1 <= k <= dimensions.nz
                    ):
                        raise DeckParseError(
                            f"`{name}` record {index} names the cell ({i}, {j}, {k}), which is "
                            f"outside the {dimensions.nx}x{dimensions.ny}x{dimensions.nz} grid."
                        )
                    pair.append(
                        (i - 1) + (j - 1) * dimensions.nx + (k - 1) * dimensions.nx * dimensions.ny
                    )

                value = record[item]
                if value < 0.0:
                    raise ValidationError(f"`{name}` record {index} has a negative value.")
                cells.append((pair[0], pair[1]))
                values_list.append(value * volume_factor if replace else value)
                replaces.append(replace)

        return cls(
            unit_system=unit_system,
            x_transmissibilities=cell_arrays[0],
            y_transmissibilities=cell_arrays[1],
            z_transmissibilities=cell_arrays[2],
            x_multipliers=multiplier_arrays[0],
            y_multipliers=multiplier_arrays[1],
            z_multipliers=multiplier_arrays[2],
            edited_cells=np.asarray(cells, dtype=np.int64).reshape(-1, 2),  # type: ignore[arg-type]
            edit_values=np.asarray(values_list, dtype=np.float64),  # type: ignore[arg-type]
            edit_replaces=np.asarray(replaces, dtype=np.bool_),  # type: ignore[arg-type]
        )

    def convert(self, target: UnitSystem, /, *, table: UnitConversionTable | None = None) -> Self:
        """
        Returns the edits in another unit system.

        Only the transmissibilities change: a flow transmissibility is a rate over a pressure
        drop and a mobility. The multipliers are the same in any unit system.

        :param target: The unit system to convert to.
        :param table: Conversion table, or `None` for the default.
        :returns: These edits if `target` is their unit system, otherwise converted ones.
        """
        if target == self.unit_system:
            return self
        factors = get_conversion_factors(self.unit_system, target, table=table)
        factor = factors["reservoir_rate"] * factors["viscosity"] / factors["pressure"]
        return attrs.evolve(
            self,
            unit_system=target,
            x_transmissibilities=scale(self.x_transmissibilities, factor),
            y_transmissibilities=scale(self.y_transmissibilities, factor),
            z_transmissibilities=scale(self.z_transmissibilities, factor),
            edit_values=np.where(
                self.edit_replaces, scale(self.edit_values, factor), self.edit_values
            ),
        )


def get_deck_volume_factor(unit_system: UnitSystem) -> Number:
    """
    Returns what turns a deck's reservoir volume into the internal volume unit.

    A `FIELD` deck gives reservoir volume in barrels and the model works in cubic feet.

    :param unit_system: The deck's unit system.
    :returns: The factor.
    """
    return c.BARRELS_TO_CUBIC_FEET if unit_system == UnitSystem.FIELD else 1.0


def classify_connections(
    first: IntArray[OneDimension],
    second: IntArray[OneDimension],
    *,
    n_columns: Integer,
    n_rows: Integer,
) -> Connections:
    """
    Finds which connections join cells that are next to each other in the grid's indices.

    :param first: Flat index of the first cell of each connection.
    :param second: Flat index of the second cell of each connection.
    :param n_columns: Number of cells along x.
    :param n_rows: Number of cells along y.
    :returns: For each connection, its axis (`-1` when not neighbours) and its lower and higher
        cell.
    """
    layer = n_columns * n_rows
    first_i, second_i = first % n_columns, second % n_columns
    first_j, second_j = (first // n_columns) % n_rows, (second // n_columns) % n_rows
    first_k, second_k = first // layer, second // layer
    steps = (second_i - first_i, second_j - first_j, second_k - first_k)
    adjacent = (np.abs(steps[0]) + np.abs(steps[1]) + np.abs(steps[2])) == 1
    axis = np.where(steps[0] != 0, 0, np.where(steps[1] != 0, 1, 2))
    axis = np.where(adjacent, axis, -1)
    step = np.where(axis == 0, steps[0], np.where(axis == 1, steps[1], steps[2]))
    ascending = step > 0
    return Connections(
        axis=axis,  # type: ignore[arg-type]
        low=np.where(ascending, first, second),  # type: ignore[arg-type]
        high=np.where(ascending, second, first),  # type: ignore[arg-type]
    )


def replace_face_transmissibilities(
    edits: TransmissibilityEdits,
    *,
    interior_transmissibilities: NumberArray[OneDimension],
    face_cells: IntArray[TwoDimensions],
    n_columns: Integer,
    n_rows: Integer,
    darcy_constant: Number,
) -> None:
    """
    Replaces the transmissibility of the interior faces the deck's `TRANX`, `TRANY` and `TRANZ`
    give a value for.

    A face joins two cells that are neighbours along an axis, and takes the value of the one on
    the lower side. When several faces join the same two cells (a fault splits the shared side),
    the value is shared out between them in proportion to what was computed, so the connection as
    a whole has the value the deck gives.

    :param edits: The deck's transmissibilities, in the unit system of the transmissibilities.
    :param interior_transmissibilities: Shape `(n_interior,)` geometric transmissibility of each
        interior face. Changed in place.
    :param face_cells: Shape `(n_interior, 2)` owner and neighbour cell of each interior face.
    :param n_columns: Number of cells along x.
    :param n_rows: Number of cells along y.
    :param darcy_constant: Converts a geometric transmissibility to a flow transmissibility.
    """
    if not edits.has_cell_transmissibilities or len(face_cells) == 0:
        return

    connections = classify_connections(
        face_cells[:, 0],  # type: ignore[arg-type]
        face_cells[:, 1],  # type: ignore[arg-type]
        n_columns=n_columns,
        n_rows=n_rows,
    )
    n_cells = max(int(face_cells.max()) + 1, 1)
    multipliers = (edits.x_multipliers, edits.y_multipliers, edits.z_multipliers)
    for axis, values in enumerate(edits.get_cell_transmissibilities()):
        if values is None:
            continue

        faces = np.flatnonzero(connections.axis == axis)
        wanted = values[connections.low[faces]]
        given = ~np.isnan(wanted)
        scaling = multipliers[axis]
        if scaling is not None:
            # A face the deck gives no value for is multiplied, one it gives is replaced below
            kept = faces[~given]
            interior_transmissibilities[kept] *= scaling[connections.low[kept]]

        faces, wanted = faces[given], wanted[given]
        if len(faces) == 0:
            continue

        keys = connections.low[faces].astype(np.int64) * n_cells + connections.high[faces]
        _, group, counts = np.unique(keys, return_inverse=True, return_counts=True)
        computed = interior_transmissibilities[faces].astype(np.float64)
        totals = np.bincount(group, weights=computed, minlength=len(counts))
        target = wanted / darcy_constant
        has_total = totals[group] > 0.0
        share = np.where(
            has_total,
            computed / np.where(has_total, totals[group], 1.0),
            1.0 / counts[group],
        )
        interior_transmissibilities[faces] = target * share


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_edit_records(
    flow: NumberArray[OneDimension],
    order: IntArray[OneDimension],
    lower: IntArray[OneDimension],
    upper: IntArray[OneDimension],
    edit_values: NumberArray[OneDimension],
    edit_replaces: BooleanArray[OneDimension],
) -> Integer:
    """
    Applies the records one after the other, so that a pair edited twice gets both edits in order.

    :param flow: Shape `(n_connections,)` flow transmissibility of each connection. Changed in
        place.
    :param order: Shape `(n_connections,)` the connections sorted by the pair of cells they join.
    :param lower: Shape `(n_edits,)` first position in `order` of the connections of each record.
    :param upper: Shape `(n_edits,)` position in `order` after the last of them.
    :param edit_values: Shape `(n_edits,)` multiplier or replacement of each record.
    :param edit_replaces: Shape `(n_edits,)` `True` for a replacement, `False` for a multiplier.
    :returns: The number of records that matched no connection.
    """
    unmatched = 0
    for edit in range(edit_values.shape[0]):
        count = upper[edit] - lower[edit]
        if count == 0:
            unmatched += 1
            continue

        if not edit_replaces[edit]:
            for position in range(lower[edit], upper[edit]):
                flow[order[position]] *= edit_values[edit]
            continue

        total = 0.0
        for position in range(lower[edit], upper[edit]):
            total += flow[order[position]]
        for position in range(lower[edit], upper[edit]):
            if total > 0.0:
                flow[order[position]] *= edit_values[edit] / total
            else:
                flow[order[position]] = edit_values[edit] / count
    return unmatched


def edit_connections(
    edits: TransmissibilityEdits,
    *,
    interior_transmissibilities: NumberArray[OneDimension],
    face_cells: IntArray[TwoDimensions],
    nnc_transmissibilities: NumberArray[OneDimension] | None,
    nnc_cells: IntArray[TwoDimensions] | None,
    n_columns: Integer,
    n_rows: Integer,
    darcy_constant: Number,
) -> Integer:
    """
    Applies the `EDITNNC` and `EDITNNCR` records to the connections between cells that are not
    neighbours in the grid's indices.

    Those are the deck's `NNC` connections and the interior faces between such cells (across a
    fault). The two cells of a record may be given in either order. A record for a pair of cells
    that has no such connection changes nothing. When a pair has several connections, a
    multiplier scales each, and a replacement is shared out in proportion to what they have.

    :param edits: The deck's edits, in the unit system of the transmissibilities.
    :param interior_transmissibilities: Shape `(n_interior,)` geometric transmissibility of each
        interior face. Changed in place.
    :param face_cells: Shape `(n_interior, 2)` owner and neighbour cell of each interior face.
    :param nnc_transmissibilities: Shape `(n_nnc,)` flow transmissibility of each `NNC`
        connection, changed in place, or `None`.
    :param nnc_cells: Shape `(n_nnc, 2)` cells of each `NNC` connection, or `None`.
    :param n_columns: Number of cells along x.
    :param n_rows: Number of cells along y.
    :param darcy_constant: Converts a geometric transmissibility to a flow transmissibility.
    :returns: The number of records that matched no connection.
    """
    n_edits = edits.n_edits
    if n_edits == 0:
        return 0

    n_cells = 1 + int(
        max(
            face_cells.max() if len(face_cells) else 0,
            nnc_cells.max() if nnc_cells is not None and len(nnc_cells) else 0,
            edits.edited_cells.max(),
        )
    )
    connections = classify_connections(
        face_cells[:, 0],  # type: ignore[arg-type]
        face_cells[:, 1],  # type: ignore[arg-type]
        n_columns=n_columns,
        n_rows=n_rows,
    )
    faces = np.flatnonzero(connections.axis < 0)
    n_faces = len(faces)
    n_nnc = 0 if nnc_cells is None else len(nnc_cells)
    first = np.concatenate(
        [face_cells[faces, 0], nnc_cells[:, 0]] if n_nnc else [face_cells[faces, 0]]  # type: ignore[arg-type]
    )
    second = np.concatenate(
        [face_cells[faces, 1], nnc_cells[:, 1]] if n_nnc else [face_cells[faces, 1]]  # type: ignore[arg-type]
    )
    keys = np.minimum(first, second).astype(np.int64) * n_cells + np.maximum(first, second)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]

    flow = np.concatenate([
        interior_transmissibilities[faces].astype(np.float64) * darcy_constant,
        (
            np.asarray(nnc_transmissibilities, dtype=np.float64)
            if n_nnc
            else np.empty(0, dtype=np.float64)
        ),
    ])
    pair_keys = np.minimum(edits.edited_cells[:, 0], edits.edited_cells[:, 1]).astype(
        np.int64
    ) * n_cells + np.maximum(edits.edited_cells[:, 0], edits.edited_cells[:, 1])
    lower = np.searchsorted(sorted_keys, pair_keys, side="left")
    upper = np.searchsorted(sorted_keys, pair_keys, side="right")

    unmatched = apply_edit_records(
        flow=flow,
        order=order,
        lower=lower,
        upper=upper,
        edit_values=np.ascontiguousarray(edits.edit_values, dtype=np.float64),
        edit_replaces=np.ascontiguousarray(edits.edit_replaces, dtype=np.bool_),
    )

    interior_transmissibilities[faces] = flow[:n_faces] / darcy_constant
    if n_nnc and nnc_transmissibilities is not None:
        nnc_transmissibilities[:] = flow[n_faces:]
    if unmatched:
        warnings.warn(
            f"{unmatched} `EDITNNC` or `EDITNNCR` record(s) name two cells that have no "
            "non-neighbour connection, so they change nothing.",
            stacklevel=2,
        )
    return unmatched
