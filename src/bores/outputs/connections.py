"""
Sorting the connections the solver uses into what a grid file and a static properties file hold.

The solver joins every pair of cells it connects in one list. A file wants them in two: the
transmissibility of a cell towards its next cell along `i`, `j` and `k` (`TRANX`, `TRANY`,
`TRANZ`), and, for every other pair (a fault, or a connection the deck made), a list of the
pairs in the grid file and their transmissibilities in the properties file, in the same order.
"""

import attrs
import numpy as np

from bores.outputs.records.shapes import as_number_vector, as_whole_vector
from bores.types import (
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = ["MINIMUM_PAIR_TRANSMISSIBILITY", "SortedConnections", "sort_connections"]

MINIMUM_PAIR_TRANSMISSIBILITY = 1.0e-6
"""The transmissibility, in the unit of the files, below which a pair outside the neighbours of the
index is left out of the list of pairs: it carries no flow worth a connection."""


@attrs.frozen(kw_only=True, slots=True)
class SortedConnections:
    """The connections of a run, as a grid file and a static properties file hold them."""

    transmissibility_x: NumberArray[OneDimension]
    """For every cell of the grid, the flow transmissibility to the next cell along `i`, `0` where
    there is none."""

    transmissibility_y: NumberArray[OneDimension]
    """For every cell of the grid, the flow transmissibility to the next cell along `j`."""

    transmissibility_z: NumberArray[OneDimension]
    """For every cell of the grid, the flow transmissibility to the next cell along `k`."""

    first_cells: IntArray[OneDimension]
    """The lower natural index of each pair that is not of neighbours in the index, ascending."""

    second_cells: IntArray[OneDimension]
    """The higher natural index of each of those pairs."""

    pair_transmissibility: NumberArray[OneDimension]
    """The flow transmissibility of each of those pairs, the sum of what joins them."""


def sort_connections(
    *,
    rows: IntArray[TwoDimensions],
    transmissibility: NumberArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    dimensions: tuple[Integer, Integer, Integer],
    minimum_pair_transmissibility: Number = 0.0,
) -> SortedConnections:
    """
    Sorts connections into the transmissibilities of neighbours and the list of other pairs.

    Several connections between the same two cells (a face cut by a fault into pieces) are added.
    Two cells of one column with only inactive cells between them (a pinch-out, or cells too small
    to be active) are neighbours along `k`: the cell above holds their transmissibility.

    :param rows: Shape `(connections, 2)`: the two rows of each connection.
    :param transmissibility: The flow transmissibility of each connection.
    :param row_to_cell: The natural index of the cell of each row.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param minimum_pair_transmissibility: Pairs outside the neighbours whose summed
        transmissibility is below this are left out of the list of pairs.
    :returns: The sorted connections.
    """
    nx, ny, nz = dimensions
    n_cells = nx * ny * nz
    first = as_whole_vector(row_to_cell[rows[:, 0]].astype(np.int64))
    second = as_whole_vector(row_to_cell[rows[:, 1]].astype(np.int64))
    low = np.minimum(first, second)
    high = np.maximum(first, second)
    step = high - low

    along_i = (step == 1) & (low % nx != nx - 1)
    along_j = (step == nx) & ((low // nx) % ny != ny - 1)
    layer = nx * ny
    along_k = (step == layer) & ~along_j
    # Cells of one column are `layer` apart, and they are neighbours when no active cell is
    # between them
    across_gap = (step > layer) & (step % layer == 0)
    if across_gap.any():
        active = np.zeros(n_cells, dtype=np.int64)
        active[np.unique(row_to_cell.astype(np.int64))] = 1
        # Active cells above each cell in its column, the cell included
        above = np.cumsum(active.reshape(nz, layer), axis=0).reshape(-1)
        between = above[high - layer] - above[low]
        along_k |= across_gap & (between == 0)

    def accumulate(selected: IntArray[OneDimension]) -> NumberArray[OneDimension]:
        return as_number_vector(
            np.bincount(low[selected], weights=transmissibility[selected], minlength=n_cells)
        )

    neighbours = along_i | along_j | along_k
    others = np.flatnonzero(~neighbours)
    pairs = low[others] * n_cells + high[others]
    unique, inverse = np.unique(pairs, return_inverse=True)
    sums = np.bincount(inverse, weights=transmissibility[others], minlength=unique.shape[0])
    kept = sums >= minimum_pair_transmissibility
    unique, sums = unique[kept], sums[kept]
    return SortedConnections(
        transmissibility_x=accumulate(as_whole_vector(np.flatnonzero(along_i))),
        transmissibility_y=accumulate(as_whole_vector(np.flatnonzero(along_j))),
        transmissibility_z=accumulate(as_whole_vector(np.flatnonzero(along_k))),
        first_cells=as_whole_vector(unique // n_cells),
        second_cells=as_whole_vector(unique % n_cells),
        pair_transmissibility=as_number_vector(sums),
    )
