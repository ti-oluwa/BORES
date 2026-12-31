"""Tests for `bores.outputs.connections`."""

import numpy as np

from bores.outputs.connections import sort_connections


class TestSortConnections:
    def test_neighbours_along_each_axis_go_to_the_cell_they_start_from(self) -> None:
        # A 2 x 2 x 2 grid whose cells are all active, so a row is its cell
        rows = np.array([[0, 1], [2, 0], [0, 4], [1, 5]], dtype=np.int32)
        sorted_connections = sort_connections(
            rows=rows,
            transmissibility=np.array([1.0, 2.0, 3.0, 4.0]),
            row_to_cell=np.arange(8, dtype=np.int32),
            dimensions=(2, 2, 2),
        )
        assert sorted_connections.transmissibility_x[0] == 1.0
        assert sorted_connections.transmissibility_y[0] == 2.0
        assert sorted_connections.transmissibility_z[0] == 3.0
        assert sorted_connections.transmissibility_z[1] == 4.0
        assert sorted_connections.first_cells.shape[0] == 0

    def test_other_pairs_are_listed_once_with_what_joins_them_added(self) -> None:
        # Cell 1 and cell 2 are neighbours in the index but not in the grid (the end of a row)
        rows = np.array([[1, 2], [2, 1], [0, 3]], dtype=np.int32)
        sorted_connections = sort_connections(
            rows=rows,
            transmissibility=np.array([1.0, 2.0, 5.0]),
            row_to_cell=np.arange(8, dtype=np.int32),
            dimensions=(2, 2, 2),
        )
        assert sorted_connections.first_cells.tolist() == [0, 1]
        assert sorted_connections.second_cells.tolist() == [3, 2]
        assert sorted_connections.pair_transmissibility.tolist() == [5.0, 3.0]
        assert not sorted_connections.transmissibility_x.any()

    def test_rows_are_mapped_to_the_cells_of_the_grid(self) -> None:
        sorted_connections = sort_connections(
            rows=np.array([[0, 1]], dtype=np.int32),
            transmissibility=np.array([7.0]),
            row_to_cell=np.array([4, 5], dtype=np.int32),
            dimensions=(2, 2, 2),
        )
        assert sorted_connections.transmissibility_x[4] == 7.0
