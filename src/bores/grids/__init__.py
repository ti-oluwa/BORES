"""
Grids: the shape of the reservoir, cut into cells.

A grid knows where every cell is, how big it is, which cells touch which, and which are active.
You can make a box with `make_cartesian_grid`, follow faults and dipping layers with
`make_corner_point_grid`, use unstructured cells with `make_polyhedral_grid` and
`make_voronoi_grid`, and read or write GRDECL geometry with `load_grdecl` and `dump_grdecl`.

```python
import bores

grid = bores.make_cartesian_grid(
    nx=4, ny=3, nz=2, dx=100.0, dy=100.0, dz=10.0, origin=(0.0, 0.0, 5000.0)
)
print(grid.n_cells, grid.dimensions, grid.get_cell_center_at(0, 0, 0))
```

Cells are numbered with `i` fastest and `k` slowest, and indices count from 0.
"""

from bores.grids.base import CellStatus, ConnectionType, Grid
from bores.grids.factories import (
    make_cartesian_grid,
    make_corner_point_grid,
    make_polyhedral_grid,
    make_voronoi_grid,
    rederive_corner_point_arrays,
)
from bores.grids.io import dump_grdecl, load_grdecl

__all__ = [
    "CellStatus",
    "ConnectionType",
    "Grid",
    "dump_grdecl",
    "load_grdecl",
    "make_cartesian_grid",
    "make_corner_point_grid",
    "make_polyhedral_grid",
    "make_voronoi_grid",
    "rederive_corner_point_arrays",
]
