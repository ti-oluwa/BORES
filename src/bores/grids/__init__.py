"""
Grids: the shape/mesh of the reservoir, cut into cells.

A grid knows where every cell is, how big it is, which cells touch which, and which are active.

You can make a box with `make_cartesian_grid`, follow faults and dipping layers with
`make_corner_point_grid`, use unstructured cells with `make_polyhedral_grid` and
`make_voronoi_grid` (`make_hexagonal_seeds` and `refine_seeds_around_wells`
place its points), and read or write GRDECL geometry with `load_grdecl` and `dump_grdecl`.

```python
import bores

grid = bores.make_cartesian_grid(
    nx=4,
    ny=3,
    nz=2,
    dx=100.0,
    dy=100.0,
    dz=10.0,
    origin=(0.0, 0.0, 5000.0),
)
print(grid.n_cells, grid.dimensions, grid.get_cell_center_at(0, 0, 0))
```

Cells are numbered with `i` fastest and `k` slowest, and indices count from 0.
"""

import typing

from bores.exports import export_lazily
from bores.grids.base import CellStatus as CellStatus
from bores.grids.base import ConnectionType as ConnectionType
from bores.grids.base import Grid as Grid
from bores.grids.factories import make_cartesian_grid as make_cartesian_grid
from bores.grids.factories import make_corner_point_grid as make_corner_point_grid
from bores.grids.factories import make_hexagonal_seeds as make_hexagonal_seeds
from bores.grids.factories import make_polyhedral_grid as make_polyhedral_grid
from bores.grids.factories import make_radial_seeds as make_radial_seeds
from bores.grids.factories import make_voronoi_grid as make_voronoi_grid
from bores.grids.factories import merge_seeds as merge_seeds
from bores.grids.factories import (
    rederive_corner_point_arrays as rederive_corner_point_arrays,
)
from bores.grids.factories import refine_seeds_around_wells as refine_seeds_around_wells
from bores.grids.io import dump_grdecl as dump_grdecl
from bores.grids.io import load_grdecl as load_grdecl

if typing.TYPE_CHECKING:
    from bores.grids.utils import make_pyvista_mesh as make_pyvista_mesh
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
