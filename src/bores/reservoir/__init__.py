"""
The reservoir: its grid, its rock, its regions and its starting conditions.

`make_reservoir` makes one from a grid and plain numbers, and `Rock`, `Regions` and `Reservoir`
let you set everything yourself. You can also add faults, aquifers and boundary conditions, set the
equilibrium a run starts from (`make_equilibrium`, `Equilibrium`), and record pressures,
saturations and volumes in place while it runs.

```python
import bores

grid = bores.make_cartesian_grid(
    nx=5,
    ny=5,
    nz=2,
    dx=100.0,
    dy=100.0,
    dz=10.0,
    origin=(0.0, 0.0, 5000.0),
)
satfunc = bores.make_satfunc_from_tables(
    water_saturation=[0.2, 0.5, 1.0],
    water_relperm=[0.0, 0.2, 1.0],
    oil_water_relperm=[1.0, 0.3, 0.0],
)
reservoir = bores.make_reservoir(
    grid,
    porosity=0.2,
    permeability=bores.layers(grid, [200.0, 50.0]),
    satfunc=satfunc,
    rock_compressibility=3e-6,
    reference_pressure=2000.0,
)
print(reservoir.rock.porosity.size)
```
"""

import typing

from bores.exports import export_lazily
from bores.reservoir.boundary import BoundaryCondition as BoundaryCondition
from bores.reservoir.boundary import BoundaryConditions as BoundaryConditions
from bores.reservoir.boundary import BoundaryConditionType as BoundaryConditionType
from bores.reservoir.boundary import BoundaryRegion as BoundaryRegion
from bores.reservoir.boundary import CarterTracyAquifer as CarterTracyAquifer
from bores.reservoir.boundary import ConstantFluxBoundary as ConstantFluxBoundary
from bores.reservoir.boundary import ConstantPressureBoundary as ConstantPressureBoundary
from bores.reservoir.boundary import FetkovichAquifer as FetkovichAquifer
from bores.reservoir.boundary import FluxBasis as FluxBasis
from bores.reservoir.boundary import ProductivityIndexBoundary as ProductivityIndexBoundary
from bores.reservoir.boundary import load_boundary_conditions as load_boundary_conditions
from bores.reservoir.boundary import make_boundary_conditions as make_boundary_conditions
from bores.reservoir.boundary import (
    make_boundary_region as make_boundary_region,
)
from bores.reservoir.equilibrium.regions import (
    DepthTable as DepthTable,
)
from bores.reservoir.equilibrium.regions import Equilibrium as Equilibrium
from bores.reservoir.equilibrium.regions import EquilibriumRegion as EquilibriumRegion
from bores.reservoir.equilibrium.regions import (
    load_equilibrium_regions as load_equilibrium_regions,
)
from bores.reservoir.faults import Fault as Fault
from bores.reservoir.model import Reservoir as Reservoir
from bores.reservoir.regions import Regions as Regions
from bores.reservoir.rock import Permeability as Permeability
from bores.reservoir.rock import Rock as Rock
from bores.reservoir.rock import RockCompressibility as RockCompressibility
from bores.reservoir.rock import (
    RockCompressibilityTable as RockCompressibilityTable,
)
from bores.reservoir.rock import RockCompressibilityTables as RockCompressibilityTables
from bores.reservoir.state import Hysteresis as Hysteresis
from bores.reservoir.state import ReservoirState as ReservoirState
from bores.reservoir.temperature import Temperature as Temperature
from bores.reservoir.temperature import TemperatureGradient as TemperatureGradient
from bores.reservoir.temperature import TemperatureTable as TemperatureTable
from bores.reservoir.transmissibility import (
    ConnectionTransmissibilities as ConnectionTransmissibilities,
)
from bores.reservoir.transmissibility import (
    compute_connection_transmissibilities as compute_connection_transmissibilities,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.initialization import initialize_reservoir_state as initialize_reservoir_state
    from bores.reservoir.equilibrium.factories import make_equilibrium as make_equilibrium
    from bores.reservoir.factories import make_reservoir as make_reservoir
    from bores.reservoir.summary import AAQP as AAQP
    from bores.reservoir.summary import AAQR as AAQR
    from bores.reservoir.summary import AAQT as AAQT
    from bores.reservoir.summary import ANQP as ANQP
    from bores.reservoir.summary import ANQR as ANQR
    from bores.reservoir.summary import ANQT as ANQT
    from bores.reservoir.summary import BGKR as BGKR
    from bores.reservoir.summary import BGSAT as BGSAT
    from bores.reservoir.summary import BOKR as BOKR
    from bores.reservoir.summary import BOSAT as BOSAT
    from bores.reservoir.summary import BPORV as BPORV
    from bores.reservoir.summary import BPR as BPR
    from bores.reservoir.summary import BPRESSUR as BPRESSUR
    from bores.reservoir.summary import BRS as BRS
    from bores.reservoir.summary import BRV as BRV
    from bores.reservoir.summary import BSGAS as BSGAS
    from bores.reservoir.summary import BSOIL as BSOIL
    from bores.reservoir.summary import BSWAT as BSWAT
    from bores.reservoir.summary import BWKR as BWKR
    from bores.reservoir.summary import BWSAT as BWSAT
    from bores.reservoir.summary import FGIP as FGIP
    from bores.reservoir.summary import FGIPG as FGIPG
    from bores.reservoir.summary import FGIPL as FGIPL
    from bores.reservoir.summary import FOIP as FOIP
    from bores.reservoir.summary import FOIPG as FOIPG
    from bores.reservoir.summary import FOIPL as FOIPL
    from bores.reservoir.summary import FPORV as FPORV
    from bores.reservoir.summary import FPR as FPR
    from bores.reservoir.summary import FPRH as FPRH
    from bores.reservoir.summary import FPRP as FPRP
    from bores.reservoir.summary import FWIP as FWIP
    from bores.reservoir.summary import FWIPG as FWIPG
    from bores.reservoir.summary import FWIPL as FWIPL
    from bores.reservoir.summary import RGFR as RGFR
    from bores.reservoir.summary import RGFT as RGFT
    from bores.reservoir.summary import RGFTG as RGFTG
    from bores.reservoir.summary import RGFTL as RGFTL
    from bores.reservoir.summary import RGIP as RGIP
    from bores.reservoir.summary import RGIPG as RGIPG
    from bores.reservoir.summary import RGIPL as RGIPL
    from bores.reservoir.summary import ROFR as ROFR
    from bores.reservoir.summary import ROFT as ROFT
    from bores.reservoir.summary import ROFTG as ROFTG
    from bores.reservoir.summary import ROFTL as ROFTL
    from bores.reservoir.summary import ROIP as ROIP
    from bores.reservoir.summary import ROIPG as ROIPG
    from bores.reservoir.summary import ROIPL as ROIPL
    from bores.reservoir.summary import RPORV as RPORV
    from bores.reservoir.summary import RPR as RPR
    from bores.reservoir.summary import RPRH as RPRH
    from bores.reservoir.summary import RPRP as RPRP
    from bores.reservoir.summary import RWFR as RWFR
    from bores.reservoir.summary import RWFT as RWFT
    from bores.reservoir.summary import RWIP as RWIP
    from bores.reservoir.summary import RWIPG as RWIPG
    from bores.reservoir.summary import RWIPL as RWIPL
    from bores.reservoir.summary import BlockGasSaturation as BlockGasSaturation
    from bores.reservoir.summary import BlockOilSaturation as BlockOilSaturation
    from bores.reservoir.summary import BlockPressure as BlockPressure
    from bores.reservoir.summary import BlockWaterSaturation as BlockWaterSaturation
    from bores.reservoir.summary import FieldAveragePressure as FieldAveragePressure
    from bores.reservoir.summary import FieldGasInPlace as FieldGasInPlace
    from bores.reservoir.summary import FieldOilInPlace as FieldOilInPlace
    from bores.reservoir.summary import FieldWaterInPlace as FieldWaterInPlace
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
