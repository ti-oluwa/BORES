"""
Reservoir characterization. Its rock/region/temperature inputs, boundary conditions, transmissibility, and state.
"""

import typing

from bores.exports import export_lazily
from bores.reservoir.boundary import (
    BoundaryCondition as BoundaryCondition,
)
from bores.reservoir.boundary import (
    BoundaryConditions as BoundaryConditions,
)
from bores.reservoir.boundary import (
    BoundaryConditionType as BoundaryConditionType,
)
from bores.reservoir.boundary import (
    BoundaryRegion as BoundaryRegion,
)
from bores.reservoir.boundary import (
    CarterTracyAquifer as CarterTracyAquifer,
)
from bores.reservoir.boundary import (
    ConstantFluxBoundary as ConstantFluxBoundary,
)
from bores.reservoir.boundary import (
    ConstantPressureBoundary as ConstantPressureBoundary,
)
from bores.reservoir.boundary import (
    FetkovichAquifer as FetkovichAquifer,
)
from bores.reservoir.boundary import (
    ProductivityIndexBoundary as ProductivityIndexBoundary,
)
from bores.reservoir.boundary import (
    make_boundary_conditions as make_boundary_conditions,
)
from bores.reservoir.boundary import (
    make_boundary_region as make_boundary_region,
)
from bores.reservoir.equilibrium.regions import (
    DepthTable as DepthTable,
)
from bores.reservoir.equilibrium.regions import (
    Equilibrium as Equilibrium,
)
from bores.reservoir.equilibrium.regions import (
    EquilibriumRegion as EquilibriumRegion,
)
from bores.reservoir.equilibrium.regions import (
    load_equilibrium_regions as load_equilibrium_regions,
)
from bores.reservoir.faults import (
    Fault as Fault,
)
from bores.reservoir.model import (
    Reservoir as Reservoir,
)
from bores.reservoir.regions import (
    Regions as Regions,
)
from bores.reservoir.rock import (
    Permeability as Permeability,
)
from bores.reservoir.rock import (
    Rock as Rock,
)
from bores.reservoir.rock import (
    RockCompressibility as RockCompressibility,
)
from bores.reservoir.rock import (
    RockCompressibilityTable as RockCompressibilityTable,
)
from bores.reservoir.rock import (
    RockCompressibilityTables as RockCompressibilityTables,
)
from bores.reservoir.state import (
    Hysteresis as Hysteresis,
)
from bores.reservoir.state import (
    ReservoirState as ReservoirState,
)
from bores.reservoir.temperature import (
    Temperature as Temperature,
)
from bores.reservoir.temperature import (
    TemperatureGradient as TemperatureGradient,
)
from bores.reservoir.temperature import (
    TemperatureTable as TemperatureTable,
)
from bores.reservoir.transmissibility import (
    ConnectionTransmissibilities as ConnectionTransmissibilities,
)
from bores.reservoir.transmissibility import (
    compute_connection_transmissibilities as compute_connection_transmissibilities,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.initialization import (
        initialize_reservoir_state as initialize_reservoir_state,
    )
    from bores.reservoir.equilibrium.factories import (
        build_equilibrium as build_equilibrium,
    )
    from bores.reservoir.factories import (
        build_reservoir as build_reservoir,
    )
    from bores.reservoir.summary import (
        BlockGasSaturation as BlockGasSaturation,
    )
    from bores.reservoir.summary import (
        BlockOilSaturation as BlockOilSaturation,
    )
    from bores.reservoir.summary import (
        BlockPressure as BlockPressure,
    )
    from bores.reservoir.summary import (
        BlockWaterSaturation as BlockWaterSaturation,
    )
    from bores.reservoir.summary import (
        FieldAveragePressure as FieldAveragePressure,
    )
    from bores.reservoir.summary import (
        FieldGasInPlace as FieldGasInPlace,
    )
    from bores.reservoir.summary import (
        FieldOilInPlace as FieldOilInPlace,
    )
    from bores.reservoir.summary import (
        FieldWaterInPlace as FieldWaterInPlace,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
