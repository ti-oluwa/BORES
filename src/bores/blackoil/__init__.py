"""Black-oil simulation model: `BlackOilModel`, its compiled form, and its state."""

import typing

from bores.blackoil.compile import (
    CompiledBlackOilModel as CompiledBlackOilModel,
)
from bores.blackoil.compile import (
    compile_model as compile_model,
)
from bores.blackoil.fluids import (
    BlackOil as BlackOil,
)
from bores.blackoil.fluids import (
    Fluid as Fluid,
)
from bores.blackoil.model import (
    BlackOilModel as BlackOilModel,
)
from bores.blackoil.pseudo_pressure import (
    PseudoPressureTable as PseudoPressureTable,
)
from bores.blackoil.pseudo_pressure import (
    build_pseudo_pressure_table as build_pseudo_pressure_table,
)
from bores.blackoil.state import (
    BlackOilModelState as BlackOilModelState,
)
from bores.exports import export_lazily

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.blackoil.pvt.regions import (
        PVT as PVT,
    )
    from bores.blackoil.pvt.regions import (
        PVTRegion as PVTRegion,
    )
    from bores.blackoil.pvt.tabulated import (
        DeadOil as DeadOil,
    )
    from bores.blackoil.pvt.tabulated import (
        DryGas as DryGas,
    )
    from bores.blackoil.pvt.tabulated import (
        LiveOil as LiveOil,
    )
    from bores.blackoil.pvt.tabulated import (
        SurfaceDensities as SurfaceDensities,
    )
    from bores.blackoil.pvt.tabulated import (
        WaterPVT as WaterPVT,
    )
    from bores.blackoil.pvt.tabulated import (
        WetGas as WetGas,
    )
    from bores.blackoil.pvt.tabulated import (
        build_pvt as build_pvt,
    )
    from bores.blackoil.pvt.tabulated import (
        build_pvt_region as build_pvt_region,
    )
    from bores.blackoil.satfunc import (
        BrooksCoreyRelPermTable as BrooksCoreyRelPermTable,
    )
    from bores.blackoil.satfunc import (
        LETRelPermTable as LETRelPermTable,
    )
    from bores.blackoil.satfunc import (
        SatFunc as SatFunc,
    )
    from bores.blackoil.satfunc import (
        SatFuncTables as SatFuncTables,
    )
    from bores.blackoil.satfunc import (
        ThreePhaseCapillaryPressureTable as ThreePhaseCapillaryPressureTable,
    )
    from bores.blackoil.satfunc import (
        ThreePhaseRelPermTable as ThreePhaseRelPermTable,
    )
    from bores.blackoil.satfunc import (
        TwoPhaseCapillaryPressureTable as TwoPhaseCapillaryPressureTable,
    )
    from bores.blackoil.satfunc import (
        TwoPhaseRelPermTable as TwoPhaseRelPermTable,
    )
    from bores.blackoil.satfunc.factories import (
        build_satfunc_from_tables as build_satfunc_from_tables,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
