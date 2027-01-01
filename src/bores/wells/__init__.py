"""
Wells: where they are, how they are controlled and what they do.

You can make vertical or deviated producers and injectors, hold them to rates and pressures with
limits, put them in groups that share a target, give them tubing models, change them during a run
with a schedule, and record their rates and pressures. `load_wells` reads them from a deck.

```python
import bores

grid = bores.make_cartesian_grid(
    nx=5, ny=5, nz=2, dx=100.0, dy=100.0, dz=10.0, origin=(0.0, 0.0, 5000.0)
)
producer = bores.make_producer(
    name="PROD",
    preferred_phase=bores.FluidPhase.OIL,
    wellbore_radius=0.25,
    target_rate=1000.0,
    min_bhp=800.0,
    **bores.get_vertical_placement(grid, i=4, j=4, k=(0, 1)),
)
system = bores.make_well_system(producer)
print(system.wells, system.well_controls)
```
"""

import typing

from bores.exports import export_lazily
from bores.wells.base import (
    CompletionStatus as CompletionStatus,
)
from bores.wells.base import (
    Perforation as Perforation,
)
from bores.wells.base import (
    Well as Well,
)
from bores.wells.base import (
    Wells as Wells,
)
from bores.wells.base import (
    WellStatus as WellStatus,
)
from bores.wells.base import (
    WellType as WellType,
)
from bores.wells.controls import (
    BHPLimit as BHPLimit,
)
from bores.wells.controls import (
    EconomicLimit as EconomicLimit,
)
from bores.wells.controls import (
    EconomicQuantity as EconomicQuantity,
)
from bores.wells.controls import (
    InjectorControl as InjectorControl,
)
from bores.wells.controls import (
    InjectorControlMode as InjectorControlMode,
)
from bores.wells.controls import (
    Limit as Limit,
)
from bores.wells.controls import (
    ProducerControl as ProducerControl,
)
from bores.wells.controls import (
    ProducerControlMode as ProducerControlMode,
)
from bores.wells.controls import (
    RateLimit as RateLimit,
)
from bores.wells.controls import (
    RateQuantity as RateQuantity,
)
from bores.wells.controls import (
    THPLimit as THPLimit,
)
from bores.wells.controls import (
    WellControl as WellControl,
)
from bores.wells.controls import (
    WellControls as WellControls,
)
from bores.wells.controls import (
    WorkoverAction as WorkoverAction,
)
from bores.wells.deck import (
    load_group_controls as load_group_controls,
)
from bores.wells.deck import (
    load_groups as load_groups,
)
from bores.wells.deck import (
    load_well_controls as load_well_controls,
)
from bores.wells.deck import (
    load_well_schedule as load_well_schedule,
)
from bores.wells.deck import (
    load_wells as load_wells,
)
from bores.wells.geometry.trajectory import (
    TrajectoryStation as TrajectoryStation,
)
from bores.wells.geometry.trajectory import (
    WellLateral as WellLateral,
)
from bores.wells.geometry.trajectory import (
    WellTrajectory as WellTrajectory,
)
from bores.wells.groups import (
    FIELD_GROUP as FIELD_GROUP,
)
from bores.wells.groups import (
    GroupControl as GroupControl,
)
from bores.wells.groups import (
    GroupControls as GroupControls,
)
from bores.wells.groups import (
    GroupInjectorControlMode as GroupInjectorControlMode,
)
from bores.wells.groups import (
    GroupProducerControlMode as GroupProducerControlMode,
)
from bores.wells.groups import (
    WellGroup as WellGroup,
)
from bores.wells.groups import (
    WellGroups as WellGroups,
)
from bores.wells.hydraulics import (
    BeggsAndBrillWellbore as BeggsAndBrillWellbore,
)
from bores.wells.hydraulics import (
    HagedornBrownWellbore as HagedornBrownWellbore,
)
from bores.wells.hydraulics import (
    HomogeneousWellbore as HomogeneousWellbore,
)
from bores.wells.hydraulics import (
    WellBoreModel as WellBoreModel,
)
from bores.wells.hydraulics import (
    WellBoreModelOptions as WellBoreModelOptions,
)
from bores.wells.hydraulics import (
    beggs_and_brill_wellbore as beggs_and_brill_wellbore,
)
from bores.wells.hydraulics import (
    hagedorn_brown_wellbore as hagedorn_brown_wellbore,
)
from bores.wells.hydraulics import (
    homogeneous_wellbore as homogeneous_wellbore,
)
from bores.wells.indices import (
    PerforationIndex as PerforationIndex,
)
from bores.wells.indices import (
    WellIndex as WellIndex,
)
from bores.wells.indices import (
    build_wells_indices as build_wells_indices,
)
from bores.wells.model import (
    WellSystem as WellSystem,
)
from bores.wells.state import (
    ConnectionSample as ConnectionSample,
)
from bores.wells.state import (
    ConnectionSampleDerivatives as ConnectionSampleDerivatives,
)
from bores.wells.state import (
    PerforationState as PerforationState,
)
from bores.wells.state import (
    WellState as WellState,
)
from bores.wells.state import (
    WellStates as WellStates,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.wells.controls import (
        WellTargetMode as WellTargetMode,
    )
    from bores.wells.factories import (
        get_vertical_placement as get_vertical_placement,
    )
    from bores.wells.factories import (
        make_group_control as make_group_control,
    )
    from bores.wells.factories import (
        make_injector as make_injector,
    )
    from bores.wells.factories import (
        make_perforation as make_perforation,
    )
    from bores.wells.factories import (
        make_producer as make_producer,
    )
    from bores.wells.factories import (
        make_well_controls as make_well_controls,
    )
    from bores.wells.factories import (
        make_well_system as make_well_system,
    )
    from bores.wells.factories import (
        make_wells as make_wells,
    )
    from bores.wells.summary import (
        FieldGasInjectionRate as FieldGasInjectionRate,
    )
    from bores.wells.summary import (
        FieldGasOilRatio as FieldGasOilRatio,
    )
    from bores.wells.summary import (
        FieldGasProductionRate as FieldGasProductionRate,
    )
    from bores.wells.summary import (
        FieldOilProductionRate as FieldOilProductionRate,
    )
    from bores.wells.summary import (
        FieldOilProductionTotal as FieldOilProductionTotal,
    )
    from bores.wells.summary import (
        FieldWaterCut as FieldWaterCut,
    )
    from bores.wells.summary import (
        FieldWaterInjectionRate as FieldWaterInjectionRate,
    )
    from bores.wells.summary import (
        FieldWaterProductionRate as FieldWaterProductionRate,
    )
    from bores.wells.summary import (
        WellBottomHolePressure as WellBottomHolePressure,
    )
    from bores.wells.summary import (
        WellGasInjectionRate as WellGasInjectionRate,
    )
    from bores.wells.summary import (
        WellGasOilRatio as WellGasOilRatio,
    )
    from bores.wells.summary import (
        WellGasProductionRate as WellGasProductionRate,
    )
    from bores.wells.summary import (
        WellOilProductionRate as WellOilProductionRate,
    )
    from bores.wells.summary import (
        WellOilProductionTotal as WellOilProductionTotal,
    )
    from bores.wells.summary import (
        WellWaterCut as WellWaterCut,
    )
    from bores.wells.summary import (
        WellWaterInjectionRate as WellWaterInjectionRate,
    )
    from bores.wells.summary import (
        WellWaterProductionRate as WellWaterProductionRate,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
