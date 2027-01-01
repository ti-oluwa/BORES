"""
What happens during a run, and when.

A schedule is a list of events and the actions they trigger. An event can be a time, a date, every
so often, or a threshold such as a water cut. An action can shut a well, change a target, record a
result or end the run. A schedule is how you say "from the third year, inject gas".

```python
import bores

schedule = bores.Schedule(
    items=[
        bores.record_every(every=30.0, quantities=[bores.FieldOilProductionRate()]),
        bores.ScheduleItem(event=bores.TimeEvent(at=365.0), action=bores.EndRun()),
    ]
)
print(len(schedule.items))
```
"""

import typing

from bores.exports import export_lazily
from bores.schedule.actions import (
    EndRun as EndRun,
)
from bores.schedule.actions import (
    NoOp as NoOp,
)
from bores.schedule.actions import (
    RunSequence as RunSequence,
)
from bores.schedule.base import (
    Action as Action,
)
from bores.schedule.base import (
    Event as Event,
)
from bores.schedule.base import (
    Firings as Firings,
)
from bores.schedule.base import (
    Schedule as Schedule,
)
from bores.schedule.base import (
    ScheduleContext as ScheduleContext,
)
from bores.schedule.base import (
    ScheduleItem as ScheduleItem,
)
from bores.schedule.events import (
    AllOf as AllOf,
)
from bores.schedule.events import (
    AnyOf as AnyOf,
)
from bores.schedule.events import (
    ComparisonOperator as ComparisonOperator,
)
from bores.schedule.events import (
    DateEvent as DateEvent,
)
from bores.schedule.events import (
    IntervalEvent as IntervalEvent,
)
from bores.schedule.events import (
    ThresholdEvent as ThresholdEvent,
)
from bores.schedule.events import (
    TimeEvent as TimeEvent,
)
from bores.schedule.events import (
    TimeStepEvent as TimeStepEvent,
)
from bores.schedule.events import (
    TimeWindowEvent as TimeWindowEvent,
)
from bores.schedule.summary import (
    RecordSummary as RecordSummary,
)
from bores.schedule.summary import (
    Summary as Summary,
)
from bores.schedule.summary import (
    SummaryRecord as SummaryRecord,
)
from bores.schedule.summary import (
    SummaryReport as SummaryReport,
)
from bores.schedule.summary import (
    as_dataframe as as_dataframe,
)
from bores.schedule.summary import (
    build_summary_items as build_summary_items,
)
from bores.schedule.summary import (
    build_summary_schedule as build_summary_schedule,
)
from bores.schedule.summary import (
    get_workspace as get_workspace,
)
from bores.schedule.summary import (
    record_at as record_at,
)
from bores.schedule.summary import (
    record_every as record_every,
)
from bores.schedule.utils import (
    all_of as all_of,
)
from bores.schedule.utils import (
    any_of as any_of,
)
from bores.schedule.utils import (
    at as at,
)
from bores.schedule.utils import (
    item as item,
)
from bores.schedule.utils import (
    schedule as schedule,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.reservoir.schedule import (
        SetCellSources as SetCellSources,
    )
    from bores.reservoir.schedule import (
        SetRegionMultipliers as SetRegionMultipliers,
    )
    from bores.schedule.summary import (
        EveryStep as EveryStep,
    )
    from bores.schedule.summary import (
        TrackSummary as TrackSummary,
    )
    from bores.simulation.runspec.schedule import (
        RetuneSolver as RetuneSolver,
    )
    from bores.timestep.schedule import (
        RetuneTimer as RetuneTimer,
    )
    from bores.wells.schedule import (
        ActivateCompletions as ActivateCompletions,
    )
    from bores.wells.schedule import (
        ActivateWells as ActivateWells,
    )
    from bores.wells.schedule import (
        ClearLimits as ClearLimits,
    )
    from bores.wells.schedule import (
        GasOilRatioThreshold as GasOilRatioThreshold,
    )
    from bores.wells.schedule import (
        MultiplyConnectionFactors as MultiplyConnectionFactors,
    )
    from bores.wells.schedule import (
        MultiplyWellTargets as MultiplyWellTargets,
    )
    from bores.wells.schedule import (
        OpenWells as OpenWells,
    )
    from bores.wells.schedule import (
        RateThreshold as RateThreshold,
    )
    from bores.wells.schedule import (
        SetConnectionLimits as SetConnectionLimits,
    )
    from bores.wells.schedule import (
        SetConnectionSkins as SetConnectionSkins,
    )
    from bores.wells.schedule import (
        SetGroupControl as SetGroupControl,
    )
    from bores.wells.schedule import (
        SetGroupLimit as SetGroupLimit,
    )
    from bores.wells.schedule import (
        SetGuideRates as SetGuideRates,
    )
    from bores.wells.schedule import (
        SetInjectivityMultipliers as SetInjectivityMultipliers,
    )
    from bores.wells.schedule import (
        SetLimits as SetLimits,
    )
    from bores.wells.schedule import (
        SetProductivityIndex as SetProductivityIndex,
    )
    from bores.wells.schedule import (
        SetWellControls as SetWellControls,
    )
    from bores.wells.schedule import (
        SetWellLift as SetWellLift,
    )
    from bores.wells.schedule import (
        SetWellTargets as SetWellTargets,
    )
    from bores.wells.schedule import (
        ShutInWells as ShutInWells,
    )
    from bores.wells.schedule import (
        UpdateWellStatuses as UpdateWellStatuses,
    )
    from bores.wells.schedule import (
        WaterCutThreshold as WaterCutThreshold,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
