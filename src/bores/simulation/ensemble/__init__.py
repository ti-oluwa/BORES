"""
Running several cases as one ensemble: its members, how they are run, and what comes back.

```python
import bores

members = [
    bores.Member(id=f"rate-{rate}", case=build_case, parameters={"rate": rate})
    for rate in (5_000, 10_000, 20_000)
]
ensemble = bores.Ensemble(members, name="rates", maximum_failures=1)
for update in bores.run(ensemble, display="bar"):
    if update.result is not None:
        print(update.member, update.result.status)
update.summary.as_dataframe()
```

A member is a built case, a `DeckMember` (a deck and the changes that make the member differ) or a
function that builds the case. A deck or a function is the light form: its case is built just
before the member runs and dropped when it ends, so only running members take memory.

How the parts fit together:

- `Ensemble` describes the work and changes nothing when it runs, so it can be run again.
- `Scheduler` decides which member starts when, and what a failure or a stop means.
- An `Executor` carries that out. `SerialExecutor` runs the members in this process, one after
  another. `ProcessExecutor` runs them in worker processes, several at once.
- `execute_member` is everything that happens where a member runs. It turns one `MemberJob` into
  `MemberEvent`s, and is the same for every executor.
- `run_ensemble` connects them: it feeds the events to the scheduler, the observers, the members'
  handles and the results, and yields an `EnsembleUpdate` for each.
"""

from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.displays import EnsembleLogObserver, EnsembleProgressObserver
from bores.simulation.ensemble.members import DeckMember, Member, MemberSource
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.ensemble.panel import EnsemblePanelObserver
from bores.simulation.ensemble.results.base import (
    EnsembleEvent,
    EnsembleSummary,
    EnsembleUpdate,
    MemberFailure,
    MemberResult,
)
from bores.simulation.ensemble.results.files import EnsembleOutput
from bores.simulation.ensemble.results.states import MemberStates, StateOutput
from bores.simulation.ensemble.run import run_ensemble
from bores.simulation.ensemble.sampling import sample_grid, sample_latin_hypercube, sample_uniform
from bores.simulation.ensemble.scheduler import FailureKind, MemberState, SchedulerOptions

__all__ = [
    "DeckMember",
    "Ensemble",
    "EnsembleEvent",
    "EnsembleInfo",
    "EnsembleLogObserver",
    "EnsembleObserver",
    "EnsembleOutput",
    "EnsemblePanelObserver",
    "EnsembleProgressObserver",
    "EnsembleSummary",
    "EnsembleUpdate",
    "FailureKind",
    "Member",
    "MemberFailure",
    "MemberProgress",
    "MemberResult",
    "MemberSource",
    "MemberState",
    "MemberStates",
    "SchedulerOptions",
    "StateOutput",
    "run_ensemble",
    "sample_grid",
    "sample_latin_hypercube",
    "sample_uniform",
]
