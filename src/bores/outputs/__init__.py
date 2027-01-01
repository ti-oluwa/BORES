"""
Result files, in the formats that reservoir simulators and their viewers exchange.

A run can write summary files (the numbers over time), restart files (the whole state at a
time, which a later run starts from), grid and initial files, and text reports. You can read them
back too. `records` is the layer under every such file, `units` holds the labels and factors of
the values in a file, and `keywords` the names of the vectors.

```python
import tempfile
from pathlib import Path

import bores

case = bores.load_case(
    bores.DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
)
timer = case.runspec.timer.update(simulation_time=31.0)
case = case.update(runspec=case.runspec.update(timer=timer))
for summary in case.run():
    pass

with tempfile.TemporaryDirectory() as folder:
    written = bores.write_summary_files(
        report=summary.report,
        directory=Path(folder),
        name="SPE1",
        unit_system=bores.UnitSystem.FIELD,
        dimensions=(10, 10, 3),
    )
    print(bores.SummaryFile(Path(folder) / "SPE1.SMSPEC").keys[:3])
```
"""

import typing

from bores.exports import export_lazily

from .records import (
    ElementType as ElementType,
)
from .records import (
    Record as Record,
)
from .records import (
    RecordEntry as RecordEntry,
)
from .records import (
    RecordFile as RecordFile,
)
from .records import (
    RecordWriter as RecordWriter,
)
from .records import (
    write_records as write_records,
)
from .summary import (
    SummaryFile as SummaryFile,
)
from .summary import (
    write_summary_files as write_summary_files,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.outputs.deck import (
        load_output_plan as load_output_plan,
    )
    from bores.outputs.deck import (
        make_output_plan as make_output_plan,
    )
    from bores.outputs.grid import (
        write_grid_file as write_grid_file,
    )
    from bores.outputs.initial import (
        write_initial_file as write_initial_file,
    )
    from bores.outputs.reports import (
        MessageLog as MessageLog,
    )
    from bores.outputs.reports import (
        ReportFormat as ReportFormat,
    )
    from bores.outputs.reports import (
        ReportObserver as ReportObserver,
    )
    from bores.outputs.reports import (
        RunReport as RunReport,
    )
    from bores.outputs.reports import (
        StepTable as StepTable,
    )
    from bores.outputs.reports import (
        WellTable as WellTable,
    )
    from bores.outputs.restart import (
        RestartCadence as RestartCadence,
    )
    from bores.outputs.restart import (
        RestartFile as RestartFile,
    )
    from bores.outputs.restart import (
        RestartMode as RestartMode,
    )
    from bores.outputs.restart import (
        RestartPoint as RestartPoint,
    )
    from bores.outputs.restart import (
        read_restart as read_restart,
    )
    from bores.outputs.run import (
        OutputError as OutputError,
    )
    from bores.outputs.run import (
        OutputFormat as OutputFormat,
    )
    from bores.outputs.run import (
        OutputPlan as OutputPlan,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
