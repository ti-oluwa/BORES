"""
Logging for BORES: standard `logging` loggers, routed by name or field to pluggable sinks.

BORES logs through the standard library, so any handler an application already has works, and
nothing is printed until the application asks. Importing `bores` installs no handler, reads no
environment variable and registers nothing. `configure_logging` is the one call that turns it on
and decides where each part of the log goes:

```python
from bores.logs import FileSink, configure_logging

configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": FileSink("wells.log"),  # by logger name (a glob)
        "well=INJ-*": FileSink("injectors.log"),  # by a field of the record
        "level>=WARNING": "problems.log",  # by level
        "*": "stderr",
    },
)
```

**Channels and fields.** The logger name is the channel (`bores.wells.resolution`,
`bores.solvers.newton.newton`). Structured data lives in *fields*: `bind(logger, well="INJ-1")` adds fields
to every record of a logger, `log_context(step=3)` adds them to every record logged in a block, and
`log_event(...)` logs a named event with its fields. A route matches on the channel, a field or the
level, and a sink receives the record with its fields (`LogEvent`), so structure is not lost to text.

**Cost.** A disabled record costs one cached level check. Log per step, per well, per solve, never
per cell and never inside a kernel; give a call `%` arguments rather than an f-string, so nothing is
built when its level is off; guard anything costly with `logger.isEnabledFor(...)`. Sinks run in the
thread that logs, unless `background=True` hands them to one writer thread.

**Levels.** `ERROR` a run or a step cannot continue; `WARNING` the result is affected or a fallback
was taken; `INFO` once per run or per event a user wants to know about (a well shut in, a run
ending); `DEBUG` once per step or per solve, for diagnosing.

**Events.** The events the framework logs carry a stable `event` name and data in fields, and the
JSON format (`schema` 1) puts them under the same keys. Machines should key on `event`, never on the
text of a message.

| event | level | fields |
|---|---|---|
| `step_accepted` | DEBUG | `step_size_days`, `newton_iterations`, `cuts`, `maximum_pressure_change` |
| `step_rejected` | INFO | `step_size_days`, `reason`, `newton_iterations` |
| `well_shut` | WARNING | `well`, `cause` |
| `run_end` | INFO or ERROR | `steps`, `cuts`, `newton_iterations` |

Every record inside a run also carries `step` and `time_days`.

**Threads and processes.** The context follows a thread or a task. A worker thread of an executor
does not inherit it: run it with `contextvars.copy_context().run`. A `FileSink` is not safe for several
processes writing one file: give each process its own file.

**Other logging libraries.** Attach `ContextFilter` and `JsonFormatter` to a handler of your own to
get the fields on records that reach it (with `propagate=True`). A `LoguruSink` forwards to loguru
(`pip install 'bores[loguru]'`, then `sinks="loguru"`).
"""

import typing

from bores.exports import export_lazily
from bores.logs.attach import (
    SinkAttachment as SinkAttachment,
)
from bores.logs.attach import (
    attach_sinks as attach_sinks,
)
from bores.logs.configure import (
    configure_logging as configure_logging,
)
from bores.logs.configure import (
    shutdown_logging as shutdown_logging,
)
from bores.logs.context import (
    ContextFilter as ContextFilter,
)
from bores.logs.context import (
    bind as bind,
)
from bores.logs.context import (
    get_log_context as get_log_context,
)
from bores.logs.context import (
    log_context as log_context,
)
from bores.logs.context import (
    log_event as log_event,
)
from bores.logs.context import (
    reset_log_fields as reset_log_fields,
)
from bores.logs.context import (
    set_log_fields as set_log_fields,
)
from bores.logs.events import (
    JsonFormatter as JsonFormatter,
)
from bores.logs.events import (
    LogEvent as LogEvent,
)
from bores.logs.events import (
    TextFormatter as TextFormatter,
)
from bores.logs.routing import (
    RouteMatch as RouteMatch,
)
from bores.logs.routing import (
    SinksSpec as SinksSpec,
)
from bores.logs.sinks import (
    CallbackSink as CallbackSink,
)
from bores.logs.sinks import (
    FileSink as FileSink,
)
from bores.logs.sinks import (
    LineSink as LineSink,
)
from bores.logs.sinks import (
    LogSink as LogSink,
)
from bores.logs.sinks import (
    MemorySink as MemorySink,
)
from bores.logs.sinks import (
    StderrSink as StderrSink,
)
from bores.logs.sinks import (
    StdoutSink as StdoutSink,
)
from bores.logs.sinks import (
    resolve_sink as resolve_sink,
)
from bores.logs.utils import (
    enter_warn_once_scope as enter_warn_once_scope,
)
from bores.logs.utils import (
    leave_warn_once_scope as leave_warn_once_scope,
)
from bores.logs.utils import (
    new_warn_once_scope as new_warn_once_scope,
)
from bores.logs.utils import (
    reset_warn_once as reset_warn_once,
)
from bores.logs.utils import (
    timed as timed,
)
from bores.logs.utils import (
    warn_once as warn_once,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.logs.capture import (
        capture_messages as capture_messages,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(
        __name__,
        private=(
            "enter_warn_once_scope",
            "get_log_context",
            "leave_warn_once_scope",
            "new_warn_once_scope",
            "reset_log_fields",
            "reset_warn_once",
            "resolve_sink",
            "set_log_fields",
            "timed",
            "warn_once",
        ),
    )
