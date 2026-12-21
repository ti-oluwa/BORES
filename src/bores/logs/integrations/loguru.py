"""
A sink that forwards BORES log events to loguru, which is an optional extra:

```
pip install 'bores[loguru]'
```

```python
from bores.logs import configure_logging

configure_logging(sinks="loguru")  # to loguru's own handlers
configure_logging(sinks={"bores.wells*": "loguru"})  # only the wells' channel
```

Fields of the event become loguru `extra` values (`record["extra"]["well"]`), next to
`bores_logger` (the logger's name) and `bores_event`. The level of the event is kept, and the
message is passed as it is, so braces in it are not formatted. Which handlers loguru then writes to
is the application's choice, and BORES never adds or removes one.
"""

import logging
import typing

from loguru import logger as default_logger

from bores.logs import LogEvent

__all__ = ["LoguruSink"]


class LoguruSink:
    """Forwards each event to loguru with its fields bound as `extra`."""

    def __init__(self, logger: typing.Any = None) -> None:
        """
        :param logger: The loguru logger to forward to. Loguru's own logger if not given.
        """
        self.logger = logger if logger is not None else default_logger

    def write(self, event: LogEvent) -> None:
        record = event.record
        bound = self.logger.bind(**event.fields, bores_logger=record.name, bores_event=event.event)
        message = record.getMessage()
        if record.exc_info:
            bound = bound.opt(exception=record.exc_info)
        elif record.exc_text:
            message = f"{message}\n{record.exc_text}"

        # Loguru has no level between these names and a number, so a custom level is by number
        level = record.levelname if record.levelname in logging._nameToLevel else record.levelno
        bound.log(level, message)

    def flush(self) -> None:
        return

    def close(self) -> None:
        return

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
