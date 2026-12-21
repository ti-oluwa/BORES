"""A writer thread for the sinks, fed by a bounded queue that drops when full."""

import copy
import logging
import logging.handlers
import queue


class DroppingQueueHandler(logging.handlers.QueueHandler):
    """
    A queue handler that drops a record when the queue is full instead of waiting, and counts them.

    A record is frozen before it is queued: its message is formatted with the arguments it has now,
    so an array the solver changes later is not printed with the later values.
    """

    def __init__(self, records: "queue.Queue[logging.LogRecord]") -> None:
        super().__init__(records)
        self.dropped = 0

    def enqueue(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        frozen = copy.copy(record)
        frozen.msg = record.getMessage()
        frozen.args = None
        if record.exc_info and not record.exc_text:
            frozen.exc_text = logging.Formatter().formatException(record.exc_info)
        frozen.exc_info = None
        return frozen


class BlockingStopListener(logging.handlers.QueueListener):
    """A listener whose stop signal waits for room in a full queue instead of failing."""

    def enqueue_sentinel(self) -> None:
        self.queue.put(self._sentinel)  # type: ignore
