"""Files for text reports, which never grow without a bound and never stop a run."""

import logging

from bores.logs.sinks import FileSink
from bores.outputs.naming import OutputFile
from bores.types import Boolean, Integer, PathOrStr

__all__ = ["CappedFileSink"]

DEFAULT_MAXIMUM_BYTES = 256 * 1024 * 1024
"""The size at which a report file stops growing, or is rotated."""

ROTATED_FILES = (OutputFile.DBG, OutputFile.MSG)
"""The reports that keep the newest lines at their limit. The others stop at it."""

LOG_MAXIMUM_BYTES: Integer = 64 * 1024 * 1024
"""The size of a report that is a log."""

TABLE_MAXIMUM_BYTES: Integer = 256 * 1024 * 1024
"""The size of a report that is a table."""

FLUSH_EVERY: Integer = 25
"""Steps between the times the report files are flushed to the system."""

MAXIMUM_LINE_CHARACTERS: Integer = 64 * 1024
"""The most characters of one line of a report."""

logger = logging.getLogger(__name__)


def cut_line(line: str) -> str:
    """
    :param line: A line of a report.
    :returns: The line, cut at `MAXIMUM_LINE_CHARACTERS`.
    """
    if len(line) <= MAXIMUM_LINE_CHARACTERS:
        return line
    return f"{line[:MAXIMUM_LINE_CHARACTERS]} [cut]"


class CappedFileSink(FileSink):
    """
    A `FileSink` with a size limit that says what happens when it is reached: it is rotated and the
    newest lines are kept (a log), or it stops taking lines after one that says so (a table, where
    the end of the run is worth more than the lines after the limit).
    """

    def __init__(
        self,
        path: PathOrStr,
        *,
        maximum_bytes: Integer = DEFAULT_MAXIMUM_BYTES,
        rotate: Boolean = False,
        append: Boolean = False,
        backups: Integer = 1,
    ) -> None:
        """
        :param path: The file. Its folder is made on the first line.
        :param maximum_bytes: The size at which the limit applies.
        :param rotate: Whether to rotate at the limit, keeping the newest. Otherwise the sink stops
            after writing one line that says so, and only `write_last` is written after it.
        :param append: Whether to add to the file if it is there, as a run that continues does.
            Otherwise the file starts over.
        :param backups: How many rotated files are kept, if `rotate` is set.
        """
        super().__init__(
            path,
            mode="a" if append else "w",
            # A path may hold bytes that are not UTF-8, which must not lose the line
            errors="backslashreplace",
            maximum_bytes=int(maximum_bytes) if rotate else None,
            backups=int(backups),
        )
        self.limit = int(maximum_bytes)
        """The size at which the sink rotates or stops."""

        self.rotates = rotate
        """Whether the sink rotates at its limit rather than stopping."""

        self.stopped = False
        """Whether the limit was reached and the sink takes no more lines."""

    def write_line(self, line: str) -> None:
        if self.stopped:
            return

        # The limit is checked before a line, so a line has a limit of its own
        line = cut_line(line)
        if not self.rotates and self._size >= self.limit:
            self.stopped = True
            super().write_line(
                f"The file reached its limit of {self.limit} bytes, so no more lines are "
                "written to it."
            )
            logger.warning("The report file %s reached its limit and stopped.", self.path)
            return
        super().write_line(line)

    def flush(self) -> None:
        """
        Hands what is buffered to the system.

        :raises OSError: If the system refuses it, unlike the sinks of a log, which never raise.
            A report that cannot be written is a failure of the run's files, and the run keeps it.
        """
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        """
        Flushes and closes the file. The file is closed even when the flush fails.

        :raises OSError: If the system refuses what was buffered.
        """
        file, self._file = self._file, None
        if file is not None:
            file.close()

    def write_last(self, text: str) -> None:
        """
        Writes lines that come even after the limit: the end of a report.

        :param text: The lines, which may be several.
        """
        for line in text.split("\n"):
            super().write_line(cut_line(line))
