"""
Where to cut the files of a run that is continued from a checkpoint.

A run that is continued writes to the files the first run left. What the first run wrote after
the checkpoint is the run that is about to happen again, so the files are cut back to the
checkpoint's time first, and the continued run appends to them. The cut is made at the end of a
whole step, so the files of a killed and continued run equal those of a run that was not killed.
"""

from pathlib import Path

import attrs
import numpy as np

from bores.errors import OutputFormatError
from bores.outputs.records import ElementType, RecordFile
from bores.types import Integer, Number

__all__ = ["SummaryCut", "find_summary_cut"]


@attrs.frozen(kw_only=True, slots=True)
class SummaryCut:
    """Where a summary file is cut back to, and what it keeps."""

    rows: Integer
    """The steps kept."""

    keep_until: Integer
    """The byte offset where the last kept step ends, `0` if none is kept."""

    last_time: Number | None
    """The time of the last kept step in the unit of the file, `None` if none is kept."""

    last_report: Integer
    """The number of the report step the last kept step belongs to, which the `SEQHDR` before it
    states. `0` if none is kept. The first step written after the cut starts a new report step
    only if its number is another."""


def find_summary_cut(*, path: Path, time: Number) -> SummaryCut:
    """
    Finds how much of a summary file to keep to continue a run from a time.

    :param path: The `UNSMRY` file, binary or text.
    :param time: The elapsed time to keep up to, in the unit of the file.
    :returns: The steps up to and including `time`, which is where they end in the file.
    """
    with RecordFile(path) as file:
        entries = file.entries
        positions = entries.positions("PARAMS")
        times = np.empty(positions.shape[0], dtype=np.float64)
        for row, position in enumerate(positions.tolist()):
            entry = file.require("PARAMS", types=(ElementType.REAL,), position=position)
            times[row] = file.read(entry, start=0, stop=1)[0]

        # Where to cut is found by a search, which needs the times in order
        if not np.isfinite(times).all() or (np.diff(times) < 0).any():
            raise OutputFormatError(f"The times of {str(path)!r} do not rise.")

        # The times are 32-bit numbers in the file, so one is compared with the time as the file
        # would have held it, give or take the last bit
        limit = np.nextafter(np.float32(time), np.float32(np.inf))
        kept = int(np.searchsorted(times, float(limit), side="right"))
        if kept == 0:
            return SummaryCut(rows=0, keep_until=0, last_time=None, last_report=0)

        last = int(positions[kept - 1])
        headers = entries.positions("SEQHDR")
        before = headers[headers < last]
        last_report = 0
        if before.shape[0]:
            header = file.require("SEQHDR", types=(ElementType.INTEGER,), position=before[-1])
            last_report = int(file.read(header)[0])
        return SummaryCut(
            rows=kept,
            keep_until=int(entries.ends[last]),
            last_time=float(times[kept - 1]),
            last_report=last_report,
        )
