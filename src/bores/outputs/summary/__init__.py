"""
Summary files: which vectors a run recorded (SMSPEC), their values at every step (UNSMRY, or one
file for each report step), and the same values by vector (ESMRY), written from a
`SummaryReport` and read back into one.

The values in a file are in the units the file states, which are not those a model counts in
(see `bores.outputs.units`). Writing converts a model's values, reading converts them back to
the unit system asked for. A value is a 32-bit float in the file, so a value read back is the
value written to a float's precision, and two steps closer in time than that have the same time.

The vectors `TIME` and `YEARS` come first, then the vectors of the report in the order they were
recorded. A time is a report step.
"""

from bores.outputs.summary.layout import (
    DEFAULT_START_DATE,
    SIMULATOR_CODE,
    SPECIFICATION_NAME_WIDTH,
    SummaryLayout,
    build_layout,
    factors_for,
    layout_records,
)
from bores.outputs.summary.reader import (
    MAXIMUM_OPEN_FILES,
    SummaryFile,
    read_layout,
)
from bores.outputs.summary.writer import (
    SummaryWriter,
    collect_columns,
    write_column_records,
    write_column_summary,
    write_summary_files,
)

__all__ = [
    "DEFAULT_START_DATE",
    "MAXIMUM_OPEN_FILES",
    "SIMULATOR_CODE",
    "SPECIFICATION_NAME_WIDTH",
    "SummaryFile",
    "SummaryLayout",
    "SummaryWriter",
    "build_layout",
    "collect_columns",
    "factors_for",
    "layout_records",
    "read_layout",
    "write_column_records",
    "write_column_summary",
    "write_summary_files",
]
