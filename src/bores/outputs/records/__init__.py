"""
Record files: the sequence of (name, count, type, data) records that the result files of
reservoir simulators are made of, in their binary and their text form.

Nothing here knows what a record means. `bores.outputs.summary` and the modules after it give the
records of a summary, a restart or a grid file their meaning.
"""

from .index import RecordIndex as RecordIndex
from .reader import RecordFile as RecordFile
from .reader import RecordView as RecordView
from .types import ElementType as ElementType
from .types import Record as Record
from .types import RecordEntry as RecordEntry
from .writer import RecordWriter as RecordWriter
from .writer import write_records as write_records
