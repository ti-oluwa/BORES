"""
Result files of a run in the formats that reservoir simulators and their viewers exchange.

`records` holds the layer under every such file. `bores.outputs` reads and writes nothing else
yet: the files that mean something (summary, restart, grid) are built on it.
"""

from .records import ElementType as ElementType
from .records import Record as Record
from .records import RecordEntry as RecordEntry
from .records import RecordFile as RecordFile
from .records import RecordWriter as RecordWriter
from .records import write_records as write_records
