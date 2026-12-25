"""
Serialization and the stores that keep what is serialized.

**Safety of what is read**: a `.zarr`, `.h5`, `.json` or `.yaml` file is read as data. BORES runs no
code from it, opens no other file for it and limits what it may allocate (`load_limits` lowers the
limits for one call). `ZarrStore` reads the usual compressors and the one given as `compressor=`.
HDF5 and the compressors are C libraries, so keep them up to date, and read files from strangers in
a process with few rights. Never unpickle a case, a `RunSpec` or an ensemble member that you did
not write: pickle runs code.
"""

from .base import Serializable as Serializable
from .base import dump as dump
from .base import load as load
from .stores.base import DataStore as DataStore
from .stores.base import DataValidator as DataValidator
from .stores.base import StoreSerializable as StoreSerializable
from .stores.factory import open_store as open_store
from .stream import DataStream as DataStream
from .stream import StreamProgress as StreamProgress
