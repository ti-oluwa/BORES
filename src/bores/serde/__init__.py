"""
Serialization and the stores that keep what is serialized.

With it you can save rock, fluid tables, equilibrium and states to a file and read them back (`to_file`,
`from_file`, or `dump` and `load` for plain data),
keep a run's states in a file as it goes (`DataStream`, `open_store`), and pick the format by the
file's name (`.json`, `.yaml`, `.h5`, `.zarr`).

```python
import tempfile

import bores

table = bores.DepthTable(
    depths=bores.array([8300.0, 8450.0]), values=bores.array([1270.0, 1270.0])
)
with tempfile.TemporaryDirectory() as folder:
    table.to_file(f"{folder}/table.json")
    print(bores.DepthTable.from_file(f"{folder}/table.json").at_depth(8400.0))
```

**Safety of what is read**: a `.zarr`, `.h5`, `.json` or `.yaml` file is read as data. BORES runs no
code from it, opens no other file for it and limits what it may allocate (`load_limits` lowers the
limits for one call). `ZarrStore` reads the usual compressors and the one given as `compressor=`.
HDF5 and the compressors are C libraries, so keep them up to date, and read files from strangers in
a process with few rights. Never unpickle a case, a `RunSpec` or an ensemble member that you did
not write: pickle runs code.
"""

import typing

from bores.exports import export_lazily

from .base import (
    Serializable as Serializable,
)
from .base import (
    dump as dump,
)
from .base import (
    load as load,
)
from .stores.base import (
    DataStore as DataStore,
)
from .stores.base import (
    DataValidator as DataValidator,
)
from .stores.base import (
    StoreSerializable as StoreSerializable,
)
from .stores.factory import (
    open_store as open_store,
)
from .stream import (
    DataStream as DataStream,
)
from .stream import (
    StreamProgress as StreamProgress,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.serde.base import (
        register_type_deserializer as register_type_deserializer,
    )
    from bores.serde.base import (
        register_type_serializer as register_type_serializer,
    )
    from bores.serde.stores.hdf5 import (
        HDF5Store as HDF5Store,
    )
    from bores.serde.stores.json import (
        JSONStore as JSONStore,
    )
    from bores.serde.stores.yaml import (
        YAMLStore as YAMLStore,
    )
    from bores.serde.stores.zarr import (
        ZarrStore as ZarrStore,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
