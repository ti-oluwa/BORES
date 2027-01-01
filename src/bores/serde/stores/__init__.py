"""`Serializable` storage backends."""

import typing

from bores.exports import export_lazily

from .base import (
    DataStore as DataStore,
)
from .base import (
    DataValidator as DataValidator,
)
from .base import (
    StoreSerializable as StoreSerializable,
)

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.serde.stores.factory import (
        open_store as open_store,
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
