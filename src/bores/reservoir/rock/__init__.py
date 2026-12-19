"""Rock properties: permeability, porosity, saturation endpoints, compressibility."""

from bores.reservoir.rock.compressibility import (
    RockCompressibility,
    RockCompressibilityTable,
    RockCompressibilityTables,
)
from bores.reservoir.rock.model import Permeability, Rock
from bores.reservoir.rock.scaling.drainage import DRAINAGE_ENDPOINT_KEYWORDS, DrainageEndpoints
from bores.reservoir.rock.scaling.imbibition import (
    IMBIBITION_ENDPOINT_KEYWORDS,
    ImbibitionEndpoints,
)

__all__ = [
    "DRAINAGE_ENDPOINT_KEYWORDS",
    "IMBIBITION_ENDPOINT_KEYWORDS",
    "DrainageEndpoints",
    "ImbibitionEndpoints",
    "Permeability",
    "Rock",
    "RockCompressibility",
    "RockCompressibilityTable",
    "RockCompressibilityTables",
]
