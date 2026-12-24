"""Transmissibilities of the connections of a grid, and the region multipliers applied to them."""

from bores.reservoir.transmissibility.connections import (
    ConnectionTransmissibilities,
    compute_connection_transmissibilities,
)
from bores.reservoir.transmissibility.region_multipliers import (
    RegionMultipliers,
    apply_region_multipliers,
    build_region_multipliers,
)

__all__ = [
    "ConnectionTransmissibilities",
    "RegionMultipliers",
    "apply_region_multipliers",
    "build_region_multipliers",
    "compute_connection_transmissibilities",
]
