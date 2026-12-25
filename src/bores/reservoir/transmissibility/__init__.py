"""
Transmissibilities of the connections of a grid, and the region multipliers applied to them.

References:
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.
    Ertekin, T., Abou-Kassem, J. H. and King, G. R. (2001). Basic Applied Reservoir Simulation. SPE
        Textbook Series, Vol. 7. Society of Petroleum Engineers, Richardson.

Method: the two-point flux approximation, in which a connection's transmissibility combines the
half-transmissibilities of its two cells by the harmonic mean, with permeability scaled by `NTG`;
fault and region multipliers (`MULTREGT`) are applied to the result.
"""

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
