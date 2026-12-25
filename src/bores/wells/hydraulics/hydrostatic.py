"""
Connection pressures from the weight of the fluid between connections.

References:


Method: the hydrostatic head of the fluid between connections; textbook physics, no source needed.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.types import Number, NumberArray, OneDimension, UnitSystem
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionFluids,
    PhaseValues,
    compute_hydrostatic_pressure,
    compute_static_mixture_density,
    get_gravitational_acceleration,
    make_single_bore_tree,
    plan_tree_walk,
)

__all__ = [
    "compute_perforation_pressures",
    "get_pressure_per_density_and_depth",
    "walk_hydrostatic_pressures",
]


@numba.njit(cache=True, error_model="numpy")
def walk_hydrostatic_pressures(
    reference_depth: Number,
    reference_measured_depth: Number,
    reference_pressure: Number,
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_fluids: ConnectionFluids,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    branches: BranchTree,
    pressure_per_density_and_depth: Number,
    pressures: NumberArray[OneDimension],
) -> None:
    """
    Writes the flowing pressure at each connection into `pressures`, from the weight of the fluid
    between connections, working outward from `reference_depth` along the wellbore, with no
    friction.

    The wellbore is walked as `plan_tree_walk` plans it, so the connections are taken in order
    of measured depth along their branch, and a lateral's fluid joins the main bore at its
    junction. The fluid in a segment is the commingled mixture of every connection the segment
    carries the flow of. If none of them flows, it is their saturation-weighted reservoir fluid
    instead, or that of the connection the segment ends at if it carries none.

    The scalar inputs are taken in the data type of `pressures`.

    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_measured_depth: Measured depth along the main bore of `reference_depth`.
    :param reference_pressure: Pressure at `reference_depth`.
    :param representative_depths: One vertical depth per connection.
    :param representative_measured_depths: One measured depth along its own branch per
        connection.
    :param connection_fluids: Reservoir conditions at each connection.
    :param connection_oil_rates: Each connection's own oil rate, at reservoir conditions.
    :param connection_water_rates: Each connection's own water rate, at reservoir conditions.
    :param connection_gas_rates: Each connection's own gas rate, at reservoir conditions.
    :param branches: How the branches of the wellbore join, with no laterals for a single bore.
    :param pressure_per_density_and_depth: Pressure of a column of density one and length one,
        in the unit system of the depths and densities.
    :param pressures: Output array, one entry per connection.
    :raises ValueError: If a connection with no flow beneath it has saturations that sum to zero.
    """
    count = representative_depths.shape[0]
    if count == 0:
        return
    walk = plan_tree_walk(
        reference_depth=reference_depth,
        reference_measured_depth=reference_measured_depth,
        representative_depths=representative_depths,
        representative_measured_depths=representative_measured_depths,
        connection_oil_rates=connection_oil_rates,
        connection_water_rates=connection_water_rates,
        connection_gas_rates=connection_gas_rates,
        branches=branches,
    )
    zero = pressures.dtype.type(0.0)
    scale = pressures.dtype.type(pressure_per_density_and_depth)

    # Sums over the connections each node carries the flow of, itself included. A junction starts
    # at zero and collects its subtree below.
    nodes = walk.node_count
    mass_sums = np.zeros(nodes, dtype=pressures.dtype)
    volume_sums = np.zeros(nodes, dtype=pressures.dtype)
    static_sums = np.zeros(nodes, dtype=pressures.dtype)
    counts = np.zeros(nodes, dtype=np.int64)
    static_density = np.empty(count, dtype=pressures.dtype)
    for idx in range(count):
        oil_rate = abs(connection_oil_rates[idx])
        water_rate = abs(connection_water_rates[idx])
        gas_rate = abs(connection_gas_rates[idx])
        mass_sums[idx] = (
            oil_rate * connection_fluids.oil_densities[idx]
            + water_rate * connection_fluids.water_densities[idx]
            + gas_rate * connection_fluids.gas_densities[idx]
        )
        volume_sums[idx] = oil_rate + water_rate + gas_rate
        static_density[idx] = compute_static_mixture_density(
            saturations=PhaseValues(
                oil=connection_fluids.oil_saturations[idx],  # type: ignore[arg-type]
                water=connection_fluids.water_saturations[idx],  # type: ignore[arg-type]
                gas=connection_fluids.gas_saturations[idx],  # type: ignore[arg-type]
            ),
            densities=PhaseValues(
                oil=connection_fluids.oil_densities[idx],  # type: ignore[arg-type]
                water=connection_fluids.water_densities[idx],  # type: ignore[arg-type]
                gas=connection_fluids.gas_densities[idx],  # type: ignore[arg-type]
            ),
        )
        static_sums[idx] = static_density[idx]
        counts[idx] = 1

    # A parent comes before its children among the steps below the reference, so adding each
    # step's sums into its parent's from the last step to the first completes every subtree.
    below = walk.branch_split
    total_mass, total_volume, total_static = zero, zero, zero
    total_count = 0
    for step in range(below - 1, -1, -1):
        node = walk.end_nodes[step]
        parent = walk.previous_indices[step]
        if parent >= 0:
            mass_sums[parent] += mass_sums[node]
            volume_sums[parent] += volume_sums[node]
            static_sums[parent] += static_sums[node]
            counts[parent] += counts[node]
        else:
            total_mass += mass_sums[node]
            total_volume += volume_sums[node]
            total_static += static_sums[node]
            total_count += counts[node]

    node_pressures = (
        pressures if pressures.shape[0] == nodes else np.empty(nodes, dtype=pressures.dtype)
    )
    for step in range(below):
        node = walk.end_nodes[step]
        parent = walk.previous_indices[step]
        if volume_sums[node] > 0.0:
            density = mass_sums[node] / volume_sums[node]
        else:
            density = static_sums[node] / counts[node]
        start = reference_pressure if parent < 0 else node_pressures[parent]
        node_pressures[node] = start + (
            walk.geometric_signs[step] * density * walk.vertical_distances[step] * scale
        )

    # The connections nearer the surface than the reference carry what is below it, and those
    # between it and them, so the sums grow as the walk goes up.
    running_mass, running_volume, running_static = total_mass, total_volume, total_static
    running_count = total_count
    for step in range(below, walk.end_nodes.shape[0]):
        node = walk.end_nodes[step]
        parent = walk.previous_indices[step]
        if running_volume > 0.0:
            density = running_mass / running_volume
        elif running_count > 0:
            density = running_static / running_count
        else:
            density = static_density[node]
        start = reference_pressure if parent < 0 else node_pressures[parent]
        node_pressures[node] = start + (
            walk.geometric_signs[step] * density * walk.vertical_distances[step] * scale
        )
        running_mass += mass_sums[node]
        running_volume += volume_sums[node]
        running_static += static_sums[node]
        running_count += 1

    if pressures.shape[0] != nodes:
        pressures[:] = node_pressures[:count]


def get_pressure_per_density_and_depth(unit_system: UnitSystem) -> Number:
    """
    Returns the pressure of a column of density one and length one, in a unit system, as the constants are set
    now.

    :param unit_system: The unit system of the depths and densities.
    :returns: The pressure.
    """
    return compute_hydrostatic_pressure(
        density=1.0,
        gravitational_acceleration=get_gravitational_acceleration(unit_system),
        length=1.0,
        unit_system=unit_system,
    )


def compute_perforation_pressures(
    reference_depth: Number,
    reference_pressure: Number,
    representative_depths: NumberArray[OneDimension],
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    connection_fluids: ConnectionFluids,
    unit_system: UnitSystem,
    representative_measured_depths: NumberArray[OneDimension] | None = None,
    reference_measured_depth: Number | None = None,
    branches: BranchTree | None = None,
    out: NumberArray[OneDimension] | None = None,
    dtype: npt.DTypeLike = None,
) -> NumberArray[OneDimension]:
    """
    Computes the flowing pressure at each connection from the weight of the fluid between
    connections, working outward from the well's reference depth, with no friction.

    The fluid in a segment is the commingled mixture of every connection beneath it, whether
    the well produces (it flows up past them) or injects (it flows down to them): the total mass
    rate of those connections over their total volume rate, at reservoir conditions. A
    segment with no flow beneath it holds the saturation-weighted reservoir fluid of the
    connections beneath it instead, or of the nearest connection if none is beneath it.
    Only the difference in true vertical depth matters, not the length or angle of the bore.

    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_pressure: Pressure at `reference_depth`.
    :param representative_depths: One depth per connection.
    :param connection_oil_rates: Each connection's own oil rate, at reservoir conditions.
    :param connection_water_rates: Each connection's own water rate, at reservoir conditions.
    :param connection_gas_rates: Each connection's own gas rate, at reservoir conditions.
    :param connection_fluids: Reservoir conditions at each connection.
    :param unit_system: The unit system the depths, densities and pressure are in.
    :param representative_measured_depths: One measured depth along the wellbore per connection.
        The depths themselves, for a vertical bore, if not given.
    :param reference_measured_depth: Measured depth along the wellbore of `reference_depth`.
        `reference_depth` itself if not given.
    :param branches: How the branches of the wellbore join. A single bore, with no laterals, if
        not given.
    :param out: Optional preallocated output array, one entry per connection.
    :param dtype: Optional output array data type. Ignored if `out` is given. The data type of
        `representative_depths` if not given.
    :returns: Pressure at each connection.
    :raises ValidationError: If the per-connection inputs don't all have the same length, or `out`
        is the wrong length.
    """
    count = len(representative_depths)
    if not (
        len(connection_fluids.pressures)
        == len(connection_oil_rates)
        == len(connection_water_rates)
        == len(connection_gas_rates)
        == count
    ):
        raise ValidationError("All per-connection inputs must have the same length.")
    if out is not None and len(out) != count:
        raise ValidationError("If given, `out` must have one entry per connection.")

    if out is not None:
        pressures = out
    else:
        pressures = np.empty(
            count, dtype=np.dtype(dtype) if dtype is not None else representative_depths.dtype
        )

    pressures = typing.cast("NumberArray[OneDimension]", pressures)
    walk_hydrostatic_pressures(
        reference_depth=reference_depth,
        reference_measured_depth=reference_depth
        if reference_measured_depth is None
        else reference_measured_depth,
        reference_pressure=reference_pressure,
        representative_depths=representative_depths,
        representative_measured_depths=representative_depths
        if representative_measured_depths is None
        else representative_measured_depths,
        connection_fluids=connection_fluids,
        connection_oil_rates=connection_oil_rates,
        connection_water_rates=connection_water_rates,
        connection_gas_rates=connection_gas_rates,
        branches=make_single_bore_tree(dtype=pressures.dtype) if branches is None else branches,
        pressure_per_density_and_depth=get_pressure_per_density_and_depth(unit_system),
        pressures=pressures,
    )
    return pressures
