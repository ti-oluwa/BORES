"""
What relates a well's bottom-hole pressure to its tubing head pressure, as the resolver sees it.

A well's tubing performance is either a hydraulics correlation (`WellBoreModel`) or the deck's
vertical flow performance tables (`VFPTables`). `WellTubing` is the single object the resolver
passes around for one well.
"""

import typing

import numba
import numpy as np

from bores.types import Boolean, Integer, Number, NumberArray, OneDimension
from bores.wells.base import WellType
from bores.wells.compile import CompiledWellSystem, WellKind
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.vfp import VFPGrid, VFPTable, VFPTables
from bores.wells.workspace import ConnectionRates

__all__ = [
    "FlowingFluid",
    "WellTubing",
    "compute_flowing_density",
    "compute_zero_flow_density",
    "resolve_well_tubing",
]


class FlowingFluid(typing.NamedTuple):
    """What a well's connections hold, characterised well enough to weigh a column of what it flows."""

    oil_densities: NumberArray[OneDimension]
    """Reservoir-condition oil density at each connection."""

    water_densities: NumberArray[OneDimension]
    """Reservoir-condition water density at each connection."""

    gas_densities: NumberArray[OneDimension]
    """Reservoir-condition gas density at each connection."""

    zero_flow_density: Number
    """
    Density of the column when the well flows nothing: each flowing phase's density, weighted by
    that phase's share of the well's total deliverability.
    """


class WellTubing(typing.NamedTuple):
    """The tubing performance of one well, resolved for the current moment of a run."""

    wellbore: WellBoreModel | None
    """Hydraulics correlation. Also distributes pressure across the well's connections."""

    vfp_table: VFPTable | None
    """The VFP table the well's control currently selects."""

    artificial_lift_quantity: Number
    """The artificial lift quantity the well currently operates at."""

    flowing_fluid: FlowingFluid | None = None
    """
    The fluid the well flows. Needed to move a VFP table's BHP between its datum depth
    and the well's reference depth, when they differ.
    """

    @property
    def vfp_grid(self) -> VFPGrid | None:
        """The grid of the well's VFP table, in the form compiled lookups read, if it has one."""
        return self.vfp_table.grid if self.vfp_table is not None else None

    @property
    def uses_tubing_fluid_table(self) -> bool:
        """Checks whether the tubing head pressure is found by marching up the tubing with fluid tables."""
        return self.wellbore is not None and self.wellbore.tubing_fluid_table is not None

    @property
    def needs_surface_sample(self) -> bool:
        """Checks whether the tubing head pressure needs the surface fluid properties of a sample."""
        return (
            self.vfp_table is None
            and self.wellbore is not None
            and self.wellbore.tubing_fluid_table is None
        )

    @property
    def can_evaluate_thp(self) -> bool:
        """Checks whether a THP can be found from a BHP, by a correlation or a VFP table."""
        return self.wellbore is not None or self.vfp_table is not None


def resolve_well_tubing(
    *,
    tubing_performance: WellBoreModel | VFPTables | None,
    compiled_system: CompiledWellSystem,
    well_row: Integer,
) -> WellTubing:
    """
    Picks a well's tubing performance, reading its VFP table number and ALQ from the compiled
    controls so a change made by a schedule action takes effect on the next solve.

    :param tubing_performance: A correlation, a collection of VFP tables, or `None`.
    :param compiled_system: The compiled well system holding the well's controls.
    :param well_row: The well's row.
    :returns: The well's `WellTubing`. A collection of tables yields no table for a well that
        has no table number.
    :raises ValidationError: If the well's table number is not in the collection.
    """
    controls = compiled_system.controls
    artificial_lift_quantity = controls.artificial_lift_quantities[well_row]
    if isinstance(tubing_performance, VFPTables):
        table_number = controls.get_vfp_table_number(well_row=well_row)
        if table_number is None:
            return WellTubing(None, None, artificial_lift_quantity)

        well_type = (
            WellType.INJECTOR
            if controls.well_kinds[well_row] == WellKind.INJECTOR
            else WellType.PRODUCER
        )
        return WellTubing(
            None,
            tubing_performance.table(table_number, well_type=well_type),
            artificial_lift_quantity,
        )
    return WellTubing(tubing_performance, None, artificial_lift_quantity)


@numba.njit(cache=True, error_model="numpy")
def compute_zero_flow_density(
    well_indices: NumberArray[OneDimension],
    oil_mobilities: NumberArray[OneDimension],
    water_mobilities: NumberArray[OneDimension],
    gas_mobilities: NumberArray[OneDimension],
    oil_densities: NumberArray[OneDimension],
    water_densities: NumberArray[OneDimension],
    gas_densities: NumberArray[OneDimension],
    oil_flows: Boolean,
    water_flows: Boolean,
    gas_flows: Boolean,
) -> Number:
    oil_weights = well_indices * oil_mobilities
    water_weights = well_indices * water_mobilities
    gas_weights = well_indices * gas_mobilities

    oil_total = oil_weights.sum()
    water_total = water_weights.sum()
    gas_total = gas_weights.sum()

    oil_average = (
        np.dot(oil_weights, oil_densities) / oil_total if oil_total > 0.0 else oil_densities.mean()
    )
    water_average = (
        np.dot(water_weights, water_densities) / water_total
        if water_total > 0.0
        else water_densities.mean()
    )
    gas_average = (
        np.dot(gas_weights, gas_densities) / gas_total if gas_total > 0.0 else gas_densities.mean()
    )

    oil_deliverability = oil_total if oil_flows else 0.0
    water_deliverability = water_total if water_flows else 0.0
    gas_deliverability = gas_total if gas_flows else 0.0
    total_deliverability = oil_deliverability + water_deliverability + gas_deliverability

    if total_deliverability > 0.0:
        oil_fraction = oil_deliverability / total_deliverability
        water_fraction = water_deliverability / total_deliverability
        gas_fraction = gas_deliverability / total_deliverability
    else:
        flowing = int(oil_flows) + int(water_flows) + int(gas_flows)
        oil_fraction = 1.0 / flowing if oil_flows else 0.0
        water_fraction = 1.0 / flowing if water_flows else 0.0
        gas_fraction = 1.0 / flowing if gas_flows else 0.0

    return oil_fraction * oil_average + water_fraction * water_average + gas_fraction * gas_average


@numba.njit(cache=True, error_model="numpy")
def compute_flowing_density(
    flowing_fluid: FlowingFluid, connection_rates: ConnectionRates
) -> Number:
    """
    Computes the density of the mixture a well flows as its total mass rate over its total volume rate,
    both at reservoir conditions, summed over every phase at every connection.

    A well flowing nothing is given `flowing_fluid.zero_flow_density`.

    :param flowing_fluid: What the well's connections hold.
    :param connection_rates: Reservoir-condition rate of each phase at each connection.
    :returns: The mixture density.
    """
    oil_rate = np.abs(connection_rates.oil)
    water_rate = np.abs(connection_rates.water)
    gas_rate = np.abs(connection_rates.gas)
    volumetric_rate = oil_rate.sum() + water_rate.sum() + gas_rate.sum()
    if volumetric_rate <= 0.0:
        return flowing_fluid.zero_flow_density

    mass_rate = (
        np.dot(oil_rate, flowing_fluid.oil_densities)
        + np.dot(water_rate, flowing_fluid.water_densities)
        + np.dot(gas_rate, flowing_fluid.gas_densities)
    )
    return mass_rate / volumetric_rate
