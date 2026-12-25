"""
What relates a well's bottom-hole pressure to its tubing head pressure, as the resolver sees it.

A well's tubing performance is either a hydraulics correlation (`WellBoreModel`) or the deck's
vertical flow performance tables (`VFPTables`). `WellTubing` is the single object the resolver
passes around for one well.

Behaviour followed: `VFP` tables give the bottom-hole pressure at the datum as a function of the
flow rate, tubing head pressure, water fraction, gas fraction and artificial lift quantity, as the
`VFPPROD` and `VFPINJ` keywords document. No paper is cited.
"""

import typing

from bores.types import Integer, Number
from bores.wells.base import WellType
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.vfp import VFPGrid, VFPTable, VFPTables
from bores.wells.resolution.tubing.heads import FlowingFluid
from bores.wells.runtime.compile import CompiledWellSystem, WellKind

__all__ = ["WellTubing", "resolve_well_tubing"]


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
