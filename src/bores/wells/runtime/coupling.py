"""
Run-long buffers that couple the wells to the cells they perforate.

A solver gathers, once per iteration, the fluid conditions and their derivatives at every flowing
connection of every well into flat arrays, and hands each well a view of its own slice. Nothing
here allocates per iteration, and the gather is a compiled loop over connections.

**Layout.** A well's *flowing* connections (`CompiledWellSystem.get_flowing_connection_rows`) are
laid out one after the other. `flowing_offsets` is the CSR index of the wells into that list and
`flowing_perforations` gives the perforation row of each slot. A completion that opens or shuts
changes the layout, so `refresh_flowing_layout` rewrites it in place on such a schedule event.

**Connection pressure.** The pressure of a connection is its cell's pressure plus the weight of
the column between the cell centre and the perforation, `rho_mix * gamma * depth_offset`, with
`rho_mix = sum(S_phase * rho_phase)` the saturation-weighted density of the cell. The derivative of
that correction with respect to the cell's saturations and pressure is not part of the well
Jacobian, because `ConnectionDerivatives` has no pressure row. It is small next to the drawdown and
omitted.

**Dissolved gas in water.** `ConnectionFluids.solution_gas_water_ratios` (`Rsw`) and the third row
of `ConnectionDerivatives.dr_dx` carry the gas the water holds, so that a gas-water (`DISGASW`)
producer reports the gas its water brings to the surface.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.precision import get_compute_dtype
from bores.types import IntArray, Number, NumberArray, OneDimension
from bores.wells.hydraulics.base import ConnectionDerivatives, ConnectionFluids
from bores.wells.runtime.compile import CompiledWellSystem

__all__ = [
    "WellCouplingBuffers",
    "build_well_coupling_buffers",
    "gather_connection_fluids",
    "get_well_connection_derivatives",
    "get_well_connection_fluids",
    "refresh_flowing_layout",
]

INDEX_DTYPE = np.int32

DERIVATIVE_SHAPES: dict[str, tuple[int, ...]] = {
    "ds_dx": (3, 3),
    "dʎ_dx": (3, 3),
    "db_dx": (3, 3),
    "dr_dx": (4, 3),
    "dρ_dx": (3, 3),
    "dμ_dx": (3, 3),
    "dσ_dx": (3,),
}
"""Shape of each `ConnectionDerivatives` field after its leading connection axis."""


class WellCouplingBuffers(typing.NamedTuple):
    """The flat connection arrays of every flowing connection and the layout that indexes them."""

    flowing_offsets: IntArray[OneDimension]
    """Shape `(n_wells + 1,)`, int32. Well `w`'s slots are `flowing_offsets[w]:flowing_offsets[w + 1]`."""

    flowing_perforations: IntArray[OneDimension]
    """Shape `(n_perforations,)`, int32. The perforation row of each slot. Only the first
    `flowing_offsets[-1]` entries mean anything."""

    perforation_cells: IntArray[OneDimension]
    """Shape `(n_perforations,)`, int32. The cell of each slot, valid as `flowing_perforations`."""

    depth_offsets: NumberArray[OneDimension]
    """Shape `(n_perforations,)`. Perforation depth minus its cell's centre depth, for each slot."""

    fluids: ConnectionFluids
    """Conditions at every slot, one flat array per property, sized for every perforation."""

    derivatives: ConnectionDerivatives
    """Derivatives of those conditions at every slot, sized for every perforation."""


def build_well_coupling_buffers(
    *,
    compiled_system: CompiledWellSystem,
    cell_center_depths: NumberArray[OneDimension],
    dtype: npt.DTypeLike = None,
) -> WellCouplingBuffers:
    """
    Allocates the coupling buffers, once per run, and lays out the flowing connections.

    The arrays are sized for every perforation of every well, the most that can ever flow, so a
    later change of completions never reallocates.

    :param compiled_system: The compiled wells.
    :param cell_center_depths: Shape `(n_cells,)` depth of each cell's centre, positive down.
    :param dtype: Floating point type of the value arrays. `bores.precision.get_compute_dtype()` if not
        given.
    :returns: The buffers, laid out for the current completion statuses.
    """
    resolved_dtype = np.dtype(dtype if dtype is not None else get_compute_dtype())
    capacity = compiled_system.perforations.cell_indices.shape[0]
    fluids = ConnectionFluids(**{  # type: ignore[arg-type]
        name: np.empty(capacity, dtype=resolved_dtype) for name in ConnectionFluids._fields
    })
    derivatives = ConnectionDerivatives(**{  # type: ignore[arg-type]
        name: np.empty((capacity, *shape), dtype=resolved_dtype)
        for name, shape in DERIVATIVE_SHAPES.items()
    })
    buffers = WellCouplingBuffers(
        flowing_offsets=np.zeros(len(compiled_system.names) + 1, dtype=INDEX_DTYPE),
        flowing_perforations=np.zeros(capacity, dtype=INDEX_DTYPE),
        perforation_cells=np.zeros(capacity, dtype=INDEX_DTYPE),
        depth_offsets=np.zeros(capacity, dtype=resolved_dtype),  # type: ignore[arg-type]
        fluids=fluids,
        derivatives=derivatives,
    )
    return refresh_flowing_layout(
        buffers, compiled_system=compiled_system, cell_center_depths=cell_center_depths
    )


def refresh_flowing_layout(
    buffers: WellCouplingBuffers,
    *,
    compiled_system: CompiledWellSystem,
    cell_center_depths: NumberArray[OneDimension],
) -> WellCouplingBuffers:
    """
    Rewrites the layout in place for the current completion and open statuses. Call it only on a
    schedule event that changes them.

    :param buffers: The run's buffers.
    :param compiled_system: The compiled wells, with their current statuses.
    :param cell_center_depths: Shape `(n_cells,)` depth of each cell's centre, positive down.
    :returns: `buffers`, rewritten.
    """
    perforations = compiled_system.perforations
    slot = 0
    for well_row in range(len(compiled_system.names)):
        buffers.flowing_offsets[well_row] = slot
        rows = compiled_system.get_flowing_connection_rows(well_row=well_row)
        stop = slot + rows.shape[0]
        buffers.flowing_perforations[slot:stop] = rows
        slot = stop
    buffers.flowing_offsets[-1] = slot

    rows = buffers.flowing_perforations[:slot]
    cells = perforations.cell_indices[rows]
    buffers.perforation_cells[:slot] = cells
    buffers.depth_offsets[:slot] = (
        perforations.representative_depths[rows] - cell_center_depths[cells]
    )
    return buffers


def get_well_connection_fluids(
    buffers: WellCouplingBuffers, *, well_row: int | np.integer
) -> ConnectionFluids:
    """
    Returns a well's flowing connections' conditions as views of the flat arrays. The tuple is
    the only allocation.

    :param buffers: The run's buffers, gathered into.
    :param well_row: The well's row.
    :returns: Views, one array per property.
    """
    start = buffers.flowing_offsets[well_row]
    stop = buffers.flowing_offsets[well_row + 1]
    return ConnectionFluids(*(array[start:stop] for array in buffers.fluids))  # type: ignore[arg-type]


def get_well_connection_derivatives(
    buffers: WellCouplingBuffers, *, well_row: int | np.integer
) -> ConnectionDerivatives:
    """
    Returns the derivatives of a well's flowing connections' conditions as views.

    :param buffers: The run's buffers, gathered into.
    :param well_row: The well's row.
    :returns: Views, one array per kind of property.
    """
    start = buffers.flowing_offsets[well_row]
    stop = buffers.flowing_offsets[well_row + 1]
    return ConnectionDerivatives(*(array[start:stop] for array in buffers.derivatives))  # type: ignore[arg-type]


@numba.njit(cache=True, parallel=True)
def gather_connection_fluids(
    cell_fluids: ConnectionFluids,
    cell_derivatives: ConnectionDerivatives,
    slot_cells: IntArray[OneDimension],
    depth_offsets: NumberArray[OneDimension],
    hydrostatic_scale: Number,
    n_slots: int,
    out_fluids: ConnectionFluids,
    out_derivatives: ConnectionDerivatives,
) -> None:
    """
    Copies each flowing connection's cell conditions and derivatives into the flat buffers, and
    adds the column between the cell centre and the perforation to the pressure.

    Slots write disjoint entries, so the loop is parallel. Call it from Python, not from inside
    another parallel region.

    :param cell_fluids: Conditions of every cell, one array of length `n_cells` per property.
    :param cell_derivatives: Derivatives of every cell's conditions, leading axis `n_cells`.
    :param slot_cells: The cell of each slot, `WellCouplingBuffers.perforation_cells`.
    :param depth_offsets: Perforation depth minus cell centre depth, per slot.
    :param hydrostatic_scale: Pressure of a unit column of unit density, as
        `get_pressure_per_density_and_depth` gives it for the unit system.
    :param n_slots: How many slots are in use, `flowing_offsets[-1]`.
    :param out_fluids: `WellCouplingBuffers.fluids`, written for the first `n_slots` entries.
    :param out_derivatives: `WellCouplingBuffers.derivatives`, written the same way.
    """
    # Arrays inside a tuple are not written back from a parallel loop, so each one is bound to a
    # name of its own first
    out_pressures = out_fluids.pressures
    out_gas_liquid_surface_tensions = out_fluids.gas_liquid_surface_tensions
    out_oil_densities = out_fluids.oil_densities
    out_water_densities = out_fluids.water_densities
    out_gas_densities = out_fluids.gas_densities
    out_oil_viscosities = out_fluids.oil_viscosities
    out_water_viscosities = out_fluids.water_viscosities
    out_gas_viscosities = out_fluids.gas_viscosities
    out_oil_saturations = out_fluids.oil_saturations
    out_water_saturations = out_fluids.water_saturations
    out_gas_saturations = out_fluids.gas_saturations
    out_oil_mobilities = out_fluids.oil_mobilities
    out_water_mobilities = out_fluids.water_mobilities
    out_gas_mobilities = out_fluids.gas_mobilities
    out_oil_formation_volume_factors = out_fluids.oil_formation_volume_factors
    out_water_formation_volume_factors = out_fluids.water_formation_volume_factors
    out_gas_formation_volume_factors = out_fluids.gas_formation_volume_factors
    out_solution_gas_oil_ratios = out_fluids.solution_gas_oil_ratios
    out_vaporized_oil_gas_ratios = out_fluids.vaporized_oil_gas_ratios
    out_solution_gas_water_ratios = out_fluids.solution_gas_water_ratios
    out_vaporized_water_gas_ratios = out_fluids.vaporized_water_gas_ratios
    out_ds_dx = out_derivatives.ds_dx
    out_dʎ_dx = out_derivatives.dʎ_dx
    out_db_dx = out_derivatives.db_dx
    out_dr_dx = out_derivatives.dr_dx
    out_dρ_dx = out_derivatives.dρ_dx
    out_dμ_dx = out_derivatives.dμ_dx
    out_dσ_dx = out_derivatives.dσ_dx
    for slot in numba.prange(n_slots):
        cell = slot_cells[slot]
        mixture_density = (
            cell_fluids.oil_saturations[cell] * cell_fluids.oil_densities[cell]
            + cell_fluids.water_saturations[cell] * cell_fluids.water_densities[cell]
            + cell_fluids.gas_saturations[cell] * cell_fluids.gas_densities[cell]
        )
        out_pressures[slot] = (
            cell_fluids.pressures[cell] + mixture_density * hydrostatic_scale * depth_offsets[slot]
        )
        out_gas_liquid_surface_tensions[slot] = cell_fluids.gas_liquid_surface_tensions[cell]
        out_oil_densities[slot] = cell_fluids.oil_densities[cell]
        out_water_densities[slot] = cell_fluids.water_densities[cell]
        out_gas_densities[slot] = cell_fluids.gas_densities[cell]
        out_oil_viscosities[slot] = cell_fluids.oil_viscosities[cell]
        out_water_viscosities[slot] = cell_fluids.water_viscosities[cell]
        out_gas_viscosities[slot] = cell_fluids.gas_viscosities[cell]
        out_oil_saturations[slot] = cell_fluids.oil_saturations[cell]
        out_water_saturations[slot] = cell_fluids.water_saturations[cell]
        out_gas_saturations[slot] = cell_fluids.gas_saturations[cell]
        out_oil_mobilities[slot] = cell_fluids.oil_mobilities[cell]
        out_water_mobilities[slot] = cell_fluids.water_mobilities[cell]
        out_gas_mobilities[slot] = cell_fluids.gas_mobilities[cell]
        out_oil_formation_volume_factors[slot] = cell_fluids.oil_formation_volume_factors[cell]
        out_water_formation_volume_factors[slot] = cell_fluids.water_formation_volume_factors[cell]
        out_gas_formation_volume_factors[slot] = cell_fluids.gas_formation_volume_factors[cell]
        out_solution_gas_oil_ratios[slot] = cell_fluids.solution_gas_oil_ratios[cell]
        out_vaporized_oil_gas_ratios[slot] = cell_fluids.vaporized_oil_gas_ratios[cell]
        out_solution_gas_water_ratios[slot] = cell_fluids.solution_gas_water_ratios[cell]
        out_vaporized_water_gas_ratios[slot] = cell_fluids.vaporized_water_gas_ratios[cell]

        out_ds_dx[slot] = cell_derivatives.ds_dx[cell]
        out_dʎ_dx[slot] = cell_derivatives.dʎ_dx[cell]
        out_db_dx[slot] = cell_derivatives.db_dx[cell]
        out_dr_dx[slot] = cell_derivatives.dr_dx[cell]
        out_dρ_dx[slot] = cell_derivatives.dρ_dx[cell]
        out_dμ_dx[slot] = cell_derivatives.dμ_dx[cell]
        out_dσ_dx[slot] = cell_derivatives.dσ_dx[cell]
