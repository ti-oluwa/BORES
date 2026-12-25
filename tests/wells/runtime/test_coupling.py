"""Tests for `bores.wells.runtime.coupling`: layout of flowing connections, gather and depth correction."""

import numpy as np
import pytest

from bores.wells.hydraulics.base import ConnectionDerivatives, ConnectionFluids
from bores.wells.runtime.compile import CompiledWellSystem
from bores.wells.runtime.coupling import (
    DERIVATIVE_SHAPES,
    WellCouplingBuffers,
    build_well_coupling_buffers,
    gather_connection_fluids,
    get_well_connection_derivatives,
    get_well_connection_fluids,
    refresh_flowing_layout,
)
from tests.wells.resolution.groups.test_allocation import build_group_system

HYDROSTATIC_SCALE = 0.00694
N_WELLS = 4
CONNECTIONS = 4


def make_system() -> CompiledWellSystem:
    _, _, _, _, system = build_group_system(
        wells_per_group=2, groups=2, connections=CONNECTIONS, return_system=True
    )
    return system[0]


def cell_depths(compiled: CompiledWellSystem) -> np.ndarray:
    return 10.0 * np.arange(int(compiled.perforations.cell_indices.max()) + 1)


def make_cell_data(n_cells: int) -> tuple[ConnectionFluids, ConnectionDerivatives]:
    rng = np.random.default_rng(7)
    fluids = ConnectionFluids(**{
        name: rng.uniform(0.1, 1.0, n_cells) for name in ConnectionFluids._fields
    })
    derivatives = ConnectionDerivatives(**{
        name: rng.uniform(-1.0, 1.0, (n_cells, *shape))
        for name, shape in DERIVATIVE_SHAPES.items()
    })
    return fluids, derivatives


def gather(
    buffers: WellCouplingBuffers, fluids: ConnectionFluids, derivatives: ConnectionDerivatives
) -> None:
    gather_connection_fluids(
        cell_fluids=fluids,
        cell_derivatives=derivatives,
        slot_cells=buffers.perforation_cells,
        depth_offsets=buffers.depth_offsets,
        hydrostatic_scale=HYDROSTATIC_SCALE,
        n_slots=int(buffers.flowing_offsets[-1]),
        out_fluids=buffers.fluids,
        out_derivatives=buffers.derivatives,
    )


class TestFlowingLayout:
    """The slots are the flowing connections of each well, in order."""

    def test_each_wells_slots_are_its_flowing_connection_rows(self) -> None:
        compiled = make_system()
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=cell_depths(compiled), dtype=np.float64
        )
        for well_row in range(N_WELLS):
            start, stop = buffers.flowing_offsets[well_row : well_row + 2]
            np.testing.assert_array_equal(
                buffers.flowing_perforations[start:stop],
                compiled.get_flowing_connection_rows(well_row=well_row),
            )

    def test_a_shut_completion_leaves_the_layout_after_a_refresh_and_buffers_stay_put(
        self,
    ) -> None:
        compiled = make_system()
        depths = cell_depths(compiled)
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=depths, dtype=np.float64
        )
        slots_before = int(buffers.flowing_offsets[-1])
        fluid_identity = id(buffers.fluids.pressures)
        compiled.perforations.completion_statuses[compiled.perforations.well_offsets[1]] = 0

        refreshed = refresh_flowing_layout(
            buffers, compiled_system=compiled, cell_center_depths=depths
        )

        assert refreshed is buffers
        assert int(buffers.flowing_offsets[-1]) == slots_before - 1
        assert id(buffers.fluids.pressures) == fluid_identity
        assert len(get_well_connection_fluids(buffers, well_row=1).pressures) == CONNECTIONS - 1


class TestGather:
    """Each slot holds its cell's conditions, and a well sees views of its own slice."""

    def test_slots_hold_the_conditions_and_derivatives_of_their_cells(self) -> None:
        compiled = make_system()
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=cell_depths(compiled), dtype=np.float64
        )
        fluids, derivatives = make_cell_data(len(cell_depths(compiled)))
        gather(buffers, fluids, derivatives)

        n_slots = int(buffers.flowing_offsets[-1])
        cells = buffers.perforation_cells[:n_slots]
        for name in ConnectionFluids._fields:
            if name == "pressures":
                continue
            np.testing.assert_array_equal(
                getattr(buffers.fluids, name)[:n_slots], getattr(fluids, name)[cells], err_msg=name
            )
        for name in DERIVATIVE_SHAPES:
            np.testing.assert_array_equal(
                getattr(buffers.derivatives, name)[:n_slots],
                getattr(derivatives, name)[cells],
                err_msg=name,
            )

    def test_a_well_gets_views_not_copies(self) -> None:
        compiled = make_system()
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=cell_depths(compiled), dtype=np.float64
        )
        view = get_well_connection_fluids(buffers, well_row=2)
        derivative_view = get_well_connection_derivatives(buffers, well_row=2)
        assert np.shares_memory(view.oil_mobilities, buffers.fluids.oil_mobilities)
        assert np.shares_memory(derivative_view.ds_dx, buffers.derivatives.ds_dx)
        assert len(view.pressures) == CONNECTIONS


class TestConnectionPressure:
    """A connection's pressure includes the column between its cell centre and the perforation."""

    def test_two_perforations_in_one_cell_differ_by_the_mixture_weight_of_their_depth_gap(
        self,
    ) -> None:
        compiled = make_system()
        perforations = compiled.perforations
        first = int(perforations.well_offsets[0])
        perforations.cell_indices[first + 1] = perforations.cell_indices[first]
        perforations.representative_depths[first] = 100.0
        perforations.representative_depths[first + 1] = 130.0
        depths = cell_depths(compiled)
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=depths, dtype=np.float64
        )
        fluids, derivatives = make_cell_data(len(depths))
        gather(buffers, fluids, derivatives)

        cell = int(perforations.cell_indices[first])
        mixture = (
            fluids.oil_saturations[cell] * fluids.oil_densities[cell]
            + fluids.water_saturations[cell] * fluids.water_densities[cell]
            + fluids.gas_saturations[cell] * fluids.gas_densities[cell]
        )
        pressures = get_well_connection_fluids(buffers, well_row=0).pressures
        assert pressures[1] - pressures[0] == pytest.approx(mixture * HYDROSTATIC_SCALE * 30.0)

    def test_a_perforation_at_its_cell_centre_reads_the_cell_pressure(self) -> None:
        compiled = make_system()
        perforations = compiled.perforations
        depths = cell_depths(compiled)
        perforations.representative_depths[:] = depths[perforations.cell_indices]
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=depths, dtype=np.float64
        )
        fluids, derivatives = make_cell_data(len(depths))
        gather(buffers, fluids, derivatives)
        n_slots = int(buffers.flowing_offsets[-1])
        np.testing.assert_array_equal(
            buffers.fluids.pressures[:n_slots],
            fluids.pressures[buffers.perforation_cells[:n_slots]],
        )


class TestGatherWritesEverySlot:
    """The gather is parallel and writes through arrays held in tuples; no slot may be missed."""

    @pytest.mark.parametrize("threads", [1, 4])
    def test_every_slot_of_every_array_is_written_with_any_thread_count(
        self, threads: int
    ) -> None:
        import numba

        compiled = make_system()
        depths = cell_depths(compiled)
        buffers = build_well_coupling_buffers(
            compiled_system=compiled, cell_center_depths=depths, dtype=np.float64
        )
        for array in (*buffers.fluids, *buffers.derivatives):
            array[...] = np.nan
        fluids, derivatives = make_cell_data(len(depths))
        previous = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            gather(buffers, fluids, derivatives)
        finally:
            numba.set_num_threads(previous)

        n_slots = int(buffers.flowing_offsets[-1])
        for name, array in (
            *zip(buffers.fluids._fields, buffers.fluids, strict=True),
            *zip(buffers.derivatives._fields, buffers.derivatives, strict=True),
        ):
            assert np.isfinite(array[:n_slots]).all(), name
