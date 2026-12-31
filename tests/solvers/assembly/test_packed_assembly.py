"""
Tests of the packed flux kernel against the general one it stands in for, on bundled decks.
"""

import numba
import numpy as np
import pytest

from bores.solvers.assembly import topology as topology_module
from bores.solvers.assembly.assembly import assemble_interior, assemble_rows, begin_step
from bores.solvers.assembly.topology import build_row_blocks
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_case_with_wells

PACKED_CASES = [
    "three_phase",
    "three_phase_capillary",
    "wet_gas",
    "wet_gas_water_vapor",
    "live_oil_water_vapor",
    "layered_five_spot",
    "faulted",
]


@pytest.fixture(params=PACKED_CASES)
def packed_workspace(request: pytest.FixtureRequest) -> SolverWorkspace:
    _, workspace = make_case_with_wells(name=request.param)
    if workspace.packed_rows is None:
        pytest.skip("The packed kernel is for oil, water and gas with three unknowns")
    begin_step(workspace=workspace)
    return workspace


def split_into_blocks(
    *, workspace: SolverWorkspace, monkeypatch: pytest.MonkeyPatch, with_centers: bool
) -> SolverWorkspace:
    """The workspace with its rows in blocks of about thirty, so that connections are cut."""
    monkeypatch.setattr(topology_module, "ROWS_PER_BLOCK", 30)
    monkeypatch.setattr(topology_module, "MINIMUM_ROWS_TO_SPLIT", 60)
    topology = workspace.topology
    n_rows = topology.active.n_rows
    rows = np.arange(n_rows)
    centers = np.column_stack([rows % 7, rows // 7]).astype(np.float64) if with_centers else None
    blocks = build_row_blocks(
        n_rows=n_rows,
        connections=topology.connections,
        row_connections=topology.row_connections,
        centers=centers,
    )
    assert blocks.n_blocks > 1
    return workspace._replace(topology=topology._replace(blocks=blocks))


def run_general_kernel(*, workspace: SolverWorkspace, time_step_size: float) -> None:
    system = workspace.phase_system
    topology = workspace.topology
    assemble_rows(
        pairs=system.pairs,
        component_row=system.component_row,
        has_oil=True,
        has_water=True,
        has_gas=True,
        time_step_size=time_step_size,
        step_start_mass=workspace.state.step_start_mass,
        inverse_reference_densities=workspace.static.inverse_reference_densities,
        connection_rows=topology.connections.rows,
        transmissibility=topology.connections.transmissibility,
        depth_difference=topology.connections.depth_difference,
        threshold_pressure=topology.connections.threshold_pressure,
        row_indptr=topology.row_connections.indptr,
        row_connection=topology.row_connections.connection,
        row_sign=topology.row_connections.sign,
        row_slot=topology.row_connections.slot,
        pattern_indptr=topology.pattern.indptr,
        diagonal_slot=topology.pattern.diagonal_slot,
        frozen_upwind=workspace.upwind.frozen,  # type: ignore[union-attr]
        properties=workspace.properties,
        out_residual=workspace.system.residual,
        out_blocks=workspace.system.block_values,
    )


class TestPackedRowsKernel:
    """The packed kernel assembles the same system as the general kernel."""

    def test_the_residual_and_blocks_are_those_of_the_general_kernel(
        self, packed_workspace: SolverWorkspace
    ) -> None:
        assemble_interior(workspace=packed_workspace, time_step_size=1.5)
        residual = packed_workspace.system.residual.copy()
        blocks = packed_workspace.system.block_values.copy()
        run_general_kernel(workspace=packed_workspace, time_step_size=1.5)
        scale = max(np.abs(residual).max(), 1e-300)
        np.testing.assert_allclose(
            residual, packed_workspace.system.residual, rtol=0, atol=1e-12 * scale
        )
        block_scale = max(np.abs(blocks).max(), 1e-300)
        np.testing.assert_allclose(
            blocks, packed_workspace.system.block_values, rtol=0, atol=1e-12 * block_scale
        )

    @pytest.mark.parametrize("with_centers", [True, False])
    def test_blocks_that_cut_connections_give_the_same_system(
        self,
        packed_workspace: SolverWorkspace,
        monkeypatch: pytest.MonkeyPatch,
        with_centers: bool,
    ) -> None:
        split = split_into_blocks(
            workspace=packed_workspace, monkeypatch=monkeypatch, with_centers=with_centers
        )
        assemble_interior(workspace=split, time_step_size=1.5)
        residual = split.system.residual.copy()
        blocks = split.system.block_values.copy()
        run_general_kernel(workspace=split, time_step_size=1.5)
        np.testing.assert_allclose(
            residual,
            split.system.residual,
            rtol=0,
            atol=1e-12 * max(np.abs(residual).max(), 1e-300),
        )
        np.testing.assert_allclose(
            blocks,
            split.system.block_values,
            rtol=0,
            atol=1e-12 * max(np.abs(blocks).max(), 1e-300),
        )

    def test_the_result_does_not_depend_on_the_number_of_threads(
        self, packed_workspace: SolverWorkspace
    ) -> None:
        threads = numba.get_num_threads()
        results = []
        try:
            for count in (1, min(4, threads)):
                numba.set_num_threads(count)
                assemble_interior(workspace=packed_workspace, time_step_size=1.5)
                results.append((
                    packed_workspace.system.residual.copy(),
                    packed_workspace.system.block_values.copy(),
                ))
        finally:
            numba.set_num_threads(threads)
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])


class TestPackedRowsKernelWithThresholds:
    """The two kernels agree on connections that hold a threshold pressure."""

    def test_the_packed_kernel_matches_the_general_one(
        self, packed_workspace: SolverWorkspace
    ) -> None:
        assemble_interior(workspace=packed_workspace, time_step_size=1.5)
        connections = packed_workspace.topology.connections
        properties = packed_workspace.properties
        owners, neighbours = connections.rows[:, 0], connections.rows[:, 1]
        potential = np.abs(
            properties.phase_pressures[owners, 0]
            - properties.phase_pressures[neighbours, 0]
            - 0.5
            * (properties.densities[owners, 0] + properties.densities[neighbours, 0])
            * connections.depth_difference
        )
        # A third of the connections hold their oil, a third let it through reduced
        thresholds = np.zeros_like(potential)
        thresholds[0::3] = 2.0 * potential[0::3] + 1.0
        thresholds[1::3] = 0.5 * potential[1::3]
        connections.threshold_pressure[:] = thresholds

        assemble_interior(workspace=packed_workspace, time_step_size=1.5)
        residual = packed_workspace.system.residual.copy()
        blocks = packed_workspace.system.block_values.copy()
        run_general_kernel(workspace=packed_workspace, time_step_size=1.5)
        np.testing.assert_allclose(
            residual,
            packed_workspace.system.residual,
            rtol=0,
            atol=1e-12 * max(np.abs(residual).max(), 1e-300),
        )
        np.testing.assert_allclose(
            blocks,
            packed_workspace.system.block_values,
            rtol=0,
            atol=1e-12 * max(np.abs(blocks).max(), 1e-300),
        )
