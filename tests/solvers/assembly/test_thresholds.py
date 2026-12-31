"""Tests of the threshold pressures between equilibration regions on the solver's connections."""

import numpy as np
import pytest

from bores.reservoir.equilibrium.threshold_pressures import RegionThresholdPressures, get_pair_keys
from bores.solvers.assembly.assembly import assemble_interior, begin_step
from bores.solvers.assembly.thresholds import build_threshold_pressures
from bores.solvers.assembly.topology import ActiveCells, Connections
from bores.solvers.workspace import SolverWorkspace
from bores.types import UnitSystem
from tests.solvers.factories import make_fresh_case, make_tiny_case

ACTIVE = ActiveCells(
    row_to_cell=np.array([0, 1, 2, 3], dtype=np.int32),
    cell_to_row=np.array([0, 1, 2, 3], dtype=np.int32),
)
CHAIN = Connections(
    rows=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
    transmissibility=np.ones(3),
    depth_difference=np.zeros(3),
    kind=np.zeros(3, dtype=np.int8),
    source=np.arange(3, dtype=np.int32),
    threshold_pressure=np.zeros(3),
)
REGIONS = np.array([1, 1, 2, 3], dtype=np.int32)


def make_table(
    *, pairs: list[tuple[int, int]], pressures: list[float]
) -> RegionThresholdPressures:
    keys = get_pair_keys(
        first=np.array([pair[0] for pair in pairs]), second=np.array([pair[1] for pair in pairs])
    )
    order = np.argsort(keys)
    return RegionThresholdPressures(
        pair_keys=keys[order],
        pressures=np.array(pressures)[order],
        unit_system=UnitSystem.FIELD,
    )


class TestBuildThresholdPressures:
    def build(self, table: RegionThresholdPressures | None) -> np.ndarray:
        return build_threshold_pressures(
            connections=CHAIN,
            active=ACTIVE,
            equilibrium_region=REGIONS,
            table=table,
            unit_system=UnitSystem.FIELD,
        )

    def test_only_connections_between_the_regions_of_a_pair_have_its_threshold(self) -> None:
        thresholds = self.build(make_table(pairs=[(2, 1)], pressures=[40.0]))
        np.testing.assert_array_equal(thresholds, [0.0, 40.0, 0.0])

    def test_each_pair_has_its_own_threshold(self) -> None:
        thresholds = self.build(make_table(pairs=[(1, 2), (3, 2)], pressures=[40.0, 5.0]))
        np.testing.assert_array_equal(thresholds, [0.0, 40.0, 5.0])

    def test_a_defaulted_pair_is_not_a_number(self) -> None:
        thresholds = self.build(make_table(pairs=[(1, 2)], pressures=[np.nan]))
        assert np.isnan(thresholds[1])
        assert not np.isnan(thresholds[[0, 2]]).any()

    def test_there_are_no_thresholds_without_a_table_or_regions(self) -> None:
        assert not self.build(None).any()
        assert not build_threshold_pressures(
            connections=CHAIN,
            active=ACTIVE,
            equilibrium_region=None,
            table=make_table(pairs=[(1, 2)], pressures=[40.0]),
            unit_system=UnitSystem.FIELD,
        ).any()

    def test_the_thresholds_are_taken_in_the_unit_system_of_the_model(self) -> None:
        table = make_table(pairs=[(1, 2)], pressures=[1.0])
        metric = RegionThresholdPressures(
            pair_keys=table.pair_keys, pressures=table.pressures, unit_system=UnitSystem.METRIC
        )
        thresholds = build_threshold_pressures(
            connections=CHAIN,
            active=ACTIVE,
            equilibrium_region=REGIONS,
            table=metric,
            unit_system=UnitSystem.FIELD,
        )
        assert thresholds[1] == pytest.approx(14.5037738, rel=1e-6)


def get_boundary_connections(workspace: SolverWorkspace, regions: np.ndarray) -> np.ndarray:
    """The connections whose two cells are in different regions."""
    rows = workspace.topology.connections.rows
    cells = workspace.topology.active.row_to_cell
    return regions[cells[rows[:, 0]]] != regions[cells[rows[:, 1]]]


def assemble(workspace: SolverWorkspace) -> tuple[np.ndarray, np.ndarray]:
    begin_step(workspace=workspace)
    assemble_interior(workspace=workspace, time_step_size=1.5)
    return workspace.system.residual.copy(), workspace.system.block_values.copy()


class TestThresholdsInTheSolver:
    def test_the_given_threshold_is_on_the_connections_between_the_two_regions_only(self) -> None:
        _, _, workspace = make_tiny_case(name="threshold_given")
        regions = np.repeat([1, 2, 2], 100)
        boundary = get_boundary_connections(workspace, regions)
        thresholds = workspace.topology.connections.threshold_pressure
        assert boundary.sum() == 100
        np.testing.assert_array_equal(thresholds[boundary], 100.0)
        assert not thresholds[~boundary].any()

    def test_a_defaulted_threshold_is_the_largest_potential_difference_the_initial_state_has(
        self,
    ) -> None:
        _, _, workspace = make_tiny_case(name="threshold_default")
        regions = np.repeat([1, 2, 2], 100)
        boundary = get_boundary_connections(workspace, regions)
        connections = workspace.topology.connections
        thresholds = connections.threshold_pressure
        properties = workspace.properties
        owners, neighbours = connections.rows[boundary, 0], connections.rows[boundary, 1]
        largest = 0.0
        for phase in range(3):
            potential = (
                properties.phase_pressures[owners, phase]
                - properties.phase_pressures[neighbours, phase]
                - 0.5
                * (properties.densities[owners, phase] + properties.densities[neighbours, phase])
                * connections.depth_difference[boundary]
            )
            largest = max(largest, float(np.abs(potential).max()))
        assert largest > 0.0
        np.testing.assert_allclose(thresholds[boundary], largest, rtol=1e-12)
        assert not np.isnan(thresholds).any()

    @pytest.mark.parametrize("name", ["threshold_given", "threshold_default"])
    def test_nothing_crosses_between_the_regions_when_the_threshold_is_not_exceeded(
        self, name: str
    ) -> None:
        """
        A threshold above every potential difference gives the system of the same connections
        closed, to the last bit.
        """
        _, _, workspace = make_fresh_case(name=name)
        regions = np.repeat([1, 2, 2], 100)
        boundary = get_boundary_connections(workspace, regions)
        connections = workspace.topology.connections

        connections.threshold_pressure[boundary] = 1.0e9
        held_residual, held_blocks = assemble(workspace)
        connections.threshold_pressure[boundary] = 0.0
        saved = connections.transmissibility[boundary].copy()
        connections.transmissibility[boundary] = 0.0
        closed_residual, closed_blocks = assemble(workspace)
        connections.transmissibility[boundary] = saved

        np.testing.assert_array_equal(held_residual, closed_residual)
        np.testing.assert_array_equal(held_blocks, closed_blocks)

    def test_the_default_leaves_no_flow_between_the_regions_at_the_start(self) -> None:
        _, _, workspace = make_fresh_case(name="threshold_default")
        regions = np.repeat([1, 2, 2], 100)
        boundary = get_boundary_connections(workspace, regions)
        connections = workspace.topology.connections
        held_residual, _ = assemble(workspace)
        saved = connections.transmissibility[boundary].copy()
        connections.threshold_pressure[boundary] = 0.0
        connections.transmissibility[boundary] = 0.0
        closed_residual, _ = assemble(workspace)
        connections.transmissibility[boundary] = saved
        # The potential in the kernel and in the default differ in the last digit at most
        np.testing.assert_allclose(
            held_residual, closed_residual, rtol=0, atol=1e-9 * np.abs(held_residual).max()
        )
