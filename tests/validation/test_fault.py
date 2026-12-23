"""A fault in a corner-point grid joins the cells across it by the area they share."""

import pytest

from bores.simulation.monitoring.history import HistoryObserver
from tests.solvers.factories import make_tiny_case

pytestmark = pytest.mark.integration

NX, NY, NZ = 6, 3, 2


def cell(i: int, j: int, k: int) -> int:
    return i + NX * (j + NY * k)


@pytest.fixture(scope="module")
def faulted():
    case, _, workspace = make_tiny_case.__wrapped__(name="faulted")
    return case, workspace


def transmissibility_between(workspace, a: int, b: int) -> float | None:
    connections = workspace.topology.connections
    cells = workspace.topology.active.row_to_cell
    for rows, value in zip(connections.rows, connections.transmissibility, strict=True):
        if {int(cells[rows[0]]), int(cells[rows[1]])} == {a, b}:
            return float(value)
    return None


class TestFaultConnections:
    """The fault throws the right half of the grid down by half a layer."""

    def test_cells_facing_each_other_by_half_a_face_have_half_the_transmissibility(
        self, faulted
    ) -> None:
        _, workspace = faulted
        across_the_fault = transmissibility_between(workspace, cell(2, 0, 0), cell(3, 0, 0))
        beside = transmissibility_between(workspace, cell(1, 0, 0), cell(2, 0, 0))
        assert across_the_fault == pytest.approx(0.5 * beside, rel=0.02)

    def test_cells_that_no_longer_face_each_other_are_not_joined(self, faulted) -> None:
        _, workspace = faulted
        # The right side sits half a layer lower, so the top cell on the left stops short of the
        # bottom one on the right
        assert transmissibility_between(workspace, cell(2, 0, 0), cell(3, 0, 1)) is None

    def test_a_cell_is_joined_to_both_cells_it_overlaps(self, faulted) -> None:
        _, workspace = faulted
        assert transmissibility_between(workspace, cell(2, 0, 1), cell(3, 0, 0)) is not None
        assert transmissibility_between(workspace, cell(2, 0, 1), cell(3, 0, 1)) is not None


class TestFaultedFlood:
    def test_the_flood_crosses_the_fault_and_closes_its_mass_balance(self, faulted) -> None:
        case, _ = faulted
        history = HistoryObserver()
        summary = list(case.run(observers=[history]))[-1]
        wells = history.wells_table()
        producer = wells[wells["name"] == "PROD"]
        assert producer["water_rate"].iloc[-1] > 0.0
        assert summary.maximum_mass_balance_error < 1e-5
