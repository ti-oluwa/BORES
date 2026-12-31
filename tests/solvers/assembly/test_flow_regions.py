"""Tests of the flow between fluid-in-place regions that a run reports."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.reservoir.summary import get_stock_tank_barrels_per_volume
from bores.simulation.case.base import SimulationCase
from bores.solvers.assembly.flow_regions import (
    build_flow_regions,
    get_pair_code,
)
from bores.solvers.assembly.topology import Connections
from bores.types import UnitSystem
from tests.factories import build_buckley_leverett_text

pytestmark = pytest.mark.integration

CELLS = 30
"""Cells of the column, ten in each region."""

INJECTION_RATE = 8.9
"""Barrels of water a day the column's injector puts in."""

REGIONS_TEXT = f"REGIONS\nFIPNUM\n   {CELLS // 3}*1 {CELLS // 3}*2 {CELLS // 3}*3 /\n"
"""The three regions of the column."""


def make_column_case(*, tmp_path: Path, summary: str) -> SimulationCase:
    """
    Builds the Buckley-Leverett column, split into three regions of ten cells, with the summary
    section given.

    :param tmp_path: Where the deck is written.
    :param summary: What follows `SUMMARY` in the deck.
    :returns: The case.
    """
    text = build_buckley_leverett_text(cells=CELLS)
    text = text.replace("SOLUTION\n", REGIONS_TEXT + "SOLUTION\n", 1)
    text = text.replace("SCHEDULE\n", f"SUMMARY\n{summary}SCHEDULE\n", 1)
    path = tmp_path / "COLUMN.DATA"
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(
            DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD),
            temperature=200.0,
            curve_interpolation="smooth",
        )


@pytest.fixture(scope="module")
def column(tmp_path_factory: pytest.TempPathFactory) -> SimulationCase:
    """The column, run to the end, with the water and oil flows between its regions reported."""
    case = make_column_case(
        tmp_path=tmp_path_factory.mktemp("column"),
        summary=(
            "RWFR\n 1 2 /\n 2 3 /\n 2 1 /\n 1 3 /\n/\n"
            "RWFT\n 1 2 /\n 2 3 /\n/\n"
            "ROFR\n 1 2 /\n 2 3 /\n/\n"
            "ROFT\n 2 3 /\n/\n"
            "ROFTG\n 2 3 /\n/\n"
            "RWIP\n 2 /\n/\n"
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        list(case.run())
    return case


class TestFlowAcrossTheBorders:
    """The column is nearly incompressible, so what is put in at one end crosses every border."""

    def test_the_water_reaches_the_first_border_before_it_reaches_the_second(
        self, column: SimulationCase
    ) -> None:
        _, first = column.summary.series("RWFR:1-2")
        _, second = column.summary.series("RWFR:2-3")
        assert np.all(first >= second - 1e-9)
        assert np.all(first <= INJECTION_RATE * (1.0 + 2e-3))
        assert first[-1] > 0.5 * INJECTION_RATE

    @pytest.mark.parametrize("border", ["1-2", "2-3"])
    def test_oil_and_water_together_cross_each_border_at_the_injection_rate(
        self, column: SimulationCase, border: str
    ) -> None:
        _, water = column.summary.series(f"RWFR:{border}")
        _, oil = column.summary.series(f"ROFR:{border}")
        assert (water + oil)[10:] == pytest.approx(INJECTION_RATE, rel=2e-3)
        assert np.all(oil[10:] >= 0.0)

    def test_the_flow_the_other_way_round_is_the_negative(self, column: SimulationCase) -> None:
        _, forward = column.summary.series("RWFR:1-2")
        _, backward = column.summary.series("RWFR:2-1")
        assert backward == pytest.approx(-forward, rel=1e-12)

    def test_two_regions_that_no_connection_joins_have_no_flow_between_them(
        self, column: SimulationCase
    ) -> None:
        _, rates = column.summary.series("RWFR:1-3")
        assert np.all(rates == 0.0)

    def test_a_column_without_gas_has_none_to_carry_oil_in_the_gas_phase(
        self, column: SimulationCase
    ) -> None:
        _, totals = column.summary.series("ROFTG:2-3")
        assert np.all(totals == 0.0)


class TestTotals:
    """A total is the rate added up over the steps."""

    @pytest.mark.parametrize("border", ["1-2", "2-3"])
    def test_the_total_is_the_rate_integrated_over_time(
        self, column: SimulationCase, border: str
    ) -> None:
        times, rates = column.summary.series(f"RWFR:{border}")
        _, totals = column.summary.series(f"RWFT:{border}")
        integral = np.cumsum(rates * np.diff(times, prepend=0.0))
        assert totals[10:] == pytest.approx(integral[10:], rel=2e-3)

    def test_the_total_of_the_oil_is_its_rate_integrated_over_time(
        self, column: SimulationCase
    ) -> None:
        times, rates = column.summary.series("ROFR:2-3")
        _, totals = column.summary.series("ROFT:2-3")
        integral = np.cumsum(rates * np.diff(times, prepend=0.0))
        assert totals[-1] == pytest.approx(integral[-1], rel=2e-3)


class TestMaterialBalance:
    """What crosses into a region less what crosses out of it is what the region gains."""

    def test_the_water_that_goes_into_the_middle_region_less_what_leaves_it_is_what_it_gains(
        self, column: SimulationCase
    ) -> None:
        _, entered = column.summary.series("RWFT:1-2")
        _, left = column.summary.series("RWFT:2-3")
        _, in_place = column.summary.series("RWIP:2")
        barrels = get_stock_tank_barrels_per_volume(UnitSystem.FIELD)
        gained = (in_place - in_place[0]) * barrels
        scale = max(abs(entered[-1]), abs(left[-1]), 1.0)
        assert (entered - left)[1:] == pytest.approx(gained[1:], abs=2e-3 * scale)


class TestWhatTheSolverKeeps:
    """A run keeps flows between regions only if a vector asks for them."""

    def test_a_deck_that_asks_for_none_keeps_none(self, tmp_path: Path) -> None:
        from bores.solvers.workspace import build_solver_workspace

        case = make_column_case(tmp_path=tmp_path, summary="RWIP\n 2 /\n/\n")
        assert build_solver_workspace(case=case).flow_regions is None

    def test_only_the_pairs_asked_for_have_connections(self, tmp_path: Path) -> None:
        from bores.solvers.workspace import build_solver_workspace

        case = make_column_case(tmp_path=tmp_path, summary="RWFR\n 2 1 /\n/\n")
        flows = build_solver_workspace(case=case).flow_regions
        assert flows is not None
        assert flows.pair_codes.tolist() == [get_pair_code(first=1, second=2)]
        assert flows.border_connections.shape == (1,)

    def test_a_region_with_itself_has_no_flow(self, tmp_path: Path) -> None:
        from bores.solvers.workspace import build_solver_workspace

        case = make_column_case(tmp_path=tmp_path, summary="RWFR\n 2 2 /\n/\n")
        assert build_solver_workspace(case=case).flow_regions is None


class TestBorderConnections:
    """The connections between two regions, and which way each runs."""

    def test_a_connection_runs_from_the_lower_region_where_its_owner_is_in_it(self) -> None:
        connections = Connections(
            rows=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
            transmissibility=np.ones(3),
            depth_difference=np.zeros(3),
            kind=np.zeros(3, dtype=np.int8),
            source=np.arange(3, dtype=np.int32),
            threshold_pressure=np.zeros(3),
        )
        flows = build_flow_regions(
            requested=[(2, 1)],
            regions=np.array([1, 1, 2, 1], dtype=np.int32),
            row_to_cell=np.arange(4, dtype=np.int32),
            connections=connections,
            stb_to_volume_factor=5.614583333333333,
        )
        assert flows is not None
        assert flows.border_connections.tolist() == [1, 2]
        assert flows.border_signs.tolist() == [1, -1]
