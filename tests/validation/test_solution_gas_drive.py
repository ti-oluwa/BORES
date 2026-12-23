"""A depleted undersaturated oil reservoir goes through its bubble point and gasses out."""

import pytest

from bores.simulation.monitoring.history import HistoryObserver
from tests.solvers.factories import make_tiny_case

pytestmark = pytest.mark.integration

INITIAL_SOLUTION_GOR = 1270.0
"""SPE1's initial dissolved gas-oil ratio, scf/stb."""


class TestSolutionGasDrive:
    @pytest.fixture(scope="class")
    def run(self):
        case, _, _ = make_tiny_case.__wrapped__(name="three_phase_depletion")
        history = HistoryObserver()
        summary = list(case.run(observers=[history]))[-1]
        wells = history.wells_table()
        producer = wells[wells["name"] == "PROD"].copy()
        producer["gor"] = producer["gas_rate"] / producer["oil_rate"].where(
            producer["oil_rate"] > 0.0
        )
        return producer, summary

    def test_while_undersaturated_the_well_produces_the_dissolved_gas_only(self, run) -> None:
        producer, _ = run
        assert producer["gor"].iloc[0] == pytest.approx(INITIAL_SOLUTION_GOR, rel=0.01)

    def test_after_the_bubble_point_the_gas_oil_ratio_climbs_far_above_the_dissolved_one(
        self, run
    ) -> None:
        producer, _ = run
        assert producer["gor"].iloc[-1] > 1.5 * INITIAL_SOLUTION_GOR

    def test_the_bottom_hole_pressure_falls_until_the_well_hits_its_floor(self, run) -> None:
        producer, _ = run
        pressure = producer["bottom_hole_pressure"]
        assert (pressure.diff().dropna() <= 1e-6).all()
        assert pressure.iloc[-1] == pytest.approx(1000.0, rel=1e-3)

    def test_the_run_closes_its_mass_balance(self, run) -> None:
        _, summary = run
        assert summary.maximum_mass_balance_error < 1e-5
