"""A non-neighbour connection carries flow the structured faces do not."""

import pytest

from bores.simulation.monitoring.history import HistoryObserver
from tests.solvers.factories import make_case_with_nnc, make_tiny_case

pytestmark = pytest.mark.integration

CELLS = 50


def producer_history(*, nnc: bool):
    if nnc:
        case = make_case_with_nnc(
            name="buckley_leverett", cells=(0, CELLS - 1), transmissibility=5.0
        )
    else:
        case, _, _ = make_tiny_case.__wrapped__(name="buckley_leverett")
    history = HistoryObserver()
    summary = list(case.run(observers=[history]))[-1]
    wells = history.wells_table()
    return wells[wells["name"] == "PROD"], summary


class TestShortCircuitingNnc:
    def test_water_reaches_the_producer_at_once_and_less_oil_comes_out(self) -> None:
        with_nnc, _ = producer_history(nnc=True)
        without, _ = producer_history(nnc=False)
        first_water = with_nnc[with_nnc["water_rate"] > 0.01 * with_nnc["oil_rate"].max()]["time"]
        assert first_water.min() <= 2.0
        assert with_nnc["cumulative_oil"].iloc[-1] < 0.2 * without["cumulative_oil"].iloc[-1]

    def test_the_run_still_closes_its_mass_balance(self) -> None:
        _, summary = producer_history(nnc=True)
        assert summary.maximum_mass_balance_error < 1e-5
