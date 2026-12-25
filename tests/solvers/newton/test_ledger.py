"""The material balance ledger of a run."""

import pytest

from bores.reservoir.boundary import ConstantPressureBoundary
from bores.solvers.newton.ledger import MaterialBalanceLedger
from tests.solvers.factories import make_bounded_case, make_fresh_case

pytestmark = pytest.mark.integration


def run_ledger(case) -> MaterialBalanceLedger:
    ledger = list(case.run())[-1].ledger
    assert ledger is not None
    return ledger


class TestLedgerClosure:
    @pytest.mark.parametrize(
        "name", ["three_phase", "buckley_leverett", "wet_gas", "three_phase_depletion"]
    )
    def test_what_goes_in_less_what_comes_out_is_what_is_left(self, name: str) -> None:
        ledger = run_ledger(make_fresh_case(name=name)[0])
        assert max(abs(error) for error in ledger.relative_error) < 1e-5

    def test_a_flood_injects_and_produces_what_the_wells_report(self) -> None:
        case, _, _ = make_fresh_case(name="buckley_leverett")
        ledger = run_ledger(case)
        position = ledger.components.index("water")
        # 8.9 stb a day for 200 days
        assert ledger.injected[position] == pytest.approx(8.9 * 200.0, rel=1e-3)
        assert ledger.injected[ledger.components.index("oil")] == 0.0
        assert ledger.produced[ledger.components.index("oil")] > 0.0

    def test_a_depleted_reservoir_has_less_oil_and_gas_than_it_began_with(self) -> None:
        ledger = run_ledger(make_fresh_case(name="three_phase_depletion")[0])
        for name in ("oil", "gas"):
            position = ledger.components.index(name)
            assert ledger.final[position] < ledger.initial[position]
            assert ledger.injected[position] == 0.0


class TestBoundaryInflow:
    def test_a_boundary_that_feeds_the_grid_is_counted_and_the_balance_still_closes(self) -> None:
        case, _ = make_bounded_case(
            name="dead_oil_water", sides={"west": ConstantPressureBoundary(pressure=4600.0)}
        )
        ledger = run_ledger(case)
        assert any(volume > 0.0 for volume in ledger.boundary_inflow)
        assert max(abs(error) for error in ledger.relative_error) < 1e-4


class TestCarriedResidual:
    """The ledger's error is the Newton closure adding up, which the carried residual accounts for."""

    @pytest.mark.parametrize("name", ["three_phase", "wet_gas", "three_phase_depletion"])
    def test_the_error_after_the_carried_residual_is_rounding_error(self, name: str) -> None:
        ledger = run_ledger(make_fresh_case(name=name)[0])
        raw = max(abs(error) for error in ledger.relative_error)
        carried = max(abs(error) for error in ledger.relative_error_after_residual)
        assert carried < 1e-9
        assert carried < raw
