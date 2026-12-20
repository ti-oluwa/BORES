"""Water displacing oil in a 1D column, against the Buckley-Leverett (Welge) solution."""

import numpy as np
import pytest

from bores.simulation.observers import HistoryObserver
from tests.solvers.factories import make_tiny_case

make_fresh_case = make_tiny_case.__wrapped__

CONNATE_WATER = 0.1
MOBILITY_RATIO = 0.5 / 2.0
"""Water mobility over oil mobility at full saturation: viscosities 0.5 and 2.0 cP."""


def fractional_flow(*, mobile_saturation: np.ndarray) -> np.ndarray:
    """Water's share of the flow at a mobile water saturation, for the quadratic curves."""
    water = mobile_saturation**2 / 0.5
    oil = (1.0 - mobile_saturation) ** 2 / 2.0
    return water / (water + oil)


def welge_recovery(*, injected_pore_volumes: float) -> tuple[float, float]:
    """
    The oil produced and the water cut at the producer after injecting some pore volumes, from
    the Welge construction on the mobile saturation.

    :param injected_pore_volumes: Pore volumes injected, past breakthrough.
    :returns: Oil produced in pore volumes, and the water cut at the outlet.
    """
    mobile = np.linspace(0.0, 1.0, 200001)
    flow = fractional_flow(mobile_saturation=mobile)
    slope = np.gradient(flow, mobile)
    front = np.argmax(flow[1:] / mobile[1:]) + 1
    behind = np.flatnonzero((mobile >= mobile[front]) & (slope <= 1.0 / injected_pore_volumes))[0]
    outlet = mobile[behind]
    cut = flow[behind]
    average = outlet + (1.0 - cut) * injected_pore_volumes
    return (1.0 - CONNATE_WATER) * average, cut


pytestmark = pytest.mark.integration


class TestBuckleyLeverett:
    """A column of connate-water oil, flooded at a constant rate, behaves as Welge says."""

    @pytest.fixture(scope="class")
    def run(self):
        case, _, _ = make_fresh_case(name="buckley_leverett")
        history = HistoryObserver()
        states = [update.state for update in case.run(yield_states=True, observers=[history])]
        return states, history.wells_table()

    def test_the_oil_recovered_matches_the_welge_recovery(self, run) -> None:
        _, wells = run
        producer, injector = (wells[wells["name"] == name].iloc[-1] for name in ("PROD", "INJ"))
        # The column holds 1780 reservoir barrels of pore space and 1780 are injected
        injected_pore_volumes = injector["cumulative_water"] / 1780.0
        expected, _ = welge_recovery(injected_pore_volumes=injected_pore_volumes)
        assert producer["cumulative_oil"] / 1780.0 == pytest.approx(expected, rel=0.02)

    def test_what_is_injected_is_produced(self, run) -> None:
        # Nothing is compressible enough to store the difference
        _, wells = run
        producer, injector = (wells[wells["name"] == name].iloc[-1] for name in ("PROD", "INJ"))
        produced = producer["cumulative_oil"] + producer["cumulative_water"]
        assert produced == pytest.approx(injector["cumulative_water"], rel=2e-3)

    def test_water_arrives_before_the_sharp_front_would_and_after_a_fifth_of_it(self, run) -> None:
        # First-order upwinding smears the front, so water arrives early, but not immediately
        _, wells = run
        producer = wells[wells["name"] == "PROD"]
        arrival = producer[producer["water_rate"] > 0.01 * producer["oil_rate"].max()][
            "time"
        ].min()
        sharp_front = 0.618 * 200.0
        assert 0.2 * sharp_front < arrival < sharp_front

    def test_the_water_saturation_falls_from_the_injector_to_the_producer(self, run) -> None:
        states, _ = run
        saturation = np.asarray(states[-1].reservoir.water_saturation).ravel()
        assert np.all(np.diff(saturation) <= 1e-6)
        assert saturation[0] > 0.9 and saturation[-1] > CONNATE_WATER
