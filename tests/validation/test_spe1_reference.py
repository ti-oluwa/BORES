"""SPE1 against OPM Flow, whose summary is in `data/spe1_opm_flow.csv` next to this file."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bores.simulation.monitoring.history import HistoryObserver
from bores.timestep.targets import TimeTargets
from tests.solvers.factories import make_tiny_case

pytestmark = pytest.mark.integration

DAYS = (1.0, 2.0, 5.0, 10.0)

STEP_TARGETS = tuple(float(day) for day in np.arange(1.0, max(DAYS) + 0.5, 1.0))
"""
The days the run is stopped at, every day, so its steps are those of the reference. A fully
implicit step is a first-order error: at day 5 the gas saturation at the injector is 0.184 with
steps of a day and 0.192 with steps of a twentieth of one, in both simulators, so only runs with
the same steps can be held to half a percent.
"""

REFERENCE_FILE = Path(__file__).parent / "data" / "spe1_opm_flow.csv"
"""The summary vectors OPM Flow wrote for SPE1, by day."""


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return pd.read_csv(REFERENCE_FILE).set_index("TIME")


@pytest.fixture(scope="module")
def run():
    # The deck keeps its `DRSDT 0`, which OPM honours: no gas may dissolve into the oil
    case, _, _ = make_tiny_case.__wrapped__(name="three_phase_drsdt")
    case = case.update(time_targets=TimeTargets(times=STEP_TARGETS))
    history = HistoryObserver()
    updates = list(case.run(yield_states=True, observers=[history]))
    wells = history.wells_table().set_index(["name", "time"])
    return wells, {
        float(round(update.state.time, 6)): update.state.reservoir for update in updates
    }


class TestAgainstOpmFlow:
    @pytest.mark.parametrize("well", ["PROD", "INJ"])
    @pytest.mark.parametrize("day", DAYS)
    def test_the_bottom_hole_pressures_agree_within_two_percent(
        self, run, reference, well: str, day: float
    ) -> None:
        wells, _ = run
        assert wells.loc[(well, day), "bottom_hole_pressure"] == pytest.approx(
            reference.loc[day, f"WBHP:{well}"], rel=0.02
        )

    @pytest.mark.parametrize("day", DAYS)
    def test_the_pressures_of_the_first_and_last_cells_agree_within_one_percent(
        self, run, reference, day: float
    ) -> None:
        _, reservoirs = run
        pressure = np.asarray(reservoirs[day].pressure).ravel()
        assert pressure[0] == pytest.approx(reference.loc[day, "BPR:1"], rel=0.01)
        assert pressure[-1] == pytest.approx(reference.loc[day, "BPR:300"], rel=0.01)

    @pytest.mark.parametrize("day", DAYS)
    def test_the_gas_saturation_at_the_injector_agrees_to_half_a_percent_saturation(
        self, run, reference, day: float
    ) -> None:
        _, reservoirs = run
        gas = np.asarray(reservoirs[day].gas_saturation).ravel()
        assert gas[0] == pytest.approx(reference.loc[day, "BGSAT:1"], abs=0.005)

    @pytest.mark.parametrize("day", DAYS)
    def test_the_producer_holds_its_rate_and_gas_oil_ratio(
        self, run, reference, day: float
    ) -> None:
        wells, _ = run
        producer = wells.loc["PROD", day]
        assert producer["oil_rate"] == pytest.approx(reference.loc[day, "FOPR"], rel=1e-3)
        # OPM reports the ratio in Mscf/stb
        assert producer["gas_rate"] / producer["oil_rate"] == pytest.approx(
            1000.0 * reference.loc[day, "WGOR:PROD"], rel=0.02
        )
