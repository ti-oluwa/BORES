"""Domain objects survive a trip through every store."""

import typing
from pathlib import Path

import numpy as np
import pytest

from bores.blackoil.pvt.tables import PVTTables
from bores.blackoil.state import BlackOilModelState
from bores.schedule.summary import SummaryReport
from bores.serde import open_store
from bores.wells.base import WellType
from bores.wells.hydraulics.vfp import (
    VFPData,
    VFPFlowType,
    VFPGasFractionType,
    VFPTable,
    VFPWaterFractionType,
)
from tests.blackoil.pvt.synthetic_tables import build_gas_table, build_oil_table
from tests.factories import make_reservoir_state, make_summary_report, make_well_states

EXTENSIONS = (".h5", ".zarr", ".json", ".yaml")


def assert_same_dump(*, actual: typing.Any, expected: typing.Any, path: str = "") -> None:
    """Compares two dumped objects, arrays by value and everything else by equality."""
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(np.asarray(actual), expected, err_msg=path)
    elif isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key, item in expected.items():
            assert_same_dump(actual=actual[key], expected=item, path=f"{path}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for position, item in enumerate(expected):
            assert_same_dump(actual=actual[position], expected=item, path=f"{path}/{position}")
    else:
        assert actual == expected, path


def make_vfp_table() -> VFPTable:
    return VFPTable(
        VFPData(
            table_number=1,
            well_type=WellType.PRODUCER,
            datum_depth=2000.0,
            flow_type=VFPFlowType.LIQUID,
            water_fraction_type=VFPWaterFractionType.WATER_CUT,
            gas_fraction_type=VFPGasFractionType.GAS_OIL_RATIO,
            flow_rates=np.array([1.0, 10.0]),
            thps=np.array([10.0, 20.0]),
            water_fractions=np.array([0.0, 0.5]),
            gas_fractions=np.array([0.0, 7.0]),
            bhps=np.arange(16.0).reshape((2, 2, 2, 2, 1)),
        )
    )


@pytest.fixture(params=EXTENSIONS)
def path(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    return tmp_path / f"object{request.param}"


class TestModelStates:
    """A reservoir with its wells and tracked hysteresis comes back unchanged."""

    @pytest.mark.parametrize("hysteresis", [False, True], ids=["plain", "hysteresis"])
    def test_a_state_round_trips(self, path: Path, hysteresis: bool) -> None:
        state = BlackOilModelState(
            reservoir=make_reservoir_state(hysteresis=hysteresis),
            wells=make_well_states(),
            time=30.0,
        )
        store = open_store(path)
        store.dump([state])
        loaded = next(store.load(BlackOilModelState))
        assert_same_dump(actual=loaded.dump(), expected=state.dump())

    def test_several_states_keep_their_order(self, tmp_path: Path) -> None:
        states = [
            BlackOilModelState(reservoir=make_reservoir_state(shift=-10.0 * i), time=30.0 * i)
            for i in range(3)
        ]
        store = open_store(tmp_path / "states.h5")
        store.dump(states)
        assert [state.time for state in store.load(BlackOilModelState)] == [0.0, 30.0, 60.0]


class TestTables:
    """Lookup tables keep their grids and values."""

    def test_pvt_tables_round_trip(self, path: Path) -> None:
        tables = PVTTables(oil=build_oil_table(), gas=build_gas_table())
        tables.to_file(path)
        loaded = PVTTables.from_file(path)
        assert loaded is not None
        assert_same_dump(actual=loaded.dump(), expected=tables.dump())

    def test_a_vfp_table_round_trips(self, path: Path) -> None:
        table = make_vfp_table()
        table.to_file(path)
        loaded = VFPTable.from_file(path)
        assert loaded is not None
        assert_same_dump(actual=loaded.dump(), expected=table.dump())


class TestSummaryReport:
    """A summary report keeps every record, including the missing and the not-a-number."""

    def test_a_report_round_trips(self, path: Path) -> None:
        report = make_summary_report()
        report.record(key="NAN", time=1.0, value=float("nan"))
        report.to_file(path)
        loaded = SummaryReport.from_file(path)
        assert loaded is not None
        assert loaded == report
        assert [(r.time_step, r.date) for r in loaded] == [(r.time_step, r.date) for r in report]
