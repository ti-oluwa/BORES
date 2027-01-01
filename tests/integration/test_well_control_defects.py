"""Well and group controls, each on a small live-oil deck."""

import warnings
from pathlib import Path

import attrs
import pytest

from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.simulation.monitoring.history import HistoryObserver
from bores.types import UnitSystem
from bores.wells.base import CompletionStatus
from bores.wells.controls import RateQuantity
from bores.wells.deck import load_injector_control_from_record, load_producer_control_from_record
from bores.wells.schedule import UpdateWellStatuses

CUBIC_FEET_PER_BARREL = 5.614583

RUNSPEC = """RUNSPEC
TITLE
 Well control defects
DIMENS
 5 5 3 /
EQLDIMS
/
TABDIMS
/
OIL
GAS
WATER
DISGAS
FIELD
START
 1 'JAN' 2015 /
WELLDIMS
 10 10 5 10 /
GRID
DX
 75*500 /
DY
 75*500 /
DZ
 25*20 25*30 25*50 /
TOPS
 25*8325 /
PORO
 75*0.3 /
PERMX
 25*500 25*50 25*200 /
PERMY
 25*500 25*50 25*200 /
PERMZ
 25*500 25*50 25*200 /
PROPS
PVTW
     4017.55 1.038 3.22E-6 0.318 0.0 /
ROCK
 14.7 3E-6 /
SWOF
 0.12 0 1 0
 0.25 0.02 0.75 0
 0.4 0.09 0.4 0
 0.55 0.2 0.18 0
 0.7 0.38 0.05 0
 0.88 0.68 0 0
 1.0 1.0 0 0 /
SGOF
0 0 1 0
0.001 0 1 0
0.02 0 0.997 0
0.05 0.005 0.980 0
0.12 0.025 0.700 0
0.2 0.075 0.350 0
0.25 0.125 0.200 0
0.3 0.190 0.090 0
0.4 0.410 0.021 0
0.45 0.60 0.010 0
0.5 0.72 0.001 0
0.6 0.87 0.0001 0
0.7 0.94 0.000 0
0.85 0.98 0.000 0
0.88 0.984 0.000 0 /
DENSITY
       53.66 64.49 0.0533 /
PVDG
14.700 166.666 0.008000
264.70 12.0930 0.009600
514.70 6.27400 0.011200
1014.7 3.19700 0.014000
2014.7 1.61400 0.018900
2514.7 1.29400 0.020800
3014.7 1.08000 0.022800
4014.7 0.81100 0.026800
5014.7 0.64900 0.030900
9014.7 0.38600 0.047000 /
PVTO
0.0010 14.7 1.0620 1.0400 /
0.0905 264.7 1.1500 0.9750 /
0.1800 514.7 1.2070 0.9100 /
0.3710 1014.7 1.2950 0.8300 /
0.6360 2014.7 1.4350 0.6950 /
0.7750 2514.7 1.5000 0.6410 /
0.9300 3014.7 1.5650 0.5940 /
1.2700 4014.7 1.6950 0.5100
 9014.7 1.5790 0.7400 /
1.6180 5014.7 1.8270 0.4490
 9014.7 1.7370 0.6310 /
/
"""

PRODUCER_AND_INJECTOR = """WELSPECS
 'P' 'G1' 5 5 8335 'OIL' /
 'I' 'G1' 1 1 8335 'WATER' /
/
COMPDAT
 'P' 5 5 1 3 'OPEN' 1* 1* 0.5 /
 'I' 1 1 1 3 'OPEN' 1* 1* 0.5 /
/
"""

PRODUCER = """WELSPECS
 'P' 'G1' 5 5 8335 'OIL' /
/
COMPDAT
 'P' 5 5 1 3 'OPEN' 1* 1* 0.5 /
/
"""

PRODUCTION = "WCONPROD\n 'P' 'OPEN' 'ORAT' 3000 4* 1000 /\n/\n"
INJECTION = "WCONINJE\n 'I' 'WATER' 'OPEN' 'RATE' 5000 1* 9000 /\n/\n"
STEPS = "TSTEP\n 6*5 /\n"


def load(
    tmp_path: Path, schedule: str, *, water_contact: int = 8450, oil_presence: float | None = None
) -> SimulationCase:
    """
    Loads the deck with a schedule.

    :param tmp_path: Directory for the deck.
    :param schedule: The text of the `SCHEDULE` section.
    :param water_contact: Depth of the water-oil contact. 8450 leaves no water-filled cell.
    :param oil_presence: An oil presence saturation to use in place of the default, to keep the
        water-filled cells' stagnation out of a test of something else.
    :returns: The case.
    """
    solution = (
        f"SOLUTION\nEQUIL\n 8400 4800 {water_contact} 0 8300 0 1 0 0 /\n"
        "RSVD\n 8300 1.27\n 8450 1.27 /\n"
    )
    summary = "SUMMARY\nFOPR\nWOPR\n/\n"
    path = tmp_path / "case.DATA"
    path.write_text(f"{RUNSPEC}{solution}{summary}SCHEDULE\n{schedule}END\n", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)
    if oil_presence is not None:
        object.__setattr__(
            case.runspec,
            "phase_options",
            attrs.evolve(case.runspec.phase_options, oil_presence_saturation=oil_presence),
        )
    return case


def run(case: SimulationCase) -> HistoryObserver:
    history = HistoryObserver()
    list(case.run(observers=[history], display="none"))
    return history


class TestWaterFilledCells:
    def test_a_producer_over_a_water_layer_runs_to_the_end(self, tmp_path: Path) -> None:
        production = "WCONPROD\n 'P' 'OPEN' 'BHP' 5* 3000 /\n/\n"
        schedule = PRODUCER + production + STEPS * 3
        case = load(tmp_path, schedule, water_contact=8370)
        assert run(case).steps[-1].time == pytest.approx(90.0)


class TestReservoirVolumeControl:
    def test_a_producer_target_is_in_the_unit_of_the_model(self) -> None:
        control = load_producer_control_from_record(
            {"well": "P", "control_mode": "RESV", "reservoir_volume_rate": 6000.0},
            unit_system=UnitSystem.FIELD,
        )
        assert control.target_rate == pytest.approx(6000.0 * CUBIC_FEET_PER_BARREL, rel=1e-5)

    def test_an_injector_target_is_the_reservoir_rate_of_the_record(self) -> None:
        control = load_injector_control_from_record(
            {
                "well": "I",
                "injector_type": "WATER",
                "control_mode": "RESV",
                "rate": 0.0,
                "reservoir_volume_rate": 8000.0,
            },
            unit_system=UnitSystem.FIELD,
        )
        assert control.target_rate == pytest.approx(8000.0 * CUBIC_FEET_PER_BARREL, rel=1e-5)


class TestScheduleControls:
    def test_welopen_stop_stops_the_well(self, tmp_path: Path) -> None:
        schedule = (
            PRODUCER_AND_INJECTOR + PRODUCTION + STEPS + "WELOPEN\n 'P' 'STOP' /\n/\n" + STEPS
        )
        case = load(tmp_path, schedule)
        statuses = [
            item.action.status
            for item in case.schedule
            if isinstance(getattr(item, "action", None), UpdateWellStatuses)
        ]
        assert statuses == [CompletionStatus.STOP]

    @pytest.mark.parametrize(
        ("record", "reopens"), [("'P' 'SHUT'", True), ("'P' 'SHUT' 0 0 0", False)]
    )
    def test_a_connection_item_of_zero_shuts_connections_which_opening_the_well_leaves(
        self, tmp_path: Path, record: str, reopens: bool
    ) -> None:
        schedule = (
            PRODUCER_AND_INJECTOR
            + PRODUCTION
            + STEPS
            + f"WELOPEN\n {record} /\n/\n"
            + STEPS
            + PRODUCTION
            + STEPS
        )
        last = run(load(tmp_path, schedule)).steps[-1]
        rates = {well.name: well.oil_rate for well in last.wells}
        assert (rates["P"] != 0.0) is reopens

    def test_weltarg_sets_a_water_injection_rate(self, tmp_path: Path) -> None:
        schedule = (
            PRODUCER_AND_INJECTOR
            + PRODUCTION
            + INJECTION
            + STEPS
            + "WELTARG\n 'I' 'WRAT' 2000 /\n/\n"
            + STEPS
        )
        assert run(load(tmp_path, schedule)).steps[-1].time == pytest.approx(60.0)


class TestInjectorRates:
    def test_a_reservoir_rate_is_not_exceeded_by_a_surface_rate_control(self) -> None:
        record = {
            "well": "I",
            "injector_type": "WATER",
            "control_mode": "RATE",
            "rate": 8000.0,
            "reservoir_volume_rate": 3000.0,
        }
        control = load_injector_control_from_record(record, unit_system=UnitSystem.FIELD)
        limits = {limit.quantity: limit.max_value for limit in control.limits}
        assert limits == {
            RateQuantity.RESERVOIR: pytest.approx(3000.0 * CUBIC_FEET_PER_BARREL, rel=1e-5)
        }


class TestEconomicLimits:
    def test_a_well_below_its_minimum_oil_rate_is_shut(self, tmp_path: Path) -> None:
        schedule = PRODUCER_AND_INJECTOR + PRODUCTION + "WECON\n 'P' 5000 /\n/\n" + STEPS
        last = run(load(tmp_path, schedule)).steps[-1]
        rates = {well.name: well.oil_rate for well in last.wells}
        assert rates["P"] == 0.0

    def test_a_water_cut_workover_closes_a_connection_and_keeps_the_well(
        self, tmp_path: Path
    ) -> None:
        schedule = (
            PRODUCER_AND_INJECTOR + PRODUCTION + "WECON\n 'P' 1* 1* 0.3 2* 'CON' /\n/\n" + STEPS
        )
        case = load(tmp_path, schedule, water_contact=8370, oil_presence=1e-9)
        last = run(case).steps[-1]
        rates = {well.name: well.oil_rate for well in last.wells}
        assert rates["P"] > 0.0

    def test_a_group_below_its_minimum_rate_with_no_target_has_every_well_shut(
        self, tmp_path: Path
    ) -> None:
        schedule = (
            PRODUCER_AND_INJECTOR + PRODUCTION + INJECTION + "GECON\n 'G1' 5000 /\n/\n" + STEPS
        )
        last = run(load(tmp_path, schedule)).steps[-1]
        rates = {well.name: (well.oil_rate, well.water_rate) for well in last.wells}
        assert rates == {"P": (0.0, 0.0), "I": (0.0, 0.0)}

    def test_a_group_below_its_minimum_oil_rate_has_its_wells_shut(self, tmp_path: Path) -> None:
        group = "GCONPROD\n 'G1' 'NONE' /\n/\nGECON\n 'G1' 5000 /\n/\n"
        schedule = PRODUCER_AND_INJECTOR + PRODUCTION + group + STEPS
        last = run(load(tmp_path, schedule)).steps[-1]
        rates = {well.name: well.oil_rate for well in last.wells}
        assert rates["P"] == 0.0


class TestGroupControls:
    def test_a_group_shares_by_potential_without_guide_rates(self, tmp_path: Path) -> None:
        schedule = (
            "WELSPECS\n 'A' 'G1' 5 5 8335 'OIL' /\n 'B' 'G1' 5 1 8335 'OIL' /\n/\n"
            "COMPDAT\n 'A' 5 5 1 3 'OPEN' 1* 1* 0.5 /\n 'B' 5 1 3 3 'OPEN' 1* 1* 0.5 /\n/\n"
            "WCONPROD\n 'A' 'OPEN' 'GRUP' 8000 4* 1000 /\n 'B' 'OPEN' 'GRUP' 8000 4* 1000 /\n/\n"
            "GCONPROD\n 'G1' 'ORAT' 2000 /\n/\n" + STEPS
        )
        last = run(load(tmp_path, schedule)).steps[-1]
        rates = {well.name: abs(well.oil_rate) for well in last.wells}
        assert sum(rates.values()) == pytest.approx(2000.0, rel=1e-3)
        assert rates["A"] > 1.5 * rates["B"]

    def test_a_group_with_production_and_injection_targets_runs(self, tmp_path: Path) -> None:
        schedule = (
            PRODUCER_AND_INJECTOR
            + "WCONPROD\n 'P' 'OPEN' 'GRUP' 8000 4* 1000 /\n/\n"
            + "WCONINJE\n 'I' 'WATER' 'OPEN' 'GRUP' 20000 1* 9000 /\n/\n"
            + "GCONPROD\n 'FIELD' 'ORAT' 2000 /\n/\n"
            + "GCONINJE\n 'FIELD' 'WATER' 'RATE' 3000 /\n/\n"
            + STEPS
        )
        assert run(load(tmp_path, schedule)).steps[-1].time == pytest.approx(30.0)
