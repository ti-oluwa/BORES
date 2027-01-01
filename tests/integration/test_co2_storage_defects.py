"""CO2 storage decks, and the defects met while checking them against `flow`."""

import pytest

import bores
from bores.deck import DeckFile

CO2_OIL_SLOT_DECK = """
RUNSPEC
TITLE
 CO2 OIL SLOT
DIMENS
 5 1 5 /
OIL
GAS
CO2STORE
DISGAS
METRIC
START
 1 'JAN' 2025 /
GRID
DX
 25*5 /
DY
 25*100 /
DZ
 25*5 /
TOPS
 5*0 /
PORO
 25*0.3 /
PERMX
 25*2000 /
PERMY
 25*2000 /
PERMZ
 25*2000 /
PROPS
ROCK
 1 1e-6 /
SGOF
 0 0 1 0
 1 1 0 0 /
SALINITY
 0.7 /
SOLUTION
EQUIL
 0 200 1000 0 {goc} 0 {rsvd} {rvvd} 0 /
RTEMPVD
 0 50
 100 50 /
RSVD
 0 0
 100 0 /
SUMMARY
FOIP
SCHEDULE
TSTEP
 1 /
END
"""

PRESSURE_DROP_DECK = """
RUNSPEC
TITLE
 PRESSURE DROP
DIMENS
 3 1 1 /
OIL
WATER
FIELD
START
 1 'JAN' 2025 /
WELLDIMS
 1 1 1 1 /
GRID
DX
 3*50 /
DY
 3*50 /
DZ
 3*10 /
TOPS
 3*5000 /
PORO
 3*0.2 /
PERMX
 3*5000 /
PERMY
 3*5000 /
PERMZ
 3*500 /
PROPS
ROCK
 5000 4e-6 /
SWOF
 0.2 0 1 0
 1 1 0 0 /
PVTW
 5000 1.0 3e-6 0.5 0 /
PVCDO
 5000 1.1 1e-5 1.0 0 /
DENSITY
 50 62 0.06 /
SOLUTION
EQUIL
 5000 5000 6000 0 /
RTEMP
 180 /
SCHEDULE
WELSPECS
 'P' 'G' 1 1 1* OIL /
/
COMPDAT
 'P' 1 1 1 1 'OPEN' 2* 0.5 /
/
WCONPROD
 'P' 'OPEN' 'BHP' 5* 1000 /
/
TSTEP
 10 /
END
"""


def load(tmp_path, text: str) -> "bores.SimulationCase":
    path = tmp_path / "CASE.DATA"
    path.write_text(text)
    return bores.load_case(DeckFile(path), title=None)


class TestCO2StorageWithBrineInTheOilSlot:
    def test_a_contact_at_depth_zero_loads(self, tmp_path) -> None:
        load(tmp_path, CO2_OIL_SLOT_DECK.format(goc=0, rsvd=0, rvvd=0))

    @pytest.mark.xfail(
        strict=True,
        reason="EQUIL item 8 asks for an RVVD table in a deck with no vaporized oil",
    )
    def test_the_rv_switch_of_equil_is_ignored_without_vaporized_oil(self, tmp_path) -> None:
        load(tmp_path, CO2_OIL_SLOT_DECK.format(goc=0.001, rsvd=0, rvvd=1))

    @pytest.mark.xfail(
        strict=True,
        reason="Brine of the oil slot is reported as water, so FOIP is zero (flow reports it)",
    )
    def test_brine_in_the_oil_slot_is_reported_as_oil_in_place(self, tmp_path) -> None:
        case = load(tmp_path, CO2_OIL_SLOT_DECK.format(goc=0.001, rsvd=0, rvvd=0))
        for _ in case.run(display="none"):
            pass

        _, oil_in_place = case.summary.series("FOIP")
        assert oil_in_place[-1] > 0.0


class TestArrayKeywordInABox:
    @pytest.mark.xfail(
        strict=True, reason="BOX applies to operators only, not to arrays given inside it"
    )
    def test_an_array_given_for_a_box_fills_the_box(self, tmp_path) -> None:
        path = tmp_path / "BOX.DATA"
        path.write_text(
            "RUNSPEC\nDIMENS\n 5 1 2 /\nMETRIC\nGRID\n"
            "BOX\n 1 1 1 1 1 2 /\nMULTPV\n 2*100 /\nENDBOX\n"
        )

        values = DeckFile(path).get("MULTPV")

        assert list(values) == [100.0, 1.0, 1.0, 1.0, 1.0] * 2


class TestLargeEarlyPressureChange:
    @pytest.mark.xfail(
        strict=True,
        reason="The default pressure change limit of a step ends the run when no step is small "
        "enough to meet it",
    )
    def test_a_run_with_a_fast_large_drawdown_completes(self, tmp_path) -> None:
        case = load(tmp_path, PRESSURE_DROP_DECK)

        for _ in case.run(display="none"):
            pass
