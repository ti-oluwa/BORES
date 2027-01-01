"""A field whose wells come online at dated keywords, and a run that a well stops."""

import warnings
from pathlib import Path

import attrs
import pytest

from bores.deck import DeckFile
from bores.errors import SimulationCaseError
from bores.simulation.case.base import SimulationCase
from bores.simulation.monitoring.history import HistoryObserver
from tests.factories import SPE1_DECK

OIL_TARGET = 2000.0
"""The oil rate every producer is asked for, in STB/day."""

LOCATIONS = [(10, 10), (1, 10), (10, 1), (5, 5), (5, 10), (10, 5), (3, 7), (7, 3), (8, 8)]
"""The cell column of each producer, with the gas injector at (1, 1)."""

STAGE = "TSTEP\n 20*10 /\n"
"""Two hundred days."""


def opening_day(name: str) -> float:
    """The day a producer opens."""
    return 0.0 if name == "PROD" else 200.0 * ((int(name[1:]) - 1) // 3)


def build_many_wells_text() -> str:
    """
    SPE1 with nine producers through all three layers (so the connections of a well flow different
    mixtures), the first three open from day 0, the next three from day 200 and the last three
    from day 400, each at its own `WCONPROD`.
    """
    text = SPE1_DECK.read_text(encoding="utf-8")
    names = ["PROD", *(f"P{index}" for index in range(2, 10))]
    specs = "\nWELSPECS\n"
    specs += "".join(
        f" '{n}' 'G1' {i} {j} 8400 'OIL' /\n" for n, (i, j) in zip(names, LOCATIONS, strict=True)
    )
    specs += " 'INJ' 'G1' 1 1 8335 'GAS' /\n/\nCOMPDAT\n"
    specs += "".join(
        f" '{n}' {i} {j} 1 3 'OPEN' 1* 1* 0.5 /\n"
        for n, (i, j) in zip(names, LOCATIONS, strict=True)
    )
    specs += " 'INJ' 1 1 1 1 'OPEN' 1* 1* 0.5 /\n/\n"

    def open_wells(opened: list[str]) -> str:
        records = "".join(f" '{n}' 'OPEN' 'ORAT' {OIL_TARGET} 4* 1000 /\n" for n in opened)
        return f"\nWCONPROD\n{records}/\n"

    before_wells = text[: text.index("\nWELSPECS")]
    injector = text[text.index("\nWCONINJE") : text.index("\nTSTEP")]
    return (
        before_wells
        + specs
        + open_wells(names[:3])
        + injector
        + STAGE
        + open_wells(names[3:6])
        + STAGE
        + open_wells(names[6:])
        + STAGE
        + "\nEND\n"
    )


@pytest.fixture
def many_wells_case(tmp_path: Path) -> SimulationCase:
    path = tmp_path / "many_wells.DATA"
    path.write_text(build_many_wells_text(), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)


class TestWellsComingOnline:
    def test_the_run_reaches_its_end_with_every_producer_at_its_target(
        self, many_wells_case: SimulationCase
    ) -> None:
        history = HistoryObserver()
        list(many_wells_case.run(observers=[history], display="none"))
        assert history.steps[-1].time == pytest.approx(600.0)
        for report in history.steps:
            for well in report.wells:
                if well.name == "INJ" or report.time <= opening_day(well.name):
                    continue
                assert well.oil_rate == pytest.approx(OIL_TARGET, rel=1e-3)

    def test_no_producer_is_a_net_injector_and_none_flows_before_its_date(
        self, many_wells_case: SimulationCase
    ) -> None:
        history = HistoryObserver()
        list(many_wells_case.run(observers=[history], display="none"))
        for report in history.steps:
            for well in report.wells:
                if well.name == "INJ":
                    continue
                if report.time <= opening_day(well.name):
                    # A well the schedule has yet to open has not flowed
                    assert well.oil_rate == 0.0
                    continue
                assert well.oil_rate >= 0.0
                assert well.water_rate >= 0.0
                assert well.gas_rate >= 0.0


class TestAWellThatCannotBeSolved:
    def test_the_run_that_gives_up_says_which_well_and_under_what_control(
        self, many_wells_case: SimulationCase
    ) -> None:
        runspec = many_wells_case.runspec
        impossible = attrs.evolve(
            runspec.well_solve,
            maximum_well_iterations=1,
            well_convergence_tolerance=1e-12,
            relaxed_well_convergence_tolerance=1e-12,
        )
        case = many_wells_case.update(runspec=attrs.evolve(runspec, well_solve=impossible))
        with pytest.raises(SimulationCaseError) as raised:
            list(case.run(display="none"))
        message = str(raised.value)
        assert "WELL_SOLVE" in message
        assert "Well 'PROD', under OIL_RATE control with a target of 2000.0" in message
        assert "did not converge" in message
