"""Wells held to their measured rates, by `WCONHIST` and `WCONINJH`."""

import warnings
from pathlib import Path

import pytest

from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.simulation.monitoring.history import HistoryObserver
from tests.factories import SPE1_DECK

OIL_RATE = 10000.0
"""Measured oil rate of the history well, in STB/day."""

GAS_RATE = 12700.0
"""Measured gas rate of the history well, in Mscf/day, which is all dissolved gas."""


@pytest.mark.parametrize("mode", ["ORAT", "RESV"])
def test_a_history_producer_reproduces_its_measured_rates(tmp_path: Path, mode: str) -> None:
    text = SPE1_DECK.read_text(encoding="utf-8")
    start = text.index("\nWCONPROD")
    end = text.index("\nWCONINJE")
    record = f"\nWCONHIST\n 'PROD' 'OPEN' '{mode}' {OIL_RATE} 0 {GAS_RATE} /\n/\n"
    path = tmp_path / "history.DATA"
    path.write_text(text[:start] + record + text[end:], encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)

    history = HistoryObserver()
    list(case.run(observers=[history]))
    report = history.steps[2]

    producer = next(well for well in report.wells if well.name == "PROD")
    assert producer.oil_rate == pytest.approx(OIL_RATE, rel=0.02)
    assert producer.gas_rate == pytest.approx(GAS_RATE * 1000.0, rel=0.02)


def test_a_history_injector_injects_its_measured_rate(tmp_path: Path) -> None:
    text = SPE1_DECK.read_text(encoding="utf-8")
    start = text.index("\nWCONINJE")
    end = text.index("\n/\n", start) + len("\n/\n")
    record = "\nWCONINJH\n 'INJ' 'GAS' 'OPEN' 100000 /\n"
    path = tmp_path / "injection_history.DATA"
    path.write_text(text[:start] + record + text[end:], encoding="utf-8")

    def injector_rate(deck: Path) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            case = SimulationCase.from_deck(DeckFile(deck, encoding="utf-8"), temperature=200.0)
        history = HistoryObserver()
        list(case.run(observers=[history]))
        return next(well for well in history.steps[2].wells if well.name == "INJ").gas_rate

    measured = injector_rate(path)
    assert measured != 0.0
    assert measured == pytest.approx(injector_rate(SPE1_DECK), rel=1e-3)
