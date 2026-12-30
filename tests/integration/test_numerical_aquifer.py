"""A numerical aquifer supports the pressure of the reservoir it is connected to."""

from pathlib import Path

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.types import Integer, Number
from tests.factories import SPE1_DECK

pytestmark = pytest.mark.integration

AQUIFER_CELL = (5, 5, 3)
STEPS = 12
CONNECTED_CELL_DEPTH = 8360.0
"""Depth of cell (5, 5, 2): the top is 8325 and the layers are 20 and 30 ft thick."""


def write_deck(*, tmp_path: Path, volume: Number | None) -> DeckFile:
    """
    SPE1, with a one-cell water aquifer of `volume` cubic feet connected to the face of cell
    (5, 5, 2) if given, at that cell's depth so that nothing flows at the start but gravity-free
    support.
    """
    text = SPE1_DECK.read_text(encoding="utf-8")
    if volume is not None:
        i, j, k = AQUIFER_CELL
        aquifer = (
            f"\nAQUNUM\n 1 {i} {j} {k} {volume / 100.0} 100.0 0.3 500.0 {CONNECTED_CELL_DEPTH} 1* 1 1 /\n/\n"
            f"\nAQUCON\n 1 {i} {i} {j} {j} {k - 1} {k - 1} 'K+' /\n/\n"
        )
        text = text.replace("\nPROPS\n", aquifer + "\nPROPS\n", 1)
    path = tmp_path / "deck.DATA"
    path.write_text(text, encoding="utf-8")
    return DeckFile(path, encoding="utf-8")


def run_pressures(*, tmp_path: Path, volume: Number | None) -> tuple[SimulationCase, np.ndarray]:
    """The case and the pressure of every cell after `STEPS` steps."""
    case = SimulationCase.from_deck(
        write_deck(tmp_path=tmp_path, volume=volume), temperature=200.0
    )
    pressure = None
    for step, update in enumerate(case.run(yield_states=True, display="none")):
        pressure = np.asarray(update.state.reservoir.pressure)
        if step >= STEPS:
            break
    assert pressure is not None
    return case, pressure


def get_aquifer_cell(case: SimulationCase) -> Integer:
    i, j, k = AQUIFER_CELL
    return int(case.model.reservoir.grid.flat_index(i - 1, j - 1, k - 1))


class TestPressureSupport:
    """
    SPE1's gas injection raises the pressure, so the aquifer is a sink for water: the bigger it
    is, the less the reservoir pressure moves from where it started. A small aquifer has the
    same cells and connection as a large one, so it is what the large one is compared with.
    """

    @pytest.fixture(scope="class")
    def drifts(self, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Number]:
        drifts = {}
        for name, volume in (("small", 1.0e6), ("medium", 1.0e9), ("large", 1.0e11)):
            case, pressure = run_pressures(tmp_path=tmp_path_factory.mktemp(name), volume=volume)
            keep = np.ones(pressure.shape[0], dtype=bool)
            keep[get_aquifer_cell(case)] = False
            start = np.asarray(case.initial_state.pressure)
            drifts[name] = float((pressure[keep] - start[keep]).mean())
        return drifts

    def test_the_reservoir_pressure_moves_less_the_bigger_the_aquifer(
        self, drifts: dict[str, Number]
    ) -> None:
        assert drifts["small"] > 0.0
        assert drifts["large"] < drifts["medium"] < drifts["small"]

    def test_a_large_aquifer_takes_up_a_noticeable_part_of_the_rise(
        self, drifts: dict[str, Number]
    ) -> None:
        assert drifts["small"] - drifts["large"] > 0.5


class TestAquiferSummary:
    """`ANQT`, `ANQR` and `ANQP` report the aquifer's water, rate and pressure."""

    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[SimulationCase, list, object]:
        tmp_path = tmp_path_factory.mktemp("summary")
        write_deck(tmp_path=tmp_path, volume=1.0e10)
        text = (tmp_path / "deck.DATA").read_text(encoding="utf-8")
        path = tmp_path / "summary.DATA"
        path.write_text(text.replace("\nSUMMARY\n", "\nSUMMARY\nANQT\n/\nANQR\n/\nANQP\n/\n", 1))
        case = SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)
        updates = list(case.run(yield_states=True, display="none"))
        return case, updates, updates[-1].summary.report

    def test_the_influx_counts_stock_tank_water_so_it_is_less_than_the_pore_space_the_cell_lost(
        self, run: tuple
    ) -> None:
        case, updates, report = run
        cell = get_aquifer_cell(case)
        reservoir = case.model.reservoir
        start = case.initial_state
        initial = (
            reservoir.compute_pore_volumes(start.pressure)[cell] * start.water_saturation[cell]
        )
        state = updates[-1].state.reservoir
        now = reservoir.compute_pore_volumes(state.pressure)[cell] * state.water_saturation[cell]
        times, influx = report.series("ANQT:1")
        assert times[-1] == pytest.approx(updates[-1].summary.time)
        # The cell's water shrinks as the pressure rises, so the stock-tank water that left is
        # less than the reservoir volume that left
        assert 0.0 < influx[-1] < initial - now

    def test_the_rate_is_the_end_of_step_rate_and_has_the_influxs_sign(self, run: tuple) -> None:
        _, _, report = run
        _, influx = report.series("ANQT:1")
        _, rate = report.series("ANQR:1")
        assert np.sign(rate[-1]) == np.sign(influx[-1]) != 0.0

    def test_the_pressure_is_the_aquifer_cells(self, run: tuple) -> None:
        case, updates, report = run
        _, pressure = report.series("ANQP:1")
        assert pressure[-1] == pytest.approx(
            np.asarray(updates[-1].state.reservoir.pressure)[get_aquifer_cell(case)]
        )
