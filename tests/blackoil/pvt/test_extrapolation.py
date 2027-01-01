"""Tests of what the linear PVT tables do outside their pressures."""

import logging

import numpy as np
import pytest

from bores.blackoil.pvt.regions import PVT
from bores.blackoil.pvt.tables import PVTTable, extend_pressure_rows
from bores.deck import DeckFile
from tests.factories import SPE1_DECK, SPE3_DECK

PROPERTIES = ("formation_volume_factor", "viscosity")


def load_table(*, deck: str, phase: str, extrapolation: str, method: str = "linear") -> PVTTable:
    """The table of one phase of the first PVT region of a deck."""
    pvt = PVT.from_deck(
        DeckFile(deck, encoding="utf-8"),
        temperature=200.0,
        pvt_extrapolation=extrapolation,  # type: ignore[arg-type]
        interpolation_method=method,  # type: ignore[arg-type]
    )
    table = getattr(pvt.region(1).tables, phase)
    assert table is not None
    return table


def read(table: PVTTable, name: str, pressures: np.ndarray) -> np.ndarray:
    """A property along the saturation curve at a fixed temperature."""
    temperatures = np.full_like(pressures, 200.0)
    return np.asarray(table.query(name, pressures, temperatures))


class TestAddedRows:
    def test_a_sloped_quantity_is_continued_from_the_two_end_rows(self) -> None:
        pressures, values = extend_pressure_rows(
            pressures=np.array([100.0, 200.0, 300.0]),
            values=np.array([[1.0], [1.5], [1.7]]),
            name="formation_volume_factor",
            top_pressure=1000.0,
        )
        np.testing.assert_allclose(pressures, [0.0, 100.0, 200.0, 300.0, 1000.0])
        np.testing.assert_allclose(values[:, 0], [0.5, 1.0, 1.5, 1.7, 3.1])

    @pytest.mark.parametrize(
        ("name", "lowest", "highest"),
        [("density", 1.0e-3 * 1.0, 1.0e-2 * 0.1), ("solution_gor", 0.0, 0.0)],
    )
    def test_a_continued_quantity_stops_short_of_zero(
        self, name: str, lowest: float, highest: float
    ) -> None:
        _, values = extend_pressure_rows(
            pressures=np.array([100.0, 200.0, 300.0]),
            values=np.array([[1.0], [2.0], [0.1]]),
            name=name,
            top_pressure=1.0e5,
        )
        assert values[0, 0] == pytest.approx(lowest)
        assert values[-1, 0] == pytest.approx(highest)

    def test_another_quantity_holds_its_end_values(self) -> None:
        _, values = extend_pressure_rows(
            pressures=np.array([100.0, 200.0]),
            values=np.array([[1.0], [2.0]]),
            name="compressibility",
            top_pressure=1000.0,
        )
        np.testing.assert_array_equal(values[:, 0], [1.0, 1.0, 2.0, 2.0])


class TestContinuedTables:
    @pytest.mark.parametrize(
        ("deck", "phase"), [(SPE1_DECK, "oil"), (SPE1_DECK, "gas"), (SPE3_DECK, "gas")]
    )
    @pytest.mark.parametrize("name", PROPERTIES)
    def test_reads_within_the_pressures_of_the_deck_are_the_same_bit_for_bit(
        self, deck: str, phase: str, name: str
    ) -> None:
        linear = load_table(deck=deck, phase=phase, extrapolation="linear")
        held = load_table(deck=deck, phase=phase, extrapolation="hold")
        data = held._data.pressures
        pressures = np.linspace(data[0], data[-1], 200)[1:-1]
        np.testing.assert_array_equal(read(linear, name, pressures), read(held, name, pressures))

    def test_a_dry_gas_keeps_compressing_above_its_last_row(self) -> None:
        linear = load_table(deck=SPE1_DECK, phase="gas", extrapolation="linear")
        held = load_table(deck=SPE1_DECK, phase="gas", extrapolation="hold")
        top = float(held._data.pressures[-1])
        pressures = np.array([top, top * 1.2, top * 1.4])
        continued = read(linear, "formation_volume_factor", pressures)
        flat = read(held, "formation_volume_factor", pressures)
        assert continued[2] < continued[1] < continued[0]
        np.testing.assert_allclose(flat, flat[0])

    def test_the_cubic_tables_are_not_continued(self) -> None:
        linear = load_table(deck=SPE1_DECK, phase="gas", extrapolation="linear", method="cubic")
        held = load_table(deck=SPE1_DECK, phase="gas", extrapolation="hold", method="cubic")
        pressures = np.array([float(held._data.pressures[-1]) * 1.3])
        np.testing.assert_array_equal(
            read(linear, "formation_volume_factor", pressures),
            read(held, "formation_volume_factor", pressures),
        )

    @pytest.mark.parametrize(
        ("deck", "phase", "ratio", "branch"),
        [
            (SPE1_DECK, "oil", "solution_gor", "undersaturated_formation_volume_factor"),
            (
                SPE3_DECK,
                "gas",
                "vaporized_oil_gas_ratio",
                "undersaturated_formation_volume_factor",
            ),
        ],
    )
    def test_the_branches_meet_the_continued_saturation_curve(
        self, deck: str, phase: str, ratio: str, branch: str
    ) -> None:
        table = load_table(deck=deck, phase=phase, extrapolation="linear")
        top = float(table._data.pressures[-1])
        pressures = np.array([top * 1.05, top * 1.2])
        temperatures = np.full_like(pressures, 200.0)
        saturated_ratio = read(table, ratio, pressures)
        on_branch = np.asarray(table.squery(branch, pressures, temperatures, saturated_ratio))
        np.testing.assert_allclose(
            on_branch, read(table, "formation_volume_factor", pressures), rtol=1e-6
        )

    def test_the_choice_is_kept_by_a_dumped_table(self) -> None:
        table = load_table(deck=SPE1_DECK, phase="gas", extrapolation="hold")
        assert PVTTable.load(table.dump()).pvt_extrapolation == "hold"


class TestWhatIsSaidOfPressuresOutsideTheDeck:
    def test_an_iterate_outside_is_noted_and_an_accepted_step_outside_is_warned_of_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        table = load_table(deck=SPE1_DECK, phase="gas", extrapolation="linear")
        with caplog.at_level(logging.INFO, logger="bores.blackoil.pvt.tables"):
            table.warn_outside_pressure_range(3)
            table.warn_outside_pressure_range(3)
            assert [record.levelno for record in caplog.records] == [logging.INFO]

            table.warn_accepted_outside()
            table.warn_accepted_outside()
        assert [record.levelno for record in caplog.records] == [logging.INFO, logging.WARNING]

    def test_a_step_accepted_within_the_deck_says_nothing_more(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        table = load_table(deck=SPE1_DECK, phase="gas", extrapolation="linear")
        table.warn_outside_pressure_range(3)
        table.warn_outside_pressure_range(0)
        with caplog.at_level(logging.WARNING, logger="bores.blackoil.pvt.tables"):
            table.warn_accepted_outside()
        assert not caplog.records
