"""Tests for `bores.deck.saturation_tables`: tables a deck writes in another form than SWOF/SGOF."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.deck.core import DeckParseError

HEAD = "METRIC\nDIMENS\n 1 1 1 /\n"

SWOFLET = "SWOFLET\n 0.2 0.2 1 1 1 0.5   0.1 0.2 1 1 1 0.8   1 1 1 6 2 /\n"
"""One record whose curves are straight lines, so the values can be written down."""

SGOFLET = "SGOFLET\n 0 0.1 1 1 1 0.6   0.1 0.2 1 1 1 0.9   1 1 1 8 1 /\n"


def read(body: str, keyword: str) -> list[list[dict[str, float]]]:
    tables = DeckFile(HEAD + body).get(keyword)
    assert tables is not None
    return tables


def column(rows: list[dict[str, float]], name: str) -> np.ndarray:
    return np.array([row[name] for row in rows])


class TestLiquidSaturationTable:
    def test_a_slgof_table_is_the_sgof_table_of_the_same_gas_saturations(self) -> None:
        sgof = read("SGOF\n 0 0 1 0\n 0.25 0.125 0.5 1\n 0.75 0.5 0 2 /\n", "SGOF")
        slgof = read("SLGOF\n 0.25 0.5 0 2\n 0.75 0.125 0.5 1\n 1 0 1 0 /\n", "SGOF")
        assert slgof == sgof


class TestLetTables:
    def test_a_water_curve_with_unit_parameters_is_a_line_between_its_end_points(self) -> None:
        rows = read(SWOFLET, "SWOF")[0]
        sw = column(rows, "sw")
        # x = (Sw - 0.2) / (1 - 0.2 - 0.2), and the shape with L = E = T = 1 is x itself.
        expected = 0.5 * np.clip((sw - 0.2) / 0.6, 0, 1)
        assert column(rows, "krw") == pytest.approx(expected, abs=1e-12)

    def test_the_table_runs_from_the_connate_water_to_one_with_the_end_point_pressures(
        self,
    ) -> None:
        rows = read(SWOFLET, "SWOF")[0]
        assert rows[0]["sw"] == pytest.approx(0.2)
        assert rows[-1]["sw"] == pytest.approx(1.0)
        assert rows[0]["pcow"] == pytest.approx(6.0)
        assert rows[-1]["pcow"] == pytest.approx(2.0)
        assert rows[0]["krow"] == pytest.approx(0.8)
        assert rows[-1]["krow"] == pytest.approx(0.0)

    def test_the_gas_table_takes_the_connate_water_of_the_same_region_from_swoflet(self) -> None:
        rows = read(SWOFLET + SGOFLET, "SGOF")[0]
        # The oil curve ends where the gas and the connate water fill the rest: Sg = 1 - 0.2 - 0.2.
        assert column(rows, "krog")[column(rows, "sg") >= 0.6] == pytest.approx(0.0)
        assert rows[-1]["sg"] == pytest.approx(1.0 - 0.2 - 0.1)
        assert rows[0]["pcog"] == pytest.approx(1.0)
        assert rows[-1]["pcog"] == pytest.approx(8.0)

    def test_the_gas_table_without_a_connate_water_saturation_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match="connate water"):
            read(SGOFLET, "SGOF")

    def test_a_deck_that_writes_two_forms_of_one_table_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match="SLGOF and SGOFLET"):
            read(SWOFLET + SGOFLET + "SLGOF\n 0 0 1 0\n 1 1 0 0 /\n", "SGOF")
