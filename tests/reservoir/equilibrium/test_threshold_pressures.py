"""Tests for `bores.reservoir.equilibrium.threshold_pressures`."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.reservoir.equilibrium.threshold_pressures import (
    build_region_threshold_pressures,
    get_pair_keys,
)
from bores.reservoir.regions import Regions
from bores.types import UnitSystem


def make_deck(
    records: str, *, options: str = "EQLOPTS\n 'THPRES' /\n", unit: str = "METRIC"
) -> DeckFile:
    return DeckFile(
        f"RUNSPEC\n{unit}\nSPECGRID\n 3 1 1 1 F /\n{options}SOLUTION\nTHPRES\n{records}/\n",
        encoding="utf-8",
    )


class TestPairKeys:
    def test_a_pair_has_one_key_whichever_region_comes_first(self) -> None:
        forward = get_pair_keys(first=np.array([1, 7]), second=np.array([2, 3]))
        backward = get_pair_keys(first=np.array([2, 3]), second=np.array([1, 7]))
        np.testing.assert_array_equal(forward, backward)
        assert len(set(forward.tolist())) == 2


class TestBuildRegionThresholdPressures:
    def test_each_record_gives_the_threshold_of_its_pair(self) -> None:
        table = build_region_threshold_pressures(make_deck("1 2 50.0 /\n3 2 7.5 /\n"))
        assert table is not None
        keys = get_pair_keys(first=np.array([1, 2]), second=np.array([2, 3]))
        np.testing.assert_array_equal(table.pair_keys, np.sort(keys))
        assert dict(zip(table.pair_keys.tolist(), table.pressures.tolist(), strict=True)) == {
            int(keys[0]): 50.0,
            int(keys[1]): 7.5,
        }

    def test_a_defaulted_threshold_is_not_a_number_until_the_solver_fills_it(self) -> None:
        table = build_region_threshold_pressures(make_deck("1 2 /\n3 1 1* /\n"))
        assert table is not None
        assert np.all(np.isnan(table.pressures))

    def test_a_later_record_replaces_an_earlier_one_for_the_same_pair_in_either_order(
        self,
    ) -> None:
        table = build_region_threshold_pressures(make_deck("1 2 50.0 /\n2 1 9.0 /\n"))
        assert table is not None
        assert table.pressures.tolist() == [9.0]

    def test_the_deck_without_the_keyword_has_no_table(self) -> None:
        deck = DeckFile("RUNSPEC\nMETRIC\nSPECGRID\n 3 1 1 1 F /\nEQLOPTS\n 'THPRES' /\n")
        assert build_region_threshold_pressures(deck) is None

    def test_records_without_the_option_are_ignored_with_a_warning(self) -> None:
        with pytest.warns(UserWarning, match="does not list `THPRES`"):
            assert build_region_threshold_pressures(make_deck("1 2 50.0 /\n", options="")) is None

    def test_a_region_paired_with_itself_is_ignored_with_a_warning(self) -> None:
        with pytest.warns(UserWarning, match="with itself"):
            table = build_region_threshold_pressures(make_deck("2 2 5.0 /\n1 2 8.0 /\n"))
        assert table is not None
        assert table.pressures.tolist() == [8.0]

    @pytest.mark.parametrize("records", ["0 2 5.0 /\n", "1 2 -5.0 /\n"])
    def test_a_region_below_one_or_a_negative_threshold_is_refused(self, records: str) -> None:
        with pytest.raises(ValidationError):
            build_region_threshold_pressures(make_deck(records))

    def test_the_thresholds_convert_to_another_unit_system(self) -> None:
        table = build_region_threshold_pressures(make_deck("1 2 1.0 /\n"))
        assert table is not None
        converted = table.convert(UnitSystem.FIELD)
        assert converted.unit_system == UnitSystem.FIELD
        assert converted.pressures[0] == pytest.approx(14.5037738, rel=1e-6)
        assert table.convert(UnitSystem.METRIC) is table


class TestRegionsFromDeck:
    def test_the_regions_carry_the_table(self) -> None:
        deck = make_deck("1 2 50.0 /\n")
        regions = Regions.from_deck(deck, n_cells=3, use_default=True)
        assert regions.threshold_pressures is not None
        assert regions.threshold_pressures.pressures.tolist() == [50.0]
