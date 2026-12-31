"""Tests for two-phase saturation function loading from a deck."""

import numpy as np
import pytest

from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.mixing_rules import get_mixing_rule
from bores.blackoil.satfunc.relperm.tables import (
    ThreePhaseRelPermTable,
    TwoPhaseRelPermTable,
    detect_saturation_systems,
)
from bores.deck import DeckFile
from bores.errors import ValidationError

SGOF = "SGOF\n 0.0 0.0 1.0 0.0\n 0.5 0.6 0.1 0.0\n 0.8 1.0 0.0 0.0 /\n"
SWOF = "SWOF\n 0.2 0.0 1.0 0.0\n 0.5 0.3 0.3 0.0\n 0.9 0.8 0.0 0.0 /\n"


def deck(body: str) -> DeckFile:
    return DeckFile("METRIC\n" + body + "\n")


def test_gas_oil_only_deck_is_rejected_by_default() -> None:
    with pytest.raises(ValidationError, match="allow_two_phase"):
        with pytest.warns(UserWarning):
            SatFunc.from_deck(deck(SGOF), dtype=np.float64)


def test_gas_oil_only_deck_builds_a_two_phase_table_when_allowed() -> None:
    satfunc = SatFunc.from_deck(deck(SGOF), allow_two_phase=True, dtype=np.float64)
    relperm = satfunc[1].relative_permeability
    assert isinstance(relperm, TwoPhaseRelPermTable)
    result = relperm.evaluate(0.2, 0.5, 0.3)
    assert float(result["water"]) == 0.0
    assert float(result["gas"]) > 0.0
    assert float(result["oil"]) > 0.0


def test_oil_water_only_deck_builds_a_two_phase_table_when_allowed() -> None:
    satfunc = SatFunc.from_deck(deck(SWOF), allow_two_phase=True, dtype=np.float64)
    relperm = satfunc[1].relative_permeability
    assert isinstance(relperm, TwoPhaseRelPermTable)
    result = relperm.evaluate(0.5, 0.5, 0.0)
    assert float(result["gas"]) == 0.0
    assert float(result["water"]) > 0.0


def test_complete_deck_is_unaffected_by_the_flag() -> None:
    satfunc = SatFunc.from_deck(deck(SWOF + SGOF), allow_two_phase=True, dtype=np.float64)
    assert isinstance(satfunc[1].relative_permeability, ThreePhaseRelPermTable)


def test_auto_family_prefers_the_family_that_is_complete() -> None:
    systems = detect_saturation_systems(deck(SGOF + SWFN_SOF3), 1)
    assert systems.family == "second"
    assert systems.oil_water and systems.gas_oil


SWFN_SOF3 = (
    "SWFN\n 0.2 0.0 0.0\n 0.9 0.8 0.0 /\n"
    "SGFN\n 0.0 0.0 0.0\n 0.8 1.0 0.0 /\n"
    "SOF3\n 0.0 0.0 0.0\n 0.5 0.3 0.3\n 0.8 1.0 1.0 /\n"
)


class TestDeckMixingRuleChoice:
    """The `STONE1`, `STONE2` and `STONE` keywords choose the mixing rule unless one is given."""

    @staticmethod
    def rule_of(body: str, **kwargs: str) -> object:
        satfunc = SatFunc.from_deck(deck(body + SWOF + SGOF), dtype=np.float64, **kwargs)
        return satfunc[1].relative_permeability.mixing_rule

    @pytest.mark.parametrize(
        ("keyword", "rule"),
        [
            ("STONE1", "stone_I_rule"),
            ("STONE2", "stone_II_rule"),
            ("STONE", "stone_II_rule"),
            ("", "eclipse_rule"),
        ],
    )
    def test_keyword_selects_the_matching_rule(self, keyword: str, rule: str) -> None:
        assert self.rule_of(keyword + "\n") is get_mixing_rule(rule)

    def test_given_rule_overrides_the_deck_and_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("INFO", logger="bores.blackoil.satfunc.regions"):
            chosen = self.rule_of("STONE2\n", mixing_rule="baker_linear_rule")
        assert chosen is get_mixing_rule("baker_linear_rule")
        assert "overridden" in caplog.text

    def test_both_stone_models_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="STONE1"):
            self.rule_of("STONE1\nSTONE2\n")


class TestDeckStoneExponent:
    """`STONE1EX` gives the exponent of Stone's first model, one per saturation region."""

    @staticmethod
    def exponents(body: str, regions: int = 1, **kwargs: object) -> list[float]:
        satfunc = SatFunc.from_deck(
            deck(body + SWOF * regions + SGOF * regions), dtype=np.float64, **kwargs
        )
        return [satfunc[n].relative_permeability.stone_exponent for n in range(1, regions + 1)]

    def test_each_region_gets_its_own_exponent(self) -> None:
        assert self.exponents("STONE1\nSTONE1EX\n 1.5 /\n 2 /\n", regions=2) == [1.5, 2.0]

    def test_a_defaulted_or_missing_record_is_one(self) -> None:
        assert self.exponents("STONE1\nSTONE1EX\n 1* /\n 3 /\n", regions=3) == [1.0, 3.0, 1.0]

    def test_a_deck_without_the_keyword_has_one(self) -> None:
        assert self.exponents("STONE1\n") == [1.0]

    def test_the_exponent_changes_the_oil_relative_permeability(self) -> None:
        def oil(body: str) -> float:
            satfunc = SatFunc.from_deck(deck(body + SWOF + SGOF), dtype=np.float64)
            return float(satfunc[1].relative_permeability.evaluate(0.4, 0.4, 0.2)["oil"])

        assert oil("STONE1\nSTONE1EX\n 2 /\n") != pytest.approx(oil("STONE1\n"), rel=1e-3)
        assert oil("STONE1\nSTONE1EX\n 1 /\n") == oil("STONE1\n")

    def test_a_model_without_an_exponent_ignores_it_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger="bores.blackoil.satfunc.regions"):
            assert self.exponents("STONE2\nSTONE1EX\n 2 /\n") == [1.0]
        assert "STONE1EX" in caplog.text

    def test_a_non_positive_exponent_is_refused(self) -> None:
        with pytest.raises(Exception, match="positive"):
            DeckFile("METRIC\nSTONE1EX\n 0 /\n").get("STONE1EX")
