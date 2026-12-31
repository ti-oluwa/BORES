import pytest

from bores.deck import DeckFile
from bores.deck.core import DeckParseError
from bores.types import UnitSystem


def parse(text: str, keyword: str) -> list[dict]:
    return DeckFile(text, unit_system=UnitSystem.METRIC).get(keyword)


class TestAqunumRecords:
    def test_a_full_record_keeps_every_field_of_its_cell(self) -> None:
        (record,) = parse(
            "AQUNUM\n 1 3 1 2 1500000.0 20000 0.24 600 2585.0 285.0 2 3 /\n/\n", "AQUNUM"
        )
        assert (record["aquifer_id"], record["i"], record["j"], record["k"]) == (1, 3, 1, 2)
        assert record["area"] == pytest.approx(1.5e6)
        assert record["length"] == pytest.approx(2.0e4)
        assert record["porosity"] == pytest.approx(0.24)
        assert record["permeability"] == pytest.approx(600.0)
        assert record["depth"] == pytest.approx(2585.0)
        assert record["initial_pressure"] == pytest.approx(285.0)
        assert (record["pvt_table_number"], record["saturation_table_number"]) == (2, 3)

    @pytest.mark.parametrize(
        "text",
        ["1 1 1 1 1.0e6 1.0e4 /", "1 1 1 1 1.0e6 1.0e4 1* 1* 1* 1* 1* 1* /"],
        ids=["omitted", "defaulted"],
    )
    def test_the_optional_fields_are_none_when_not_given(self, text: str) -> None:
        (record,) = parse(f"AQUNUM\n {text}\n/\n", "AQUNUM")
        for name in (
            "porosity",
            "permeability",
            "depth",
            "initial_pressure",
            "pvt_table_number",
            "saturation_table_number",
        ):
            assert record[name] is None, name

    def test_each_record_is_one_cell_in_file_order(self) -> None:
        records = parse(
            "AQUNUM\n 1 1 1 1 1.0e6 1.0e4 /\n 1 3 1 1 1.5e6 2.0e4 /\n 2 4 1 1 2.0e6 3.0e4 /\n/\n",
            "AQUNUM",
        )
        assert [(r["aquifer_id"], r["i"]) for r in records] == [(1, 1), (1, 3), (2, 4)]

    def test_a_record_without_a_length_is_refused(self) -> None:
        with pytest.raises(DeckParseError):
            DeckFile(
                "AQUNUM\n 1 1 1 1 1.0e6 /\n/\n", unit_system=UnitSystem.METRIC, strict=True
            ).get("AQUNUM")


class TestAquconRecords:
    def test_the_options_default_to_the_decks_usual_ones(self) -> None:
        (record,) = parse("AQUCON\n 1 1 8 3 3 3 3 'J-' /\n/\n", "AQUCON")
        assert (record["i1"], record["i2"], record["j1"], record["j2"]) == (1, 8, 3, 3)
        assert record["face"] == "J-"
        assert record["transmissibility_multiplier"] == pytest.approx(1.0)
        assert record["transmissibility_option"] == 0
        assert record["allow_internal_cells"] == "NO"

    def test_the_given_options_are_kept(self) -> None:
        (record,) = parse("AQUCON\n 2 1 8 3 3 3 3 k+ 0.5 1 YES /\n/\n", "AQUCON")
        assert record["aquifer_id"] == 2
        assert record["face"] == "K+"
        assert record["transmissibility_multiplier"] == pytest.approx(0.5)
        assert record["transmissibility_option"] == 1
        assert record["allow_internal_cells"] == "YES"

    @pytest.mark.parametrize("face", ["X+", "I", "J*"])
    def test_a_face_that_is_not_one_of_the_six_is_refused(self, face: str) -> None:
        with pytest.raises(DeckParseError):
            DeckFile(
                f"AQUCON\n 1 1 8 3 3 3 3 '{face}' /\n/\n",
                unit_system=UnitSystem.METRIC,
                strict=True,
            ).get("AQUCON")

    def test_it_is_not_the_analytic_aquifers_keyword(self) -> None:
        deck = DeckFile(
            "AQUCON\n 1 1 8 3 3 3 3 'J-' /\n/\nAQUANCON\n 1 1 8 3 3 3 3 'J-' 1* 1.0 NO /\n/\n",
            unit_system=UnitSystem.METRIC,
        )
        assert deck.get("AQUCON")[0]["transmissibility_option"] == 0
        assert deck.get("AQUANCON")[0]["connection_multiplier"] == pytest.approx(1.0)


class TestFaultMultipliersAcrossSections:
    HEAD = "RUNSPEC\nDIMENS\n 2 2 2 /\nFIELD\nGRID\n"

    def multipliers(self, *, grid: str, edit: str = "") -> dict[str, float]:
        text = self.HEAD + grid + ("EDIT\n" + edit if edit else "") + "PROPS\n"
        records = DeckFile(text).get("MULTFLT")
        return {record["name"]: record["multiplier"] for record in records}

    def test_the_last_value_in_the_grid_section_wins(self) -> None:
        multipliers = self.multipliers(
            grid="MULTFLT\n 'A' 0.0001 /\n/\nMULTFLT\n 'A' 0.001 /\n 'B' 0.5 /\n/\n"
        )
        assert multipliers == {"A": 0.001, "B": 0.5}

    def test_a_value_in_the_edit_section_multiplies_the_one_of_the_grid_section(self) -> None:
        multipliers = self.multipliers(
            grid="MULTFLT\n 'A' 0.001 /\n 'B' 0.5 /\n/\n", edit="MULTFLT\n 'A' 10 /\n/\n"
        )
        assert multipliers["A"] == pytest.approx(0.01)
        assert multipliers["B"] == 0.5

    def test_a_fault_only_the_edit_section_names_takes_the_value_given_there(self) -> None:
        multipliers = self.multipliers(
            grid="MULTFLT\n 'A' 2 /\n/\n",
            edit="MULTFLT\n 'C' 0.0001 /\n/\nMULTFLT\n 'C' 0.005 /\n/\n",
        )
        assert multipliers == {"A": 2.0, "C": 0.005}
