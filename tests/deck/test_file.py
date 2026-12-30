"""Tests for `bores.deck.file`."""

import collections
import typing
from unittest import mock

import pytest

from bores.blackoil.satfunc.regions import SatFunc
from bores.deck import DeckFile
from bores.deck.core import DeckParseError
from bores.deck.file import DEFAULT_KEYWORDS
from bores.deck.keywords.grid import PORO
from bores.simulation.case.deck import load_case
from bores.types import UnitSystem
from tests.factories import DATA_DIR

GRID = "METRIC\nSPECGRID\n 2 2 1 1 F /\n"


class GetCounter:
    """Counts `DeckFile.get` calls by keyword name while active."""

    def __init__(self) -> None:
        self.counts: collections.Counter[str] = collections.Counter()
        self.original = DeckFile.get

    def __enter__(self) -> "GetCounter":
        counter, original = self, self.original

        def counting(deck: DeckFile, k: str, /, **kwargs: typing.Any) -> typing.Any:
            counter.counts[k.upper() if isinstance(k, str) else k.name] += 1
            return original(deck, k, **kwargs)

        self.patch = mock.patch.object(DeckFile, "get", counting)
        self.patch.start()
        return self

    def __exit__(self, *exc: None) -> None:
        self.patch.stop()


def three_region_deck() -> DeckFile:
    swof = "".join(" 0.2 0 1 0\n 0.6 0.3 0.3 0\n 1 1 0 0 /\n" for _ in range(3))
    sgof = "".join(" 0 0 1 0\n 0.4 0.2 0.2 0\n 0.8 1 0 0 /\n" for _ in range(3))
    return DeckFile(GRID + "SWOF\n" + swof + "SGOF\n" + sgof)


TWO_AQUIFERS = (
    "\nAQUCT\n 1 9035 4800 100 0.25 3.0E-6 5000 100 360 1 1 /\n"
    " 2 9035 4800 100 0.25 3.0E-6 5000 100 360 1 1 /\n/\n\n"
    "AQUANCON\n 1 10 10 1 10 1 3 I+ 1* 1.0 NO /\n 2 1 1 1 10 1 3 I- 1* 1.0 NO /\n/\n\n"
)


def spe1_with_two_aquifers() -> DeckFile:
    text = (DATA_DIR / "spe1" / "SPE1CASE1.DATA").read_text()
    assert "\nSUMMARY" in text
    return DeckFile(
        text.replace("\nSUMMARY", TWO_AQUIFERS + "\nSUMMARY", 1), unit_system=UnitSystem.FIELD
    )


class TestGetShared:
    """`DeckFile.get_shared` and the loaders that rely on it to read each keyword only once."""

    class TestGetShared:
        def test_returns_the_same_object_and_parses_once(self) -> None:
            deck = DeckFile(GRID + "SWOF\n 0.2 0 1 0\n 1 1 0 0 /\n")
            with GetCounter() as counter:
                first = deck.get_shared("swof")
                second = deck.get_shared("SWOF")
            assert first is second
            assert counter.counts["SWOF"] == 1
            assert first == deck.get("SWOF")

        def test_absent_keyword_is_none_and_remembered(self) -> None:
            deck = DeckFile(GRID)
            with GetCounter() as counter:
                assert deck.get_shared("SWOF") is None
                assert deck.get_shared("SWOF") is None
            assert counter.counts["SWOF"] == 1

        def test_get_still_returns_a_value_of_its_own(self) -> None:
            deck = DeckFile(GRID + "SWOF\n 0.2 0 1 0\n 1 1 0 0 /\n")
            shared = deck.get_shared("SWOF")
            assert deck.get("SWOF") is not shared

        def test_registering_a_keyword_drops_what_was_remembered_for_it(self) -> None:
            deck = DeckFile(
                GRID + "PORO\n 4*0.2 /\n",
                keywords=[k for k in DEFAULT_KEYWORDS if k.name != "PORO"],
            )
            assert deck.get_shared("PORO") is None
            deck.add_keywords(PORO)
            assert deck.get_shared("PORO") is not None

        def test_a_dimension_change_drops_everything(self) -> None:
            deck = DeckFile(GRID + "PORO\n 4*0.2 /\n")
            before = deck.get_shared("PORO")
            deck.add_keywords(*[k for k in deck._registry.values() if k.name == "SPECGRID"])
            assert deck.get_shared("PORO") is not before

    def test_satfunc_reads_each_keyword_once_however_many_regions(self) -> None:
        deck = three_region_deck()
        with GetCounter() as counter:
            satfunc = SatFunc.from_deck(deck)
        assert len(satfunc) == 3
        assert counter.counts["SWOF"] == 1 and counter.counts["SGOF"] == 1

    def test_satfunc_result_is_unchanged_by_sharing(self) -> None:
        shared = SatFunc.from_deck(three_region_deck())
        with mock.patch.object(DeckFile, "get_shared", lambda self, k, /: self.get(k)):
            fresh = SatFunc.from_deck(three_region_deck())
        assert shared.tables.keys() == fresh.tables.keys()
        for satnum in shared.tables:
            a = shared.tables[satnum].relative_permeability
            b = fresh.tables[satnum].relative_permeability
            for system in ("oil_water_table", "gas_oil_table"):
                table_a, table_b = getattr(a, system), getattr(b, system)
                assert (table_a.reference_saturation == table_b.reference_saturation).all()
                assert (
                    table_a.wetting_phase_relative_permeability
                    == table_b.wetting_phase_relative_permeability
                ).all()

    def test_a_full_case_reads_each_record_keyword_once_and_never_alters_shared_records(
        self,
    ) -> None:
        deck = spe1_with_two_aquifers()
        with GetCounter() as counter:
            case = load_case(deck, temperature=200.0)
        assert len(case.model.boundary_conditions.aquifers.initial_pressures) == 2

        for keyword in (
            "WELSPECS",
            "COMPDAT",
            "WCONPROD",
            "WCONINJE",
            "SWOF",
            "SGOF",
            "AQUCT",
            "AQUANCON",
        ):
            assert counter.counts[keyword] == 1, keyword

        # A loader that changed a shared record would make it differ from a fresh parse
        assert deck._shared, "nothing was shared"
        for keyword, value in deck._shared.items():
            assert value == deck.get(keyword), keyword


class TestWellNamePatterns:
    """A well keyword whose name is a pattern stands for every well the pattern fits."""

    @staticmethod
    def spe1_with_producer_pattern(pattern: str) -> DeckFile:
        text = (DATA_DIR / "spe1" / "SPE1CASE1.DATA").read_text(encoding="utf-8")
        assert "'PROD' 'OPEN'" in text
        return DeckFile(
            text.replace("'PROD' 'OPEN'", f"'{pattern}' 'OPEN'", 1),
            unit_system=UnitSystem.FIELD,
        )

    @pytest.mark.parametrize(
        ("pattern", "fitted"),
        [("PRO*", {"PROD"}), ("P???", {"PROD"}), ("*", {"INJ", "PROD"})],
    )
    def test_a_pattern_becomes_a_record_for_each_well_it_fits(
        self, pattern: str, fitted: set[str]
    ) -> None:
        deck = self.spe1_with_producer_pattern(pattern)
        names = [record["well"] for record in deck.get_shared("WCONPROD")]
        assert sorted(names) == sorted(fitted)

    def test_a_plain_name_is_left_alone(self) -> None:
        deck = DeckFile(
            DATA_DIR / "spe1" / "SPE1CASE1.DATA", encoding="utf-8", unit_system=UnitSystem.FIELD
        )
        assert [record["well"] for record in deck.get_shared("WCONPROD")] == ["PROD"]

    def test_a_pattern_that_fits_no_well_is_dropped(self) -> None:
        deck = self.spe1_with_producer_pattern("NOSUCH*")
        assert deck.get_shared("WCONPROD") is None


class TestSourcePath:
    def test_a_deck_read_from_a_file_keeps_its_absolute_path_and_encoding(self) -> None:
        deck = DeckFile(
            DATA_DIR / "spe1" / "SPE1CASE1.DATA", encoding="utf-8", unit_system=UnitSystem.FIELD
        )
        assert deck.path == (DATA_DIR / "spe1" / "SPE1CASE1.DATA").resolve()
        assert deck.encoding == "utf-8"

    def test_a_path_given_as_text_is_found_too(self) -> None:
        deck = DeckFile(
            str(DATA_DIR / "spe1" / "SPE1CASE1.DATA"),
            encoding="utf-8",
            unit_system=UnitSystem.FIELD,
        )
        assert deck.path == (DATA_DIR / "spe1" / "SPE1CASE1.DATA").resolve()

    def test_a_deck_from_text_has_no_path(self) -> None:
        text = (DATA_DIR / "spe1" / "SPE1CASE1.DATA").read_text()
        assert DeckFile(text, unit_system=UnitSystem.FIELD).path is None
        assert DeckFile.from_text(text, unit_system=UnitSystem.FIELD).path is None


class TestGridDimensions:
    """The grid a deck declares is checked before any array is allocated."""

    @pytest.mark.parametrize("keyword", ["SPECGRID", "DIMENS"])
    @pytest.mark.parametrize(
        "extents",
        ["-5 -5 4", "0 5 5", "5 0 5", "5 5 0", "-1 1 1", "5 5 -5", "2147483647 2147483647 2"],
    )
    def test_an_extent_below_one_is_refused_whatever_the_product(
        self, keyword: str, extents: str
    ) -> None:
        with pytest.raises(DeckParseError, match=r"at least 1|more than"):
            DeckFile.from_text(f"METRIC\n{keyword}\n {extents} /\n")

    def test_a_grid_at_the_limit_is_accepted(self) -> None:
        deck = DeckFile.from_text("METRIC\nSPECGRID\n 10 10 10 1 F /\n", maximum_grid_cells=1000)
        assert deck.dimensions is not None
        assert deck.dimensions.n_cells == 1000

    def test_a_grid_over_the_limit_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match="1,000 cells"):
            DeckFile.from_text("METRIC\nSPECGRID\n 10 10 11 1 F /\n", maximum_grid_cells=1000)

    def test_a_grid_over_the_default_limit_is_accepted_when_the_limit_is_raised(self) -> None:
        deck = DeckFile.from_text(
            "METRIC\nSPECGRID\n 1000 1000 101 1 F /\n", maximum_grid_cells=200_000_000
        )
        assert deck.dimensions is not None
        assert deck.dimensions.n_cells == 101_000_000

    def test_a_grid_over_the_default_limit_is_refused_by_default(self) -> None:
        with pytest.raises(DeckParseError, match="100,000,000 cells"):
            DeckFile.from_text("METRIC\nSPECGRID\n 1000 1000 101 1 F /\n")

    @pytest.mark.parametrize("maximum", [0, -1])
    def test_a_limit_below_one_is_refused(self, maximum: int) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            DeckFile.from_text(GRID, maximum_grid_cells=maximum)
