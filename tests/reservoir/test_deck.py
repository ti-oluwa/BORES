"""Tests for `bores.reservoir.deck`."""

import typing
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bores.blackoil.compile import CompiledBlackOilModel
from bores.deck import DeckFile
from bores.deck import keywords as k
from bores.deck.core import DeckParseError
from bores.deck.keywords.base import FlagKeyword, RepeatedRecordKeyword, ScheduledRecordKeyword
from bores.errors import SummaryError
from bores.reservoir import summary as reservoir_summary
from bores.reservoir.deck import (
    AQUIFER_SUMMARY_VECTORS,
    BLOCK_SUMMARY_VECTORS,
    FIELD_SUMMARY_VECTORS,
    REGION_FLOW_SUMMARY_VECTORS,
    REGION_SUMMARY_VECTORS,
    get_fluid_in_place_regions,
    load_summary_quantities,
)
from bores.schedule.base import Schedule
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.deck import load_summary_schedule
from bores.types import Number, UnitSystem
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from tests.factories import SPE1_DECK


def summary_deck(tmp_path: Path) -> DeckFile:
    from bores.deck.file import DeckFile

    path = tmp_path / "case.DATA"
    path.write_text(
        "RUNSPEC\nDIMENS\n 2 2 1 /\nFIELD\nSUMMARY\nFOIP\nFOPR\nTIMESTEP\n"
        "SCHEDULE\nTSTEP\n 10 20 /\n"
    )
    return DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)


def recorded_keys(schedule: Schedule) -> set[str]:
    keys = set()
    for item in schedule.items:
        keys |= {quantity.key for quantity in item.action.quantities}
    return keys


HEADER = "RUNSPEC\nFIELD\nSPECGRID\n 10 10 3 1 F /\n"


def parse(
    body: str, keyword: FlagKeyword | RepeatedRecordKeyword | ScheduledRecordKeyword | str
) -> typing.Any:
    return DeckFile(HEADER + body, encoding="utf-8").get(keyword)


@pytest.fixture(scope="module")
def spe1() -> tuple[DeckFile, CompiledBlackOilModel, SimpleNamespace]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deck = DeckFile(SPE1_DECK, encoding="utf-8")
        wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        case = SimulationCase.from_deck(
            deck,
            tubing_performance=wellbore,
            temperature=200.0,
            salinity=np.full(300, 30000.0),
        )
        workspace = case.build_workspace()

    return deck, case.model, SimpleNamespace(extra={"workspace": workspace})


def test_deck_requests_become_vectors(tmp_path: Path) -> None:
    from bores.deck.file import DeckFile
    from bores.reservoir.deck import load_summary_quantities as load_reservoir
    from bores.timestep.deck import load_summary_quantities as load_timestep

    path = tmp_path / "case.DATA"
    path.write_text(
        "RUNSPEC\nDIMENS\n 2 2 1 /\nFIELD\nSUMMARY\nFOIP\nFPR\nRPR\n 1 /\nBPORV\n 2 1 1 /\n"
        "TIMESTEP\nNEWTON\nSCHEDULE\nTSTEP\n 10 /\n"
    )
    deck = DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)

    assert {q.key for q in load_reservoir(deck)} == {"FPR", "FOIP", "RPR:1", "BPORV:2,1,1"}
    assert [q.key for q in load_timestep(deck)] == ["TIMESTEP", "NEWTON"]


def test_each_module_schedules_only_its_own_vectors(tmp_path: Path) -> None:
    from bores.reservoir.deck import load_summary_schedule as load_reservoir
    from bores.simulation.case.deck import load_summary_schedule as load_all
    from bores.timestep.deck import load_summary_schedule as load_timestep
    from bores.wells.deck import load_summary_schedule as load_wells

    deck = summary_deck(tmp_path)
    assert recorded_keys(load_reservoir(deck)) == {"FOIP"}
    assert recorded_keys(load_wells(deck)) == {"FOPR"}
    assert recorded_keys(load_timestep(deck)) == {"TIMESTEP"}
    assert recorded_keys(load_all(deck)) == {"FOIP", "FOPR", "TIMESTEP"}
    assert len(load_reservoir(deck).items) == 2


def test_summary_schedule_skips_report_times_already_passed(tmp_path: Path) -> None:
    from bores.reservoir.deck import load_summary_schedule as load_reservoir

    deck = summary_deck(tmp_path)
    assert len(load_reservoir(deck, compiled_at=10.0).items) == 1


def test_a_module_with_no_requested_vectors_gives_an_empty_schedule(tmp_path: Path) -> None:
    from bores.deck.file import DeckFile
    from bores.reservoir.deck import load_summary_schedule as load_reservoir

    path = tmp_path / "none.DATA"
    path.write_text("RUNSPEC\nFIELD\nSUMMARY\nFOPR\nSCHEDULE\nTSTEP\n 10 /\n")
    deck = DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)
    assert load_reservoir(deck).items == ()


class TestBlockSummaryKeywords:
    """Deck support for `INIT`, `DRSDT`, `DRVDT` and the `B*` block summary vectors."""

    @pytest.mark.parametrize("mnemonic", sorted(BLOCK_SUMMARY_VECTORS))
    def test_every_block_mnemonic_parses_cells(self, mnemonic: str) -> None:
        cells = parse(f"{mnemonic}\n1 1 1 /\n10 10 3 /\n/\n", mnemonic)
        assert cells == [{"i": 1, "j": 1, "k": 1}, {"i": 10, "j": 10, "k": 3}]

    def test_block_cells_repeat_across_lines_and_blocks(self) -> None:
        assert parse("BPR\n1 1 1 /\n2 2 2 /\n/\nBPR\n3 3 3 /\n/\n", k.BPR) == [
            {"i": 1, "j": 1, "k": 1},
            {"i": 2, "j": 2, "k": 2},
            {"i": 3, "j": 3, "k": 3},
        ]

    def test_a_second_cell_on_the_same_line_is_ignored_as_eclipse_does_with_a_warning(
        self,
    ) -> None:
        # Whatever follows a record's closing `/` on its line is a note to Eclipse and to OPM, so a
        # second cell written there is not read. Silently dropping it would be worse, so it is said.
        with pytest.warns(UserWarning, match="'2 2 2 /' looks like another record"):
            cells = parse("BPR\n1 1 1 / 2 2 2 /\n/\n", k.BPR)
        assert cells == [{"i": 1, "j": 1, "k": 1}]

    def test_block_cell_missing_an_index_is_rejected(self) -> None:
        with pytest.raises(DeckParseError):
            parse("BPR\n1 1 /\n/\n", k.BPR)

    def test_block_keyword_with_no_cells_reads_as_absent(self) -> None:
        assert parse("BPR\n/\n", k.BPR) is None

    def test_init_is_a_flag(self) -> None:
        assert parse("INIT\nPORO\n300*0.2 /\n", k.INIT) is True
        assert parse("PORO\n300*0.2 /\n", k.INIT) is None

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("0 /", (0.0, "ALL")),
            ("0 ALL /", (0.0, "ALL")),
            ("0.5 free /", (0.5, "FREE")),
            ("0.5 'FREE' /", (0.5, "FREE")),
            ("0.5 1* /", (0.5, "ALL")),
            ("1e-4 /", (1e-4, "ALL")),
        ],
    )
    def test_drsdt_variants(self, body: str, expected: tuple[Number, str]) -> None:
        (record,) = parse(f"DRSDT\n {body}\n", k.DRSDT)
        assert (record["max_rate"], record["option"]) == expected

    def test_drsdt_rejects_bad_option_and_defaulted_rate(self) -> None:
        with pytest.raises(DeckParseError):
            parse("DRSDT\n 0 BAD /\n", k.DRSDT)
        with pytest.raises(DeckParseError):
            parse("DRSDT\n 1* ALL /\n", k.DRSDT)

    def test_drsdt_and_drvdt_are_stamped_with_their_schedule_time(self) -> None:
        records = parse(
            "START\n 1 JAN 2020 /\nDRSDT\n 0 /\nDATES\n 1 FEB 2020 /\n/\nDRSDT\n 0.2 FREE /\nDRVDT\n 0 /\n",
            k.DRSDT,
        )
        assert [(r["max_rate"], r["option"], r["schedule_time"]) for r in records] == [
            (0.0, "ALL", 0.0),
            (0.2, "FREE", 31.0),
        ]
        assert parse("DRVDT\n 0 /\n", k.DRVDT) == [{"max_rate": 0.0, "schedule_time": 0.0}]

    def test_summary_loader_places_block_vectors_and_dedupes(self) -> None:
        deck = DeckFile(
            HEADER
            + "SUMMARY\nBPR\n1 1 1 /\n1 1 1 /\n/\nBPRESSUR\n1 1 1 /\n2 1 1 /\n/\nBGSAT\n10 10 3 /\n/\n"
            + "SCHEDULE\nTSTEP\n 1 /\n",
            encoding="utf-8",
        )
        (item,) = load_summary_schedule(deck)
        assert [quantity.key for quantity in item.action.quantities] == [
            "BPR:1,1,1",
            "BPRESSUR:1,1,1",
            "BPRESSUR:2,1,1",
            "BGSAT:10,10,3",
        ]

    def test_summary_loader_rejects_cells_outside_the_grid(self) -> None:
        deck = DeckFile(
            "RUNSPEC\nFIELD\nSPECGRID\n 2 2 2 1 F /\nSUMMARY\nBPR\n3 1 1 /\n/\nSCHEDULE\nTSTEP\n 1 /\n",
            encoding="utf-8",
        )
        with pytest.raises(DeckParseError, match="outside"):
            load_summary_schedule(deck)

    @pytest.mark.integration
    def test_spe1_deck_keywords(
        self, spe1: tuple[DeckFile, CompiledBlackOilModel, SimpleNamespace]
    ) -> None:
        deck, _, _ = spe1
        assert deck.get(k.INIT) is True
        assert deck.get(k.RPTSCHED) == [
            {
                "mnemonics": {"PRES": None, "SGAS": None, "RS": None, "WELLS": None},
                "flags": [],
                "schedule_time": 0.0,
            }
        ]
        assert deck.get(k.RPTRST) == [
            {"mnemonics": {"BASIC": 1}, "flags": [], "schedule_time": 0.0}
        ]
        assert deck.get(k.DRSDT) == [{"max_rate": 0.0, "option": "ALL", "schedule_time": 0.0}]

    @pytest.mark.integration
    def test_spe1_block_vectors_report_the_initial_state(
        self, spe1: tuple[DeckFile, CompiledBlackOilModel, SimpleNamespace]
    ) -> None:
        deck, model, context = spe1
        quantities = {
            quantity.key: quantity
            for quantity in load_summary_schedule(deck).items[0].action.quantities
            if quantity.key.startswith("B")
        }
        assert len(quantities) == 2 + 9
        assert quantities["BPR:10,10,3"](model, context) == pytest.approx(4800.0)
        assert 4700.0 < quantities["BPR:1,1,1"](model, context) < 4800.0
        # SPE1 starts undersaturated, so there is no free gas anywhere.
        assert all(
            quantity(model, context) == 0.0
            for key, quantity in quantities.items()
            if "BGSAT" in key
        )

        cell = {"i": 9, "j": 9, "k": 2}
        assert reservoir_summary.BlockWaterSaturation(**cell)(model, context) == pytest.approx(
            0.12
        )
        assert reservoir_summary.BlockOilSaturation(**cell)(model, context) == pytest.approx(0.88)
        assert reservoir_summary.BlockGasOilRatio(**cell)(model, context) == pytest.approx(1270.0)
        assert reservoir_summary.BlockVaporizedOilGasRatio(**cell)(model, context) == 0.0
        assert reservoir_summary.BlockOilRelativePermeability(**cell)(
            model, context
        ) == pytest.approx(1.0)
        assert reservoir_summary.BlockGasRelativePermeability(**cell)(model, context) == 0.0
        assert reservoir_summary.BlockWaterRelativePermeability(**cell)(model, context) == 0.0
        assert issubclass(reservoir_summary.BPRESSUR, reservoir_summary.BPR)

    @pytest.mark.integration
    def test_block_vector_outside_the_grid_raises(
        self, spe1: tuple[DeckFile, CompiledBlackOilModel, SimpleNamespace]
    ) -> None:
        _, model, context = spe1
        with pytest.raises(SummaryError, match="outside"):
            reservoir_summary.BlockPressure(i=10, j=0, k=0)(model, context)


class TestFluidInPlaceRegions:
    """A region vector with no region list covers every numbered region."""

    def test_cells_numbered_zero_are_not_a_region(self) -> None:
        deck = SimpleNamespace(get=lambda name: np.array([0, 2, 1, 0, 2]))

        assert get_fluid_in_place_regions(typing.cast("DeckFile", deck)) == [1, 2]


class TestLoadSummaryQuantities:
    """The `SUMMARY` section's field, region and block mnemonics become the matching vectors."""

    def load(self, summary: str, *, grid: str = "4 4 1", props: str = "") -> list[typing.Any]:
        deck = DeckFile(
            f"RUNSPEC\nFIELD\nSPECGRID\n {grid} 1 F /\n{props}SUMMARY\n{summary}"
            "SCHEDULE\nTSTEP\n 1 /\n",
            encoding="utf-8",
        )
        return load_summary_quantities(deck)

    @pytest.mark.parametrize("mnemonic", sorted(FIELD_SUMMARY_VECTORS))
    def test_a_field_mnemonic_requests_the_vector_it_names(self, mnemonic: str) -> None:
        (quantity,) = self.load(f"{mnemonic}\n")
        assert type(quantity) is FIELD_SUMMARY_VECTORS[mnemonic]
        assert quantity.key == mnemonic

    @pytest.mark.parametrize("mnemonic", sorted(REGION_SUMMARY_VECTORS))
    def test_a_region_mnemonic_requests_each_listed_region(self, mnemonic: str) -> None:
        quantities = self.load(f"{mnemonic}\n 2 3 /\n")
        assert [type(quantity) for quantity in quantities] == [
            REGION_SUMMARY_VECTORS[mnemonic]
        ] * 2
        assert [quantity.key for quantity in quantities] == [f"{mnemonic}:2", f"{mnemonic}:3"]

    @pytest.mark.parametrize("mnemonic", sorted(REGION_SUMMARY_VECTORS))
    def test_a_region_mnemonic_without_a_list_requests_the_fipnum_regions(
        self, mnemonic: str
    ) -> None:
        quantities = self.load(
            f"{mnemonic}\n", props="FIPNUM\n 1 1 2 2 3 3 3 3 1 1 1 1 2 2 2 2 /\n"
        )
        assert [quantity.key for quantity in quantities] == [f"{mnemonic}:{n}" for n in (1, 2, 3)]

    @pytest.mark.parametrize("mnemonic", sorted(REGION_SUMMARY_VECTORS))
    def test_a_region_mnemonic_without_fipnum_requests_region_one(self, mnemonic: str) -> None:
        assert [quantity.key for quantity in self.load(f"{mnemonic}\n")] == [f"{mnemonic}:1"]

    @pytest.mark.parametrize("mnemonic", sorted(REGION_FLOW_SUMMARY_VECTORS))
    def test_a_region_flow_mnemonic_requests_each_listed_pair_once(self, mnemonic: str) -> None:
        quantities = self.load(f"{mnemonic}\n 1 2 /\n 2 1 /\n 1 2 /\n/\n")
        assert [type(quantity) for quantity in quantities] == [
            REGION_FLOW_SUMMARY_VECTORS[mnemonic]
        ] * 2
        assert [quantity.key for quantity in quantities] == [f"{mnemonic}:1-2", f"{mnemonic}:2-1"]

    def test_a_region_flow_pair_numbered_below_one_is_rejected(self) -> None:
        with pytest.raises(DeckParseError, match="numbered from 1"):
            self.load("ROFR\n 0 2 /\n/\n")

    def test_a_region_flow_mnemonic_without_pairs_requests_nothing(self) -> None:
        assert self.load("ROFR\n/\n") == []

    @pytest.mark.parametrize("mnemonic", sorted(BLOCK_SUMMARY_VECTORS))
    def test_a_block_mnemonic_requests_each_listed_cell(self, mnemonic: str) -> None:
        quantities = self.load(f"{mnemonic}\n 1 1 1 /\n 4 3 1 /\n/\n")
        assert [type(quantity) for quantity in quantities] == [BLOCK_SUMMARY_VECTORS[mnemonic]] * 2
        assert [(q.i, q.j, q.k) for q in quantities] == [(0, 0, 0), (3, 2, 0)]

    @pytest.mark.parametrize("mnemonic", sorted(BLOCK_SUMMARY_VECTORS))
    def test_a_block_cell_outside_the_grid_is_rejected(self, mnemonic: str) -> None:
        with pytest.raises(DeckParseError, match="outside"):
            self.load(f"{mnemonic}\n 5 1 1 /\n/\n")

    @pytest.mark.parametrize(
        ("alternative", "mnemonic"),
        [("BPRESSUR", "BPR"), ("BSGAS", "BGSAT"), ("BSOIL", "BOSAT"), ("BSWAT", "BWSAT")],
    )
    def test_the_alternative_spellings_read_the_same_vector_under_their_own_name(
        self, alternative: str, mnemonic: str
    ) -> None:
        assert issubclass(BLOCK_SUMMARY_VECTORS[alternative], BLOCK_SUMMARY_VECTORS[mnemonic])
        (quantity,) = self.load(f"{alternative}\n 2 2 1 /\n/\n")
        assert quantity.key == f"{alternative}:2,2,1"

    def test_block_vectors_need_the_grid_dimensions(self) -> None:
        deck = DeckFile("RUNSPEC\nFIELD\nSUMMARY\nBPR\n 1 1 1 /\n/\nSCHEDULE\nTSTEP\n 1 /\n")
        with pytest.raises(DeckParseError, match="grid dimensions"):
            load_summary_quantities(deck)

    def test_the_order_is_field_then_region_then_block(self) -> None:
        keys = [q.key for q in self.load("BPR\n 1 1 1 /\n/\nROIP\n 1 /\nFPR\n")]
        assert keys == ["FPR", "ROIP:1", "BPR:1,1,1"]

    def test_a_deck_that_requests_none_gives_none(self) -> None:
        assert self.load("FOPR\nNEWTON\n") == []


class TestAquiferSummaryKeywords:
    """`ANQT`, `ANQR` and `ANQP` become one vector per numerical aquifer."""

    AQUNUM = "AQUNUM\n 1 1 1 1 1.0e6 1.0e4 /\n 2 2 1 1 1.0e6 1.0e4 /\n/\n"

    def load(self, summary: str, *, aquifers: str = AQUNUM, **kwargs: typing.Any) -> list:
        deck = DeckFile(
            f"RUNSPEC\nFIELD\nSPECGRID\n 4 4 1 1 F /\nGRID\n{aquifers}SUMMARY\n{summary}"
            "SCHEDULE\nTSTEP\n 1 /\n",
            encoding="utf-8",
        )
        return load_summary_quantities(deck, **kwargs)

    @pytest.mark.parametrize("mnemonic", sorted(AQUIFER_SUMMARY_VECTORS))
    def test_a_mnemonic_requests_each_listed_aquifer(self, mnemonic: str) -> None:
        quantities = self.load(f"{mnemonic}\n 2 /\n")
        assert [type(quantity) for quantity in quantities] == [AQUIFER_SUMMARY_VECTORS[mnemonic]]
        assert [quantity.key for quantity in quantities] == [f"{mnemonic}:2"]

    @pytest.mark.parametrize("mnemonic", sorted(AQUIFER_SUMMARY_VECTORS))
    def test_a_mnemonic_without_a_list_requests_every_aqunum_aquifer(self, mnemonic: str) -> None:
        assert [quantity.key for quantity in self.load(f"{mnemonic}\n/\n")] == [
            f"{mnemonic}:1",
            f"{mnemonic}:2",
        ]

    def test_a_vector_is_measured_from_the_water_its_aquifer_started_with(self) -> None:
        quantities = self.load("ANQT\n/\n", aquifer_water={1: 5.0, 2: 7.0})
        assert [quantity.initial_water_volume for quantity in quantities] == [5.0, 7.0]

    def test_nothing_is_requested_without_the_keyword(self) -> None:
        assert self.load("FOIP\n") != [] and not any(
            isinstance(quantity, reservoir_summary.AquiferVector)
            for quantity in self.load("FOIP\n")
        )
