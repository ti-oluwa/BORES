"""Tests for `bores.deck.keywords.base`: keyword registry and alignment with OPM."""

import datetime
import typing
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from bores.deck import DEFAULT_KEYWORDS, DeckFile, tvdpf, tvdpf_tracer
from bores.deck.core import DeckParseError
from bores.deck.keywords import base as keywords_base
from bores.deck.keywords.base import (
    Field,
    FlagKeyword,
    RepeatedRecordKeyword,
    ScheduledRecordKeyword,
    TableKeyword,
    expand_well_patterns,
    timedelta_to_timeunit,
)
from bores.deck.keywords.runspec import TitleKeyword
from bores.deck.keywords.summary import SummaryVectorKeyword

# A stretch of the Norne deck, exactly as it is written there.


def make(body: str) -> DeckFile:
    return DeckFile("METRIC\n" + body + "\n")


def read(body: str, keyword: str) -> typing.Any:
    return DeckFile("METRIC\n" + body).get(keyword)


# --- positions and defaults confirmed against OPM's keyword definitions -----------------------

NORNE_SNIPPET = """GDORIENT
INC INC INC DOWN LEFT / support this keyword

ENDSCALE
NODIR   REVERS /

SATOPTS
HYSTER  /

EQLOPTS
 'THPRES'  /   no fine equilibration if swatinit is being used

VFPIDIMS
 30    20   20 /

VFPPDIMS
 19  10  10  10  0  50 /

FAULTDIM
10000 /

PIMTDIMS
1  51 /

NSTACK
 30 /

UNIFIN
UNIFOUT

--FMTOUT
--FMTIN

NEWTRAN

-- Ask for an EGRID file; no .GRID output.
GRIDFILE
  0  1 /

MESSAGES
 8*10000  20000 10000 1000 1* /

NOECHO

MINPV
  500 /

TRACER
SEA  WAT  /
HTO  WAT  /
S36  WAT  /
2FB  WAT  /
4FB  WAT  /
DFB  WAT  /
TFB  WAT  /
/

SCALECRS
YES /

COPY
  SWL SWCR /
  SWL SGU  /
/


ADD
SWCR   0.08  1 46 1 112 1 22  /
/

-- SGU = 1 - SWL
MULTIPLY
SGU  -1  1 46 1 112 1 22  /
/

ADD
SGU   1  1 46 1 112 1 22  /
/

EQUALS
SGL   0.0  1 46 1 112 1 22  /
SGCR  0.03 1 46 1 112 1 22  /
SOWCR 0.13 1 46 1 112 1 22  /
SOGCR 0.07 1 46 1 112 1 22  /
SWU   1.0  1 46 1 112 1 22  /
/

-- Hysteresis input
EHYSTR
   0.1   0  0.1 1* KR /

EQUALS
ISGCR 0.22 1 46 1 112  1  22 /
/

RPTPROPS
1 1 1 5*0 0 /

RPTRST
BASIC=2 KRO KRW KRG /

RPTSOL

FIP=3  SWAT / 

-- initialise injected tracers to zero
TVDPFSEA
1000   0.0
5000   0.0 /
TVDPFHTO
1000   0.0
5000   0.0 /
TVDPFS36
1000   0.0
5000   0.0 /
TVDPF2FB
1000   0.0
5000   0.0 /
TVDPF4FB
1000   0.0
5000   0.0 /
TVDPFDFB
1000   0.0
5000   0.0 /
TVDPFTFB
1000   0.0
5000   0.0 /

-------------------------------------------------------------------------------

SUMMARY

NEWTON
MLINEARS


TUNING
1 10  0.1  0.15  3  0.3  0.3  1.20  /
5*   0.1   0.0001   0.02  0.02  /
2* 40 1* 15 /
/

-- only possible for ECL 2006.2+ version
ZIPPY2
'SIM=4.2' 'MINSTEP=1E-6' /
"""

NX, NY, NZ = 46, 112, 22


def norne_deck(**kwargs: bool) -> DeckFile:
    # `SWL` is set elsewhere in the Norne deck. The snippet copies it, so it is given here.
    header = f"METRIC\nSPECGRID\n {NX} {NY} {NZ} 1 F /\nSWL\n {NX * NY * NZ}*0.2 /\n"
    return DeckFile(header + NORNE_SNIPPET, **kwargs)


def make_norne_keywords(
    body: str,
    grid: str = "3 1 1",
    **kwargs: bool
    | frozenset[
        FlagKeyword
        | RepeatedRecordKeyword
        | ScheduledRecordKeyword
        | SummaryVectorKeyword
        | TableKeyword
        | TitleKeyword
    ],
) -> DeckFile:
    return DeckFile(f"METRIC\nSPECGRID\n {grid} 1 F /\n{body}", **kwargs)


def captured(
    function: Callable[..., typing.Any],
) -> tuple[DeckFile, list] | tuple[list[dict], list[str]] | tuple[list[str], list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    return result, [str(w.message) for w in caught]


# --- the Norne snippet -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def norne() -> DeckFile:
    return norne_deck()


class TestKeywordVetting:
    """Every registered keyword is vetted against its definition."""

    def test_commented_include_is_not_followed(self, tmp_path: Path) -> None:
        (tmp_path / "main.DATA").write_text("METRIC\n-- INCLUDE 'missing.inc' /\nOIL\n")
        deck_file = DeckFile(tmp_path / "main.DATA")
        assert deck_file.get("OIL") is True

    def test_title_that_looks_like_a_keyword_is_kept(self) -> None:
        deck_file = make("TITLE\nSPE1\nOIL")
        assert deck_file.get("TITLE") == "SPE1"
        assert deck_file.get("OIL") is True

    def test_bare_repeat_in_array_is_dropped_with_warning(self) -> None:
        deck_file = make("SPECGRID\n2 1 1 /\nPORO\n2*0.3 1* /")
        with pytest.warns(UserWarning, match="bare 'N\\*'"):
            poro = deck_file.get("PORO")
        assert poro.tolist() == [0.3, 0.3]

    def test_equals_with_defaulted_box_bounds_keeps_ambient_box(self) -> None:
        deck_file = make(
            "SPECGRID\n2 2 1 /\nPORO\n4*0.1 /\nEQUALS\n'PORO' 0.5 2 2 1* 1* 1* 1* /\n/"
        )
        assert deck_file.get("PORO").tolist() == [0.1, 0.5, 0.1, 0.5]

    def test_wecon_reads_min_gas_rate_before_water_cut(self) -> None:
        deck_file = make("WECON\n'W1' 10 20 0.9 1* 1* NONE NO /\n/")
        (record,) = deck_file.get("WECON")
        assert record["min_oil_rate"] == 10
        assert record["min_gas_rate"] == 20
        assert record["max_water_cut"] == pytest.approx(0.9)
        assert record["max_gor"] is None
        assert record["workover_action"] == "NONE"

    def test_welspecs_defaults_and_aliases(self) -> None:
        deck_file = make("WELSPECS\n'W1' 'G' 1 1 1* WAT /\n'W2' 'G' 1 1 1* LIQ /\n/")
        first, second = deck_file.get("WELSPECS")
        assert first["phase"] == "WATER"
        assert second["phase"] == "LIQ"
        assert first["enable_crossflow"] is True

    def test_welspecs_rejects_unknown_phase(self) -> None:
        with pytest.raises(DeckParseError):
            make("WELSPECS\n'W1' 'G' 1 1 1* LIO /\n/").get("WELSPECS")

    def test_saturation_table_rejects_values_outside_unit_interval(self) -> None:
        deck_file = make("SWOF\n0.2 0 1 0 /\n1.4 1 0 0 /\n/")
        with pytest.raises(DeckParseError):
            deck_file.get("SWOF")

    def test_saturation_table_accepts_round_off(self) -> None:
        deck_file = make("SWOF\n0.2 0 1.0000000001 0 /\n1 1 0 0 /\n/")
        assert len(deck_file.get("SWOF")[0]) == 2

    def test_fault_face_accepts_ijk_spellings(self) -> None:
        deck_file = make("FAULTS\n'F' 1 1 1 2 1 2 I /\n'G' 1 1 1 2 1 2 K- /\n/")
        first, second = deck_file.get("FAULTS")
        assert (first["face"], second["face"]) == ("X", "Z-")

    def test_pinch_follows_eclipse_item_order(self) -> None:
        deck_file = make("PINCH\n0.001 NOGAP 5 ALL ALL /")
        record = deck_file.get("PINCH")
        assert record["gap_mode"] == "NOGAP"
        assert record["max_empty_gap"] == 5
        assert record["pinchout_option"] == "ALL"
        assert record["multz_option"] == "ALL"
        assert "composition_option" not in record

    def test_gridunit_validates_unit(self) -> None:
        assert make("GRIDUNIT\n'METRES' /").get("GRIDUNIT")["unit"] == "METRES"
        with pytest.raises(DeckParseError):
            make("GRIDUNIT\n'YARDS' /").get("GRIDUNIT")

    def test_wpave_uses_eclipse_items(self) -> None:
        # The depth correction is the third item and the connections flag the fourth, as in OPM's
        # definition and in Norne (`WPAVE 1* 0.000 'WELL' 'ALL' /`).
        record = make("WPAVE\n0.5 1 RES ALL /").get("WPAVE")
        assert (record["connections"], record["depth_correction"]) == ("ALL", "RES")

    def test_summary_vector_requested_twice_is_joined(self) -> None:
        deck_file = make("WOPR\n'A' /\nWOPR\n'B' /")
        assert deck_file.get("WOPR") == ["A", "B"]
        assert make("WOPR\n'A' /\nWOPR\n/").get("WOPR") == []

    def test_date_difference_in_each_time_unit(self) -> None:
        delta = datetime.date(2020, 1, 3) - datetime.date(2020, 1, 1)
        assert timedelta_to_timeunit(delta, "days") == 2
        assert timedelta_to_timeunit(delta, "hours") == 48
        assert timedelta_to_timeunit(delta, "seconds") == 2 * 86400

    def test_tokenize_fast_path_matches_quoted_path(self) -> None:
        from bores.deck.core import tokenize

        assert tokenize("3*1.5 2") == ["1.5", "1.5", "1.5", "2"]
        assert tokenize("2*'A B' C") == ["A B", "A B", "C"]
        assert np.allclose([float(t) for t in tokenize("1 2")], [1, 2])

    def test_welopen_and_wpimult_use_single_k_and_completion_range(self) -> None:
        welopen = make("WELOPEN\n'W1' SHUT 2 3 4 1 5 /\n/").get("WELOPEN")[0]
        assert (welopen["i"], welopen["j"], welopen["k"]) == (2, 3, 4)
        assert (welopen["c1"], welopen["c2"]) == (1, 5)
        wpimult = make("WPIMULT\n'W1' 0.5 2 3 4 1 5 /\n/").get("WPIMULT")[0]
        assert (wpimult["k"], wpimult["c1"], wpimult["c2"]) == (4, 1, 5)

    def test_connection_layer_rejects_completion_numbers(self) -> None:
        from bores.errors import NotSupportedError
        from bores.wells.deck import connection_layers

        assert connection_layers({"well": "W1", "k": 3}, keyword="WELOPEN") == (3, 3)
        with pytest.raises(NotSupportedError):
            connection_layers({"well": "W1", "k": 0, "c1": 2, "c2": 2}, keyword="WELOPEN")

    def test_wconinjh_control_mode_is_item_twelve(self) -> None:
        deck_file = make("WCONINJH\n'I1' WATER OPEN 500 1* 1* 1* 1* 1* 1* 1* BHP /\n/")
        (record,) = deck_file.get("WCONINJH")
        assert record["control_mode"] == "BHP"
        assert record["rate"] == pytest.approx(500)

    def test_wconhist_control_mode_cannot_be_defaulted(self) -> None:
        with pytest.raises(DeckParseError):
            make("WCONHIST\n'P1' OPEN 1* 100 /\n/").get("WCONHIST")

    def test_wtest_reason_and_extra_items(self) -> None:
        (record,) = make("WTEST\n'P1' 30 PEGDC 3 5 /\n/").get("WTEST")
        assert (record["reason"], record["test_count"]) == ("PEGDC", 3)
        assert make("WTEST\n'P1' 30 /\n/").get("WTEST")[0]["reason"] == ""

    def test_gravity_regions_and_defaults(self) -> None:
        first, second = make("GRAVITY\n35 1.02 0.8 /\n30 /\n/").get("GRAVITY")
        assert first["gas_specific_gravity"] == pytest.approx(0.8)
        assert second["water_specific_gravity"] == pytest.approx(1.0)
        assert second["gas_specific_gravity"] == pytest.approx(0.7773)

    def test_ehystr_options(self) -> None:
        record = make("EHYSTR\n0.2 1 1* 1* PC RETR IMBIB WATER /").get("EHYSTR")
        assert record["limiting_curves"] == "PC"
        assert record["wetting_phase"] == "WATER"
        with pytest.raises(DeckParseError):
            make("EHYSTR\n0.2 1 1* 1* BAD /").get("EHYSTR")


class TestOpmKeywordAlignment:
    """Keyword names and shapes follow the OPM manual."""

    def test_wpave_item_order_follows_the_deck_norne_writes_depth_correction_before_connections(
        self,
    ) -> None:
        # Norne: `WPAVE 1* 0.000 'WELL' 'ALL' /`
        record = read("WPAVE\n 1* 0.000 'WELL' 'ALL' /\n", "WPAVE")
        assert record["f1"] == pytest.approx(0.5)  # defaulted
        assert record["f2"] == pytest.approx(0.0)
        assert record["depth_correction"] == "WELL"
        assert record["connections"] == "ALL"

    def test_wpave_defaults(self) -> None:
        record = read("WPAVE\n /\n", "WPAVE")
        assert (record["f1"], record["f2"]) == (pytest.approx(0.5), pytest.approx(1.0))
        assert (record["depth_correction"], record["connections"]) == ("WELL", "OPEN")

    def test_regdims_item_five_is_max_etrack_and_nplmix_is_the_tenth(self) -> None:
        record = read("REGDIMS\n 1 2 3 4 5 6 7 8 9 10 /\n", "REGDIMS")
        assert record["max_etrack"] == 5
        assert record["max_coal_regions"] == 6
        assert record["max_polymer_mixing_regions"] == 10
        assert read("REGDIMS\n /\n", "REGDIMS")["max_fluid_in_place_region_sets"] == 1

    def test_dimension_defaults(self) -> None:
        assert read("EQLDIMS\n /\n", "EQLDIMS")["max_pressure_depth_nodes"] == 2000
        assert read("EQLDIMS\n /\n", "EQLDIMS")["max_tracer_concentration_depth_tables"] == 1
        welldims = read("WELLDIMS\n /\n", "WELLDIMS")
        assert [
            welldims[name]
            for name in (
                "max_wells",
                "max_connections_per_well",
                "max_groups",
                "max_wells_per_group",
            )
        ] == [0, 0, 0, 0]
        assert welldims["max_separator_stages"] == 5 and welldims["max_gpp_table_rows"] == 201

    def test_defaults_of_items_that_used_to_be_required(self) -> None:
        assert read("GRIDUNIT\n /\n", "GRIDUNIT")["unit"] == "METRES"
        assert read("MAPUNITS\n /\n", "MAPUNITS")["unit"] == "METRES"
        assert read("GRUPTREE\n 'G1' /\n", "GRUPTREE")[0]["parent"] == "FIELD"
        assert read("WELOPEN\n 'W1' /\n", "WELOPEN")[0]["status"] == "OPEN"
        assert read("WPIMULT\n 'W1' /\n", "WPIMULT")[0]["multiplier"] == pytest.approx(1.0)
        assert read("AQUCT\n 1 2000 1* 100 1* 1e-5 1000 10 /\n", "AQUCT")[0][
            "porosity"
        ] == pytest.approx(1.0)

    # --- trailing items that used to be dropped silently --------------------------------------------

    def test_tabdims_items_after_the_sixth_are_read(self) -> None:
        record = read("TABDIMS\n 1 1 20 20 1 20 30 7 /\n", "TABDIMS")
        assert record["max_vaporized_oil_ratio_nodes"] == 30
        assert record["max_endpoint_depth_tables"] == 7

    def test_welldims_items_after_the_fourth_are_read(self) -> None:
        record = read("WELLDIMS\n 10 20 3 5 1 2 3 4 5 6 7 8 9 10 /\n", "WELLDIMS")
        assert record["max_wells_per_group"] == 5
        assert record["max_separator_stages"] == 1
        assert record["max_gpp_table_rows"] == 10

    def test_well_keywords_read_their_later_items(self) -> None:
        welspecs = read(
            "WELSPECS\n 'W1' 'G' 1 1 1* OIL 0 STD SHUT YES 0 SEG 2 1* 1* STD /\n", "WELSPECS"
        )[0]
        assert welspecs["fluid_in_place_region"] == 2
        assert welspecs["well_model"] == "STD"
        wconhist = read("WCONHIST\n 'W1' OPEN ORAT 1000 0 0 1* 0 0 0 7 8 /\n", "WCONHIST")[0]
        assert wconhist["wet_gas_rate"] == pytest.approx(7.0)
        assert wconhist["natural_gas_liquid_rate"] == pytest.approx(8.0)

    def test_unit_dimensioned_defaults_are_not_filled_in_with_opms_metric_values(self) -> None:
        # OPM states these in its default (metric) units, which would be wrong in a FIELD deck, so a
        # defaulted item stays `None` for the consumer to resolve in the deck's own units.
        assert read("WCONPROD\n 'P1' OPEN ORAT 100 /\n", "WCONPROD")[0]["bhp"] is None
        assert read("PINCH\n /\n", "PINCH")["max_empty_gap"] is None

    def test_regdims_names_item_four_as_flux_regions(self) -> None:
        # item 4 (NTFREG) is the number of flux regions: Norne sets 20 and its FLUXNUM has 20 regions
        record = read("REGDIMS\n 22 3 1* 20 /\n", "REGDIMS")
        assert record["max_fluid_in_place_regions"] == 22
        assert record["max_fluid_in_place_region_sets"] == 3
        assert record["max_reservoir_regions"] == 0
        assert record["max_flux_regions"] == 20
        assert "max_tracer_fip_regions" not in record


class TestNorneKeywords:
    """The Norne deck keywords parse."""

    def test_the_snippet_reads_in_strict_mode_without_a_single_warning(self) -> None:
        deck, messages = captured(lambda: norne_deck(strict=True))
        assert messages == []
        assert deck.dimensions is not None and deck.dimensions.n_cells == NX * NY * NZ

    def test_every_keyword_of_the_snippet_is_registered(self) -> None:
        names = {keyword.name for keyword in DEFAULT_KEYWORDS}
        snippet_keywords = {
            "GDORIENT", "ENDSCALE", "SATOPTS", "EQLOPTS", "VFPIDIMS", "VFPPDIMS", "FAULTDIM",
            "PIMTDIMS", "NSTACK", "UNIFIN", "UNIFOUT", "FMTOUT", "FMTIN", "NEWTRAN", "GRIDFILE",
            "MESSAGES", "NOECHO", "MINPV", "TRACER", "SCALECRS", "EHYSTR", "RPTPROPS", "RPTRST",
            "RPTSOL", "SUMMARY", "NEWTON", "MLINEARS", "TUNING", "ZIPPY2", "SWL", "SWCR", "SGU",
            "SGL", "SGCR", "SOWCR", "SOGCR", "SWU", "ISGCR",
        }  # fmt: skip
        assert snippet_keywords <= names

    def test_grid_and_runspec_values(self, norne: DeckFile) -> None:
        assert norne.get("GDORIENT") == {
            "i_direction": "INC",
            "j_direction": "INC",
            "k_direction": "INC",
            "z_direction": "DOWN",
            "handedness": "LEFT",
        }
        assert norne.get("ENDSCALE") == {
            "directional": "NODIR",
            "reversibility": "REVERS",
            "num_endpoint_depth_tables": 1,
            "num_endpoint_depth_nodes": 20,
            "combination_mode": 0,
        }
        assert norne.get("SATOPTS") == ["HYSTER"]
        assert norne.get("EQLOPTS") == ["THPRES"]
        assert norne.get("VFPIDIMS") == {
            "max_flow_rate_values": 30,
            "max_tubing_head_pressure_values": 20,
            "max_injection_vfp_tables": 20,
        }
        assert norne.get("VFPPDIMS") == {
            "max_flow_rate_values": 19,
            "max_tubing_head_pressure_values": 10,
            "max_water_fraction_values": 10,
            "max_gas_fraction_values": 10,
            "max_artificial_lift_values": 0,
            "max_production_vfp_tables": 50,
        }
        assert norne.get("FAULTDIM") == {"max_fault_segments": 10000}
        assert norne.get("PIMTDIMS") == {
            "max_multiplier_tables": 1,
            "max_multiplier_table_rows": 51,
        }
        assert norne.get("NSTACK") == {"stack_size": 30}
        assert norne.get("GRIDFILE") == {"grid": 0, "egrid": 1}
        assert norne.get("MINPV") == {"minpv": 500.0}
        assert norne.get("MESSAGES") == {
            "message_print_limit": 10000,
            "comment_print_limit": 10000,
            "warning_print_limit": 10000,
            "problem_print_limit": 10000,
            "error_print_limit": 10000,
            "bug_print_limit": 10000,
            "message_stop_limit": 10000,
            "comment_stop_limit": 10000,
            "warning_stop_limit": 20000,
            "problem_stop_limit": 10000,
            "error_stop_limit": 1000,
            "bug_stop_limit": 1,  # defaulted with `1*`
            "group_print_limit": 10,
        }

    def test_flags_and_sections(self, norne: DeckFile) -> None:
        for name in ("UNIFIN", "UNIFOUT", "NEWTRAN", "NOECHO", "SUMMARY"):
            assert norne.get(name) is True, name
        # Written only as a comment in the snippet.
        assert norne.get("FMTOUT") is None
        assert norne.get("FMTIN") is None
        assert norne.get("NEWTON") == [] and norne.get("MLINEARS") == []

    def test_props_and_solution_values(self, norne: DeckFile) -> None:
        assert [(t["name"], t["fluid"]) for t in norne.get("TRACER")] == [
            (name, "WAT") for name in ("SEA", "HTO", "S36", "2FB", "4FB", "DFB", "TFB")
        ]
        assert norne.get("SCALECRS") == {"enabled": True}
        hysteresis = norne.get("EHYSTR")
        assert hysteresis["limiting_curves"] == "KR"
        assert hysteresis["killough_wetting_curvature"] == pytest.approx(0.1)
        for name in (
            "TVDPFSEA",
            "TVDPFHTO",
            "TVDPFS36",
            "TVDPF2FB",
            "TVDPF4FB",
            "TVDPFDFB",
            "TVDPFTFB",
        ):
            (table,) = norne.get(name)
            assert [(row["depth"], row["concentration"]) for row in table] == [
                (1000, 0),
                (5000, 0),
            ]

    def test_report_controls(self, norne: DeckFile) -> None:
        (props,) = norne.get("RPTPROPS")
        assert props["flags"] == [1, 1, 1, 0, 0, 0, 0, 0, 0] and props["mnemonics"] == {}
        (restart,) = norne.get("RPTRST")
        assert restart["mnemonics"] == {"BASIC": 2, "KRO": None, "KRW": None, "KRG": None}
        (solution,) = norne.get("RPTSOL")
        assert solution["mnemonics"] == {"FIP": 3, "SWAT": None}
        assert props["schedule_time"] == pytest.approx(0.0)
        assert solution["schedule_time"] == pytest.approx(0.0)

    def test_tuning_and_zippy2(self, norne: DeckFile) -> None:
        (tuning,) = norne.get("TUNING")
        time_step = tuning["time_step"]
        assert [
            time_step[k]
            for k in (
                "initial_time_step",
                "maximum_time_step",
                "minimum_time_step",
                "minimum_time_step_after_chop",
            )
        ] == [1, 10, 0.1, 0.15]
        assert [
            time_step[k]
            for k in (
                "maximum_time_step_increase_factor",
                "minimum_time_step_cut_factor",
                "convergence_failure_cut_factor",
                "maximum_increase_factor_after_convergence_failure",
            )
        ] == [3, 0.3, 0.3, 1.2]
        assert time_step["maximum_throughput_ratio"] == pytest.approx(1e20)  # defaulted
        assert time_step["maximum_time_step_after_well_change"] is None  # no default
        convergence = tuning["convergence"]
        # The five items skipped with `5*` take their defaults.
        assert [
            convergence[k]
            for k in (
                "target_time_truncation_error",
                "target_nonlinear_convergence_error",
                "target_material_balance_error",
                "target_linear_convergence_error",
                "maximum_time_truncation_error",
            )
        ] == [pytest.approx(v) for v in (0.1, 0.001, 1e-7, 1e-4, 10.0)]
        assert convergence["target_surfactant_change"] is None
        assert [
            convergence[k]
            for k in (
                "maximum_nonlinear_convergence_error",
                "maximum_material_balance_error",
                "maximum_linear_convergence_error",
                "maximum_well_flow_convergence_error",
            )
        ] == [
            0.1,
            0.0001,
            0.02,
            0.02,
        ]
        assert convergence["error_weighting"] == 1
        iteration = tuning["iteration"]
        assert [
            iteration[k]
            for k in (
                "maximum_newton_iterations",
                "minimum_newton_iterations",
                "maximum_linear_iterations",
                "minimum_linear_iterations",
            )
        ] == [12, 1, 40, 1]
        assert [
            iteration[k]
            for k in (
                "maximum_well_solution_iterations",
                "maximum_well_pressure_iterations",
                "maximum_well_rate_from_pressure_iterations",
            )
        ] == [15, 8, 4]
        assert tuning["schedule_time"] == pytest.approx(0.0)
        assert norne.get("ZIPPY2") == [
            {"settings": {"SIM": "4.2", "MINSTEP": "1E-6"}, "schedule_time": 0.0}
        ]

    def test_end_point_scaling_arrays_follow_the_operators_of_the_snippet(
        self, norne: DeckFile
    ) -> None:
        # SWCR = SWL + 0.08, and SGU = 1 - SWL, both set through COPY / ADD / MULTIPLY.
        assert np.allclose(norne.get("SWL"), 0.2)
        assert np.allclose(norne.get("SWCR"), 0.28)
        assert np.allclose(norne.get("SGU"), 0.8)
        for name, value in {
            "SGL": 0.0,
            "SGCR": 0.03,
            "SOWCR": 0.13,
            "SOGCR": 0.07,
            "SWU": 1.0,
            "ISGCR": 0.22,
        }.items():
            array = norne.get(name)
            assert array.shape == (NX * NY * NZ,)
            assert np.allclose(array, value), name

    # --- end-point scaling arrays ------------------------------------------------------------------

    def test_cells_no_array_ever_set_have_no_end_point_rather_than_zero(self) -> None:
        deck = make_norne_keywords("BOX\n 1 1 1 1 1 1 /\nEQUALS\n 'SWL' 0.1 /\n/\nENDBOX\n")
        swl = deck.get("SWL")
        assert swl[0] == pytest.approx(0.1)
        assert np.isnan(swl[1:]).all()

    def test_operators_leave_a_cell_without_an_end_point_without_one(self) -> None:
        deck = make_norne_keywords(
            "BOX\n 1 1 1 1 1 1 /\nEQUALS\n 'SWL' 0.1 /\n/\nENDBOX\n"
            "COPY\n 'SWL' 'SWCR' /\n/\nADD\n 'SWCR' 0.08 /\n/\nMULTIPLY\n 'SWCR' 2 /\n/\n"
        )
        swcr = deck.get("SWCR")
        assert swcr[0] == pytest.approx(0.36)
        assert np.isnan(swcr[1:]).all()

    def test_an_unspecified_end_point_array_is_none(self) -> None:
        assert make_norne_keywords("OIL\n").get("SWL") is None

    # --- option lists ------------------------------------------------------------------------------

    def test_option_lists(self) -> None:
        assert make_norne_keywords("SATOPTS\n HYSTER Direct /\n").get("SATOPTS") == [
            "HYSTER",
            "DIRECT",
        ]
        assert make_norne_keywords("EQLOPTS\n 1* QUIESC /\n").get("EQLOPTS") == ["QUIESC"]
        assert make_norne_keywords("EQLOPTS\n /\n").get("EQLOPTS") == []
        assert make_norne_keywords("OIL\n").get("EQLOPTS") is None

    def test_option_list_repeated_is_reported(self) -> None:
        body = "SATOPTS\n HYSTER /\nSATOPTS\n DIRECT /\n"
        values, messages = captured(lambda: make_norne_keywords(body).get("SATOPTS"))
        assert values == ["HYSTER"]
        assert any("appears 2 times" in m for m in messages)
        with pytest.raises(DeckParseError, match="appears 2 times"):
            make_norne_keywords(body, strict=True).get("SATOPTS")

    # --- fixed-layout records ----------------------------------------------------------------------

    def test_gdorient_defaults_and_validation(self) -> None:
        assert make_norne_keywords("GDORIENT\n /\n").get("GDORIENT") == {
            "i_direction": "INC",
            "j_direction": "INC",
            "k_direction": "INC",
            "z_direction": "DOWN",
            "handedness": "RIGHT",
        }
        assert (
            make_norne_keywords("GDORIENT\n dec 1* inc up /\n").get("GDORIENT")["i_direction"]
            == "DEC"
        )
        with pytest.raises(DeckParseError, match="'i_direction' got unrecognised value 'UP'"):
            make_norne_keywords("GDORIENT\n UP /\n").get("GDORIENT")
        with pytest.raises(DeckParseError, match="'handedness'"):
            make_norne_keywords("GDORIENT\n INC INC INC DOWN MIDDLE /\n").get("GDORIENT")

    def test_endscale_defaults_and_validation(self) -> None:
        assert make_norne_keywords("ENDSCALE\n /\n").get("ENDSCALE") == {
            "directional": "NODIR",
            "reversibility": "REVERS",
            "num_endpoint_depth_tables": 1,
            "num_endpoint_depth_nodes": 20,
            "combination_mode": 0,
        }
        deck = make_norne_keywords("ENDSCALE\n DIRECT IRREVERS 3 40 1 /\n")
        assert deck.get("ENDSCALE")["directional"] == "DIRECT"
        assert deck.get("ENDSCALE")["reversibility"] == "IRREVERS"
        assert deck.get("ENDSCALE")["num_endpoint_depth_tables"] == 3
        with pytest.raises(DeckParseError, match="'directional'"):
            make_norne_keywords("ENDSCALE\n SIDEWAYS /\n").get("ENDSCALE")

    def test_dimension_records_default_the_items_not_given(self) -> None:
        # Defaults as declared in OPM's keyword definitions.
        assert make_norne_keywords("VFPIDIMS\n 30 /\n").get("VFPIDIMS") == {
            "max_flow_rate_values": 30,
            "max_tubing_head_pressure_values": 0,
            "max_injection_vfp_tables": 0,
        }
        assert make_norne_keywords("VFPPDIMS\n /\n").get("VFPPDIMS") == dict.fromkeys(
            (
                "max_flow_rate_values",
                "max_tubing_head_pressure_values",
                "max_water_fraction_values",
                "max_gas_fraction_values",
                "max_artificial_lift_values",
                "max_production_vfp_tables",
            ),
            0,
        )
        assert make_norne_keywords("FAULTDIM\n 1* /\n").get("FAULTDIM") == {
            "max_fault_segments": 0
        }
        assert make_norne_keywords("PIMTDIMS\n /\n").get("PIMTDIMS") == {
            "max_multiplier_tables": 0,
            "max_multiplier_table_rows": 0,
        }
        assert make_norne_keywords("NSTACK\n /\n").get("NSTACK") == {"stack_size": 10}
        assert make_norne_keywords("MINPV\n /\n").get("MINPV") == {"minpv": pytest.approx(1e-6)}

    def test_messages_defaults(self) -> None:
        messages = make_norne_keywords("MESSAGES\n /\n").get("MESSAGES")
        assert messages["warning_print_limit"] == 10000
        assert messages["error_stop_limit"] == 10
        assert messages["bug_stop_limit"] == 1

    def test_gridfile_defaults(self) -> None:
        assert make_norne_keywords("GRIDFILE\n /\n").get("GRIDFILE") == {"grid": 0, "egrid": 1}
        assert make_norne_keywords("GRIDFILE\n 1 0 /\n").get("GRIDFILE") == {"grid": 1, "egrid": 0}

    def test_scalecrs(self) -> None:
        assert make_norne_keywords("SCALECRS\n NO /\n").get("SCALECRS") == {"enabled": False}
        assert make_norne_keywords("SCALECRS\n /\n").get("SCALECRS") == {"enabled": False}
        assert make_norne_keywords("SCALECRS\n yes /\n").get("SCALECRS") == {"enabled": True}
        with pytest.raises(DeckParseError):
            make_norne_keywords("SCALECRS\n MAYBE /\n").get("SCALECRS")

    def test_tracer_defaults_case_and_validation(self) -> None:
        (record,) = make_norne_keywords("TRACER\n sea wat /\n/\n").get("TRACER")
        assert record == {
            "name": "SEA",
            "fluid": "WAT",
            "unit": "",
            "solution_phase": "",
            "num_part_table": 0,
            "adsorb_phase": "",
        }
        (record,) = make_norne_keywords("TRACER\n X GAS 'mg/l' OIL 2 /\n/\n").get("TRACER")
        assert (record["unit"], record["solution_phase"], record["num_part_table"]) == (
            "mg/l",
            "OIL",
            2,
        )
        with pytest.raises(DeckParseError, match="'fluid' got unrecognised value 'STEAM'"):
            make_norne_keywords("TRACER\n X STEAM /\n/\n").get("TRACER")

    # --- tracer concentration tables ---------------------------------------------------------------

    def test_tvdpf_tables_one_per_region(self) -> None:
        deck = make_norne_keywords("TVDPFSEA\n 1000 0.0\n 5000 1.5 /\n 1000 2.0\n 5000 3.0 /\n")
        first, second = deck.get("TVDPFSEA")
        assert [row["concentration"] for row in first] == [0.0, 1.5]
        assert [row["concentration"] for row in second] == [2.0, 3.0]

    def test_tvdpf_builds_the_keyword_of_any_tracer(self) -> None:
        assert tvdpf("xyz").name == "TVDPFXYZ"

    @pytest.mark.parametrize(
        ("keyword", "tracer"),
        [("TVDPFSEA", "SEA"), ("tvdpf2fb", "2FB"), ("TVDPFQ", "Q"), ("TVDPFAB", "AB")],
    )
    def test_the_tracer_of_a_concentration_keyword_is_read_from_its_name(
        self, keyword: str, tracer: str
    ) -> None:
        assert tvdpf_tracer(keyword) == tracer

    @pytest.mark.parametrize("keyword", ["TVDPF", "TVDPFABCD", "TVDPSSEA", "EQUIL", "TRACER"])
    def test_other_keywords_have_no_tracer(self, keyword: str) -> None:
        assert tvdpf_tracer(keyword) is None

    def test_the_concentration_table_of_any_tracer_is_read_without_registering_it(self) -> None:
        deck = make_norne_keywords("TVDPFXYZ\n 1000 0.5 /\nTVDPFQ\n 2000 0.25\n 3000 0.0 /\n")
        assert deck.get("TVDPFXYZ")[0][0]["concentration"] == pytest.approx(0.5)
        (table,) = deck.get("TVDPFQ")
        assert [(row["depth"], row["concentration"]) for row in table] == [
            (2000, 0.25),
            (3000, 0.0),
        ]
        assert deck.get("TVDPFABC") is None  # not in the deck

    def test_tracer_loading_can_be_disabled_and_enabled_later(self) -> None:
        text = "METRIC\nTVDPFXYZ\n 1000 0.5 /\n"
        deck = DeckFile.from_text(text, load_tracer_keywords=False)

        assert deck.get("TVDPFXYZ") is None

        deck.register_tracer_keywords()
        assert deck.get("TVDPFXYZ")[0][0]["concentration"] == pytest.approx(0.5)

    def test_a_tracer_keyword_that_was_passed_in_is_kept(self) -> None:
        custom = TableKeyword("TVDPFXYZ", columns=[Field("z", np.float64), Field("c", np.float64)])
        deck = make_norne_keywords("TVDPFXYZ\n 1000 0.5 /\n", keywords=DEFAULT_KEYWORDS | {custom})
        assert set(deck.get("TVDPFXYZ")[0][0]) == {"z", "c"}

    # --- TUNING and ZIPPY2 over time ---------------------------------------------------------------

    def test_tuning_is_stamped_with_the_time_it_takes_effect(self) -> None:
        body = "TUNING\n 1 /\n /\n /\nTSTEP\n 10 20 /\nTUNING\n 2 /\n 5* 0.5 /\n 5 /\n"
        first, second = make_norne_keywords(body).get("TUNING")
        assert first["schedule_time"] == pytest.approx(0.0)
        assert second["schedule_time"] == pytest.approx(30.0)
        assert (
            first["time_step"]["initial_time_step"] == 1
            and second["time_step"]["initial_time_step"] == 2
        )
        assert second["convergence"]["maximum_nonlinear_convergence_error"] == pytest.approx(0.5)
        assert second["iteration"]["maximum_newton_iterations"] == 5
        assert first["iteration"]["maximum_newton_iterations"] == 12

    def test_tuning_empty_records_leave_everything_at_its_default(self) -> None:
        (tuning,) = make_norne_keywords("TUNING\n /\n /\n /\n").get("TUNING")
        time_step, convergence, iteration = (
            tuning["time_step"],
            tuning["convergence"],
            tuning["iteration"],
        )
        assert [
            time_step[k]
            for k in (
                "initial_time_step",
                "maximum_time_step",
                "minimum_time_step",
                "minimum_time_step_after_chop",
            )
        ] == [pytest.approx(v) for v in (1.0, 365.0, 0.01, 0.15)]
        assert time_step["maximum_increase_factor_after_convergence_failure"] == pytest.approx(
            1.25
        )
        assert time_step["maximum_time_step_after_well_change"] is None  # no default
        assert convergence["target_material_balance_error"] == pytest.approx(1e-7)
        assert convergence["target_surfactant_change"] is None
        assert convergence["error_weighting"] == 1
        assert iteration["maximum_pressure_change_per_time_step"] == pytest.approx(1e6)
        assert iteration["tolerated_pressure_change_per_time_step"] is None
        assert iteration["maximum_linear_iterations"] == 25

    def test_tuning_with_a_stray_closing_slash_is_read_without_complaint(self) -> None:
        deck, messages = captured(
            lambda: make_norne_keywords("TUNING\n 1 /\n /\n /\n/\n", strict=True),
        )
        (tuning,) = deck.get("TUNING")
        assert tuning["time_step"]["initial_time_step"] == 1
        assert messages == []

    def test_tuning_with_too_few_records_is_reported(self) -> None:
        body = "TUNING\n 1 /\n 2 /\n"
        (tuning,), messages = captured(lambda: make_norne_keywords(body).get("TUNING"))
        assert any("has 2 `/`-terminated record(s) but needs 3" in m for m in messages)
        assert (
            tuning["iteration"]["maximum_newton_iterations"] == 12
        )  # the missing record is read as empty
        with pytest.raises(DeckParseError, match="needs 3"):
            make_norne_keywords(body, strict=True).get("TUNING")

    def test_tuning_with_data_after_its_records_is_reported(self) -> None:
        body = "TUNING\n 1 /\n /\n /\n 99 /\n"
        _, messages = captured(lambda: make_norne_keywords(body).get("TUNING"))
        assert any("data after its 3 records" in m for m in messages)

    def test_tuning_rejects_a_value_that_is_not_a_number(self) -> None:
        with pytest.raises(DeckParseError, match="'initial_time_step' got invalid value 'abc'"):
            make_norne_keywords("TUNING\n abc /\n /\n /\n").get("TUNING")

    def test_zippy2_settings_per_occurrence(self) -> None:
        body = "ZIPPY2\n 'SIM=4.2' flag 'minstep = 1E-6' /\nTSTEP\n 5 /\nZIPPY2\n 'SIM=5' /\n"
        first, second = make_norne_keywords(body).get("ZIPPY2")
        assert first == {
            "settings": {"SIM": "4.2", "FLAG": None, "MINSTEP": "1E-6"},
            "schedule_time": 0.0,
        }
        assert second == {"settings": {"SIM": "5"}, "schedule_time": 5.0}

    # --- report controls ---------------------------------------------------------------------------

    def test_rptsol_and_rptprops_read_both_forms(self) -> None:
        deck = make_norne_keywords("RPTPROPS\n 1 1* 0 /\nRPTSOL\n FIP=3 SWAT /\n")
        assert deck.get("RPTPROPS")[0]["flags"] == [1, None, 0]
        assert deck.get("RPTSOL")[0]["mnemonics"] == {"FIP": 3, "SWAT": None}
        with pytest.raises(DeckParseError, match="cannot be mixed"):
            make_norne_keywords("RPTSOL\n FIP=3 1 /\n").get("RPTSOL")

    # --- the registry ------------------------------------------------------------------------------

    def test_section_keywords_say_which_sections_a_deck_has(self) -> None:
        deck = make_norne_keywords("PROPS\nSOLUTION\n")
        assert deck.get("PROPS") is True and deck.get("SOLUTION") is True
        assert deck.get("SCHEDULE") is None and deck.get("SUMMARY") is None

    def test_registered_keyword_names_are_unique(self) -> None:
        names = [keyword.name for keyword in DEFAULT_KEYWORDS]
        assert len(names) == len(set(names))


DEFINED_WELLS = [("P1", 0.0), ("P2", 0.0), ("I1", 0.0), ("LATE", 10.0)]


class TestExpandWellPatterns:
    """Well name patterns expand to the wells they fit, up to a limit."""

    def expand(self, names: list[str], time: float = 0.0) -> list[str]:
        records = [{"well": name, "schedule_time": time} for name in names]
        expanded = expand_well_patterns(records, keyword="WCONPROD", defined_wells=DEFINED_WELLS)
        return [record["well"] for record in expanded]

    def test_a_pattern_expands_to_the_wells_defined_by_its_time(self) -> None:
        assert self.expand(["P*"]) == ["P1", "P2"]
        assert self.expand(["*"], time=10.0) == ["P1", "P2", "I1", "LATE"]
        assert self.expand(["*"], time=0.0) == ["P1", "P2", "I1"]

    def test_a_repeated_pattern_gives_the_same_expansion_each_time(self) -> None:
        assert self.expand(["P?", "P?", "I1"]) == ["P1", "P2", "P1", "P2", "I1"]

    def test_records_at_the_limit_are_expanded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(keywords_base, "MAXIMUM_EXPANDED_RECORDS", 7)
        assert len(self.expand(["P*", "P*", "*"])) == 7

    def test_records_past_the_limit_are_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(keywords_base, "MAXIMUM_EXPANDED_RECORDS", 6)
        with pytest.raises(DeckParseError, match="MAXIMUM_EXPANDED_RECORDS"):
            self.expand(["P*", "P*", "*"])


class TestWellLists:
    """A well list named by a keyword stands for the wells it holds at that place in the deck."""

    DECK = "METRIC\nSCHEDULE\nWELSPECS\n P1 G 1 1 1* OIL /\n P2 G 2 1 1* OIL /\n I1 G 3 1 1* WATER /\n/\n"

    def wells_of(self, body: str, keyword: str = "WELOPEN") -> list[tuple[str, float]]:
        deck = DeckFile(self.DECK + body)
        return [(record["well"], record["schedule_time"]) for record in deck.get_shared(keyword)]

    def test_a_list_is_replaced_by_its_wells_in_deck_order(self) -> None:
        body = "WLIST\n *PRODS NEW P2 P1 /\n/\nWELOPEN\n *PRODS SHUT /\n/\n"
        assert self.wells_of(body) == [("P2", 0.0), ("P1", 0.0)]

    def test_each_action_edits_the_list_as_of_the_place_that_names_it(self) -> None:
        body = (
            "WLIST\n *L NEW P* /\n/\nWELOPEN\n *L SHUT /\n/\nTSTEP\n 5 /\n"
            "WLIST\n *L DEL P1 /\n *L ADD I1 /\n/\nWELOPEN\n *L OPEN /\n/\nTSTEP\n 5 /\n"
            "WLIST\n *M MOV I1 /\n/\nWELOPEN\n *L OPEN /\n *M OPEN /\n/\n"
        )
        assert self.wells_of(body) == [
            ("P1", 0.0),
            ("P2", 0.0),
            ("P2", 5.0),
            ("I1", 5.0),
            ("P2", 10.0),
            ("I1", 10.0),
        ]

    def test_a_name_that_is_not_a_list_is_still_a_pattern(self) -> None:
        body = "WLIST\n *L NEW P1 /\n/\nWELOPEN\n *1 SHUT /\n/\n"
        assert self.wells_of(body) == [("P1", 0.0), ("I1", 0.0)]

    def test_an_action_that_does_not_exist_is_refused(self) -> None:
        with pytest.raises(DeckParseError, match="unrecognised action"):
            DeckFile(self.DECK + "WLIST\n *L MAKE P1 /\n/\n").get_shared("WLIST")


class TestDefaultsGivenByAnotherKeyword:
    """`FBHPDEF` gives the bottom hole pressure a `WCONPROD` or `WCONINJE` leaves out."""

    def test_a_record_takes_the_latest_default_before_it(self) -> None:
        deck = DeckFile(
            "METRIC\nSCHEDULE\nFBHPDEF\n 50 200 /\nWCONPROD\n P OPEN ORAT 1 /\n P OPEN ORAT 1 4* 40 /\n/\n"
            "TSTEP\n 5 /\nFBHPDEF\n 1* 300 /\nWCONPROD\n P OPEN ORAT 1 /\n/\n"
            "WCONINJE\n I WATER OPEN RATE 1 /\n/\n"
        )
        assert [record["bhp"] for record in deck.get_shared("WCONPROD")] == [50.0, 40.0, None]
        assert [record["bhp"] for record in deck.get_shared("WCONINJE")] == [300.0]


class TestAqufet:
    """An `AQUFET` record is the `AQUFETP` and the `AQUANCON` record of one aquifer."""

    DECK = (
        "METRIC\nSOLUTION\nAQUFETP\n 4 100 1* 1E6 1E-5 10 /\n/\n"
        "AQUFET\n 100 200 1E6 1E-5 10 1 1 3 1 1 2 2 'J-' /\n 100 1* 2E6 1E-5 5 1 1 3 2 2 2 2 'I+' 0.5 /\n/\n"
    )

    def test_the_aquifers_follow_the_ids_the_deck_gives(self) -> None:
        deck = DeckFile(self.DECK)
        assert [record["aquifer_id"] for record in deck.get_shared("AQUFETP")] == [4, 5, 6]
        assert deck.get_shared("AQUFETP")[2]["initial_pressure"] is None

    def test_each_record_connects_its_own_box(self) -> None:
        connections = DeckFile(self.DECK).get_shared("AQUANCON")
        assert [(c["aquifer_id"], c["face"], c["influx_coefficient"]) for c in connections] == [
            (5, "J-", None),
            (6, "I+", 0.5),
        ]


class TestFieldNonFinite:
    """A number field takes finite numbers, and infinity only when it declares it."""

    @pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "-inf", "1e999"])
    def test_a_number_that_is_not_finite_is_refused(self, raw: str) -> None:
        with pytest.raises(DeckParseError, match="finite"):
            Field("x", float).parse(raw, "KW")

    @pytest.mark.parametrize("raw", ["inf", "-inf", "1e999"])
    def test_infinity_is_accepted_by_a_field_that_allows_it(self, raw: str) -> None:
        value = Field("x", float, allow_infinite=True).parse(raw, "KW")
        assert value is not None and abs(value) == float("inf")

    def test_nan_is_refused_even_where_infinity_is_allowed(self) -> None:
        with pytest.raises(DeckParseError, match="finite"):
            Field("x", float, allow_infinite=True).parse("nan", "KW")

    def test_a_finite_number_and_a_string_are_read_as_before(self) -> None:
        assert Field("x", float).parse("2.5", "KW") == 2.5
        assert Field("x", str).parse("nan", "KW") == "nan"
