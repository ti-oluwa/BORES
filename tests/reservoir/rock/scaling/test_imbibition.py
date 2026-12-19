"""Tests for `bores.reservoir.rock.scaling.imbibition`."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.deck.file import DEFAULT_KEYWORDS
from bores.errors import ValidationError
from bores.reservoir.rock import IMBIBITION_ENDPOINT_KEYWORDS, ImbibitionEndpoints
from bores.types import UnitSystem


def _deck(body: str, units: str = "FIELD") -> DeckFile:
    return DeckFile(
        f"{units}\nRUNSPEC\nDIMENS\n 3 1 1 /\nSATOPTS\n HYSTER /\nENDSCALE\n/\nPROPS\n{body}"
    )


IMBIBITION_ENDPOINTS = (
    "ISWL",
    "ISWLPC",
    "ISWCR",
    "ISWU",
    "ISGL",
    "ISGLPC",
    "ISGCR",
    "ISGU",
    "ISOWCR",
    "ISOGCR",
    "IKRW",
    "IKRWR",
    "IKRO",
    "IKRORW",
    "IKRORG",
    "IKRG",
    "IKRGR",
    "IPCW",
    "IPCG",
    "SWLPC",
    "SGLPC",
)


def _deck_imbibition_endpoint_keywords(body: str) -> DeckFile:
    return DeckFile(
        f"METRIC\nRUNSPEC\nDIMENS\n 2 1 1 /\nSATOPTS\n HYSTER /\nENDSCALE\n/\nPROPS\n{body}"
    )


class TestImbibitionEndpoints:
    """Imbibition end-point arrays read from the deck."""

    def test_a_deck_without_imbibition_endpoints_gives_none(self) -> None:
        assert ImbibitionEndpoints.from_deck(_deck("SWL\n 0.2 0.2 0.2 /\n"), n_cells=3) is None

    def test_each_keyword_lands_on_its_own_field_in_the_decks_units(self) -> None:
        deck_file = _deck(
            "ISWL\n 0.18 0.2 0.22 /\n"
            "ISGCR\n 0.05 0.06 0.07 /\n"
            "IKRW\n 0.4 0.5 0.6 /\n"
            "IPCW\n 10 20 30 /\n"
        )
        endpoints = ImbibitionEndpoints.from_deck(deck_file, n_cells=3, dtype=np.float64)
        assert endpoints is not None
        np.testing.assert_allclose(endpoints.connate_water_saturation, [0.18, 0.2, 0.22])
        np.testing.assert_allclose(endpoints.critical_gas_saturation, [0.05, 0.06, 0.07])
        np.testing.assert_allclose(endpoints.maximum_water_relative_permeability, [0.4, 0.5, 0.6])
        np.testing.assert_allclose(endpoints.maximum_oil_water_capillary_pressure, [10, 20, 30])
        assert endpoints.maximum_gas_oil_capillary_pressure is None
        assert endpoints.critical_water_saturation is None
        assert endpoints.unit_system == UnitSystem.FIELD

    def test_every_keyword_this_class_reads_is_a_distinct_one(self) -> None:
        assert len(set(IMBIBITION_ENDPOINT_KEYWORDS)) == len(IMBIBITION_ENDPOINT_KEYWORDS) == 19

    def test_only_the_capillary_pressures_change_with_the_unit_system(self) -> None:
        endpoints = ImbibitionEndpoints(
            critical_gas_saturation=np.array([0.05, np.nan]),
            maximum_oil_water_capillary_pressure=np.array([10.0, np.nan]),
            maximum_gas_oil_capillary_pressure=np.array([4.0, 8.0]),
            unit_system=UnitSystem.FIELD,
        )
        metric = endpoints.convert(UnitSystem.METRIC)
        assert metric.unit_system == UnitSystem.METRIC
        np.testing.assert_allclose(
            metric.maximum_oil_water_capillary_pressure,
            [10.0 * 0.0689475729, np.nan],
            equal_nan=True,
        )
        np.testing.assert_allclose(
            metric.maximum_gas_oil_capillary_pressure, [0.27579, 0.55158], rtol=1e-4
        )
        np.testing.assert_array_equal(
            metric.critical_gas_saturation, endpoints.critical_gas_saturation
        )
        assert metric.convert(
            UnitSystem.FIELD
        ).maximum_gas_oil_capillary_pressure == pytest.approx(
            endpoints.maximum_gas_oil_capillary_pressure
        )

    def test_unset_cells_stay_nan_so_they_take_the_table_endpoint(self) -> None:
        endpoints = ImbibitionEndpoints.from_deck(
            _deck("EQUALS\nISGCR 0.1 1 2 1 1 1 1 /\n/\n"), n_cells=3, dtype=np.float64
        )
        assert endpoints is not None
        assert np.isnan(endpoints.critical_gas_saturation[2])

    @pytest.mark.parametrize(
        "body",
        ["ISWL\n 0.2 1.4 0.2 /\n", "IKRG\n -0.1 0.2 0.2 /\n", "IPCG\n -5 1 1 /\n"],
    )
    def test_out_of_range_values_are_rejected(self, body: str) -> None:
        with pytest.raises(ValidationError):
            ImbibitionEndpoints.from_deck(_deck(body), n_cells=3)

    def test_a_wrong_number_of_values_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ImbibitionEndpoints.from_deck(_deck("ISWL\n 0.2 0.2 /\n"), n_cells=3)


class TestImbibitionKeywords:
    """The imbibition end-point scaling keywords and the options that switch hysteresis on."""

    def test_every_imbibition_endpoint_keyword_is_registered(self) -> None:
        names = {keyword.name for keyword in DEFAULT_KEYWORDS}
        assert set(IMBIBITION_ENDPOINTS) <= names

    @pytest.mark.parametrize("name", IMBIBITION_ENDPOINTS)
    def test_an_imbibition_endpoint_is_read_per_cell(self, name: str) -> None:
        deck_file = _deck_imbibition_endpoint_keywords(f"{name}\n 0.21 0.34 /\n")
        np.testing.assert_allclose(deck_file.get(name), [0.21, 0.34])

    def test_an_imbibition_endpoint_a_deck_leaves_out_is_not_invented(self) -> None:
        deck_file = _deck_imbibition_endpoint_keywords("ISGCR\n 0.1 0.2 /\n")
        assert deck_file.get("ISWL") is None

    def test_hysteresis_is_switched_on_by_the_satopts_option(self) -> None:
        assert _deck_imbibition_endpoint_keywords("ISGCR\n 0.1 0.2 /\n").get("SATOPTS") == [
            "HYSTER"
        ]


class TestImbibitionValidation:
    def messages(self, **arrays: np.ndarray) -> list[str]:
        from bores.reservoir.rock.scaling.imbibition import ImbibitionEndpoints
        from bores.validation import ValidationReport

        report = ValidationReport()
        ImbibitionEndpoints(**arrays).validate(report=report)
        return [str(issue) for issue in report.issues]

    def test_consistent_end_points_have_no_finding(self) -> None:
        assert not self.messages(
            connate_water_saturation=np.array([0.1, 0.2]),
            critical_water_saturation=np.array([0.2, 0.3]),
            maximum_water_saturation=np.array([0.9, 0.9]),
        )

    def test_a_connate_saturation_above_the_critical_one_is_warned_about(self) -> None:
        found = self.messages(
            connate_water_saturation=np.array([0.3, 0.2]),
            critical_water_saturation=np.array([0.2, 0.3]),
        )
        assert any(
            "`connate_water_saturation` is above `critical_water_saturation` in 1 cell" in m
            for m in found
        )
