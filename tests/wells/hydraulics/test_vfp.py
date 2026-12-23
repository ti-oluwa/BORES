"""Tests for `bores.wells.hydraulics.vfp`: VFP tables, lookups and sampling."""

import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import Number, UnitSystem
from bores.units import get_conversion_factors
from bores.validation import ValidationReport
from bores.wells.base import WellType
from bores.wells.hydraulics.vfp import (
    VFPData,
    VFPFlowType,
    VFPGasFractionType,
    VFPTable,
    VFPTables,
    VFPWaterFractionType,
    load_vfp_data,
    load_vfp_table,
    load_vfp_tables,
)

VFPPROD_BODY = """VFPPROD
 3 2000 LIQ {wfr} {gfr} THP GRAT {units} BHP /
 100 500 /
 20 40 /
 0 1 /
 {gor0} {gor1} /
 0 1000 /
""" + "".join(
    f" {t} {w} {g} {a}  {10 * t + w + g + a} {100 + 10 * t + w + g + a} /\n"
    for t in (1, 2)
    for w in (1, 2)
    for g in (1, 2)
    for a in (1, 2)
)


def deck_from(tmp_path: Path, text: str, unit: str = "FIELD") -> DeckFile:
    path = tmp_path / "case.DATA"
    path.write_text(f"RUNSPEC\n{unit}\nSCHEDULE\n{text}")
    return DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)


def producer_table(
    tmp_path: Path,
    *,
    wfr: str = "WCT",
    gfr: str = "GOR",
    units: str = "FIELD",
    unit: str = "FIELD",
    flo: str = "LIQ",
) -> DeckFile:
    body = VFPPROD_BODY.format(wfr=wfr, gfr=gfr, units=units, gor0=0.1, gor1=0.5).replace(
        "LIQ", flo, 1
    )
    return deck_from(tmp_path, body, unit=unit)


def lookup_table(
    *, flow_type: VFPFlowType, water_type: VFPWaterFractionType, gas_type: VFPGasFractionType
) -> VFPTable | None:
    return VFPTable(
        VFPData(
            table_number=1,
            well_type=WellType.PRODUCER,
            datum_depth=2000.0,
            flow_type=flow_type,
            water_fraction_type=water_type,
            gas_fraction_type=gas_type,
            flow_rates=np.array([1.0, 10.0]),
            thps=np.array([10.0, 20.0]),
            water_fractions=np.array([0.0, 2.0]),
            gas_fractions=np.array([0.0, 7.0]),
            bhps=np.zeros((2, 2, 2, 2, 1)),
        )
    )


ALL_TYPE_COMBINATIONS = [
    (flow, water, gas)
    for flow in (VFPFlowType.OIL, VFPFlowType.LIQUID, VFPFlowType.GAS)
    for water in VFPWaterFractionType
    for gas in VFPGasFractionType
]


def sampled_table(**kwargs: typing.Any) -> VFPTable | None:
    from bores.wells.hydraulics.base import SurfaceSample
    from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
    from bores.wells.hydraulics.vfp import as_vfp_table

    return as_vfp_table(
        homogeneous_wellbore(tubing_inner_diameter=0.25),
        table_number=1,
        reference_depth=5000.0,
        thps=np.array([100.0, 300.0]),
        surface_sample=SurfaceSample(density=50.0, viscosity=1.0),
        min_bhp=0.0,
        max_bhp=20000.0,
        **kwargs,
    )


class TestVfpTableParsing:
    """`VFPPROD` and `VFPINJ` tables and their unit conversion."""

    def test_vfpprod_and_vfpinj_tables_parse_with_the_right_layout(self, tmp_path: Path) -> None:
        deck = deck_from(
            tmp_path,
            VFPPROD_BODY.format(wfr="WCT", gfr="GOR", units="FIELD", gor0=0.1, gor1=0.5)
            + "VFPINJ\n 5 2000 WAT THP FIELD BHP /\n 100 200 300 /\n 20 40 /\n 1  50 60 70 /\n 2  80 90 100 /\n",
        )
        producer = deck.get("VFPPROD")[0]
        assert producer["bhps"].shape == (2, 2, 2, 2, 2)
        assert (
            producer["bhps"][0, 1, 0, 1, 1] == 10 * 2 + 1 + 2 + 2
        )  # row `2 1 2 2` -> first flow value
        injector = deck.get("VFPINJ")[0]
        assert injector["bhps"].shape == (3, 2) and injector["bhps"][2, 1] == pytest.approx(100.0)

    def test_vfp_table_with_missing_rows_is_rejected(self, tmp_path: Path) -> None:
        text = VFPPROD_BODY.format(wfr="WCT", gfr="GOR", units="FIELD", gor0=0.1, gor1=0.5)
        truncated = "\n".join(text.splitlines()[:-1]) + "\n"
        with pytest.raises(Exception, match="cover every combination"):
            deck_from(tmp_path, truncated).get("VFPPROD")

    def test_field_vfp_table_rescales_gas_oil_ratio_and_queries_exactly(
        self, tmp_path: Path
    ) -> None:
        deck = producer_table(tmp_path)
        data = load_vfp_data(deck, table_number=3)
        assert data.unit_system == UnitSystem.FIELD
        assert np.allclose(data.gas_fractions, [100.0, 500.0])  # Mscf/STB -> scf/STB
        table = VFPTable.from_deck(deck, table_number=3)
        bhp = table.query(
            flow_rate=500.0,
            thp=40.0,
            water_fraction=1.0,
            gas_fraction=500.0,
            artificial_lift_quantity=1000.0,
        )
        assert float(bhp) == pytest.approx(100 + 10 * 2 + 2 + 2 + 2)

    def test_water_oil_ratio_axis_is_kept_as_a_water_oil_ratio(self, tmp_path: Path) -> None:
        data = load_vfp_data(producer_table(tmp_path, wfr="WOR"), table_number=3)
        assert data.water_fraction_type == VFPWaterFractionType.WATER_OIL_RATIO
        assert np.allclose(data.water_fractions, [0.0, 1.0])

    def test_metric_tables_keep_their_gas_oil_ratio(self, tmp_path: Path) -> None:
        deck = producer_table(tmp_path, units="METRIC", unit="METRIC")
        assert np.allclose(load_vfp_data(deck, table_number=3).gas_fractions, [0.1, 0.5])

    @pytest.mark.parametrize("flow", ["WG", "TM"])
    def test_flow_definitions_with_no_single_rate_are_rejected_clearly(
        self, tmp_path: Path, flow: str
    ) -> None:
        with pytest.raises(ValidationError, match="flow axis"):
            load_vfp_data(producer_table(tmp_path, flo=flow), table_number=3)

    def test_table_keeps_the_definitions_its_deck_declares(self, tmp_path: Path) -> None:
        deck = producer_table(tmp_path, wfr="WOR", gfr="GLR", flo="OIL")
        data = load_vfp_data(deck, table_number=3)
        assert data.flow_type == VFPFlowType.OIL
        assert data.water_fraction_type == VFPWaterFractionType.WATER_OIL_RATIO
        assert data.gas_fraction_type == VFPGasFractionType.GAS_LIQUID_RATIO
        assert np.allclose(data.flow_rates, [100.0, 500.0])
        assert np.allclose(data.water_fractions, [0.0, 1.0])
        assert np.allclose(data.gas_fractions, [100.0, 500.0])

    def test_field_gas_axes_are_rescaled_per_their_definition(self, tmp_path: Path) -> None:
        gas_flow = load_vfp_data(
            producer_table(tmp_path, flo="GAS", wfr="WGR", gfr="OGR"), table_number=3
        )
        assert np.allclose(gas_flow.flow_rates, [100_000.0, 500_000.0])  # Mscf/d -> scf/d
        assert np.allclose(gas_flow.water_fractions, [0.0, 0.001])  # STB/Mscf -> STB/scf
        assert np.allclose(gas_flow.gas_fractions, [0.0001, 0.0005])  # STB/Mscf -> STB/scf
        liquid = load_vfp_data(producer_table(tmp_path, gfr="GLR"), table_number=3)
        assert np.allclose(liquid.gas_fractions, [100.0, 500.0])  # Mscf/STB -> scf/STB

    def test_metric_tables_are_not_rescaled(self, tmp_path: Path) -> None:
        deck = producer_table(
            tmp_path, units="METRIC", unit="METRIC", flo="GAS", wfr="WGR", gfr="OGR"
        )
        data = load_vfp_data(deck, table_number=3)
        assert np.allclose(data.flow_rates, [100.0, 500.0])
        assert np.allclose(data.water_fractions, [0.0, 1.0])
        assert np.allclose(data.gas_fractions, [0.1, 0.5])

    @pytest.mark.parametrize(
        "flow, expected",
        [("OIL", VFPFlowType.OIL), ("WAT", VFPFlowType.WATER), ("GAS", VFPFlowType.GAS)],
    )
    def test_injector_table_flow_type_is_the_injected_phase(
        self, tmp_path: Path, flow: str, expected: VFPFlowType
    ) -> None:
        deck = deck_from(
            tmp_path,
            f"VFPINJ\n 5 2000 {flow} THP FIELD BHP /\n 100 200 /\n 20 40 /\n 1  50 60 /\n 2  80 90 /\n",
        )
        assert load_vfp_data(deck, table_number=5).flow_type == expected

    @pytest.mark.parametrize(
        "flow_type, water_type, gas_type, expected",
        [
            (
                VFPFlowType.OIL,
                VFPWaterFractionType.WATER_CUT,
                VFPGasFractionType.GAS_OIL_RATIO,
                (100.0, 0.2, 50.0),
            ),
            (
                VFPFlowType.LIQUID,
                VFPWaterFractionType.WATER_OIL_RATIO,
                VFPGasFractionType.GAS_LIQUID_RATIO,
                (125.0, 0.25, 40.0),
            ),
            (
                VFPFlowType.GAS,
                VFPWaterFractionType.WATER_GAS_RATIO,
                VFPGasFractionType.OIL_GAS_RATIO,
                (5000.0, 0.005, 0.02),
            ),
        ],
    )
    def test_lookup_variables_follow_the_table_definitions(
        self,
        flow_type: VFPFlowType,
        water_type: VFPWaterFractionType,
        gas_type: VFPGasFractionType,
        expected: tuple[Number, Number, Number],
    ) -> None:
        table = lookup_table(flow_type=flow_type, water_type=water_type, gas_type=gas_type)
        lookup = table.get_lookup_variables(oil_rate=100.0, water_rate=-25.0, gas_rate=5000.0)
        assert tuple(lookup) == pytest.approx(expected)

    def test_lookup_variables_with_a_zero_denominator_stay_finite(self) -> None:
        table = lookup_table(
            flow_type=VFPFlowType.OIL,
            water_type=VFPWaterFractionType.WATER_OIL_RATIO,
            gas_type=VFPGasFractionType.GAS_OIL_RATIO,
        )
        no_oil = table.get_lookup_variables(oil_rate=0.0, water_rate=5.0, gas_rate=10.0)
        assert no_oil.water_fraction == pytest.approx(2.0)  # axis maximum
        assert no_oil.gas_fraction == pytest.approx(7.0)
        nothing = table.get_lookup_variables(oil_rate=0.0, water_rate=0.0, gas_rate=0.0)
        assert tuple(nothing) == (0.0, 0.0, 0.0)

    def test_injector_lookup_uses_the_injected_phase_only(self) -> None:
        table = VFPTable(
            VFPData(
                table_number=1,
                well_type=WellType.INJECTOR,
                datum_depth=2000.0,
                flow_type=VFPFlowType.WATER,
                flow_rates=np.array([1.0, 10.0]),
                thps=np.array([10.0, 20.0]),
                bhps=np.zeros((2, 2, 1, 1, 1)),
            )
        )
        lookup = table.get_lookup_variables(oil_rate=0.0, water_rate=7.0, gas_rate=900.0)
        assert tuple(lookup) == (7.0, 0.0, 0.0)

    def test_producer_table_rejects_an_injector_flow_type(self) -> None:
        with pytest.raises(ValidationError, match="flow type"):
            lookup_table(
                flow_type=VFPFlowType.WATER,
                water_type=VFPWaterFractionType.WATER_CUT,
                gas_type=VFPGasFractionType.GAS_OIL_RATIO,
            )

    def test_conversion_follows_what_each_axis_measures(self) -> None:
        data = lookup_table(
            flow_type=VFPFlowType.GAS,
            water_type=VFPWaterFractionType.WATER_GAS_RATIO,
            gas_type=VFPGasFractionType.OIL_GAS_RATIO,
        )._data
        factors = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)
        converted = data.convert(UnitSystem.METRIC)
        assert np.allclose(converted.flow_rates, data.flow_rates * factors["gas_surface_rate"])
        ratio = factors["liquid_surface_volume"] / factors["gas_surface_volume"]
        assert np.allclose(converted.water_fractions, data.water_fractions * ratio)
        assert np.allclose(converted.gas_fractions, data.gas_fractions * ratio)

        liquid = lookup_table(
            flow_type=VFPFlowType.OIL,
            water_type=VFPWaterFractionType.WATER_OIL_RATIO,
            gas_type=VFPGasFractionType.GAS_LIQUID_RATIO,
        )._data.convert(UnitSystem.METRIC)
        assert np.allclose(liquid.flow_rates, data.flow_rates * factors["liquid_surface_rate"])
        assert np.allclose(liquid.water_fractions, data.water_fractions)
        assert np.allclose(liquid.gas_fractions, data.gas_fractions * factors["gas_oil_ratio"])

    def test_injector_table_becomes_a_five_axis_table_and_gas_flow_is_rescaled(
        self, tmp_path: Path
    ) -> None:
        deck = deck_from(
            tmp_path,
            "VFPINJ\n 5 2000 GAS THP FIELD BHP /\n 100 200 /\n 20 40 /\n 1  50 60 /\n 2  80 90 /\n",
        )
        data = load_vfp_data(deck, table_number=5)
        assert data.bhps.shape == (2, 2, 1, 1, 1)
        assert np.allclose(data.flow_rates, [100_000.0, 200_000.0])  # Mscf/d -> scf/d
        assert data.bhps[1, 0, 0, 0, 0] == pytest.approx(60.0)

    def test_missing_table_is_reported(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="not found"):
            load_vfp_table(producer_table(tmp_path), table_number=9)
        with pytest.raises(ValidationError, match="No `VFPINJ`"):
            load_vfp_tables(producer_table(tmp_path), well_type=WellType.INJECTOR)

    def test_producer_and_injector_tables_may_share_a_number(self, tmp_path: Path) -> None:
        both = deck_from(
            tmp_path,
            VFPPROD_BODY.format(wfr="WCT", gfr="GOR", units="FIELD", gor0=0.1, gor1=0.5)
            + "VFPINJ\n 3 2000 WAT THP FIELD BHP /\n 100 200 /\n 20 40 /\n 1  50 60 /\n 2  80 90 /\n",
        )
        tables = VFPTables.from_deck(both)
        assert set(tables.producers) == {3} and set(tables.injectors) == {3}
        assert tables.table(3, well_type=WellType.PRODUCER).well_type == WellType.PRODUCER
        assert tables.table(3, well_type=WellType.INJECTOR).well_type == WellType.INJECTOR
        with pytest.raises(ValidationError, match="pass `well_type`"):
            load_vfp_table(both, table_number=3)
        assert (
            load_vfp_table(both, table_number=3, well_type=WellType.INJECTOR).well_type
            == WellType.INJECTOR
        )
        assert set(VFPTables.from_deck(both, well_type=WellType.PRODUCER).injectors) == set()

    def test_later_definition_of_a_table_number_replaces_the_earlier_one(
        self, tmp_path: Path
    ) -> None:
        first = VFPPROD_BODY.format(wfr="WCT", gfr="GOR", units="FIELD", gor0=0.1, gor1=0.5)
        second = first.replace("2000 LIQ", "2500 LIQ")
        deck = deck_from(tmp_path, first + second)
        assert load_vfp_data(deck, table_number=3).datum_depth == pytest.approx(2500.0)
        assert len(load_vfp_data(deck)) == 1


class TestVfpClasses:
    """VFP classes built from a parsed table."""

    def test_vfp_classes_build_from_a_parsed_table(self, tmp_path: Path) -> None:
        deck = producer_table(tmp_path)
        assert isinstance(VFPData.from_deck(deck, table_number=3), VFPData)
        assert isinstance(VFPTable.from_deck(deck, table_number=3), VFPTable)
        assert [t.table_number for t in VFPTable.from_deck(deck)] == [3]
        assert 3 in VFPTables.from_deck(deck).producers


class TestVfpCollectionValidation:
    """A collection reports tables whose BHP does not rise with THP once, not once per table."""

    def flat_table(self, number: int) -> VFPTable:
        table = lookup_table(
            flow_type=VFPFlowType.LIQUID,
            water_type=VFPWaterFractionType.WATER_CUT,
            gas_type=VFPGasFractionType.GAS_OIL_RATIO,
        )
        assert table is not None
        return VFPTable(attrs.evolve(table._data, table_number=number))

    def test_tables_that_do_not_rise_with_thp_give_one_warning_naming_them(self) -> None:
        tables = VFPTables(producers={n: self.flat_table(n) for n in (1, 2, 3)})

        report = tables.validate(report=ValidationReport())

        assert len(report.warnings) == 1
        message = report.warnings[0].message
        assert "3 VFP table(s)" in message
        assert all(f"producer {n}" in message for n in (1, 2, 3))
        assert not report.errors


class TestVfpThpInversion:
    """THP from a VFP table by inversion."""

    def test_get_thp_inverts_the_table_and_extends_past_its_ends(self, tmp_path: Path) -> None:
        table = VFPTable.from_deck(producer_table(tmp_path), table_number=3)
        args = {
            "flow_rate": 100.0,
            "water_fraction": 0.0,
            "gas_fraction": 100.0,
            "artificial_lift_quantity": 0.0,
        }
        low = float(table.query(thp=20.0, **args))
        high = float(table.query(thp=40.0, **args))
        assert table.get_thp(bhp=low, **args) == pytest.approx(20.0)
        assert table.get_thp(bhp=high, **args) == pytest.approx(40.0)
        assert table.get_thp(bhp=(low + high) / 2, **args) == pytest.approx(30.0)
        assert table.get_thp(bhp=high + (high - low), **args) == pytest.approx(60.0)  # extended
        assert table.get_thp(bhp=low - (high - low), **args) == pytest.approx(0.0)


class TestVfpThpAndSampling:
    """VFP THP from surface rates, and sampling tables and correlations."""

    def test_vfp_thp_uses_surface_rates_and_refuses_a_datum_mismatch(self, tmp_path: Path) -> None:
        from bores.types import PhaseValues
        from bores.wells.resolution.tubing import WellTubing, compute_tubing_head_pressure

        table = VFPTable.from_deck(producer_table(tmp_path), table_number=3)
        tubing = WellTubing(None, table, 0.0)
        rates = PhaseValues(oil=100.0, water=0.0, gas=10_000.0)  # gas-oil ratio 100
        common = {
            "tubing": tubing,
            "rates": rates,
            "surface_rates": rates,
            "surface_sample": None,
            "is_injector": False,
        }
        expected_bhp = float(
            table.query(
                flow_rate=100.0,
                thp=30.0,
                water_fraction=0.0,
                gas_fraction=100.0,
                artificial_lift_quantity=0.0,
            )
        )
        thp = compute_tubing_head_pressure(
            reference_depth=2000.0, reference_pressure=expected_bhp, **common
        )
        assert thp == pytest.approx(30.0)
        with pytest.raises(ValidationError, match="datum depth"):
            compute_tubing_head_pressure(
                reference_depth=2100.0, reference_pressure=expected_bhp, **common
            )
        with pytest.raises(ValidationError, match="no `WellBoreModel` or VFP table"):
            compute_tubing_head_pressure(
                reference_depth=2000.0,
                reference_pressure=1.0,
                **{**common, "tubing": WellTubing(None, None, 0.0)},
            )

    def test_vfp_thp_follows_an_oil_rate_table_with_no_gas(self, tmp_path: Path) -> None:
        from bores.types import PhaseValues
        from bores.wells.resolution.tubing import WellTubing, compute_tubing_head_pressure

        table = VFPTable.from_deck(producer_table(tmp_path, wfr="WOR", flo="OIL"), table_number=3)
        rates = PhaseValues(oil=100.0, water=100.0, gas=0.0)  # liquid 200, water-oil ratio 1
        expected_bhp = float(
            table.query(
                flow_rate=100.0,  # oil rate, not oil plus water
                thp=30.0,
                water_fraction=1.0,
                gas_fraction=0.0,
                artificial_lift_quantity=0.0,
            )
        )
        thp = compute_tubing_head_pressure(
            tubing=WellTubing(None, table, 0.0),
            reference_depth=2000.0,
            reference_pressure=expected_bhp,
            rates=rates,
            surface_rates=rates,
            surface_sample=None,
            is_injector=False,
        )
        assert thp == pytest.approx(30.0)

    @pytest.mark.parametrize("flow_type, water_type, gas_type", ALL_TYPE_COMBINATIONS)
    def test_sampled_rates_reproduce_the_lookup_values_for_every_definition(
        self,
        flow_type: VFPFlowType,
        water_type: VFPWaterFractionType,
        gas_type: VFPGasFractionType,
    ) -> None:
        from bores.wells.hydraulics.vfp import compute_surface_rates

        table = lookup_table(flow_type=flow_type, water_type=water_type, gas_type=gas_type)
        rates = compute_surface_rates(
            flow_type=flow_type,
            water_fraction_type=water_type,
            gas_fraction_type=gas_type,
            flow_rate=300.0,
            water_fraction=0.4,
            gas_fraction=0.3,
        )
        lookup = table.get_lookup_variables(
            oil_rate=rates.oil, water_rate=rates.water, gas_rate=rates.gas
        )
        assert tuple(lookup) == pytest.approx((300.0, 0.4, 0.3))

    def test_values_that_describe_no_rates_are_rejected(self) -> None:
        from bores.wells.hydraulics.vfp import compute_surface_rates

        with pytest.raises(ValidationError, match="non-negative"):
            compute_surface_rates(
                flow_type=VFPFlowType.OIL,
                water_fraction_type=VFPWaterFractionType.WATER_CUT,
                gas_fraction_type=VFPGasFractionType.GAS_OIL_RATIO,
                flow_rate=100.0,
                water_fraction=1.0,  # all water, so no oil rate to speak of
                gas_fraction=0.0,
            )

    def test_correlation_is_sampled_in_the_declared_terms(self) -> None:
        table = sampled_table(
            well_type=WellType.PRODUCER,
            flow_rates=np.array([100.0, 400.0]),
            flow_type=VFPFlowType.OIL,
            water_fraction_type=VFPWaterFractionType.WATER_OIL_RATIO,
            gas_fraction_type=VFPGasFractionType.GAS_LIQUID_RATIO,
            water_fractions=np.array([0.0, 1.0]),
            gas_fractions=np.array([0.0, 100.0]),
        )
        assert table.flow_type == VFPFlowType.OIL
        assert table.water_fraction_type == VFPWaterFractionType.WATER_OIL_RATIO
        assert table.gas_fraction_type == VFPGasFractionType.GAS_LIQUID_RATIO
        bhps = table._data.bhps
        assert bhps.shape == (2, 2, 2, 2, 1)
        assert (bhps < 20000.0).all()
        assert (np.diff(bhps, axis=1) > 150.0).all()  # THP rises 200, so BHP does

    def test_injector_table_is_sampled_in_the_injected_phase(self) -> None:
        from bores.types import FluidPhase

        table = sampled_table(
            well_type=WellType.INJECTOR,
            flow_rates=np.array([100.0, 1000.0]),
            injected_phase=FluidPhase.WATER,
        )
        assert table.flow_type == VFPFlowType.WATER
        with pytest.raises(ValidationError, match="water or gas"):
            sampled_table(
                well_type=WellType.INJECTOR,
                flow_rates=np.array([100.0, 1000.0]),
                flow_type=VFPFlowType.OIL,
            )


def full_table(
    *,
    dtype: type[np.floating],
    rising: bool = True,
    water_count: int = 3,
    gas_count: int = 3,
    lift_count: int = 2,
) -> VFPTable:
    """
    A producer table over flow rate and THP, and as many points of the water, gas and lift axes as
    asked, whose BHP rises with THP. An axis with one point is single-valued.
    """
    flows = np.array([10.0, 100.0, 500.0, 2000.0])
    thps = np.array([100.0, 200.0, 350.0, 600.0])
    waters = np.array([0.0, 0.3, 0.8])[:water_count]
    gases = np.array([50.0, 500.0, 2000.0])[:gas_count]
    lifts = np.array([0.0, 5.0])[:lift_count]
    rng = np.random.default_rng(3)
    bhps = (
        (1.0 if rising else -1.0)
        * thps[None, :, None, None, None]
        * (1.05 - 0.00005 * flows[:, None, None, None, None])
        + 500.0
        + 3.0 * flows[:, None, None, None, None] ** 0.7
        + 100.0 * waters[None, None, :, None, None]
        + 0.02 * gases[None, None, None, :, None]
        + 15.0 * lifts[None, None, None, None, :]
        + rng.uniform(0.0, 5.0, (4, 4, water_count, gas_count, lift_count))
    )
    return VFPTable(
        VFPData(
            table_number=1,
            well_type=WellType.PRODUCER,
            datum_depth=2000.0,
            flow_rates=flows,
            thps=thps,
            water_fractions=waters,
            gas_fractions=gases,
            artificial_lift_quantities=lifts,
            bhps=bhps,
        ),
        dtype=dtype,
    )


def query_with_scipy(table: VFPTable, **point: typing.Any) -> typing.Any:
    """
    The bottom-hole pressure from SciPy's linear interpolator over the axes that vary, the oracle
    the table's own lookup has to match bit for bit.
    """
    from scipy.interpolate import RegularGridInterpolator

    data = table._data
    axes = (
        data.flow_rates,
        data.thps,
        data.water_fractions,
        data.gas_fractions,
        data.artificial_lift_quantities,
    )
    active = tuple(len(axis) > 1 for axis in axes)
    values = np.asarray(data.bhps, dtype=table.dtype)
    values = np.squeeze(values, axis=tuple(i for i, flag in enumerate(active) if not flag))
    interpolator = RegularGridInterpolator(
        points=tuple(axis for axis, flag in zip(axes, active, strict=True) if flag),
        values=values,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    names = ("flow_rate", "thp", "water_fraction", "gas_fraction", "artificial_lift_quantity")
    given = [np.atleast_1d(point.get(name, 0.0)) for name in names]
    shape = np.broadcast_shapes(*(a.shape for a, flag in zip(given, active, strict=True) if flag))
    columns = [
        np.broadcast_to(a, shape).ravel() for a, flag in zip(given, active, strict=True) if flag
    ]
    result = interpolator(np.column_stack(columns)).reshape(shape)
    return result.astype(table.dtype, copy=False)


def invert_with_the_interpolator(table: VFPTable, *, bhp: Number, **point: Number) -> Number:
    """The tubing head pressure by evaluating the table at each THP and interpolating."""
    from bores.wells.hydraulics.vfp import interpolate_thp_from_bhp

    thps = table._data.thps
    bhps = np.asarray(query_with_scipy(table, thp=thps, **point), dtype=np.float64)
    return interpolate_thp_from_bhp(bhp=bhp, bhps=bhps, thps=thps)


class TestCompiledBhpLookup:
    """The table's own BHP lookup gives what SciPy's linear interpolator gives, bit for bit."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize(
        ("water_count", "gas_count", "lift_count"),
        [(3, 3, 2), (1, 3, 2), (3, 1, 2), (3, 3, 1), (1, 1, 1), (2, 1, 1)],
    )
    def test_points_inside_on_the_nodes_and_beyond_the_axes_give_the_same_bhp(
        self, dtype: type[np.floating], water_count: int, gas_count: int, lift_count: int
    ) -> None:
        table = full_table(
            dtype=dtype, water_count=water_count, gas_count=gas_count, lift_count=lift_count
        )
        rng = np.random.default_rng(17)
        count = 400
        choices = {
            "flow_rate": [10.0, 100.0, 500.0, 2000.0],
            "thp": [100.0, 200.0, 350.0, 600.0],
            "water_fraction": [0.0, 0.3, 0.8],
            "gas_fraction": [50.0, 500.0, 2000.0],
            "artificial_lift_quantity": [0.0, 5.0],
        }
        ranges = {
            "flow_rate": (-100.0, 4000.0),
            "thp": (-50.0, 900.0),
            "water_fraction": (-0.3, 1.3),
            "gas_fraction": (-100.0, 3000.0),
            "artificial_lift_quantity": (-3.0, 9.0),
        }
        point = {}
        for name, nodes in choices.items():
            on_nodes = rng.choice(nodes, count)
            anywhere = rng.uniform(*ranges[name], count)
            point[name] = np.where(rng.random(count) < 0.3, on_nodes, anywhere)
        expected = query_with_scipy(table, **point)
        actual = table.query(**point)
        assert actual.dtype == expected.dtype
        if (water_count, gas_count, lift_count) == (1, 1, 1) and dtype == np.float64:
            # SciPy evaluates a two-axis table with its own formula, which orders the products
            # differently, so the two agree to the last digit or two but not bit for bit
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)
        else:
            assert np.array_equal(actual, expected)

    def test_a_scalar_point_gives_a_scalar_and_a_broadcast_one_gives_the_broadcast_shape(
        self,
    ) -> None:
        table = full_table(dtype=np.float64)
        scalar = table.query(flow_rate=120.0, thp=250.0, water_fraction=0.1)
        assert isinstance(scalar, float)
        assert scalar == query_with_scipy(table, flow_rate=120.0, thp=250.0, water_fraction=0.1)[0]
        flows = np.array([[10.0], [300.0]])
        thps = np.array([150.0, 250.0, 700.0])
        grid = table.query(flow_rate=flows, thp=thps)
        assert grid.shape == (2, 3)
        assert np.array_equal(grid, query_with_scipy(table, flow_rate=flows, thp=thps))

    def test_a_value_given_for_a_single_valued_axis_is_ignored(self) -> None:
        table = full_table(dtype=np.float64, water_count=1)
        with_value = table.query(flow_rate=120.0, thp=250.0, water_fraction=0.7)
        without = table.query(flow_rate=120.0, thp=250.0)
        assert with_value == without


class TestCompiledThpLookup:
    """The compiled inversion of a table gives what evaluating the interpolator gives."""

    @staticmethod
    def points(*, count: int) -> list[dict[str, Number]]:
        rng = np.random.default_rng(11)
        # Inside the axes, on their nodes and well beyond both ends.
        flows = np.concatenate([rng.uniform(-100.0, 4000.0, count), [10.0, 100.0, 2000.0]])
        return [
            {
                "flow_rate": float(flow),
                "water_fraction": float(rng.choice([rng.uniform(-0.2, 1.2), 0.0, 0.3, 0.8])),
                "gas_fraction": float(rng.choice([rng.uniform(-100.0, 3000.0), 50.0, 2000.0])),
                "artificial_lift_quantity": float(rng.choice([rng.uniform(-3.0, 9.0), 0.0, 5.0])),
            }
            for flow in flows
        ]

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_the_thp_matches_the_interpolator_bit_for_bit_inside_and_outside_the_table(
        self, dtype: type[np.floating]
    ) -> None:
        table = full_table(dtype=dtype)
        rng = np.random.default_rng(5)
        for point in self.points(count=150):
            for bhp in rng.uniform(300.0, 3500.0, 3):
                expected = invert_with_the_interpolator(table, bhp=float(bhp), **point)
                actual = table.get_thp(bhp=float(bhp), **point)
                assert np.array_equal(actual, expected), point

    def test_a_table_whose_bhp_falls_with_thp_is_refused_with_the_error_naming_the_point(
        self,
    ) -> None:
        table = full_table(dtype=np.float64, rising=False)
        with pytest.raises(ValidationError, match="does not increase strictly"):
            table.get_thp(bhp=1000.0, flow_rate=100.0)

    def test_a_point_that_makes_the_extrapolated_bhp_stop_rising_is_refused(self) -> None:
        table = full_table(dtype=np.float64)
        with pytest.raises(ValidationError, match="does not increase strictly"):
            # Past the last flow rate the THP slope falls linearly, and goes negative
            table.get_thp(bhp=1000.0, flow_rate=1e5)

    def test_a_table_that_warns_on_extrapolation_still_gives_the_same_thp(self) -> None:
        table = full_table(dtype=np.float64)
        warning_table = VFPTable(table._data, warn_on_extrapolation=True)
        point = {"flow_rate": 100.0, "gas_fraction": 500.0, "water_fraction": 0.3}
        assert warning_table.get_thp(bhp=900.0, **point) == table.get_thp(bhp=900.0, **point)


def reference_lookup_variables(
    table: VFPTable, *, oil: Number, water: Number, gas: Number
) -> tuple[Number, Number, Number]:
    """The flow, water and gas values written out from the definitions of each axis type."""
    oil, water, gas = abs(oil), abs(water), abs(gas)
    liquid = oil + water
    flow = {
        VFPFlowType.OIL: oil,
        VFPFlowType.LIQUID: liquid,
        VFPFlowType.WATER: water,
        VFPFlowType.GAS: gas,
    }[table.flow_type]
    if table.well_type == WellType.INJECTOR:
        return flow, 0.0, 0.0

    def ratio(numerator: Number, denominator: Number, axis: np.ndarray) -> Number:
        if denominator > 0.0:
            return numerator / denominator
        return axis[-1] if numerator > 0.0 else 0.0

    water_pair = {
        VFPWaterFractionType.WATER_CUT: (water, liquid),
        VFPWaterFractionType.WATER_OIL_RATIO: (water, oil),
        VFPWaterFractionType.WATER_GAS_RATIO: (water, gas),
    }[table.water_fraction_type]
    gas_pair = {
        VFPGasFractionType.GAS_OIL_RATIO: (gas, oil),
        VFPGasFractionType.GAS_LIQUID_RATIO: (gas, liquid),
        VFPGasFractionType.OIL_GAS_RATIO: (oil, gas),
    }[table.gas_fraction_type]
    return (
        flow,
        ratio(*water_pair, table._data.water_fractions),
        ratio(*gas_pair, table._data.gas_fractions),
    )


class TestCompiledLookupVariables:
    """The compiled flow, water and gas values give what each axis type's definition gives."""

    RATES: typing.ClassVar[list[tuple[Number, Number, Number]]] = [
        (100.0, -25.0, 5000.0),
        (0.0, 5.0, 10.0),
        (7.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 3.0, 0.0),
        (4.0, 0.0, 2.0),
    ]

    @pytest.mark.parametrize("water_type", list(VFPWaterFractionType))
    @pytest.mark.parametrize("gas_type", list(VFPGasFractionType))
    @pytest.mark.parametrize(
        ("well_type", "flow_type"),
        [
            (WellType.PRODUCER, VFPFlowType.OIL),
            (WellType.PRODUCER, VFPFlowType.LIQUID),
            (WellType.PRODUCER, VFPFlowType.GAS),
            (WellType.INJECTOR, VFPFlowType.OIL),
            (WellType.INJECTOR, VFPFlowType.WATER),
            (WellType.INJECTOR, VFPFlowType.GAS),
        ],
    )
    def test_every_combination_of_axis_types_matches_its_definition(
        self,
        water_type: VFPWaterFractionType,
        gas_type: VFPGasFractionType,
        well_type: WellType,
        flow_type: VFPFlowType,
    ) -> None:
        base = full_table(dtype=np.float64)
        table = VFPTable(
            attrs.evolve(
                base._data,
                well_type=well_type,
                flow_type=flow_type,
                water_fraction_type=water_type,
                gas_fraction_type=gas_type,
            )
        )
        for oil, water, gas in self.RATES:
            lookup = table.get_lookup_variables(oil_rate=oil, water_rate=water, gas_rate=gas)
            expected = reference_lookup_variables(table, oil=oil, water=water, gas=gas)
            assert tuple(lookup) == expected
