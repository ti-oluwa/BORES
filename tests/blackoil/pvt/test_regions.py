"""Tests for `bores.blackoil.pvt.regions`."""

import numpy as np
import pytest

from bores.blackoil.pvt.regions import PVT, PVTRegion
from bores.constants import c
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import FloatArray, Number, OneDimension, Phases, UnitSystem

TEMPERATURE = 200.0
T = np.array([TEMPERATURE])
RB_PER_MSCF_TO_FT3_PER_SCF = 5.614583 / 1000.0
"""A gas formation volume factor in rb/Mscf, in rcf/scf."""

PVTO = """PVTO
 0.2 1000 1.20 1.0 /
 0.5 2000 1.30 0.9 /
 0.9 3000 1.40 0.8 /
 1.2 4000 1.50 0.7
     5000 1.45 0.8 /
/
"""
PVTG = """PVTG
 1000  0.00030 3.200 0.0140
       0.00000 3.150 0.0138 /
 2000  0.00060 1.500 0.0170
       0.00020 1.480 0.0165
       0.00000 1.470 0.0160 /
 3000  0.00090 1.000 0.0200
       0.00030 0.980 0.0190
       0.00000 0.970 0.0185 /
 4000  0.00110 0.760 0.0230
       0.00040 0.740 0.0220
       0.00000 0.730 0.0210 /
/
"""
PVTW = "PVTW\n 4000 1.03 3e-6 0.3 2e-6 /\n"
DENSITY = "DENSITY\n 53 64 0.05 /\n"
DENSITY_TWO_REGIONS = "DENSITY\n 53 64 0.05 /\n 53 64 0.05 /\n"
PVTW_TWO_REGIONS = "PVTW\n 4000 1.03 3e-6 0.3 2e-6 /\n 4000 1.03 3e-6 0.3 2e-6 /\n"


def make_deck(
    props: str, *, phases: str = "OIL\nGAS\nWATER\nDISGAS\nVAPOIL", unit: str = "FIELD"
) -> DeckFile:
    return DeckFile(f"RUNSPEC\n{unit}\n{phases}\nGRID\nPROPS\n{props}")


@pytest.fixture(scope="module")
def pvt() -> PVT:
    deck = make_deck(PVTO + PVTG + PVTW + DENSITY)
    return PVT.from_deck(deck, temperature=TEMPERATURE)


def at(pressure: Number) -> FloatArray[OneDimension]:
    return np.array([float(pressure)])  # type: ignore[return-value]


class TestLiveOil:
    """`PVTO`: saturated rows, with the gas given in Mscf/STB."""

    @pytest.mark.parametrize(
        ("pressure", "rs_mscf", "bo", "viscosity"),
        [(1000.0, 0.2, 1.20, 1.0), (2000.0, 0.5, 1.30, 0.9), (4000.0, 1.2, 1.50, 0.7)],
    )
    def test_a_saturated_row_is_read_back(
        self, pvt: PVT, pressure: Number, rs_mscf: Number, bo: Number, viscosity: Number
    ) -> None:
        oil = pvt.region(1).tables.oil
        assert oil is not None
        saturated = dict(solution_gor=at(rs_mscf * 1000.0), bubble_point_pressure=at(pressure))
        assert oil.solution_gas_to_oil_ratio(at(pressure), T, **saturated) == pytest.approx(
            rs_mscf * 1000.0
        )
        assert oil.formation_volume_factor(at(pressure), T, **saturated) == pytest.approx(bo)
        assert oil.viscosity(at(pressure), T, **saturated) == pytest.approx(viscosity)

    def test_the_undersaturated_branch_follows_the_rows_of_its_own_rs(self, pvt: PVT) -> None:
        oil = pvt.region(1).tables.oil
        assert oil is not None
        undersaturated = dict(solution_gor=at(1200.0), bubble_point_pressure=at(4000.0))
        assert oil.formation_volume_factor(at(5000.0), T, **undersaturated) == pytest.approx(1.45)
        assert oil.viscosity(at(5000.0), T, **undersaturated) == pytest.approx(0.8)
        # The oil compresses above its bubble point
        assert oil.formation_volume_factor(at(4500.0), T, **undersaturated) == pytest.approx(
            1.475, rel=2e-3
        )

    def test_the_bubble_point_follows_the_rs(self, pvt: PVT) -> None:
        oil = pvt.region(1).tables.oil
        assert oil is not None
        assert oil.bubble_point_pressure(temperature=T, solution_gor=at(500.0)) == pytest.approx(
            2000.0, rel=1e-3
        )

    def test_the_stock_tank_density_comes_from_density(self, pvt: PVT) -> None:
        region = pvt.region(1)
        assert region.tables.oil is not None
        assert region.tables.oil.stock_tank_oil_density == pytest.approx(53.0)
        assert region.tables.oil.stock_tank_gas_density == pytest.approx(0.05)


class TestWetGas:
    """`PVTG`: dew point rows with the oil in the gas given in STB/Mscf."""

    @pytest.mark.parametrize(
        ("pressure", "bg_rb_per_mscf", "viscosity", "rv_stb_per_mscf"),
        [
            (1000.0, 3.2, 0.014, 3.0e-4),
            (2000.0, 1.5, 0.017, 6.0e-4),
            (3000.0, 1.0, 0.020, 9.0e-4),
            (4000.0, 0.76, 0.023, 1.1e-3),
        ],
    )
    def test_a_dew_point_row_is_read_back(
        self,
        pvt: PVT,
        pressure: Number,
        bg_rb_per_mscf: Number,
        viscosity: Number,
        rv_stb_per_mscf: Number,
    ) -> None:
        gas = pvt.region(1).tables.gas
        assert gas is not None
        assert gas.formation_volume_factor(at(pressure), T) == pytest.approx(
            bg_rb_per_mscf * RB_PER_MSCF_TO_FT3_PER_SCF, rel=1e-6
        )
        assert gas.viscosity(at(pressure), T) == pytest.approx(viscosity)
        assert gas.vaporized_oil_gas_ratio(at(pressure), T) == pytest.approx(
            rv_stb_per_mscf / 1000.0
        )

    def test_the_gas_above_its_dew_point_follows_its_own_rv(self, pvt: PVT) -> None:
        gas = pvt.region(1).tables.gas
        assert gas is not None
        rv = at(3.0e-4 / 1000.0)
        assert gas.formation_volume_factor(at(3000.0), T, vaporized_oil_ratio=rv) == pytest.approx(
            0.98 * RB_PER_MSCF_TO_FT3_PER_SCF, rel=1e-6
        )
        assert gas.viscosity(at(3000.0), T, vaporized_oil_ratio=rv) == pytest.approx(0.019)

    def test_a_pressure_group_continues_its_end_slope_past_its_own_largest_rv(
        self, pvt: PVT
    ) -> None:
        """Held flat there, the table would jump where a cell crosses the dew curve."""
        gas = pvt.region(1).tables.gas
        assert gas is not None
        # The 1000 psi group ends at Rv 3e-4 (Bg 3.2) and falls 0.05 per 3e-4 toward Rv 0
        beyond = at(6.0e-4 / 1000.0)
        bg = gas.formation_volume_factor(
            at(1000.0), T, vaporized_oil_ratio=beyond, saturated=np.array([False])
        )
        assert bg == pytest.approx(3.25 * RB_PER_MSCF_TO_FT3_PER_SCF, rel=1e-6)

    @pytest.mark.parametrize("pressure", [1000.0, 2000.0])
    def test_a_group_of_one_row_keeps_the_relative_change_of_the_next_group_with_a_branch(
        self, pressure: Number
    ) -> None:
        """Dry gas in a wet-gas table must not be read with the volume of the dew-point gas."""
        pvtg = """PVTG
 1000  0.00030 3.200 0.0140 /
 2000  0.00060 1.500 0.0170 /
 3000  0.00090 1.000 0.0200
       0.00000 0.900 0.0150 /
 4000  0.00110 0.760 0.0230
       0.00000 0.750 0.0225 /
/
"""
        gas = (
            PVT
            .from_deck(
                make_deck(PVTO + pvtg + PVTW + DENSITY),
                temperature=TEMPERATURE,
            )
            .region(1)
            .tables.gas
        )
        assert gas is not None
        rv_saturated, bg, viscosity = {
            1000.0: (3.0e-4, 3.200, 0.0140),
            2000.0: (6.0e-4, 1.500, 0.0170),
        }[pressure]
        # Dry gas lies `rv_saturated` below the dew point, between the dew-point row and a row at
        # the same distance below it on the 3000 psi group's relative change (Bg x 0.9, mu x 0.75).
        # `1/B` and `1/(B*mu)` are linear in `Rv` between them.
        toward_dew_point = 1.0 - rv_saturated / 9.0e-4
        low_bg, low_viscosity = 0.9 * bg, 0.75 * viscosity
        inverse_bg = (1.0 - toward_dew_point) / low_bg + toward_dew_point / bg
        inverse_product = (1.0 - toward_dew_point) / (
            low_bg * low_viscosity
        ) + toward_dew_point / (bg * viscosity)
        undersaturated = dict(vaporized_oil_ratio=at(0.0), saturated=np.array([False]))
        assert gas.formation_volume_factor(at(pressure), T, **undersaturated) == pytest.approx(
            RB_PER_MSCF_TO_FT3_PER_SCF / inverse_bg, rel=1e-6
        )
        assert gas.viscosity(at(pressure), T, **undersaturated) == pytest.approx(
            inverse_bg / inverse_product
        )

    def test_the_dew_point_follows_the_rv(self, pvt: PVT) -> None:
        gas = pvt.region(1).tables.gas
        assert gas is not None
        assert gas.dew_point_pressure(T, vaporized_oil_ratio=at(3.0e-4 / 1000.0)) == pytest.approx(
            1000.0
        )

    def test_the_density_holds_the_oil_vaporized_in_the_gas(self, pvt: PVT) -> None:
        gas = pvt.region(1).tables.gas
        assert gas is not None
        bg = 1.0 * RB_PER_MSCF_TO_FT3_PER_SCF
        rv = 0.9e-3 / 1000.0
        expected = (0.05 + rv * 53.0 * c.BARRELS_TO_CUBIC_FEET) / bg
        assert gas.density(at(3000.0), T) == pytest.approx(expected, rel=1e-6)


class TestWater:
    """`PVTW`: a reference state with a compressibility and a viscosibility."""

    def test_the_reference_pressure_gives_the_reference_values(self, pvt: PVT) -> None:
        water = pvt.region(1).tables.water
        assert water is not None
        assert water.formation_volume_factor(at(4000.0), T) == pytest.approx(1.03, rel=1e-6)
        assert water.viscosity(at(4000.0), T) == pytest.approx(0.3, rel=1e-6)

    @pytest.mark.parametrize("pressure", [2000.0, 5000.0, 8000.0])
    def test_the_values_follow_the_series_of_the_compressibility_and_viscosibility(
        self, pvt: PVT, pressure: Number
    ) -> None:
        water = pvt.region(1).tables.water
        assert water is not None
        dp = pressure - 4000.0
        x = 3e-6 * dp
        y = (3e-6 - 2e-6) * dp
        expected_bw = 1.03 / (1.0 + x + 0.5 * x * x)
        expected_mu = 0.3 * (1.0 + x + 0.5 * x * x) / (1.0 + y + 0.5 * y * y)
        assert water.formation_volume_factor(at(pressure), T) == pytest.approx(
            expected_bw, rel=1e-4
        )
        assert water.viscosity(at(pressure), T) == pytest.approx(expected_mu, rel=1e-4)

    @pytest.mark.parametrize("pressure", [1000.0, 3000.0, 9000.0])
    def test_a_reference_at_atmospheric_pressure_still_covers_the_reservoir(
        self, pressure: Number
    ) -> None:
        pvdo = "PVDO\n 500 1.30 1.2\n 2000 1.25 1.3\n 5000 1.20 1.5 /\n"
        deck = make_deck(pvdo + "PVTW\n 14.7 1.0 3e-6 0.5 0 /\n" + DENSITY, phases="OIL\nWATER")
        water = PVT.from_deck(deck, temperature=TEMPERATURE).region(1).tables.water
        assert water is not None
        x = 3e-6 * (pressure - 14.7)
        assert water.formation_volume_factor(at(pressure), T) == pytest.approx(
            1.0 / (1.0 + x + 0.5 * x * x), rel=1e-4
        )

    def test_a_pressure_far_below_the_reference_still_reads_the_series(self, pvt: PVT) -> None:
        water = pvt.region(1).tables.water
        assert water is not None
        x = 3e-6 * (c.STANDARD_PRESSURE_PSI - 4000.0)
        assert water.formation_volume_factor(at(c.STANDARD_PRESSURE_PSI), T) == pytest.approx(
            1.03 / (1.0 + x + 0.5 * x * x), rel=1e-6
        )

    def test_the_density_is_the_stock_tank_density_over_the_formation_volume_factor(
        self, pvt: PVT
    ) -> None:
        water = pvt.region(1).tables.water
        assert water is not None
        assert water.density(at(4000.0), T) == pytest.approx(64.0 / 1.03, rel=1e-5)


class TestDeadOil:
    """`PVDO` and `PVCDO`: oil with no dissolved gas."""

    PVDO = "PVDO\n 500 1.30 1.2\n 2000 1.25 1.3\n 5000 1.20 1.5 /\n"

    def test_the_rows_are_read_with_no_dissolved_gas(self) -> None:
        deck = make_deck(self.PVDO + PVTW + DENSITY, phases="OIL\nWATER")
        oil = PVT.from_deck(deck, temperature=TEMPERATURE).region(1).tables.oil
        assert oil is not None
        assert oil.formation_volume_factor(at(2000.0), T) == pytest.approx(1.25)
        assert oil.viscosity(at(5000.0), T) == pytest.approx(1.5)
        assert oil.density(at(2000.0), T) == pytest.approx(53.0 / 1.25)

    def test_rows_out_of_order_are_sorted(self) -> None:
        text = "PVDO\n 5000 1.20 1.5\n 500 1.30 1.2 /\n"
        deck = make_deck(text + PVTW + DENSITY, phases="OIL\nWATER")
        oil = PVT.from_deck(deck, temperature=TEMPERATURE).region(1).tables.oil
        assert oil is not None
        assert oil.formation_volume_factor(at(500.0), T) == pytest.approx(1.30)

    @pytest.mark.parametrize("pressure", [1000.0, 4000.0, 9000.0])
    def test_pvcdo_follows_the_series_of_the_compressibility_and_viscosibility(
        self, pressure: Number
    ) -> None:
        deck = make_deck(
            "PVCDO\n 4000 1.35 1e-5 0.8 3e-6 /\n" + PVTW + DENSITY, phases="OIL\nWATER"
        )
        oil = PVT.from_deck(deck, temperature=TEMPERATURE).region(1).tables.oil
        assert oil is not None
        dp = pressure - 4000.0
        x = 1e-5 * dp
        y = (1e-5 - 3e-6) * dp
        assert oil.formation_volume_factor(at(pressure), T) == pytest.approx(
            1.35 / (1.0 + x + 0.5 * x * x), rel=2e-3
        )
        assert oil.viscosity(at(pressure), T) == pytest.approx(
            0.8 * (1.0 + x + 0.5 * x * x) / (1.0 + y + 0.5 * y * y), rel=2e-3
        )

    @pytest.mark.parametrize("pressure", [3000.0, 9000.0])
    def test_a_pvcdo_reference_at_atmospheric_pressure_still_covers_the_reservoir(
        self, pressure: Number
    ) -> None:
        deck = make_deck(
            "PVCDO\n 14.7 1.35 1e-5 0.8 3e-6 /\n" + PVTW + DENSITY, phases="OIL\nWATER"
        )
        oil = PVT.from_deck(deck, temperature=TEMPERATURE).region(1).tables.oil
        assert oil is not None
        x = 1e-5 * (pressure - 14.7)
        assert oil.formation_volume_factor(at(pressure), T) == pytest.approx(
            1.35 / (1.0 + x + 0.5 * x * x), rel=1e-4
        )


class TestRegions:
    """A region is found by its number."""

    def test_the_deck_gives_one_region_with_every_table(self, pvt: PVT) -> None:
        assert pvt.n_regions == 1
        region = pvt.region(1)
        assert isinstance(region, PVTRegion)
        assert region.tables.oil is not None
        assert region.tables.gas is not None
        assert region.tables.water is not None

    def test_a_region_that_does_not_exist_is_reported_with_those_that_do(self, pvt: PVT) -> None:
        with pytest.raises(KeyError, match="Available regions: \\[1\\]"):
            pvt.region(2)

    def test_a_pvt_is_indexed_and_iterated_by_region_number(self, pvt: PVT) -> None:
        assert pvt[1] is pvt.region(1)
        assert list(pvt) == [1]
        assert len(pvt) == 1
        assert 1 in pvt
        assert 2 not in pvt

    @pytest.mark.parametrize(
        ("water", "density", "missing"),
        [
            ("PVTW\n 4000 1.03 3e-6 0.3 2e-6 /\n", DENSITY_TWO_REGIONS, "water"),
            (PVTW_TWO_REGIONS, DENSITY, "DENSITY"),
        ],
        ids=["water", "density"],
    )
    def test_a_table_given_for_fewer_regions_than_the_deck_has_is_reported(
        self, water: str, density: str, missing: str
    ) -> None:
        pvdo = "PVDO\n" + 2 * " 500 1.30 1.2\n 2000 1.25 1.3\n 5000 1.20 1.5 /\n"
        deck = make_deck(pvdo + water + density, phases="OIL\nWATER")
        with pytest.raises(ValidationError, match=missing):
            PVT.from_deck(deck, temperature=TEMPERATURE)

    def test_a_pvt_with_an_oil_table_has_oil(self, pvt: PVT) -> None:
        assert pvt.has_oil

    def test_without_a_region_it_cannot_be_built(self) -> None:
        with pytest.raises(ValidationError, match="at least one entry"):
            PVT({})

    def test_a_deck_without_oil_pvt_keywords_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="need PVT keywords"):
            PVT.from_deck(make_deck(PVTG + PVTW + DENSITY), temperature=TEMPERATURE)


class TestUnitSystem:
    """The tables are in the deck's unit system, and convert to another."""

    def test_the_unit_system_is_the_decks(self, pvt: PVT) -> None:
        assert pvt.unit_system is UnitSystem.FIELD
        assert pvt.region(1).tables.unit_system is UnitSystem.FIELD

    @pytest.mark.parametrize("target", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_converted_tables_give_the_values_of_the_originals_in_the_new_units(
        self, pvt: PVT, target: UnitSystem
    ) -> None:
        from bores.units import get_conversion_factors

        factors = get_conversion_factors(UnitSystem.FIELD, target)
        converted = pvt.convert(target)
        assert converted.unit_system is target
        water, original = converted.region(1).tables.water, pvt.region(1).tables.water
        assert water is not None and original is not None
        pressure = at(3000.0)
        temperature = at(TEMPERATURE * factors["temperature"] + factors["temperature_offset"])
        assert water.viscosity(pressure * factors["pressure"], temperature) == pytest.approx(
            float(original.viscosity(pressure, T)) * factors["viscosity"],  # type: ignore[arg-type]
            rel=1e-4,  # type: ignore[arg-type]
        )
        assert water.formation_volume_factor(
            pressure * factors["pressure"], temperature
        ) == pytest.approx(
            float(original.formation_volume_factor(pressure, T)) * factors["liquid_fvf"],  # type: ignore[arg-type]
            rel=1e-4,  # type: ignore[arg-type]
        )

    @pytest.mark.parametrize("target", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_every_property_of_oil_and_gas_is_converted_by_its_own_factor(
        self, pvt: PVT, target: UnitSystem
    ) -> None:
        from bores.units import get_conversion_factors

        factors = get_conversion_factors(UnitSystem.FIELD, target)
        tables, converted = pvt.region(1).tables, pvt.convert(target).region(1).tables
        assert tables.oil is not None and converted.oil is not None
        assert tables.gas is not None and converted.gas is not None
        pressure = at(3500.0)
        converted_pressure = pressure * factors["pressure"]
        temperature = at(TEMPERATURE * factors["temperature"] + factors["temperature_offset"])
        oil_state = dict(solution_gor=at(900.0), bubble_point_pressure=at(3000.0))
        converted_oil_state = dict(
            solution_gor=at(900.0 * factors["gas_oil_ratio"]),
            bubble_point_pressure=at(3000.0 * factors["pressure"]),
        )
        gas_state = dict(vaporized_oil_ratio=at(4.0e-7))
        converted_gas_state = dict(vaporized_oil_ratio=at(4.0e-7 * factors["oil_gas_ratio"]))

        def value(table: object, name: str, p: object, t: object, **state: object) -> float:
            return float(np.squeeze(getattr(table, name)(p, t, **state)))

        expectations = [
            ("oil", "formation_volume_factor", factors["liquid_fvf"]),
            ("oil", "viscosity", factors["viscosity"]),
            ("oil", "density", factors["density"]),
            ("oil", "compressibility", factors["compressibility"]),
            ("oil", "solution_gas_to_oil_ratio", factors["gas_oil_ratio"]),
            ("gas", "formation_volume_factor", factors["gas_fvf"]),
            ("gas", "viscosity", factors["viscosity"]),
            ("gas", "density", factors["density"]),
            ("gas", "vaporized_oil_gas_ratio", factors["oil_gas_ratio"]),
        ]
        for phase, name, factor in expectations:
            original = getattr(tables, phase)
            other = getattr(converted, phase)
            state = oil_state if phase == "oil" else gas_state
            other_state = converted_oil_state if phase == "oil" else converted_gas_state
            if name == "vaporized_oil_gas_ratio":
                state, other_state = {}, {}
            expected = value(original, name, pressure, T, **state) * factor
            actual = value(other, name, converted_pressure, temperature, **other_state)
            assert actual == pytest.approx(expected, rel=2e-3), f"{phase} {name}"

    def test_converting_to_its_own_unit_system_keeps_the_tables(self, pvt: PVT) -> None:
        converted = pvt.convert(UnitSystem.FIELD)
        assert converted.unit_system is UnitSystem.FIELD
        assert converted.region(1).tables.oil is pvt.region(1).tables.oil


def make_phases(
    *, oil: bool = True, water: bool = True, gas: bool = True, **flags: bool
) -> Phases:
    return Phases(oil=oil, water=water, gas=gas, **flags)


class TestPhasesFromTables:
    """What the tables hold says which phases a model has and what moves between them."""

    def test_live_oil_and_wet_gas_exchange_gas_and_oil(self, pvt: PVT) -> None:
        assert pvt.infer_phases() == make_phases(dissolved_gas_in_oil=True, vaporized_oil=True)

    def test_dead_oil_and_dry_gas_exchange_nothing(self) -> None:
        deck = make_deck(
            "PVDO\n 1000 1.2 1.0\n 3000 1.1 1.1 /\nPVDG\n 1000 3.2 0.014\n 3000 1.0 0.02 /\n"
            + PVTW
            + DENSITY,
            phases="OIL\nGAS\nWATER",
        )
        assert PVT.from_deck(deck, temperature=TEMPERATURE).infer_phases() == make_phases()

    def test_a_phase_without_a_table_is_not_there(self) -> None:
        deck = make_deck(
            "PVDO\n 1000 1.2 1.0\n 3000 1.1 1.1 /\n" + PVTW + DENSITY, phases="OIL\nWATER"
        )
        pvt = PVT.from_deck(deck, temperature=TEMPERATURE)
        assert pvt.infer_phases() == make_phases(gas=False)

    def test_declaring_less_than_the_tables_hold_is_allowed(self, pvt: PVT) -> None:
        assert pvt.check_phases(make_phases()) == []

    @pytest.mark.parametrize(
        ("phases", "message"),
        [
            (make_phases(vaporized_water=True), "vaporized_water=False"),
            (make_phases(gas=False, dissolved_gas_in_oil=True), "gas=True"),
        ],
    )
    def test_declaring_what_cannot_be_is_listed_with_what_to_set(
        self, pvt: PVT, phases: Phases, message: str
    ) -> None:
        assert any(message in problem for problem in pvt.check_phases(phases))
