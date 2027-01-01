"""Tests for `bores.blackoil.pvt.tabulated`."""

import typing

import numpy as np
import pytest

from bores.blackoil.pvt.regions import PVT
from bores.blackoil.pvt.tabulated import (
    DeadOil,
    DryGas,
    LiveOil,
    SurfaceDensities,
    WaterPVT,
    WetGas,
    build_pvt,
)
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import UnitSystem
from tests.factories import SPE1_DECK

TEMPERATURE = 200.0
DENSITIES = SurfaceDensities(oil=53.0, water=64.0, gas=0.05)
WATER = WaterPVT(reference_pressure=4000.0, fvf=1.03, compressibility=3e-6, viscosity=0.3)
SOLUTION_GOR = [0.2, 0.5, 0.9, 0.9]
"""`Rs` in Mscf/STB."""

PRESSURE = [1000.0, 2000.0, 3000.0, 4000.0]
OIL_FVF = [1.2, 1.3, 1.4, 1.38]
OIL_VISCOSITY = [1.0, 0.9, 0.8, 0.85]
GAS_FVF = [3.2, 1.5, 1.0, 0.76]
"""`Bg` in rb/Mscf."""

GAS_VISCOSITY = [0.014, 0.017, 0.02, 0.023]


def live_oil(**overrides: typing.Any) -> LiveOil:
    arguments: dict[str, typing.Any] = dict(
        solution_gor=SOLUTION_GOR,
        pressure=PRESSURE,
        fvf=OIL_FVF,
        viscosity=OIL_VISCOSITY,
        solution_gor_unit="Mscf/STB",
    )
    return LiveOil(**{**arguments, **overrides})


def dry_gas(**overrides: typing.Any) -> DryGas:
    arguments: dict[str, typing.Any] = dict(
        pressure=PRESSURE, fvf=GAS_FVF, viscosity=GAS_VISCOSITY, fvf_unit="rb/Mscf"
    )
    return DryGas(**{**arguments, **overrides})


def assert_same_tables(first: PVT, second: PVT, *, exact: bool = True) -> None:
    """Compares every array of every table, and the static properties."""
    one, two = first.region(1), second.region(1)
    assert one.static == two.static
    for name in ("oil", "water", "gas"):
        table, other = getattr(one.tables, name), getattr(two.tables, name)
        assert (table is None) == (other is None)
        if table is None:
            continue
        data, expected = table._data.dump(), other._data.dump()
        assert data.keys() == expected.keys()
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                if exact:
                    assert np.array_equal(value, expected[key]), (name, key)
                else:
                    assert value == pytest.approx(expected[key], rel=1e-12), (name, key)


@pytest.mark.integration
class TestAgainstADeck:
    """The numbers of SPE1, given as columns, build the tables its deck builds."""

    def test_the_tables_are_the_same_bit_for_bit(self) -> None:
        deck = DeckFile(SPE1_DECK, encoding="utf-8")
        from_deck = PVT.from_deck(deck, temperature=TEMPERATURE)
        pvto = typing.cast("list[dict[str, float]]", deck.get("PVTO")[0])
        pvdg = typing.cast("list[dict[str, float]]", deck.get("PVDG")[0])
        pvtw = deck.get("PVTW")[0][0]
        density = deck.get_shared("DENSITY")[0][0]
        columns = ("solution_gor", "pressure", "fvf", "viscosity")
        built = build_pvt(
            oil=LiveOil(
                **{name: [row[name] for row in pvto] for name in columns},
                solution_gor_unit="Mscf/STB",
            ),
            gas=DryGas(
                **{name: [row[name] for row in pvdg] for name in columns[1:]}, fvf_unit="rb/Mscf"
            ),
            water=WaterPVT(
                reference_pressure=pvtw["reference_pressure"],
                fvf=pvtw["fvf"],
                compressibility=pvtw["compressibility"],
                viscosity=pvtw["viscosity"],
                viscosibility=pvtw.get("viscosibility", 0.0),
            ),
            densities=SurfaceDensities(**density),
            temperature=TEMPERATURE,
        )
        assert_same_tables(built, from_deck)


class TestUnits:
    """A gas amount is the same table in whichever unit it is stated."""

    @pytest.mark.parametrize(
        ("oil", "gas"),
        [
            (
                {"solution_gor": [1000 * v for v in SOLUTION_GOR], "solution_gor_unit": "scf/STB"},
                {},
            ),
            ({}, {"fvf": [v / 1000 for v in GAS_FVF], "fvf_unit": "rb/scf"}),
            ({}, {"fvf": [v * 5.614583 / 1000 for v in GAS_FVF], "fvf_unit": "ft3/scf"}),
        ],
    )
    def test_the_tables_agree(
        self, oil: dict[str, typing.Any], gas: dict[str, typing.Any]
    ) -> None:
        shared: dict[str, typing.Any] = dict(
            water=WATER, densities=DENSITIES, temperature=TEMPERATURE
        )
        stated = build_pvt(oil=live_oil(**oil), gas=dry_gas(**gas), **shared)
        usual = build_pvt(oil=live_oil(), gas=dry_gas(), **shared)
        assert_same_tables(stated, usual, exact=False)

    def test_a_field_table_must_say_its_unit(self) -> None:
        with pytest.raises(ValidationError, match="'Mscf/STB'"):
            build_pvt(
                oil=live_oil(solution_gor_unit=None),
                densities=DENSITIES,
                temperature=TEMPERATURE,
            )

    def test_a_metric_table_need_not(self) -> None:
        pvt = build_pvt(
            gas=dry_gas(fvf_unit=None),
            densities=DENSITIES,
            temperature=90.0,
            unit_system=UnitSystem.METRIC,
        )
        assert pvt.unit_system == UnitSystem.METRIC

    def test_a_unit_of_another_system_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="rm3/sm3"):
            build_pvt(
                gas=dry_gas(),
                densities=DENSITIES,
                temperature=90.0,
                unit_system=UnitSystem.METRIC,
            )


class TestFluids:
    """Each kind of fluid builds, and gives the model its phases."""

    def test_wet_gas_and_live_oil_exchange_gas_and_oil(self) -> None:
        pvt = build_pvt(
            oil=live_oil(),
            gas=WetGas(
                pressure=[1000, 1000, 3000, 3000],
                vaporized_ogr=[0.0, 0.0003, 0.0, 0.0009],
                fvf=[3.15, 3.2, 0.97, 1.0],
                viscosity=[0.0138, 0.014, 0.0185, 0.02],
                vaporized_ogr_unit="STB/Mscf",
                fvf_unit="rb/Mscf",
            ),
            water=WATER,
            densities=DENSITIES,
            temperature=TEMPERATURE,
        )
        phases = pvt.infer_phases()
        assert phases.dissolved_gas_in_oil and phases.vaporized_oil

    def test_dead_oil_and_water_need_no_gas_density(self) -> None:
        pvt = build_pvt(
            oil=DeadOil(pressure=(1000, 3000), fvf=(1.2, 1.1), viscosity=(1.0, 1.1)),
            water=WATER,
            densities=SurfaceDensities(oil=53.0, water=64.0),
            temperature=TEMPERATURE,
        )
        assert pvt.infer_phases().phase_count == 2

    def test_columns_of_different_lengths_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="`fvf` 3"):
            dry_gas(fvf=GAS_FVF[:3])

    @pytest.mark.parametrize("bad", [[[1.0, 2.0]], [1.0, float("nan"), 2.0, 3.0], ["a"]])
    def test_a_column_that_is_not_a_list_of_numbers_is_refused(
        self, bad: list[typing.Any]
    ) -> None:
        with pytest.raises(ValidationError):
            dry_gas(pressure=bad)

    def test_a_missing_density_says_which_and_why(self) -> None:
        with pytest.raises(ValidationError, match=r"densities\.gas.*dissolved gas"):
            build_pvt(
                oil=live_oil(),
                densities=SurfaceDensities(oil=53.0),
                temperature=TEMPERATURE,
            )
