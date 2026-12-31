"""Tests for the water vapor tables of a model with oil (`bores.blackoil.pvt.data.WaterVaporData`)."""

import numpy as np
import pytest

from bores.blackoil.caches.pvt import PVTCache, compute_pvt_cache, make_new_cache
from bores.blackoil.pvt.data import WaterVaporData
from bores.blackoil.pvt.regions import PVT
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import (
    Boolean,
    FloatArray,
    FluidPhase,
    Integer,
    Number,
    OneDimension,
    Phases,
    UnitSystem,
)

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
PHASES = Phases(
    oil=True,
    water=True,
    gas=True,
    dissolved_gas_in_oil=True,
    vaporized_oil=True,
    dissolved_gas_in_water=False,
    vaporized_water=True,
    co2_storage=False,
)
SATURATED = [
    (1000.0, 3.2, 0.0140),
    (2000.0, 1.5, 0.0170),
    (3000.0, 1.0, 0.0200),
    (4000.0, 0.76, 0.0230),
]
"""The pressure, `Bg` (rb/Mscf) and viscosity that `PVTG` gives its dew point rows."""
RVW_SATURATED = [4.0e-5, 3.0e-5, 2.0e-5, 1.5e-5]
"""STB/Mscf of water each pressure's saturated `PVTGW` row holds."""
ROW_FACTORS = (0.94, 0.97, 1.0)
"""`Bg` of the rows at no, half and all of the saturated water, as a fraction of the saturated `Bg`."""
ROW_VISCOSITY_FACTORS = (1.03, 1.015, 1.0)
"""The viscosity of the same rows, as a fraction of the saturated viscosity."""


def make_pvtgw(bg_scale: Number = 1.0) -> str:
    """Builds a `PVTGW` whose saturated rows are the `PVTG` dew point rows times `bg_scale`."""
    text = "PVTGW\n"
    for (pressure, bg, viscosity), rvw in zip(SATURATED, RVW_SATURATED, strict=True):
        rows = [
            (rvw, ROW_FACTORS[2], ROW_VISCOSITY_FACTORS[2]),
            (rvw / 2, ROW_FACTORS[1], ROW_VISCOSITY_FACTORS[1]),
            (0.0, ROW_FACTORS[0], ROW_VISCOSITY_FACTORS[0]),
        ]
        for index, (row_rvw, factor, viscosity_factor) in enumerate(rows):
            lead = f" {pressure:g}" if index == 0 else "     "
            end = " /" if index == len(rows) - 1 else ""
            row = f"{row_rvw:.6g} {bg * bg_scale * factor:.9g} {viscosity * viscosity_factor:.9g}"
            text += f"{lead} {row}{end}\n"
    return text + "/\n"


def load(pvtgw: str, *, unit: str = "FIELD") -> PVT:
    """Loads the regions of a deck with oil, gas and water, `VAPOIL`, `VAPWAT` and `pvtgw`."""
    deck = DeckFile(
        f"RUNSPEC\n{unit}\nOIL\nGAS\nWATER\nDISGAS\nVAPOIL\nVAPWAT\nGRID\nPROPS\n"
        f"{PVTO}{PVTG}{pvtgw}{PVTW}{DENSITY}"
    )
    return PVT.from_deck(deck, temperature=200.0, dtype=np.float64, phases=PHASES)


def water_vapor(pvt: PVT) -> WaterVaporData:
    """Returns the water vapor tables of the gas of the first region."""
    gas = pvt.region(1).tables.gas
    assert gas is not None and gas.water_vapor is not None
    return gas.water_vapor


def read_back(vapor: WaterVaporData, index: Integer, fraction: Number) -> tuple[Number, Number]:
    """Returns `1/Bg` and `1/(μ·Bg)` of pressure `index` at `Rvw = fraction * Rvw_sat`."""
    column = int(np.argmin(np.abs(vapor.fractions - fraction)))
    assert vapor.fractions[column] == pytest.approx(fraction)
    return (
        1.0 / vapor.saturated_fvf[index] + vapor.excess_inverse_fvf[index, column],
        1.0 / (vapor.saturated_viscosity[index] * vapor.saturated_fvf[index])
        + vapor.excess_inverse_fvf_viscosity[index, column],
    )


class TestWaterVaporData:
    """`PVTGW` is read into the difference of each of its rows from the saturated one."""

    @pytest.mark.parametrize("unit", ["FIELD", "METRIC"])
    @pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
    def test_every_row_is_returned_exactly(self, unit: str, fraction: Number) -> None:
        vapor = water_vapor(load(make_pvtgw(), unit=unit))
        position = (0.0, 0.5, 1.0).index(fraction)
        for index in range(len(SATURATED)):
            row_fvf = vapor.saturated_fvf[index] * ROW_FACTORS[position]
            row_viscosity = vapor.saturated_viscosity[index] * ROW_VISCOSITY_FACTORS[position]
            inverse_fvf, inverse_fvf_viscosity = read_back(
                vapor=vapor, index=index, fraction=fraction
            )
            assert inverse_fvf == pytest.approx(1.0 / row_fvf, rel=1e-12)
            assert inverse_fvf_viscosity == pytest.approx(
                1.0 / (row_viscosity * row_fvf), rel=1e-12
            )

    def test_the_vapor_has_no_effect_at_the_saturated_state(self) -> None:
        vapor = water_vapor(load(make_pvtgw()))
        assert np.all(vapor.excess_inverse_fvf[:, -1] == 0.0)
        assert np.all(vapor.excess_inverse_fvf_viscosity[:, -1] == 0.0)

    def test_the_saturated_ratio_is_the_largest_rvw_of_each_pressure(self) -> None:
        vapor = water_vapor(load(make_pvtgw()))
        expected: FloatArray[OneDimension] = np.array(RVW_SATURATED) / 1000.0  # type: ignore[assignment]
        assert vapor.saturated_ratio == pytest.approx(expected)

    def test_conversion_there_and_back_gives_the_same_tables(self) -> None:
        vapor = water_vapor(load(make_pvtgw()))
        back = vapor.convert(UnitSystem.METRIC).convert(UnitSystem.FIELD)
        for name in (
            "pressures",
            "saturated_ratio",
            "saturated_fvf",
            "saturated_viscosity",
            "excess_inverse_fvf",
            "excess_inverse_fvf_viscosity",
        ):
            assert getattr(back, name) == pytest.approx(getattr(vapor, name), rel=1e-12)


class TestAgreementWithTheGasTable:
    """`PVTG` and `PVTGW` must describe the same saturated gas."""

    def test_a_small_difference_warns(self) -> None:
        with pytest.warns(UserWarning, match="differs by up to"):
            load(make_pvtgw(bg_scale=1.05))

    def test_a_large_difference_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="same gas"):
            load(make_pvtgw(bg_scale=1.2))


TEMPERATURE = 200.0
PRESSURE = 2500.0
"""Between knots of both tables, where each quantity is smooth to a central difference."""
STEP = 0.5


def evaluate(
    pvt: PVT,
    *,
    pressure: Number = PRESSURE,
    rv: Number | None = None,
    rvw: Number | None = None,
    diagnostics: Boolean = False,
) -> PVTCache:
    """
    Evaluates one cell of gas.

    :param rv: `Rv` of an undersaturated gas, or `None` for gas on its dew curve.
    :param rvw: `Rvw`, or `None` for gas saturated with water.
    """
    cache = make_new_cache(n_cells=1, dtype=np.float64, diagnostics=diagnostics, water_vapor=True)
    ones = np.ones(1)
    return compute_pvt_cache(
        pressure=ones * pressure,
        temperature=ones * TEMPERATURE,
        solution_gas_oil_ratio=ones * 100.0,
        pvt_region=np.ones(1, dtype=np.int32),
        pvt=pvt,
        out=cache,
        dtype=np.float64,
        vaporized_oil_ratio=ones * (0.0 if rv is None else rv),
        vaporized_water_ratio=ones * (np.nan if rvw is None else rvw),
        oil_is_saturated=np.array([True]),
        gas_is_saturated=np.array([rv is None]),
        diagnostics=diagnostics,
    )


@pytest.fixture(scope="module")
def pvt() -> PVT:
    """The regions of a deck whose `PVTGW` agrees with its `PVTG`."""
    return load(make_pvtgw())


@pytest.fixture(scope="module")
def saturated(pvt: PVT) -> tuple[Number, Number]:
    """`Rv_sat` and `Rvw_sat` of the gas at the test pressure."""
    cache = evaluate(pvt=pvt)
    return float(cache.vaporized_oil_gas_ratio[0]), float(cache.vaporized_water_gas_ratio[0])


class TestWaterVaporPass:
    """The gas of a model with oil takes the water vapor it carries into its properties."""

    @pytest.mark.parametrize(
        ("rv_fraction", "rvw_fraction", "gas_property", "derivative"),
        [
            (0.5, 0.4, field, derivative)
            for field, derivative in (
                ("gas_formation_volume_factor", "dbg"),
                ("gas_viscosity", "dμg"),
                ("gas_density", "dρg"),
            )
        ]
        + [
            (None, 0.4, field, derivative)
            for field, derivative in (
                ("gas_formation_volume_factor", "dbg"),
                ("gas_viscosity", "dμg"),
                ("gas_density", "dρg"),
            )
        ],
    )
    def test_the_derivatives_follow_a_central_difference(
        self,
        pvt: PVT,
        saturated: tuple[Number, Number],
        rv_fraction: Number | None,
        rvw_fraction: Number,
        gas_property: str,
        derivative: str,
    ) -> None:
        rv_sat, rvw_sat = saturated
        rv = None if rv_fraction is None else rv_fraction * rv_sat
        rvw = rvw_fraction * rvw_sat
        cache = evaluate(pvt=pvt, rv=rv, rvw=rvw)
        # At constant `Rv` and `Rvw`, or along the dew curve for a gas saturated with oil
        up = evaluate(pvt=pvt, pressure=PRESSURE + STEP, rv=rv, rvw=rvw)
        down = evaluate(pvt=pvt, pressure=PRESSURE - STEP, rv=rv, rvw=rvw)
        slope = (getattr(up, gas_property)[0] - getattr(down, gas_property)[0]) / (2 * STEP)
        assert getattr(cache, f"{derivative}_dp")[0] == pytest.approx(slope, rel=1e-6)

        dvapor = rvw_sat * 1e-3
        up = evaluate(pvt=pvt, rv=rv, rvw=rvw + dvapor)
        down = evaluate(pvt=pvt, rv=rv, rvw=rvw - dvapor)
        slope = (getattr(up, gas_property)[0] - getattr(down, gas_property)[0]) / (2 * dvapor)
        assert getattr(cache, f"{derivative}_drvw")[0] == pytest.approx(slope, rel=1e-6)

        if rv is not None:
            drv = rv_sat * 1e-3
            up = evaluate(pvt=pvt, rv=rv + drv, rvw=rvw)
            down = evaluate(pvt=pvt, rv=rv - drv, rvw=rvw)
            slope = (getattr(up, gas_property)[0] - getattr(down, gas_property)[0]) / (2 * drv)
            assert getattr(cache, f"{derivative}_drv")[0] == pytest.approx(slope, rel=1e-6)

    def test_a_gas_saturated_with_water_follows_its_curve_in_pressure(self, pvt: PVT) -> None:
        cache = evaluate(pvt=pvt)
        up = evaluate(pvt=pvt, pressure=PRESSURE + STEP)
        down = evaluate(pvt=pvt, pressure=PRESSURE - STEP)
        for field, derivative in (
            ("gas_formation_volume_factor", "dbg_dp"),
            ("gas_viscosity", "dμg_dp"),
            ("gas_density", "dρg_dp"),
            ("vaporized_water_gas_ratio", "drvw_dp"),
        ):
            slope = (getattr(up, field)[0] - getattr(down, field)[0]) / (2 * STEP)
            assert getattr(cache, derivative)[0] == pytest.approx(slope, rel=1e-6), field
        assert np.isnan(cache.dbg_drvw[0])

    @pytest.mark.parametrize("rv_fraction", [None, 0.5])
    def test_a_gas_just_below_its_saturated_water_meets_the_saturated_gas(
        self, pvt: PVT, saturated: tuple[Number, Number], rv_fraction: Number | None
    ) -> None:
        rv_sat, rvw_sat = saturated
        rv = None if rv_fraction is None else rv_fraction * rv_sat
        inside = evaluate(pvt=pvt, rv=rv, rvw=rvw_sat * (1.0 - 1e-13))
        edge = evaluate(pvt=pvt, rv=rv)
        for field in ("gas_formation_volume_factor", "gas_viscosity", "gas_density"):
            assert getattr(inside, field)[0] == pytest.approx(getattr(edge, field)[0], rel=1e-10)

    def test_a_gas_with_less_water_takes_the_volume_of_its_rows(self, pvt: PVT) -> None:
        dry = evaluate(pvt=pvt, rvw=0.0)
        wet = evaluate(pvt=pvt)
        assert dry.gas_formation_volume_factor[0] == pytest.approx(
            ROW_FACTORS[0] * wet.gas_formation_volume_factor[0], rel=1e-12
        )

    def test_the_general_and_the_fused_gas_paths_agree(
        self, pvt: PVT, saturated: tuple[Number, Number]
    ) -> None:
        rv_sat, rvw_sat = saturated
        fused = evaluate(pvt=pvt, rv=0.5 * rv_sat, rvw=0.4 * rvw_sat)
        general = evaluate(pvt=pvt, rv=0.5 * rv_sat, rvw=0.4 * rvw_sat, diagnostics=True)
        for field in (
            "gas_formation_volume_factor",
            "gas_viscosity",
            "gas_density",
            "dbg_dp",
            "dμg_dp",
            "dρg_dp",
            "dbg_drvw",
            "dρg_drvw",
        ):
            assert getattr(general, field)[0] == pytest.approx(getattr(fused, field)[0], rel=1e-12)


GAS_WATER_PHASES = Phases(
    oil=False,
    water=True,
    gas=True,
    dissolved_gas_in_oil=False,
    vaporized_oil=False,
    dissolved_gas_in_water=False,
    vaporized_water=True,
    co2_storage=False,
)


class TestGasAndWaterVaporPass:
    """The gas of a model with no oil takes the rows of its `PVTGW` as the model with oil does."""

    @pytest.fixture(scope="class")
    def gas_water_pvt(self) -> PVT:
        deck = DeckFile(
            f"RUNSPEC\nFIELD\nGAS\nWATER\nVAPWAT\nGRID\nPROPS\n{make_pvtgw()}{PVTW}{DENSITY}"
        )
        return PVT.from_deck(
            deck, temperature=TEMPERATURE, dtype=np.float64, phases=GAS_WATER_PHASES
        )

    def evaluate_gas(self, pvt: PVT, *, pressure: Number, rvw: Number) -> PVTCache:
        cache = make_new_cache(n_cells=1, dtype=np.float64, water_vapor=True)
        ones = np.ones(1)
        return compute_pvt_cache(
            pressure=ones * pressure,
            temperature=ones * TEMPERATURE,
            solution_gas_oil_ratio=ones * 0.0,
            pvt_region=np.ones(1, dtype=np.int32),
            pvt=pvt,
            out=cache,
            dtype=np.float64,
            vaporized_water_ratio=ones * rvw,
            gas_is_saturated=np.array([True]),
            water_is_saturated=np.array([True]),
            gas_solubility_in_water=ones * 0.0,
            phases=frozenset({FluidPhase.GAS, FluidPhase.WATER}),
        )

    @pytest.mark.parametrize(
        ("gas_property", "derivative"),
        [
            ("gas_formation_volume_factor", "dbg_drvw"),
            ("gas_viscosity", "dμg_drvw"),
            ("gas_density", "dρg_drvw"),
        ],
    )
    def test_the_derivative_with_respect_to_the_vapor_follows_a_central_difference(
        self, gas_water_pvt: PVT, gas_property: str, derivative: str
    ) -> None:
        saturated = float(
            gas_water_pvt.region(1).tables.gas.vaporized_water_gas_ratio(  # type: ignore[union-attr]
                pressure=np.array([PRESSURE]), temperature=np.array([TEMPERATURE])
            )[0]
        )
        held = 0.4 * saturated
        step = saturated * 1e-3
        cache = self.evaluate_gas(gas_water_pvt, pressure=PRESSURE, rvw=held)
        up = self.evaluate_gas(gas_water_pvt, pressure=PRESSURE, rvw=held + step)
        down = self.evaluate_gas(gas_water_pvt, pressure=PRESSURE, rvw=held - step)
        slope = (getattr(up, gas_property)[0] - getattr(down, gas_property)[0]) / (2 * step)
        assert getattr(cache, derivative)[0] == pytest.approx(slope, rel=1e-6)
