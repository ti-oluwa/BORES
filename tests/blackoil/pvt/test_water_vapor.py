"""Tests for the water vapor tables of a model with oil (`bores.blackoil.pvt.data.WaterVaporData`)."""

import numpy as np
import pytest

from bores.blackoil.pvt.data import WaterVaporData
from bores.blackoil.pvt.regions import PVT
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import FloatArray, OneDimension, Phases, UnitSystem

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


def make_pvtgw(bg_scale: float = 1.0) -> str:
    """Builds a `PVTGW` whose saturated rows are the `PVTG` dew point rows times `bg_scale`."""
    text = "PVTGW\n"
    for (pressure, bg, viscosity), rvw in zip(SATURATED, RVW_SATURATED, strict=True):
        rows = [
            (rvw, ROW_FACTORS[2]),
            (rvw / 2, ROW_FACTORS[1]),
            (0.0, ROW_FACTORS[0]),
        ]
        for index, (row_rvw, factor) in enumerate(rows):
            lead = f" {pressure:g}" if index == 0 else "     "
            end = " /" if index == len(rows) - 1 else ""
            text += f"{lead} {row_rvw:.6g} {bg * bg_scale * factor:.9g} {viscosity:.6g}{end}\n"
    return text + "/\n"


def load(pvtgw: str, *, unit: str = "FIELD") -> PVT:
    deck = DeckFile(
        f"RUNSPEC\n{unit}\nOIL\nGAS\nWATER\nDISGAS\nVAPOIL\nVAPWAT\nGRID\nPROPS\n"
        f"{PVTO}{PVTG}{pvtgw}{PVTW}{DENSITY}"
    )
    return PVT.from_deck(deck, temperature=200.0, dtype=np.float64, phases=PHASES)


def water_vapor(pvt: PVT) -> WaterVaporData:
    gas = pvt.region(1).tables.gas
    assert gas is not None and gas.water_vapor is not None
    return gas.water_vapor


def read_back(vapor: WaterVaporData, index: int, fraction: float) -> tuple[float, float]:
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
    def test_every_row_is_returned_exactly(self, unit: str, fraction: float) -> None:
        vapor = water_vapor(load(make_pvtgw(), unit=unit))
        factor = ROW_FACTORS[(0.0, 0.5, 1.0).index(fraction)]
        for index in range(len(SATURATED)):
            row_fvf = vapor.saturated_fvf[index] * factor
            inverse_fvf, inverse_fvf_viscosity = read_back(vapor, index, fraction)
            assert inverse_fvf == pytest.approx(1.0 / row_fvf, rel=1e-12)
            assert inverse_fvf_viscosity == pytest.approx(
                1.0 / (vapor.saturated_viscosity[index] * row_fvf), rel=1e-12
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
