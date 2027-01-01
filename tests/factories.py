"""Builders and constants shared by the test modules."""

import datetime
import math
import pathlib
import re
import typing
from typing import TYPE_CHECKING

import numpy as np

from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.schedule.summary import SummaryReport
from bores.types import (
    FloatArray,
    FluidPhase,
    Number,
    OneDimension,
    Phases,
    PhaseValues,
    UnitSystem,
)
from bores.wells.base import Perforation
from bores.wells.controls import (
    BHPLimit,
    EconomicLimit,
    EconomicQuantity,
    InjectorControl,
    InjectorControlMode,
    ProducerControl,
    ProducerControlMode,
    RateLimit,
    RateQuantity,
)
from bores.wells.state import PerforationState, WellState, WellStates

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
"""Directory holding the bundled decks and grids (`SPE1CASE1.DATA`, `Norne.grdecl`, ...)."""

SPE1_DECK = DATA_DIR / "spe1" / "SPE1CASE1.DATA"
SPE3_DECK = DATA_DIR / "spe3" / "SPE3CASE1.DATA"
"""Third SPE project, gas cycling of a retrograde condensate: `VAPOIL` and `DISGAS` (from opm-data)."""
CO2STORE_GAS_WATER_DECK = DATA_DIR / "CO2STORE_GW.DATA"
"""CO2 storage in brine, gas and water with `DISGASW` and `VAPWAT` (from opm-tests)."""
GAS_WATER_VAPWAT_DECK = DATA_DIR / "GASWATER_VAPWAT.DATA"
"""Gas and water with `VAPWAT` and `PVTGW`, dry gas injected until the cells by the injector dry out."""
OIL_GAS_WATER_VAPWAT_DECK = DATA_DIR / "OILGASWATER_VAPWAT.DATA"
"""Oil, gas and water with `VAPOIL`, `DISGAS`, `VAPWAT` and `PVTGW`, dry gas injected until the cells by the injector lose their water and oil."""
"""The SPE1 case 1 deck, used as the reference three-phase black-oil model."""


# --- data frame test data -------------------------------------------------

GRID_SHAPE = (3, 2, 2)
N_CELLS = 12
START_DATE = datetime.datetime(2020, 1, 1)


def make_grid() -> Grid:
    nx, ny, nz = GRID_SHAPE
    return make_cartesian_grid(nx=nx, ny=ny, nz=nz, dx=10.0, dy=20.0, dz=5.0)


def make_reservoir_state(
    shift: Number = 0.0,
    unit_system: UnitSystem = UnitSystem.FIELD,
    dtype: type[np.floating] = np.float64,
    hysteresis: bool = False,
) -> ReservoirState:
    def filled(value: Number = 0.0) -> FloatArray[OneDimension]:
        return np.full(N_CELLS, value, dtype=dtype)

    water = np.linspace(0.2, 0.4, N_CELLS).astype(dtype)
    gas = filled(0.05)
    state = ReservoirState(
        pressure=(3000.0 + np.arange(N_CELLS) + shift).astype(dtype),
        temperature=filled(180.0),
        oil_saturation=(1.0 - water - gas).astype(dtype),
        water_saturation=water,
        gas_saturation=gas,
        solution_gor=filled(500.0),
        oil_bubble_point_pressure=filled(2500.0),
        vaporized_oil_gas_ratio=filled(),
        gas_dew_point_pressure=filled(),
        gas_solubility_in_water=filled(),
        water_bubble_point_pressure=filled(),
        oil_mass=filled(1000.0),
        water_mass=filled(2000.0),
        free_gas_mass=filled(10.0),
        dissolved_gas_mass_in_oil=filled(5.0),
        dissolved_gas_mass_in_water=filled(),
        vaporized_oil_mass_in_gas=filled(),
        vaporized_water_gas_ratio=filled(),
        vaporized_water_mass_in_gas=filled(),
        unit_system=unit_system,
    )
    if hysteresis:
        tracked = Hysteresis.from_saturation(
            water_saturation=water,
            gas_saturation=gas,
        )
        state = state.evolve(hysteresis=tracked)
    return state


def make_perforation_state(
    cell_index: int, flowing_pressure: Number, oil: Number, water: Number, gas: Number
) -> PerforationState:
    return PerforationState(
        perforation=Perforation(top_depth=1000.0, bottom_depth=1010.0),
        cell_index=cell_index,
        flowing_pressure=flowing_pressure,
        rates=PhaseValues(oil=oil, water=water, gas=gas),
    )


def make_well_states(shift: Number = 0.0) -> WellStates:
    producer = WellState(
        well_name="PROD1",
        is_open=True,
        active_control=ProducerControl(
            mode=ProducerControlMode.OIL_RATE,
            target_rate=500.0,
            limits=(BHPLimit(min_value=1000.0),),
        ),
        bhp=2000.0 + shift,
        thp=300.0,
        perforation_states=(
            make_perforation_state(3, 2100.0 + shift, 100.0, 5.0, 50.0),
            make_perforation_state(9, 2200.0 + shift, 150.0, 6.0, 60.0),
        ),
        rates=PhaseValues(oil=250.0, water=11.0, gas=110.0),
        surface_rates=PhaseValues(oil=240.0, water=11.0, gas=100.0),
        active_limit=RateLimit(quantity=RateQuantity.LIQUID, max_value=900.0),
    )
    injector = WellState(
        well_name="INJ1",
        is_open=True,
        active_control=InjectorControl(
            injected_phase=FluidPhase.WATER,
            mode=InjectorControlMode.BHP,
            target_bhp=4500.0,
        ),
        bhp=4400.0,
        perforation_states=(make_perforation_state(1, 4300.0, 0.0, -800.0, 0.0),),
        rates=PhaseValues(oil=0.0, water=-800.0, gas=0.0),
        surface_rates=PhaseValues(oil=0.0, water=-790.0, gas=0.0),
    )
    shut = WellState(
        well_name="PROD2",
        is_open=False,
        active_control=ProducerControl(mode=ProducerControlMode.BHP, target_bhp=1500.0),
        bhp=1500.0,
        perforation_states=(),
        rates=PhaseValues(oil=0.0, water=0.0, gas=0.0),
        surface_rates=PhaseValues(oil=0.0, water=0.0, gas=0.0),
        active_limit=EconomicLimit(quantity=EconomicQuantity.WATER_CUT, max_value=0.9),
    )
    return WellStates({"PROD1": producer, "INJ1": injector, "PROD2": shut})


def make_summary_report() -> SummaryReport:
    """FOPR and WBHP:PROD1 at times 1, 2, 3, WBHP:INJ1 at 1 and 3 only, and FOPT at 3 with no step or date."""
    report = SummaryReport()
    for step, time in enumerate([1.0, 2.0, 3.0]):
        date = START_DATE + datetime.timedelta(days=time)
        report.record(key="FOPR", time=time, value=100.0 - time, time_step=step, date=date)
        report.record(
            key="WBHP:PROD1", time=time, value=3000.0 - 10 * time, time_step=step, date=date
        )
        if step != 1:
            report.record(
                key="WBHP:INJ1", time=time, value=4000.0 + time, time_step=step, date=date
            )
    report.record(key="FOPT", time=3.0, value=5.0)
    return report


def is_missing(value: typing.Any) -> bool:
    """Whether a value from either library stands for "no value": None, NaN, `pd.NA` or `NaT`."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return type(value).__name__ in {"NAType", "NaTType"}


def as_columns(frame: "pd.DataFrame | pl.DataFrame") -> dict[str, list[typing.Any]]:
    """
    Any pandas or polars frame as `{column: [values]}`, with every missing value as `None`.
    """
    if hasattr(frame, "to_pandas"):
        raw = frame.to_dict(as_series=False)
    else:
        raw = {name: frame[name].tolist() for name in frame.columns}
    return {
        name: [None if is_missing(value) else value for value in values]
        for name, values in raw.items()
    }


def is_categorical(series: "pd.Series | pl.Series") -> bool:
    """Whether a pandas or polars column is stored as a categorical."""
    return str(series.dtype).startswith(("category", "Categorical"))


# --- phases and decks -------------------------------------------------------


def make_phases(*, oil: bool, water: bool, gas: bool) -> Phases:
    return Phases(
        oil=oil,
        water=water,
        gas=gas,
        dissolved_gas_in_oil=False,
        vaporized_oil=False,
        dissolved_gas_in_water=False,
        vaporized_water=False,
        co2_storage=False,
    )


def build_gas_water_text() -> str:
    """SPE1 with its oil-water and gas-oil tables turned into gas-water ones."""
    text = SPE1_DECK.read_text(encoding="utf-8")
    text = re.sub(r"^OIL\s*\n", "", text, flags=re.M)
    text = re.sub(r"^DISGAS\s*\n", "", text, flags=re.M)

    def block(name: str) -> re.Match[str]:
        found = re.search(rf"^{name}\s*\n(.*?)/\s*\n", text, flags=re.M | re.S)
        assert found is not None
        return found

    def rows(found: re.Match[str]) -> list[list[str]]:
        lines = (line.split("--")[0].strip().rstrip("/") for line in found.group(1).splitlines())
        return [line.split() for line in lines if line]

    swof, sgof = block("SWOF"), block("SGOF")
    water_table = "SWFN\n" + "\n".join(f"{r[0]} {r[1]} {r[3]}" for r in rows(swof)) + " /\n"
    gas_table = "SGFN\n" + "\n".join(f"{r[0]} {r[1]} {r[3]}" for r in rows(sgof)) + " /\n"
    text = text.replace(swof.group(0), water_table).replace(sgof.group(0), gas_table)
    text = re.sub(r"^PVTO\s*\n.*?\n/\s*\n", "", text, flags=re.M | re.S)
    text = re.sub(r"^RSVD\s*\n.*?/\s*\n", "", text, flags=re.M | re.S)
    text, count = re.subn(
        r"8400\s+4800\s+8450\s+0\s+8300\s+0\s+1 0 0 /", "8400 4800 8450 0 8450 0 0 0 0 /", text
    )
    assert count == 1
    return text


DEAD_OIL_WATER_DECK = """
RUNSPEC
TITLE
   Dead oil and water
DIMENS
   4 1 2 /
OIL
WATER
FIELD
START
   1 'JAN' 2015 /
WELLDIMS
   2 1 1 2 /
GRID
DX
   8*1000 /
DY
   8*1000 /
DZ
   4*20 4*30 /
TOPS
   4*8325 /
PORO
   8*0.3 /
PERMX
   8*300 /
PERMY
   8*300 /
PERMZ
   8*100 /
PROPS
PVDO
14.7 1.2 1.0
9014.7 1.1 1.2 /
PVTW
   4017.55 1.038 3.22E-6 0.318 0.0 /
ROCK
   14.7 3E-6 /
SWOF
0.12 0.0 1.0 0
0.40 0.1 0.4 0
0.70 0.4 0.05 0
1.0  1.0 0.0 0 /
DENSITY
   53.66 64.49 0.0533 /
SOLUTION
EQUIL
   8400 4800 8345 0 0 0 0 0 0 /
SCHEDULE
WELSPECS
   'PROD' 'G1' 4 1 8400 'OIL' /
   'INJ'  'G1' 1 1 8335 'WATER' /
/
COMPDAT
   'PROD' 4 1 2 2 'OPEN' 1* 1* 0.5 /
   'INJ'  1 1 1 1 'OPEN' 1* 1* 0.5 /
/
WCONPROD
   'PROD' 'OPEN' 'ORAT' 2000 4* 1000 /
/
WCONINJE
   'INJ' 'WATER' 'OPEN' 'RATE' 2000 1* 9014 /
/
TSTEP
   10*1 /
END
"""
"""A deck with dead oil and water, no gas: no gas table, no dissolved gas."""


def build_buckley_leverett_text(*, cells: int = 50) -> str:
    """
    Water injected into the first cell of a horizontal 1D column of oil, whose last cell
    is produced at a fixed pressure. The rock and both fluids are close to incompressible, the
    curves are quadratic and there is no capillary pressure, so the saturation profile and the
    producer's water cut follow the Buckley-Leverett solution. Connate water saturation is 0.1.
    """
    rows = []
    for index in range(21):
        saturation = 0.1 + 0.9 * index / 20
        mobile = (saturation - 0.1) / 0.9
        # A capillary pressure at the connate saturation only, so that equilibration finds
        # connate water above the contact; it is far too small to move any water
        capillary = 0.001 if index == 0 else 0
        rows.append(f"{saturation:.4f} {mobile**2:.6f} {(1 - mobile) ** 2:.6f} {capillary}")
    table = "\n".join(rows)
    return f"""RUNSPEC
TITLE
   Buckley-Leverett
DIMENS
   {cells} 1 1 /
OIL
WATER
FIELD
START
   1 'JAN' 2015 /
WELLDIMS
   2 1 1 2 /
GRID
DX
   {cells}*10 /
DY
   {cells}*10 /
DZ
   {cells}*10 /
TOPS
   {cells}*5000 /
PORO
   {cells}*0.2 /
PERMX
   {cells}*50 /
PERMY
   {cells}*50 /
PERMZ
   {cells}*50 /
PROPS
PVDO
14.7 1.0 2.0
9014.7 0.9999 2.0 /
PVTW
   4000 1.0 1.0E-8 0.5 0.0 /
ROCK
   4000 1.0E-9 /
SWOF
{table} /
DENSITY
   53.0 62.4 0.0533 /
SOLUTION
EQUIL
   5000 4000 5100 0 0 0 0 0 0 /
SCHEDULE
WELSPECS
   'PROD' 'G1' {cells} 1 5005 'OIL' /
   'INJ'  'G1' 1 1 5005 'WATER' /
/
COMPDAT
   'PROD' {cells} 1 1 1 'OPEN' 1* 1* 0.5 /
   'INJ'  1 1 1 1 'OPEN' 1* 1* 0.5 /
/
WCONPROD
   'PROD' 'OPEN' 'BHP' 5* 3000 /
/
WCONINJE
   'INJ' 'WATER' 'OPEN' 'RATE' 8.9 1* 9014 /
/
TSTEP
   200*1 /
END
"""


def build_five_spot_text(*, size: int = 7, layers: int = 1) -> str:
    """
    A quarter of a five-spot: a square, one-layer water flood with the injector in one corner and
    the producer in the opposite one. The grid, the rock and the wells are symmetric about the
    diagonal that joins the wells, so the solution must be too.
    """
    cells = size * size * layers
    rows = []
    for index in range(21):
        saturation = 0.1 + 0.9 * index / 20
        mobile = (saturation - 0.1) / 0.9
        capillary = 0.001 if index == 0 else 0
        rows.append(f"{saturation:.4f} {mobile**2:.6f} {(1 - mobile) ** 2:.6f} {capillary}")
    table = "\n".join(rows)
    return f"""RUNSPEC
TITLE
   Five spot
DIMENS
   {size} {size} {layers} /
OIL
WATER
FIELD
START
   1 'JAN' 2015 /
WELLDIMS
   2 1 1 2 /
GRID
DX
   {cells}*100 /
DY
   {cells}*100 /
DZ
   {cells}*20 /
TOPS
   {cells}*5000 /
PORO
   {cells}*0.2 /
PERMX
   {cells}*200 /
PERMY
   {cells}*200 /
PERMZ
   {cells}*200 /
PROPS
PVDO
14.7 1.0 2.0
9014.7 0.9999 2.0 /
PVTW
   4000 1.0 1.0E-8 0.5 0.0 /
ROCK
   4000 1.0E-9 /
SWOF
{table} /
DENSITY
   53.0 62.4 0.0533 /
SOLUTION
EQUIL
   5000 4000 5100 0 0 0 0 0 0 /
SCHEDULE
WELSPECS
   'PROD' 'G1' {size} {size} 5010 'OIL' /
   'INJ'  'G1' 1 1 5010 'WATER' /
/
COMPDAT
   'PROD' {size} {size} 1 {layers} 'OPEN' 1* 1* 0.5 /
   'INJ'  1 1 1 {layers} 'OPEN' 1* 1* 0.5 /
/
WCONPROD
   'PROD' 'OPEN' 'BHP' 5* 3600 /
/
WCONINJE
   'INJ' 'WATER' 'OPEN' 'RATE' 600 1* 9014 /
/
TSTEP
   60*5 /
END
"""


def build_faulted_text(*, nx: int = 6, ny: int = 3, nz: int = 2, throw: float = 0.5) -> str:
    """
    A water flood across a vertical fault in a corner-point grid. The columns at and beyond
    `nx // 2` sit `throw` layers lower than the ones before, so cells across the fault only
    partly face each other, and are joined by the area they share. The injector is in the
    first column's top layer, the producer in the last column's bottom layer.
    """
    dx, dy, dz, top = 100.0, 100.0, 20.0, 5000.0
    pillars = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            pillars.append(
                f"{i * dx} {j * dy} {top - 10 * dz} {i * dx} {j * dy} {top + (nz + 10) * dz}"
            )
    fault = nx // 2
    zcorn = []
    for surface in range(2 * nz):
        layer, lower = divmod(surface, 2)
        for _ in range(2 * ny):
            for corner in range(2 * nx):
                shift = throw * dz if corner // 2 >= fault else 0.0
                zcorn.append(f"{top + (layer + lower) * dz + shift}")
    cells = nx * ny * nz
    rows = []
    for index in range(21):
        saturation = 0.1 + 0.9 * index / 20
        mobile = (saturation - 0.1) / 0.9
        capillary = 0.001 if index == 0 else 0
        rows.append(f"{saturation:.4f} {mobile**2:.6f} {(1 - mobile) ** 2:.6f} {capillary}")
    table = "\n".join(rows)
    pillar_text = "\n".join(pillars)
    zcorn_text = " ".join(zcorn)
    return f"""RUNSPEC
TITLE
   Faulted flood
DIMENS
   {nx} {ny} {nz} /
OIL
WATER
FIELD
START
   1 'JAN' 2015 /
WELLDIMS
   2 1 1 2 /
GRID
COORD
{pillar_text}
/
ZCORN
{zcorn_text}
/
PORO
   {cells}*0.2 /
PERMX
   {cells}*200 /
PERMY
   {cells}*200 /
PERMZ
   {cells}*200 /
PROPS
PVDO
14.7 1.0 2.0
9014.7 0.9999 2.0 /
PVTW
   4000 1.0 1.0E-8 0.5 0.0 /
ROCK
   4000 1.0E-9 /
SWOF
{table} /
DENSITY
   53.0 62.4 0.0533 /
SOLUTION
EQUIL
   5000 4000 5300 0 0 0 0 0 0 /
SCHEDULE
WELSPECS
   'PROD' 'G1' {nx} 1 5010 'OIL' /
   'INJ'  'G1' 1 1 5010 'WATER' /
/
COMPDAT
   'PROD' {nx} 1 {nz} {nz} 'OPEN' 1* 1* 0.5 /
   'INJ'  1 1 1 1 'OPEN' 1* 1* 0.5 /
/
WCONPROD
   'PROD' 'OPEN' 'BHP' 5* 3600 /
/
WCONINJE
   'INJ' 'WATER' 'OPEN' 'RATE' 300 1* 9014 /
/
TSTEP
   60*5 /
END
"""


def build_many_producers_text(
    *, producers: int = 35, days: int = 15, oil_rate: Number = 300, layers: int = 3
) -> str:
    """
    SPE1 with `producers` oil producers and the gas injector, 36 wells at the default, each
    through all three layers of its own column, every producer held to an oil rate. Short, so that
    it checks how a pass over many wells is made rather than a trend.

    :param producers: How many producers, in the columns after the injector's, at most 99.
    :param days: Length of the run, in days, in steps of five.
    :param oil_rate: The oil rate every producer is held to, in STB/day; zero stops them.
    :param layers: How many layers each well is completed through, from the top.
    :returns: The deck text.
    """
    text = SPE1_DECK.read_text(encoding="utf-8")
    columns = [(i, j) for j in range(1, 11) for i in range(1, 11) if (i, j) != (1, 1)]
    columns = columns[:producers]
    names = ["PROD", *(f"P{index}" for index in range(2, producers + 1))]
    specs = "\nWELSPECS\n"
    specs += "".join(
        f" '{name}' 'G1' {i} {j} 8400 'OIL' /\n"
        for name, (i, j) in zip(names, columns, strict=True)
    )
    specs += " 'INJ' 'G1' 1 1 8335 'GAS' /\n/\nCOMPDAT\n"
    specs += "".join(
        f" '{name}' {i} {j} 1 {layers} 'OPEN' 1* 1* 0.5 /\n"
        for name, (i, j) in zip(names, columns, strict=True)
    )
    specs += " 'INJ' 1 1 1 1 'OPEN' 1* 1* 0.5 /\n/\n"
    records = "".join(f" '{name}' 'OPEN' 'ORAT' {oil_rate} 4* 1000 /\n" for name in names)
    before_wells = text[: text.index("\nWELSPECS")]
    injector = text[text.index("\nWCONINJE") : text.index("\nTSTEP")]
    return (
        before_wells
        + specs
        + f"\nWCONPROD\n{records}/\n"
        + injector
        + f"TSTEP\n {days // 5}*5 /\n\nEND\n"
    )
