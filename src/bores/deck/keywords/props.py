"""
PROPS section keyword implementations.

The PROPS section contains fluid and rock property tables used by the
simulator: PVT data (formation volume factors, viscosities, compressibilities)
and relative permeability / capillary pressure curves.

**PVT keywords** (return `List[List[Dict]]` - one inner list per PVT region):

- `DENSITY`: stock-tank densities (oil, water, gas) [one record per region]
- `GRAVITY`: stock-tank gravities (oil API, water and gas specific gravity) [one record per region]
- `EHYSTR`: hysteresis model controls
- `PVTW`: water PVT table (ref pressure, Bw, Cw, viscosity, Cv)
- `PVDO`: dead-oil PVT (pressure, Bo, viscosity) tabulated
- `PVTO`: live-oil PVT (Rs-bracketed) tabulated
- `PVCO`: live-oil PVT with constant compressibility / viscosibility (row per bubble point)
- `PVCDO`: dead-oil PVT with constant compressibility / viscosibility (single record)
- `PVDG`: dry-gas PVT (pressure, Bg, viscosity) tabulated
- `PVTG`: wet-gas PVT (Rv-bracketed) tabulated
- `PVTGW`: gas PVT with water vapor (Rvw-bracketed) tabulated
- `ROCK`: rock compressibility (ref pressure, compressibility)
- `ROCKTAB`: tabulated pore-volume vs. pressure compaction table
- `AQUTAB`: dimensionless influence function tables for `AQUCT` aquifers

**Relative permeability / capillary pressure keywords**:

- `SWOF`: Sw-indexed: Krw, Krow, Pcow
- `SGOF`: Sg-indexed: Krg, Krog, Pcog
- `SWFN`: Sw-indexed: Krw, Pcow (two-function family)
- `SGFN`: Sg-indexed: Krg, Pcog (two-function family)
- `SOF2`: So-indexed: Kro (two-phase oil)
- `SOF3`: So-indexed: Krow, Krog (three-phase oil)

**End-point scaling keywords** (enabled by `ENDSCALE`; each returns a `(n_cells,)` `float64` array):

- `SWL`, `SWCR`, `SWU`: connate, critical and maximum water saturation.
- `SGL`, `SGCR`, `SGU`: connate, critical and maximum gas saturation.
- `SOWCR`, `SOGCR`: critical oil saturation in water, and in gas.
- `ISWL`, `ISWCR`, `ISWU`, `ISGL`, `ISGCR`, `ISGU`, `ISOWCR`, `ISOGCR`: the imbibition-curve counterparts of the drainage
  end-points above (used with hysteresis, and paired with `IMBNUM`).
- `ISWLPC`, `ISGLPC`: connate saturations that scale only the imbibition capillary pressure curves.
- `SCALECRS`: how the critical saturations are scaled.

A cell that is never given a value by one of these arrays is `NaN`, not `0.0`: the cell's end-point is then taken
from the saturation tables, and `0.0` would be a different (and wrong)
end-point. Operators leave an unset cell unset, since `NaN` plus, times, or limited by a number is
still `NaN`.

**Tracer keywords**:

- `TRACER`: declare tracers (name, carrying fluid, ...).

Saturation and relative permeability columns of these tables must lie in `[0, 1]`
(capillary pressure columns are unrestricted); a value outside that range is
rejected with a `DeckParseError` when the table is parsed.
"""

import numpy as np

from bores.datastructures import GridDimensions
from bores.deck.core import Deck, split_segments, tokenize
from bores.deck.keywords.base import (
    ArrayKeyword,
    Field,
    RecordKeyword,
    RepeatedRecordKeyword,
    Table,
    TableKeyword,
)
from bores.deck.keywords.parsers import fraction, positive, uppercase, yes_no
from bores.deck.operators import Operation
from bores.types import Number

__all__ = [
    "AQUTAB",
    "DENSITY",
    "EHYSTR",
    "GRAVITY",
    "IKRG",
    "IKRGR",
    "IKRO",
    "IKRORG",
    "IKRORW",
    "IKRW",
    "IKRWR",
    "IPCG",
    "IPCW",
    "ISGCR",
    "ISGL",
    "ISGLPC",
    "ISGU",
    "ISOGCR",
    "ISOWCR",
    "ISWCR",
    "ISWL",
    "ISWLPC",
    "ISWU",
    "KRG",
    "KRGR",
    "KRO",
    "KRORG",
    "KRORW",
    "KRW",
    "KRWR",
    "PCG",
    "PCW",
    "PVCDO",
    "PVCO",
    "PVDG",
    "PVDO",
    "PVTG",
    "PVTGW",
    "PVTO",
    "PVTW",
    "ROCK",
    "ROCKOPTS",
    "ROCKTAB",
    "SALINITY",
    "SCALECRS",
    "SGCR",
    "SGFN",
    "SGL",
    "SGLPC",
    "SGOF",
    "SGOFLET",
    "SGU",
    "SGWFN",
    "SLGOF",
    "SOF2",
    "SOF3",
    "SOGCR",
    "SOWCR",
    "STCOND",
    "STONE1EX",
    "SWATINIT",
    "SWCON",
    "SWCR",
    "SWCRIT",
    "SWFN",
    "SWL",
    "SWLPC",
    "SWOF",
    "SWOFLET",
    "SWU",
    "TRACER",
]

DENSITY = TableKeyword(
    "DENSITY",
    columns=[
        Field("oil", np.float64),
        Field("water", np.float64, required=False),
        Field("gas", np.float64, required=False),
    ],
)
"""
`DENSITY  OIL_DENSITY  WATER_DENSITY  GAS_DENSITY /`
- stock-tank fluid densities at standard conditions.

One record per PVT region. Units depend on the deck's declared unit
system:

- FIELD: lb/ft³
- METRIC: kg/m³
- LAB: g/cc

Columns:

- `oil`: oil density at standard conditions.
- `water`: water density at standard conditions. Not given if omitted.
- `gas`: gas density at standard conditions. Not given if omitted.

`parse` returns `List[List[Dict]]` where each inner list
contains a single-row table (one density record per PVT region).
"""

GRAVITY = RepeatedRecordKeyword[float](
    "GRAVITY",
    fields=[
        Field("api_gravity", np.float64),
        Field("water_specific_gravity", np.float64, required=False, default=1.0),
        Field("gas_specific_gravity", np.float64, required=False, default=0.7773),
    ],
)
"""
`GRAVITY  OIL_API  WATER_SG  GAS_SG /`
- stock-tank fluid gravities at standard conditions, an alternative to `DENSITY`.

One record per PVT region, each ended by its own `/`. `parse` returns one
`Dict` per region, in region order.

Fields:

- `api_gravity`: oil gravity in degrees API.
- `water_specific_gravity`: water specific gravity relative to pure water.
  `1.0` if omitted.
- `gas_specific_gravity`: gas specific gravity relative to air. `0.7773` if
  omitted.
"""

EHYSTR = RecordKeyword[float | int | str](
    "EHYSTR",
    fields=[
        Field("capillary_pressure_curvature", np.float64, required=False, default=0.1),
        Field("relative_permeability_model", int, required=False, default=0),
        Field("killough_wetting_curvature", np.float64, required=False, default=1.0),
        Field("killough_trapped_modifier", np.float64, required=False, default=0.1),
        Field(
            "limiting_curves",
            uppercase,
            required=False,
            default="BOTH",
            options={"BOTH", "KR", "PC"},
        ),
        Field(
            "capillary_pressure_shape",
            uppercase,
            required=False,
            default="RETR",
            options={"RETR", "NEW"},
        ),
        Field(
            "initial_mobility_curve",
            uppercase,
            required=False,
            default="DRAIN",
            options={"DRAIN", "IMBIB"},
        ),
        Field(
            "wetting_phase",
            uppercase,
            required=False,
            default="OIL",
            options={"OIL", "GAS", "WATER"},
        ),
        Field(
            "baker_oil",
            uppercase,
            required=False,
            default="NO",
            options={"YES", "NO"},
        ),
        Field(
            "baker_gas",
            uppercase,
            required=False,
            default="NO",
            options={"YES", "NO"},
        ),
        Field(
            "baker_water",
            uppercase,
            required=False,
            default="NO",
            options={"YES", "NO"},
        ),
        Field("threshold_saturation", np.float64, required=False, default=0.0),
        Field("fix_killough_wetting_phase", int, required=False, default=0),
        Field("scale_capillary_pressure", int, required=False, default=0),
    ],
)
"""
`EHYSTR [pc_curvature [kr_model [...]]] /` - hysteresis model controls.

Fields:

- `capillary_pressure_curvature`: curvature parameter of the capillary
  pressure hysteresis model. `0.1` if omitted.
- `relative_permeability_model`: relative permeability hysteresis model. `-1`
  disables it, `0` uses the Carlson model for the non-wetting phase and the
  drainage curve for the wetting phase, `1` uses the imbibition curve for the
  wetting phase instead. `0` if omitted.
- `killough_wetting_curvature`: curvature parameter of the Killough model for
  the wetting phase. `1.0` if omitted.
- `killough_trapped_modifier`: modification parameter of the Killough model for
  the trapped non-wetting saturation. `0.1` if omitted.
- `limiting_curves`: which curves hysteresis applies to, `BOTH`, `KR` (relative
  permeability only) or `PC` (capillary pressure only). `BOTH` if omitted.
- `capillary_pressure_shape`: shape of the capillary pressure scanning
  curves, `RETR` (retraced) or `NEW`. `RETR` if omitted.
- `initial_mobility_curve`: curve the fluid mobility starts on, `DRAIN` or
  `IMBIB`. `DRAIN` if omitted.
- `wetting_phase`: the wetting phase, `OIL`, `GAS` or `WATER`. `OIL` if omitted.
- `baker_oil`: whether Baker's interpolation is used for oil relative
  permeability, `YES` or `NO`. `NO` if omitted.
- `baker_gas`: the same for gas. `NO` if omitted.
- `baker_water`: the same for water. `NO` if omitted.
- `threshold_saturation`: saturation change below which hysteresis is not
  triggered. `0.0` if omitted.
- `fix_killough_wetting_phase`: flag controlling the Killough wetting phase
  correction. `0` if omitted.
- `scale_capillary_pressure`: flag controlling capillary pressure scaling.
  `0` if omitted.
"""

PVTW = TableKeyword(
    "PVTW",
    columns=[
        Field("reference_pressure", np.float64),
        Field("fvf", np.float64),
        Field("compressibility", np.float64),
        Field("viscosity", np.float64),
        Field("viscosibility", np.float64, required=False, default=0.0),
    ],
)
"""
`PVTW  P_REF  BW  CW  MU_W  CV /` - water PVT table (one record per PVT region).

Columns:

- `reference_pressure`: reference pressure (psi / bar).
- `fvf`: water formation volume factor at `reference_pressure` (rb/stb / rm³/sm³).
- `compressibility`: water compressibility (1/psi / 1/bar).
- `viscosity`: water viscosity at `reference_pressure` (cP).
- `viscosibility`: water viscosibility (1/psi / 1/bar), optional (default 0).
"""


PVDO = TableKeyword(
    "PVDO",
    columns=[
        Field("pressure", np.float64),
        Field("fvf", np.float64),
        Field("viscosity", np.float64),
    ],
)
"""
`PVDO` - dead-oil (no dissolved gas) PVT table.

Each table (one per PVT region) is a sequence of rows terminated
by `/`, with columns:

- `pressure`: oil pressure (psi / bar).
- `fvf`: oil formation volume factor (rb/stb / rm³/sm³).
- `viscosity`: oil viscosity (cP).

Rows must be in ascending pressure order.
"""

PVTO = TableKeyword(
    "PVTO",
    columns=[
        Field("pressure", np.float64),
        Field("fvf", np.float64),
        Field("viscosity", np.float64),
    ],
    primary_key="solution_gor",
)
"""
`PVTO` - live-oil (dissolved-gas, Rs-bracketed) PVT table.

The deck format uses a primary Rs value on a line by itself,
followed by rows of `(pressure, Bo, viscosity)` at that Rs.
Each Rs group is terminated by `/`; the table block ends with `/`.

Columns in each data row (the `solution_gor` field is injected from the
bracketing primary-key line):

- `solution_gor`: solution gas-oil ratio (scf/stb / sm³/sm³).
- `pressure`: oil pressure (psi / bar).
- `fvf`: oil FVF (rb/stb / rm³/sm³).
- `viscosity`: oil viscosity (cP).
"""


PVCDO = TableKeyword(
    "PVCDO",
    columns=[
        Field("reference_pressure", np.float64),
        Field("fvf", np.float64),
        Field("compressibility", np.float64),
        Field("viscosity", np.float64),
        Field("viscosibility", np.float64, required=False, default=0.0),
    ],
)
"""
`PVCDO` - dead oil (no dissolved gas) with constant compressibility and viscosibility.

One record per PVT region (single-row format), evaluated like `PVTW` is for water.

Columns:

- `reference_pressure`: reference pressure.
- `fvf`: FVF at `reference_pressure`.
- `compressibility`: oil compressibility (1/psi / 1/bar).
- `viscosity`: oil viscosity at `reference_pressure`.
- `viscosibility`: viscosibility (optional, default 0).
"""


PVCO = TableKeyword(
    "PVCO",
    columns=[
        Field("bubble_point_pressure", np.float64),
        Field("solution_gor", np.float64),
        Field("fvf", np.float64),
        Field("viscosity", np.float64),
        Field("compressibility", np.float64),
        Field("viscosibility", np.float64, required=False, default=0.0),
    ],
)
"""
`PVCO` - live-oil (dissolved-gas) PVT table with constant compressibility / viscosibility.

Each table (one per PVT region) is a sequence of rows, one per bubble point, terminated
by `/`. Every row is a saturated state. Unlike `PVTO`, the undersaturated behaviour at that
Rs is not tabulated: it follows from the row's own compressibility and viscosibility.

Columns:

- `bubble_point_pressure`: bubble-point pressure (psi / bar).
- `solution_gor`: solution gas-oil ratio at that bubble point (Mscf/stb / sm³/sm³).
- `fvf`: oil FVF at the bubble point (rb/stb / rm³/sm³).
- `viscosity`: oil viscosity at the bubble point (cP).
- `compressibility`: undersaturated oil compressibility `-(1/Bo)·(dBo/dP)` (1/psi / 1/bar).
- `viscosibility`: undersaturated oil viscosibility `(1/μ)·(dμ/dP)` (1/psi / 1/bar),
    optional (default 0).

Rows must be in ascending bubble-point-pressure order. For the single-record dead-oil layout
(reference pressure, Bo, compressibility, viscosity, viscosibility) use `PVCDO`.
"""


PVDG = TableKeyword(
    "PVDG",
    columns=[
        Field("pressure", np.float64),
        Field("fvf", np.float64),
        Field("viscosity", np.float64),
    ],
)
"""
`PVDG` - dry-gas (no vaporized oil) PVT table.

Each table (one per PVT region) contains rows:

- `pressure`: gas pressure (psi / bar).
- `fvf`: gas FVF (rb/Mscf / rm³/sm³).
- `viscosity`: gas viscosity (cP).

Rows must be in ascending pressure order.
"""


PVTG = TableKeyword(
    "PVTG",
    columns=[
        Field("vaporized_ogr", np.float64),
        Field("fvf", np.float64),
        Field("viscosity", np.float64),
    ],
    primary_key="pressure",
)
"""
`PVTG` - wet-gas (vaporized-oil, Rv-bracketed) PVT table.

Mirrors the structure of `PVTO` but with pressure as the outer
(primary) key and Rv as the inner column.

Columns in each data row (the `pressure` field is injected from the
primary-key line):

- `pressure`: gas pressure (psi / bar).
- `vaporized_ogr`: vaporized oil-gas ratio (stb/Mscf / sm³/sm³).
- `fvf`: gas FVF (rb/Mscf / rm³/sm³).
- `viscosity`: gas viscosity (cP).
"""

PVTGW = TableKeyword(
    "PVTGW",
    columns=[
        Field("vaporized_wgr", np.float64),
        Field("fvf", np.float64),
        Field("viscosity", np.float64),
    ],
    primary_key="pressure",
)
"""
`PVTGW` - wet-gas PVT table of a gas that carries water as vapor (`VAPWAT`).

The structure of `PVTG`, with the vaporized water-gas ratio in place of `Rv`. The row with the
largest `Rvw` in each pressure group is the saturated state at that pressure, the gas in contact
with water, and the rows of lower `Rvw` are gas that holds less water than it could.

Columns in each data row (the `pressure` field is injected from the primary-key line):

- `pressure`: gas pressure (psi / bar).
- `vaporized_wgr`: vaporized water-gas ratio (stb/Mscf / sm³/sm³).
- `fvf`: gas FVF (rb/Mscf / rm³/sm³), of the gas with its vapor.
- `viscosity`: gas viscosity (cP).
"""


SALINITY = RecordKeyword[float](
    "SALINITY",
    fields=[Field("molality", np.float64, required=False, default=0.0)],
)
"""
`SALINITY MOLALITY /` - salt content of the brine, as the molality of NaCl.

The value is in mol of salt per kg of water, in every unit system, and is `0` when defaulted. It
is converted to a salinity in ppm by weight when the case is loaded.
"""

STCOND = RecordKeyword[float](
    "STCOND",
    fields=[
        Field("temperature", np.float64, required=False),
        Field("pressure", np.float64, required=False),
    ],
)
"""
`STCOND TEMPERATURE PRESSURE /` - the standard conditions the surface volumes are measured at.

A defaulted item takes the standard value, 60 F and 1 atm, expressed in the deck's unit system
(15.56 C and 1.01325 bar for METRIC, 60 F and 14.696 psia for FIELD). A CO2 storage deck is only
accepted with those defaults.
"""

ROCK = TableKeyword(
    "ROCK",
    columns=[Field("reference_pressure", np.float64), Field("compressibility", np.float64)],
)
"""
`ROCK  P_REF  CR /`
- rock compressibility data (one record per rock region).

Columns:

- `reference_pressure`: reference pressure at which the pore volume equals the
    geometrically calculated value (psi / bar).
- `compressibility`: rock compressibility (1/psi / 1/bar).
"""

ROCKOPTS = RecordKeyword(
    "ROCKOPTS",
    fields=[
        Field(
            "stress_option",
            str,
            required=False,
            default="PRESSURE",
            options=("PRESSURE", "STRESS"),
        ),
        Field(
            "store_option", str, required=False, default="NOSTORE", options=("NOSTORE", "STORE")
        ),
        Field(
            "rock_region_array",
            str,
            required=False,
            default="PVTNUM",
            options=("PVTNUM", "SATNUM", "ROCKNUM"),
        ),
        Field("equilibration_option", str, required=False, default="NOEQLNUM"),
    ],
)
"""
`ROCKOPTS stress store region_array equilibration /` - how the `ROCK` records are used.

Fields:

- `stress_option`: `PRESSURE` (default) or `STRESS`. Only `PRESSURE` is supported.
- `store_option`: `NOSTORE` (default) or `STORE`. Only `NOSTORE` is supported.
- `rock_region_array`: the region array that picks a cell's `ROCK` record, `PVTNUM` (default),
  `SATNUM` or `ROCKNUM`. `ROCKTAB` tables are always picked by `ROCKNUM`.
- `equilibration_option`: ignored.
"""

ROCKTAB = TableKeyword(
    "ROCKTAB",
    columns=[
        Field("pressure", np.float64),
        Field("pore_volume_multiplier", np.float64),
        Field("transmissibility_multiplier", np.float64, required=False, default=1.0),
    ],
)
"""
`ROCKTAB` - tabulated pore-volume multiplier vs. pressure.

Used when rock compaction cannot be described by a single
compressibility value. Each table (one per rock region) contains rows:

- `pressure`: pressure (psi / bar).
- `pore_volume_multiplier`: pore-volume multiplier at that pressure (dimensionless).
- `transmissibility_multiplier`: transmissibility multiplier (optional, default 1.0).
"""

SWOF = TableKeyword(
    "SWOF",
    columns=[
        Field("sw", fraction),
        Field("krw", fraction),
        Field("krow", fraction),
        Field("pcow", np.float64),
    ],
)
"""
`SWOF` - water saturation function table (first relperm family).

Each table (one per saturation region) contains rows:

- `sw`: water saturation [-].
- `krw`: water relative permeability [-].
- `krow`: oil relative permeability in presence of water [-].
- `pcow`: oil-water capillary pressure Pcow = Po - Pw (psi / bar).

Rows must be in ascending `sw` order.
"""

SGOF = TableKeyword(
    "SGOF",
    columns=[
        Field("sg", fraction),
        Field("krg", fraction),
        Field("krog", fraction),
        Field("pcog", np.float64),
    ],
)
"""
`SGOF` - gas saturation function table (first relperm family).

Each table (one per saturation region) contains rows:

- `sg`: gas saturation [-].
- `krg`: gas relative permeability [-].
- `krog`: oil relative permeability in presence of gas [-].
- `pcog`: gas-oil capillary pressure Pcog = Pg - Po (psi / bar).

Rows must be in ascending `sg` order.
"""

SLGOF = TableKeyword(
    "SLGOF",
    columns=[
        Field("sl", fraction),
        Field("krg", fraction),
        Field("krog", fraction),
        Field("pcog", np.float64),
    ],
)
"""
`SLGOF` - gas saturation function table indexed by the liquid saturation (first relperm family).

Each table (one per saturation region) contains rows:

- `sl`: liquid saturation, the water and oil together, `1 - Sg` [-].
- `krg`: gas relative permeability [-].
- `krog`: oil relative permeability in presence of gas [-].
- `pcog`: gas-oil capillary pressure Pcog = Pg - Po (psi / bar).

Rows must be in ascending `sl` order. The table is the `SGOF` table with its rows reversed and
`Sg = 1 - Sl`, which is how the saturation functions read it.
"""

SWOFLET = TableKeyword(
    "SWOFLET",
    columns=[
        Field("connate_water_saturation", fraction),
        Field("critical_water_saturation", fraction),
        Field("water_l", np.float64),
        Field("water_e", np.float64),
        Field("water_t", np.float64),
        Field("water_end_point_relative_permeability", fraction),
        Field("residual_oil_saturation", fraction),
        Field("critical_oil_saturation", fraction),
        Field("oil_l", np.float64),
        Field("oil_e", np.float64),
        Field("oil_t", np.float64),
        Field("oil_end_point_relative_permeability", fraction),
        Field("capillary_pressure_l", np.float64),
        Field("capillary_pressure_e", np.float64),
        Field("capillary_pressure_t", np.float64),
        Field("capillary_pressure_at_connate_water", np.float64),
        Field("capillary_pressure_at_residual_oil", np.float64),
    ],
)
"""
`SWOFLET` - water saturation function of one region from the parameters of the LET correlation
(first relperm family), as a `SWOF` table is.

Each record is one saturation region, with the items:

- `connate_water_saturation`: lowest water saturation of the table, `Swco` [-].
- `critical_water_saturation`: water saturation below which water does not flow, `Swcr` [-].
- `water_l`, `water_e`, `water_t`: the L, E and T parameters of the water curve.
- `water_end_point_relative_permeability`: water relative permeability at the largest mobile
  water saturation, `Krtw` [-].
- `residual_oil_saturation`: lowest oil saturation of the table, `Sorw` [-].
- `critical_oil_saturation`: oil saturation below which oil does not flow, `Sowcr` [-].
- `oil_l`, `oil_e`, `oil_t`: the L, E and T parameters of the oil curve.
- `oil_end_point_relative_permeability`: oil relative permeability at the smallest mobile
  water saturation, `Krto` [-].
- `capillary_pressure_l`, `capillary_pressure_e`, `capillary_pressure_t`: the L, E and T
  parameters of the oil-water capillary pressure curve.
- `capillary_pressure_at_connate_water`: Pcow at `Swco` (psi / bar).
- `capillary_pressure_at_residual_oil`: Pcow at `1 - Sorw` (psi / bar).
"""

SGOFLET = TableKeyword(
    "SGOFLET",
    columns=[
        Field("minimum_gas_saturation", fraction),
        Field("critical_gas_saturation", fraction),
        Field("gas_l", np.float64),
        Field("gas_e", np.float64),
        Field("gas_t", np.float64),
        Field("gas_end_point_relative_permeability", fraction),
        Field("residual_oil_saturation", fraction),
        Field("critical_oil_saturation", fraction),
        Field("oil_l", np.float64),
        Field("oil_e", np.float64),
        Field("oil_t", np.float64),
        Field("oil_end_point_relative_permeability", fraction),
        Field("capillary_pressure_l", np.float64),
        Field("capillary_pressure_e", np.float64),
        Field("capillary_pressure_t", np.float64),
        Field("capillary_pressure_at_largest_gas", np.float64),
        Field("capillary_pressure_at_smallest_gas", np.float64),
    ],
)
"""
`SGOFLET` - gas saturation function of one region from the parameters of the LET correlation
(first relperm family), as a `SGOF` table is.

Each record is one saturation region, with the items:

- `minimum_gas_saturation`: lowest gas saturation of the table, `Sgl` [-].
- `critical_gas_saturation`: gas saturation below which gas does not flow, `Sgcr` [-].
- `gas_l`, `gas_e`, `gas_t`: the L, E and T parameters of the gas curve.
- `gas_end_point_relative_permeability`: gas relative permeability at the largest mobile gas
  saturation, `Krtg` [-].
- `residual_oil_saturation`: lowest oil saturation of the table, `Sorg` [-].
- `critical_oil_saturation`: oil saturation below which oil does not flow, `Sogcr` [-].
- `oil_l`, `oil_e`, `oil_t`: the L, E and T parameters of the oil curve.
- `oil_end_point_relative_permeability`: oil relative permeability at the smallest mobile gas
  saturation, `Krtog` [-].
- `capillary_pressure_l`, `capillary_pressure_e`, `capillary_pressure_t`: the L, E and T
  parameters of the gas-oil capillary pressure curve.
- `capillary_pressure_at_largest_gas`: Pcog at `1 - Swco - Sorg` (psi / bar).
- `capillary_pressure_at_smallest_gas`: Pcog at `Sgl` (psi / bar).

The connate water saturation `Swco` is the one of the region's `SWOFLET` record, or the first
water saturation of its `SWOF` table.
"""

SWFN = TableKeyword(
    "SWFN",
    columns=[
        Field("sw", fraction),
        Field("krw", fraction),
        Field("pcow", np.float64),
    ],
)
"""
`SWFN` - water saturation function table (second relperm family).

Each table contains rows:

- `sw`: water saturation [-].
- `krw`: water relative permeability [-].
- `pcow`: oil-water capillary pressure (psi / bar).

Used alongside `SOF2` or `SOF3` in the second saturation-function
family (as opposed to the `SWOF`/`SGOF` first family).
"""

SGFN = TableKeyword(
    "SGFN",
    columns=[
        Field("sg", fraction),
        Field("krg", fraction),
        Field("pcog", np.float64),
    ],
)
"""
`SGFN` - gas saturation function table (second relperm family).

Each table contains rows:

- `sg`: gas saturation [-].
- `krg`: gas relative permeability [-].
- `pcog`: gas-oil capillary pressure (psi / bar).
"""


SGWFN = TableKeyword(
    "SGWFN",
    columns=[
        Field("sg", fraction),
        Field("krg", fraction),
        Field("krw", fraction),
        Field("pcgw", np.float64),
    ],
)
"""
`SGWFN` - gas-water saturation function table, for a model with gas and water and no oil.

Each table (one per saturation region) contains rows:

- `sg`: gas saturation [-].
- `krg`: gas relative permeability [-].
- `krw`: water relative permeability at the water saturation `1 - sg` [-].
- `pcgw`: gas-water capillary pressure Pcgw = Pg - Pw (psi / bar).

Rows must be in ascending `sg` order.
"""

SOF2 = TableKeyword(
    "SOF2",
    columns=[
        Field("so", fraction),
        Field("kro", fraction),
    ],
)
"""
`SOF2` - oil relative permeability vs. oil saturation (two-phase).

Each table contains rows:

- `so`: oil saturation [-].
- `kro`: oil relative permeability [-].

Used in two-phase (oil-water or oil-gas) runs with the second
saturation-function family.
"""

SOF3 = TableKeyword(
    "SOF3",
    columns=[
        Field("so", fraction),
        Field("krow", fraction),
        Field("krog", fraction),
    ],
)
"""
`SOF3` - oil relative permeability vs. oil saturation (three-phase).

Each table contains rows:

- `so`: oil saturation [-].
- `krow`: oil relative permeability (water-oil system) [-].
- `krog`: oil relative permeability (gas-oil system) [-].

Used in three-phase runs with the second saturation-function family
alongside `SWFN` and `SGFN`.
"""

STONE1EX = TableKeyword(
    "STONE1EX",
    columns=[Field("exponent", positive, required=False, default=1.0)],
)
"""
`STONE1EX  N /` - the exponent of Stone's first model for three-phase oil relative permeability.

One record per saturation region, each closed by `/`. A defaulted record, or a region with no
record, takes 1, which is Stone's own form. Read with `STONE1`, which selects the model.

Columns:

- `exponent`: the exponent applied to the oil saturation factor and to the two water and gas
  factors of the model, positive [-].
"""


class InfluenceTableKeyword(TableKeyword):
    """
    A keyword holding several tables in one block, each terminated by `/`.

    The tables are numbered in the order they appear.
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[Table[Number]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        tables: list[Table[Number]] = []
        for record in records:
            for segment in split_segments(record.body):
                if tokenize(segment):
                    tables.extend(self._parse_flat_tables(segment))
        return tables or None


AQUTAB = InfluenceTableKeyword(
    "AQUTAB",
    columns=[
        Field("dimensionless_time", np.float64),
        Field("dimensionless_pressure", np.float64),
    ],
)
"""
`AQUTAB  TD  PD /` - aquifer influence tables for `AQUCT` aquifers.

Each table is a list of rows terminated by `/`. Tables are numbered from 2 in the
order they appear, since table 1 is the built-in influence function that an `AQUCT`
aquifer uses by default. An `AQUCT` record picks a table with its
`aquifer_influence_table_number`.

Columns:

- `dimensionless_time`: dimensionless time `tD`. Must increase down the table.
- `dimensionless_pressure`: dimensionless pressure influence function `pD(tD)`.
"""

SCALECRS = RecordKeyword[bool](
    "SCALECRS",
    fields=[Field("enabled", yes_no, required=False, default=False)],
)
"""
`SCALECRS YES|NO /` - select the alternative end-point scaling, which also honours the critical
saturations.

`parse` returns `{"enabled": bool}`; `enabled` is `False` (`NO`) when the item is left out.
"""

TRACER = RepeatedRecordKeyword[str | int](
    "TRACER",
    fields=[
        Field("name", uppercase),
        Field("fluid", uppercase, options={"WAT", "OIL", "GAS"}),
        Field("unit", str, required=False, default=""),
        Field("solution_phase", uppercase, required=False, default=""),
        Field("num_part_table", int, required=False, default=0),
        Field("adsorb_phase", uppercase, required=False, default=""),
    ],
)
"""
`TRACER NAME FLUID [UNIT [SOLUTION_PHASE [NUM_PART_TABLE [ADSORB_PHASE]]]] /` - declare passive
tracers, one record per tracer, closed by a final `/`.

The name is also what the tracer's concentration keywords carry as a suffix, e.g. `TVDPFSEA` for
a tracer called `SEA`.

Fields:

- `name`: tracer name, upper-cased.
- `fluid`: the phase that carries the tracer, one of `WAT`, `OIL` or `GAS`.
- `unit`: unit of the tracer concentration (default empty).
- `solution_phase`: the phase the tracer also dissolves in, if any (default empty).
- `num_part_table`: number of the tracer partition table (default 0, none).
- `adsorb_phase`: the phase whose adsorption the tracer follows, if any (default empty).
"""


def endpoint_array(name: str) -> ArrayKeyword:
    """
    Builds the array keyword for a saturation end-point scaling array.

    A cell that nothing assigns is `NaN` rather than `0.0`: it has no end-point of its own, and
    The end-point is taken from the saturation table there.

    :param name: Keyword name, e.g. `"SWL"`.
    :returns: The array keyword.
    """
    return ArrayKeyword(name, default_value=float("nan"))


SWL = endpoint_array("SWL")
"""`SWL` - connate (irreducible) water saturation, per cell. `NaN` where never set."""

SWCR = endpoint_array("SWCR")
"""`SWCR` - critical water saturation, per cell. `NaN` where never set."""

SWCON = endpoint_array("SWCON")
"""`SWCON` - BORES alias of `SWL`, read only when `SWL` is absent. `NaN` where never set."""

SWCRIT = endpoint_array("SWCRIT")
"""`SWCRIT` - BORES alias of `SWCR`, read only when `SWCR` is absent. `NaN` where never set."""

SWU = endpoint_array("SWU")
"""`SWU` - maximum water saturation, per cell. `NaN` where never set."""

SGL = endpoint_array("SGL")
"""`SGL` - connate gas saturation, per cell. `NaN` where never set."""

SGCR = endpoint_array("SGCR")
"""`SGCR` - critical gas saturation, per cell. `NaN` where never set."""

SGU = endpoint_array("SGU")
"""`SGU` - maximum gas saturation, per cell. `NaN` where never set."""

SOWCR = endpoint_array("SOWCR")
"""`SOWCR` - critical oil-in-water saturation, per cell. `NaN` where never set."""

SOGCR = endpoint_array("SOGCR")
"""`SOGCR` - critical oil-in-gas saturation, per cell. `NaN` where never set."""

ISGCR = endpoint_array("ISGCR")
"""
`ISGCR` - critical gas saturation of the imbibition curves, per cell (used with hysteresis).
`NaN` where never set.
"""

ISGL = endpoint_array("ISGL")
"""`ISGL` - connate gas saturation of the imbibition curves, per cell (drainage: `SGL`). `NaN` where never set."""

ISGLPC = endpoint_array("ISGLPC")
"""`ISGLPC` - connate gas saturation that scales only the imbibition capillary pressure curve, per cell. `NaN` where never set."""

ISGU = endpoint_array("ISGU")
"""`ISGU` - maximum gas saturation of the imbibition curves, per cell (drainage: `SGU`). `NaN` where never set."""

ISOGCR = endpoint_array("ISOGCR")
"""`ISOGCR` - critical oil-in-gas saturation of the imbibition curves, per cell (drainage: `SOGCR`). `NaN` where never set."""

ISOWCR = endpoint_array("ISOWCR")
"""`ISOWCR` - critical oil-in-water saturation of the imbibition curves, per cell (drainage: `SOWCR`). `NaN` where never set."""

ISWCR = endpoint_array("ISWCR")
"""`ISWCR` - critical water saturation of the imbibition curves, per cell (drainage: `SWCR`). `NaN` where never set."""

ISWL = endpoint_array("ISWL")
"""`ISWL` - connate water saturation of the imbibition curves, per cell (drainage: `SWL`). `NaN` where never set."""

ISWLPC = endpoint_array("ISWLPC")
"""`ISWLPC` - connate water saturation that scales only the imbibition capillary pressure curve, per cell. `NaN` where never set."""

ISWU = endpoint_array("ISWU")
"""`ISWU` - maximum water saturation of the imbibition curves, per cell (drainage: `SWU`). `NaN` where never set."""

IKRG = endpoint_array("IKRG")
"""`IKRG` - maximum gas relative permeability of the imbibition curve (drainage: `KRG`). `NaN` where never set."""

IKRGR = endpoint_array("IKRGR")
"""`IKRGR` - gas relative permeability of the imbibition curve at the residual (critical) oil saturation in gas (drainage: `KRGR`). `NaN` where never set."""

IKRO = endpoint_array("IKRO")
"""`IKRO` - maximum oil relative permeability of the imbibition curves (drainage: `KRO`). `NaN` where never set."""

IKRORG = endpoint_array("IKRORG")
"""`IKRORG` - oil relative permeability of the imbibition curve at the critical gas saturation (drainage: `KRORG`). `NaN` where never set."""

IKRORW = endpoint_array("IKRORW")
"""`IKRORW` - oil relative permeability of the imbibition curve at the critical water saturation (drainage: `KRORW`). `NaN` where never set."""

IKRW = endpoint_array("IKRW")
"""`IKRW` - maximum water relative permeability of the imbibition curve (drainage: `KRW`). `NaN` where never set."""

IKRWR = endpoint_array("IKRWR")
"""`IKRWR` - water relative permeability of the imbibition curve at the residual (critical) oil saturation in water (drainage: `KRWR`). `NaN` where never set."""

IPCG = endpoint_array("IPCG")
"""`IPCG` - maximum gas-oil capillary pressure of the imbibition curve, in psi (FIELD) or barsa (METRIC) (drainage: `PCG`). `NaN` where never set."""

IPCW = endpoint_array("IPCW")
"""`IPCW` - maximum oil-water capillary pressure of the imbibition curve, in psi (FIELD) or barsa (METRIC) (drainage: `PCW`). `NaN` where never set."""

SGLPC = endpoint_array("SGLPC")
"""`SGLPC` - connate gas saturation that scales only the drainage capillary pressure curve, per cell. `NaN` where never set."""

KRW = endpoint_array("KRW")
"""`KRW` - maximum water relative permeability of the drainage curves, per cell. `NaN` where never set."""


KRWR = endpoint_array("KRWR")
"""`KRWR` - water relative permeability at the critical oil-in-water saturation, per cell. `NaN` where never set."""


KRO = endpoint_array("KRO")
"""`KRO` - maximum oil relative permeability of the drainage curves, per cell. `NaN` where never set."""


KRORW = endpoint_array("KRORW")
"""`KRORW` - oil relative permeability at the critical water saturation, per cell. `NaN` where never set."""


KRORG = endpoint_array("KRORG")
"""`KRORG` - oil relative permeability at the critical oil-in-gas saturation, per cell. `NaN` where never set."""


KRG = endpoint_array("KRG")
"""`KRG` - maximum gas relative permeability of the drainage curve, per cell. `NaN` where never set."""


KRGR = endpoint_array("KRGR")
"""`KRGR` - gas relative permeability at the critical oil-in-gas saturation, per cell. `NaN` where never set."""


PCW = endpoint_array("PCW")
"""`PCW` - maximum oil-water capillary pressure of the drainage curve, per cell. `NaN` where never set."""


SWATINIT = endpoint_array("SWATINIT")
"""`SWATINIT` - initial water saturation to honour, per cell: the cell's oil-water capillary pressure curve is rescaled so equilibrium leaves the cell at it. `NaN` where never set."""


PCG = endpoint_array("PCG")
"""`PCG` - maximum gas-oil capillary pressure of the drainage curve, per cell. `NaN` where never set."""

SWLPC = endpoint_array("SWLPC")
"""`SWLPC` - connate water saturation that scales only the drainage capillary pressure curve, per cell. `NaN` where never set."""
