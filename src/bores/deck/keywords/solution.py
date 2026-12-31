"""
`SOLUTION` section keyword implementations.

The `SOLUTION` section specifies initial reservoir conditions: either as
explicit per-cell arrays (`PRESSURE`, `SWAT`, `SGAS`, `RS`,
`RV`) or via gravity/capillary equilibration (`EQUIL`), or by
restarting from a previously saved state (`RESTART`).

**Explicit initialisation keywords** (return shape `(n_cells,)`
float64 arrays):

- `PRESSURE`: initial reservoir pressure (psi in FIELD, bar in
  METRIC).
- `SWAT` / `SW`: initial water saturation.
- `SOIL` / `SO`: initial oil saturation.
- `SGAS` / `SG`: initial gas saturation.
- `RS`: initial solution gas-oil ratio.
- `RSW`: initial gas dissolved in water.
- `RV`: initial vaporized oil-gas ratio.
- `RVW`: initial vaporized water-gas ratio.

**Equilibration keyword**:

- `EQUIL`: one record per equilibration region specifying datum
  depth/pressure, contact depths, and capillary pressure at contacts.

**Tracer initialisation keywords** (`TVDPF<name>`, one per tracer declared with `TRACER`):

- `TVDPF<name>`: initial tracer concentration versus depth, one table per region.
  The tracer name is part of the keyword, so each tracer is its own keyword. `DeckFile` registers
  the keyword of every tracer it finds in a deck, so none has to be listed here; `tvdpf` builds
  the keyword for a tracer name and `tvdpf_tracer` reads the name back out of a keyword.

**Restart keyword**:

- `RESTART`: resumes from a previously written restart file instead
  of explicit initial conditions.

**Analytic aquifer keywords** (one record per aquifer):

- `AQUCT`: Carter-Tracy analytic aquifer, given by physical properties
  (permeability, porosity, compressibility, radius, thickness) plus a
  water PVT table reference.
- `AQUFETP`: Fetkovich analytic aquifer, given directly by productivity
  index, total compressibility, and initial water volume.
"""

import re
import typing

import numpy as np

from bores.datastructures import GridDimensions
from bores.deck.core import Deck, DeckParseError, first_segment, tokenize
from bores.deck.keywords.base import (
    ArrayKeyword,
    Field,
    Keyword,
    RepeatedRecordKeyword,
    TableKeyword,
)
from bores.deck.keywords.grid import AQUNUM
from bores.deck.keywords.parsers import uppercase
from bores.deck.operators import Operation

__all__ = [
    "AQUANCON",
    "AQUCT",
    "AQUFET",
    "AQUFETP",
    "AQUFLUX",
    "EQUIL",
    "PBVD",
    "PDVD",
    "PRESSURE",
    "RESTART",
    "RS",
    "RSVD",
    "RSW",
    "RTEMP",
    "RTEMPVD",
    "RV",
    "RVVD",
    "RVW",
    "RVWVD",
    "SG",
    "SGAS",
    "SO",
    "SOIL",
    "SW",
    "SWAT",
    "TEMPVD",
    "THPRES",
    "TRACER_NAME_MAX_LENGTH",
    "TVDPF_PATTERN",
    "TVDPF_PREFIX",
    "tvdpf",
    "tvdpf_tracer",
]


SWAT = SW = ArrayKeyword("SWAT", dtype=np.float64, default_value=0.0)
"""`SWAT` / `SW` - initial water saturation `[0, 1]`."""

SOIL = SO = ArrayKeyword("SOIL", dtype=np.float64, default_value=0.0)
"""`SOIL` / `SO` - initial oil saturation `[0, 1]`."""

SGAS = SG = ArrayKeyword("SGAS", dtype=np.float64, default_value=0.0)
"""`SGAS` / `SG` - initial gas saturation `[0, 1]`."""

PRESSURE = ArrayKeyword("PRESSURE", dtype=np.float64, default_value=0.0)
"""`PRESSURE` - initial reservoir pressure (psi in FIELD, barsa in METRIC)."""

RS = ArrayKeyword("RS", dtype=np.float64, default_value=0.0)
"""`RS` - initial solution gas-oil ratio (Mscf/stb in FIELD, converted to scf/stb on internal usage)."""

RSW = ArrayKeyword("RSW", dtype=np.float64, default_value=0.0)
"""`RSW` - initial gas dissolved in water, the water counterpart of `RS` (Mscf/stb in FIELD, converted to scf/stb on internal usage)."""

RV = ArrayKeyword("RV", dtype=np.float64, default_value=0.0)
"""`RV` - initial vaporized oil-gas ratio (stb/Mscf in FIELD, converted to stb/scf on internal usage)."""

RVW = ArrayKeyword("RVW", dtype=np.float64, default_value=0.0)
"""
`RVW` - initial vaporized water-gas ratio, the water the gas of each cell carries as vapor
(stb/Mscf in FIELD, converted to stb/scf on internal usage). It only matters where the gas has no
liquid water with it: gas in contact with water holds the saturated value, and a larger value is
lowered to it.
"""

EQUIL = RepeatedRecordKeyword[float](
    "EQUIL",
    fields=[
        Field("datum_depth", np.float64),
        Field("datum_pressure", np.float64),
        Field("woc_depth", np.float64, required=False, default=0.0),
        Field("pcow_at_woc", np.float64, required=False, default=0.0),
        Field("goc_depth", np.float64, required=False, default=0.0),
        Field("pcgo_at_goc", np.float64, required=False, default=0.0),
        Field("rsvd_table", int, required=False, default=0),
        Field("rvvd_table", int, required=False, default=0),
        Field("accuracy_flag", int, required=False, default=0),
        Field("compositional_init_type", int, required=False, default=1),
        Field("compositional_not_set_saturation_pressure", int, required=False),
        Field("black_oil_init_hg", int, required=False, default=0),
    ],
)
"""
`EQUIL  DATUM_DEPTH  DATUM_PRESSURE  WOC  PCOW_WOC  GOC  PCOG_GOC
RSVD_TABLE  RVVD_TABLE  ACCURACY_FLAG /` (one record per equilibration
region) - gravity/capillary equilibration data, used to derive initial
pressure and saturation distributions instead of supplying explicit
`PRESSURE` / `SWAT` / `SGAS` arrays.
 
One record per `EQLNUM` region; multiple records (one per region) are
separated by `/` within a single `EQUIL` block, and multiple `EQUIL`
blocks in the same deck are concatenated in file order.
 
Fields:
 
- `datum_depth`: depth of the datum point at which `datum_pressure`
  applies.
- `datum_pressure`: reservoir pressure at `datum_depth`.
- `woc_depth`: water-oil contact depth.
- `pcow_at_woc`: oil-water capillary pressure at the WOC (usually
  `0`).
- `goc_depth`: gas-oil contact depth.
- `pcgo_at_goc`: gas-oil capillary pressure at the GOC (usually
  `0`).
- `rsvd_table`: item 7, a switch. Positive: the region takes its own `RSVD` table (the one
  with the same number as the region). `0` or less: the oil holds the gas it dissolves at the
  gas-oil contact.
- `rvvd_table`: item 8, a switch like item 7 for the region's `RVVD` table. `0` or less: the gas
  holds the oil it vaporizes at the gas-oil contact.
- `accuracy_flag`: initialization accuracy/option switch (e.g.
  selecting compositional-vs-black-oil equilibration nuances); `0` is
  the simulator default behaviour.
- `compositional_init_type`: Compositional runs only: how the initial composition is
  set up (default 1). Not used by black-oil runs.
- `compositional_not_set_saturation_pressure`: Compositional runs only: how cells
  with no saturation pressure set are treated; `None` if omitted. Not used by black-oil runs.
- `black_oil_init_hg`: Compositional runs only: initialization option for the hydrocarbon gas phase of
  a black-oil fluid (default 0).
 
Note:
    The exact semantics of `accuracy_flag` (item 9) vary slightly
    between black-oil and compositional runs; verify
    against your simulator's manual if this run uses anything beyond
    plain black-oil equilibration.
"""

RTEMP = TableKeyword(
    "RTEMP",
    columns=[Field("temperature", np.float64)],
)
"""
`RTEMP  TEMPERATURE /`
- single reservoir temperature applied uniformly to all cells.

One record per run. Used when the reservoir temperature is spatially
constant and does not vary with depth. When both `RTEMP` and `TEMPVD`
are present, `TEMPVD` takes precedence.

Columns:

- `temperature`: reservoir temperature (°F in FIELD, °C in METRIC / LAB).
"""

TEMPVD = TableKeyword(
    "TEMPVD",
    columns=[
        Field("depth", np.float64),
        Field("temperature", np.float64),
    ],
)
"""
`TEMPVD` - temperature versus depth table.

Specifies how reservoir temperature varies with depth, one table per
equilibration region (matched by `EQLNUM`). Cell temperatures are
interpolated linearly from this table at each cell centroid depth.
Values above the shallowest entry or below the deepest entry are
clamped to the endpoint value (no extrapolation).

Each table (one per equilibration region) contains rows:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `temperature`: reservoir temperature at that depth (°F in FIELD,
  °C in METRIC / LAB).

Rows must be in ascending depth order.
"""

RTEMPVD = TableKeyword(
    "RTEMPVD",
    columns=[
        Field("depth", np.float64),
        Field("temperature", np.float64),
    ],
)
"""
`RTEMPVD` - temperature versus depth table.

Same as `TEMPVD` but used in more recent simulator versions

Specifies how reservoir temperature varies with depth, one table per
equilibration region (matched by `EQLNUM`). Cell temperatures are
interpolated linearly from this table at each cell centroid depth.
Values above the shallowest entry or below the deepest entry are
clamped to the endpoint value (no extrapolation).

Each table (one per equilibration region) contains rows:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `temperature`: reservoir temperature at that depth (°F in FIELD,
  °C in METRIC / LAB).

Rows must be in ascending depth order.
"""


RSVD = TableKeyword(
    "RSVD",
    columns=[
        Field("depth", np.float64),
        Field("solution_gor", np.float64),
    ],
)
"""
`RSVD` - solution GOR versus depth table.

One table per equilibration region (matched by `EQLNUM`). Gives Rs
below the bubble point as a function of depth for saturated-oil
columns; cells are linearly interpolated from this table at their
centroid depth instead of using the PVT table's bubble-point Rs
directly. Values outside the table range are clamped to the endpoint
(no extrapolation).

Columns:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `solution_gor`: solution gas-oil ratio at that depth (scf/stb in FIELD).
"""

RVVD = TableKeyword(
    "RVVD",
    columns=[
        Field("depth", np.float64),
        Field("vaporized_ogr", np.float64),
    ],
)
"""
`RVVD` - vaporized oil-gas ratio versus depth table.

Same convention as `RSVD` but for Rv above the dew point in
gas-condensate columns.

Columns:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `vaporized_ogr`: vaporized oil-gas ratio at that depth (stb/scf in FIELD).
"""

RVWVD = TableKeyword(
    "RVWVD",
    columns=[
        Field("depth", np.float64),
        Field("vaporized_wgr", np.float64),
    ],
)
"""
`RVWVD` - vaporized water-gas ratio versus depth table.

One table per equilibration region, like `RVVD`. It gives the water the gas holds at a depth where
the gas has no liquid water with it, and is read when the deck has no `RVW`.

Columns:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `vaporized_wgr`: vaporized water-gas ratio at that depth (stb/Mscf in FIELD).
"""

PBVD = TableKeyword(
    "PBVD",
    columns=[
        Field("depth", np.float64),
        Field("bubble_point_pressure", np.float64),
    ],
)
"""
`PBVD` - bubble-point pressure versus depth table.

The alternative to `RSVD` for giving the dissolved gas of the oil in a region: the oil at a depth
holds the gas it dissolves at the bubble-point pressure the table gives there. One table per
equilibration region, taken when the region's `EQUIL` item 7 is positive and it has no `RSVD`
table.

Columns:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `bubble_point_pressure`: bubble-point pressure at that depth (psi in FIELD, bar in METRIC).
"""

PDVD = TableKeyword(
    "PDVD",
    columns=[
        Field("depth", np.float64),
        Field("dew_point_pressure", np.float64),
    ],
)
"""
`PDVD` - dew-point pressure versus depth table.

The alternative to `RVVD` for gas: the gas at a depth holds the oil it vaporizes at the dew-point
pressure the table gives there. One table per equilibration region, taken when the region's
`EQUIL` item 8 is positive and it has no `RVVD` table.

Columns:

- `depth`: true vertical depth (ft in FIELD, m in METRIC).
- `dew_point_pressure`: dew-point pressure at that depth (psi in FIELD, bar in METRIC).
"""


TVDPF_PREFIX = "TVDPF"
"""Start of the keyword that gives the initial concentration of a tracer versus depth."""

TRACER_NAME_MAX_LENGTH = 8 - len(TVDPF_PREFIX)
"""Longest tracer name that fits in a `TVDPF<name>` keyword, which is at most eight characters."""

TVDPF_PATTERN = re.compile(rf"{TVDPF_PREFIX}(?P<tracer>\w{{1,{TRACER_NAME_MAX_LENGTH}}})")


def tvdpf_tracer(keyword_name: str) -> str | None:
    """
    Returns the tracer a `TVDPF<name>` keyword belongs to.

    :param keyword_name: Name of a keyword, such as `"TVDPFSEA"`.
    :returns: The tracer name (`"SEA"`), or `None` when the keyword is not a tracer
        concentration table.
    """
    match = TVDPF_PATTERN.fullmatch(keyword_name.upper())
    return match.group("tracer") if match is not None else None


def tvdpf(tracer: str) -> TableKeyword:
    """
    Builds the `TVDPF<tracer>` keyword: initial concentration of a tracer versus depth.

    The tracer name is part of the keyword (`TVDPFSEA` for a tracer called `SEA`). `DeckFile`
    registers the keyword of every tracer concentration table it finds, so this is only needed to
    read one from a deck that was built without it, or to replace the registered one:

        deck_file.add_keywords(tvdpf("XYZ"))

    One table per record, numbered in the order they are written (`EQLDIMS` gives the most there
    can be, in its item `max_tracer_concentration_depth_tables`). Each table is a list of rows, each with:

    - `depth`: true vertical depth (ft in FIELD, m in METRIC).
    - `concentration`: free-phase tracer concentration at that depth (in the tracer's own unit).

    :param tracer: Tracer name, as declared with `TRACER` (at most three characters, since
        `TVDPF` leaves three of the eight characters a keyword can have).
    :returns: The table keyword.
    """
    return TableKeyword(
        f"{TVDPF_PREFIX}{tracer.upper()}",
        columns=[
            Field("depth", np.float64),
            Field("concentration", np.float64),
        ],
    )


class RestartKeyword(Keyword[dict[str, typing.Any]]):
    """
    The `RESTART` keyword: resume a run from a previously written
    restart file instead of the explicit `PRESSURE` / `SWAT` / `SGAS` /
    `EQUIL` initial-conditions keywords.

    `parse` returns `{"root_name": str, "report_step": int}`, or
    `None` if absent.

    Example deck fragment:

        RESTART
         CASE1 100 /
    """

    def __init__(self) -> None:
        super().__init__("RESTART")

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> dict[str, typing.Any] | None:
        record = deck.get_single_record_for(self.name)
        if record is None:
            return None

        body = first_segment(record.body)
        tokens = tokenize(body)
        if len(tokens) < 2:
            raise DeckParseError(
                f"RESTART: expected 2 tokens (ROOT_NAME REPORT_STEP); "
                f"got {len(tokens)}: {list(tokens)!r}."
            )

        try:
            report_step = int(tokens[1])
        except ValueError as exc:
            raise DeckParseError(
                f"RESTART: report step token {tokens[1]!r} is not an integer."
            ) from exc

        return {"root_name": tokens[0], "report_step": report_step}


AQUCT = RepeatedRecordKeyword[float](
    "AQUCT",
    fields=[
        Field("aquifer_id", int),
        Field("datum_depth", np.float64),
        Field("initial_pressure", np.float64, required=False, default=None),
        Field("permeability", np.float64),
        Field("porosity", np.float64, required=False, default=1.0),
        Field("total_compressibility", np.float64),
        Field("radius", np.float64),
        Field("thickness", np.float64),
        Field("influence_angle", np.float64, required=False, default=360.0),
        Field("pvt_table_number", int, required=False, default=1),
        Field("aquifer_influence_table_number", int, required=False, default=1),
        Field("initial_salt_concentration", np.float64, required=False),
        Field("aquifer_temperature", np.float64, required=False),
    ],
)
"""
`AQUCT  AQUIFER_ID  DATUM_DEPTH  INITIAL_PRESSURE  PERMEABILITY  POROSITY
TOTAL_COMPRESSIBILITY  RADIUS  THICKNESS  INFLUENCE_ANGLE  PVT_TABLE_NUMBER
AQUIFER_INFLUENCE_TABLE_NUMBER /` (one record per aquifer) - Carter-Tracy
analytic aquifer definitions.

Multiple records (one per aquifer) are separated by `/` within a single
`AQUCT` block, and multiple `AQUCT` blocks in the same deck are
concatenated in file order.

Fields:

- `aquifer_id`: aquifer identification number, referenced later by
  `AQUANCON` to attach the aquifer to grid connections.
- `datum_depth`: depth at which `initial_pressure` applies.
- `initial_pressure`: aquifer pressure at `datum_depth`. May be defaulted
  with `1*`, in which case it is taken from the initial reservoir pressure of the
  cells the aquifer is connected to.
- `permeability`: aquifer permeability.
- `porosity`: aquifer porosity (fraction).
- `total_compressibility`: combined rock and water compressibility.
- `radius`: radius of the reservoir, i.e. the aquifer's inner
  (reservoir-contact) radius. Used to derive dimensionless time; the
  aquifer's own outer extent is a separate quantity this keyword does
  not supply.
- `thickness`: aquifer thickness.
- `influence_angle`: angle subtended by the aquifer at the reservoir,
  in degrees. `360` (a fully encircling aquifer) if omitted.
- `pvt_table_number`: water PVT table number, for water viscosity and
  formation volume factor at aquifer conditions. `1` if omitted.
- `aquifer_influence_table_number`: `AQUTAB` table number giving a
  custom dimensionless pressure influence function. `1` selects the
  built-in infinite-acting Van Everdingen-Hurst behaviour, the default.
  `AQUTAB` tables are numbered from 2 in the order they appear.
- `initial_salt_concentration`: initial salt concentration of the aquifer water, for brine
  tracking; `None` if omitted.
- `aquifer_temperature`: temperature of the aquifer water, for thermal runs; `None` if omitted.
"""

AQUFETP_RECORDS = RepeatedRecordKeyword[float](
    "AQUFETP",
    fields=[
        Field("aquifer_id", int),
        Field("datum_depth", np.float64),
        Field("initial_pressure", np.float64, required=False, default=None),
        Field("initial_water_volume", np.float64),
        Field("total_compressibility", np.float64),
        Field("productivity_index", np.float64),
        Field("pvt_table_number", int, required=False, default=1),
        Field("salt_concentration", np.float64, required=False, default=0.0),
        Field("aquifer_temperature", np.float64, required=False),
    ],
)
"""
`AQUFETP  AQUIFER_ID  DATUM_DEPTH  INITIAL_PRESSURE  INITIAL_WATER_VOLUME
TOTAL_COMPRESSIBILITY  PRODUCTIVITY_INDEX  PVT_TABLE_NUMBER
SALT_CONCENTRATION /` (one record per aquifer) - Fetkovich analytic
aquifer definitions.

Multiple records (one per aquifer) are separated by `/` within a single
`AQUFETP` block, and multiple `AQUFETP` blocks in the same deck are
concatenated in file order.

Fields:

- `aquifer_id`: aquifer identification number, referenced later by
  `AQUANCON` to attach the aquifer to grid connections.
- `datum_depth`: depth at which `initial_pressure` applies.
- `initial_pressure`: aquifer pressure at `datum_depth`. May be defaulted
  with `1*`, in which case it is taken from the initial reservoir pressure of the
  cells the aquifer is connected to.
- `initial_water_volume`: `W_i`, the aquifer's initial water volume.
- `total_compressibility`: combined rock and water compressibility.
- `productivity_index`: aquifer productivity index `J`.
- `pvt_table_number`: water PVT table number. `1` if omitted.
- `salt_concentration`: initial salt concentration, for brine tracking.
  `0` if omitted.
- `aquifer_temperature`: temperature of the aquifer water, for thermal runs; `None` if omitted.
"""

AQUANCON_RECORDS = RepeatedRecordKeyword[typing.Any](
    "AQUANCON",
    fields=[
        Field("aquifer_id", int),
        Field("i1", int),
        Field("i2", int),
        Field("j1", int),
        Field("j2", int),
        Field("k1", int),
        Field("k2", int),
        Field("face", uppercase, options={"I+", "I-", "J+", "J-", "K+", "K-"}),
        Field("influx_coefficient", np.float64, required=False, default=None),
        Field("connection_multiplier", np.float64, required=False, default=1.0),
        Field(
            "connect_adjoining_active_cell",
            uppercase,
            required=False,
            default="NO",
            options={"YES", "NO"},
        ),
    ],
)
"""
`AQUANCON  AQUIFER_ID  I1  I2  J1  J2  K1  K2  FACE  INFLUX_COEFFICIENT
CONNECTION_MULTIPLIER  CONNECT_ADJOINING_ACTIVE_CELL /` (one record per box) -
attaches an analytic (`AQUCT`/`AQUFETP`) or flux (`AQUFLUX`) aquifer to a
box of grid cells' faces. Several records for the same `aquifer_id` are
unioned.

Multiple records are separated by `/` within a single `AQUANCON` block,
and multiple `AQUANCON` blocks in the same deck are concatenated in file
order.

Fields:

- `aquifer_id`: id of the `AQUCT`/`AQUFETP`/`AQUFLUX` aquifer this
  connection belongs to.
- `i1`, `i2`, `j1`, `j2`, `k1`, `k2`: 1-based, inclusive IJK box of cells
  to connect, passed through unchanged.
- `face`: which face of each cell in the box to connect, one of
  `I+`, `I-`, `J+`, `J-`, `K+`, `K-`.
- `influx_coefficient`: overrides the connection's face area for aquifer
  influence. `None` (the default) means use the face's own area.
  An aquifer's influx is shared between its faces in proportion to these.
- `connection_multiplier`: multiplies the resolved influx coefficient.
  `1.0` if omitted.
- `connect_adjoining_active_cell`: `YES`/`NO`, whether the aquifer may connect to a
  cell face that adjoins another active cell. `NO` if omitted, which connects only
  faces on the edge of the active grid. Only `NO` is supported, so with `YES` the faces
  that adjoin an active cell are still left out.

A face can only be connected to one aquifer. Connecting the same face to two different
aquifers is an error.
"""

AQUFLUX = RepeatedRecordKeyword[float](
    "AQUFLUX",
    fields=[
        Field("aquifer_id", int),
        Field("flux", np.float64),
        Field("salt_concentration", np.float64, required=False),
        Field("aquifer_temperature", np.float64, required=False),
        Field("aquifer_pressure", np.float64, required=False),
    ],
)
"""
`AQUFLUX  AQUIFER_ID  FLUX /` (one record per aquifer) - flux-specified
analytic aquifer: a fixed influx rate rather than one derived from
pressure difference. Attached to grid cells the same way as `AQUCT`/
`AQUFETP`, via `AQUANCON`. The flux is per unit of face area, so each connected face
takes `FLUX` times its own area times the `AQUANCON` connection multiplier.

Multiple records (one per aquifer) are separated by `/` within a single
`AQUFLUX` block, and multiple `AQUFLUX` blocks in the same deck are
concatenated in file order.

Fields:

- `aquifer_id`: aquifer identification number, referenced by
  `AQUANCON` to attach the aquifer to grid connections.
- `flux`: constant influx per unit of connected face area: liquid surface
  volume per day per unit area (STB/day/ft² in FIELD units).
- `salt_concentration`: salt concentration of the influx water, for brine tracking; `None` if
  omitted.
- `aquifer_temperature`: temperature of the influx water, for thermal runs; `None` if omitted.
- `aquifer_pressure`: pressure of the aquifer; `None` if omitted.
"""

THPRES = RepeatedRecordKeyword[float](
    "THPRES",
    fields=[
        Field("from_region", int),
        Field("to_region", int),
        Field("threshold_pressure", np.float64, required=False, default=None),
    ],
)
"""
`THPRES  REGION_FROM  REGION_TO  THRESHOLD_PRESSURE /` (one record per pair of equilibration
regions) - the pressure difference that must be exceeded before a phase flows between two
equilibration regions. Needs `THPRES` in `EQLOPTS`.

Fields:

- `from_region`: an equilibration (`EQLNUM`) region number.
- `to_region`: the other region number. The threshold applies to flow either way, unless the deck
  lists `IRREVERS` (not supported).
- `threshold_pressure`: the pressure (psi in FIELD, barsa in METRIC). `None` if defaulted, which
  makes it the pressure difference between the regions at the start of the run, so that nothing
  flows between them until a pressure difference grows beyond what the initial state had.

Multiple records are separated by `/` within a block and the block ends with a lone `/`.
"""

RESTART = RestartKeyword()
"""
`RESTART  ROOT_NAME  REPORT_STEP /` - resume from a saved restart file.
 
Fields (returned as a dict rather than via `Field`, since the second
token's "is this required" rule depends only on simple positional
arity, not the usual optional/`1*` trailing-default convention):
 
- `root_name`: root filename (without extension) of the restart
  case to resume from.
- `report_step`: report step number within that case to resume from.
 
`parse` returns `{"root_name": str, "report_step": int}`, or `None`
if absent.
"""


AQUFET = RepeatedRecordKeyword[typing.Any](
    "AQUFET",
    fields=[
        Field("datum_depth", np.float64),
        Field("initial_pressure", np.float64, required=False, default=None),
        Field("initial_water_volume", np.float64),
        Field("total_compressibility", np.float64),
        Field("productivity_index", np.float64),
        Field("pvt_table_number", int, required=False, default=1),
        Field("i1", int),
        Field("i2", int),
        Field("j1", int),
        Field("j2", int),
        Field("k1", int),
        Field("k2", int),
        Field("face", uppercase, options={"I+", "I-", "J+", "J-", "K+", "K-"}),
        Field("influx_coefficient", np.float64, required=False, default=None),
        Field("connection_multiplier", np.float64, required=False, default=1.0),
    ],
)
"""
`AQUFET  DATUM_DEPTH  INITIAL_PRESSURE  INITIAL_WATER_VOLUME  TOTAL_COMPRESSIBILITY
PRODUCTIVITY_INDEX  PVT_TABLE_NUMBER  I1  I2  J1  J2  K1  K2  FACE  INFLUX_COEFFICIENT
CONNECTION_MULTIPLIER /` (one record per aquifer) - a Fetkovich aquifer and the box of cell faces
it is attached to, in one record: an `AQUFETP` record and an `AQUANCON` record.

An aquifer is numbered after the aquifers the deck numbers itself (`AQUCT`, `AQUFETP`, `AQUFLUX`,
`AQUNUM`, `AQUANCON`), in the order of the records. The fields are those of the two keywords.
"""


def get_aqufet_aquifers(deck: Deck) -> list[tuple[dict[str, typing.Any], dict[str, typing.Any]]]:
    """
    Splits each `AQUFET` record into the `AQUFETP` record and the `AQUANCON` record it stands for.

    :param deck: The deck to read.
    :returns: `(aquifer record, connection record)` for each `AQUFET` record, in deck order, with
        the ids that follow the largest one the deck gives.
    """
    records = AQUFET.parse(deck, None)
    if not records:
        return []

    taken = [
        int(record["aquifer_id"])
        for keyword in (AQUCT, AQUFETP_RECORDS, AQUFLUX, AQUANCON_RECORDS, AQUNUM)
        for record in keyword.parse(deck, None) or []
    ]
    first = max(taken, default=0) + 1
    pairs = []
    for offset, record in enumerate(records):
        aquifer_id = first + offset
        aquifer = {
            "aquifer_id": aquifer_id,
            "datum_depth": record["datum_depth"],
            "initial_pressure": record["initial_pressure"],
            "initial_water_volume": record["initial_water_volume"],
            "total_compressibility": record["total_compressibility"],
            "productivity_index": record["productivity_index"],
            "pvt_table_number": record["pvt_table_number"],
            "salt_concentration": 0.0,
            "aquifer_temperature": None,
        }
        connection = {
            "aquifer_id": aquifer_id,
            **{name: record[name] for name in ("i1", "i2", "j1", "j2", "k1", "k2", "face")},
            "influx_coefficient": record["influx_coefficient"],
            "connection_multiplier": record["connection_multiplier"],
            "connect_adjoining_active_cell": "NO",
        }
        pairs.append((aquifer, connection))
    return pairs


class AquiferKeyword(RepeatedRecordKeyword[typing.Any]):
    """
    `AQUFETP` or `AQUANCON`, with the records the deck's `AQUFET` records stand for added after the
    ones written under its own name.
    """

    __slots__ = ("plain", "position")

    def __init__(self, plain: RepeatedRecordKeyword[typing.Any], *, position: int) -> None:
        """
        :param plain: The keyword that reads the records written under the name.
        :param position: Which record of `get_aqufet_aquifers` each one takes: 0 for the aquifer,
            1 for the connection.
        """
        super().__init__(plain.name, plain.fields)
        self.plain = plain
        self.position = position

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[dict[str, typing.Any]] | None:
        records = list(self.plain.parse(deck, dims) or [])
        records.extend(pair[self.position] for pair in get_aqufet_aquifers(deck))
        return records or None


AQUFETP = AquiferKeyword(AQUFETP_RECORDS, position=0)
"""`AQUFETP`, and the aquifers of `AQUFET` records."""

AQUANCON = AquiferKeyword(AQUANCON_RECORDS, position=1)
"""`AQUANCON`, and the connections of `AQUFET` records."""
