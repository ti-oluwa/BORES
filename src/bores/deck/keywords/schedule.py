"""
SCHEDULE section keyword implementations.

The SCHEDULE section is the last section of a black-oil deck. It
advances simulated time (`DATES` / `TSTEP`) and defines/controls wells and
groups as the run proceeds. Unlike the GRID/PROPS sections, most SCHEDULE
keywords are *time-ordered events* rather than static data: the same well
can be opened, closed, and re-targeted by repeated keyword occurrences at
different points in the deck, and callers are expected to apply them in
file order alongside the `DATES`/`TSTEP` timeline.

**Time advancement**:

- `DATES`: see `bores.deck.keywords.base.DatesKeyword`, registered
  here as part of the SCHEDULE keyword set.
- `TSTEP`: see `bores.deck.keywords.base.TStepKeyword`, likewise.

**Well/group definition**:

- `WELSPECS`: declare a well (location, group, preferred phase).
- `COMPDAT`: declare/modify well connections (completions).
- `GRUPTREE`: declare the group hierarchy.

**Well/group control**:

- `WCONPROD`: producer rate/pressure targets.
- `WCONINJE`: injector rate/pressure targets.
- `WELOPEN`: open/shut/stop a well or specific connections.
- `WELTARG`: modify a single control target on an existing well.
- `WPIMULT`: well productivity-index multiplier.

**Simulator controls**:

- `TUNING`: time step selection, convergence and iteration limits, from a point in time onwards.
- `ZIPPY2`: simulator settings written as `NAME=VALUE`, from a point in time onwards.
- `GCONPROD`: group production targets/guide rates.
- `GCONINJE`: group injection targets.

**Economic limits / well testing**:

- `WECON`: well economic limits (auto-shut-in thresholds).
- `WTEST`: automatic well re-opening / testing schedule.
"""

import typing

import numpy as np

from bores.datastructures import GridDimensions
from bores.deck.core import Deck, DeckParseError, first_segment, split_segments, tokenize
from bores.deck.keywords.base import (
    DatesKeyword,
    Field,
    HeaderedScheduledRecordKeyword,
    Keyword,
    MultiRecordScheduledKeyword,
    RecordKeyword,
    ScheduledRecordKeyword,
    SettingsKeyword,
    TimeUnit,
    get_defined_wells,
    get_schedule_times,
    get_well_list_edits,
)
from bores.deck.keywords.parsers import preferred_phase, uppercase, yes_no
from bores.deck.operators import Operation
from bores.types import FiveDimensions, Integer, Number, NumberArray, OneDimension, TwoDimensions

__all__ = [
    "CECON",
    "COMPDAT",
    "COMPSEGS",
    "CSKIN",
    "DATES",
    "DRSDT",
    "DRVDT",
    "FBHPDEF",
    "GCONINJE",
    "GCONPROD",
    "GECON",
    "GRUPTREE",
    "SOURCE",
    "TSTEP",
    "TUNING",
    "VFPINJ",
    "VFPPROD",
    "WCONHIST",
    "WCONINJE",
    "WCONINJH",
    "WCONPROD",
    "WDFAC",
    "WDFACCOR",
    "WECON",
    "WECONINJ",
    "WELDRAW",
    "WELOPEN",
    "WELPI",
    "WELSEGS",
    "WELSPECS",
    "WELTARG",
    "WGRUPCON",
    "WINJMULT",
    "WLIFT",
    "WLIST",
    "WPAVE",
    "WPIMULT",
    "WRFT",
    "WRFTPLT",
    "WTEST",
    "WTMULT",
    "ZIPPY2",
    "VFPInjectorDeckTable",
    "VFPProducerDeckTable",
]


DATES = DatesKeyword("DATES")
"""
`DATES  D MON YYYY / ... /` - advance simulated time to one or more
explicit calendar dates.

See `bores.deck.keywords.base.DatesKeyword`. `parse` returns a
`List[datetime.date]`, or `None` if absent.
"""


class TStepKeyword(Keyword[list[float]]):
    """
    The `TSTEP` keyword: a flat list of time-step sizes terminated by
    `/`.

    `N*value` repeat syntax is already expanded by
    `bores.deck.core.tokenize`, so `30*30` correctly yields
    thirty entries of `30.0`.

    Multiple `TSTEP` blocks in the same deck are concatenated in file
    order, following the deck's semantics.

    `parse` returns a `List[float]`, or `None` when the keyword
    is absent.

    Example deck fragment:

        TSTEP
         30 30 30 90 /
    """

    def __init__(self) -> None:
        super().__init__("TSTEP")

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[float] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        steps: list[float] = []
        for record in records:
            body = first_segment(record.body)
            tokens = tokenize(body)
            for token in tokens:
                try:
                    steps.append(float(token))
                except ValueError as exc:
                    raise DeckParseError(
                        f"{self.name}: non-numeric time-step value {token!r}: {exc}"
                    ) from exc

        return steps or None


TSTEP = TStepKeyword()
"""
`TSTEP  dt1 dt2 ... /` - advance simulated time by one or more explicit
step sizes (in the deck's declared time unit, days for FIELD/METRIC).
"""


WELSPECS = ScheduledRecordKeyword[str | float | bool](
    "WELSPECS",
    fields=[
        Field("well", str),
        Field("group", str),
        Field("i", int),
        Field("j", int),
        Field("reference_depth", np.float64, required=False, default=None),
        Field(
            "phase",
            preferred_phase,
            required=False,
            default="OIL",
            options={"OIL", "WATER", "GAS", "LIQ"},
        ),
        Field("drainage_radius", np.float64, required=False, default=None),
        Field(
            "inflow_equation",
            uppercase,
            required=False,
            default="STD",
            options={"STD", "NO", "R-G", "P-P", "GPP"},
        ),
        Field(
            "auto_shut",
            uppercase,
            required=False,
            default="SHUT",
            options={"SHUT", "STOP"},
        ),
        Field("enable_crossflow", type=yes_no, required=False, default=True),
        Field("pvt_table", int, required=False, default=0),
        Field(
            "density_calculation_method",
            uppercase,
            required=False,
            default="SEG",
            options={"SEG", "AVG"},
        ),
        Field("fluid_in_place_region", int, required=False, default=0),
        Field("frontsim_item_1", str, required=False),
        Field("frontsim_item_2", str, required=False),
        Field("well_model", uppercase, required=False, default="STD"),
        Field("polymer_table_number", int, required=False, default=0),
    ],
)
"""
`WELSPECS 'WELL' 'GROUP' I J [ref_depth] [phase] ... / ... /`
- declare a well's name, parent group, surface location, and defaults.

Multiple `WELSPECS` blocks in the same deck are concatenated in file
order (a deck typically only declares each well once, but a deck may repeat it
later blocks to add more wells as drilling progresses).

Fields:

- `well`: well name.
- `group`: parent group name.
- `i` / `j`: 1-based structured grid location of the wellhead.
- `reference_depth`: BHP reference depth; defaults to the first
  completion's mid-perforation depth when absent (`None` here).
- `phase`: preferred phase (`OIL`, `WATER`, `GAS`, `LIQ`). `WAT` is accepted
  and returned as `WATER`.
- `drainage_radius`: well drainage radius for PI calculations.
- `inflow_equation`: inflow equation type (`STD`, `NO`, `R-G`, `P-P`, or `GPP`).
- `auto_shut`: automatic shut-in behaviour (`SHUT` or `STOP`).
- `enable_crossflow`: whether crossflow between completions is allowed (`YES` or
  `NO`, returned as a `bool`). `True` if omitted.
- `pvt_table`: PVT region override (`0` = use cell's `PVTNUM`).
- `density_calculation_method`: wellbore density calculation method (`SEG` or `AVG`).
- `fluid_in_place_region`: fluid-in-place region the well is reported against (`0` = the region
  of its connection cells).
- `frontsim_item_1`: reserved for FrontSim; not used here.
- `frontsim_item_2`: reserved for FrontSim; not used here.
- `well_model`: well model type; `STD` (the standard well model) if omitted.
- `polymer_table_number`: polymer table number for the well (`0` = the table of its connection
  cells).
"""

COMPDAT = ScheduledRecordKeyword[str | float](
    "COMPDAT",
    expands_well_patterns=True,
    keeps_position=True,
    fields=[
        Field("well", str),
        Field("i", int, required=False, default=0),
        Field("j", int, required=False, default=0),
        Field("k1", int),
        Field("k2", int),
        Field(
            "status",
            uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "SHUT", "AUTO"},
        ),
        Field("saturation_table", int, required=False, default=0),
        Field("connection_factor", np.float64, required=False, default=None),
        Field("diameter", np.float64, required=False, default=0.0),
        Field("kh", np.float64, required=False, default=None),
        Field("skin", np.float64, required=False, default=0.0),
        Field("d_factor", np.float64, required=False, default=0.0),
        Field(
            "direction",
            uppercase,
            required=False,
            default="Z",
            options={"X", "Y", "Z"},
        ),
        Field("pressure_equivalent_radius", np.float64, required=False, default=None),
    ],
)
"""
`COMPDAT 'WELL' I J K1 K2 [status] [sat_table] [conn_factor] ... / ... /`
- declare or modify well connections (completions).

14 standard items; the last several are very commonly defaulted (`1*`).
Multiple `COMPDAT` blocks are concatenated in file order, since the same
well/connection can be re-completed or re-parametrised later in the
schedule.

Fields:

- `well`: well name.
- `i` / `j`: 1-based structured grid column of the connection. `0` (or defaulted) means the
  location of the well's head from its `WELSPECS`; `get_compdat_records` fills it in.
- `k1` / `k2`: 1-based top/bottom layer of the connection
  interval (a single-layer connection has `k1 == k2`).
- `status`: `OPEN`, `SHUT`, or `AUTO`.
- `saturation_table`: saturation table number override (`0` = use
  the cell's `SATNUM`).
- `connection_factor`: explicit transmissibility/connection factor;
  `None` means it is computed from geometry and `PERMX`/`PERMY`.
- `diameter`: wellbore diameter at this connection.
- `kh`: explicit permeability-thickness product;
  `None` means it is computed from the grid.
- `skin`: mechanical skin factor.
- `d_factor`: non-Darcy (rate-dependent) skin factor.
- `direction`: completion direction (`X`, `Y`, or `Z`).
- `pressure_equivalent_radius`: pressure-equivalent radius of the connection's grid
  block; `None` means it is computed from the grid.
"""

WELSEGS = HeaderedScheduledRecordKeyword(
    "WELSEGS",
    header_fields=[
        Field("well", str),
        Field("reference_depth", np.float64),
        Field("tubing_length_to_first_segment", np.float64, required=False, default=0.0),
        Field("first_segment_volume", np.float64, required=False, default=None),
        Field("length_depth_mode", uppercase, options={"INC", "ABS"}),
        Field(
            "pressure_drop_model",
            uppercase,
            required=False,
            default="HFA",
            options={"H--", "HF-", "HFA"},
        ),
        Field(
            "flow_model",
            uppercase,
            required=False,
            default="HO",
            options={"HO", "DF"},
        ),
        Field("top_segment_x", np.float64, required=False),
        Field("top_segment_y", np.float64, required=False),
        Field("top_segment_pipe_wall_area", np.float64, required=False),
        Field("top_segment_pipe_wall_volumetric_heat_capacity", np.float64, required=False),
        Field("top_segment_pipe_wall_thermal_conductivity", np.float64, required=False),
    ],
    detail_fields=[
        Field("first_segment", int),
        Field("last_segment", int),
        Field("branch", int),
        Field("outlet_segment", int),
        Field("length", np.float64),
        Field("depth_change", np.float64),
        Field("diameter", np.float64),
        Field("roughness", np.float64, required=False, default=0.0),
        Field("cross_sectional_area", np.float64, required=False, default=None),
        Field("volume", np.float64, required=False, default=None),
        Field("length_x", np.float64, required=False),
        Field("length_y", np.float64, required=False),
        Field("pipe_wall_area", np.float64, required=False),
        Field("pipe_wall_volumetric_heat_capacity", np.float64, required=False),
        Field("pipe_wall_thermal_conductivity", np.float64, required=False),
    ],
)
"""
`WELSEGS 'WELL' DEPTH1 [TLEN1] [VOL1] LEN&DEP [PRESDROP] / segment records... /`
- defines a multi-segment well's segment tree: one header record for the
well, then one record per segment (or contiguous segment range).

`bores.wells.deck.load_well_segments` reads every branch: the main bore
(`branch == 1`) becomes the well's trajectory and the others its laterals. It
uses the shape of the segment tree only, and warns that the fields marked "no
effect" below are not used.

Header fields:

- `well`: well name.
- `reference_depth`: depth of the first segment node (deck
  item 2, `DEPTH1`) - the same BHP/THP reference `WELSPECS` establishes.
- `tubing_length_to_first_segment`: along-hole length from the wellhead
  to the first segment node (deck item 3, `TLEN1`); zero if defaulted.
- `first_segment_volume`: wellbore volume of the first segment
  (deck item 4, `VOL1`); `None` means it is computed from geometry. No effect.
- `length_depth_mode`: how the segment records give lengths and depths. It has no default, so
  a deck must write it. `INC`: each record's `length`/`depth_change` are added to those of its
  outlet segment. `ABS`: they are the distance from the wellhead and the depth of the node.
- `pressure_drop_model`: which pressure-drop components apply
  (`H`ydrostatic/`F`riction/`A`cceleration): `HFA`, `HF-`, or `H--`.
  No effect.
- `flow_model`: multiphase flow model in the segments: `HO`
  (homogeneous) or `DF` (drift flux). No effect.
- `top_segment_x`: X coordinate of the first segment's node; `None` if omitted.
- `top_segment_y`: Y coordinate of the first segment's node; `None` if omitted.
- `top_segment_pipe_wall_area`: cross-sectional area of the first segment's pipe wall (thermal
  runs); `None` if omitted.
- `top_segment_pipe_wall_volumetric_heat_capacity`: volumetric heat capacity of the first
  segment's pipe wall (thermal runs); `None` if omitted.
- `top_segment_pipe_wall_thermal_conductivity`: thermal conductivity of the first segment's pipe
  wall (thermal runs); `None` if omitted.

Segment record fields:

- `first_segment` / `last_segment`: segment number, or an inclusive
  range of them. The first flows into `outlet_segment` and each later one into the
  segment before it. Numbers start at 2, as the header gives segment 1.
- `branch`: which branch this segment belongs
  to (`1` is always the main bore).
- `outlet_segment`: the segment this one flows into,
  forming the tree; the main bore's own first segment outlets to `1`
  (the reference node itself). A lateral's first segment names the segment it leaves.
- `length` / `depth_change`: with `INC`, the along-hole length and true-vertical-depth
  change of each segment of the range. With `ABS`, the distance from the wellhead and the
  true vertical depth of the range's last node, the others lying evenly between.
- `diameter` / `roughness`: tubing inner diameter and absolute
  roughness for this segment. No effect.
- `cross_sectional_area`: flow area of this segment; `None` means
  it is computed from `diameter`. No effect.
- `volume`: wellbore volume of this segment; `None`
  means it is computed from the area and length. No effect.
- `length_x` / `length_y`: extent of the segment in the X and Y directions; `None` if omitted.
- `pipe_wall_area`: cross-sectional area of this segment's pipe wall (thermal runs); `None` if
  omitted.
- `pipe_wall_volumetric_heat_capacity`: volumetric heat capacity of this segment's pipe wall
  (thermal runs); `None` if omitted.
- `pipe_wall_thermal_conductivity`: thermal conductivity of this segment's pipe wall (thermal
  runs); `None` if omitted.
"""

COMPSEGS = HeaderedScheduledRecordKeyword(
    "COMPSEGS",
    header_fields=[
        Field("well", str),
    ],
    detail_fields=[
        Field("i", int),
        Field("j", int),
        Field("k", int),
        Field("branch", int, required=False, default=1),
        Field("start_length", np.float64, required=False, default=None),
        Field("end_length", np.float64, required=False, default=None),
        Field("penetration_direction", str, required=False),
        Field("end_cell_index", int, required=False),
        Field("connection_center_depth", np.float64, required=False),
        Field("thermal_contact_length", np.float64, required=False),
        Field("segment_number", int, required=False),
    ],
)
"""
`COMPSEGS 'WELL' / I J K [branch] [start_length] [end_length] ... / ... /`
- maps a well's existing `COMPDAT` connections onto its `WELSEGS`
segment tree, one record per connection.

`bores.wells.deck.load_well_segments` needs a record for every connection of a
multi-segment well.

Header field:

- `well`: well name; the only thing on this record.

Detail fields:

- `i` / `j` / `k`: the `COMPDAT` connection this record refines
  - must already exist.
- `branch`: which `WELSEGS` branch this connection maps
  onto; `1` is the main bore.
- `start_length` / `end_length`: distance from the wellhead, along the wellbore, where this
  connection starts/ends. `None` (`1*`) means it would be derived
  from the connection's own grid-block geometry; `load_well_segments`
  requires both explicitly instead of attempting that derivation.
- `penetration_direction`: direction in which the well penetrates the connection's cell (`X`,
  `Y` or `Z`); needed when `start_length` and `end_length` are defaulted; `None` if omitted.
- `end_cell_index`: index, along `penetration_direction`, of the last cell a connection spanning
  several cells penetrates; `None` if omitted. Not supported by `load_well_segments`.
- `connection_center_depth`: depth of the centre of the connection; `None` or zero means it is
  interpolated between the nodes of the segments next to it.
- `thermal_contact_length`: length of the connection over which it exchanges heat with its
  segment (thermal runs); `None` if omitted.
- `segment_number`: segment the connection is attached to, which its depth is worked out from;
  `None` or zero means the one on its branch whose node is nearest to its centre.
"""

WCONPROD = ScheduledRecordKeyword[str | float](
    "WCONPROD",
    expands_well_patterns=True,
    defaults_from={"bhp": ("FBHPDEF", 0)},
    fields=[
        Field("well", str),
        Field(
            "status",
            uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "SHUT", "STOP", "AUTO"},
        ),
        Field(
            "control_mode",
            uppercase,
            required=False,
            default=None,
            options={
                "ORAT",
                "BHP",
                "RESV",
                "WRAT",
                "LRAT",
                "GRAT",
                "THP",
                "GRUP",
            },
        ),
        Field("oil_rate", np.float64, required=False, default=0.0),
        Field("water_rate", np.float64, required=False, default=0.0),
        Field("gas_rate", np.float64, required=False, default=0.0),
        Field("liquid_rate", np.float64, required=False, default=0.0),
        Field("reservoir_volume_rate", np.float64, required=False, default=0.0),
        Field("bhp", np.float64, required=False, default=None),
        Field("thp", np.float64, required=False, default=None),
        Field("vfp_table", int, required=False, default=0),
        Field("alq", np.float64, required=False, default=0.0),
    ],
)
"""
`WCONPROD 'WELL' [status] [control_mode] [orat] ... / ... /`
- producer rate/pressure targets and the active control mode.

Fields:

- `well`: well name.
- `status`: `OPEN`, `SHUT`, `STOP`, or `AUTO`.
- `control_mode`: the constraint that actively controls the well
  by (e.g. `ORAT`, `WRAT`, `GRAT`, `LRAT`, `RESV`, `BHP`, `THP`,
  `GRUP`); `None` is only valid if the well is shut/stopped.
- `oil_rate` / `water_rate` / `gas_rate` / `liquid_rate`: oil/water/gas/liquid rate
  upper-limit targets.
- `reservoir_volume_rate`: reservoir-volume rate upper-limit target.
- `bhp` / `thp`: bottom-hole / tubing-head pressure limits;
  `None` means no limit.
- `vfp_table`: VFP (vertical flow performance) table number for
  THP-to-BHP conversion (`0` = none assigned).
- `alq`: artificial lift quantity the well currently operates at, used with the
  VFP table's own ALQ axis (`0` = no artificial lift). The `VFPPROD` table only defines
  how BHP varies with ALQ; this item is the value the well actually runs at.
"""

WCONINJE = ScheduledRecordKeyword[str | float](
    "WCONINJE",
    expands_well_patterns=True,
    defaults_from={"bhp": ("FBHPDEF", 1)},
    fields=[
        Field("well", str),
        Field(
            "injector_type",
            uppercase,
            options={"OIL", "WATER", "GAS", "MULTI"},
        ),
        Field(
            "status",
            uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "SHUT", "STOP", "AUTO"},
        ),
        Field(
            "control_mode",
            uppercase,
            required=False,
            default=None,
            options={
                "BHP",
                "RESV",
                "RATE",
                "THP",
                "GRUP",
            },
        ),
        Field("rate", np.float64, required=False, default=0.0),
        Field("reservoir_volume_rate", np.float64, required=False, default=0.0),
        Field("bhp", np.float64, required=False, default=None),
        Field("thp", np.float64, required=False, default=None),
        Field("vfp_table", int, required=False, default=0),
        Field("vaporized_oil_concentration", np.float64, required=False, default=None),
        Field("gas_steam_ratio", np.float64, required=False, default=0.0),
        Field("surface_oil_fraction", np.float64, required=False, default=0.0),
        Field("surface_water_fraction", np.float64, required=False, default=0.0),
        Field("surface_gas_fraction", np.float64, required=False, default=0.0),
        Field("oil_steam_ratio", np.float64, required=False, default=0.0),
    ],
)
"""
`WCONINJE 'WELL' TYPE [status] [control_mode] [rate] ... / ... /`
- injector rate/pressure targets, active control mode, and injected
fluid type.

Fields:

- `well`: well name.
- `injector_type`: injected fluid: `WATER`, `GAS`, `OIL`, or `MULTI`.
- `status`: `OPEN`, `SHUT`, `STOP`, or `AUTO`.
- `control_mode`: the constraint that actively controls the well
  by (`RATE`, `RESV`, `BHP`, `THP`, or `GRUP`).
- `rate`: surface injection rate upper-limit target.
- `reservoir_volume_rate`: reservoir-volume injection rate upper-limit target.
- `bhp` / `thp`: bottom-hole / tubing-head pressure limits;
  `None` means no limit.
- `vfp_table`: VFP table number for THP-to-BHP conversion
  (`0` = none assigned).
- `vaporized_oil_concentration`: vaporized oil concentration (`Rv`) of the injected
  gas; `None` means the default applies.
- `gas_steam_ratio`: gas/steam ratio of the injected stream (thermal runs). `0.0` if omitted.
- `surface_oil_fraction`: fraction of oil, by surface volume, in the injected stream. `0.0` if
  omitted.
- `surface_water_fraction`: fraction of water, by surface volume, in the injected stream. `0.0`
  if omitted.
- `surface_gas_fraction`: fraction of gas, by surface volume, in the injected stream. `0.0` if
  omitted.
- `oil_steam_ratio`: oil/steam ratio of the injected stream (thermal runs). `0.0` if omitted.
"""

WELOPEN = ScheduledRecordKeyword[str | int](
    "WELOPEN",
    expands_well_patterns=True,
    keeps_position=True,
    fields=[
        Field("well", str),
        Field(
            "status",
            uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "SHUT", "STOP", "AUTO", "POPN"},
        ),
        Field("i", int, required=False, default=None),
        Field("j", int, required=False, default=None),
        Field("k", int, required=False, default=None),
        Field("c1", int, required=False, default=None),
        Field("c2", int, required=False, default=None),
    ],
)
"""
`WELOPEN 'WELL' STATUS [I J K C1 C2] ... / ... /`
- open, shut, or stop a well, or one of its connections.

Fields:

- `well`: well name.
- `status`: `OPEN`, `SHUT`, `STOP`, `AUTO`, or `POPN` (open, and put the well's
  completions back on their own status).
- `i` / `j` / `k`: optional connection location to restrict the action to
  the connection(s) at that cell; `0` means "any", and a defaulted item is `None`.
- `c1` / `c2`: optional first and last completion number to restrict the
  action to; `0` means "any", and a defaulted item is `None`.

When all of `i`, `j`, `k`, `c1` and `c2` are defaulted, the action applies to the
well as a whole. When any is written, even as `0`, it applies to the connections
that match, so `'P' 'SHUT' 0 0 0` shuts every connection of the well, which
opening the well alone does not undo.
"""

WELTARG = ScheduledRecordKeyword[str | float](
    "WELTARG",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field(
            "control_mode",
            uppercase,
            options={
                "ORAT",
                "BHP",
                "RESV",
                "WRAT",
                "LRAT",
                "GRAT",
                "CRAT",
                "THP",
                "VFP",
                "LIFT",
                "GUID",
                "GRUP",
            },
        ),
        Field("value", np.float64),
    ],
)
"""
`WELTARG 'WELL' CONTROL_MODE VALUE / ... /`
- modify a single existing control target on a well without re-stating
its full `WCONPROD` / `WCONINJE` record.

Fields:

- `well`: well name.
- `control_mode`: target being modified: `ORAT`, `WRAT`, `GRAT`, `LRAT`, `CRAT`,
  `RESV`, `BHP`, `THP`, `VFP`, `LIFT`, `GUID`, or `GRUP`.
- `value`: new value for that target.
"""

DRSDT = ScheduledRecordKeyword[str | float](
    "DRSDT",
    fields=[
        Field("max_rate", float),
        Field("option", uppercase, required=False, default="ALL", options={"ALL", "FREE"}),
    ],
)
"""
`DRSDT max_rate [option] /` - limit how fast the dissolved gas-oil ratio of oil may
rise.

Fields:

- `max_rate`: maximum rate of increase of the dissolved gas-oil ratio, in gas volume
  per oil volume per unit time. Setting it to `0` stops the dissolved gas-oil ratio
  from rising, so free gas cannot dissolve into undersaturated oil and the bubble
  point pressure stays constant.
- `option`: `ALL` applies the limit to every cell, `FREE` applies it only to cells
  that contain free gas. Defaults to `ALL`.

Each occurrence takes effect from its `schedule_time` onwards.
"""

DRVDT = ScheduledRecordKeyword[float](
    "DRVDT",
    fields=[Field("max_rate", float)],
)
"""
`DRVDT max_rate /` - limit how fast the vaporized oil-gas ratio of gas may rise.

Fields:

- `max_rate`: maximum rate of increase of the vaporized oil-gas ratio, in oil volume
  per gas volume per unit time. Setting it to `0` stops oil from vaporizing into
  undersaturated gas.

Each occurrence takes effect from its `schedule_time` onwards.
"""

FBHPDEF = ScheduledRecordKeyword[float](
    "FBHPDEF",
    fields=[
        Field("producer_bhp", np.float64, required=False, default=None),
        Field("injector_bhp", np.float64, required=False, default=None),
    ],
)
"""
`FBHPDEF PRODUCER_BHP INJECTOR_BHP /`
- the bottom hole pressure limits a well gets when its record leaves them out.

Fields:

- `producer_bhp`: the lowest bottom hole pressure of a producer whose `WCONPROD` gives none.
- `injector_bhp`: the highest bottom hole pressure of an injector whose `WCONINJE` gives none.

A `WCONPROD` or `WCONINJE` after the keyword takes the value in place of its own omitted item,
until the keyword is given again. An item left out here leaves the wells with no such limit.
"""

CSKIN = ScheduledRecordKeyword[str | float](
    "CSKIN",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("i", int, required=False, default=0),
        Field("j", int, required=False, default=0),
        Field("k1", int, required=False, default=0),
        Field("k2", int, required=False, default=0),
        Field("skin", np.float64),
    ],
)
"""
`CSKIN 'WELL' I J K1 K2 SKIN / ... /`
- give the connections of a well a skin factor.

Fields:

- `well`: well name, or a pattern or well list.
- `i` / `j`: the column of the connections to give the skin to; `0`, the default, is any.
- `k1` / `k2`: the first and last layer; `0`, the default, is any.
- `skin`: the skin the connections take in place of their own. Their connection factors change as
  the skin does in the Peaceman equation.
"""

CECON = ScheduledRecordKeyword[str | float](
    "CECON",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("i", int, required=False, default=0),
        Field("j", int, required=False, default=0),
        Field("k1", int, required=False, default=0),
        Field("k2", int, required=False, default=0),
        Field("max_water_cut", np.float64, required=False, default=None),
        Field("max_gor", np.float64, required=False, default=None),
        Field("max_wgr", np.float64, required=False, default=None),
        Field(
            "workover_action",
            uppercase,
            required=False,
            default="NONE",
            options={"NONE", "CON", "+CON", "WELL"},
        ),
    ],
)
"""
`CECON 'WELL' I J K1 K2 [max_water_cut] [max_gor] [max_wgr] [workover_action] / ... /`
- economic limits of the connections of a well.

Fields:

- `well`: well name, or a pattern or well list.
- `i` / `j`: the column of the connections the limits apply to; `0`, the default, is any.
- `k1` / `k2`: the first and last layer; `0`, the default, is any.
- `max_water_cut`: the highest water cut a connection may have; `None` is no limit.
- `max_gor`: the highest gas-oil ratio a connection may have; `None` is no limit.
- `max_wgr`: the highest water-gas ratio a connection may have; `None` is no limit.
- `workover_action`: what is done to a connection that breaks a limit: `NONE` (nothing), `CON`
  (close it), `+CON` (close it and every connection of the well below it) or `WELL` (shut the
  well).

A record states all the limits of the connections it names again, so the limits of an earlier
record on them that it leaves out are withdrawn.
"""

WECONINJ = ScheduledRecordKeyword[str | float](
    "WECONINJ",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("min_rate", np.float64, required=False, default=None),
        Field(
            "limited_quantity",
            uppercase,
            required=False,
            default="RATE",
            options={"RATE", "POTN"},
        ),
    ],
)
"""
`WECONINJ 'WELL' [min_rate] [limited_quantity] / ... /`
- the economic limit of an injector.

Fields:

- `well`: well name, or a pattern or well list.
- `min_rate`: the lowest surface rate the well may inject at; the well is shut in once its rate
  falls below it. `None` is no limit.
- `limited_quantity`: what the limit is applied to: the well's `RATE`, or its potential (`POTN`,
  which is not applied).

A record states the limit of the wells it names again, so one with no rate withdraws it.
"""

WELDRAW = ScheduledRecordKeyword[str | float](
    "WELDRAW",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("max_drawdown", np.float64),
        Field(
            "phase",
            uppercase,
            required=False,
            default=None,
            options={"OIL", "WATER", "GAS", "LIQ"},
        ),
        Field("use_limit", type=yes_no, required=False, default=False),
        Field("grid_blocks", uppercase, required=False, default="AVG", options={"AVG", "MAX"}),
    ],
)
"""
`WELDRAW 'WELL' MAX_DRAWDOWN [PHASE] [USE_LIMIT] [GRID_BLOCKS] / ... /`
- the largest drawdown a producer is held to.

Fields:

- `well`: well name, or a pattern or well list.
- `max_drawdown`: the drawdown, the difference between the pressure of the cells its connections
  are in, weighed by connection factor and mobility, and its bottom hole pressure.
- `phase`: the phase whose mobility weighs the connections: `GAS`, or `OIL`, `WATER` or `LIQ` for
  the liquid. The preferred phase of the well if omitted.
- `use_limit`: whether the limit also bounds the well's potential, which is not computed, so it
  changes nothing.
- `grid_blocks`: how the pressures of the connections' cells are taken together: `AVG` weighs them
  (`MAX` is not applied).

A record replaces the limit of the wells it names.
"""

WINJMULT = ScheduledRecordKeyword[str | float](
    "WINJMULT",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("fracture_pressure", np.float64),
        Field("multiplier_gradient", np.float64),
        Field(
            "mode",
            uppercase,
            required=False,
            default="WREV",
            options={"WREV", "CREV", "CIRR"},
        ),
        Field("i", int, required=False, default=0),
        Field("j", int, required=False, default=0),
        Field("k", int, required=False, default=0),
    ],
)
"""
`WINJMULT 'WELL' FRACTURE_PRESSURE MULTIPLIER_GRADIENT [MODE] I J K / ... /`
- the connection factors of an injector grow with its pressure above the pressure that fractures
the rock.

Fields:

- `well`: well name, or a pattern or well list.
- `fracture_pressure`: the pressure above which the connection factors grow.
- `multiplier_gradient`: how much the multiplier grows for a unit of pressure above the fracture
  pressure; the multiplier is `1 + gradient * (pressure - fracture_pressure)`.
- `mode`: `WREV`, one multiplier for the whole well, which follows its pressure up and down;
  `CREV`, one for each connection, which follows its own pressure up and down; or `CIRR`, one for
  each connection, which keeps the largest value its pressure has given it.
- `i` / `j` / `k`: the connections the record applies to; `0`, the default, is any.
"""

WDFACCOR = ScheduledRecordKeyword[str | float](
    "WDFACCOR",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("a", np.float64),
        Field("b", np.float64),
        Field("c", np.float64, required=False, default=0.0),
    ],
)
"""
`WDFACCOR 'WELL' A B C / ... /`
- the non-Darcy flow coefficient of the connections of a gas well, from a correlation.

Fields:

- `well`: well name, or a pattern or well list.
- `a` / `b` / `c`: the constants of the inertial resistance, `beta = A * K ** B * porosity ** C`
  for the permeability `K` in square metres. Each connection takes the skin
  `beta * K * density * rate / (2 * pi * thickness * wellbore_radius * viscosity)`, with the
  density and viscosity of the gas in its cell and its reservoir gas rate.
"""

SOURCE = ScheduledRecordKeyword[str | float](
    "SOURCE",
    fields=[
        Field("i", int),
        Field("j", int),
        Field("k", int),
        Field("component", uppercase),
        Field("rate", np.float64),
        Field("enthalpy", np.float64, required=False, default=None),
        Field("temperature", np.float64, required=False, default=None),
    ],
)
"""
`SOURCE I J K COMPONENT RATE [ENTHALPY] [TEMPERATURE] / ... /`
- a source or a sink of a component in a cell.

Fields:

- `i` / `j` / `k`: the cell.
- `component`: `OIL`, `WATER` or `GAS`.
- `rate`: the mass rate of the component in surface conditions, in pounds a day in FIELD units and
  kilograms a day in METRIC; positive puts it into the cell and negative takes it out. It stays
  until the keyword states the cell and component again.
- `enthalpy` / `temperature`: the heat of what is put in, which the isothermal model does not use.
"""

WTMULT = ScheduledRecordKeyword[str | float](
    "WTMULT",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field(
            "quantity",
            uppercase,
            options={"ORAT", "WRAT", "GRAT", "LRAT", "RESV", "BHP", "THP", "LIFT"},
        ),
        Field("factor", np.float64),
    ],
)
"""
`WTMULT 'WELL' QUANTITY FACTOR / ... /`
- multiply the value a well holds for a control quantity.

Fields:

- `well`: well name, or a pattern or well list.
- `quantity`: `ORAT`, `WRAT`, `GRAT`, `LRAT`, `RESV`, `BHP` or `THP`. The well's target when it is
  controlled by that quantity, and its limit on it otherwise. `LIFT` is read and not applied.
- `factor`: what the value is multiplied by, which must be positive.
"""

WPIMULT = ScheduledRecordKeyword[str | float](
    "WPIMULT",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("multiplier", np.float64, required=False, default=1.0),
        Field("i", int, required=False, default=0),
        Field("j", int, required=False, default=0),
        Field("k", int, required=False, default=0),
        Field("c1", int, required=False, default=0),
        Field("c2", int, required=False, default=0),
    ],
)
"""
`WPIMULT 'WELL' MULTIPLIER [I J K C1 C2] / ... /`
- multiply a well's (or a single connection's) productivity index.

Fields:

- `well`: well name.
- `multiplier`: PI multiplier applied on top of the existing value.
- `i` / `j` / `k`: optional connection location to restrict the multiplier to
  the connection(s) at that cell; each defaults to `0`, meaning "any".
- `c1` / `c2`: optional first and last completion number to restrict the
  multiplier to; each defaults to `0`, meaning "any".

When all of `i`, `j`, `k`, `c1` and `c2` are absent (or `0`), the multiplier
applies to every connection on the well.
"""

GRUPTREE = ScheduledRecordKeyword[str](
    "GRUPTREE",
    fields=[
        Field("child", str),
        Field("parent", str, required=False, default="FIELD"),
    ],
)
"""
`GRUPTREE 'CHILD' 'PARENT' / ... /`
- declare one parent/child link in the well-group hierarchy.

Each record adds one group (or well group membership) under a parent
group; the implicit root group is always named `'FIELD'`. Multiple
`GRUPTREE` blocks are concatenated in file order.

Fields:

- `child`: group (or sub-tree) name being attached.
- `parent`: parent group name (`'FIELD'` for top-level groups).
"""

GCONPROD = ScheduledRecordKeyword[str | float](
    "GCONPROD",
    fields=[
        Field("group", str),
        Field(
            "control_mode",
            uppercase,
            options={
                "ORAT",
                "RESV",
                "WRAT",
                "LRAT",
                "GRAT",
                "PRBL",
                "FLD",
                "NONE",
            },
        ),
        Field("oil_rate", np.float64, required=False, default=0.0),
        Field("water_rate", np.float64, required=False, default=0.0),
        Field("gas_rate", np.float64, required=False, default=0.0),
        Field("liquid_rate", np.float64, required=False, default=0.0),
        Field(
            "exceed_action",
            uppercase,
            required=False,
            default="NONE",
            options={"NONE", "CON", "+CON", "WELL", "PLUG", "RATE"},
        ),
        Field("apply_to_subordinates", yes_no, required=False, default=True),
        Field("guide_rate", np.float64, required=False),
        Field("guide_rate_definition", str, required=False),
        Field("water_exceed_action", uppercase, required=False, default="NONE"),
        Field("gas_exceed_action", uppercase, required=False, default="NONE"),
        Field("liquid_exceed_action", uppercase, required=False, default="NONE"),
        Field("reservoir_fluid_target", np.float64, required=False),
        Field("reservoir_volume_balance_fraction", np.float64, required=False),
        Field("wet_gas_target", np.float64, required=False),
        Field("calorific_target", np.float64, required=False),
        Field("surface_gas_fraction", np.float64, required=False),
        Field("surface_water_fraction", np.float64, required=False),
        Field("linear_combined_target", np.float64, required=False),
        Field("linear_combined_exceed_action", str, required=False),
    ],
)
"""
`GCONPROD 'GROUP' CONTROL_MODE [orat] [wrat] [grat] [lrat] [exceed_action] [apply_to_subordinates] / ... /`
- group-level production targets / guide-rate control.

Fields:

- `group`: group name.
- `control_mode`: constraint the group is controlled by (`ORAT`,
  `WRAT`, `GRAT`, `LRAT`, `RESV`, `PRBL`, `FLD`, or `NONE`).
- `oil_rate` / `water_rate` / `gas_rate` / `liquid_rate`: oil/water/gas/liquid rate
  upper-limit targets for the group.
- `exceed_action`: action when the group exceeds its target (`NONE`, `CON`,
  `+CON`, `WELL`, `PLUG`, or `RATE`).
- `apply_to_subordinates`: whether the targets also apply to the groups below
  this one (`YES` or `NO`, returned as a `bool`). `True` if omitted.
- `guide_rate`: guide rate used to share the parent group's production target among its
  subordinates; `None` if omitted.
- `guide_rate_definition`: quantity the guide rate refers to (for example `OIL`, `WAT`, `GAS`,
  `LIQ` or `RES`); `None` if omitted.
- `water_exceed_action`: action when the group exceeds its water rate target, as for
  `exceed_action`. `NONE` if omitted.
- `gas_exceed_action`: action when the group exceeds its gas rate target, as for
  `exceed_action`. `NONE` if omitted.
- `liquid_exceed_action`: action when the group exceeds its liquid rate target, as for
  `exceed_action`. `NONE` if omitted.
- `reservoir_fluid_target`: reservoir fluid volume rate upper-limit target for the group; `None`
  if omitted.
- `reservoir_volume_balance_fraction`: fraction used to balance reservoir volume produced
  against injected under `PRBL` control; `None` if omitted.
- `wet_gas_target`: wet gas rate upper-limit target for the group; `None` if omitted.
- `calorific_target`: calorific (energy) rate upper-limit target for the group; `None` if
  omitted.
- `surface_gas_fraction`: target fraction of gas, by surface volume, in the group's production;
  `None` if omitted.
- `surface_water_fraction`: target fraction of water, by surface volume, in the group's
  production; `None` if omitted.
- `linear_combined_target`: upper-limit target of the group's linearly combined rate (`LINCOM`);
  `None` if omitted.
- `linear_combined_exceed_action`: action when the linearly combined target is exceeded, as for
  `exceed_action`; `None` if omitted.
"""

GCONINJE = ScheduledRecordKeyword[str | float](
    "GCONINJE",
    fields=[
        Field("group", str),
        Field(
            "injector_type",
            uppercase,
            options={"OIL", "WATER", "GAS"},
        ),
        Field(
            "control_mode",
            uppercase,
            options={
                "RATE",
                "RESV",
                "VREP",
                "REIN",
                "FLD",
                "NONE",
            },
        ),
        Field("rate", np.float64, required=False, default=0.0),
        Field("reservoir_volume_rate", np.float64, required=False, default=0.0),
        Field("reinjection_fraction", np.float64, required=False, default=None),
        Field("voidage_replacement_fraction", np.float64, required=False, default=None),
        Field("respond_to_parent", yes_no, required=False, default=True),
        Field("guide_rate", np.float64, required=False, default=0.0),
        Field("guide_rate_definition", str, required=False),
        Field("reinjection_group", str, required=False),
        Field("voidage_replacement_group", str, required=False),
        Field("wet_gas_target", np.float64, required=False),
    ],
)
"""
`GCONINJE 'GROUP' TYPE CONTROL_MODE [rate] [resv] / ... /`
- group-level injection targets.

Fields:

- `group`: group name.
- `injector_type`: injected fluid: `WATER`, `GAS`, or `OIL`.
- `control_mode`: constraint the group is controlled by (`RATE`,
  `RESV`, `VREP`, `REIN`, or `FLD`).
- `rate`: surface injection rate upper-limit target for the
  group.
- `reservoir_volume_rate`: reservoir-volume injection rate upper-limit target
  for the group.
- `reinjection_fraction`: fraction of the produced fluid reinjected, used by `REIN`
  control; `None` if omitted.
- `voidage_replacement_fraction`: fraction of the produced reservoir voidage replaced,
  used by `VREP` control; `None` if omitted.
- `respond_to_parent`: whether the group takes part in its parent group's guide-rate
  distribution (`YES` or `NO`, returned as a `bool`). `True` if omitted.
- `guide_rate`: guide rate used to share the parent group's injection target among its
  subordinates. `0.0` if omitted.
- `guide_rate_definition`: quantity the guide rate refers to (for example `RATE` or `RESV`);
  `None` if omitted.
- `reinjection_group`: name of the group whose produced fluid is reinjected, used by `REIN`
  control; `None` if omitted.
- `voidage_replacement_group`: name of the group whose voidage is replaced, used by `VREP`
  control; `None` if omitted.
- `wet_gas_target`: wet gas injection rate upper-limit target for the group; `None` if omitted.
"""

WECON = ScheduledRecordKeyword[str | float | bool](
    "WECON",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("min_oil_rate", np.float64, required=False, default=0.0),
        Field("min_gas_rate", np.float64, required=False, default=0.0),
        Field("max_water_cut", np.float64, required=False, default=None),
        Field("max_gor", np.float64, required=False, default=None),
        Field("max_wgr", np.float64, required=False, default=None),
        Field(
            "workover_action",
            uppercase,
            required=False,
            default="NONE",
            options={"NONE", "CON", "+CON", "WELL", "PLUG"},
        ),
        Field(
            "end_run",
            type=yes_no,
            required=False,
            default=False,
        ),
        Field("follow_on_well", str, required=False),
        Field("limited_quantity", uppercase, required=False, default="RATE"),
        Field("second_max_water_cut", np.float64, required=False, default=0.0),
        Field("second_water_cut_workover_action", str, required=False),
        Field("max_gas_liquid_ratio", np.float64, required=False, default=0.0),
        Field("min_liquid_production_rate", np.float64, required=False),
        Field("max_temperature", np.float64, required=False),
        Field("min_reservoir_fluid_rate", np.float64, required=False),
    ],
)
"""
`WECON 'WELL' [min_oil_rate] [min_gas_rate] [max_water_cut] [max_gor] [max_wgr] [workover_action] [end_run] / ... /`
- economic limits that automatically shut in or work over a well.

Fields:

- `well`: well name.
- `min_oil_rate`: minimum economic oil production rate; the well is
  shut in (per `workover_action`) once production falls below this.
- `min_gas_rate`: minimum economic gas production rate; handled the same way as
  `min_oil_rate`.
- `max_water_cut`: maximum water cut before workover/shut-in;
  `None` means no limit.
- `max_gor`: maximum gas-oil ratio before workover/shut-in;
  `None` means no limit.
- `max_wgr`: maximum water-gas ratio before workover/shut-in;
  `None` means no limit.
- `workover_action`: action taken when a limit is breached (`NONE`,
  `CON`, `+CON`, `WELL`, `PLUG`). `NONE` if omitted.
- `end_run`: whether breaching this limit should end the
  simulation run (`YES` or `NO`).
- `follow_on_well`: well that is opened when this one is closed by a limit; `None` if omitted.
- `limited_quantity`: what the limits are applied to: the well's `RATE` or its potential
  (`POTN`). `RATE` if omitted.
- `second_max_water_cut`: second water cut limit, which triggers its own workover action; `0.0`
  (no limit) if omitted.
- `second_water_cut_workover_action`: action taken when the second water cut limit is breached
  (`NONE`, `CON`, `+CON`, `WELL`, `PLUG`); `None` if omitted.
- `max_gas_liquid_ratio`: maximum gas-liquid ratio before workover/shut-in; `0.0` (no limit) if
  omitted.
- `min_liquid_production_rate`: minimum economic liquid production rate; `None` means no limit.
- `max_temperature`: maximum well temperature before workover/shut-in; `None` means no limit.
- `min_reservoir_fluid_rate`: minimum economic reservoir fluid production rate; `None` means no
  limit.
"""

WTEST = ScheduledRecordKeyword[str | float](
    "WTEST",
    fields=[
        Field("well", str),
        Field("interval", np.float64),
        Field("reason", uppercase, required=False, default=""),
        Field("test_count", int, required=False, default=0),
        Field("start_time", np.float64, required=False, default=0.0),
    ],
)
"""
`WTEST 'WELL' INTERVAL [reason] [test_count] [start_time] / ... /`
- schedule automatic periodic re-opening ("testing") of a well that was
shut in for an economic or operational reason.

Fields:

- `well`: well name.
- `interval`: time between re-open attempts, in the deck's declared
  time unit.
- `reason`: which shut-in reasons this test schedule applies to, as a string of
  one-letter codes: `P` (physical limit, such as a minimum THP), `E` (economic
  limit, `WECON`), `G` (group economic limit, `GECON`), `D` (THP design limit)
  and `C` (connection closed by an economic limit). An empty string, the default,
  stops testing the well.
- `test_count`: how many times the well is tested. `0`, the default, means
  there is no limit.
- `start_time`: start-up time used by the test, in the deck's declared time
  unit. `0.0` if omitted.
"""

WGRUPCON = ScheduledRecordKeyword[str | float](
    "WGRUPCON",
    fields=[
        Field(name="well", type=str),
        Field(
            name="available_for_group_control",
            type=yes_no,
            required=False,
            default=True,
        ),
        Field(name="guide_rate", type=np.float64, required=False, default=None),
        Field(
            name="guide_rate_phase",
            type=uppercase,
            required=False,
            default=None,
            options={
                "OIL",
                "WAT",
                "GAS",
                "LIQ",
                "RES",
                "COMB",
                "WGA",
                "CVAL",
                "RAT",
                "FORM",
                "UNDEFINED",
            },
        ),
        Field(name="scaling_factor", type=np.float64, required=False, default=1.0),
    ],
)
"""
`WGRUPCON 'WELL' [available_for_group_control] [guide_rate] [guide_rate_phase] [scaling_factor] / ... /`
- configure whether a well participates in group control and, optionally,
assign an explicit guide rate.

Group-control algorithms use guide rates to distribute production or
injection targets among wells belonging to the same group. A well may be
excluded from group allocation while still remaining under its own local
controls.

Fields:

- `well`: well name.
- `available_for_group_control`: whether the well may participate in
  automatic group control (`YES`/`NO`, returned as a `bool`); `True` if omitted.
- `guide_rate`: explicit guide rate used when allocating
  group targets; `None` means the guide rate is computed or inherited.
- `guide_rate_phase`: phase used for the guide rate (`OIL`,
  `WAT`, `GAS`, `LIQ`, `RES`, `COMB`, `WGA`, `CVAL`, `RAT`, `FORM`, or `UNDEFINED`).
- `scaling_factor`: multiplier applied to the guide rate. `1.0` if omitted.
"""

GECON = ScheduledRecordKeyword[str | float | bool](
    "GECON",
    fields=[
        Field(name="group", type=str),
        Field(name="min_oil_rate", type=np.float64, required=False, default=None),
        Field(name="min_gas_rate", type=np.float64, required=False, default=None),
        Field(name="max_water_cut", type=np.float64, required=False, default=None),
        Field(name="max_gor", type=np.float64, required=False, default=None),
        Field(name="max_wgr", type=np.float64, required=False, default=None),
        Field(
            name="workover_procedure",
            type=uppercase,
            required=False,
            default="NONE",
            options={"NONE", "CON", "+CON", "WELL", "PLUG", "RATE"},
        ),
        Field(
            name="end_run",
            type=yes_no,
            required=False,
            default=False,
        ),
        Field("max_open_wells", int, required=False, default=0),
    ],
)
"""
`GECON 'GROUP' [min_oil_rate] [min_gas_rate] [max_water_cut] [max_gor] [max_wgr] [workover_procedure] [end_run] / ... /`
- define economic operating limits for an entire production group.

When one of the specified limits is exceeded, the selected
workover action is performed on wells within the group. These limits are analogous to
`WECON`, but apply collectively to all wells in the group.

Fields:

- `group`: group name.
- `min_oil_rate`: minimum economic oil production rate.
- `min_gas_rate`: minimum economic gas production rate.
- `max_water_cut`: maximum allowable water cut.
- `max_gor`: maximum allowable gas-oil ratio.
- `max_wgr`: maximum allowable water-gas ratio.
- `workover_procedure`: action taken when a limit is exceeded
  (`NONE`, `CON`, `+CON`, `WELL`, `PLUG`, or `RATE`).
- `end_run`: whether exceeding the limit terminates the
  simulation (`YES` or `NO`).
- `max_open_wells`: limit on the number of open wells in the group; `0` (no limit) if omitted.
"""

WELPI = ScheduledRecordKeyword[str | float](
    "WELPI",
    expands_well_patterns=True,
    fields=[
        Field(name="well", type=str),
        Field(name="productivity_index", type=np.float64),
    ],
)
"""
`WELPI 'WELL' TARGET_PI / ... /`
- scale a well's connection factors so that its productivity index becomes the given value.

The index is of the well's preferred phase (the phase it injects, for an injector), in surface
volume per time per pressure, and is measured from the state at the keyword's date. It is applied
as a `WPIMULT` of the one factor that gives the target.

Fields:

- `well`: well name.
- `productivity_index`: explicit productivity index assigned to the well.
"""

WPAVE = RecordKeyword[str | float | bool](
    "WPAVE",
    fields=[
        Field(name="f1", type=np.float64, required=False, default=0.5),
        Field(name="f2", type=np.float64, required=False, default=1.0),
        Field(
            name="depth_correction",
            type=uppercase,
            required=False,
            default="WELL",
            options={"WELL", "RES", "NONE"},
        ),
        Field(
            name="connections",
            type=uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "ALL"},
        ),
    ],
)
"""
`WPAVE [f1] [f2] [depth_correction] [connections] /`
- configure how the average pressure around a well is calculated.

The average well pressure is used by several well-control algorithms and
reporting functions. This keyword sets the weighting between connection-factor and
pore-volume averaging, and which connections contribute.

Fields:

- `f1`: weighting factor between connection-factor weighting and
  pore-volume weighting. `0.5` if omitted.
- `f2`: weighting factor applied to the connection-factor average
  of the cells around each connection. `1.0` if omitted.
- `depth_correction`: the depth the average pressure is corrected to: the well
  reference depth (`WELL`), the reservoir depth (`RES`), or no correction (`NONE`).
  `WELL` if omitted. This is the third item, ahead of `connections`.
- `connections`: which connections contribute to the average, `OPEN` for open
  connections only or `ALL` for every connection. `OPEN` if omitted.
"""

WCONHIST = ScheduledRecordKeyword[str | float](
    "WCONHIST",
    expands_well_patterns=True,
    fields=[
        Field(name="well", type=str),
        Field(
            name="status",
            type=uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "SHUT", "STOP", "AUTO"},
        ),
        Field(
            name="control_mode",
            type=uppercase,
            options={"ORAT", "WRAT", "GRAT", "LRAT", "RESV", "BHP"},
        ),
        Field(name="oil_rate", type=np.float64, required=False, default=0.0),
        Field(name="water_rate", type=np.float64, required=False, default=0.0),
        Field(name="gas_rate", type=np.float64, required=False, default=0.0),
        Field(name="vfp_table", type=int, required=False, default=None),
        Field(name="alq", type=np.float64, required=False, default=None),
        Field(name="thp", type=np.float64, required=False, default=None),
        Field(name="bhp", type=np.float64, required=False, default=None),
        Field("wet_gas_rate", np.float64, required=False),
        Field("natural_gas_liquid_rate", np.float64, required=False),
    ],
)
"""
`WCONHIST 'WELL' [status] CONTROL_MODE [orat] [wrat] [grat] [vfp_table] [alq] [thp] [bhp] / ... /`
- specify historical production data for history matching.

Unlike `WCONPROD`, which defines simulation targets, `WCONHIST` supplies
observed production rates and operating conditions that the simulator
attempts to reproduce during history matching.

Fields:

- `well`: well name.
- `status`: well status (`OPEN`, `SHUT`, `STOP`, or `AUTO`).
- `control_mode`: historical control mode (`ORAT`, `WRAT`, `GRAT`, `LRAT`,
  `RESV`, or `BHP`). Required; it cannot be defaulted.
- `oil_rate`: observed oil production rate.
- `water_rate`: observed water production rate.
- `gas_rate`: observed gas production rate.
- `vfp_table`: VFP table used for THP/BHP calculations.
- `alq`: artificial lift quantity.
- `thp`: observed tubing-head pressure.
- `bhp`: observed bottom-hole pressure.
- `wet_gas_rate`: observed wet gas production rate.
- `natural_gas_liquid_rate`: observed natural gas liquid production rate.
"""

WCONINJH = ScheduledRecordKeyword[str | float](
    "WCONINJH",
    expands_well_patterns=True,
    fields=[
        Field(name="well", type=str),
        Field(
            name="phase",
            type=uppercase,
            options={"OIL", "WAT", "WATER", "GAS"},
        ),
        Field(
            name="status",
            type=uppercase,
            required=False,
            default="OPEN",
            options={"OPEN", "SHUT", "STOP"},
        ),
        Field(name="rate", type=np.float64, required=False, default=0.0),
        Field(name="bhp", type=np.float64, required=False, default=None),
        Field(name="thp", type=np.float64, required=False, default=None),
        Field(name="vfp_table", type=int, required=False, default=None),
        Field(name="vaporized_oil_concentration", type=np.float64, required=False, default=0.0),
        Field(name="surface_oil_fraction", type=np.float64, required=False, default=0.0),
        Field(name="surface_water_fraction", type=np.float64, required=False, default=0.0),
        Field(name="surface_gas_fraction", type=np.float64, required=False, default=0.0),
        Field(
            name="control_mode",
            type=uppercase,
            required=False,
            default="RATE",
            options={"RATE", "BHP"},
        ),
    ],
)
"""
`WCONINJH 'WELL' PHASE [status] [rate] [bhp] [thp] [vfp_table] [vaporized_oil_concentration] [surface_oil_fraction] [surface_water_fraction] [surface_gas_fraction] [control_mode] / ... /`
- specify historical injection data for history matching.

Unlike `WCONINJE`, which defines simulator control targets, `WCONINJH`
describes measured injection performance that the simulator should honour
during history matching.

Fields:

- `well`: well name.
- `phase`: injected fluid (`OIL`, `WAT` or `WATER`, or `GAS`).
- `status`: injector status (`OPEN`, `SHUT`, or `STOP`).
- `rate`: observed surface injection rate.
- `bhp`: observed bottom-hole pressure.
- `thp`: observed tubing-head pressure.
- `vfp_table`: VFP table used for THP/BHP calculations.
- `vaporized_oil_concentration`: vaporized oil concentration (`Rv`) of the
  injected gas. `0.0` if omitted.
- `surface_oil_fraction`: oil fraction of the injected stream at surface
  conditions. `0.0` if omitted.
- `surface_water_fraction`: water fraction of the injected stream at surface
  conditions. `0.0` if omitted.
- `surface_gas_fraction`: gas fraction of the injected stream at surface
  conditions. `0.0` if omitted.
- `control_mode`: historical injection control mode (`RATE` or `BHP`).
  `RATE` if omitted.
"""

WDFAC = ScheduledRecordKeyword[str | float](
    "WDFAC",
    fields=[
        Field(name="well", type=str),
        Field(name="d_factor", type=np.float64),
    ],
)
"""
`WDFAC 'WELL' D_FACTOR / ... /`
- assign a non-Darcy flow (D-factor) coefficient to a well.

The D-factor models additional pressure losses caused by high-velocity,
non-Darcy flow near the wellbore. It supplements the mechanical skin factor
and is primarily used for high-rate gas wells.

Fields:

- `well`: well name.
- `d_factor`: non-Darcy flow coefficient assigned to the well.
"""


class WellListKeyword(Keyword[list[dict[str, typing.Any]]]):
    """
    The `WLIST` keyword: `'*LIST' ACTION 'WELL' 'WELL' ... /` edits a named list of wells.

    `parse` returns one dict per record, in deck order, with `"name"`, `"action"`, `"wells"` (a
    tuple, each well name pattern replaced by the wells defined by then that it fits) and
    `"schedule_time"`, or `None` when the keyword is absent. The wells of a list are applied
    wherever a keyword that expands well name patterns names the list.
    """

    def __init__(self) -> None:
        super().__init__("WLIST")

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
        time_unit: typing.Literal["days", "hours", "seconds"] = "days",
    ) -> list[dict[str, typing.Any]] | None:
        times = (
            schedule_times if schedule_times is not None else get_schedule_times(deck, time_unit)
        )
        edits = get_well_list_edits(deck, times, defined_wells=get_defined_wells(deck, times))
        if not edits:
            return None

        start_times = {
            record.start: times.get(record.start, 0.0)
            for record in deck.get_records_for("WLIST") or []
        }
        return [
            {
                "name": edit.name,
                "action": edit.action,
                "wells": edit.wells,
                "schedule_time": start_times[edit.position],  # type: ignore[arg-type]
            }
            for edit in edits
        ]


WLIST = WellListKeyword()
"""
`WLIST '*LIST' ACTION 'WELL' ... / ... /`
- create and edit a named list of wells.

Fields, in order:

- the list's name, which begins with `*`;
- `ACTION`: `NEW` makes the list of the wells given, `ADD` appends wells to it, `DEL` takes wells
  out and `MOV` appends wells while taking them out of every other list;
- the wells, each of which may be a name pattern.

A keyword that names a well (`WCONPROD`, `WELOPEN`, `WPIMULT`, ...) may name a list in its place,
and then applies to the wells the list holds at that place in the deck.
"""

WLIFT = ScheduledRecordKeyword[str | float](
    "WLIFT",
    expands_well_patterns=True,
    fields=[
        Field("well", str),
        Field("trigger_limit", np.float64, required=False, default=0.0),
        Field(
            "trigger_phase",
            uppercase,
            required=False,
            default="OIL",
            options={"OIL", "GAS", "WATER", "LIQ"},
        ),
        Field("new_vfp_table", int, required=False, default=0),
        Field("new_alq", np.float64, required=False, default=0.0),
        Field("new_efficiency_factor", np.float64, required=False, default=0.0),
        Field("water_cut_limit", np.float64, required=False, default=0.0),
        Field("new_thp_limit", np.float64, required=False, default=0.0),
        Field("gas_oil_ratio_limit", np.float64, required=False, default=0.0),
        Field("alq_shift", np.float64, required=False, default=1.0e20),
        Field("thp_shift", np.float64, required=False, default=1.0e20),
    ],
)
"""
`WLIFT 'WELL' [trigger_limit] [trigger_phase] [new_vfp_table] [new_alq] [new_efficiency_factor]
[water_cut_limit] [new_thp_limit] [gas_oil_ratio_limit] [alq_shift] [thp_shift] / ... /`
- re-tubing, THP and lift-switching workover: replace a well's VFP table and artificial lift
quantity once a trigger is met.

Item order and defaults follow the `WLIFT` keyword.

Fields:

- `well`: well name or template.
- `trigger_limit`: rate of `trigger_phase` below which the workover is triggered
  (`0` = no rate trigger).
- `trigger_phase`: phase whose rate is tested against `trigger_limit`.
- `new_vfp_table`: VFP table number to switch to (`0` = keep the current table).
- `new_alq`: ALQ to apply (`0` = unchanged).
- `new_efficiency_factor`: well efficiency factor after the workover (`0` = unchanged).
- `water_cut_limit`: water cut above which the workover is triggered (`0` = none).
- `new_thp_limit`: THP limit applied after the workover (`0` = unchanged).
- `gas_oil_ratio_limit`: gas-oil ratio above which the workover is triggered (`0` = none).
- `alq_shift`: ALQ change applied if the well still violates after the workover.
- `thp_shift`: THP change applied if the well still violates after the workover.

A deck's `WLIFT` is an update to a well's lift settings, so (like `WELTARG`) it is a
scheduled record: it takes effect at the schedule time it appears at.
"""


class VFPProducerDeckTable(typing.TypedDict):
    """One `VFPPROD` table exactly as the deck declares it, before any unit or axis mapping."""

    table_number: int
    """Table number wells refer to through `WCONPROD`'s `vfp_table` item."""

    datum_depth: Number | None
    """Depth the BHP values refer to, or `None` if defaulted."""

    flow_type: str
    """Meaning of the flow axis: `OIL`, `LIQ`, `GAS`, `WG` or `TM`."""

    water_fraction_type: str
    """Meaning of the water axis: `WOR`, `WCT`, `WGR` or `WWR`."""

    gas_fraction_type: str
    """Meaning of the gas axis: `GOR`, `GLR` or `OGR`."""

    thp_type: str
    """Meaning of the pressure axis (`THP`)."""

    alq_type: str
    """Meaning of the artificial lift axis: `GRAT`, `IGLR`, `TGLR`, `PUMP`, `COMP`, `BEAN` or blank."""

    units: str | None
    """Unit system the table is written in (`METRIC`, `FIELD`, `LAB`, `PVT-M`), or `None` if defaulted."""

    bhp_type: str
    """What the table values are (`BHP`)."""

    flow: NumberArray[OneDimension]
    """Flow axis values."""

    thp: NumberArray[OneDimension]
    """Tubing head pressure axis values."""

    water_fraction: NumberArray[OneDimension]
    """Water axis values, in the units of `water_fraction_type`."""

    gas_fraction: NumberArray[OneDimension]
    """Gas axis values, in the units of `gas_fraction_type`."""

    alq: NumberArray[OneDimension]
    """Artificial lift axis values."""

    bhps: NumberArray[FiveDimensions]
    """BHP values shaped `(len(flow), len(thp), len(water_fraction), len(gas_fraction), len(alq))`."""


class VFPInjectorDeckTable(typing.TypedDict):
    """One `VFPINJ` table exactly as the deck declares it, before any unit mapping."""

    table_number: int
    """Table number wells refer to through `WCONINJE`'s `vfp_table` item."""

    datum_depth: Number | None
    """Depth the BHP values refer to, or `None` if defaulted."""

    flow_type: str
    """Injected phase the flow axis refers to: `OIL`, `WAT` or `GAS`."""

    thp_type: str
    """Meaning of the pressure axis (`THP`)."""

    units: str | None
    """Unit system the table is written in, or `None` if defaulted."""

    bhp_type: str
    """What the table values are (`BHP`)."""

    flow: NumberArray[OneDimension]
    """Flow axis values."""

    thp: NumberArray[OneDimension]
    """Tubing head pressure axis values."""

    bhps: NumberArray[TwoDimensions]
    """BHP values shaped `(len(flow), len(thp))`."""


class VFPKeyword(Keyword[list[VFPProducerDeckTable] | list[VFPInjectorDeckTable]]):
    """
    A `VFPPROD` or `VFPINJ` keyword: one vertical-flow-performance table per occurrence.

    A table has no terminating record. Its length follows from its axes: a header record,
    one record per axis, then one record per combination of the non-flow axes holding the BHP
    values along the flow axis. Each such record starts with the 1-based positions on those axes.
    """

    __slots__ = ("injector",)

    def __init__(self, name: str, *, injector: bool) -> None:
        """
        Creates a VFP table keyword, either `VFPPROD` or `VFPINJ`.

        :param name: `"VFPPROD"` or `"VFPINJ"`.
        :param injector: `True` for `VFPINJ` (flow and pressure axes only).
        """
        super().__init__(name)
        self.injector = injector

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[VFPProducerDeckTable] | list[VFPInjectorDeckTable] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None
        tables = [self.parse_table(record.body) for record in records]
        return tables  # type: ignore[return-value]

    def parse_table(self, body: str) -> VFPProducerDeckTable | VFPInjectorDeckTable:
        """
        Parses one table's body.

        :param body: The text between this occurrence's keyword line and the next keyword.
        :returns: The table as declared.
        :raises DeckParseError: If the axes and rows are inconsistent.
        """
        segments: list[list[str]] = [[]]
        for token in tokenize(body.replace("/", " / ")):
            if token == "/":
                segments.append([])
            else:
                segments[-1].append(token)

        segments = [segment for segment in segments if segment]
        n_axes = 2 if self.injector else 5
        if len(segments) < 1 + n_axes + 1:
            raise DeckParseError(f"{self.name}: a table needs a header, its axes and data rows.")

        def item(segment: list[str], index: Integer, default: str | None = None) -> str | None:
            if index >= len(segment) or segment[index] == "1*":
                return default
            return segment[index].upper()

        def numbers(segment: list[str], label: str) -> NumberArray[OneDimension]:
            try:
                return typing.cast(
                    "NumberArray[OneDimension]", np.array(segment, dtype=np.float64)
                )
            except ValueError as exc:
                raise DeckParseError(f"{self.name}: bad {label} axis values {segment}.") from exc

        header = segments[0]
        table_number = int(float(header[0]))
        datum_text = item(header, 1)
        datum_depth = float(datum_text) if datum_text is not None else None
        axes = [numbers(segments[1 + i], f"axis {i + 1}") for i in range(n_axes)]
        rows = segments[1 + n_axes :]

        try:
            if self.injector:
                flow, thp = axes
                bhps = np.full((len(flow), len(thp)), np.nan)
                for row in rows:
                    thp_index = int(float(row[0])) - 1
                    values = np.array(row[1:], dtype=np.float64)
                    if values.size != len(flow) or not 0 <= thp_index < len(thp):
                        raise DeckParseError(
                            f"{self.name} table {table_number}: bad data row {row}."
                        )
                    bhps[:, thp_index] = values

                if np.isnan(bhps).any():
                    raise DeckParseError(
                        f"{self.name} table {table_number}: the data rows do not cover every THP."
                    )
                return VFPInjectorDeckTable(
                    table_number=table_number,
                    datum_depth=datum_depth,
                    flow_type=item(header, 2, "") or "",
                    thp_type=item(header, 3, "THP") or "THP",
                    units=item(header, 4),
                    bhp_type=item(header, 5, "BHP") or "BHP",
                    flow=flow,
                    thp=thp,
                    bhps=bhps,
                )

            flow, thp, water_fraction, gas_fraction, alq = axes
            shape = (len(flow), len(thp), len(water_fraction), len(gas_fraction), len(alq))
            bhps = np.full(shape, np.nan)
            for row in rows:
                indices = [int(float(value)) - 1 for value in row[:4]]
                values = np.array(row[4:], dtype=np.float64)
                limits = shape[1:]
                if values.size != len(flow) or any(
                    not 0 <= index < limit for index, limit in zip(indices, limits, strict=True)
                ):
                    raise DeckParseError(f"{self.name} table {table_number}: bad data row {row}.")

                bhps[:, indices[0], indices[1], indices[2], indices[3]] = values

            if np.isnan(bhps).any():
                raise DeckParseError(
                    f"{self.name} table {table_number}: the data rows do not cover every "
                    "combination of the THP, water, gas and ALQ axes."
                )
            return VFPProducerDeckTable(
                table_number=table_number,
                datum_depth=datum_depth,
                flow_type=item(header, 2, "") or "",
                water_fraction_type=item(header, 3, "") or "",
                gas_fraction_type=item(header, 4, "") or "",
                thp_type=item(header, 5, "THP") or "THP",
                alq_type=item(header, 6, "") or "",
                units=item(header, 7),
                bhp_type=item(header, 8, "BHP") or "BHP",
                flow=flow,
                thp=thp,
                water_fraction=water_fraction,
                gas_fraction=gas_fraction,
                alq=alq,
                bhps=bhps,
            )
        except ValueError as exc:
            raise DeckParseError(f"{self.name} table {table_number}: {exc}") from exc


VFPPROD = VFPKeyword("VFPPROD", injector=False)
"""
`VFPPROD` - a producer vertical flow performance table: BHP as a function of flow rate, THP,
water fraction, gas fraction and artificial lift quantity (ALQ).

`parse` returns a list of `VFPProducerDeckTable`, one per occurrence, or `None` if absent. The table
only defines how BHP varies with ALQ; the ALQ a well actually runs at comes from `WCONPROD`
(or `WLIFT`).

Fields:

- `table_number`: table ID referenced by `WCONPROD` / `WLIFT` via `vfp_table`.
- `datum_depth`: reference depth for the reported BHP values, or `None` if defaulted.
- `flow_type`: meaning of the flow axis (`OIL`, `LIQ`, `GAS`, `WG`, `TM`, etc.).
- `water_fraction_type`: meaning of the water-fraction axis (`WOR`, `WCT`, `WGR`, `WWR`, etc.).
- `gas_fraction_type`: meaning of the gas-fraction axis (`GOR`, `GLR`, `OGR`, etc.).
- `thp_type`: meaning of the THP axis (`THP`).
- `alq_type`: meaning of the ALQ axis (`GRAT`, `IGLR`, `TGLR`, `PUMP`, `COMP`, `BEAN`, or blank).
- `units`: unit system declared for the table (`FIELD`, `METRIC`, `LAB`, `PVT-M`, or `None`).
- `bhp_type`: what the table values represent (`BHP`).
- `flow`: flow-rate axis values.
- `thp`: tubing-head pressure axis values.
- `water_fraction`: water-fraction axis values.
- `gas_fraction`: gas-fraction axis values.
- `alq`: artificial-lift axis values.
- `bhps`: BHP table values shaped by the flow / THP / water / gas / ALQ axes.
"""

VFPINJ = VFPKeyword("VFPINJ", injector=True)
"""
`VFPINJ` - an injector vertical flow performance table: BHP as a function of flow rate and THP.

`parse` returns a list of `VFPInjectorDeckTable`, one per occurrence, or `None` if absent.

Fields:

- `table_number`: table ID referenced by `WCONINJE` via `vfp_table`.
- `datum_depth`: reference depth for the reported BHP values, or `None` if defaulted.
- `flow_type`: meaning of the flow axis (`OIL`, `WAT`, `GAS`, etc.).
- `thp_type`: meaning of the THP axis (`THP`).
- `units`: unit system declared for the table (`FIELD`, `METRIC`, `LAB`, `PVT-M`, or `None`).
- `bhp_type`: what the table values represent (`BHP`).
- `flow`: flow-rate axis values.
- `thp`: tubing-head pressure axis values.
- `bhps`: BHP table values shaped by the flow and THP axes.
"""

TUNING = MultiRecordScheduledKeyword(
    "TUNING",
    records=[
        (
            "time_step",
            [
                Field("initial_time_step", np.float64, required=False, default=1.0),
                Field("maximum_time_step", np.float64, required=False, default=365.0),
                Field("minimum_time_step", np.float64, required=False, default=0.01),
                Field("minimum_time_step_after_chop", np.float64, required=False, default=0.15),
                Field(
                    "maximum_time_step_increase_factor", np.float64, required=False, default=3.0
                ),
                Field("minimum_time_step_cut_factor", np.float64, required=False, default=0.3),
                Field("convergence_failure_cut_factor", np.float64, required=False, default=0.1),
                Field(
                    "maximum_increase_factor_after_convergence_failure",
                    np.float64,
                    required=False,
                    default=1.25,
                ),
                Field("maximum_throughput_ratio", np.float64, required=False, default=1e20),
                Field("maximum_time_step_after_well_change", np.float64, required=False),
            ],
        ),
        (
            "convergence",
            [
                Field("target_time_truncation_error", np.float64, required=False, default=0.1),
                Field(
                    "target_nonlinear_convergence_error", np.float64, required=False, default=0.001
                ),
                Field("target_material_balance_error", np.float64, required=False, default=1e-07),
                Field(
                    "target_linear_convergence_error", np.float64, required=False, default=0.0001
                ),
                Field("maximum_time_truncation_error", np.float64, required=False, default=10.0),
                Field(
                    "maximum_nonlinear_convergence_error", np.float64, required=False, default=0.01
                ),
                Field("maximum_material_balance_error", np.float64, required=False, default=1e-06),
                Field(
                    "maximum_linear_convergence_error", np.float64, required=False, default=0.001
                ),
                Field(
                    "maximum_well_flow_convergence_error",
                    np.float64,
                    required=False,
                    default=0.001,
                ),
                Field("target_fluid_in_place_change", np.float64, required=False, default=0.025),
                Field("target_surfactant_change", np.float64, required=False),
                Field("ion_exchange_threshold", np.float64, required=False, default=0.01),
                Field("error_weighting", int, required=False, default=1),
            ],
        ),
        (
            "iteration",
            [
                Field("maximum_newton_iterations", int, required=False, default=12),
                Field("minimum_newton_iterations", int, required=False, default=1),
                Field("maximum_linear_iterations", int, required=False, default=25),
                Field("minimum_linear_iterations", int, required=False, default=1),
                Field("maximum_well_solution_iterations", int, required=False, default=8),
                Field("maximum_well_pressure_iterations", int, required=False, default=8),
                Field(
                    "maximum_pressure_change_per_time_step",
                    np.float64,
                    required=False,
                    default=1000000.0,
                ),
                Field(
                    "maximum_saturation_change_per_time_step",
                    np.float64,
                    required=False,
                    default=1000000.0,
                ),
                Field(
                    "target_pressure_change_per_time_step",
                    np.float64,
                    required=False,
                    default=1000000.0,
                ),
                Field("tolerated_pressure_change_per_time_step", np.float64, required=False),
                Field(
                    "maximum_well_rate_from_pressure_iterations", int, required=False, default=4
                ),
            ],
        ),
    ],
)
"""
`TUNING` - time step selection, convergence criteria and iteration limits, taking effect from the
point in the deck where it appears.

Three `/`-terminated records, all positional and all optional: an empty record (a lone `/`) leaves
every item in it at the simulator's default. `parse` returns one dict per occurrence, in file
order, holding one dict of fields per record and the `schedule_time` the occurrence takes effect
at:

```python
[{"time_step": {...}, "convergence": {...}, "iteration": {...}, "schedule_time": 0.0}]
```

An item left out (or written `1*`) takes the default shown below; `5*` leaves five items at their
default. Defaults for times and pressures are the metric values (days, bar). Three items have no
default and are `None` when left out: `maximum_time_step_after_well_change`, `target_surfactant_change` and `tolerated_pressure_change_per_time_step`.

Record 1, `time_step` (times in the deck's time unit):

- `initial_time_step`: length of the first time step (default 1).
- `maximum_time_step`: maximum length of the next time step (default 365).
- `minimum_time_step`: minimum length of all time steps (default 0.1).
- `minimum_time_step_after_chop`: minimum length of the next time step after a time step was chopped (default 0.15).
- `maximum_time_step_increase_factor`: maximum time step increase factor (default 3).
- `minimum_time_step_cut_factor`: minimum time step cut factor (default 0.3).
- `convergence_failure_cut_factor`: cut factor after a convergence failure (default 0.1).
- `maximum_increase_factor_after_convergence_failure`: maximum increase factor after a convergence failure (default 1.25).
- `maximum_throughput_ratio`: maximum throughput ratio (default 1e20).
- `maximum_time_step_after_well_change`: maximum length of a time step after a well modification.

Record 2, `convergence`:

- `target_time_truncation_error`: target time truncation error (default 0.1).
- `target_nonlinear_convergence_error`: target non-linear convergence error (default 0.001).
- `target_material_balance_error`: target material balance error (default 1e-7).
- `target_linear_convergence_error`: target linear convergence error (default 1e-4).
- `maximum_time_truncation_error`, `maximum_nonlinear_convergence_error`, `maximum_material_balance_error`, `maximum_linear_convergence_error`: the corresponding maximum errors that are tolerated
  (defaults 10, 0.01, 1e-6 and 0.001).
- `maximum_well_flow_convergence_error`: maximum well flow convergence error (default 0.001).
- `target_fluid_in_place_change`: target of the change in fluid in place (default 0.025).
- `target_surfactant_change`: target surfactant change.
- `ion_exchange_threshold`: threshold for ion exchange (default 0.01).
- `error_weighting`: weighting of the error (default 1).

Record 3, `iteration`:

- `maximum_newton_iterations`: maximum number of Newton iterations in a time step (default 12).
- `minimum_newton_iterations`: minimum number of Newton iterations in a time step (default 1).
- `maximum_linear_iterations`: maximum number of linear iterations in a Newton iteration (default 25).
- `minimum_linear_iterations`: minimum number of linear iterations in a Newton iteration (default 1).
- `maximum_well_solution_iterations`: maximum number of well-solution iterations (default 8).
- `maximum_well_pressure_iterations`: maximum number of well-pressure iterations (default 8).
- `maximum_pressure_change_per_time_step`: maximum pressure change at a time step (default 1e6).
- `maximum_saturation_change_per_time_step`: maximum saturation change at a time step (default 1e6).
- `target_pressure_change_per_time_step`: target pressure change at a time step (default 1e6).
- `tolerated_pressure_change_per_time_step`: maximum pressure change tolerated at a time step.
- `maximum_well_rate_from_pressure_iterations`: maximum number of well-rate-from-pressure iterations (default 4).

An occurrence with fewer than three records is reported, and the missing ones are read as empty.

The field names spell out what the deck abbreviates. In the order the items are written, the deck
names are: `TSINIT TSMAXZ TSMINZ TSMCHP TSFMAX TSFMIN TSFCNV TFDIFF THRUPT TMAXWC` (record 1),
`TRGTTE TRGCNV TRGMBE TRGLCV XXXTTE XXXCNV XXXMBE XXXLCV XXXWFL TRGFIP TRGSFT THIONX TRWGHT`
(record 2) and `NEWTMX NEWTMN LITMAX LITMIN MXWSIT MXWPIT DDPLIM DDSLIM TRGDPR XXXDPR MNWRFP`
(record 3).
"""

ZIPPY2 = SettingsKeyword("ZIPPY2")
"""
`ZIPPY2 'NAME=VALUE' ... /` - simulator settings (for example `'SIM=4.2'` or `'MINSTEP=1E-6'`),
taking effect from the point in the deck where it appears.

`parse` returns one dict per occurrence, in file order:
`{"settings": {"SIM": "4.2", "MINSTEP": "1E-6"}, "schedule_time": 0.0}`. Names are upper-cased
and values are kept as the text written, for the caller to interpret.
"""


WRFTPLT = ScheduledRecordKeyword[str](
    "WRFTPLT",
    expands_well_patterns=True,
    keeps_position=True,
    fields=[
        Field("well", str),
        Field(
            "rft",
            uppercase,
            required=False,
            default="NO",
            options={"NO", "YES", "REPT", "TIMESTEP", "FOPN"},
        ),
        Field("plt", uppercase, required=False, default="NO"),
        Field("multisegment", uppercase, required=False, default="NO"),
    ],
)
"""
`WRFTPLT 'WELL' RFT PLT MULTISEGMENT / ... / ` - when the RFT (and PLT) of a well are written.

`RFT` is `YES` (once, at the report step the keyword is in), `REPT` (every report step from
then), `TIMESTEP` (every time step from then), `FOPN` (once, when the well first opens) or `NO`
(no more). The PLT and multisegment items are read and not acted on.
"""


class WellNamesKeyword(Keyword[list[dict[str, typing.Any]]]):
    """
    A keyword of `SCHEDULE` whose records are only well names, which may be empty (`WRFT /`).
    `parse` returns one dict per occurrence with its `"wells"` and `"schedule_time"`.
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
        time_unit: TimeUnit = "days",
    ) -> list[dict[str, typing.Any]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        times = (
            schedule_times if schedule_times is not None else get_schedule_times(deck, time_unit)
        )
        return [
            {
                "wells": [
                    token
                    for segment in split_segments(record.body)
                    for token in tokenize(segment, expand_repeats=True)
                ],
                "schedule_time": times.get(record.start, 0.0),
                "deck_position": record.start,
            }
            for record in records
        ]


WRFT = WellNamesKeyword("WRFT")
"""
`WRFT 'WELL' ... /` - write the RFT of the wells named once, at the report step the keyword is
in, and of a well that is not open then when it first opens. With no names it is every well.
"""
