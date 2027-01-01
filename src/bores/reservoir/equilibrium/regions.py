"""
Reservoir equilibration (`EQUIL`) region data.

References:
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.

Method: the `EQUIL` data (datum depth and pressure, fluid contacts and the capillary pressures at
them) define a hydrostatic column in each phase. The initial state is built from it in
`bores.initialization`.
"""

import typing

import attrs
import numpy as np
from typing_extensions import Self

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.precision import COMPUTE_DTYPE
from bores.serde.stores import StoreSerializable
from bores.types import (
    Boolean,
    Integer,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    UnitSystem,
)
from bores.units import (
    UnitConversionTable,
    c,
    get_conversion_factors,
    resolve_unit_conversion_table,
)
from bores.utils import scale

MAXIMUM_EQUILIBRATION_SUBDIVISIONS: Integer = 1_000
"""Most sub-divisions of a cell that `EquilibriumRegion.accuracy_flag` may ask for."""

__all__ = [
    "MAXIMUM_EQUILIBRATION_SUBDIVISIONS",
    "DepthTable",
    "Equilibrium",
    "EquilibriumRegion",
    "load_equilibrium_regions",
]


@attrs.frozen(slots=True)
class DepthTable(StoreSerializable):
    """
    A generic depth-indexed lookup table for a single equilibration region,
    corresponding to one table from `RSVD` (solution GOR vs. depth) or
    `RVVD` (vaporized oil-gas ratio vs. depth).

    Values are linearly interpolated at a query depth; values outside the
    table range are clamped to the endpoint (no extrapolation), matching
    deck behaviour and `bores.reservoir.temperature.TemperatureTable`.
    """

    depths: NumberArray[OneDimension]
    """1-D strictly increasing depth array in `unit_system` length units."""

    values: NumberArray[OneDimension]
    """
    1-D dependent-variable array (Rs in SCF/STB or Rv in STB/Mscf,
    depending on which keyword this table was built from). Must have the
    same length as `depths`.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system for `depths` and, when `quantity` is given, for `values`."""

    quantity: typing.Literal["gas_oil_ratio", "oil_gas_ratio", "pressure"] | None = None
    """
    Which unit conversion factor applies to `values`: `"gas_oil_ratio"` for Rs (SCF/STB),
    `"oil_gas_ratio"` for Rv (STB/SCF), `"pressure"` for a bubble or dew point. `None` leaves `values` unscaled when the unit
    system changes, for a table whose values are dimensionless.
    """

    def __attrs_post_init__(self) -> None:
        if self.depths.ndim != 1:
            raise ValidationError("`depths` must be a 1-D array.")
        if self.values.ndim != 1:
            raise ValidationError("`values` must be a 1-D array.")
        if len(self.depths) != len(self.values):
            raise ValidationError(
                f"`depths` length {len(self.depths)} must match "
                f"`values` length {len(self.values)}."
            )
        if len(self.depths) < 2:
            raise ValidationError("`DepthTable` requires at least 2 (depth, value) pairs.")
        if not np.all(np.diff(self.depths) > 0):
            raise ValidationError("`depths` must be strictly increasing.")

    def at_depth(self, depth: NumberOrArray[OneDimension]) -> NumberOrArray[OneDimension]:
        """
        Returns the interpolated value at the given depth or array of depths.

        :param depth: Scalar or shape `(n_cells,)` depth array in
            `unit_system` length units.
        :returns: Interpolated value(s), clamped to the table endpoints
            outside its range.
        """
        is_scalar = np.isscalar(depth)
        depth_array = np.atleast_1d(depth)
        result = np.interp(depth_array, self.depths, self.values)
        return (
            typing.cast(Number, result[0])
            if is_scalar
            else typing.cast("NumberArray[OneDimension]", result)
        )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `DepthTable` with `depths` rescaled to *target*, and `values`
        rescaled too when `quantity` is set.

        :param target: Target `UnitSystem`.
        :param table: Optional custom conversion table.
        :returns: New `DepthTable` in *target* units.
        """
        if target == self.unit_system:
            return self
        factors = get_conversion_factors(self.unit_system, target, table=table)
        return self.__class__(
            depths=scale(self.depths, factors["length"]),
            values=(
                self.values
                if self.quantity is None
                else scale(self.values, factors[self.quantity])
            ),
            unit_system=target,
            quantity=self.quantity,
        )


def load_depth_tables(
    deck_file: DeckFile,
    keyword: str,
    value_column: str,
    value_multiplier: Number = 1.0,
    quantity: typing.Literal["gas_oil_ratio", "oil_gas_ratio", "pressure"] | None = None,
) -> dict[Integer, DepthTable] | None:
    """
    Parses an `RSVD`/`RVVD`-shaped keyword into `{table_number: DepthTable}`.

    Shared helper for both `RSVD` and `RVVD`, which have identical shape
    and differ only in which column holds the dependent variable.

    :param deck_file: Parsed `DeckFile`.
    :param keyword: `"RSVD"` or `"RVVD"`.
    :param value_column: `"solution_gor"` or `"vaporized_ogr"` - the column name to extract.
    :param quantity: Which conversion factor the table's values follow on a unit change.
    :returns: `{1-based table number: DepthTable}`, or `None` if the
        keyword is absent from the deck.
    :raises ValidationError: If the keyword is present but a table has
        non-increasing depths.
    """
    all_tables: list | None = deck_file.get(keyword)
    if not all_tables:
        return None

    unit_system = deck_file.unit_system
    tables: dict[Integer, DepthTable] = {}
    for table_idx, rows in enumerate(all_tables):
        if not rows:
            continue
        table_number = table_idx + 1  # 1-based
        depths = np.array([row["depth"] for row in rows], dtype=COMPUTE_DTYPE)
        values = np.array([row[value_column] for row in rows], dtype=COMPUTE_DTYPE)
        values *= value_multiplier
        try:
            tables[table_number] = DepthTable(
                depths=typing.cast("NumberArray[OneDimension]", depths),
                values=typing.cast("NumberArray[OneDimension]", values),
                unit_system=unit_system,
                quantity=quantity,
            )
        except ValidationError as exc:
            raise ValidationError(f"{keyword} table {table_number}: {exc}") from exc

    return tables or None


@attrs.frozen(slots=True)
class EquilibriumRegion:
    """
    Gravity/capillary equilibration data for a single `EQLNUM` region -
    one record of the `EQUIL` keyword.

    Stores one `EQUIL` record, validate it, support
    unit conversion and (de)serialization, and support loading from an
    deck.

    **Convention**: a `woc_depth` / `goc_depth` of `None` means there is no such contact in
    this region. Any number, including zero and negative depths above the reference level, is a
    real contact depth. A deck gives `0.0` for a defaulted contact, which `from_deck` turns into
    `None`.
    """

    datum_depth: Number
    """Depth of the datum point at which `datum_pressure` applies."""

    datum_pressure: Number
    """Reservoir pressure at `datum_depth`."""

    woc_depth: Number | None = None
    """
    Water-oil contact depth. `None` means no WOC in this region (e.g. an
    all-oil column with no underlying aquifer, or fully water-saturated).
    """

    pcow_at_woc: Number = 0.0
    """Oil-water capillary pressure at the WOC (usually `0`)."""

    goc_depth: Number | None = None
    """
    Gas-oil contact depth. `None` means no GOC in this region (no gas
    cap - oil is at or below its bubble point everywhere, or absent).
    """

    pcgo_at_goc: Number = 0.0
    """Gas-oil capillary pressure at the GOC (usually `0`)."""

    rsvd_table: Integer = 0
    """
    `RSVD`-table number for depth-dependent solution GOR below the
    bubble point. `0` = use the PVT table's saturated (bubble-point) Rs
    instead, i.e. assume saturated oil throughout the region.
    """

    rvvd_table: Integer = 0
    """
    `RVVD`-table number for depth-dependent vaporized-oil ratio above
    the dew point. `0` = use the PVT table's saturated (dew-point) Rv
    instead, i.e. assume saturated gas throughout the region.
    """

    accuracy_flag: Integer = 0
    """
    `EQUIL` item 9 - initialization accuracy/option switch.

    - `0`  - center-point: evaluate pressure/saturation once at each
      cell's centroid depth (fast, standard black-oil default).
    - `>0` - `N` sub-divisions per cell for horizontal-subdivision
      (vertical-equilibrium averaging) initialization.
    - `<0` - `|N|` sub-divisions per cell using the tilted-cell variant,
      which additionally accounts for cell dip / non-horizontal faces.

    `N` may not pass `MAXIMUM_EQUILIBRATION_SUBDIVISIONS`.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system for all dimensional fields."""

    def __attrs_post_init__(self) -> None:
        if (
            self.woc_depth is not None
            and self.goc_depth is not None
            and self.goc_depth > self.woc_depth
        ):
            raise ValidationError(
                f"`goc_depth` ({self.goc_depth}) must be shallower than or "
                f"equal to `woc_depth` ({self.woc_depth}) when both contacts "
                "are present."
            )
        if abs(self.accuracy_flag) > MAXIMUM_EQUILIBRATION_SUBDIVISIONS:
            raise ValidationError(
                f"`accuracy_flag` ({self.accuracy_flag}) asks for more than "
                f"MAXIMUM_EQUILIBRATION_SUBDIVISIONS ({MAXIMUM_EQUILIBRATION_SUBDIVISIONS:,}) "
                "sub-divisions per cell."
            )
        if self.rsvd_table < 0 or self.rvvd_table < 0:
            raise ValidationError(
                "`rsvd_table` / `rvvd_table` must be non-negative table "
                f"numbers; got `rsvd_table={self.rsvd_table}`, "
                f"`rvvd_table={self.rvvd_table}`."
            )

    @property
    def has_woc(self) -> Boolean:
        """Checks whether this region has an explicit water-oil contact."""
        return self.woc_depth is not None

    @property
    def has_goc(self) -> Boolean:
        """Checks whether this region has an explicit gas-oil contact (gas cap)."""
        return self.goc_depth is not None

    @property
    def uses_rsvd(self) -> Boolean:
        """Checks whether Rs below the bubble point should come from an `RSVD` table."""
        return self.rsvd_table > 0

    @property
    def uses_rvvd(self) -> Boolean:
        """Checks whether Rv above the dew point should come from an `RVVD` table."""
        return self.rvvd_table > 0

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `EquilibriumRegion` with all dimensional fields rescaled
        to *target*.

        Depths use the length factor; pressures (`datum_pressure`,
        `pcow_at_woc`, `pcgo_at_goc`) use the pressure factor. Table numbers and
        `accuracy_flag` are dimensionless and copied unchanged.

        :param target: Target `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the
            default.
        :returns: New `EquilibriumRegion` in *target* units.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        length_factor = factors["length"]
        pressure_factor = factors["pressure"]
        return attrs.evolve(
            self,
            datum_depth=scale(self.datum_depth, length_factor),
            datum_pressure=scale(self.datum_pressure, pressure_factor),
            woc_depth=scale(self.woc_depth, length_factor),
            pcow_at_woc=scale(self.pcow_at_woc, pressure_factor),
            goc_depth=scale(self.goc_depth, length_factor),
            pcgo_at_goc=scale(self.pcgo_at_goc, pressure_factor),
            rsvd_table=self.rsvd_table,
            rvvd_table=self.rvvd_table,
            accuracy_flag=self.accuracy_flag,
            unit_system=target,
        )

    @classmethod
    def from_deck(cls, deck_file: DeckFile, *, eqlnum: Integer = 1) -> Self:
        """
        Builds a single `EquilibriumRegion` from a parsed `DeckFile`.

        Reads only the requested `EQLNUM` record.

        :param deck_file: Parsed `DeckFile` containing a `SOLUTION`-section
            `EQUIL` keyword.
        :param eqlnum: 1-based equilibration region index to load.
        :returns: `EquilibriumRegion` for that region.
        :raises ValidationError: If `EQUIL` is absent, or `eqlnum` is out
            of range.
        """
        records = deck_file.get("EQUIL")
        if not records:
            raise ValidationError(
                "No `EQUIL` keyword found in the `DeckFile`. Supply equilibration "
                "data explicitly via `EquilibriumRegion(...)`, or add an "
                "`EQUIL` block to the deck."
            )
        if not (1 <= eqlnum <= len(records)):
            raise ValidationError(
                f"`EQLNUM` {eqlnum} not found in `EQUIL`. Available regions: 1..{len(records)}."
            )
        return typing.cast(
            Self,
            load_equilibrium_region(
                records[eqlnum - 1],
                eqlnum,
                deck_file.unit_system,
                **read_equilibrium_phases(deck_file),
            ),
        )


class Equilibrium:
    """
    Container mapping 1-based `EQLNUM` region index to `EquilibriumRegion`.

    Maps `EQLNUM` -> `EquilibriumRegion`, provides lookup and
    iteration, supports and deck loading.

    Use `region(eqlnum)` to retrieve a region's data, and `from_deck`
    to construct from a deck.

    Example:

    ```python
    equilibrium = Equilibrium.from_deck(deck_file)
    region = equilibrium.region(eqlnum_array[cell_idx])
    ```
    """

    __slots__ = (
        "pbvd_tables",
        "pdvd_tables",
        "regions",
        "rsvd_tables",
        "rvvd_tables",
        "rvwvd_tables",
        "unit_system",
    )

    def __init__(
        self,
        regions: dict[Integer, EquilibriumRegion],
        *,
        rsvd_tables: dict[Integer, DepthTable] | None = None,
        rvvd_tables: dict[Integer, DepthTable] | None = None,
        pbvd_tables: dict[Integer, DepthTable] | None = None,
        pdvd_tables: dict[Integer, DepthTable] | None = None,
        rvwvd_tables: dict[Integer, DepthTable] | None = None,
        unit_system: UnitSystem | None = None,
    ) -> None:
        """
        Creates a new `Equilibrium` container.

        :param regions: Mapping from 1-based EQLNUM index to `EquilibriumRegion`.
        :param rsvd_tables: `{rsvd_table number: DepthTable}`, keyed by
            `EquilibriumRegion.rsvd_table` (not by EQLNUM - multiple regions may
            share one `RSVD` table number). `None` if no region uses `RSVD`.
        :param rvvd_tables: Same as `rsvd_tables` but for `RVVD`, keyed by
            `rvvd_table`.
        :param pbvd_tables: `{rsvd_table number: DepthTable}` of bubble-point pressure against
            depth (`PBVD`), taken by a region that has no `RSVD` table of its number.
        :param pdvd_tables: Same as `pbvd_tables` for the dew-point pressure (`PDVD`), taken by a
            region that has no `RVVD` table of its number.
        :param rvwvd_tables: Same as `rvvd_tables` for the water the gas holds (`RVWVD`), of a gas
            that carries water vapor. A region takes the table of its own `rvvd_table` item.
        :param unit_system: Expected unit system for all regions. If omitted,
            it is inferred from the first region and every other region is
            required to match it.
        :raises ValidationError: If *regions* is empty, or if any region's
            unit system does not match *unit_system* (explicit or inferred).
        """
        if not regions:
            raise ValidationError("`regions` must contain at least one entry.")

        for region in regions.values():
            if (
                region.uses_rsvd
                and region.rsvd_table not in (rsvd_tables or {})
                and region.rsvd_table not in (pbvd_tables or {})
            ):
                raise ValidationError(
                    f"Equilibrium region references `rsvd_table={region.rsvd_table}` "
                    "but no matching table was supplied in `rsvd_tables` or `pbvd_tables`."
                )
            if (
                region.uses_rvvd
                and region.rvvd_table not in (rvvd_tables or {})
                and region.rvvd_table not in (pdvd_tables or {})
                and region.rvvd_table not in (rvwvd_tables or {})
            ):
                raise ValidationError(
                    f"Equilibrium region references `rvvd_table={region.rvvd_table}` "
                    "but no matching table was supplied in `rvvd_tables`, `pdvd_tables` or "
                    "`rvwvd_tables`."
                )

        expected_unit_system = unit_system or next(iter(regions.values())).unit_system
        mismatched = {
            eqlnum: region.unit_system
            for eqlnum, region in regions.items()
            if region.unit_system != expected_unit_system
        }
        if mismatched:
            raise ValidationError(
                f"All region entries must share `{self.__class__.__name__}."
                f"unit_system` ({expected_unit_system.value!r}); mismatches "
                f"(eqlnum -> unit_system): "
                f"{ {k: v.value for k, v in mismatched.items()} }."
            )

        for table_name, tables in (
            ("rsvd_tables", rsvd_tables),
            ("rvvd_tables", rvvd_tables),
            ("pbvd_tables", pbvd_tables),
            ("pdvd_tables", pdvd_tables),
            ("rvwvd_tables", rvwvd_tables),
        ):
            if not tables:
                continue
            table_mismatched = {
                table_number: table.unit_system
                for table_number, table in tables.items()
                if table.unit_system != expected_unit_system
            }
            if table_mismatched:
                raise ValidationError(
                    f"All `{table_name}` entries must share "
                    f"`{self.__class__.__name__}.unit_system` "
                    f"({expected_unit_system.value!r}); mismatches "
                    f"(table number -> unit_system): "
                    f"{ {k: v.value for k, v in table_mismatched.items()} }."
                )

        self.regions = regions
        self.rsvd_tables = rsvd_tables
        self.rvvd_tables = rvvd_tables
        self.pbvd_tables = pbvd_tables
        self.pdvd_tables = pdvd_tables
        self.rvwvd_tables = rvwvd_tables
        self.unit_system = expected_unit_system

    @property
    def n_regions(self) -> int:
        """Returns the number of equilibration regions."""
        return len(self.regions)

    def region(self, eqlnum: Integer) -> EquilibriumRegion:
        """
        Returns the `EquilibriumRegion` for a given 1-based `EQLNUM` index.

        :param eqlnum: 1-based equilibration region index.
        :returns: `EquilibriumRegion` for that region.
        :raises KeyError: If the region index does not exist.
        """
        region = self.regions.get(eqlnum)
        if region is None:
            raise KeyError(
                f"`EQLNUM` {eqlnum} not found. Available regions: {sorted(self.regions)}."
            )
        return region

    def __iter__(self) -> typing.Iterator[Integer]:
        return iter(self.regions)

    def __len__(self) -> int:
        return len(self.regions)

    def __contains__(self, key: object) -> bool:
        return key in self.regions

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `Equilibrium` with every region converted to
        *target*.

        :param target: Target `UnitSystem`.
        :param table: Optional custom conversion table.
        :returns: New `Equilibrium` in *target* units.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)
        return self.__class__(
            regions={
                num: region.convert(target, table=table) for num, region in self.regions.items()
            },
            rsvd_tables={
                num: depth_table.convert(target, table=table)
                for num, depth_table in self.rsvd_tables.items()
            }
            if self.rsvd_tables
            else None,
            rvvd_tables={
                num: depth_table.convert(target, table=table)
                for num, depth_table in self.rvvd_tables.items()
            }
            if self.rvvd_tables
            else None,
            pbvd_tables={
                num: depth_table.convert(target, table=table)
                for num, depth_table in self.pbvd_tables.items()
            }
            if self.pbvd_tables
            else None,
            pdvd_tables={
                num: depth_table.convert(target, table=table)
                for num, depth_table in self.pdvd_tables.items()
            }
            if self.pdvd_tables
            else None,
            rvwvd_tables={
                num: depth_table.convert(target, table=table)
                for num, depth_table in self.rvwvd_tables.items()
            }
            if self.rvwvd_tables
            else None,
            unit_system=target,
        )

    @classmethod
    def from_deck(cls, deck_file: DeckFile) -> Self:
        """
        Builds `Equilibrium` from a parsed `DeckFile`.

        Delegates to `load_equilibrium_regions` for the `EQUIL` records so
        that parsing logic lives in exactly one place, shared with
        `EquilibriumRegion.from_deck`. Also loads `RSVD`/`RVVD`/`PBVD`/`PDVD`/`RVWVD` tables
        (see `bores.deck.keywords.solution`) if present in the deck.

        :param deck_file: Parsed `DeckFile` containing a `SOLUTION`-section
            `EQUIL` keyword.
        :returns: `Equilibrium` keyed by 1-based `EQLNUM` index.
        :raises ValidationError: If `EQUIL` is absent from the deck, or an
            `EquilibriumRegion` references an `RSVD`/`RVVD` table number that
            isn't present in the deck.
        """
        regions = load_equilibrium_regions(deck_file)
        unit_system = deck_file.unit_system
        # A FIELD deck gives Rs in Mscf/STB; internally we standardize on SCF/STB.
        # Also it reports Rv in STB/Mscf under FIELD units; internally we standardize on STB/SCF.
        uses_field_units = unit_system == UnitSystem.FIELD
        scf_to_mscf = c.SCF_TO_MSCF if uses_field_units else 1.0
        mscf_to_scf = c.MSCF_TO_SCF if uses_field_units else 1.0
        rsvd_tables = load_depth_tables(
            deck_file,
            keyword="RSVD",
            value_column="solution_gor",
            value_multiplier=mscf_to_scf,
            quantity="gas_oil_ratio",
        )
        rvvd_tables = load_depth_tables(
            deck_file,
            keyword="RVVD",
            value_column="vaporized_ogr",
            value_multiplier=scf_to_mscf,
            quantity="oil_gas_ratio",
        )
        pbvd_tables = load_depth_tables(
            deck_file,
            keyword="PBVD",
            value_column="bubble_point_pressure",
            quantity="pressure",
        )
        pdvd_tables = load_depth_tables(
            deck_file,
            keyword="PDVD",
            value_column="dew_point_pressure",
            quantity="pressure",
        )
        rvwvd_tables = load_depth_tables(
            deck_file,
            keyword="RVWVD",
            value_column="vaporized_wgr",
            value_multiplier=scf_to_mscf,
            quantity="oil_gas_ratio",
        )
        return cls(
            regions=regions,
            rsvd_tables=rsvd_tables,
            rvvd_tables=rvvd_tables,
            pbvd_tables=pbvd_tables,
            pdvd_tables=pdvd_tables,
            rvwvd_tables=rvwvd_tables,
            unit_system=unit_system,
        )


def load_equilibrium_region(
    equil_record: typing.Mapping[str, typing.Any],
    eqlnum: Integer,
    unit_system: UnitSystem,
    has_gas: Boolean = True,
    has_oil: Boolean = True,
    brine_in_oil_slot: Boolean = False,
    has_vapor: Boolean = True,
) -> EquilibriumRegion:
    """
    Builds one `EquilibriumRegion` from a single parsed `EQUIL` record dict.

    :param equil_record: One row of `deck_file.get("EQUIL")`.
    :param eqlnum: 1-based `EQLNUM` index this record belongs to. A positive item 7 or 8
        switches on the `RSVD` or `RVVD` table of this same region number, as in Eclipse.
    :param unit_system: Unit system of the source `DeckFile`.
    :param has_gas: Whether the deck has a gas phase. Without one the gas-oil contact of the
        record (item 5) is ignored, as it is in Eclipse: a two-phase deck often still gives one.
    :param has_oil: Whether the deck has an oil phase. In a gas-water deck item 3 is the gas-water
        contact, and a depth of `0` is a real depth (a CO2 storage deck puts it at the datum, so
        the aquifer is all brine). With oil, `0` means that there is no contact.
    :param brine_in_oil_slot: Whether the deck's oil phase is brine (`OIL GAS CO2STORE`), which
        makes item 5 the gas-water contact, whose depth of `0` is a real depth.
    :param has_vapor: Whether the gas can hold a vapor (`VAPOIL`, `VAPWAT`, or an `RVWVD`
        table). Without one item 8
        is ignored, as there is no ratio for its table to give.
    :returns: `EquilibriumRegion` for this record.
    :raises ValidationError: If the record fails validation.
    """
    contact_depth = equil_record["woc_depth"]
    if not (has_gas and not has_oil and contact_depth is not None):
        contact_depth = contact_depth or None
    gas_contact_depth = equil_record["goc_depth"]
    if not brine_in_oil_slot:
        gas_contact_depth = gas_contact_depth or None

    try:
        return EquilibriumRegion(
            datum_depth=equil_record["datum_depth"],
            datum_pressure=equil_record["datum_pressure"],
            woc_depth=contact_depth,
            pcow_at_woc=equil_record["pcow_at_woc"] or 0.0,
            goc_depth=gas_contact_depth if has_gas else None,
            pcgo_at_goc=(equil_record["pcgo_at_goc"] or 0.0) if has_gas else 0.0,
            # Items 7 and 8 are switches: positive means "use this region's own table"
            rsvd_table=eqlnum if (equil_record["rsvd_table"] or 0) > 0 else 0,
            rvvd_table=eqlnum if has_vapor and (equil_record["rvvd_table"] or 0) > 0 else 0,
            accuracy_flag=equil_record["accuracy_flag"] or 0,
            unit_system=unit_system,
        )
    except (ValidationError, TypeError, KeyError) as exc:
        raise ValidationError(f"`EQUIL` record {eqlnum}: {exc}") from exc


def read_equilibrium_phases(deck_file: DeckFile) -> dict[str, Boolean]:
    """
    :param deck_file: Parsed `DeckFile`.
    :returns: What the phases of the deck say about how its `EQUIL` records are read, as the
        keyword arguments of `load_equilibrium_region`.
    """
    has_oil = deck_file.has("OIL")
    co2_storage = deck_file.has("CO2STORE") or deck_file.has("CO2STOR")
    return {
        "has_gas": deck_file.has("GAS"),
        "has_oil": has_oil,
        "brine_in_oil_slot": co2_storage and has_oil and not deck_file.has("WATER"),
        "has_vapor": deck_file.has("VAPOIL") or deck_file.has("VAPWAT") or deck_file.has("RVWVD"),
    }


def load_equilibrium_regions(deck_file: DeckFile) -> dict[Integer, EquilibriumRegion]:
    """
    Parses every `EQUIL` record in the deck file into `EquilibriumRegion`
    objects, keyed by 1-based `EQLNUM` index.

    :param deck_file: Parsed `DeckFile`.
    :returns: `{eqlnum: EquilibriumRegion}` mapping, one entry per `EQUIL`
        record in file order.
    :raises ValidationError: If `EQUIL` is absent from the deck, or a
        record fails validation.
    """
    records = deck_file.get("EQUIL")
    if not records:
        raise ValidationError(
            "No `EQUIL` keyword found in the DeckFile. Supply equilibration "
            "data explicitly via `EquilibriumRegion(...)` / "
            "`Equilibrium(regions={...})`, or add an `EQUIL` block "
            "to the deck."
        )

    unit_system = deck_file.unit_system
    phases = read_equilibrium_phases(deck_file)
    return {
        idx + 1: load_equilibrium_region(record, idx + 1, unit_system, **phases)
        for idx, record in enumerate(records)
    }
