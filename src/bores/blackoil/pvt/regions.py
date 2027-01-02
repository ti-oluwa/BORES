import logging
import typing
import warnings

import attrs
import numpy as np
import numpy.typing as npt
from scipy.interpolate import (  # type: ignore[import-untyped]
    PchipInterpolator,
    interp1d,
)
from typing_extensions import Self

from bores.blackoil.pvt.co2_storage import (
    build_co2_pressure_axis,
    build_co2_salinity_axis,
    build_co2_storage_tables,
)
from bores.blackoil.pvt.data import (
    PVTData,
    PVTDataSet,
    WaterVaporData,
    get_stb_to_volume_factor,
)
from bores.blackoil.pvt.live_oil import build_live_oil_branch_tables, interpolate_fvf_viscosity
from bores.blackoil.pvt.static import StaticPVT, load_density_records
from bores.blackoil.pvt.tables import PVTTables, clip_compressibility
from bores.constants import c
from bores.correlations import PropsSI
from bores.correlations.water import DUAN_SUN_TEMPERATURE_RANGE
from bores.deck.file import DeckFile
from bores.deck.phases import declares_phases, read_deck_phases
from bores.deck.precheck import find_missing
from bores.errors import ValidationError
from bores.precision import COMPUTE_DTYPE
from bores.reservoir.salinity import load_salinity
from bores.reservoir.temperature import (
    Temperature,
    TemperatureGradient,
    TemperatureSpec,
    TemperatureTable,
)
from bores.types import (
    Boolean,
    CellArray,
    FloatArray,
    FluidPhase,
    Integer,
    InterpolationMethod,
    Number,
    NumberArray,
    OneDimension,
    Phases,
    PVTExtrapolation,
    ThreeDimensions,
    TwoDimensions,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import get_conversion_factors, resolve_unit_conversion_table
from bores.validation import ValidationReport, validator

logger = logging.getLogger(__name__)

__all__ = [
    "OIL_PVT_KEYWORDS",
    "PVT",
    "build_co2_temperature_axis",
    "build_gas_data_from_pvdg",
    "build_gas_data_from_pvtg",
    "build_gas_data_from_pvtgw",
    "build_oil_data_from_pvcdo",
    "build_oil_data_from_pvco",
    "build_oil_data_from_pvdo",
    "build_oil_data_from_pvto",
    "build_water_data_from_pvtw",
    "build_water_vapor_data_from_pvtgw",
    "check_water_vapor_agrees_with_gas",
    "load_co2_storage_pvt_regions",
    "load_pvt_regions",
    "pvt_requirements",
]

OIL_PVT_KEYWORDS = ("PVTO", "PVCO", "PVDO", "PVCDO")
"""The deck keywords that define the oil PVT. A deck with an oil phase needs at least one."""

GAS_PVT_KEYWORDS = ("PVTG", "PVDG")
"""The deck keywords that define the gas PVT. A deck with a gas phase needs at least one."""


def pvt_requirements(phases: Phases) -> dict[str, typing.Any]:
    """
    Returns the PVT keywords a model with `phases` cannot do without.

    Only the phases the model has need tables, so a gas and water model needs no oil table. Gas
    that dissolves in the oil needs a table with a solution gas-oil ratio in it (`PVTO` or
    `PVCO`), oil that vaporizes into the gas needs `PVTG`, and water that vaporizes into it needs
    `PVTGW`, besides `PVTG` when the model has oil that vaporizes too. A CO2 storage deck computes its
    fluid properties and reads no PVT tables, so it needs none.

    :param phases: The phases the model has.
    :returns: Arguments for `bores.deck.precheck.find_missing` (`all_of` and `any_of`).
    """
    if phases.co2_storage:
        return {"all_of": (), "any_of": ()}
    all_of: list[str] = []
    any_of: list[tuple[str, ...]] = []
    if phases.oil:
        any_of.append(("PVTO", "PVCO") if phases.dissolved_gas_in_oil else OIL_PVT_KEYWORDS)
    if phases.gas:
        if phases.vaporized_water:
            any_of.append(("PVTGW",))
            if phases.oil and phases.vaporized_oil:
                any_of.append(("PVTG",))
        else:
            any_of.append(("PVTG",) if phases.vaporized_oil else GAS_PVT_KEYWORDS)
    if phases.water:
        all_of.append("PVTW")
    return {"all_of": tuple(all_of), "any_of": tuple(any_of)}


@attrs.frozen(slots=True)
class PVTRegion:
    """A collection of PVT tables and static properties for a single PVT region."""

    static: StaticPVT
    """Static PVT properties for this region (e.g. DENSITY, VISCOSITY)."""

    tables: PVTTables
    """Dynamic PVT tables for this region (e.g. PVTO, PVTG, PVTW)."""

    unit_system: UnitSystem
    """Unit system of the tables and static properties."""

    def __attrs_post_init__(self) -> None:
        if self.static.unit_system != self.unit_system:
            raise ValidationError(
                f"Static PVT unit system {self.static.unit_system} does not match "
                f"region unit system {self.unit_system}."
            )
        if self.tables.unit_system != self.unit_system:
            raise ValidationError(
                f"Tables unit system {self.tables.unit_system} does not match "
                f"region unit system {self.unit_system}."
            )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the region's tables.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        self.tables.validate(report=report)

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `PVTRegion` with all region tables converted to *target*.

        :param target: Target `UnitSystem`.
        :returns: New `PVTRegion` in *target* units.
        """
        table = resolve_unit_conversion_table(table)
        return attrs.evolve(
            self,
            static=self.static.convert(target, table=table),
            tables=self.tables.convert(target, table=table),
            unit_system=target,
        )


class PVT:
    """
    Multi-region PVT tables keyed by 1-based `PVTNUM` region index.

    A deck defines multiple PVT regions through the `PVTNUM` keyword. Each
    cell is assigned a region index and its PVT properties are evaluated from
    the corresponding `PVTTables` instance.

    Use `region(pvtnum)` to retrieve the tables and static properties for a given region, and
    `from_deck` to construct from a deck.

    Example:

    ```python
    pvt = PVT.from_deck(deck_file, temperature=200.0)
    region = pvt.region(pvtnum_array[cell_idx])
    bo = region.tables.oil.formation_volume_factor(p, t)
    ```
    """

    __slots__ = ("regions", "unit_system")

    def __init__(
        self,
        regions: dict[Integer, PVTRegion],
        *,
        unit_system: UnitSystem | None = None,
    ) -> None:
        """
        Builds a `PVT` from a pre-built regions dict.

        :param regions: Mapping from 1-based PVTNUM index to `PVTRegion`.
        :param unit_system: Expected unit system for all regions. If omitted,
            it is inferred from the first region and every other region is
            required to match it.
        :raises ValidationError: If *regions* is empty, or if any region's
            unit system does not match *unit_system* (explicit or inferred).
        """
        if not regions:
            raise ValidationError("`regions` must contain at least one entry.")

        expected_unit_system = unit_system or next(iter(regions.values())).unit_system
        mismatched = {
            pvtnum: region.unit_system
            for pvtnum, region in regions.items()
            if region.unit_system != expected_unit_system
        }
        if mismatched:
            raise ValidationError(
                f"All PVT regions must share `{expected_unit_system.value!r}` as "
                f"`{self.__class__.__name__}.unit_system`; mismatches "
                f"(pvtnum -> unit_system): "
                f"{ {k: v.value for k, v in mismatched.items()} }."
            )

        self.regions = regions
        self.unit_system = expected_unit_system

    @property
    def has_oil(self) -> Boolean:
        """Checks whether any region has an oil table, which is how a model with no declared phases shows it has oil."""
        return any(region.tables.oil is not None for region in self.regions.values())

    def infer_phases(self) -> Phases:
        """
        Works out the phases of a model from what its tables hold, for a case that declares none.

        A phase is there if any region has its table. Gas dissolves in the oil if an oil table
        holds an `Rs` above 0, oil vaporizes into the gas if a gas table holds an `Rv` above 0,
        and water vaporizes into it if a gas table holds water vapor. Gas dissolves in the water
        only where there is no oil and a gas table holds its solubility. `co2_storage` is never
        inferred, as the tables of CO2 and brine look like any others.

        :returns: The phases.
        """
        tables = [region.tables for region in self.regions.values()]
        oil = any(item.oil is not None for item in tables)
        water = any(item.water is not None for item in tables)
        gas = any(item.gas is not None for item in tables)
        gas_tables = [item.gas for item in tables if item.gas is not None]
        return Phases(
            oil=oil,
            water=water,
            gas=gas,
            dissolved_gas_in_oil=gas
            and any(item.oil is not None and item.oil.has_dissolved_gas for item in tables),
            vaporized_oil=oil and any(table.has_vaporized_oil for table in gas_tables),
            dissolved_gas_in_water=water
            and not oil
            and any(table.has_solubility_in_water for table in gas_tables),
            vaporized_water=water and any(table.has_vaporized_water for table in gas_tables),
        )

    def check_phases(self, phases: Phases) -> list[str]:
        """
        Lists what `phases` declares that the tables cannot provide. Declaring less than the
        tables hold is allowed.

        What gas does in water is not checked, and neither is anything a CO2 storage model
        computes rather than tabulates.

        :param phases: The phases declared for a model with these tables.
        :returns: One message per contradiction, each saying what to set. Empty if there is none.
        """
        problems: list[str] = []
        for name in ("oil", "water", "gas"):
            if not getattr(phases, name):
                continue
            for number, region in sorted(self.regions.items()):
                if getattr(region.tables, name) is None:
                    problems.append(
                        f"`phases.{name}` is True but PVT region {number} has no {name} table. "
                        f"Give it one, or set `{name}=False`."
                    )

        for flag, needed in (
            ("dissolved_gas_in_oil", ("oil", "gas")),
            ("vaporized_oil", ("oil", "gas")),
            ("dissolved_gas_in_water", ("water", "gas")),
            ("vaporized_water", ("water", "gas")),
        ):
            missing = [name for name in needed if not getattr(phases, name)]
            if getattr(phases, flag) and missing:
                problems.append(
                    f"`phases.{flag}` needs the {' and '.join(needed)} phases. Set "
                    f"{' and '.join(f'`{name}=True`' for name in missing)}, or `{flag}=False`."
                )

        if problems or phases.co2_storage:
            return problems

        inferred = self.infer_phases()
        for flag, table in (
            ("dissolved_gas_in_oil", "no oil table holds dissolved gas (`Rs`)"),
            ("vaporized_oil", "no gas table holds vaporized oil (`Rv`)"),
            ("vaporized_water", "no gas table holds water vapor (`Rvw`)"),
        ):
            if getattr(phases, flag) and not getattr(inferred, flag):
                problems.append(
                    f"`phases.{flag}` is True but {table}. Set `{flag}=False`, or give tables "
                    "that hold it."
                )
        return problems

    def region(self, pvtnum: Integer) -> PVTRegion:
        """
        Returns the `PVTRegion` for a given 1-based region index.

        :param pvtnum: 1-based PVT region index.
        :returns: `PVTRegion` for that region.
        :raises KeyError: If the region index does not exist.
        """
        region = self.regions.get(pvtnum)
        if region is None:
            available = sorted(self.regions.keys())
            raise KeyError(f"PVT region {pvtnum} not found. Available regions: {available}.")
        return region

    @property
    def n_regions(self) -> int:
        """Returns the number of PVT regions."""
        return len(self.regions)

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        temperature: Temperature | Number,
        interpolation_method: InterpolationMethod = "linear",
        validate: Boolean = True,
        warn_on_extrapolation: Boolean = False,
        phases: Phases | None = None,
        salinity: Number | CellArray | None = None,
        pressure_range: tuple[Number, Number] | None = None,
        pvt_extrapolation: PVTExtrapolation = "linear",
    ) -> Self:
        """
        Builds all PVT regions' tables from a parsed `DeckFile`.

        Detects which PVT keywords are present (`PVTO` > `PVCO` > `PVDO` > `PVCDO` for oil;
        `PVTG` > `PVDG` for gas; `PVTW` for water) and builds one `PVTRegion` per `PVTNUM` region.

        :param deck_file: Parsed `DeckFile` containing PROPS-section keywords.
        :param temperature: Reservoir temperature (°F) used for all regions,
            or a reservoir regional `Temperature` instance.
        :param interpolation_method: `"linear"` or `"cubic"`.
        :param validate: Run physical-consistency checks.
        :param warn_on_extrapolation: Log warnings on extrapolation.
        :param phases: The phases the model has, which decide the tables read and required (see
            `load_pvt_regions`). Read from the deck's `RUNSPEC` keywords if omitted.
        :param salinity: Brine salinity in ppm by weight of salt, used by a CO2 storage deck only.
            One value, or the salinity of each cell. The deck's `SALINITY` if omitted.
        :param pressure_range: Lowest and highest pressure in the deck's unit system that the
            tables of a CO2 storage deck cover. From the standard pressure to three times the
            highest `EQUIL` datum pressure if omitted.
        :param pvt_extrapolation: What the linear tables do outside their pressures, see
            `bores.types.PVTExtrapolation`. A CO2 storage deck's tables hold their end values.
        :returns: `PVT` keyed by 1-based PVTNUM index.
        """
        regions = load_pvt_regions(
            deck_file=deck_file,
            temperature=temperature
            if isinstance(temperature, Temperature)
            else Temperature(temperature, unit_system=UnitSystem.FIELD),
            interpolation_method=interpolation_method,
            validate=validate,
            warn_on_extrapolation=warn_on_extrapolation,
            phases=phases,
            salinity=salinity,
            pressure_range=pressure_range,
            pvt_extrapolation=pvt_extrapolation,
        )
        return cls(regions=regions)

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates every region.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for number, region in sorted(self.regions.items()):
            with report.scope(label=f"PVT region {number}"):
                region.validate(report=report)

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `PVT` with all region tables converted to *target*.

        :param target: Target `UnitSystem`.
        :returns: New `PVT` in *target* units.
        """
        table = resolve_unit_conversion_table(table)
        return self.__class__(
            regions={
                pvtnum: region.convert(target, table=table)
                for pvtnum, region in self.regions.items()
            }
        )

    def __getitem__(self, key: int) -> PVTRegion:
        return self.region(key)

    def __iter__(self) -> typing.Iterator[Integer]:
        return iter(self.regions)

    def __len__(self) -> int:
        return len(self.regions)

    def __contains__(self, key: object) -> bool:
        return key in self.regions

    def warn_accepted_outside(self) -> None:
        """
        Warns, once per table, of a table that is continued outside its pressures and that the
        last evaluation read there. See `PVTTable.warn_accepted_outside`.
        """
        for region in self.regions.values():
            tables = region.tables
            for table in (tables.oil, tables.gas, tables.water):
                if table is not None:
                    table.warn_accepted_outside()


def get_min_temperature_points(interpolation_method: InterpolationMethod) -> int:
    """Returns minimum temperature-axis length required by `PVTTable` for a given method."""
    return 4 if interpolation_method == "cubic" else 2


def ensure_strictly_increasing(values: npt.NDArray[typing.Any], min_points: int) -> npt.NDArray:
    """
    Deduplicates, sort, and pad *values* so the result is strictly increasing
    and has at least *min_points* entries (both required by `PVTTable`).

    Padding interpolates additional points between the existing extremes
    rather than fabricating unrelated ones, so the physical range of the
    axis is preserved.
    """
    values = np.unique(values.astype(COMPUTE_DTYPE, copy=False))
    if len(values) == 1:
        # Degenerate (isothermal) case - bracket it with a tiny symmetric span.
        min_value, max_value = values[0] - 1.0, values[0] + 1.0
        values = np.linspace(min_value, max_value, max(min_points, 2), dtype=COMPUTE_DTYPE)
    elif len(values) < min_points:
        # Preserve the real knots exactly; fill in between them to satisfy
        # the interpolator's minimum-point requirement.
        filler = np.linspace(values[0], values[-1], min_points, dtype=COMPUTE_DTYPE)
        values = np.unique(np.concatenate([values, filler])).astype(COMPUTE_DTYPE, copy=False)
    return values


def generate_temperature_axis(
    temperature: TemperatureSpec,
    *,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
    n_points: int | None = None,
    max_points: int = 25,
) -> npt.NDArray:
    """
    Builds a temperature axis appropriate to *temperature*'s spec type.

    Deck PVT tables are 2-D `(n_p, n_t)`. `PVTTable` requires the `n_t`
    axis to be strictly increasing, with at least 2 points for `"linear"`
    interpolation or 4 for `"cubic"`. This builds the smallest axis that
    faithfully represents each spec type while satisfying that constraint:

    - `Number` (scalar / isothermal): a tight symmetric bracket around the
      value. All property columns are broadcast identically across it
      (see `_broadcast_to_2d`), so extra points cost nothing and change
      nothing physically - they only exist to satisfy `PVTTable`.
    - `TemperatureGradient`: samples `gradient.at_depth(...)` across
      `depth_range` (the actual depth extent of the region's cells, when
      known) so the axis truly brackets the temperatures the region will
      see. Without a known depth extent, falls back to a minimal bracket
      around the reference temperature and warns, since the gradient's
      true range can't be determined.
    - `TemperatureTable`: uses the table's own (sorted, unique) temperature
      knots directly. This is the most faithful axis possible. It
      reproduces the table's actual breakpoints with zero extra
      interpolation error, rather than resampling onto an arbitrary grid.
      Very dense tables are downsampled to *max_points* (endpoints
      preserved) to keep the resulting PVT table size bounded.

    :param temperature: Reservoir temperature spec for this region.
    :param interpolation_method: `"linear"` or `"cubic"` - determines the
        minimum number of axis points required downstream.
    :param depth_range: Optional `(min_depth, max_depth)` of the cells this
        region covers, in the same length units as `temperature`. Only
        used for `TemperatureGradient`; ignored otherwise.
    :param n_points: Override the number of points to sample (gradient) or
        the target density (ignored for scalar/table, which use their own
        natural sizing). Defaults to a method-appropriate value.
    :param max_points: Cap on axis length for `TemperatureTable` downsampling.
    :returns: 1-D strictly increasing array, dtype *dtype*.
    """
    min_points = get_min_temperature_points(interpolation_method)

    if isinstance(temperature, TemperatureGradient):
        count = n_points or max(min_points, 8)
        if depth_range is not None:
            min_value, max_value = sorted((depth_range[0], depth_range[1]))
            if max_value <= min_value:
                max_value = min_value + 1.0
            depths = np.linspace(min_value, max_value, count, dtype=COMPUTE_DTYPE)
        else:
            warnings.warn(
                "`TemperatureGradient` without a `depth_range`. Falling back to a "
                "minimal bracket around the reference temperature. Pass the "
                "region's actual cell-depth extent for a physically accurate "
                "temperature axis.",
                UserWarning,
                stacklevel=3,
            )
            reference_depth = temperature.reference_depth
            depths = np.linspace(
                reference_depth - 1.0,
                reference_depth + 1.0,
                max(min_points, 2),
                dtype=COMPUTE_DTYPE,
            )
        temperatures = temperature.at_depth(depths).astype(COMPUTE_DTYPE, copy=False)  # type: ignore[arg-type]
        return ensure_strictly_increasing(temperatures, min_points)  # type: ignore[arg-type]

    if isinstance(temperature, TemperatureTable):
        knots = np.unique(temperature.temperatures.astype(COMPUTE_DTYPE, copy=False))
        if len(knots) > max_points:
            # Downsample onto an evenly spaced grid spanning the same range;
            # endpoints (and thus the full physical range) are preserved.
            knots = np.linspace(knots[0], knots[-1], max_points, dtype=COMPUTE_DTYPE)
        return ensure_strictly_increasing(knots, min_points)

    # Scalar Number - unchanged behavior, generalized to respect min_points.
    count = n_points or min_points
    return np.linspace(temperature - 1.0, temperature + 1.0, max(count, 2), dtype=COMPUTE_DTYPE)


def _broadcast_to_2d(values_1d: npt.NDArray, n_t: int = 2) -> npt.NDArray:
    """
    Broadcasts a 1-D array of shape `(n_p,)` to 2-D shape `(n_p, n_t)`.

    Used to satisfy the `(n_p, n_t)` shape requirement of `PVTTable`
    when deck data contains only a pressure axis (isothermal tables).

    :param values_1d: 1-D array of shape `(n_p,)`.
    :param n_t: Number of temperature knots (usually 2 for degenerate axis).
    :returns: 2-D array of shape `(n_p, n_t)`.
    """
    return np.tile(values_1d[:, np.newaxis], (1, n_t)).astype(values_1d.dtype, copy=False)


def compute_fvf_compressibility(
    pressures: FloatArray[OneDimension],
    fvf_2d: FloatArray[TwoDimensions],
) -> FloatArray[TwoDimensions]:
    """
    Returns compressibility `-(1/B)·(∂B/∂P)` of a formation volume factor table, from the PCHIP
    derivative of `B` along pressure.

    :param pressures: Pressure of each row, shape `(n_pressures,)`.
    :param fvf_2d: Formation volume factor, shape `(n_pressures, n_temperatures)`.
    :returns: Compressibility with the shape of `fvf_2d`.
    """
    derivative = PchipInterpolator(pressures, fvf_2d, axis=0).derivative(1)(pressures)
    return typing.cast(
        "FloatArray[TwoDimensions]",
        (-(1.0 / fvf_2d) * derivative).astype(COMPUTE_DTYPE, copy=False),
    )


def build_oil_data_from_pvto(
    pvto_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds oil `PVTData` from a parsed `PVTO` record set.

    `PVTO` format: Rs is the outer key; each Rs group contains rows of
    `(pressure, bo, viscosity)` ordered by ascending pressure. The first
    row in each Rs group is the saturated row at bubble-point pressure;
    subsequent rows at higher pressure are the undersaturated branch.

    The builder:

    1. Extracts the saturated branch `(Pb(Rs), Bo_sat(Rs), μo_sat(Rs))`.
    2. Builds a pressure grid from the union of all bubble-point pressures, every tabulated
       row pressure and an extension to the maximum undersaturated pressure seen.
    3. Evaluates every Rs group's own branch on that grid (linearly extrapolated beyond its
       rows) into the 3-D `undersaturated_formation_volume_factor_table` and
       `undersaturated_viscosity_table`, shape `(n_p, n_t, n_rs)`. Oil whose Rs lies between
       two groups blends their branches linearly in Rs, each read as far above its own bubble
       point as the oil is above its own.
    4. Builds the 2-D saturated tables along the bubble curve: `Bo`, `μo` and `Rs` interpolated
       across the `(Pb, saturated value)` nodes up to the highest bubble point, and the
       highest-Rs branch above it.
    5. Derives the density table using `ρo = (ρo,SC + Rs·ρg,SC / f) / Bo`
       when reference densities are available.
    6. Derives compressibility from `co = -(1/Bo)·(∂Bo/∂P)` along the saturated curve.

    :param pvto_records: List of row dicts from the parsed `PVTO` keyword.
        Each dict has keys `"solution_gor"`, `"pressure"`, `"fvf"`, `"viscosity"`.
    :param density_record: `DENSITY` record dict with `"oil"` and `"gas"` keys
        (lbm/ft³ at standard conditions).
    :param temperature: Reservoir temperature.
    :returns: `PVTData` for the oil phase.
    """
    # A FIELD deck gives Rs in Mscf/STB (see PVTO's deck docs);
    # internally we standardize on SCF/STB, matching the `gas_oil_ratio`
    # convention `get_conversion_factors` assumes. METRIC/LAB decks already
    # report Rs in the internally-expected units (sm³/sm³ / scc/scc), so no
    # rescale is needed there.
    mscf_to_scf = c.MSCF_TO_SCF if unit_system == UnitSystem.FIELD else 1.0

    temperatures = generate_temperature_axis(
        temperature,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )
    n_t = len(temperatures)

    # Group records by Rs value. Rows are copied so the deck's own records are never
    # rescaled in place (a second load of the same deck would otherwise rescale twice).
    solution_gor_to_rows: dict[float, list[dict]] = {}
    for record in pvto_records:
        row = {**record, "solution_gor": record["solution_gor"] * mscf_to_scf}
        solution_gor_to_rows.setdefault(row["solution_gor"], []).append(row)

    if len(solution_gor_to_rows) < 2:
        raise ValidationError(
            f"`PVTO` table requires at least 2 Rs values; got {len(solution_gor_to_rows)}."
        )

    solution_gor_keys = sorted(solution_gor_to_rows.keys())
    rows_by_solution_gor = {
        key: sorted(solution_gor_to_rows[key], key=lambda row: row["pressure"])
        for key in solution_gor_keys
    }
    solution_gor_values = np.array(solution_gor_keys, dtype=COMPUTE_DTYPE)
    n_rs = len(solution_gor_values)

    # Saturated branch: lowest-pressure row in each Rs group = bubble point
    bubble_point_pressure_values = np.empty(n_rs, dtype=COMPUTE_DTYPE)
    saturated_oil_fvf = np.empty(n_rs, dtype=COMPUTE_DTYPE)
    saturated_oil_viscosity = np.empty(n_rs, dtype=COMPUTE_DTYPE)

    for i, solution_gor_key in enumerate(solution_gor_keys):
        rows = rows_by_solution_gor[solution_gor_key]
        saturated_row = rows[0]
        bubble_point_pressure_values[i] = saturated_row["pressure"]
        saturated_oil_fvf[i] = saturated_row["fvf"]
        saturated_oil_viscosity[i] = saturated_row["viscosity"]

    # Pressure grid: every bubble-point pressure, every tabulated row pressure (so each Rs
    # group's own branch is reproduced exactly by linear interpolation on the grid), and an
    # extension from the highest Pb to the maximum pressure seen. The branches are still
    # evaluated one group at a time (see `build_live_oil_branch_tables`), never merged.
    max_pressure = max(
        float(row["pressure"]) for rows in solution_gor_to_rows.values() for row in rows
    )
    extension = np.linspace(
        float(bubble_point_pressure_values[-1]),
        max_pressure,
        max(10, n_rs),
        dtype=COMPUTE_DTYPE,
    )
    row_pressures = np.array(
        [row["pressure"] for rows in solution_gor_to_rows.values() for row in rows],
        dtype=COMPUTE_DTYPE,
    )
    pressures = np.unique(
        np.concatenate([bubble_point_pressure_values, row_pressures, extension])
    ).astype(COMPUTE_DTYPE)

    # Reference undersaturated branch: most decks only attach an
    # undersaturated (>1 row) branch to the highest Rs value - all other Rs
    # groups have just their single saturated point. A group with a single
    # pressure point has no slope to interpolate at all (feeding scipy a
    # length-1 x-array degenerates to a 0/0 divide -> NaN, which then blows
    # up the PCHIP derivative below with "y must contain only finite
    # values"). We borrow the ΔBo(ΔP) and viscosity-ratio(ΔP) behavior from
    # whichever Rs group actually has an undersaturated branch ("most rows"
    # is used as a robust proxy for "the one with undersaturated data" in
    # case a deck attaches it somewhere other than the top Rs) and apply it
    # relative to each single-row group's own saturated point.
    reference_key = max(solution_gor_keys, key=lambda k: len(solution_gor_to_rows[k]))
    reference_rows = rows_by_solution_gor[reference_key]
    if len(reference_rows) < 2:
        raise ValidationError(
            "`PVTO` table has no Rs group with an undersaturated (>1 row) "
            "branch; cannot extrapolate undersaturated properties for the "
            "single-row Rs groups."
        )

    reference_pressure_array = np.array(
        [row["pressure"] for row in reference_rows], dtype=COMPUTE_DTYPE
    )
    reference_oil_fvf_array = np.array([row["fvf"] for row in reference_rows], dtype=COMPUTE_DTYPE)
    reference_viscosity_array = np.array(
        [row["viscosity"] for row in reference_rows], dtype=COMPUTE_DTYPE
    )
    reference_delta_pressure = reference_pressure_array - reference_pressure_array[0]
    reference_delta_oil_fvf = reference_oil_fvf_array - reference_oil_fvf_array[0]
    reference_viscosity_ratio = reference_viscosity_array / reference_viscosity_array[0]

    # ΔBo(ΔP) and viscosity-ratio(ΔP) relative to the reference branch's own
    # saturated point, so they can be applied to any other Rs group's
    # saturated point regardless of its own pressure scale.
    delta_oil_fvf_of_dp = interp1d(
        reference_delta_pressure,
        reference_delta_oil_fvf,
        kind="linear",
        bounds_error=False,
        fill_value=(reference_delta_oil_fvf[0], reference_delta_oil_fvf[-1]),
    )
    viscosity_ratio_of_dp = interp1d(
        reference_delta_pressure,
        reference_viscosity_ratio,
        kind="linear",
        bounds_error=False,
        fill_value=(reference_viscosity_ratio[0], reference_viscosity_ratio[-1]),
    )

    # Per-Rs branches (saturated point + undersaturated rows), kept as arrays
    group_pressures: list[npt.NDArray] = []
    group_fvf: list[npt.NDArray] = []
    group_viscosity: list[npt.NDArray] = []

    for solution_gor_key in solution_gor_keys:
        rows = rows_by_solution_gor[solution_gor_key]
        pressure_array = np.array([row["pressure"] for row in rows], dtype=COMPUTE_DTYPE)
        oil_fvf_array = np.array([row["fvf"] for row in rows], dtype=COMPUTE_DTYPE)
        oil_viscosity_array = np.array([row["viscosity"] for row in rows], dtype=COMPUTE_DTYPE)

        if len(rows) < 2:
            # No explicit undersaturated branch for this Rs value, so borrow
            # the reference branch's ΔBo(ΔP) / viscosity-ratio(ΔP) and apply
            # them relative to this group's own saturated point, so this
            # group also ends up with >= 2 monotonically increasing
            # pressure points for interp1d/PCHIP.
            extra_dp = reference_delta_pressure[reference_delta_pressure > 0]
            if len(extra_dp) == 0:
                extra_dp = np.array([1.0], dtype=COMPUTE_DTYPE)
            extra_pressures = pressure_array[0] + extra_dp
            extra_oil_fvf = oil_fvf_array[0] + delta_oil_fvf_of_dp(extra_dp)
            extra_viscosity = oil_viscosity_array[0] * viscosity_ratio_of_dp(extra_dp)

            pressure_array = np.concatenate([pressure_array, extra_pressures])
            oil_fvf_array = np.concatenate([oil_fvf_array, extra_oil_fvf])
            oil_viscosity_array = np.concatenate([oil_viscosity_array, extra_viscosity])
            order = np.argsort(pressure_array)
            pressure_array = pressure_array[order]
            oil_fvf_array = oil_fvf_array[order]
            oil_viscosity_array = oil_viscosity_array[order]

        group_pressures.append(pressure_array)
        group_fvf.append(oil_fvf_array)
        group_viscosity.append(oil_viscosity_array)

    # Rs(P) on the saturated branch via inverse of Pb(Rs).
    # Pb must be monotonically increasing with Rs for a well-formed `PVTO` table.
    # If not strictly monotone, we clip safely.
    if not np.all(np.diff(bubble_point_pressure_values) > 0):
        warnings.warn(
            "`PVTO` bubble-point pressures are not strictly increasing with Rs. "
            "Rs(P) inversion may be inaccurate for some pressure values.",
            UserWarning,
            stacklevel=4,
        )

    # Saturated envelope along the bubble curve, and every Rs group's own branch on the grid
    (
        envelope_fvf,
        envelope_viscosity,
        envelope_solution_gor,
        branch_fvf,
        branch_viscosity,
    ) = build_live_oil_branch_tables(
        rs_nodes=solution_gor_values,
        group_pressures=group_pressures,
        group_fvf=group_fvf,
        group_viscosity=group_viscosity,
        pressures=pressures,
    )
    oil_fvf_2d = _broadcast_to_2d(envelope_fvf.astype(COMPUTE_DTYPE, copy=False), n_t)
    oil_viscosity_2d = _broadcast_to_2d(envelope_viscosity.astype(COMPUTE_DTYPE, copy=False), n_t)
    solution_gor_2d = _broadcast_to_2d(
        envelope_solution_gor.astype(COMPUTE_DTYPE, copy=False), n_t
    )
    # Undersaturated branches (one per Rs); isothermal, so broadcast over the temperature axis
    undersaturated_fvf_3d = np.repeat(branch_fvf[:, np.newaxis, :], n_t, axis=1).astype(
        COMPUTE_DTYPE, copy=False
    )
    undersaturated_viscosity_3d = np.repeat(
        branch_viscosity[:, np.newaxis, :], n_t, axis=1
    ).astype(COMPUTE_DTYPE, copy=False)

    # Bubble-point table: Pb(Rs, T) - 2-D, one Pb per Rs per temperature
    bubble_point_pressure_2d = np.tile(
        bubble_point_pressure_values[:, np.newaxis], (1, n_t)
    ).astype(COMPUTE_DTYPE, copy=False)

    # Resolve reference densities: pvt takes precedence over `DENSITY` record
    stock_tank_oil_density: Number | None = None
    stock_tank_gas_density: Number | None = None
    if density_record is not None:
        stock_tank_oil_density = density_record.get("oil")
        stock_tank_gas_density = density_record.get("gas")

    # Density: ρo = (ρo,SC + Rs·ρg,SC / f) / Bo, with f = ft³/STB in FIELD units (1 otherwise)
    oil_density_2d: npt.NDArray | None = None
    if stock_tank_oil_density is not None and stock_tank_gas_density is not None:
        stb_to_volume = get_stb_to_volume_factor(unit_system)
        oil_density_2d = (
            (stock_tank_oil_density + solution_gor_2d * stock_tank_gas_density / stb_to_volume)
            / oil_fvf_2d
        ).astype(COMPUTE_DTYPE, copy=False)

    # Compressibility: co = -(1/Bo)·(∂Bo/∂P) via PCHIP derivative
    oil_compressibility_2d = compute_fvf_compressibility(pressures, oil_fvf_2d)  # type: ignore[arg-type]
    # Compressibility must be non-negative; clamp to physical range
    clip_compressibility(
        oil_compressibility_2d,
        unit_system=unit_system,
        context="`PVTO` oil compressibility",
    )
    return PVTData(
        phase=FluidPhase.OIL,
        pressures=typing.cast("FloatArray[OneDimension]", pressures),
        temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
        bubble_point_pressures=typing.cast("FloatArray[TwoDimensions]", bubble_point_pressure_2d),
        solution_gas_to_oil_ratios=typing.cast("FloatArray[OneDimension]", solution_gor_values),
        formation_volume_factor_table=typing.cast("FloatArray[TwoDimensions]", oil_fvf_2d),
        viscosity_table=typing.cast("FloatArray[TwoDimensions]", oil_viscosity_2d),
        undersaturated_formation_volume_factor_table=typing.cast(
            "FloatArray[ThreeDimensions]", undersaturated_fvf_3d
        ),
        undersaturated_viscosity_table=typing.cast(
            "FloatArray[ThreeDimensions]", undersaturated_viscosity_3d
        ),
        solution_gor_table=typing.cast("FloatArray[TwoDimensions]", solution_gor_2d),
        density_table=typing.cast("FloatArray[TwoDimensions]", oil_density_2d)
        if oil_density_2d is not None
        else None,
        compressibility_table=typing.cast("FloatArray[TwoDimensions]", oil_compressibility_2d),
        unit_system=unit_system,
    )


def build_oil_data_from_pvdo(
    pvdo_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds dead-oil `PVTData` from a parsed `PVDO` record set.

    `PVDO` format: single table of `(pressure, bo, viscosity)` rows for
    dead oil (Rs = 0 everywhere). No bubble-point switching is required
    since dead oil has no dissolved gas.

    :param pvdo_records: List of row dicts with keys `"pressure"`, `"fvf"`,
        `"viscosity"`.
    :param density_record: `DENSITY` record; `"oil"` key used for ρo,SC.
    :param temperature: Reservoir temperature.
    :returns: `PVTData` for the oil phase.
    """
    temperatures = generate_temperature_axis(
        temperature,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )
    n_t = len(temperatures)

    rows = sorted(pvdo_records, key=lambda row: row["pressure"])
    if len(rows) < 2:
        raise ValidationError(f"`PVDO` table requires at least 2 rows; got {len(rows)}.")

    pressures = np.array([row["pressure"] for row in rows], dtype=COMPUTE_DTYPE)
    oil_fvf_1d = np.array([row["fvf"] for row in rows], dtype=COMPUTE_DTYPE)
    oil_viscosity_1d = np.array([row["viscosity"] for row in rows], dtype=COMPUTE_DTYPE)
    n_p = len(pressures)

    if not np.all(np.diff(pressures) > 0):
        raise ValidationError("`PVDO` pressures must be strictly increasing.")
    if np.any(oil_fvf_1d <= 0):
        raise ValidationError("`PVDO` Bo values must be positive.")
    if np.any(oil_viscosity_1d <= 0):
        raise ValidationError("`PVDO` viscosity values must be positive.")

    oil_fvf_2d = _broadcast_to_2d(oil_fvf_1d, n_t)
    oil_viscosity_2d = _broadcast_to_2d(oil_viscosity_1d, n_t)
    # Dead oil: Rs = 0 everywhere
    solution_gor_2d = np.zeros((n_p, n_t), dtype=COMPUTE_DTYPE)

    stock_tank_oil_density: Number | None = None
    if density_record is not None:
        stock_tank_oil_density = density_record.get("oil")

    # Density: ρo = ρo,SC / Bo (dead oil - Rs = 0)
    oil_density_2d: npt.NDArray | None = None
    if stock_tank_oil_density is not None:
        oil_density_2d = (stock_tank_oil_density / oil_fvf_2d).astype(COMPUTE_DTYPE, copy=False)

    # Compressibility: co = -(1/Bo)·(∂Bo/∂P)
    oil_compressibility_2d = compute_fvf_compressibility(pressures, oil_fvf_2d)  # type: ignore[arg-type]
    clip_compressibility(
        oil_compressibility_2d,
        unit_system=unit_system,
        context="`PVDO` oil compressibility",
    )

    return PVTData(
        phase=FluidPhase.OIL,
        pressures=typing.cast("FloatArray[OneDimension]", pressures),
        temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
        formation_volume_factor_table=typing.cast("FloatArray[TwoDimensions]", oil_fvf_2d),
        viscosity_table=typing.cast("FloatArray[TwoDimensions]", oil_viscosity_2d),
        solution_gor_table=typing.cast("FloatArray[TwoDimensions]", solution_gor_2d),
        density_table=typing.cast("FloatArray[TwoDimensions]", oil_density_2d)
        if oil_density_2d is not None
        else None,
        compressibility_table=typing.cast("FloatArray[TwoDimensions]", oil_compressibility_2d),
        unit_system=unit_system,
    )


def build_analytic_pressure_axis(
    *,
    reference_pressure: Number,
    unit_system: UnitSystem,
    n_points: int,
    lower_fraction: Number,
    upper_multiple: Number,
) -> FloatArray[OneDimension]:
    """
    Builds the pressure grid of a table evaluated from an analytic `PVTW` or `PVCDO` record.

    The grid runs from `lower_fraction` of the reference pressure up to the larger of
    `upper_multiple` times it and `c.ANALYTIC_PVT_MAX_PRESSURE`, so it covers the pressures a
    reservoir reaches however low the record's reference pressure is. Where that starts above
    standard pressure, one more point at standard pressure comes first, so a well or a cell
    drawn far down still reads the formula and not a held end value.

    :param reference_pressure: Reference pressure of the record.
    :param unit_system: Unit system of the record.
    :param n_points: Number of grid points.
    :param lower_fraction: Lowest pressure as a fraction of the reference pressure.
    :param upper_multiple: Highest pressure as a multiple of the reference pressure, when that
        is higher than the fixed ceiling.
    :returns: Strictly increasing pressures, `n_points` of them and one more where standard
        pressure is added below.
    """
    to_unit_system = get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
    ceiling = c.ANALYTIC_PVT_MAX_PRESSURE * to_unit_system
    standard = c.STANDARD_PRESSURE_PSI * to_unit_system
    lowest = max(0.0, lower_fraction * reference_pressure)
    highest = max(upper_multiple * reference_pressure, ceiling)
    axis = np.linspace(lowest, highest, n_points, dtype=COMPUTE_DTYPE)
    if lowest > standard:
        axis = np.concatenate((np.asarray([standard], dtype=axis.dtype), axis))
    return axis  # type: ignore[return-value]


def build_oil_data_from_pvcdo(
    pvcdo_record: dict[str, Number],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    n_pressure_points: int = 100,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds dead-oil `PVTData` from a `PVCDO` analytical record.

    The record holds `(reference_pressure, fvf, compressibility, viscosity, viscosibility)`:
    oil without dissolved gas, with constant compressibility `co` and viscosibility `cv`.
    Like `PVTW` for water, `Bo(P)` and `μo(P)` are evaluated
    with the second-order series on a synthetic pressure grid and handed to
    `build_oil_data_from_pvdo`. With `X = co · (P - P_ref)` and `Y = (co - cv) · (P - P_ref)`:

    - `Bo(P) = Bo_ref / (1 + X + X²/2)`
    - `μo(P) = μo_ref · (1 + X + X²/2) / (1 + Y + Y²/2)`

    The pressure grid spans `[P_ref/5, P_ref x 5]`.

    :param pvcdo_record: Dict with keys `"reference_pressure"`, `"fvf"`, `"compressibility"`,
        `"viscosity"`, and optionally `"viscosibility"` (default 0).
    :param density_record: `DENSITY` record; `"oil"` key used for ρo,SC.
    :param temperature: Reservoir temperature.
    :param n_pressure_points: Points in the synthetic pressure grid.
    :returns: `PVTData` for the oil phase.
    """
    reference_pressure = pvcdo_record["reference_pressure"]
    reference_oil_fvf = pvcdo_record["fvf"]
    oil_compressibility = pvcdo_record["compressibility"]
    reference_viscosity = pvcdo_record["viscosity"]
    oil_viscosibility = pvcdo_record.get("viscosibility", 0.0)

    if reference_oil_fvf <= 0:
        raise ValidationError("`PVCDO` Bo must be positive.")
    if oil_compressibility < 0:
        raise ValidationError("`PVCDO` co (compressibility) must be non-negative.")
    if reference_viscosity <= 0:
        raise ValidationError("`PVCDO` viscosity must be positive.")

    pressures = build_analytic_pressure_axis(
        reference_pressure=reference_pressure,
        unit_system=unit_system,
        n_points=n_pressure_points,
        lower_fraction=0.2,
        upper_multiple=5.0,
    )
    delta_p = pressures - reference_pressure
    x = oil_compressibility * delta_p
    y = (oil_compressibility - oil_viscosibility) * delta_p
    series_x = 1.0 + x + 0.5 * x * x
    oil_fvf = reference_oil_fvf / series_x
    oil_viscosity = reference_viscosity * series_x / (1.0 + y + 0.5 * y * y)
    synthetic_rows = [
        {"pressure": pressure, "fvf": fvf, "viscosity": viscosity}
        for pressure, fvf, viscosity in zip(pressures, oil_fvf, oil_viscosity, strict=False)
    ]
    return build_oil_data_from_pvdo(
        pvdo_records=synthetic_rows,
        density_record=density_record,
        temperature=temperature,
        unit_system=unit_system,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )


def build_oil_data_from_pvco(
    pvco_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    n_undersaturated_points: int = 10,
    pressure_span_factor: Number | None = None,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds live-oil `PVTData` from a parsed `PVCO` record set.

    `PVCO` format: one row per bubble point, `(bubble_point_pressure, solution_gor, fvf,
    viscosity, compressibility, viscosibility)`. Each row is a saturated state. The undersaturated
    branch at that Rs follows from the row's own compressibility `co` and viscosibility `cv`, with
    The second-order series (as for `PVTW` / `PVCDO`). With `X = co · (P - Pb)` and
    `Y = (co - cv) · (P - Pb)`:

    - `Bo(P) = Bob / (1 + X + X²/2)`
    - `μo(P) = μob · (1 + X + X²/2) / (1 + Y + Y²/2)`

    Every row is expanded into the equivalent `PVTO` group (the saturated point plus
    `n_undersaturated_points` points up to `pressure_span_factor x` the highest bubble point) and
    handed to `build_oil_data_from_pvto`, so the saturated envelope, bubble-point table and
    derived tables are built exactly as for `PVTO`.

    :param pvco_records: List of row dicts with keys `"bubble_point_pressure"`, `"solution_gor"`,
        `"fvf"`, `"viscosity"`, `"compressibility"` and optionally `"viscosibility"` (default 0).
        `"solution_gor"` is in deck units (Mscf/stb under FIELD), like `PVTO`.
    :param density_record: `DENSITY` record dict with `"oil"` and `"gas"` keys.
    :param temperature: Reservoir temperature.
    :param n_undersaturated_points: Undersaturated pressure points generated per bubble point.
    :param pressure_span_factor: The undersaturated branches extend to this multiple of the
        highest bubble-point pressure. Defaults to the `PVCO_PRESSURE_SPAN_FACTOR` constant.
    :returns: `PVTData` for the oil phase.
    """
    if pressure_span_factor is None:
        pressure_span_factor = c.PVCO_PRESSURE_SPAN_FACTOR
    if len(pvco_records) < 2:
        raise ValidationError(
            f"`PVCO` table requires at least 2 rows (bubble points); got {len(pvco_records)}."
        )

    rows = sorted(pvco_records, key=lambda row: row["bubble_point_pressure"])
    maximum_pressure = pressure_span_factor * rows[-1]["bubble_point_pressure"]
    synthetic_rows: list[dict[str, typing.Any]] = []
    for row in rows:
        bubble_point_pressure = row["bubble_point_pressure"]
        bubble_point_fvf = row["fvf"]
        bubble_point_viscosity = row["viscosity"]
        oil_compressibility = row["compressibility"]
        oil_viscosibility = row.get("viscosibility", 0.0)

        if bubble_point_pressure <= 0:
            raise ValidationError("`PVCO` bubble-point pressures must be positive.")
        if bubble_point_fvf <= 0:
            raise ValidationError("`PVCO` Bo values must be positive.")
        if oil_compressibility < 0:
            raise ValidationError("`PVCO` co (compressibility) values must be non-negative.")
        if bubble_point_viscosity <= 0:
            raise ValidationError("`PVCO` viscosity values must be positive.")

        pressures = np.linspace(bubble_point_pressure, maximum_pressure, n_undersaturated_points)
        delta_p = pressures - bubble_point_pressure
        x = oil_compressibility * delta_p
        y = (oil_compressibility - oil_viscosibility) * delta_p
        series_x = 1.0 + x + 0.5 * x * x
        oil_fvf = bubble_point_fvf / series_x
        oil_viscosity = bubble_point_viscosity * series_x / (1.0 + y + 0.5 * y * y)
        synthetic_rows.extend(
            {
                "solution_gor": row["solution_gor"],
                "pressure": pressure,
                "fvf": fvf,
                "viscosity": viscosity,
            }
            for pressure, fvf, viscosity in zip(pressures, oil_fvf, oil_viscosity, strict=False)
        )

    return build_oil_data_from_pvto(
        pvto_records=synthetic_rows,
        density_record=density_record,
        temperature=temperature,
        unit_system=unit_system,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )


def build_gas_data_from_pvdg(
    pvdg_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds dry-gas `PVTData` from a parsed `PVDG` record set.

    `PVDG` format: single table of `(pressure, bg, viscosity)` rows.
    A FIELD deck stores Bg in rb/Mscf; this builder converts to ft³/SCF:
    `Bg_ft3_scf = Bg_rb_Mscf x 5.615 / 1000`.

    :param pvdg_records: List of row dicts with keys `"pressure"`, `"fvf"`,
        `"viscosity"`.
    :param density_record: `DENSITY` record; `"gas"` key used for ρg,SC.
    :param temperature: Reservoir temperature.
    :returns: `PVTData` for the gas phase.
    """
    temperatures = generate_temperature_axis(
        temperature,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )
    n_t = len(temperatures)

    rows = sorted(pvdg_records, key=lambda row: row["pressure"])
    if len(rows) < 2:
        raise ValidationError(f"`PVDG` table requires at least 2 rows; got {len(rows)}.")

    pressures = np.array([row["pressure"] for row in rows], dtype=COMPUTE_DTYPE)
    # A deck gives Bg in rb/Mscf under FIELD units only; METRIC/LAB decks
    # already report Bg in rm³/sm³ / rcc/scc, matching our internal `gas_fvf`
    # convention, so the rescale only applies to FIELD.
    bbl_to_ft3 = c.BARRELS_TO_CUBIC_FEET if unit_system == UnitSystem.FIELD else 1.0
    mscf_to_scf = c.MSCF_TO_SCF if unit_system == UnitSystem.FIELD else 1.0
    gas_fvf_1d = np.array(
        [row["fvf"] * bbl_to_ft3 / mscf_to_scf for row in rows], dtype=COMPUTE_DTYPE
    )
    gas_viscosity_1d = np.array([row["viscosity"] for row in rows], dtype=COMPUTE_DTYPE)

    if not np.all(np.diff(pressures) > 0):
        raise ValidationError("`PVDG` pressures must be strictly increasing.")
    if np.any(gas_fvf_1d <= 0):
        raise ValidationError("`PVDG` Bg values must be positive.")
    if np.any(gas_viscosity_1d <= 0):
        raise ValidationError("`PVDG` viscosity values must be positive.")

    gas_fvf_2d = _broadcast_to_2d(gas_fvf_1d, n_t)
    gas_viscosity_2d = _broadcast_to_2d(gas_viscosity_1d, n_t)

    stock_tank_gas_density: Number | None = None
    if density_record is not None:
        stock_tank_gas_density = density_record.get("gas")

    # Density: ρg = ρg,SC / Bg
    gas_density_2d: npt.NDArray | None = None
    if stock_tank_gas_density is not None:
        gas_density_2d = (stock_tank_gas_density / gas_fvf_2d).astype(COMPUTE_DTYPE, copy=False)

    # Compressibility: cg ≈ -(1/Bg)·(∂Bg/∂P)
    gas_compressibility_2d = compute_fvf_compressibility(pressures, gas_fvf_2d)  # type: ignore[arg-type]
    clip_compressibility(
        gas_compressibility_2d,
        unit_system=unit_system,
        pressure=pressures[:, np.newaxis],
        context="`PVDG` gas compressibility",
    )

    return PVTData(
        phase=FluidPhase.GAS,
        pressures=typing.cast("FloatArray[OneDimension]", pressures),
        temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
        formation_volume_factor_table=typing.cast("FloatArray[TwoDimensions]", gas_fvf_2d),
        viscosity_table=typing.cast("FloatArray[TwoDimensions]", gas_viscosity_2d),
        density_table=typing.cast("FloatArray[TwoDimensions]", gas_density_2d)
        if gas_density_2d is not None
        else None,
        compressibility_table=typing.cast("FloatArray[TwoDimensions]", gas_compressibility_2d),
        unit_system=unit_system,
    )


def borrow_undersaturated_gas_branches(
    group_rv: typing.Sequence[npt.NDArray[np.floating]],
    group_fvf: typing.Sequence[npt.NDArray[np.floating]],
    group_viscosity: typing.Sequence[npt.NDArray[np.floating]],
) -> tuple[
    list[npt.NDArray[np.floating]],
    list[npt.NDArray[np.floating]],
    list[npt.NDArray[np.floating]],
]:
    """
    Gives every `PVTG` pressure group that holds its dew-point row alone the undersaturated branch
    of another group.

    The donor is the next group up in pressure that has undersaturated rows, or the closest one
    below when there is none above. Its rows keep their distance in `Rv` from the dew-point row,
    and its formation volume factor and viscosity are scaled to the receiving group's dew-point
    values, so the relative change along the branch is the donor's. This is how the keyword
    documents such a group. A shifted `Rv` may be negative: that row only sets the slope down to
    `Rv = 0`.

    :param group_rv: Per-group `Rv`, each strictly increasing, the dew-point row last.
    :param group_fvf: Per-group gas formation volume factor at those `Rv`.
    :param group_viscosity: Per-group gas viscosity at those `Rv`.
    :returns: `(group_rv, group_fvf, group_viscosity)` with the borrowed branches. Groups with
        several rows are returned as given, and so is every group when none has a branch.
    """
    rv, fvf, viscosity = list(group_rv), list(group_fvf), list(group_viscosity)
    donors = [k for k, group in enumerate(group_rv) if len(group) > 1]
    if not donors:
        return rv, fvf, viscosity

    for k, group in enumerate(group_rv):
        if len(group) > 1:
            continue
        donor = next((d for d in donors if d > k), donors[-1])
        rv[k] = group[0] + (group_rv[donor] - group_rv[donor][-1])
        fvf[k] = group_fvf[k][0] * (group_fvf[donor] / group_fvf[donor][-1])
        viscosity[k] = group_viscosity[k][0] * (
            group_viscosity[donor] / group_viscosity[donor][-1]
        )
    return rv, fvf, viscosity


def build_gas_data_from_pvtg(
    pvtg_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds wet-gas `PVTData` from a parsed `PVTG` record set.

    `PVTG` format: pressure is the outer key; each pressure group contains
    rows of `(rv, bg, viscosity)` ordered by ascending Rv. The row with the largest Rv
    in each group is the saturated (dew-point) state at that pressure.

    The returned data keeps the Rv axis in its own field, `vaporized_oil_ratios`, separate from
    `temperatures` (the tables are isothermal, so they are broadcast over the temperature axis):

    - Undersaturated gas: `undersaturated_formation_volume_factor_table` and
      `undersaturated_viscosity_table`, shape `(n_p, n_t, n_rv)`. All Rv values from all
      pressure groups are unioned into the common Rv grid; each group is linearly
      interpolated onto it from its own rows, its end slopes continued beyond its Rv range. A
      group with its dew-point row alone takes the shape of the next group that has more.
    - Saturated gas (on the dew curve): the 2-D `formation_volume_factor_table`,
      `viscosity_table`, `density_table` and `compressibility_table`, evaluated at each
      pressure's largest Rv, plus `vaporized_oil_ratio_table` (that Rv, Rv_sat(P)).
    - `dew_point_pressures`: Pdew(Rv, T), the inverse of Rv_sat(P), shape `(n_rv, n_t)`.

    :param pvtg_records: List of row dicts with keys `"pressure"`, `"vaporized_ogr"`,
        `"fvf"`, `"viscosity"`.
    :param density_record: `DENSITY` record; `"gas"` and `"oil"` keys used.
    :param temperature: Reservoir temperature.
    :returns: `PVTData` for the gas phase.
    """
    temperatures = generate_temperature_axis(
        temperature,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )
    n_t = len(temperatures)
    # A FIELD deck gives Rv in STB/Mscf (see PVTG's deck docs);
    # internally we standardize on STB/SCF, matching the `vaporized_oil_gas_ratio`
    # convention `get_conversion_factors` assumes. METRIC/LAB decks already
    # report Rv in the internally-expected units (sm³/sm³ / scc/scc), so no
    # rescale is needed there.
    scf_to_mscf = c.SCF_TO_MSCF if unit_system == UnitSystem.FIELD else 1.0

    pressure_to_rows: dict[float, list[dict]] = {}
    for record in pvtg_records:
        # Copy the row so the deck's own record is never rescaled in place
        row = {**record, "vaporized_ogr": record["vaporized_ogr"] * scf_to_mscf}
        pressure_to_rows.setdefault(row["pressure"], []).append(row)

    if len(pressure_to_rows) < 2:
        raise ValidationError(
            f"`PVTG` table requires at least 2 pressure values; got {len(pressure_to_rows)}."
        )

    pressure_keys = sorted(pressure_to_rows.keys())
    pressure_values = np.array(pressure_keys, dtype=COMPUTE_DTYPE)
    n_p = len(pressure_values)

    if not np.all(np.diff(pressure_values) > 0):
        raise ValidationError("`PVTG` pressures must be strictly increasing.")

    # Union of all Rv values across all pressure groups -> common Rv grid
    all_rv = sorted({row["vaporized_ogr"] for rows in pressure_to_rows.values() for row in rows})
    if len(all_rv) < 1:
        raise ValidationError("`PVTG` table contains no Rv values.")

    rv_values = np.array(all_rv, dtype=COMPUTE_DTYPE)
    n_rv = len(rv_values)
    # A deck gives Bg in rb/Mscf under FIELD units only; METRIC/LAB decks
    # already report Bg in rm³/sm³ / rcc/scc, matching our internal `gas_fvf`
    # convention, so the rescale only applies to FIELD.
    bbl_to_ft3 = c.BARRELS_TO_CUBIC_FEET if unit_system == UnitSystem.FIELD else 1.0
    mscf_to_scf = c.MSCF_TO_SCF if unit_system == UnitSystem.FIELD else 1.0

    group_rv: list[npt.NDArray] = []
    group_fvf: list[npt.NDArray] = []
    group_viscosity: list[npt.NDArray] = []

    for pressure_key in pressure_keys:
        rows = sorted(pressure_to_rows[pressure_key], key=lambda row: row["vaporized_ogr"])
        rv_array = np.array([row["vaporized_ogr"] for row in rows], dtype=COMPUTE_DTYPE)
        gas_fvf_array = np.array(
            [row["fvf"] * bbl_to_ft3 / mscf_to_scf for row in rows], dtype=COMPUTE_DTYPE
        )
        gas_viscosity_array = np.array([row["viscosity"] for row in rows], dtype=COMPUTE_DTYPE)

        if np.any(gas_fvf_array <= 0):
            raise ValidationError(
                f"`PVTG` Bg values must be positive at pressure {pressure_key} psi."
            )
        if np.any(gas_viscosity_array <= 0):
            raise ValidationError(
                f"`PVTG` viscosity values must be positive at pressure {pressure_key} psi."
            )

        group_rv.append(rv_array)
        group_fvf.append(gas_fvf_array)
        group_viscosity.append(gas_viscosity_array)

    # Most decks give undersaturated rows for the highest pressure only
    group_rv, group_fvf, group_viscosity = borrow_undersaturated_gas_branches(
        group_rv=group_rv,
        group_fvf=group_fvf,
        group_viscosity=group_viscosity,
    )

    # Past the group's own Rv range the group's end slope continues, as a PVTO branch's does past
    # its pressures: a value held flat there would meet the next group's table with a jump where a
    # cell crosses the dew curve. Floored, so a far extrapolation stays positive. A table with no
    # undersaturated row at all has no slope, and stays flat in Rv.
    gas_fvf_2d = np.empty((n_p, n_rv), dtype=COMPUTE_DTYPE)
    gas_viscosity_2d = np.empty((n_p, n_rv), dtype=COMPUTE_DTYPE)
    for i in range(n_p):
        gas_fvf_2d[i, :], gas_viscosity_2d[i, :] = interpolate_fvf_viscosity(
            rv_values,
            group_rv[i],
            group_fvf[i],
            group_viscosity[i],
            floor_fraction=c.LIVE_OIL_FLOOR_FRACTION,
        )

    if n_rv < 2:
        raise ValidationError(f"`PVTG` table requires at least 2 distinct Rv values; got {n_rv}.")

    # Saturated (dew-curve) state at each tabulated pressure: the largest Rv listed in a
    # pressure group is that pressure's saturated Rv, so `(Rv_sat(P), P)` traces the dew-point
    # curve, the gas-side analogue of Pb(Rs) for oil. The saturated FVF and viscosity are the
    # group's values at that Rv, which the common Rv grid contains exactly.
    max_rv_per_pressure = np.array(
        [
            max(row["vaporized_ogr"] for row in pressure_to_rows[pressure_key])
            for pressure_key in pressure_keys
        ],
        dtype=COMPUTE_DTYPE,
    )
    saturated_column = np.searchsorted(rv_values, max_rv_per_pressure)
    pressure_index = np.arange(n_p)
    saturated_gas_fvf = gas_fvf_2d[pressure_index, saturated_column]
    saturated_gas_viscosity = gas_viscosity_2d[pressure_index, saturated_column]

    # Pdew(Rv): invert Rv_sat(P) on its running maximum, taking the lowest pressure that
    # reaches each Rv, so the inversion stays single-valued even if Rv_sat is not monotonic
    # in P (retrograde behaviour). Gas with an Rv below the lowest Rv_sat is undersaturated
    # over the whole table, so it maps to the lowest tabulated pressure.
    if not np.all(np.diff(max_rv_per_pressure) > 0):
        warnings.warn(
            "`PVTG` saturated Rv (largest Rv per tabulated pressure) does not increase "
            "strictly with pressure. Dew-point pressure lookups use the lowest pressure "
            "that reaches each Rv.",
            UserWarning,
            stacklevel=4,
        )
    rv_envelope, first_index = np.unique(
        np.maximum.accumulate(max_rv_per_pressure), return_index=True
    )
    dew_point_pressure_of_rv = np.interp(rv_values, rv_envelope, pressure_values[first_index])
    dew_point_pressure_2d = np.tile(dew_point_pressure_of_rv[:, np.newaxis], (1, n_t)).astype(
        COMPUTE_DTYPE, copy=False
    )

    # Resolve reference densities
    stock_tank_gas_density: Number | None = None
    stock_tank_oil_density: Number | None = None

    if density_record is not None:
        stock_tank_gas_density = density_record.get("gas")
        stock_tank_oil_density = density_record.get("oil")

    # Density along the dew curve: ρg = (ρg,SC + Rv_sat·ρo,SC · f) / Bg_sat  [wet gas],
    # f = ft³/STB in FIELD units; ρg = ρg,SC / Bg [no ρo,SC available]
    gas_density_2d: npt.NDArray | None = None
    if stock_tank_gas_density is not None:
        if stock_tank_oil_density is not None:
            stb_to_volume = get_stb_to_volume_factor(unit_system)
            saturated_gas_density = (
                stock_tank_gas_density
                + max_rv_per_pressure * stock_tank_oil_density * stb_to_volume
            ) / saturated_gas_fvf
        else:
            saturated_gas_density = stock_tank_gas_density / saturated_gas_fvf
        gas_density_2d = _broadcast_to_2d(
            saturated_gas_density.astype(COMPUTE_DTYPE, copy=False), n_t
        )

    # Compressibility along the dew curve: cg = -(1/Bg_sat)·(dBg_sat/dP)
    dbg_dp = PchipInterpolator(pressure_values, saturated_gas_fvf).derivative(1)(pressure_values)
    gas_compressibility_2d = _broadcast_to_2d(
        (-(1.0 / saturated_gas_fvf) * dbg_dp).astype(COMPUTE_DTYPE, copy=False), n_t
    )
    clip_compressibility(
        gas_compressibility_2d,
        unit_system=unit_system,
        pressure=pressure_values[:, np.newaxis],
        context="`PVTG` gas compressibility",
    )

    # The tables are isothermal: broadcast over the temperature axis
    undersaturated_gas_fvf_3d = np.repeat(gas_fvf_2d[:, np.newaxis, :], n_t, axis=1)
    undersaturated_gas_viscosity_3d = np.repeat(gas_viscosity_2d[:, np.newaxis, :], n_t, axis=1)
    return PVTData(
        phase=FluidPhase.GAS,
        pressures=typing.cast("FloatArray[OneDimension]", pressure_values),
        temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
        vaporized_oil_ratios=typing.cast("FloatArray[OneDimension]", rv_values),
        formation_volume_factor_table=typing.cast(
            "FloatArray[TwoDimensions]", _broadcast_to_2d(saturated_gas_fvf, n_t)
        ),
        viscosity_table=typing.cast(
            "FloatArray[TwoDimensions]", _broadcast_to_2d(saturated_gas_viscosity, n_t)
        ),
        vaporized_oil_ratio_table=typing.cast(
            "FloatArray[TwoDimensions]", _broadcast_to_2d(max_rv_per_pressure, n_t)
        ),
        undersaturated_formation_volume_factor_table=typing.cast(
            "FloatArray[ThreeDimensions]", undersaturated_gas_fvf_3d
        ),
        undersaturated_viscosity_table=typing.cast(
            "FloatArray[ThreeDimensions]", undersaturated_gas_viscosity_3d
        ),
        density_table=typing.cast("FloatArray[TwoDimensions]", gas_density_2d)
        if gas_density_2d is not None
        else None,
        compressibility_table=typing.cast("FloatArray[TwoDimensions]", gas_compressibility_2d),
        dew_point_pressures=typing.cast("FloatArray[TwoDimensions]", dew_point_pressure_2d),
        unit_system=unit_system,
    )


def build_gas_data_from_pvtgw(
    pvtgw_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds the `PVTData` of a gas that carries water as vapor from a parsed `PVTGW` record set.

    `PVTGW` has the structure of `PVTG`: pressure is the outer key, and each pressure group has
    rows of `(rvw, bg, viscosity)`. The row with the largest `Rvw` in a group is the saturated
    state at that pressure, the gas in contact with water, whatever the order of the rows.

    The gas's own tables are the saturated row of each pressure, as a gas that carries no water in
    them: `formation_volume_factor_table` and `viscosity_table` are that row, and the density is
    that of the gas without the water, which its vapor adds. The vapor is read from every row
    through `PVTData.water_vapor` (see `build_water_vapor_data_from_pvtgw`), so gas that holds
    less water than it could takes the `Bg` and viscosity of the deck's own rows. The tables are
    isothermal, so they are broadcast over the temperature axis.

    :param pvtgw_records: List of row dicts with keys `"pressure"`, `"vaporized_wgr"`, `"fvf"`,
        `"viscosity"`.
    :param density_record: `DENSITY` record; `"gas"` and `"water"` keys used.
    :param temperature: Reservoir temperature.
    :param unit_system: Unit system of the deck.
    :returns: `PVTData` for the gas phase.
    :raises ValidationError: If fewer than two pressures are given, a `Bg`, a viscosity or an
        `Rvw` is not positive, or `DENSITY` gives no water or gas density.
    """
    temperatures = generate_temperature_axis(
        temperature,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )
    n_t = len(temperatures)
    if density_record is None or not density_record.get("gas") or not density_record.get("water"):
        raise ValidationError(
            "`PVTGW` needs the gas and water densities of `DENSITY`, which give the volume the "
            "vapor adds to the gas."
        )
    gas_density = density_record["gas"]

    pressure_values, pressure_rows = _read_pvtgw_rows(
        pvtgw_records=pvtgw_records,
        unit_system=unit_system,
    )
    n_pressures = len(pressure_values)
    saturated_fvf = np.empty(n_pressures, dtype=COMPUTE_DTYPE)
    saturated_viscosity = np.empty(n_pressures, dtype=COMPUTE_DTYPE)
    for index, (_, fvf, viscosity) in enumerate(pressure_rows):
        saturated_fvf[index] = fvf[-1]
        saturated_viscosity[index] = viscosity[-1]

    density = gas_density / saturated_fvf
    dbg_dp = PchipInterpolator(pressure_values, saturated_fvf).derivative(1)(pressure_values)
    compressibility = _broadcast_to_2d(
        (-(1.0 / saturated_fvf) * dbg_dp).astype(COMPUTE_DTYPE, copy=False), n_t
    )
    clip_compressibility(
        compressibility,
        unit_system=unit_system,
        pressure=pressure_values[:, np.newaxis],
        context="`PVTGW` gas compressibility",
    )
    return PVTData(
        phase=FluidPhase.GAS,
        pressures=typing.cast("FloatArray[OneDimension]", pressure_values),
        temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
        formation_volume_factor_table=typing.cast(
            "FloatArray[TwoDimensions]", _broadcast_to_2d(saturated_fvf, n_t)
        ),
        viscosity_table=typing.cast(
            "FloatArray[TwoDimensions]", _broadcast_to_2d(saturated_viscosity, n_t)
        ),
        density_table=typing.cast(
            "FloatArray[TwoDimensions]",
            _broadcast_to_2d(density.astype(COMPUTE_DTYPE, copy=False), n_t),
        ),
        compressibility_table=typing.cast("FloatArray[TwoDimensions]", compressibility),
        water_vapor=build_water_vapor_data_from_pvtgw(
            pvtgw_records=pvtgw_records,
            density_record=density_record,
            unit_system=unit_system,
        ),
        unit_system=unit_system,
    )


def _read_pvtgw_rows(
    pvtgw_records: list[dict[str, typing.Any]],
    *,
    unit_system: UnitSystem,
) -> tuple[
    FloatArray[OneDimension],
    list[tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]],
]:
    """
    Reads the rows of a parsed `PVTGW` record set, grouped by pressure.

    Each group's rows are returned with `Rvw` increasing, so the last row is the saturated one (the
    gas in contact with water, whatever the order the rows were written in). `Rvw` is in STB/Mscf
    and `Bg` in rb/Mscf under FIELD units only, as for `PVTG`.

    :param pvtgw_records: List of row dicts with keys `"pressure"`, `"vaporized_wgr"`, `"fvf"`,
        `"viscosity"`.
    :param unit_system: Unit system of the deck.
    :returns: The increasing pressures and, for each, `(Rvw, Bg, viscosity)` arrays in the solver's
        units.
    :raises ValidationError: If fewer than two pressures are given or a row holds a negative
        `Rvw`, or a `Bg` or a viscosity that is not positive.
    """
    scf_to_mscf = c.SCF_TO_MSCF if unit_system == UnitSystem.FIELD else 1.0
    bbl_to_ft3 = c.BARRELS_TO_CUBIC_FEET if unit_system == UnitSystem.FIELD else 1.0
    mscf_to_scf = c.MSCF_TO_SCF if unit_system == UnitSystem.FIELD else 1.0

    pressure_to_rows: dict[float, list[dict]] = {}
    for record in pvtgw_records:
        pressure_to_rows.setdefault(record["pressure"], []).append(record)
    if len(pressure_to_rows) < 2:
        raise ValidationError(
            f"`PVTGW` table requires at least 2 pressure values; got {len(pressure_to_rows)}."
        )
    pressure_keys = sorted(pressure_to_rows)
    pressure_rows: list[
        tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]
    ] = []
    for pressure_key in pressure_keys:
        rows = sorted(pressure_to_rows[pressure_key], key=lambda row: row["vaporized_wgr"])
        rvw = np.array([row["vaporized_wgr"] * scf_to_mscf for row in rows], dtype=np.float64)
        fvf = np.array([row["fvf"] * bbl_to_ft3 / mscf_to_scf for row in rows], dtype=np.float64)
        viscosity = np.array([row["viscosity"] for row in rows], dtype=np.float64)
        if np.any(rvw < 0.0):
            raise ValidationError(
                f"`PVTGW` Rvw values must not be negative at pressure {pressure_key}."
            )
        if np.any(fvf <= 0.0):
            raise ValidationError(
                f"`PVTGW` Bg values must be positive at pressure {pressure_key}."
            )
        if np.any(viscosity <= 0.0):
            raise ValidationError(
                f"`PVTGW` viscosity values must be positive at pressure {pressure_key}."
            )
        pressure_rows.append((rvw, fvf, viscosity))  # type: ignore[arg-type]
    return np.array(pressure_keys, dtype=COMPUTE_DTYPE), pressure_rows  # type: ignore[return-value]


def _extended_piecewise_linear(
    x: NumberArray[OneDimension],
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
) -> FloatArray[OneDimension]:
    """
    Reads a piecewise linear function that continues its first segment's slope below its first knot.

    Above the last knot it holds the last value.

    :param x: Where to read it.
    :param knots: Increasing knots, at least two.
    :param values: The function at the knots.
    :returns: The function at `x`.
    """
    result = np.interp(x, knots, values)
    below = x < knots[0]
    if np.any(below):
        slope = (values[1] - values[0]) / (knots[1] - knots[0])
        result = np.where(below, values[0] + slope * (x - knots[0]), result)
    return result  # type: ignore[return-value]


def build_water_vapor_data_from_pvtgw(
    pvtgw_records: list[dict[str, typing.Any]],
    density_record: dict[str, Number] | None,
    unit_system: UnitSystem,
) -> WaterVaporData:
    """
    Builds the water vapor tables of a model with oil from a parsed `PVTGW` record set.

    The table of each pressure gives the gas that carries `Rvw` of water: `1/Bg` and `1/(μ·Bg)`
    are linear in `Rvw` between its rows and continue the slope of the first two rows down to
    `Rvw = 0`. `E` and `F` are their differences from the saturated row, sampled at `s = Rvw /
    Rvw_sat` over the union of every pressure's rows. A pressure with its saturated row alone uses
    the model that the vapor adds `f·ρw/ρg` times its ratio to the gas volume, and keeps the
    viscosity.

    The rule that adds `E` and `F` to the gas's own `1/Bg` and `1/(μ·Bg)` is BORES's own design,
    so that the gas is continuous where it meets the saturated state whichever tables hold it.

    :param pvtgw_records: List of row dicts with keys `"pressure"`, `"vaporized_wgr"`, `"fvf"`,
        `"viscosity"`.
    :param density_record: `DENSITY` record; `"gas"` and `"water"` keys used.
    :param unit_system: Unit system of the deck.
    :returns: The vapor tables.
    :raises ValidationError: If `PVTGW` has fewer than two pressures or a row that is not valid,
        or `DENSITY` gives no water or gas density.
    """
    if density_record is None or not density_record.get("gas") or not density_record.get("water"):
        raise ValidationError(
            "`PVTGW` needs the gas and water densities of `DENSITY`, which give the volume the "
            "vapor adds to the gas."
        )
    vapor_volume = (
        get_stb_to_volume_factor(unit_system) * density_record["water"] / density_record["gas"]
    )
    pressures, pressure_rows = _read_pvtgw_rows(
        pvtgw_records=pvtgw_records,
        unit_system=unit_system,
    )
    n_pressures = len(pressures)
    saturated_ratio = np.array([rows[0][-1] for rows in pressure_rows])
    saturated_fvf = np.array([rows[1][-1] for rows in pressure_rows])
    saturated_viscosity = np.array([rows[2][-1] for rows in pressure_rows])

    fractions = {0.0, 1.0}
    for rvw, _, _ in pressure_rows:
        if rvw[-1] > 0.0 and len(rvw) > 1:
            fractions.update(float(value) for value in rvw / rvw[-1])
    knots = np.unique(np.array(sorted(fractions)))
    # One knot where two are closer than round-off
    knots = knots[np.concatenate(([True], np.diff(knots) > 1e-12))]
    knots[-1] = 1.0

    excess_inverse_fvf = np.zeros((n_pressures, len(knots)))
    excess_inverse_fvf_viscosity = np.zeros((n_pressures, len(knots)))
    for index, (rvw, fvf, viscosity) in enumerate(pressure_rows):
        ratio = rvw[-1]
        if ratio <= 0.0:
            continue
        inverse_fvf = 1.0 / fvf
        inverse_fvf_viscosity = 1.0 / (viscosity * fvf)
        if len(rvw) > 1:
            at = knots * ratio
            excess_inverse_fvf[index] = (
                _extended_piecewise_linear(x=at, knots=rvw, values=inverse_fvf) - inverse_fvf[-1]  # type: ignore[arg-type]
            )
            excess_inverse_fvf_viscosity[index] = (
                _extended_piecewise_linear(x=at, knots=rvw, values=inverse_fvf_viscosity)  # type: ignore[arg-type]
                - inverse_fvf_viscosity[-1]
            )
        else:
            volume_change = (1.0 + vapor_volume * ratio) / (
                1.0 + vapor_volume * knots * ratio
            ) - 1.0
            excess_inverse_fvf[index] = inverse_fvf[-1] * volume_change
            excess_inverse_fvf_viscosity[index] = inverse_fvf_viscosity[-1] * volume_change
        excess_inverse_fvf[index, -1] = 0.0
        excess_inverse_fvf_viscosity[index, -1] = 0.0

    return WaterVaporData(
        pressures=pressures,
        saturated_ratio=saturated_ratio,  # type: ignore[arg-type]
        saturated_fvf=saturated_fvf,  # type: ignore[arg-type]
        saturated_viscosity=saturated_viscosity,  # type: ignore[arg-type]
        fractions=knots,  # type: ignore[arg-type]
        excess_inverse_fvf=excess_inverse_fvf,
        excess_inverse_fvf_viscosity=excess_inverse_fvf_viscosity,
        unit_system=unit_system,
    )


def check_water_vapor_agrees_with_gas(gas_data: PVTData, water_vapor: WaterVaporData) -> None:
    """
    Compares the saturated `Bg` and viscosity of the gas's own table with those of `PVTGW`.

    The rule that adds the vapor's effect to the gas's own tables assumes both describe the same
    gas on its saturated curve. A difference above `WATER_VAPOR_TABLE_WARN_TOLERANCE` warns, and
    one above `WATER_VAPOR_TABLE_REFUSE_TOLERANCE` is refused.

    :param gas_data: The gas's own `PVTData` (`PVTG`).
    :param water_vapor: The `PVTGW` tables.
    :raises ValidationError: If the two differ by more than the refusal tolerance.
    """
    assert gas_data.pressures is not None
    worst = 0.0
    for gas_table, vapor_values, name in (
        (gas_data.formation_volume_factor_table, water_vapor.saturated_fvf, "Bg"),
        (gas_data.viscosity_table, water_vapor.saturated_viscosity, "viscosity"),
    ):
        if gas_table is None:
            continue
        own = np.interp(water_vapor.pressures, gas_data.pressures, np.asarray(gas_table)[:, 0])
        difference = float(np.max(np.abs(vapor_values / own - 1.0)))
        if difference > c.WATER_VAPOR_TABLE_REFUSE_TOLERANCE:
            raise ValidationError(
                f"`PVTGW` and `PVTG` give saturated gas whose {name} differs by {difference:.1%}. "
                "The water vapor is added to the gas of `PVTG`, so the two tables must describe "
                "the same gas."
            )
        worst = max(worst, difference)
    if worst > c.WATER_VAPOR_TABLE_WARN_TOLERANCE:
        warnings.warn(
            f"The saturated gas of `PVTGW` and `PVTG` differs by up to {worst:.1%} in Bg or "
            "viscosity. The vapor changes the gas of `PVTG` by the difference between the "
            "`PVTGW` rows, so the two tables should describe the same gas.",
            UserWarning,
            stacklevel=4,
        )


def build_water_data_from_pvtw(
    pvtw_record: dict[str, Number],
    density_record: dict[str, Number] | None,
    temperature: TemperatureSpec,
    unit_system: UnitSystem,
    salinity: Number = 0.0,
    n_pressure_points: int = 100,
    interpolation_method: InterpolationMethod = "linear",
    depth_range: tuple[Number, Number] | None = None,
) -> PVTData:
    """
    Builds water `PVTData` from a `PVTW` analytical record.

    `PVTW` provides four scalars per region - reference pressure, Bw, cw,
    μw, and optionally cv (viscosibility). Bw(P) and μw(P) are evaluated
    analytically on a pressure grid and stored as tables so all subsequent
    lookups are interpolator calls.

    The models used are the second-order series (in place of the exponential, which
    it approximates). With `X = cw · (P - P_ref)` and `Y = (cw - cv) · (P - P_ref)`:

    - `Bw(P) = Bw_ref / (1 + X + X²/2)`
    - `μw(P) = μw_ref · (1 + X + X²/2) / (1 + Y + Y²/2)`

    The viscosity form follows from evaluating the product `μw · Bw` as
    `(μw_ref · Bw_ref) / (1 + Y + Y²/2)`. It gives `cv = (1/μw) · (dμw/dP)` at the
    reference pressure, and a constant viscosity when `cv = 0`.

    The pressure grid spans `[P_ref/10, P_ref x 10]` so that
    the reference pressure always sits comfortably within the table bounds.

    :param pvtw_record: Dict with keys `"reference_pressure"`, `"fvf"`, `"compressibility"`,
        `"viscosity"`, and optionally `"viscosibility"` (default 0).
    :param density_record: `DENSITY` record; `"water"` key used for ρw,SC.
    :param temperature: Reservoir temperature.
    :param salinity: Water salinity (ppm NaCl).
    :param n_pressure_points: Points in the synthetic pressure grid.
    :returns: `PVTData` for the water phase.
    """
    temperatures = generate_temperature_axis(
        temperature,
        interpolation_method=interpolation_method,
        depth_range=depth_range,
    )
    n_t = len(temperatures)
    salinities = np.array([salinity], dtype=COMPUTE_DTYPE)

    reference_pressure = pvtw_record["reference_pressure"]
    reference_water_fvf = pvtw_record["fvf"]
    water_compressibility = pvtw_record["compressibility"]
    reference_water_viscosity = pvtw_record["viscosity"]
    water_viscosibility = pvtw_record.get("viscosibility", 0.0)

    if reference_water_fvf <= 0:
        raise ValidationError("`PVTW` Bw must be positive.")
    if water_compressibility < 0:
        raise ValidationError("`PVTW` cw (compressibility) must be non-negative.")
    if reference_water_viscosity <= 0:
        raise ValidationError("`PVTW` viscosity must be positive.")

    pressures = build_analytic_pressure_axis(
        reference_pressure=reference_pressure,
        unit_system=unit_system,
        n_points=n_pressure_points,
        lower_fraction=0.1,
        upper_multiple=10.0,
    )
    n_p = len(pressures)

    delta_p = pressures - reference_pressure
    # True Exponential approach (May give negatives by more accurate)
    # water_fvf_1d = (
    #     reference_water_fvf * np.exp(-water_compressibility * delta_p)
    # ).astype(dtype, copy=False)

    # Taylor's exponential approximation (more stable).
    x = water_compressibility * delta_p
    water_fvf_1d = (reference_water_fvf / (1.0 + x + 0.5 * x * x)).astype(
        COMPUTE_DTYPE, copy=False
    )

    # The product μw·Bw as (μw_ref·Bw_ref) / (1 + Y + Y²/2) with
    # Y = (cw - cv)·ΔP; dividing by Bw(P) = Bw_ref / (1 + X + X²/2) gives μw.
    # cv = 0 leaves μw constant and cv is the true (1/μw)·(dμw/dP) at the reference pressure.
    y = (water_compressibility - water_viscosibility) * delta_p
    water_viscosity_1d = (
        reference_water_viscosity * (1.0 + x + 0.5 * x * x) / (1.0 + y + 0.5 * y * y)
    ).astype(COMPUTE_DTYPE, copy=False)

    water_fvf_2d = _broadcast_to_2d(water_fvf_1d, n_t)
    water_viscosity_2d = _broadcast_to_2d(water_viscosity_1d, n_t)
    # Expand to 3-D: (n_p, n_t, n_s=1)
    water_fvf_3d = water_fvf_2d[:, :, np.newaxis].astype(COMPUTE_DTYPE, copy=False)
    water_viscosity_3d = water_viscosity_2d[:, :, np.newaxis].astype(COMPUTE_DTYPE, copy=False)

    stock_tank_water_density: Number | None = None
    if density_record is not None:
        stock_tank_water_density = density_record.get("water")

    # Density: ρw = ρw,SC / Bw
    water_density_3d: npt.NDArray | None = None
    if stock_tank_water_density is not None:
        water_density_3d = (stock_tank_water_density / water_fvf_3d).astype(
            COMPUTE_DTYPE, copy=False
        )

    # Compressibility: cw is constant for this model - store as a uniform table
    # so the lookup API is consistent with oil and gas phases
    water_compressibility_3d = np.full((n_p, n_t, 1), water_compressibility, dtype=COMPUTE_DTYPE)

    return PVTData(
        phase=FluidPhase.WATER,
        pressures=typing.cast("FloatArray[OneDimension]", pressures),
        temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
        salinities=typing.cast("FloatArray[OneDimension]", salinities),
        formation_volume_factor_table=typing.cast("FloatArray[ThreeDimensions]", water_fvf_3d),
        viscosity_table=typing.cast("FloatArray[ThreeDimensions]", water_viscosity_3d),
        density_table=typing.cast("FloatArray[ThreeDimensions]", water_density_3d)
        if water_density_3d is not None
        else None,
        compressibility_table=typing.cast("FloatArray[ThreeDimensions]", water_compressibility_3d),
        gas_free_water_fvf_table=typing.cast("FloatArray[TwoDimensions]", water_fvf_2d),
        unit_system=unit_system,
    )


def build_co2_temperature_axis(
    temperature: TemperatureSpec,
    *,
    unit_system: UnitSystem,
    interpolation_method: InterpolationMethod = "linear",
    step_fraction: Number | None = None,
    minimum_step: Number | None = None,
    maximum_points: Integer = 200,
    # type: ignore[assignment]
) -> npt.NDArray:
    """
    Returns the temperatures the CO2 storage tables of a region are built at, in F.

    CO2 properties change quickly with temperature near its critical temperature of 31 C, and
    unlike deck tables every temperature column of these tables holds different values. A uniform
    temperature therefore gets two points a thousandth of a degree either side of it, so the
    tables hold the properties at that temperature. A temperature that varies keeps the range of
    the axis that `generate_temperature_axis` builds. The axis is dense near the critical
    temperature and coarser away from it, with each step a fraction of the distance above it, so
    the density stays accurate where it is steepest without building the whole range finely.

    :param temperature: Reservoir temperature spec of the region, in the deck's unit system.
    :param unit_system: The deck's unit system.
    :param interpolation_method: `"linear"` or `"cubic"`, which set the fewest points needed.
    :param step_fraction: The step of the axis, as a fraction of the distance from the critical
        temperature. Defaults to the `CO2_TEMPERATURE_STEP_FRACTION` constant.
    :param minimum_step: The smallest step of the axis, in F.
        Defaults to the `CO2_TEMPERATURE_MINIMUM_STEP` constant.
    :param maximum_points: The most points the axis of a varying temperature may have.
    :returns: Strictly increasing temperatures in F.
    """
    if minimum_step is None:
        minimum_step = typing.cast(Number, c.CO2_TEMPERATURE_MINIMUM_STEP)
    if step_fraction is None:
        step_fraction = typing.cast(Number, c.CO2_TEMPERATURE_STEP_FRACTION)

    minimum_points = max(get_min_temperature_points(interpolation_method), 2)
    factors = get_conversion_factors(unit_system, UnitSystem.FIELD)
    scale, offset = factors["temperature"], factors["temperature_offset"]
    if not isinstance(temperature, TemperatureGradient | TemperatureTable):
        value = float(temperature) * scale + offset
        half_width = 1.0e-3 * scale
        return np.linspace(
            value - half_width, value + half_width, minimum_points, dtype=COMPUTE_DTYPE
        )

    deck_axis = generate_temperature_axis(temperature, interpolation_method=interpolation_method)
    low, high = float(deck_axis[0]) * scale + offset, float(deck_axis[-1]) * scale + offset
    critical = (float(PropsSI("TCRIT", "CO2")) - 273.15) * 9.0 / 5.0 + 32.0
    points = [low]
    while points[-1] < high and len(points) < maximum_points:
        step = max(minimum_step, step_fraction * abs(points[-1] - critical))
        points.append(min(points[-1] + step, high))

    if points[-1] < high or len(points) < minimum_points:
        return np.linspace(
            low, high, max(minimum_points, maximum_points // 2), dtype=COMPUTE_DTYPE
        )
    return np.asarray(points, dtype=COMPUTE_DTYPE)


def load_co2_storage_pvt_regions(
    deck_file: DeckFile,
    temperature: Temperature,
    *,
    phases: Phases,
    salinity: Number | CellArray | None = None,
    pressure_range: tuple[Number, Number] | None = None,
    interpolation_method: InterpolationMethod = "linear",
    validate: Boolean = True,
    warn_on_extrapolation: Boolean = False,
    # type: ignore[assignment]
) -> dict[Integer, PVTRegion]:
    """
    Builds the PVT regions of a CO2 storage deck, whose fluid properties are computed.

    The gas is CO2 and the water is brine. The tables are built on a pressure axis over
    `pressure_range` and on the temperature axis of each region. Dissolution of CO2 in the brine is
    tabulated only if the deck lets gas dissolve in water.

    :param deck_file: The deck to read.
    :param temperature: Reservoir temperature.
    :param phases: The phases the deck models.
    :param salinity: Brine salinity in ppm by weight of salt: one value, or the salinity of each
        cell. The tables cover every salinity given, and brine is measured at the standard density
        of the mean salinity. The deck's `SALINITY` if omitted, and fresh water if the deck has
        none.
    :param pressure_range: The lowest and highest pressure the tables cover, in the deck's unit
        system. From the standard pressure to three times the highest `EQUIL` datum pressure if
        omitted.
    :param interpolation_method: Interpolation method of the tables.
    :param validate: Whether the tables check their own data.
    :param warn_on_extrapolation: Whether the tables log a warning for a query outside their axes.
    :returns: Mapping of 1-based `PVTNUM` region index to its `PVTRegion`, in the deck's unit system.
    """
    unit_system = deck_file.unit_system
    to_field = get_conversion_factors(unit_system, UnitSystem.FIELD)
    if unit_system != temperature.unit_system:
        temperature = temperature.convert(unit_system)

    if salinity is None:
        deck_salinity = load_salinity(deck_file, n_cells=1)
        salinity = typing.cast("Number", 0.0 if deck_salinity is None else deck_salinity[0])

    salinity_axis = build_co2_salinity_axis(salinity)
    reference_salinity = float(np.mean(np.asarray(salinity, dtype=np.float64)))

    if pressure_range is None:
        equil_records = deck_file.get("EQUIL")
        datum_pressures = [
            float(row["datum_pressure"])
            for region_rows in (equil_records or [])
            for row in (region_rows if isinstance(region_rows, list) else [region_rows])
        ]
        highest = 3.0 * max(datum_pressures) if datum_pressures else None
        field_range = (
            c.STANDARD_PRESSURE_PSI,
            highest * to_field["pressure"] if highest is not None else 10000.0,
        )
    else:
        field_range = (
            pressure_range[0] * to_field["pressure"],
            pressure_range[1] * to_field["pressure"],
        )

    pressures = build_co2_pressure_axis(field_range)

    pvtnum = deck_file.get("PVTNUM") if deck_file.has("PVTNUM") else None
    n_regions = 1 if pvtnum is None else int(np.max(pvtnum))

    regions: dict[Integer, PVTRegion] = {}
    for pvtnum_index in range(1, n_regions + 1):
        temperatures = build_co2_temperature_axis(
            temperature.region(pvtnum_index),
            unit_system=unit_system,
            interpolation_method=interpolation_method,
        )
        if phases.dissolved_gas_in_water:
            check_co2_solubility_temperature(temperatures, unit_system=unit_system)  # type: ignore[arg-type]

        static, tables = build_co2_storage_tables(
            pressures=pressures,
            temperatures=typing.cast("FloatArray[OneDimension]", temperatures),
            salinities=salinity_axis,
            reference_salinity=reference_salinity,
            dissolved_gas=phases.dissolved_gas_in_water,
            vaporized_water=phases.vaporized_water,
            interpolation_method=interpolation_method,
            validate=validate,
            warn_on_extrapolation=warn_on_extrapolation,
        )
        regions[pvtnum_index] = PVTRegion(
            static=static, tables=tables, unit_system=UnitSystem.FIELD
        ).convert(unit_system)
    return regions


def check_co2_solubility_temperature(
    temperatures: NumberArray[OneDimension], *, unit_system: UnitSystem
) -> None:
    """
    Checks that the solubility of CO2 in brine is modelled at the temperatures of a region.

    :param temperatures: The temperature axis of the region, in F.
    :param unit_system: The unit system of the deck, which the message is in.
    :raises ValidationError: If a temperature is outside the range of the Duan and Sun model.
    """
    lower, upper = DUAN_SUN_TEMPERATURE_RANGE
    lowest, highest = float(temperatures[0]), float(temperatures[-1])
    # A deck's own rounding of a bound is within it
    if lowest >= lower - 0.1 and highest <= upper + 0.1:
        return

    factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
    lower, upper, lowest, highest = (
        value * factors["temperature"] + factors["temperature_offset"]
        for value in (lower, upper, lowest, highest)
    )
    unit = {UnitSystem.FIELD: "F", UnitSystem.SI: "K"}.get(unit_system, "C")
    raise ValidationError(
        f"CO2 dissolved in brine is modelled from {lower:.1f} to {upper:.1f} {unit}, and the "
        f"reservoir temperature goes from {lowest:.1f} to {highest:.1f} {unit}. Take `DISGAS` "
        "and `DISGASW` out of the deck to run without dissolution."
    )


def first_present(*record_lists: list | None) -> list | None:
    """
    Picks the first of several keyword record lists that the deck has.

    :param record_lists: Records of keywords that give the same phase, in order of priority.
    :returns: The first list that is not `None`, or `None` if there is none.
    """
    return next((records for records in record_lists if records is not None), None)


def check_every_region_has_its_records(
    *, n_regions: Integer, records_by_name: dict[str, list | None]
) -> None:
    """
    Checks that every table the deck gives has a record for each PVT region.

    A phase or density table that is given for fewer regions than the deck has would otherwise
    leave the later regions without it, which turns the phase off there without a word.

    :param n_regions: Number of PVT regions the deck has.
    :param records_by_name: The records of each table the deck gives, by what it describes. `None`
        for a table the deck does not give.
    :raises ValidationError: If a table gives fewer records than there are regions.
    """
    short = [
        f"{name} gives {len(records)}"
        for name, records in records_by_name.items()
        if records is not None and len(records) < n_regions
    ]
    if short:
        raise ValidationError(
            f"The deck has {n_regions} PVT regions, but a record is missing for some of them: "
            + "; ".join(short)
            + ". Give a record for every region."
        )


def load_pvt_regions(
    deck_file: DeckFile,
    temperature: Temperature,
    *,
    interpolation_method: InterpolationMethod = "linear",
    validate: Boolean = True,
    warn_on_extrapolation: Boolean = False,
    phases: Phases | None = None,
    salinity: Number | CellArray | None = None,
    pressure_range: tuple[Number, Number] | None = None,
    pvt_extrapolation: PVTExtrapolation = "linear",
) -> dict[Integer, PVTRegion]:
    """
    Builds a `PVT` object from a parsed `DeckFile`.

    Detects which PVT keywords are present and builds one
    `PVTRegion` per `PVTNUM` region:

    - Oil: `PVTO` (live oil, tabulated) -> `PVCO` (live oil, constant undersaturated
      compressibility and viscosibility) -> `PVDO` (dead oil, tabulated) -> `PVCDO`
      (dead oil, constant compressibility and viscosibility).
    - Gas: `PVTGW` (gas with water vapor, with `VAPWAT`), else `PVTG` (wet gas, preferred) ->
      `PVDG` (dry gas).
    - Water: `PVTW` (always analytical; converted to a table internally).

    `DENSITY` records supply the stock-tank reference densities used to
    derive density tables and, through each region's `StaticPVT`, to recompute
    undersaturated oil density at simulation time.

    :param deck_file: Parsed `DeckFile` containing PROPS-section keywords.
    :param temperature: `Temperature` instance.
    :param interpolation_method: `"linear"` (default) or `"cubic"`.
    :param validate: Run physical-consistency checks.
    :param warn_on_extrapolation: Log warnings when queries exceed table bounds.
    :param phases: The phases the model has. When omitted they are read from the deck's `RUNSPEC`
        keywords, if it declares any. Only the tables of those phases are read, and each is
        required, so a gas and water model needs no oil table and a deck missing a table its
        phases need is reported before any table is parsed. A CO2 storage deck has no tables, and
        its CO2 and brine properties are computed instead (see `load_co2_storage_pvt_regions`).
    :param salinity: Brine salinity in ppm by weight of salt, used by a CO2 storage deck only. One
        value, or the salinity of each cell. The deck's `SALINITY` if omitted.
    :param pressure_range: Lowest and highest pressure in the deck's unit system that the tables
        of a CO2 storage deck cover. From the standard pressure to three times the highest `EQUIL`
        datum pressure if omitted.
    :returns: Mapping of 1-based `PVTNUM` region index to corresponding `PVTRegion`.
    :raises ValidationError: If a table the phases need is missing, or no recognisable oil PVT
        keyword is found when no phases are declared.
    """

    if phases is None and declares_phases(deck_file):
        phases = read_deck_phases(deck_file)

    if phases is None:
        # No phases declared (a deck made only of tables): any oil table will do
        if not deck_file.has_any(*OIL_PVT_KEYWORDS):
            raise ValidationError(
                "No oil PVT keyword found in DeckFile. "
                "Expected one of: `PVTO`, `PVDO`, `PVCO`, `PVCDO`."
            )
    else:
        if phases.co2_storage:
            return load_co2_storage_pvt_regions(
                deck_file,
                temperature,
                phases=phases,
                salinity=salinity,
                pressure_range=pressure_range,
                interpolation_method=interpolation_method,
                validate=validate,
                warn_on_extrapolation=warn_on_extrapolation,
            )

        missing = find_missing(deck_file, **pvt_requirements(phases))
        if missing:
            raise ValidationError(
                "The deck's phases need PVT keywords it does not have: " + ", ".join(missing) + "."
            )

    # Tables of a phase the model does not have are left unread
    read_oil = phases is None or phases.oil
    read_gas = phases is None or phases.gas
    read_water = phases is None or phases.water

    # Retrieve deck records (each is a list-of-lists: outer = regions)
    pvto_records: list | None = deck_file.get("PVTO") if read_oil else None
    pvdo_records: list | None = deck_file.get("PVDO") if read_oil else None
    pvco_records: list | None = deck_file.get("PVCO") if read_oil else None
    pvcdo_records: list | None = deck_file.get("PVCDO") if read_oil else None
    vaporizes_water = phases is not None and phases.vaporized_water
    # With oil, the gas of `PVTG` (when oil vaporizes too) or the saturated row of `PVTGW` is the
    # gas's own table, and the vapor comes from every `PVTGW` row
    water_vapor_with_oil = vaporizes_water and phases is not None and phases.oil
    gas_own_pvtg = not vaporizes_water or (
        water_vapor_with_oil and phases is not None and phases.vaporized_oil
    )
    pvtg_records: list | None = deck_file.get("PVTG") if read_gas and gas_own_pvtg else None
    pvtgw_records: list | None = deck_file.get("PVTGW") if read_gas and vaporizes_water else None
    pvdg_records: list | None = deck_file.get("PVDG") if read_gas and not vaporizes_water else None
    if vaporizes_water and deck_file.has("PVDG"):
        raise ValidationError(
            "`PVDG` and `PVTGW` both give the gas of a deck with `VAPWAT`. Remove `PVDG`: the "
            "gas without vapor is the `PVTGW` gas at `Rvw = 0`."
        )
    if water_vapor_with_oil and not gas_own_pvtg and deck_file.has("PVTG"):
        raise ValidationError(
            "`PVTG` and `PVTGW` both give the gas of a deck with `VAPWAT` and no `VAPOIL`. Remove "
            "`PVTG`: the saturated row of each `PVTGW` pressure is the gas, and its other rows "
            "give the gas that carries less water."
        )
    pvtw_records: list | None = deck_file.get("PVTW") if read_water else None
    density_records: list | None = load_density_records(deck_file)

    if read_oil and (
        pvto_records is None
        and pvdo_records is None
        and pvco_records is None
        and pvcdo_records is None
    ):
        raise ValidationError(
            "No oil PVT keyword found in DeckFile. "
            "Expected one of: `PVTO`, `PVDO`, `PVCO`, `PVCDO`."
        )

    # Number of regions is the maximum length across all keyword lists
    n_regions = max(
        len(records)
        for records in [
            pvto_records,
            pvdo_records,
            pvco_records,
            pvcdo_records,
            pvtg_records,
            pvtgw_records,
            pvdg_records,
            pvtw_records,
        ]
        if records is not None
    )
    check_every_region_has_its_records(
        n_regions=n_regions,
        records_by_name={
            "oil": first_present(pvto_records, pvco_records, pvdo_records, pvcdo_records),
            "gas": first_present(pvtg_records, pvtgw_records, pvdg_records),
            "water vapor": pvtgw_records if water_vapor_with_oil else None,
            "water": pvtw_records,
            "DENSITY/GRAVITY": density_records,
        },
    )
    unit_system = deck_file.unit_system
    table_kwargs: dict[str, typing.Any] = dict(
        interpolation_method=interpolation_method,
        validate=validate,
        warn_on_extrapolation=warn_on_extrapolation,
        pvt_extrapolation=pvt_extrapolation,
    )
    regions: dict[Integer, PVTRegion] = {}
    if unit_system != temperature.unit_system:
        temperature = temperature.convert(unit_system)

    for region_idx in range(n_regions):
        pvtnum = region_idx + 1  # 1-based

        # Density record for this region
        density_record: dict[str, Number] | None = None
        if density_records is not None and region_idx < len(density_records):
            # Each `DENSITY` region entry is a list containing one row dict
            region_rows = density_records[region_idx]
            if region_rows:
                density_record = region_rows[0]

        # Oil Phase
        oil_data: PVTData | None = None
        if pvto_records is not None and region_idx < len(pvto_records):
            oil_data = build_oil_data_from_pvto(
                pvto_records=pvto_records[region_idx],
                density_record=density_record,
                temperature=temperature.region(pvtnum),
                unit_system=unit_system,
                interpolation_method=interpolation_method,
            )
        elif pvco_records is not None and region_idx < len(pvco_records):
            # PVCO: live oil, one row per bubble point (constant undersaturated co / cv)
            oil_data = build_oil_data_from_pvco(
                pvco_records=pvco_records[region_idx],
                density_record=density_record,
                temperature=temperature.region(pvtnum),
                unit_system=unit_system,
                interpolation_method=interpolation_method,
            )
        elif pvdo_records is not None and region_idx < len(pvdo_records):
            oil_data = build_oil_data_from_pvdo(
                pvdo_records=pvdo_records[region_idx],
                density_record=density_record,
                temperature=temperature.region(pvtnum),
                unit_system=unit_system,
                interpolation_method=interpolation_method,
            )
        elif pvcdo_records is not None and region_idx < len(pvcdo_records):
            # PVCDO: single-record dead oil (constant compressibility / viscosibility)
            pvcdo_record = pvcdo_records[region_idx]
            if pvcdo_record:
                oil_data = build_oil_data_from_pvcdo(
                    pvcdo_record=pvcdo_record[0],
                    density_record=density_record,
                    temperature=temperature.region(pvtnum),
                    unit_system=unit_system,
                    interpolation_method=interpolation_method,
                )

        # Gas Phase
        gas_data: PVTData | None = None
        if pvtgw_records is not None and region_idx < len(pvtgw_records) and not gas_own_pvtg:
            gas_data = build_gas_data_from_pvtgw(
                pvtgw_records=pvtgw_records[region_idx],
                density_record=density_record,
                temperature=temperature.region(pvtnum),
                unit_system=unit_system,
                interpolation_method=interpolation_method,
            )
        elif pvtg_records is not None and region_idx < len(pvtg_records):
            gas_data = build_gas_data_from_pvtg(
                pvtg_records=pvtg_records[region_idx],
                density_record=density_record,
                temperature=temperature.region(pvtnum),
                unit_system=unit_system,
                interpolation_method=interpolation_method,
            )
        elif pvdg_records is not None and region_idx < len(pvdg_records):
            gas_data = build_gas_data_from_pvdg(
                pvdg_records=pvdg_records[region_idx],
                density_record=density_record,
                temperature=temperature.region(pvtnum),
                unit_system=unit_system,
                interpolation_method=interpolation_method,
            )

        if (
            water_vapor_with_oil
            and gas_own_pvtg
            and gas_data is not None
            and pvtgw_records is not None
            and region_idx < len(pvtgw_records)
        ):
            water_vapor = build_water_vapor_data_from_pvtgw(
                pvtgw_records=pvtgw_records[region_idx],
                density_record=density_record,
                unit_system=unit_system,
            )
            check_water_vapor_agrees_with_gas(gas_data=gas_data, water_vapor=water_vapor)
            gas_data = attrs.evolve(gas_data, water_vapor=water_vapor)

        # Water
        water_data: PVTData | None = None
        salinity = 0.0  # Salinity is not stored in the PVTW record; default to 0 ppm
        if pvtw_records is not None and region_idx < len(pvtw_records):
            pvtw_rows = pvtw_records[region_idx]
            if pvtw_rows:
                water_data = build_water_data_from_pvtw(
                    pvtw_record=pvtw_rows[0],
                    density_record=density_record,
                    temperature=temperature.region(pvtnum),
                    unit_system=unit_system,
                    salinity=salinity,
                    interpolation_method=interpolation_method,
                )

        # `StaticPVT` for this region
        # Resolve stock-tank densities from DENSITY record
        stock_tank_oil_density = (
            density_record["oil"] if density_record is not None and read_oil else None
        )
        stock_tank_water_density = density_record["water"] if density_record is not None else None
        stock_tank_gas_density = density_record["gas"] if density_record is not None else None

        # PVTW scalars for this region
        water_reference_pressure: Number | None = None
        water_reference_fvf: Number | None = None
        water_reference_viscosity: Number | None = None
        water_reference_compressibility: Number | None = None
        water_viscosibility: Number | None = None
        if pvtw_records is not None and region_idx < len(pvtw_records):
            pvtw_rows = pvtw_records[region_idx]
            if pvtw_rows:
                pvtw_record = pvtw_rows[0]
                water_reference_pressure = pvtw_record["reference_pressure"]
                water_reference_fvf = pvtw_record["fvf"]
                water_reference_compressibility = pvtw_record["compressibility"]
                water_reference_viscosity = pvtw_record["viscosity"]
                water_viscosibility = pvtw_record.get("viscosibility", 0.0)

        static = StaticPVT(
            stock_tank_oil_density=stock_tank_oil_density,
            water_reference_pressure=water_reference_pressure,
            water_reference_fvf=water_reference_fvf,
            water_reference_viscosity=water_reference_viscosity,
            water_reference_compressibility=water_reference_compressibility,
            stock_tank_water_density=stock_tank_water_density,
            stock_tank_gas_density=stock_tank_gas_density,
            water_viscosibility=water_viscosibility,
            water_salinity=salinity,
            unit_system=unit_system,
        )

        # Assemble `PVTRegion`
        dataset = PVTDataSet(oil=oil_data, gas=gas_data, water=water_data)
        tables = PVTTables.from_dataset(dataset, pvt=static, **table_kwargs)
        regions[pvtnum] = PVTRegion(static=static, tables=tables, unit_system=unit_system)

        logger.debug(
            "Built PVT tables and properties for region %d: oil=%s, gas=%s, water=%s, salinity=%.0f ppm",
            pvtnum,
            "`PVTO`"
            if pvto_records and region_idx < len(pvto_records)
            else "`PVCO`"
            if pvco_records and region_idx < len(pvco_records)
            else "`PVDO`"
            if pvdo_records and region_idx < len(pvdo_records)
            else "`PVCDO`"
            if pvcdo_records and region_idx < len(pvcdo_records)
            else "none",
            "`PVTGW`"
            if pvtgw_records and region_idx < len(pvtgw_records)
            else "`PVTG`"
            if pvtg_records and region_idx < len(pvtg_records)
            else "`PVDG`"
            if pvdg_records and region_idx < len(pvdg_records)
            else "none",
            "`PVTW`" if pvtw_records and region_idx < len(pvtw_records) else "none",
            salinity,
        )

    assert phases is not None
    if phases.dissolved_gas_in_water and not any(
        region.tables.gas is not None and region.tables.gas.has_solubility_in_water
        for region in regions.values()
    ):
        warnings.warn(
            "The deck dissolves gas in water (`DISGASW`), but BORES only computes that for CO2 "
            "storage (`CO2STORE`). The run has no gas dissolving in water.",
            UserWarning,
            stacklevel=2,
        )
    return regions
