"""
PVT from tables of numbers, for a case built without a deck.

Each fluid is described by plain columns (lists, tuples or arrays), and `build_pvt` returns the
`PVT` a `BlackOil` takes. The tables are built by the same functions a deck's `PVTO`, `PVDO`,
`PVDG`, `PVTG`, `PVTW` and `DENSITY` are, so equal numbers give equal tables.

Units are those of `unit_system`:

| Quantity | FIELD | METRIC | LAB | SI |
| --- | --- | --- | --- | --- |
| pressure | psia | bar | atm | Pa |
| viscosity | cP | cP | cP | Pa·s |
| density | lbm/ft³ | kg/m³ | g/cm³ | kg/m³ |
| oil and water FVF | rb/STB | rm³/sm³ | rcc/scc | rm³/sm³ |
| compressibility, viscosibility | 1/psi | 1/bar | 1/atm | 1/Pa |

A FIELD table states gas amounts in more than one way (`Mscf` or `scf`), so the unit of a
solution gas-oil ratio, a gas formation volume factor or a vaporized oil-gas ratio is said next to
the numbers. It may be left out in the other unit systems, which have one unit each.
"""

import typing

import attrs
import numpy as np
import numpy.typing as npt

from bores.blackoil.pvt.data import PVTDataSet
from bores.blackoil.pvt.regions import (
    PVT,
    PVTRegion,
    build_gas_data_from_pvdg,
    build_gas_data_from_pvtg,
    build_oil_data_from_pvdo,
    build_oil_data_from_pvto,
    build_water_data_from_pvtw,
)
from bores.blackoil.pvt.static import StaticPVT
from bores.blackoil.pvt.tables import PVTTables
from bores.constants import c
from bores.errors import ValidationError
from bores.reservoir.temperature import TemperatureSpec
from bores.types import (
    Boolean,
    InterpolationMethod,
    Number,
    NumberArray,
    OneDimension,
    PVTExtrapolation,
    UnitSystem,
)

__all__ = [
    "DeadOil",
    "DryGas",
    "GasFVFUnit",
    "GasOilRatioUnit",
    "LiveOil",
    "OilGasRatioUnit",
    "SurfaceDensities",
    "WaterPVT",
    "WetGas",
    "build_pvt",
    "build_pvt_region",
]

GasOilRatioUnit = typing.Literal["scf/STB", "Mscf/STB", "sm3/sm3", "scc/scc"]
"""The unit of a solution gas-oil ratio (`Rs`)."""

GasFVFUnit = typing.Literal["rb/Mscf", "rb/scf", "ft3/scf", "rm3/sm3", "rcc/scc"]
"""The unit of a gas formation volume factor (`Bg`)."""

OilGasRatioUnit = typing.Literal["STB/Mscf", "STB/scf", "sm3/sm3", "scc/scc"]
"""The unit of a vaporized oil-gas ratio (`Rv`)."""


def to_column(values: npt.ArrayLike) -> NumberArray[OneDimension]:
    """
    Reads one column of a table.

    :param values: A list, tuple or array of numbers.
    :returns: The column as a one-dimensional double array.
    :raises ValidationError: If it is not a flat column of finite numbers.
    """
    try:
        column = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"A table column must hold numbers only: {exc}") from exc
    if column.ndim != 1:
        raise ValidationError(
            f"A table column must be one list of numbers; got {column.ndim} dimensions."
        )
    if not np.all(np.isfinite(column)):
        raise ValidationError("A table column holds a value that is not a finite number.")
    return column  # type: ignore[return-value]


def check_same_length(table: typing.Any) -> None:
    """
    :param table: A table whose array fields are its columns.
    :raises ValidationError: If the columns differ in length.
    """
    lengths = {
        field.name: len(value)
        for field in attrs.fields(type(table))
        if isinstance(value := getattr(table, field.name), np.ndarray)
    }
    if len(set(lengths.values())) > 1:
        described = ", ".join(f"`{name}` {length}" for name, length in lengths.items())
        raise ValidationError(
            f"The columns of `{type(table).__name__}` must be equally long; got {described}."
        )


def make_records(**columns: NumberArray[OneDimension]) -> list[dict[str, float]]:
    """
    Turns columns into the row records the table builders read.

    :param columns: Equally long columns by the name of the record item.
    :returns: One record per row.
    """
    names = tuple(columns)
    return [
        dict(zip(names, row, strict=True))
        for row in zip(*(column.tolist() for column in columns.values()), strict=True)
    ]


def get_deck_unit_factor(
    *,
    name: str,
    unit: str | None,
    unit_system: UnitSystem,
    field_factors: typing.Mapping[str, float],
    metric_unit: str,
    lab_unit: str,
) -> float:
    """
    Gets what turns numbers in `unit` into the unit a deck of `unit_system` states them in.

    :param name: The column, for messages.
    :param unit: The unit the numbers are in, or `None` where the unit system has only one.
    :param unit_system: The unit system of the tables.
    :param field_factors: The factor of each unit a FIELD table may be stated in.
    :param metric_unit: The one unit of METRIC and SI.
    :param lab_unit: The one unit of LAB.
    :returns: The factor.
    :raises ValidationError: If the unit is not one of the unit system's, or is left out in FIELD.
    """
    if unit_system == UnitSystem.FIELD:
        factors = field_factors
    else:
        factors = {lab_unit if unit_system == UnitSystem.LAB else metric_unit: 1.0}

    choices = " or ".join(repr(choice) for choice in factors)
    if unit is None:
        if unit_system == UnitSystem.FIELD:
            raise ValidationError(f"Say what unit {name} is in: {choices}.")
        return 1.0

    factor = factors.get(unit)
    if factor is None:
        raise ValidationError(
            f"{name} cannot be in {unit!r} in {unit_system.value} units; use {choices}."
        )
    return factor


def get_gas_fvf_factor(unit: GasFVFUnit | None, *, unit_system: UnitSystem) -> float:
    """
    :param unit: The unit of the gas formation volume factors.
    :param unit_system: The unit system of the tables.
    :returns: What turns them into a deck's unit (rb/Mscf in FIELD).
    """
    return get_deck_unit_factor(
        name="`fvf_unit` (gas formation volume factor)",
        unit=unit,
        unit_system=unit_system,
        field_factors={
            "rb/Mscf": 1.0,
            "rb/scf": c.MSCF_TO_SCF,
            "ft3/scf": c.MSCF_TO_SCF / c.BARRELS_TO_CUBIC_FEET,
        },
        metric_unit="rm3/sm3",
        lab_unit="rcc/scc",
    )


@attrs.frozen(kw_only=True, slots=True)
class LiveOil:
    """
    Oil with dissolved gas, as `PVTO` describes it: one row per `(Rs, pressure)`.

    Rows with the same `solution_gor` form a branch. Its lowest pressure is the bubble point of
    that `Rs`, and the rows above it are the undersaturated oil. At least two values of
    `solution_gor` are needed, and one of them needs an undersaturated row.
    """

    solution_gor: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """`Rs` of each row, in `solution_gor_unit`."""

    pressure: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Pressure of each row."""

    fvf: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Oil formation volume factor of each row."""

    viscosity: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Oil viscosity of each row."""

    solution_gor_unit: GasOilRatioUnit | None = None
    """The unit of `solution_gor`. Must be given in FIELD units."""

    def __attrs_post_init__(self) -> None:
        check_same_length(self)

    def to_records(self, *, unit_system: UnitSystem) -> list[dict[str, float]]:
        """
        :param unit_system: The unit system of the tables.
        :returns: The rows as `PVTO` records, in a deck's units.
        """
        factor = get_deck_unit_factor(
            name="`solution_gor_unit`",
            unit=self.solution_gor_unit,
            unit_system=unit_system,
            field_factors={"Mscf/STB": 1.0, "scf/STB": c.SCF_TO_MSCF},
            metric_unit="sm3/sm3",
            lab_unit="scc/scc",
        )
        return make_records(
            solution_gor=self.solution_gor * factor,  # type: ignore[arg-type]
            pressure=self.pressure,
            fvf=self.fvf,
            viscosity=self.viscosity,
        )


@attrs.frozen(kw_only=True, slots=True)
class DeadOil:
    """Oil with no dissolved gas, as `PVDO` describes it: one row per pressure, at least two."""

    pressure: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Pressure of each row."""

    fvf: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Oil formation volume factor of each row."""

    viscosity: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Oil viscosity of each row."""

    def __attrs_post_init__(self) -> None:
        check_same_length(self)

    def to_records(self) -> list[dict[str, float]]:
        """:returns: The rows as `PVDO` records."""
        return make_records(pressure=self.pressure, fvf=self.fvf, viscosity=self.viscosity)


@attrs.frozen(kw_only=True, slots=True)
class DryGas:
    """Gas with no vaporized oil, as `PVDG` describes it: one row per pressure, at least two."""

    pressure: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Pressure of each row."""

    fvf: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Gas formation volume factor of each row, in `fvf_unit`."""

    viscosity: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Gas viscosity of each row."""

    fvf_unit: GasFVFUnit | None = None
    """The unit of `fvf`. Must be given in FIELD units."""

    def __attrs_post_init__(self) -> None:
        check_same_length(self)

    def to_records(self, *, unit_system: UnitSystem) -> list[dict[str, float]]:
        """
        :param unit_system: The unit system of the tables.
        :returns: The rows as `PVDG` records, in a deck's units.
        """
        factor = get_gas_fvf_factor(self.fvf_unit, unit_system=unit_system)
        return make_records(
            pressure=self.pressure,
            fvf=self.fvf * factor,  # type: ignore[arg-type]
            viscosity=self.viscosity,
        )


@attrs.frozen(kw_only=True, slots=True)
class WetGas:
    """
    Gas with vaporized oil, as `PVTG` describes it: one row per `(pressure, Rv)`.

    Rows with the same `pressure` form a branch. Its largest `Rv` is the dew point of that
    pressure. At least two pressures are needed.
    """

    pressure: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Pressure of each row."""

    vaporized_ogr: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """`Rv` of each row, in `vaporized_ogr_unit`."""

    fvf: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Gas formation volume factor of each row, in `fvf_unit`."""

    viscosity: NumberArray[OneDimension] = attrs.field(converter=to_column)
    """Gas viscosity of each row."""

    vaporized_ogr_unit: OilGasRatioUnit | None = None
    """The unit of `vaporized_ogr`. Must be given in FIELD units."""

    fvf_unit: GasFVFUnit | None = None
    """The unit of `fvf`. Must be given in FIELD units."""

    def __attrs_post_init__(self) -> None:
        check_same_length(self)

    def to_records(self, *, unit_system: UnitSystem) -> list[dict[str, float]]:
        """
        :param unit_system: The unit system of the tables.
        :returns: The rows as `PVTG` records, in a deck's units.
        """
        ratio_factor = get_deck_unit_factor(
            name="`vaporized_ogr_unit`",
            unit=self.vaporized_ogr_unit,
            unit_system=unit_system,
            field_factors={"STB/Mscf": 1.0, "STB/scf": c.MSCF_TO_SCF},
            metric_unit="sm3/sm3",
            lab_unit="scc/scc",
        )
        fvf_factor = get_gas_fvf_factor(self.fvf_unit, unit_system=unit_system)
        return make_records(
            pressure=self.pressure,
            vaporized_ogr=self.vaporized_ogr * ratio_factor,  # type: ignore[arg-type]
            fvf=self.fvf * fvf_factor,  # type: ignore[arg-type]
            viscosity=self.viscosity,
        )


@attrs.frozen(kw_only=True, slots=True)
class WaterPVT:
    """Water as `PVTW` describes it: its properties at one pressure, and how they change."""

    reference_pressure: Number
    """The pressure the other values are stated at."""

    fvf: Number
    """Water formation volume factor at `reference_pressure`."""

    compressibility: Number
    """Water compressibility."""

    viscosity: Number
    """Water viscosity at `reference_pressure`."""

    viscosibility: Number = 0.0
    """Relative change of the viscosity with pressure. 0 holds the viscosity constant."""

    salinity: Number = 0.0
    """Salinity in ppm NaCl."""


@attrs.frozen(kw_only=True, slots=True)
class SurfaceDensities:
    """Densities at stock-tank conditions, as `DENSITY` gives them. Give those of the fluids there are."""

    oil: Number | None = None
    """Density of the oil."""

    water: Number | None = None
    """Density of the water."""

    gas: Number | None = None
    """Density of the gas."""


def check_densities(
    densities: SurfaceDensities, *, needed: typing.Iterable[tuple[str, str]]
) -> None:
    """
    :param densities: The densities given.
    :param needed: The name of each density needed and what needs it.
    :raises ValidationError: If a density needed is missing or not positive.
    """
    for name, reason in needed:
        value = getattr(densities, name)
        if value is None or not value > 0:
            raise ValidationError(
                f"`densities.{name}` must be positive, as {reason}; got {value}."
            )


def build_pvt_region(
    *,
    densities: SurfaceDensities,
    temperature: TemperatureSpec,
    oil: LiveOil | DeadOil | None = None,
    gas: DryGas | WetGas | None = None,
    water: WaterPVT | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
    interpolation_method: InterpolationMethod = "linear",
    validate: Boolean = True,
    warn_on_extrapolation: Boolean = False,
    pvt_extrapolation: PVTExtrapolation = "linear",
) -> PVTRegion:
    """
    Builds the PVT of one region from the fluids in it.

    A model of several regions is `PVT({1: build_pvt_region(...), 2: build_pvt_region(...)})`.

    :param densities: Stock-tank densities of the fluids given. A wet gas needs the oil's too, and
        live oil the gas's.
    :param temperature: Reservoir temperature, as a number or a temperature specification.
    :param oil: The oil, `None` for a model without oil.
    :param gas: The gas, `None` for a model without gas.
    :param water: The water, `None` for a model without water.
    :param unit_system: Unit system of every number given.
    :param interpolation_method: `"linear"` or `"cubic"`.
    :param validate: Whether the tables are checked for physical consistency.
    :param warn_on_extrapolation: Whether a query outside a table is logged.
    :param pvt_extrapolation: What linear tables do outside their pressures.
    :returns: The region, in `unit_system`.
    :raises ValidationError: If no fluid is given, a column or a unit is not usable, or a density
        that is needed is missing.
    """
    if oil is None and gas is None and water is None:
        raise ValidationError("Give at least one of `oil`, `gas` and `water`.")

    needed: list[tuple[str, str]] = []
    if oil is not None:
        needed.append(("oil", "there is oil"))
    if isinstance(oil, LiveOil):
        needed.append(("gas", "the density of live oil holds its dissolved gas"))
    if gas is not None:
        needed.append(("gas", "there is gas"))
    if isinstance(gas, WetGas):
        needed.append(("oil", "the density of wet gas holds its vaporized oil"))
    if water is not None:
        needed.append(("water", "there is water"))
    check_densities(densities, needed=needed)

    density_record = attrs.asdict(densities)
    shared: dict[str, typing.Any] = dict(
        density_record=density_record,
        temperature=temperature,
        unit_system=unit_system,
        interpolation_method=interpolation_method,
    )
    oil_data = gas_data = water_data = None
    if isinstance(oil, LiveOil):
        oil_data = build_oil_data_from_pvto(oil.to_records(unit_system=unit_system), **shared)
    elif oil is not None:
        oil_data = build_oil_data_from_pvdo(oil.to_records(), **shared)

    if isinstance(gas, WetGas):
        gas_data = build_gas_data_from_pvtg(gas.to_records(unit_system=unit_system), **shared)
    elif gas is not None:
        gas_data = build_gas_data_from_pvdg(gas.to_records(unit_system=unit_system), **shared)

    salinity = 0.0
    if water is not None:
        salinity = water.salinity
        record = attrs.asdict(water)
        del record["salinity"]
        water_data = build_water_data_from_pvtw(record, salinity=salinity, **shared)

    static = StaticPVT(
        stock_tank_oil_density=densities.oil if oil is not None else None,
        stock_tank_water_density=densities.water,
        stock_tank_gas_density=densities.gas,
        water_reference_pressure=None if water is None else water.reference_pressure,
        water_reference_fvf=None if water is None else water.fvf,
        water_reference_compressibility=None if water is None else water.compressibility,
        water_reference_viscosity=None if water is None else water.viscosity,
        water_viscosibility=None if water is None else water.viscosibility,
        water_salinity=salinity,
        unit_system=unit_system,
    )
    tables = PVTTables.from_dataset(
        PVTDataSet(oil=oil_data, gas=gas_data, water=water_data),
        interpolation_method=interpolation_method,
        validate=bool(validate),
        warn_on_extrapolation=bool(warn_on_extrapolation),
        pvt=static,
        pvt_extrapolation=pvt_extrapolation,
    )
    return PVTRegion(static=static, tables=tables, unit_system=unit_system)


def build_pvt(
    *,
    densities: SurfaceDensities,
    temperature: TemperatureSpec,
    oil: LiveOil | DeadOil | None = None,
    gas: DryGas | WetGas | None = None,
    water: WaterPVT | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
    interpolation_method: InterpolationMethod = "linear",
    validate: Boolean = True,
    warn_on_extrapolation: Boolean = False,
    pvt_extrapolation: PVTExtrapolation = "linear",
) -> PVT:
    """
    Builds the `PVT` of a model with one PVT region, which is what `BlackOil` takes.

    The arguments are those of `build_pvt_region`.

    :returns: The PVT, with the one region numbered 1.
    :raises ValidationError: As `build_pvt_region` does.
    """
    region = build_pvt_region(
        densities=densities,
        temperature=temperature,
        oil=oil,
        gas=gas,
        water=water,
        unit_system=unit_system,
        interpolation_method=interpolation_method,
        validate=validate,
        warn_on_extrapolation=warn_on_extrapolation,
        pvt_extrapolation=pvt_extrapolation,
    )
    return PVT(regions={1: region})
