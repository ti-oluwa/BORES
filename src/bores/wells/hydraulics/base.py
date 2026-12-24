"""Shared wellbore hydraulics primitives."""

import math
import typing

import numba
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.constants import c
from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
    ThreeDimensions,
    TwoDimensions,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import get_conversion_factors
from bores.wells.state import ConnectionSample, ConnectionSampleDerivatives

if typing.TYPE_CHECKING:
    from bores.wells.hydraulics.tubing_fluids import TubingFluidTable

__all__ = [
    "UNIT_SYSTEMS_BY_TAG",
    "UNIT_SYSTEM_TAGS",
    "BranchTree",
    "ConnectionDerivatives",
    "ConnectionFluids",
    "ConnectionWalk",
    "PressureDrop",
    "SurfaceSample",
    "WellBoreModel",
    "WellBoreModelOptions",
    "combine_segment_drop",
    "compile_connection_derivatives",
    "compile_connection_fluids",
    "compute_acceleration_drop",
    "compute_friction_factor",
    "compute_hydrostatic_pressure",
    "compute_mixture_density",
    "compute_mixture_velocity",
    "compute_mixture_viscosity",
    "compute_segment_pressure_drop",
    "compute_static_hydrostatic_drop",
    "compute_static_mixture_density",
    "compute_superficial_velocity",
    "compute_surface_mixture_density",
    "compute_surface_mixture_viscosity",
    "compute_swamee_jain_friction_factor",
    "get_gravitational_acceleration",
    "get_hydrostatic_divisor",
    "get_unit_system_constant",
    "make_single_bore_tree",
    "plan_connection_walk",
    "plan_tree_walk",
    "pool_liquid_phase",
    "require_static_column_density",
    "require_two_phase_surface_properties",
    "smooth_step",
]

WellBoreModelOptions = typing.TypeVar("WellBoreModelOptions")
"""A wellbore models's own config type"""


class PressureDrop(typing.NamedTuple):
    """Pressure drop across one tubing segment, split by physical mechanism."""

    hydrostatic: Number
    """Pressure change from the weight of the fluid column."""

    friction: Number
    """Pressure loss from friction against the tubing wall."""

    acceleration: Number
    """Pressure change from the fluid speeding up or slowing down along the segment. Zero for a
    correlation that neglects it, which is every one except Beggs & Brill."""

    @property
    def total(self) -> Number:
        """Returns the combined pressure drop across the segment."""
        return self.hydrostatic + self.friction + self.acceleration


class SurfaceSample(typing.NamedTuple):
    """
    Fluid properties at surface conditions, for computing tubing head pressure.

    Anything not given is `NaN`.
    """

    density: Number = math.nan
    """Mixture density at surface conditions. Required unless `densities` is given."""

    viscosity: Number = math.nan
    """Mixture viscosity at surface conditions. Required unless `viscosities` is given."""

    densities: PhaseValues = PhaseValues(oil=math.nan, water=math.nan, gas=math.nan)
    """
    Density of each phase at surface conditions. Required for a
    two-phase slip correlation such as Beggs & Brill.
    """

    viscosities: PhaseValues = PhaseValues(oil=math.nan, water=math.nan, gas=math.nan)
    """
    Viscosity of each phase at surface conditions. Required for a
    two-phase slip correlation such as Beggs & Brill.
    """

    gas_liquid_surface_tension: Number = math.nan
    """
    Surface tension between the gas and liquid phases. Required for a
    two-phase slip correlation such as Beggs & Brill.
    """


class WellBoreModel(typing.NamedTuple):
    """
    A wellbore hydraulics model: which correlation to use, and its configuration.
    """

    name: str
    """Which correlation this is: `"homogeneous"`, `"beggs_and_brill"`, or `"hagedorn_brown"`."""

    options: typing.Any
    """Wellbore model's/correlation's configuration."""

    tubing_fluid_table: "TubingFluidTable | None" = None
    """
    The fluid properties of the tubing against pressure. With them, the tubing head pressure is
    found by marching up the tubing with the fluids of each segment at its own pressure, from
    surface-condition rates. Without them, the tubing is taken as one segment, with the surface
    fluid properties of a `SurfaceSample`.
    """

    use_tubing_fluid_table: Boolean = False
    """
    Whether the pressure at each connection is also found with the fluids read from
    `tubing_fluid_table` at the pressure in the wellbore, rather than at the pressure of the connected
    cell. Gas that expands and gas that comes out of solution in the wellbore then count in the
    velocities and densities between connections. Off by default, because the rates and the
    pressures then depend on each other more strongly, and a well probed at a very low flowing
    pressure can fail to converge.
    """

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts this model to a different unit system.

        :param target: Target unit system.
        :param table: Optional custom unit-conversion table, forwarded to `options.convert`.
        :returns: This model, with `options` converted to `target`.
        :raises ValueError: If `options` has no `convert` method.
        :raises ValidationError: If the model has `tubing_fluid_table` in another unit system. Build
            them again for `target` with `build_tubing_fluid_table`.
        """
        if not hasattr(self.options, "convert"):
            raise ValueError(
                f"{self.__class__.__name__} {self.name!r}'s options ({type(self.options).__name__}) "
                "has no convert method."
            )
        if self.tubing_fluid_table is not None and self.tubing_fluid_table.unit_system != target:
            raise ValidationError(
                f"This model's tubing fluids are in {self.tubing_fluid_table.unit_system.value} units. "
                f"Build them again for {target.value} units with `build_tubing_fluid_table`."
            )
        return self._replace(options=self.options.convert(target, table=table))  # type: ignore[attr-defined]


@numba.njit(cache=True, error_model="numpy")
def compute_mixture_density(rates: PhaseValues, densities: PhaseValues) -> Number:
    """
    Computes the no-slip, rate-weighted mixture density of a multiphase stream.

    :param rates: Rate of each phase.
    :param densities: Density of each phase, at the same condition as `rates`.
    :returns: Mixture density.
    :raises ValueError: If `rates` sums to zero. Use
        `compute_static_hydrostatic_drop` for a well with no flow.
    """
    total_rate = rates.oil + rates.water + rates.gas
    if total_rate == 0:
        raise ValueError("`rates` sums to zero; use the static no-flow case instead")
    return (
        rates.oil * densities.oil + rates.water * densities.water + rates.gas * densities.gas
    ) / total_rate


@numba.njit(cache=True, error_model="numpy")
def compute_mixture_viscosity(rates: PhaseValues, viscosities: PhaseValues) -> Number:
    """
    Computes the no-slip, rate-weighted mixture viscosity of a multiphase stream.

    :param rates: Rate of each phase.
    :param viscosities: Viscosity of each phase, at the same condition as `rates`.
    :returns: Mixture viscosity.
    :raises ValueError: If `rates` sums to zero. Use
        `compute_static_hydrostatic_drop` for a well with no flow.
    """
    total_rate = rates.oil + rates.water + rates.gas
    if total_rate == 0:
        raise ValueError("`rates` sums to zero; use the static no-flow case instead")
    return (
        rates.oil * viscosities.oil + rates.water * viscosities.water + rates.gas * viscosities.gas
    ) / total_rate


@numba.njit(cache=True, error_model="numpy")
def compute_superficial_velocity(
    rate: Number, tubing_inner_diameter: Number, rate_time_factor: Number
) -> Number:
    """
    Converts a single phase's rate to a superficial velocity in tubing.

    :param rate: Phase rate at reservoir conditions, in the model's own
        unit system's own reporting time unit (day for FIELD/METRIC,
        hour for LAB, second for SI - see `UnitConversionFactors.time`).
    :param tubing_inner_diameter: Tubing inner diameter, in the model's
        own unit system's length unit.
    :param rate_time_factor: `c.RATE_TIME_FACTOR_<unit_system>` -
        seconds per that system's own time unit. Converts `rate` to a
        per-second rate, so the resulting velocity is per second,
        matching the per-second `gravitational_acceleration` every
        wellbore correlation's hydrostatic term already uses, in every
        unit system (FIELD: ft/s; METRIC/SI: m/s; LAB: cm/s).
    :returns: Superficial velocity, per second, in the model's own
        unit system's length unit.
    :raises ValueError: If `tubing_inner_diameter` isn't positive.
    """
    if tubing_inner_diameter <= 0.0:
        raise ValueError("`tubing_inner_diameter` must be positive")
    cross_sectional_area = math.pi * (tubing_inner_diameter / 2.0) ** 2
    return (rate * rate_time_factor) / cross_sectional_area


@numba.njit(cache=True, error_model="numpy")
def compute_mixture_velocity(
    rates: PhaseValues, tubing_inner_diameter: Number, rate_time_factor: Number
) -> Number:
    """
    Computes the no-slip superficial velocity of a multiphase stream in tubing.

    :param rates: Rate of each phase at reservoir conditions, in
        the model's own unit system's own reporting time unit.
    :param tubing_inner_diameter: Tubing inner diameter.
    :param rate_time_factor: `c.RATE_TIME_FACTOR_<unit_system>` - see `compute_superficial_velocity`.
    :returns: Mixture velocity, per second.
    :raises ValueError: If `tubing_inner_diameter` isn't positive.
    """
    total_rate = rates.oil + rates.water + rates.gas
    return compute_superficial_velocity(
        rate=total_rate,
        tubing_inner_diameter=tubing_inner_diameter,
        rate_time_factor=rate_time_factor,
    )


@numba.njit(cache=True, error_model="numpy")
def _value_of_absent_phase(value: Number, rate: Number) -> Number:
    """
    :param value: A property of a phase at surface conditions, `NaN` if not given.
    :param rate: The rate of that phase.
    :returns: `0` for a missing property of a phase that does not flow, since that phase adds
        nothing to the mixture, otherwise `value` (so a missing property of a flowing phase stays
        `NaN`).
    """
    if math.isnan(value) and rate == 0.0:
        return 0.0
    return value


@numba.njit(cache=True, error_model="numpy")
def compute_surface_mixture_density(
    density: Number, densities: PhaseValues, rates: PhaseValues
) -> Number:
    """
    Gets the surface mixture density, working it out from the phase densities if no mixture
    density was given.

    :param density: Mixture density at surface conditions, or `NaN` if not given.
    :param densities: Density of each phase at surface conditions, `NaN` if not given.
    :param rates: Rate of each phase, at surface conditions.
    :returns: Mixture density at surface conditions.
    :raises ValueError: If neither a mixture density nor all three phase densities were given.
    """
    if not math.isnan(density):
        return density
    # A phase the system does not have has no density and no rate, and adds nothing to the mix
    oil = _value_of_absent_phase(densities.oil, rates.oil)
    water = _value_of_absent_phase(densities.water, rates.water)
    gas = _value_of_absent_phase(densities.gas, rates.gas)
    if math.isnan(oil) or math.isnan(water) or math.isnan(gas):
        raise ValueError("Surface mixture density computation needs `density` or `densities`")
    return compute_mixture_density(
        rates=rates, densities=PhaseValues(oil=oil, water=water, gas=gas)
    )


@numba.njit(cache=True, error_model="numpy")
def compute_surface_mixture_viscosity(
    viscosity: Number, viscosities: PhaseValues, rates: PhaseValues
) -> Number:
    """
    Gets the surface mixture viscosity, working it out from the phase viscosities if no mixture
    viscosity was given.

    :param viscosity: Mixture viscosity at surface conditions, or `NaN` if not given.
    :param viscosities: Viscosity of each phase at surface conditions, `NaN` if not given.
    :param rates: Rate of each phase, at surface conditions.
    :returns: Mixture viscosity at surface conditions.
    :raises ValueError: If neither a mixture viscosity nor all three phase viscosities were given.
    """
    if not math.isnan(viscosity):
        return viscosity
    oil = _value_of_absent_phase(viscosities.oil, rates.oil)
    water = _value_of_absent_phase(viscosities.water, rates.water)
    gas = _value_of_absent_phase(viscosities.gas, rates.gas)
    if math.isnan(oil) or math.isnan(water) or math.isnan(gas):
        raise ValueError(
            "Surface mixture viscosity computation needs `viscosity` or `viscosities`"
        )
    return compute_mixture_viscosity(
        rates=rates, viscosities=PhaseValues(oil=oil, water=water, gas=gas)
    )


@numba.njit(cache=True, error_model="numpy")
def require_two_phase_surface_properties(
    densities: PhaseValues,
    viscosities: PhaseValues,
    gas_liquid_surface_tension: Number,
) -> None:
    """
    Checks that the surface properties a two-phase slip correlation needs were given.

    :param densities: Density of each phase at surface conditions.
    :param viscosities: Viscosity of each phase at surface conditions.
    :param gas_liquid_surface_tension: Surface tension between the gas and liquid phases.
    :raises ValueError: If any of them is `NaN`.
    """
    if math.isnan(densities.oil) or math.isnan(densities.water) or math.isnan(densities.gas):
        raise ValueError("`densities` is required for a two-phase wellbore model.")
    if math.isnan(viscosities.oil) or math.isnan(viscosities.water) or math.isnan(viscosities.gas):
        raise ValueError("`viscosities` is required for a two-phase wellbore model.")
    if math.isnan(gas_liquid_surface_tension):
        raise ValueError(
            "`gas_liquid_surface_tension` is required for a two-phase wellbore model."
        )


@numba.njit(cache=True, error_model="numpy")
def require_static_column_density(density: Number) -> Number:
    """
    Gets the density of the fluid column in a well with no flow.

    With no flow there are no rates to weight the phases by, so the column's density has to be
    given directly.

    :param density: Mixture density at surface conditions, `NaN` if not given.
    :returns: The same density.
    :raises ValueError: If no density was given.
    """
    if math.isnan(density):
        raise ValueError(
            "A well with no flow needs `density` to give the density of the fluid column."
        )
    return density


@numba.njit(cache=True, error_model="numpy")
def smooth_step(fraction: Number) -> Number:
    """
    Eases from zero to one as `fraction` goes from zero to one, with no slope at either end, so a
    blend that uses it joins the values on each side of it without a corner.

    :param fraction: Position across the blend. Values outside zero to one are treated as the
        nearest end.
    :returns: The weight of the second of the two values being blended.
    """
    clamped = min(max(fraction, 0.0), 1.0)
    return clamped * clamped * (3.0 - 2.0 * clamped)


@numba.njit(cache=True, error_model="numpy")
def compute_swamee_jain_friction_factor(
    reynolds_number: Number, relative_roughness: Number
) -> Number:
    """
    Computes the Darcy friction factor of turbulent flow with the explicit Swamee-Jain
    approximation of the Colebrook equation. It accounts for tubing roughness and stays within
    about 1.5% of the Colebrook equation for a relative roughness up to 1e-3.

    :param reynolds_number: Reynolds number of the flow. Must be positive.
    :param relative_roughness: Tubing roughness divided by tubing inner diameter. `0.0` for a
        smooth pipe.
    :returns: Darcy friction factor.
    """
    return 0.25 / (math.log10(relative_roughness / 3.7 + 5.74 / reynolds_number**0.9)) ** 2


@numba.njit(cache=True, error_model="numpy")
def compute_friction_factor(
    reynolds_number: Number,
    relative_roughness: Number,
    method: Integer,
    laminar_reynolds_limit: Number,
    turbulent_reynolds_limit: Number,
    friction_max_iterations: Integer,
    friction_tolerance: Number,
) -> Number:
    """
    Computes the Darcy friction factor for flow in tubing.

    The simplified correlation is continuous in the Reynolds number. Flow below the laminar
    limit has `f = 64 / Re`. Flow above the turbulent limit has the Swamee-Jain value, which
    accounts for roughness. Between the two limits the friction factor changes in a straight
    line with the Reynolds number from one to the other.

    :param reynolds_number: Reynolds number of the flow. Must be positive.
    :param relative_roughness: Tubing roughness divided by tubing inner
        diameter. `0.0` for a smooth pipe.
    :param method: `0` for the simplified correlation, `1` for
        Colebrook iteration.
    :param laminar_reynolds_limit: Reynolds number below which flow is
        treated as laminar. Only used by the simplified correlation.
    :param turbulent_reynolds_limit: Reynolds number above which flow is
        treated as fully turbulent. Only used by the simplified correlation.
    :param friction_max_iterations: Maximum iterations. Only used by Colebrook.
    :param friction_tolerance: Convergence tolerance. Only used by Colebrook.
    :returns: Darcy friction factor.
    :raises ValueError: If `reynolds_number` isn't positive.
    """
    if reynolds_number <= 0.0:
        raise ValueError("`reynolds_number` must be positive")

    if method == 0:
        if reynolds_number <= laminar_reynolds_limit:
            return 64.0 / reynolds_number
        if reynolds_number >= turbulent_reynolds_limit:
            return compute_swamee_jain_friction_factor(
                reynolds_number=reynolds_number, relative_roughness=relative_roughness
            )
        laminar_edge = 64.0 / laminar_reynolds_limit
        turbulent_edge = compute_swamee_jain_friction_factor(
            reynolds_number=turbulent_reynolds_limit, relative_roughness=relative_roughness
        )
        weight = (reynolds_number - laminar_reynolds_limit) / (
            turbulent_reynolds_limit - laminar_reynolds_limit
        )
        return laminar_edge + weight * (turbulent_edge - laminar_edge)

    friction_factor = 0.02
    for _ in range(friction_max_iterations):
        rhs = -2.0 * math.log10(
            relative_roughness / 3.7 + 2.51 / (reynolds_number * math.sqrt(friction_factor))
        )
        updated = 1.0 / rhs**2
        if abs(updated - friction_factor) < friction_tolerance:
            friction_factor = updated
            break
        friction_factor = updated
    return friction_factor


def get_unit_system_constant(prefix: str, unit_system: UnitSystem) -> Number:
    """
    Looks up a per-unit-system constant from `bores.constants`.

    :param prefix: The constant's name, without the unit system suffix -
        e.g. `"GRAVITATIONAL_FACTOR"`.
    :param unit_system: Selects which per-system constant to return.
    :returns: `f"{prefix}_{unit_system.name}"` from `bores.constants.c`.
    """
    return getattr(c, f"{prefix}_{unit_system.name.upper()}")


UNIT_SYSTEM_TAGS: typing.Mapping[UnitSystem, int] = {
    unit_system: tag for tag, unit_system in enumerate(UnitSystem)
}
"""
Integer tag of each unit system. A wellbore model keeps its unit system as this tag so that the
tuple passed to jitted functions holds only numbers, which numba reads far faster than an enum.
"""

UNIT_SYSTEMS_BY_TAG: tuple[UnitSystem, ...] = tuple(UnitSystem)
"""Unit system of each tag in `UNIT_SYSTEM_TAGS`."""


def get_gravitational_acceleration(unit_system: UnitSystem) -> Number:
    """
    Returns standard gravity in a unit system's length and time units.

    :param unit_system: The unit system to express it in.
    :returns: Acceleration due to gravity.
    """
    gravity = typing.cast("Number", c.ACCELERATION_DUE_TO_GRAVITY_FEET_PER_SECONDS_SQUARE)
    if unit_system != UnitSystem.FIELD:
        gravity = gravity * get_conversion_factors(UnitSystem.FIELD, unit_system)["length"]
    return gravity


def compute_hydrostatic_pressure(
    *,
    density: Number,
    gravitational_acceleration: Number,
    length: Number,
    unit_system: UnitSystem,
    gravitational_factor: Number | None = None,
    hydrostatic_area_factor: Number | None = None,
) -> Number:
    """
    Computes the hydrostatic pressure of a fluid column.

    :param density: Column density.
    :param gravitational_acceleration: Acceleration due to gravity, in `unit_system`'s units.
    :param length: Column length.
    :param unit_system: The unit system `density`/`gravitational_acceleration`/`length` are in.
    :param gravitational_factor: `c.GRAVITATIONAL_FACTOR_<unit_system>` if not given.
    :param hydrostatic_area_factor: `c.HYDROSTATIC_AREA_FACTOR_<unit_system>` if not given.
    :returns: Hydrostatic pressure, in `unit_system`'s pressure unit.
    """
    resolved_gravitational_constant = (
        gravitational_factor
        if gravitational_factor is not None
        else get_unit_system_constant(prefix="GRAVITATIONAL_FACTOR", unit_system=unit_system)
    )
    resolved_area_factor = (
        hydrostatic_area_factor
        if hydrostatic_area_factor is not None
        else get_unit_system_constant(prefix="HYDROSTATIC_AREA_FACTOR", unit_system=unit_system)
    )
    return (density * gravitational_acceleration * length) / (
        resolved_gravitational_constant * resolved_area_factor
    )


class ConnectionFluids(typing.NamedTuple):
    """
    Reservoir conditions at every connection of a well, one array per property, in the order of
    the well's connections.

    This is what a well is resolved against. `compile_connection_fluids` builds it from
    `ConnectionSample` objects, one per connection, when that is how the conditions are at hand.
    """

    pressures: NumberArray[OneDimension]
    """Pressure at each connection."""

    gas_liquid_surface_tensions: NumberArray[OneDimension]
    """Gas-liquid surface tension at each connection."""

    oil_densities: NumberArray[OneDimension]
    """Oil density at each connection."""

    water_densities: NumberArray[OneDimension]
    """Water density at each connection."""

    gas_densities: NumberArray[OneDimension]
    """Gas density at each connection."""

    oil_viscosities: NumberArray[OneDimension]
    """Oil viscosity at each connection."""

    water_viscosities: NumberArray[OneDimension]
    """Water viscosity at each connection."""

    gas_viscosities: NumberArray[OneDimension]
    """Gas viscosity at each connection."""

    oil_saturations: NumberArray[OneDimension]
    """Oil saturation at each connection."""

    water_saturations: NumberArray[OneDimension]
    """Water saturation at each connection."""

    gas_saturations: NumberArray[OneDimension]
    """Gas saturation at each connection."""

    oil_mobilities: NumberArray[OneDimension]
    """Reservoir-condition oil mobility at each connection."""

    water_mobilities: NumberArray[OneDimension]
    """Reservoir-condition water mobility at each connection."""

    gas_mobilities: NumberArray[OneDimension]
    """Reservoir-condition gas mobility at each connection."""

    oil_formation_volume_factors: NumberArray[OneDimension]
    """Oil formation volume factor at each connection's current pressure."""

    water_formation_volume_factors: NumberArray[OneDimension]
    """Water formation volume factor at each connection's current pressure."""

    gas_formation_volume_factors: NumberArray[OneDimension]
    """Gas formation volume factor at each connection's current pressure."""

    solution_gas_oil_ratios: NumberArray[OneDimension]
    """Gas the oil holds in solution at each connection, per stock-tank barrel of oil."""

    vaporized_oil_gas_ratios: NumberArray[OneDimension]
    """Oil the gas carries as vapor at each connection, in stock-tank barrels per standard cubic foot."""

    solution_gas_water_ratios: NumberArray[OneDimension]
    """Gas the water holds in solution at each connection, per stock-tank barrel of water."""


class ConnectionDerivatives(typing.NamedTuple):
    """
    How the fluid properties at every connection of a well change with the primary unknowns of the
    connected cell, packed one array per kind of property, in the order of the well's connections.

    The last axis of each array is the unknown: pressure, water saturation, and the third
    unknown (gas saturation, or the variable the solver switches to in its place), in that order.
    A phase axis is ordered oil, water, gas. `ConnectionSampleDerivatives` describes each.
    """

    ds_dx: NumberArray[ThreeDimensions]
    """Shape `(n, 3, 3)`. Phase saturations against the unknowns."""

    dʎ_dx: NumberArray[ThreeDimensions]
    """Shape `(n, 3, 3)`. Phase mobilities against the unknowns."""

    db_dx: NumberArray[ThreeDimensions]
    """Shape `(n, 3, 3)`. Phase formation volume factors against the unknowns."""

    dr_dx: NumberArray[ThreeDimensions]
    """Shape `(n, 3, 3)`. The solution gas-oil ratio, the vaporized oil-gas ratio, then the gas-water ratio, against the unknowns."""

    dρ_dx: NumberArray[ThreeDimensions]
    """Shape `(n, 3, 3)`. Phase densities against the unknowns."""

    dμ_dx: NumberArray[ThreeDimensions]
    """Shape `(n, 3, 3)`. Phase viscosities against the unknowns."""

    dσ_dx: NumberArray[TwoDimensions]
    """Shape `(n, 3)`. The gas-liquid surface tension against the unknowns."""


UNKNOWN_SUFFIXES = ("p", "sw", "sg")
"""Suffix of a derivative against each unknown, in the order of the last axis of `ConnectionDerivatives`."""


def compile_connection_derivatives(
    *, connection_samples: typing.Sequence[ConnectionSample], dtype: npt.DTypeLike = None
) -> ConnectionDerivatives:
    """
    Compiles a well's connection samples into the derivative arrays its derivatives are computed
    from. A sample without derivatives contributes `NaN` for each.

    :param connection_samples: One `ConnectionSample` per connection.
    :param dtype: Array data type. `bores.precision.get_compute_dtype()` if not given.
    :returns: The derivatives at every connection.
    """
    resolved_dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
    count = len(connection_samples)
    missing = ConnectionSampleDerivatives()
    sample_derivatives = [
        missing if sample.derivatives is None else sample.derivatives
        for sample in connection_samples
    ]

    def pack(prefixes: typing.Sequence[str]) -> NumberArray[ThreeDimensions]:
        packed = np.empty((count, len(prefixes), 3), dtype=resolved_dtype)
        for index, derivatives in enumerate(sample_derivatives):
            for row, prefix in enumerate(prefixes):
                for column, suffix in enumerate(UNKNOWN_SUFFIXES):
                    packed[index, row, column] = getattr(derivatives, f"{prefix}_d{suffix}")
        return typing.cast("NumberArray[ThreeDimensions]", packed)

    return ConnectionDerivatives(
        ds_dx=pack(("dso", "dsw", "dsg")),
        dʎ_dx=pack(("dʎo", "dʎw", "dʎg")),
        db_dx=pack(("dbo", "dbw", "dbg")),
        dr_dx=pack(("drs", "drv", "drsw")),
        dρ_dx=pack(("dρo", "dρw", "dρg")),
        dμ_dx=pack(("dμo", "dμw", "dμg")),
        dσ_dx=typing.cast("NumberArray[TwoDimensions]", pack(("dσ",))[:, 0, :]),
    )


def validate_tubing_fluid_options(
    *,
    tubing_fluid_table: "TubingFluidTable | None",
    use_tubing_fluid_table: Boolean,
    unit_system: UnitSystem,
) -> None:
    """
    Checks the tubing fluid options a wellbore model is built with.

    :param tubing_fluid_table: The tubing fluid table, if the model has one.
    :param use_tubing_fluid_table: Whether the table is also used for the connection pressures.
    :param unit_system: The unit system of the model.
    :raises ValidationError: If the table is in another unit system than the model, or the
        connection pressures are to use a table the model does not have.
    """
    if use_tubing_fluid_table and tubing_fluid_table is None:
        raise ValidationError("`use_tubing_fluid_table` needs a `tubing_fluid_table`.")
    if tubing_fluid_table is not None and tubing_fluid_table.unit_system != unit_system:
        raise ValidationError(
            f"`tubing_fluid_table` is in {tubing_fluid_table.unit_system.value} units, but the "
            f"model is in {unit_system.value} units."
        )


class BranchTree(typing.NamedTuple):
    """
    How the branches of one well join, for a walk of its wellbore.

    A well with only a main bore has no laterals, and its walk is a single chain. The arrays of
    the laterals are then empty and `branch_indices` is never read.
    """

    branch_indices: IntArray[OneDimension]
    """The branch each connection is on, `1` for the main bore."""

    branch_numbers: IntArray[OneDimension]
    """The deck branch number of each lateral, `2` or more."""

    branch_parents: IntArray[OneDimension]
    """The branch each lateral leaves."""

    junction_measured_depths: NumberArray[OneDimension]
    """Measured depth on its parent branch at which each lateral leaves it."""

    junction_depths: NumberArray[OneDimension]
    """True vertical depth at which each lateral leaves its parent branch."""


def make_single_bore_tree(*, dtype: npt.DTypeLike = None) -> BranchTree:
    """
    Returns the branch tree of a well with only a main bore.

    :param dtype: Floating-point dtype of the depth arrays.
    :returns: A tree with no laterals.
    """
    resolved_dtype = get_compute_dtype() if dtype is None else dtype
    return BranchTree(
        branch_indices=np.empty(0, dtype=np.int64),
        branch_numbers=np.empty(0, dtype=np.int64),
        branch_parents=np.empty(0, dtype=np.int64),
        junction_measured_depths=np.empty(0, dtype=resolved_dtype),
        junction_depths=np.empty(0, dtype=resolved_dtype),
    )


class ConnectionWalk(typing.NamedTuple):
    """
    The segments of the walk outward from a well's reference depth to every connection, one entry
    per segment, downward walk first.
    """

    connection_indices: NumberArray[OneDimension]
    """
    Index of the connection whose fluids each segment uses. It is the connection the segment ends
    at, or for the half of a segment that a junction splits, the connection at the far end of the
    whole segment.
    """

    previous_indices: NumberArray[OneDimension]
    """
    Node each segment starts at, or `-1` if it starts at the reference depth. The nodes are the
    connections, numbered as they are, and then the junctions of a well with laterals.
    """

    end_nodes: NumberArray[OneDimension]
    """
    Node each segment ends at, whose pressure it finds. For a well with no laterals this is
    `connection_indices`.
    """

    vertical_distances: NumberArray[OneDimension]
    """Vertical extent of each segment."""

    segment_lengths: NumberArray[OneDimension]
    """Length of each segment along the wellbore. Never less than its vertical extent."""

    inclinations_from_vertical: NumberArray[OneDimension]
    """
    Angle of each segment from vertical, in `[0, pi/2]`: the one at which its length covers its
    vertical extent. The weight of the fluid acts over the change in true vertical depth and
    friction over the whole measured length, so a segment that bends takes the angle between its
    two ends, and not that of the bore at either of them.
    """

    geometric_signs: NumberArray[OneDimension]
    """`1` where a segment ends deeper than it starts, `-1` where shallower."""

    carried_oil_rates: NumberArray[OneDimension]
    """
    Oil rate flowing through each segment, at reservoir conditions. Never negative: the direction
    of the flow is in `flow_directions`.
    """

    carried_water_rates: NumberArray[OneDimension]
    """
    Water rate flowing through each segment, at reservoir conditions. Never negative: the
    direction of the flow is in `flow_directions`.
    """

    carried_gas_rates: NumberArray[OneDimension]
    """
    Gas rate flowing through each segment, at reservoir conditions. Never negative: the direction
    of the flow is in `flow_directions`.
    """

    flow_directions: NumberArray[OneDimension]
    """
    `1` where a segment carries flow in the direction of the well's own flow, a producer's flow
    towards the surface and an injector's flow away from it, and `-1` where connections that flow
    against the well have turned the net flow of the segment around.
    """

    walk_signs: NumberArray[OneDimension]
    """
    `1` where the walk through a segment goes against the well's own flow, which is the first
    branch (from the reference out to the far connections), and `-1` where it goes with it, the
    second branch (from the reference up to the surface). Friction always lowers the pressure
    along the flow, so this sets which way it changes the pressure the walk finds, where the
    depth sign `geometric_signs` sets it for the weight of the column.
    """

    node_count: Integer
    """Number of nodes: the connections, and then one junction for each lateral."""

    branch_split: Integer
    """
    Number of segments in the first branch of the walk, the connections at or beyond the
    reference measured depth. The segments from this one on are the connections between the
    reference and the surface.
    """


def compile_connection_fluids(
    *, connection_samples: typing.Sequence[ConnectionSample], dtype: npt.DTypeLike = None
) -> ConnectionFluids:
    """
    Compiles a well's connection samples into the arrays it is resolved against.

    :param connection_samples: One `ConnectionSample` per connection.
    :param dtype: Array data type. `bores.precision.get_compute_dtype()` if not given.
    :returns: The conditions at every connection.
    """
    resolved_dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
    count = len(connection_samples)

    def gather(read: typing.Callable[[ConnectionSample], Number]) -> NumberArray[OneDimension]:
        return typing.cast(
            "NumberArray[OneDimension]",
            np.fromiter((read(sample) for sample in connection_samples), resolved_dtype, count),
        )

    return ConnectionFluids(
        pressures=gather(lambda sample: sample.pressure),
        gas_liquid_surface_tensions=gather(lambda sample: sample.gas_liquid_surface_tension),
        oil_densities=gather(lambda sample: sample.densities.oil),
        water_densities=gather(lambda sample: sample.densities.water),
        gas_densities=gather(lambda sample: sample.densities.gas),
        oil_viscosities=gather(lambda sample: sample.viscosities.oil),
        water_viscosities=gather(lambda sample: sample.viscosities.water),
        gas_viscosities=gather(lambda sample: sample.viscosities.gas),
        oil_saturations=gather(lambda sample: sample.saturations.oil),
        water_saturations=gather(lambda sample: sample.saturations.water),
        gas_saturations=gather(lambda sample: sample.saturations.gas),
        oil_mobilities=gather(lambda sample: sample.mobilities.oil),
        water_mobilities=gather(lambda sample: sample.mobilities.water),
        gas_mobilities=gather(lambda sample: sample.mobilities.gas),
        oil_formation_volume_factors=gather(lambda sample: sample.formation_volume_factors.oil),
        water_formation_volume_factors=gather(
            lambda sample: sample.formation_volume_factors.water
        ),
        gas_formation_volume_factors=gather(lambda sample: sample.formation_volume_factors.gas),
        solution_gas_oil_ratios=gather(lambda sample: sample.solution_gas_oil_ratio),
        vaporized_oil_gas_ratios=gather(lambda sample: sample.vaporized_oil_gas_ratio),
        solution_gas_water_ratios=gather(lambda sample: sample.solution_gas_water_ratio),
    )


def get_hydrostatic_divisor(unit_system: UnitSystem) -> Number:
    """
    Returns the divisor that turns `density * gravity * length` into a pressure in `unit_system`: the
    product of its gravitational factor and hydrostatic area factor, as the constants are set
    now.

    :param unit_system: The unit system the column is in.
    :returns: The divisor.
    """
    return get_unit_system_constant(
        prefix="GRAVITATIONAL_FACTOR", unit_system=unit_system
    ) * get_unit_system_constant(prefix="HYDROSTATIC_AREA_FACTOR", unit_system=unit_system)


@numba.njit(cache=True, inline="always", error_model="numpy")
def combine_segment_drop(
    drop: PressureDrop, geometric_sign: Number, friction_direction: Number
) -> Number:
    """
    Returns the change in pressure along a segment of the walk, from its pressure drop.

    The weight of the column changes the pressure by `geometric_sign` times its drop, and friction
    by `friction_direction` times its own. The acceleration drop is the share of the drop already
    there that the gas speeding up adds, so it scales the sum.

    :param drop: The segment's pressure drop.
    :param geometric_sign: `1` if the far end of the segment is deeper than the near end, `-1` if
        it is shallower.
    :param friction_direction: `1` where the walk goes against the flow of a producer, `-1`
        where it goes with it, turned around for an injector or where the net flow has reversed.
    :returns: The change in pressure from the near end to the far end of the segment.
    """
    change = geometric_sign * drop.hydrostatic + friction_direction * drop.friction
    aligned = drop.hydrostatic + drop.friction
    if drop.acceleration == 0.0 or aligned <= 0.0:
        return change
    return change * (1.0 + drop.acceleration / aligned)


@numba.njit(cache=True, error_model="numpy")
def get_flow_magnitudes(
    oil_rate: Number, water_rate: Number, gas_rate: Number
) -> tuple[Number, Number, Number, Number]:
    """
    Turns the signed net rate of each phase through a segment into the rates a wellbore
    correlation takes, and the direction of the flow.

    Connections that flow against the well can leave a segment with phases that flow in opposite
    directions. The composition of the stream is then taken from the size of each phase's rate,
    and its size and direction from the net of all three, so a segment whose phases all flow the
    same way is passed on unchanged apart from the sign.

    :param oil_rate: Net oil rate through the segment, positive in the direction of the well's
        own flow.
    :param water_rate: Net water rate through the segment, likewise.
    :param gas_rate: Net gas rate through the segment, likewise.
    :returns: The oil, water and gas rates, none negative, and the direction of the flow, `1` or
        `-1`. A segment whose net rate is zero has no flow, and all three rates are zero.
    """
    net = oil_rate + water_rate + gas_rate
    spread = abs(oil_rate) + abs(water_rate) + abs(gas_rate)
    if net == 0 or spread == 0:
        return 0.0, 0.0, 0.0, 1.0
    scale = abs(net) / spread
    direction = 1.0 if net > 0.0 else -1.0
    return abs(oil_rate) * scale, abs(water_rate) * scale, abs(gas_rate) * scale, direction


@numba.njit(cache=True, error_model="numpy")
def compute_segment_inclination(vertical_distance: Number, length: Number) -> Number:
    """
    Computes the angle from vertical at which a segment's length covers its vertical extent.

    :param vertical_distance: Difference in true vertical depth between the segment's ends.
    :param length: Length of the segment along the wellbore, no less than `vertical_distance`.
    :returns: The angle in radians, in `[0, pi/2]`. Zero for a segment with no length.
    """
    if length <= 0.0:
        return 0.0
    return math.acos(vertical_distance / length)


@numba.njit(cache=True, error_model="numpy")
def plan_connection_walk(
    reference_depth: Number,
    reference_measured_depth: Number,
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
) -> ConnectionWalk:
    """
    Plans the walk outward from a well's reference point to every connection along the wellbore.

    The connections are visited in order of measured depth, since that is the order the fluid
    meets them in, and not of true vertical depth, which only agrees with it where the well
    keeps going down. The walk has two branches from the reference. The first goes to the
    connections at or beyond the reference measured depth, in increasing measured depth, and
    the second to those between the reference and the surface, in decreasing measured depth. A
    segment's vertical extent comes from the true vertical depths, its length from the measured
    depths, and its sign says whether it ends deeper (`1`) or shallower (`-1`) than it starts.

    :param reference_depth: True vertical depth the bottom-hole pressure refers to.
    :param reference_measured_depth: Measured depth along the wellbore of `reference_depth`.
    :param representative_depths: One true vertical depth per connection.
    :param representative_measured_depths: One measured depth along the wellbore per connection.
    :param connection_oil_rates: Oil rate of each connection, at reservoir conditions.
    :param connection_water_rates: Water rate of each connection, at reservoir conditions.
    :param connection_gas_rates: Gas rate of each connection, at reservoir conditions.
    :returns: The planned walk.
    """
    reference_depth = representative_depths.dtype.type(reference_depth)
    reference_measured_depth = representative_measured_depths.dtype.type(reference_measured_depth)
    count = representative_depths.shape[0]
    ascending = np.argsort(representative_measured_depths, kind="mergesort")
    descending = np.argsort(-representative_measured_depths, kind="mergesort")
    below_count = 0
    for k in range(count):
        if representative_measured_depths[k] >= reference_measured_depth:
            below_count += 1

    connection_indices = np.empty(count, dtype=np.int64)
    previous_indices = np.empty(count, dtype=np.int64)
    vertical_distances = np.empty(count, dtype=representative_depths.dtype)
    segment_lengths = np.empty(count, dtype=representative_depths.dtype)
    inclinations_from_vertical = np.empty(count, dtype=representative_depths.dtype)
    geometric_signs = np.empty(count, dtype=representative_depths.dtype)
    carried_oil_rates = np.empty(count, dtype=connection_oil_rates.dtype)
    carried_water_rates = np.empty(count, dtype=connection_water_rates.dtype)
    carried_gas_rates = np.empty(count, dtype=connection_gas_rates.dtype)
    flow_directions = np.empty(count, dtype=representative_depths.dtype)
    walk_signs = np.empty(count, dtype=representative_depths.dtype)
    walk_signs[:below_count] = 1.0
    walk_signs[below_count:] = -1.0

    below_start = count - below_count
    oil_beneath = connection_oil_rates.dtype.type(0.0)
    water_beneath = connection_water_rates.dtype.type(0.0)
    gas_beneath = connection_gas_rates.dtype.type(0.0)
    for step in range(below_count - 1, -1, -1):
        idx = ascending[below_start + step]
        oil_beneath = oil_beneath + connection_oil_rates[idx]
        water_beneath = water_beneath + connection_water_rates[idx]
        gas_beneath = gas_beneath + connection_gas_rates[idx]
        (
            carried_oil_rates[step],
            carried_water_rates[step],
            carried_gas_rates[step],
            flow_directions[step],
        ) = get_flow_magnitudes(
            oil_rate=oil_beneath,  # type: ignore[arg-type]
            water_rate=water_beneath,  # type: ignore[arg-type]
            gas_rate=gas_beneath,  # type: ignore[arg-type]
        )

    previous_index = -1
    previous_depth = reference_depth
    previous_measured_depth = reference_measured_depth
    for step in range(below_count):
        idx = ascending[below_start + step]
        vertical_distance = abs(representative_depths[idx] - previous_depth)
        connection_indices[step] = idx
        previous_indices[step] = previous_index
        vertical_distances[step] = vertical_distance
        segment_lengths[step] = max(
            abs(representative_measured_depths[idx] - previous_measured_depth), vertical_distance
        )
        inclinations_from_vertical[step] = compute_segment_inclination(
            vertical_distance=vertical_distance,  # type: ignore[arg-type]
            length=segment_lengths[step],  # type: ignore[arg-type]
        )
        geometric_signs[step] = 1.0 if representative_depths[idx] >= previous_depth else -1.0
        previous_index = idx
        previous_depth = representative_depths[idx]
        previous_measured_depth = representative_measured_depths[idx]

    oil_carried = oil_beneath
    water_carried = water_beneath
    gas_carried = gas_beneath
    previous_index = -1
    previous_depth = reference_depth
    previous_measured_depth = reference_measured_depth
    for step in range(below_count, count):
        idx = descending[step]
        vertical_distance = abs(representative_depths[idx] - previous_depth)
        connection_indices[step] = idx
        previous_indices[step] = previous_index
        vertical_distances[step] = vertical_distance
        segment_lengths[step] = max(
            abs(representative_measured_depths[idx] - previous_measured_depth), vertical_distance
        )
        inclinations_from_vertical[step] = compute_segment_inclination(
            vertical_distance=vertical_distance,  # type: ignore[arg-type]
            length=segment_lengths[step],  # type: ignore[arg-type]
        )
        geometric_signs[step] = 1.0 if representative_depths[idx] >= previous_depth else -1.0
        (
            carried_oil_rates[step],
            carried_water_rates[step],
            carried_gas_rates[step],
            flow_directions[step],
        ) = get_flow_magnitudes(
            oil_rate=oil_carried,  # type: ignore[arg-type]
            water_rate=water_carried,  # type: ignore[arg-type]
            gas_rate=gas_carried,  # type: ignore[arg-type]
        )
        oil_carried = oil_carried + connection_oil_rates[idx]
        water_carried = water_carried + connection_water_rates[idx]
        gas_carried = gas_carried + connection_gas_rates[idx]
        previous_index = idx
        previous_depth = representative_depths[idx]
        previous_measured_depth = representative_measured_depths[idx]

    return ConnectionWalk(
        connection_indices=connection_indices,
        previous_indices=previous_indices,
        end_nodes=connection_indices,
        vertical_distances=vertical_distances,  # type: ignore[arg-type]
        segment_lengths=segment_lengths,  # type: ignore[arg-type]
        inclinations_from_vertical=inclinations_from_vertical,  # type: ignore[arg-type]
        geometric_signs=geometric_signs,  # type: ignore[arg-type]
        carried_oil_rates=carried_oil_rates,  # type: ignore[arg-type]
        carried_water_rates=carried_water_rates,  # type: ignore[arg-type]
        carried_gas_rates=carried_gas_rates,  # type: ignore[arg-type]
        flow_directions=flow_directions,  # type: ignore[arg-type]
        walk_signs=walk_signs,  # type: ignore[arg-type]
        node_count=count,
        branch_split=below_count,
    )


@numba.njit(cache=True, error_model="numpy")
def plan_tree_walk(
    reference_depth: Number,
    reference_measured_depth: Number,
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    branches: BranchTree,
) -> ConnectionWalk:
    """
    Plans the walk outward from a well's reference point through every branch of its wellbore.

    A well with no laterals gets exactly the plan of `plan_connection_walk`. With laterals, each
    junction becomes a node of its own, numbered after the connections, which splits the segment
    of the branch it lies on into two. Every node is placed in order of measured depth, a
    junction before a connection at the same depth, which also puts a branch's parent segment
    before it, so one pass in that order visits every segment after the one it starts from.

    The tree below the reference is walked first, from the reference outward against the flow.
    A segment carries the rate of every connection beyond its far end, whichever branch it is on,
    which is the sum of the subtree there. The main-bore connections between the reference and
    the surface follow, as in `plan_connection_walk`, each carrying everything below the
    reference and the connections nearer it. Both halves of a segment a junction splits use the
    fluids of the connection at its far end.

    The junctions of the laterals must lie at or beyond the reference measured depth along the
    main bore, so that every lateral's flow passes the reference. Compiling a well checks this.

    :param reference_depth: True vertical depth the bottom-hole pressure refers to.
    :param reference_measured_depth: Measured depth along the main bore of `reference_depth`.
    :param representative_depths: One true vertical depth per connection.
    :param representative_measured_depths: One measured depth along its own branch per
        connection.
    :param connection_oil_rates: Oil rate of each connection, at reservoir conditions.
    :param connection_water_rates: Water rate of each connection, at reservoir conditions.
    :param connection_gas_rates: Gas rate of each connection, at reservoir conditions.
    :param branches: How the branches join.
    :returns: The planned walk.
    """
    laterals = branches.branch_numbers.shape[0]
    if laterals == 0:
        return plan_connection_walk(
            reference_depth=reference_depth,
            reference_measured_depth=reference_measured_depth,
            representative_depths=representative_depths,
            representative_measured_depths=representative_measured_depths,
            connection_oil_rates=connection_oil_rates,
            connection_water_rates=connection_water_rates,
            connection_gas_rates=connection_gas_rates,
        )

    depth_type = representative_depths.dtype.type
    rate_type = connection_oil_rates.dtype.type
    reference_depth = depth_type(reference_depth)
    reference_measured_depth = depth_type(reference_measured_depth)
    count = representative_depths.shape[0]
    nodes = count + laterals

    # Each node is a connection or a junction, with the slot of the branch it lies on: 0 for the
    # main bore, and `1 + j` for lateral `j`.
    node_slots = np.zeros(nodes, dtype=np.int64)
    node_measured_depths = np.empty(nodes, dtype=representative_depths.dtype)
    node_depths = np.empty(nodes, dtype=representative_depths.dtype)
    oil_sums = np.zeros(nodes, dtype=connection_oil_rates.dtype)
    water_sums = np.zeros(nodes, dtype=connection_water_rates.dtype)
    gas_sums = np.zeros(nodes, dtype=connection_gas_rates.dtype)
    for i in range(count):
        branch = branches.branch_indices[i]
        for j in range(laterals):
            if branches.branch_numbers[j] == branch:
                node_slots[i] = j + 1
                break
        node_measured_depths[i] = representative_measured_depths[i]
        node_depths[i] = representative_depths[i]
        oil_sums[i] = connection_oil_rates[i]
        water_sums[i] = connection_water_rates[i]
        gas_sums[i] = connection_gas_rates[i]

    for j in range(laterals):
        node = count + j
        for k in range(laterals):
            if branches.branch_numbers[k] == branches.branch_parents[j]:
                node_slots[node] = k + 1
                break
        node_measured_depths[node] = branches.junction_measured_depths[j]
        node_depths[node] = branches.junction_depths[j]

    # Junctions are listed first, so that on a tie in measured depth a junction comes before a
    # connection and the stable sort keeps the rest in their own order.
    listed = np.empty(nodes, dtype=np.int64)
    for j in range(laterals):
        listed[j] = count + j
    for i in range(count):
        listed[laterals + i] = i
    order = listed[np.argsort(node_measured_depths[listed], kind="mergesort")]

    # Link every node below the reference to the one before it on its branch, or to its junction,
    # or to the reference. A node's own parent always comes before it in `order`.
    parents = np.full(nodes, -2, dtype=np.int64)
    last_nodes = np.full(laterals + 1, -2, dtype=np.int64)
    last_connections = np.full(laterals + 1, -2, dtype=np.int64)
    fallback_fluids = np.full(nodes, -2, dtype=np.int64)
    tree_nodes = np.empty(nodes, dtype=np.int64)
    tree_count = 0
    above_count = 0
    for k in range(nodes):
        node = order[k]
        slot = node_slots[node]
        if slot == 0 and node_measured_depths[node] < reference_measured_depth:
            above_count += 1
            continue
        if last_nodes[slot] != -2:
            parents[node] = last_nodes[slot]
        elif slot == 0:
            parents[node] = -1
        else:
            parents[node] = count + slot - 1
        last_nodes[slot] = node
        if node < count:
            last_connections[slot] = node
        else:
            fallback_fluids[node] = last_connections[slot]
        tree_nodes[tree_count] = node
        tree_count += 1

    # The fluids of a junction are those of the next connection on its branch, or the last one if
    # there is none beyond it.
    junction_fluids = np.zeros(nodes, dtype=np.int64)
    next_connections = np.full(laterals + 1, -2, dtype=np.int64)
    for k in range(nodes - 1, -1, -1):
        node = order[k]
        slot = node_slots[node]
        if node < count:
            next_connections[slot] = node
        elif next_connections[slot] != -2:
            junction_fluids[node] = next_connections[slot]
        elif fallback_fluids[node] != -2:
            junction_fluids[node] = fallback_fluids[node]

    # What each segment carries is the sum over the subtree beyond its far end. Children come
    # after their parent in `tree_nodes`, so going backwards adds each one into its parent.
    total_oil = rate_type(0.0)
    total_water = rate_type(0.0)
    total_gas = rate_type(0.0)
    for step in range(tree_count - 1, -1, -1):
        node = tree_nodes[step]
        parent = parents[node]
        if parent >= 0:
            oil_sums[parent] += oil_sums[node]
            water_sums[parent] += water_sums[node]
            gas_sums[parent] += gas_sums[node]
        else:
            total_oil += oil_sums[node]
            total_water += water_sums[node]
            total_gas += gas_sums[node]

    steps = tree_count + above_count
    connection_indices = np.empty(steps, dtype=np.int64)
    previous_indices = np.empty(steps, dtype=np.int64)
    end_nodes = np.empty(steps, dtype=np.int64)
    vertical_distances = np.empty(steps, dtype=representative_depths.dtype)
    segment_lengths = np.empty(steps, dtype=representative_depths.dtype)
    inclinations_from_vertical = np.empty(steps, dtype=representative_depths.dtype)
    geometric_signs = np.empty(steps, dtype=representative_depths.dtype)
    carried_oil_rates = np.empty(steps, dtype=connection_oil_rates.dtype)
    carried_water_rates = np.empty(steps, dtype=connection_water_rates.dtype)
    carried_gas_rates = np.empty(steps, dtype=connection_gas_rates.dtype)
    flow_directions = np.empty(steps, dtype=representative_depths.dtype)
    walk_signs = np.empty(steps, dtype=representative_depths.dtype)

    for step in range(tree_count):
        node = tree_nodes[step]
        parent = parents[node]
        if parent == -1:
            start_depth = reference_depth
            start_measured_depth = reference_measured_depth
        else:
            start_depth = node_depths[parent]
            start_measured_depth = node_measured_depths[parent]
        vertical_distance = abs(node_depths[node] - start_depth)
        connection_indices[step] = node if node < count else junction_fluids[node]
        previous_indices[step] = parent
        end_nodes[step] = node
        vertical_distances[step] = vertical_distance
        segment_lengths[step] = max(
            abs(node_measured_depths[node] - start_measured_depth), vertical_distance
        )
        inclinations_from_vertical[step] = compute_segment_inclination(
            vertical_distance=vertical_distance,  # type: ignore[arg-type]
            length=segment_lengths[step],  # type: ignore[arg-type]
        )
        geometric_signs[step] = 1.0 if node_depths[node] >= start_depth else -1.0
        walk_signs[step] = 1.0
        (
            carried_oil_rates[step],
            carried_water_rates[step],
            carried_gas_rates[step],
            flow_directions[step],
        ) = get_flow_magnitudes(
            oil_rate=oil_sums[node],  # type: ignore[arg-type]
            water_rate=water_sums[node],  # type: ignore[arg-type]
            gas_rate=gas_sums[node],  # type: ignore[arg-type]
        )

    step = tree_count
    previous_node = -1
    start_depth = reference_depth
    start_measured_depth = reference_measured_depth
    oil_carried = total_oil
    water_carried = total_water
    gas_carried = total_gas
    for k in range(nodes - 1, -1, -1):
        node = order[k]
        if node >= count or node_slots[node] != 0:
            continue
        if node_measured_depths[node] >= reference_measured_depth:
            continue
        vertical_distance = abs(node_depths[node] - start_depth)
        connection_indices[step] = node
        previous_indices[step] = previous_node
        end_nodes[step] = node
        vertical_distances[step] = vertical_distance
        segment_lengths[step] = max(
            abs(node_measured_depths[node] - start_measured_depth), vertical_distance
        )
        inclinations_from_vertical[step] = compute_segment_inclination(
            vertical_distance=vertical_distance,  # type: ignore[arg-type]
            length=segment_lengths[step],  # type: ignore[arg-type]
        )
        geometric_signs[step] = 1.0 if node_depths[node] >= start_depth else -1.0
        walk_signs[step] = -1.0
        (
            carried_oil_rates[step],
            carried_water_rates[step],
            carried_gas_rates[step],
            flow_directions[step],
        ) = get_flow_magnitudes(
            oil_rate=oil_carried,  # type: ignore[arg-type]
            water_rate=water_carried,  # type: ignore[arg-type]
            gas_rate=gas_carried,  # type: ignore[arg-type]
        )
        oil_carried += connection_oil_rates[node]
        water_carried += connection_water_rates[node]
        gas_carried += connection_gas_rates[node]
        previous_node = node
        start_depth = node_depths[node]
        start_measured_depth = node_measured_depths[node]
        step += 1

    return ConnectionWalk(
        connection_indices=connection_indices,
        previous_indices=previous_indices,
        end_nodes=end_nodes,
        vertical_distances=vertical_distances,  # type: ignore[arg-type]
        segment_lengths=segment_lengths,  # type: ignore[arg-type]
        inclinations_from_vertical=inclinations_from_vertical,  # type: ignore[arg-type]
        geometric_signs=geometric_signs,  # type: ignore[arg-type]
        carried_oil_rates=carried_oil_rates,  # type: ignore[arg-type]
        carried_water_rates=carried_water_rates,  # type: ignore[arg-type]
        carried_gas_rates=carried_gas_rates,  # type: ignore[arg-type]
        flow_directions=flow_directions,  # type: ignore[arg-type]
        walk_signs=walk_signs,  # type: ignore[arg-type]
        node_count=nodes,
        branch_split=tree_count,
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def compute_acceleration_drop(
    friction_and_hydrostatic_drop: Number,
    density: Number,
    mixture_velocity: Number,
    superficial_gas_velocity: Number,
    hydrostatic_scale: Number,
    local_pressure: Number,
) -> Number:
    """
    Returns the extra pressure drop from gas speeding up as the pressure falls along a producer.

    The pressure gradient is the hydrostatic and friction gradient divided by `1 - Ek`, with
    `Ek = density * mixture velocity * gas velocity / pressure`, so the extra drop is that sum
    times `Ek / (1 - Ek)`. `Ek` is held below 0.95, as it reaches 1 where the flow would choke.

    :param friction_and_hydrostatic_drop: Hydrostatic plus friction drop of the segment, with the
        friction counted in the flow direction.
    :param density: In-situ mixture density.
    :param mixture_velocity: Superficial mixture velocity.
    :param superficial_gas_velocity: Superficial gas velocity.
    :param hydrostatic_scale: Factor converting `density * velocity ** 2` to the pressure unit.
    :param local_pressure: Pressure the density and velocities refer to. `NaN` leaves the
        correction out.
    :returns: The acceleration drop, `0` where `local_pressure` is `NaN`.
    """
    if math.isnan(local_pressure) or local_pressure <= 0.0:
        return 0.0
    kinetic_ratio = min(
        density * mixture_velocity * superficial_gas_velocity * hydrostatic_scale / local_pressure,
        0.95,
    )
    return friction_and_hydrostatic_drop * kinetic_ratio / (1.0 - kinetic_ratio)


@numba.njit(cache=True, error_model="numpy")
def compute_segment_pressure_drop(
    length: Number,
    inclination_from_vertical: Number,
    tubing_inner_diameter: Number,
    tubing_roughness: Number,
    mixture_density: Number,
    mixture_viscosity: Number,
    mixture_velocity: Number,
    superficial_gas_velocity: Number,
    local_pressure: Number,
    gravitational_acceleration: Number,
    hydrostatic_scale: Number,
    viscosity_scale: Number,
    method: Integer,
    laminar_reynolds_limit: Number,
    turbulent_reynolds_limit: Number,
    friction_max_iterations: Integer,
    friction_tolerance: Number,
) -> PressureDrop:
    """
    Computes the pressure drop across one tubing segment, using no-slip
    mixture properties throughout.

    :param length: Along-wellbore segment length.
    :param inclination_from_vertical: Segment inclination, in radians. `0` is vertical.
    :param tubing_inner_diameter: Tubing inner diameter.
    :param tubing_roughness: Absolute pipe roughness. `NaN` for a smooth pipe.
    :param mixture_density: No-slip mixture density for this segment.
    :param mixture_viscosity: No-slip mixture viscosity for this segment.
    :param mixture_velocity: Superficial mixture velocity in the segment.
    :param superficial_gas_velocity: Superficial velocity of the gas in the segment.
    :param local_pressure: Pressure the density and velocities refer to, for the acceleration
        correction of a producer. `NaN` leaves the correction out.
    :param gravitational_acceleration: Acceleration due to gravity, already unit-resolved.
    :param hydrostatic_scale: Unit-conversion factor converting a
        `density * velocity-squared` or `density * gravitational_acceleration
        * length` term into the caller's own pressure unit -
        `1 / (gravitational_factor * hydrostatic_area_factor)` for that
        unit system. Applied to both the hydrostatic and the friction
        term, since both are that same kind of quantity before
        conversion; without it, friction comes out several thousand
        times too large relative to hydrostatic in field units.
    :param viscosity_scale: `c.VISCOSITY_SCALE_<unit_system>` - converts
        `mixture_viscosity` from that unit system's reporting unit (cP
        for FIELD/METRIC/LAB, already Pa*s for SI) to the coherent unit
        the Reynolds number needs to come out dimensionless, matching
        `mixture_density`/velocity/`tubing_inner_diameter`.
    :param method: Forwarded to `compute_friction_factor`.
    :param laminar_reynolds_limit: Forwarded to `compute_friction_factor`.
    :param turbulent_reynolds_limit: Forwarded to `compute_friction_factor`.
    :param friction_max_iterations: Forwarded to `compute_friction_factor`.
    :param friction_tolerance: Forwarded to `compute_friction_factor`.
    :returns: Pressure drop for this segment.
    """
    vertical_length = length * math.cos(inclination_from_vertical)
    hydrostatic_drop = (
        mixture_density * gravitational_acceleration * vertical_length * hydrostatic_scale
    )

    mean_velocity = mixture_velocity
    relative_roughness = (
        0.0 if math.isnan(tubing_roughness) else tubing_roughness / tubing_inner_diameter
    )
    reynolds_number = (
        mixture_density
        * abs(mean_velocity)
        * tubing_inner_diameter
        / (mixture_viscosity * viscosity_scale)
    )
    if reynolds_number <= 0.0:
        friction_drop = 0.0
    else:
        friction_factor = compute_friction_factor(
            reynolds_number=reynolds_number,
            relative_roughness=relative_roughness,
            method=method,
            laminar_reynolds_limit=laminar_reynolds_limit,
            turbulent_reynolds_limit=turbulent_reynolds_limit,
            friction_max_iterations=friction_max_iterations,
            friction_tolerance=friction_tolerance,
        )
        friction_drop = (
            friction_factor
            * (length / tubing_inner_diameter)
            * (mixture_density * mean_velocity**2 / 2.0)
            * hydrostatic_scale
        )

    # The mixture is taken at one pressure, so the gas speeding up along the segment is the
    # `1 - Ek` correction at `local_pressure`, not an exact difference of the two end velocities.
    acceleration_drop = compute_acceleration_drop(
        friction_and_hydrostatic_drop=hydrostatic_drop + friction_drop,
        density=mixture_density,
        mixture_velocity=mixture_velocity,
        superficial_gas_velocity=superficial_gas_velocity,
        hydrostatic_scale=hydrostatic_scale,
        local_pressure=local_pressure,
    )
    return PressureDrop(
        hydrostatic=hydrostatic_drop,
        friction=friction_drop,
        acceleration=acceleration_drop,
    )


@numba.njit(cache=True, error_model="numpy")
def pool_liquid_phase(
    rates: PhaseValues,
    densities: PhaseValues,
    viscosities: PhaseValues,
) -> tuple[Number, Number, Number, Number, Number, Number]:
    """
    Pools oil and water into a combined liquid phase, for a two-phase
    correlation such as Beggs & Brill or Hagedorn & Brown that treats
    liquid and gas as the only two phases and doesn't distinguish oil from water.

    :param rates: Rate of each phase.
    :param densities: Density of each phase, at the same condition as `rates`.
    :param viscosities: Viscosity of each phase, at the same condition as `rates`.
    :returns: `(liquid_rate, gas_rate, liquid_density, gas_density, liquid_viscosity, gas_viscosity)`.
    """
    liquid_rate = rates.oil + rates.water
    gas_rate = rates.gas
    if liquid_rate > 0.0:
        liquid_density = (rates.oil * densities.oil + rates.water * densities.water) / liquid_rate
        liquid_viscosity = (
            rates.oil * viscosities.oil + rates.water * viscosities.water
        ) / liquid_rate
    else:
        liquid_density = densities.oil
        liquid_viscosity = viscosities.oil
    return (
        liquid_rate,
        gas_rate,
        liquid_density,
        densities.gas,
        liquid_viscosity,
        viscosities.gas,
    )


def compute_static_hydrostatic_drop(
    mixture_density: Number,
    length: Number,
    gravitational_acceleration: Number,
    *,
    unit_system: UnitSystem,
    gravitational_factor: Number | None = None,
    hydrostatic_area_factor: Number | None = None,
) -> PressureDrop:
    """
    Computes the pressure drop across a static (no-flow) tubing column.

    :param mixture_density: Static column density.
    :param length: Vertical column length.
    :param gravitational_acceleration: Acceleration due to gravity, already unit-resolved.
    :param unit_system: Forwarded to `compute_hydrostatic_pressure`.
    :param gravitational_factor: Forwarded to `compute_hydrostatic_pressure`.
    :param hydrostatic_area_factor: Forwarded to `compute_hydrostatic_pressure`.
    :returns: Pressure drop with `friction=0` and `acceleration=0`.
    """
    return PressureDrop(
        hydrostatic=compute_hydrostatic_pressure(
            density=mixture_density,
            gravitational_acceleration=gravitational_acceleration,
            length=length,
            unit_system=unit_system,
            gravitational_factor=gravitational_factor,
            hydrostatic_area_factor=hydrostatic_area_factor,
        ),
        friction=0.0,
        acceleration=0.0,
    )


@numba.njit(cache=True, error_model="numpy")
def compute_static_mixture_density(saturations: PhaseValues, densities: PhaseValues) -> Number:
    """
    Computes the saturation-weighted mixture density of a static (no-flow) column.

    :param saturations: Saturation of each phase.
    :param densities: Density of each phase.
    :returns: Saturation-weighted mixture density.
    :raises ValueError: If `saturations` sums to zero.
    """
    total_saturation = saturations.oil + saturations.water + saturations.gas
    if total_saturation == 0:
        raise ValueError("`saturations` sums to zero; cannot derive a static density")
    return (
        saturations.oil * densities.oil
        + saturations.water * densities.water
        + saturations.gas * densities.gas
    ) / total_saturation
