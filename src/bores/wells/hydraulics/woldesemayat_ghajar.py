"""
Woldesemayat and Ghajar (2007) wellbore hydraulics.

References:
    Woldesemayat, M. A. and Ghajar, A. J. (2007). Comparison of void fraction correlations for
        different flow patterns in upward vertical two-phase flow in pipes. International Journal
        of Multiphase Flow 33(4), 347-370 (to verify volume and pages).
    Colebrook, C. F. (1939). Turbulent flow in pipes, with particular reference to the transition
        region between the smooth and rough pipe laws. Journal of the Institution of Civil
        Engineers 11(4), 133-156.

A drift-flux void-fraction correlation (the in-situ gas fraction) for upward vertical two-phase
flow; the module states how the pressure drop is built from it.
"""

import math
import typing

import numba
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.constants import c
from bores.types import (
    Boolean,
    FrictionMethod,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import get_conversion_factors
from bores.utils import scale
from bores.wells.hydraulics.base import (
    UNIT_SYSTEM_TAGS,
    UNIT_SYSTEMS_BY_TAG,
    BranchTree,
    ConnectionFluids,
    PressureDrop,
    SurfaceSample,
    WellBoreModel,
    combine_segment_drop,
    compute_acceleration_drop,
    compute_friction_factor,
    compute_static_mixture_density,
    compute_superficial_velocity,
    get_hydrostatic_divisor,
    get_unit_system_constant,
    has_two_phase_surface_properties,
    make_single_bore_tree,
    plan_tree_walk,
    pool_liquid_phase,
    validate_tubing_fluid_options,
)
from bores.wells.hydraulics.tubing_fluids import (
    MARCH_ITERATIONS,
    TubingFluidTable,
    compute_connection_surface_rates,
    compute_two_phase_flow,
)

__all__ = [
    "WoldesemayatGhajarWellbore",
    "compute_perforation_pressures",
    "compute_segment_drop",
    "compute_tubing_head_pressure",
    "compute_tubing_head_pressure_from_table",
    "compute_woldesemayat_ghajar_void_fraction",
    "march_segment_from_table",
    "walk_perforation_pressures_from_table",
    "woldesemayat_ghajar_wellbore",
]


class WoldesemayatGhajarWellbore(typing.NamedTuple):
    """Configuration for the Woldesemayat and Ghajar (2007) wellbore hydraulics model."""

    tubing_inner_diameter: Number
    """Tubing inner diameter."""

    tubing_roughness: Number
    """Absolute pipe roughness. `NaN` for a smooth pipe."""

    friction_method: Integer
    """
    Which single-phase friction-factor correlation to apply: `0` for
    the simplified correlation, `1` for Colebrook.
    """

    gravitational_acceleration: Number
    """Acceleration due to gravity, in this model's unit system."""

    laminar_reynolds_limit: Number
    """Reynolds number below which flow is treated as laminar."""

    turbulent_reynolds_limit: Number
    """Reynolds number above which flow is treated as fully turbulent."""

    friction_max_iterations: Integer
    """Maximum iterations for the Colebrook friction-factor calculation."""

    friction_tolerance: Number
    """Convergence tolerance for the Colebrook friction-factor calculation."""

    rate_time_factor: Number
    """
    Multiplier converting a phase rate, in this model's own unit system,
    to a per-second rate. Turns a rate into a velocity that matches the
    per-second `gravitational_acceleration`.
    """

    hydrostatic_scale: Number
    """
    Unit-conversion factor converting a `density * velocity-squared` or
    `density * gravitational_acceleration * length` term into this
    model's own pressure unit. Applied to both the hydrostatic and the
    friction term, since both are that same kind of quantity before
    conversion.
    """

    si_length_factor: Number
    """
    Multiplies a length or velocity in this model's unit system to get
    metres or metres per second. The void-fraction correlation's
    drift-velocity term is only valid in SI, unlike this model's other
    calculations; this converts into SI for that one step and back out.
    """

    si_density_factor: Number
    """
    Multiplies a density in this model's unit system to get kilograms
    per cubic metre, for the same reason as `si_length_factor`.
    """

    si_pressure_factor: Number
    """
    Multiplies a pressure in this model's unit system to get pascals,
    for the same reason as `si_length_factor`.
    """

    standard_gravity_si: Number
    """
    `c.ACCELERATION_DUE_TO_GRAVITY_METER_PER_SECONDS_SQUARE`, resolved
    here rather than as a literal in the njit'd functions that need it
    (`bores.constants`'s proxy can't be resolved inside a numba `njit`
    function), for the drift-velocity term's own SI calculation. Not the
    same thing as `gravitational_acceleration`, which is in this model's
    own unit system and used for the actual hydrostatic term.
    """

    standard_atmosphere_si: Number
    """`c.STANDARD_PRESSURE_PASCAL`, resolved here for the same reason as
    `standard_gravity_si` - the drift-velocity term's own atmospheric-to-local
    pressure ratio."""

    dyne_per_cm_to_newton_per_m: Number
    """`c.DYNE_PER_CENTIMETER_TO_NEWTON_PER_METER`, resolved here for the
    same reason as `standard_gravity_si`. `gas_liquid_surface_tension` is
    always in dyne/cm in this package, regardless of this model's own
    unit system, the same assumption Hagedorn & Brown makes elsewhere."""

    centipoise_to_pascal_second: Number
    """Multiplies a viscosity in this model's own unit system's reporting
    unit (cP for FIELD/METRIC/LAB, already Pa*s for SI) to get Pa*s,
    matching `si_length_factor`/`si_density_factor`. `1.0` for an SI
    model - treating it as always-cP regardless of unit system double
    converts an SI model's viscosity, which is already Pa*s. Used only
    for `compute_segment_drop`'s own Reynolds number, which must be
    genuinely dimensionless; the friction and hydrostatic terms
    themselves stay in this model's native units throughout, converted
    by `hydrostatic_scale` as usual."""

    unit_system_tag: Integer
    """
    Tag of this model's unit system in `UNIT_SYSTEM_TAGS`. Held as a number so the model stays
    cheap to pass to jitted functions; read it as `unit_system`.
    """

    @property
    def unit_system(self) -> UnitSystem:
        """This model's unit system."""
        return UNIT_SYSTEMS_BY_TAG[self.unit_system_tag]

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
        :param table: Optional custom unit-conversion table.
        :returns: This model, converted to `target`.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        length_factor = factors["length"]
        si_factors = get_conversion_factors(target, UnitSystem.SI, table=table)
        return self._replace(
            tubing_inner_diameter=scale(self.tubing_inner_diameter, length_factor),
            tubing_roughness=scale(self.tubing_roughness, length_factor),
            gravitational_acceleration=scale(self.gravitational_acceleration, length_factor),
            rate_time_factor=get_unit_system_constant(
                prefix="RATE_TIME_FACTOR", unit_system=target
            ),
            hydrostatic_scale=1.0
            / (
                get_unit_system_constant(prefix="GRAVITATIONAL_FACTOR", unit_system=target)
                * get_unit_system_constant(prefix="HYDROSTATIC_AREA_FACTOR", unit_system=target)
            ),
            si_length_factor=si_factors["length"],
            si_density_factor=si_factors["density"],
            si_pressure_factor=si_factors["pressure"],
            centipoise_to_pascal_second=si_factors["viscosity"],
            unit_system_tag=UNIT_SYSTEM_TAGS[target],
        )


def woldesemayat_ghajar_wellbore(
    *,
    tubing_inner_diameter: Number,
    tubing_roughness: Number | None = None,
    friction_method: FrictionMethod = "simplified",
    unit_system: UnitSystem = UnitSystem.FIELD,
    gravitational_acceleration: Number | None = None,
    laminar_reynolds_limit: Number | None = None,
    turbulent_reynolds_limit: Number | None = None,
    friction_max_iterations: Integer | None = None,
    friction_tolerance: Number | None = None,
    tubing_fluid_table: TubingFluidTable | None = None,
    use_tubing_fluid_table: Boolean = False,
) -> WellBoreModel:
    """
    Builds a `WellBoreModel` wrapping a fully configured `WoldesemayatGhajarWellbore`.

    Woldesemayat and Ghajar (2007) is a drift-flux void-fraction
    correlation built from a wide range of experimental data spanning
    horizontal, upward-inclined, and vertical flow, and is not tied to a
    single flow pattern the way Beggs & Brill's holdup correction is.

    The original paper covers void fraction only, not a full pressure
    gradient method. Following this package's own primary-source
    convention (see `hagedorn_brown.py`'s own note on this), the
    in-situ (void-fraction-weighted) mixture density and viscosity are
    used for both gravity and friction, with a single-phase Darcy
    friction factor from this package's own shared correlation, rather
    than a separate two-phase friction multiplier.

    Unlike Gray or Hagedorn & Brown, whose own dimensionless groups are
    calibrated to field units specifically, this correlation's
    drift-velocity term is dimensionally consistent only in SI. This
    model converts to SI for that one calculation and back, so it works
    correctly under any of this package's unit systems, not field units alone.

    :param tubing_inner_diameter: Tubing inner diameter.
    :param tubing_roughness: Absolute pipe roughness. `None` for a smooth pipe.
    :param friction_method: Which single-phase friction-factor correlation to apply.
    :param unit_system: This model's unit system.
    :param gravitational_acceleration: Acceleration due to gravity. Resolved
        from `unit_system`'s standard gravity if not given.
    :param laminar_reynolds_limit: Reynolds number below which flow is
        treated as laminar. `c.WELLBORE_LAMINAR_REYNOLDS_LIMIT` if not given.
    :param turbulent_reynolds_limit: Reynolds number above which flow is
        treated as fully turbulent. `c.WELLBORE_TURBULENT_REYNOLDS_LIMIT`
        if not given.
    :param friction_max_iterations: Maximum Colebrook iterations.
        `c.COLEBROOK_MAX_ITERATIONS` if not given.
    :param friction_tolerance: Colebrook convergence tolerance.
        `c.COLEBROOK_TOLERANCE` if not given.
    :param tubing_fluid_table: The fluid properties of the tubing against pressure, from
        `build_tubing_fluid_table`. With it, the tubing head pressure is found by marching up the
        tubing from surface-condition rates, with the fluids of each segment at its own pressure.
        Without it, the tubing is taken as one segment with the fluids of a `SurfaceSample`. Must
        be in `unit_system`.
    :param use_tubing_fluid_table: Whether the pressure at each connection is also found with the
        fluids read from `tubing_fluid_table` at the pressure in the wellbore, rather than at the
        pressure of the connected cell. Needs `tubing_fluid_table`.
    :raises ValidationError: If `tubing_fluid_table` is not in `unit_system`, or
        `use_tubing_fluid_table` is set without a `tubing_fluid_table`.
    :returns: `WellBoreModel(name="woldesemayat_ghajar", options=<WoldesemayatGhajarWellbore>)`.
    """
    validate_tubing_fluid_options(
        tubing_fluid_table=tubing_fluid_table,
        use_tubing_fluid_table=use_tubing_fluid_table,
        unit_system=unit_system,
    )
    if gravitational_acceleration is None:
        gravitational_acceleration = typing.cast(
            Number, c.ACCELERATION_DUE_TO_GRAVITY_FEET_PER_SECONDS_SQUARE
        )
        if unit_system != UnitSystem.FIELD:
            factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
            gravitational_acceleration = gravitational_acceleration * factors["length"]

    si_factors = get_conversion_factors(unit_system, UnitSystem.SI)
    options = WoldesemayatGhajarWellbore(
        tubing_inner_diameter=tubing_inner_diameter,
        tubing_roughness=tubing_roughness if tubing_roughness is not None else float("nan"),
        friction_method=1 if friction_method == "colebrook" else 0,
        gravitational_acceleration=typing.cast(Number, gravitational_acceleration),
        laminar_reynolds_limit=(
            laminar_reynolds_limit
            if laminar_reynolds_limit is not None
            else c.WELLBORE_LAMINAR_REYNOLDS_LIMIT
        ),
        turbulent_reynolds_limit=(
            turbulent_reynolds_limit
            if turbulent_reynolds_limit is not None
            else c.WELLBORE_TURBULENT_REYNOLDS_LIMIT
        ),
        friction_max_iterations=(
            friction_max_iterations
            if friction_max_iterations is not None
            else c.COLEBROOK_MAX_ITERATIONS
        ),
        friction_tolerance=(
            friction_tolerance if friction_tolerance is not None else c.COLEBROOK_TOLERANCE
        ),
        rate_time_factor=get_unit_system_constant(
            prefix="RATE_TIME_FACTOR", unit_system=unit_system
        ),
        hydrostatic_scale=1.0
        / (
            get_unit_system_constant(prefix="GRAVITATIONAL_FACTOR", unit_system=unit_system)
            * get_unit_system_constant(prefix="HYDROSTATIC_AREA_FACTOR", unit_system=unit_system)
        ),
        si_length_factor=si_factors["length"],
        si_density_factor=si_factors["density"],
        si_pressure_factor=si_factors["pressure"],
        standard_gravity_si=c.ACCELERATION_DUE_TO_GRAVITY_METER_PER_SECONDS_SQUARE,
        standard_atmosphere_si=c.STANDARD_PRESSURE_PASCAL,
        dyne_per_cm_to_newton_per_m=c.DYNE_PER_CENTIMETER_TO_NEWTON_PER_METER,
        centipoise_to_pascal_second=si_factors["viscosity"],
        unit_system_tag=UNIT_SYSTEM_TAGS[unit_system],
    )
    return WellBoreModel(
        name="woldesemayat_ghajar",
        options=options,
        tubing_fluid_table=tubing_fluid_table,
        use_tubing_fluid_table=use_tubing_fluid_table,
    )


@numba.njit(cache=True, error_model="numpy")
def compute_woldesemayat_ghajar_void_fraction(
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    liquid_density: Number,
    gas_density: Number,
    gas_liquid_surface_tension: Number,
    tubing_inner_diameter: Number,
    inclination_from_vertical: Number,
    pressure: Number,
    si_length_factor: Number,
    si_density_factor: Number,
    si_pressure_factor: Number,
    standard_gravity_si: Number,
    standard_atmosphere_si: Number,
    dyne_per_cm_to_newton_per_m: Number,
) -> Number:
    """
    Computes void fraction (in-situ gas fraction) per Woldesemayat and Ghajar (2007).

    Every argument is in this model's own unit system; `si_length_factor`,
    `si_density_factor`, and `si_pressure_factor` convert into SI
    internally, since the drift-velocity term is only dimensionally
    consistent there. `gas_liquid_surface_tension` is always dyne/cm,
    converted to N/m directly via `dyne_per_cm_to_newton_per_m`.

    The original paper's inclination angle is measured from horizontal,
    with `0` horizontal and increasing upward; this package measures
    `inclination_from_vertical` from vertical instead, with `0` vertical.
    The two relate by `angle_from_horizontal = pi/2 - inclination_from_vertical`,
    so `cos(angle_from_horizontal) = sin(inclination_from_vertical)` and
    `sin(angle_from_horizontal) = cos(inclination_from_vertical)`; both
    are applied below rather than converting the angle itself.

    `standard_gravity_si`/`standard_atmosphere_si`/`dyne_per_cm_to_newton_per_m`
    are `c.<NAME>` constants, resolved once in `woldesemayat_ghajar_wellbore`
    and passed in here rather than referenced directly, since
    `bores.constants`'s proxy can't be resolved inside a numba `njit` function.

    :param superficial_liquid_velocity: Liquid rate divided by cross-sectional area.
    :param superficial_gas_velocity: Gas rate divided by cross-sectional area.
    :param liquid_density: Combined oil-and-water density.
    :param gas_density: Gas density.
    :param gas_liquid_surface_tension: Gas-liquid surface tension, in dyne/cm.
    :param tubing_inner_diameter: Tubing inner diameter.
    :param inclination_from_vertical: Segment inclination, in radians. `0` is vertical.
    :param pressure: Local pressure, for the drift-velocity term's own
        atmospheric-to-local pressure ratio.
    :param si_length_factor: Multiplies a length or velocity in this
        model's unit system to get metres or metres per second.
    :param si_density_factor: Multiplies a density in this model's unit
        system to get kilograms per cubic metre.
    :param si_pressure_factor: Multiplies a pressure in this model's unit
        system to get pascals.
    :param standard_gravity_si: `c.ACCELERATION_DUE_TO_GRAVITY_METER_PER_SECONDS_SQUARE`.
    :param standard_atmosphere_si: `c.STANDARD_PRESSURE_PASCAL`.
    :param dyne_per_cm_to_newton_per_m: `c.DYNE_PER_CENTIMETER_TO_NEWTON_PER_METER`.
    :returns: Void fraction, between `0` and `1`.
    """
    mixture_velocity = superficial_liquid_velocity + superficial_gas_velocity
    if superficial_gas_velocity <= 0.0:
        return 0.0
    no_slip_gas_fraction = superficial_gas_velocity / mixture_velocity
    if superficial_liquid_velocity <= 0.0:
        return 1.0
    if liquid_density <= gas_density or gas_liquid_surface_tension <= 0.0:
        return no_slip_gas_fraction

    density_ratio_exponent = (gas_density / liquid_density) ** 0.1
    distribution_coefficient = no_slip_gas_fraction * (
        1.0 + (superficial_liquid_velocity / superficial_gas_velocity) ** density_ratio_exponent
    )

    diameter_si = tubing_inner_diameter * si_length_factor
    liquid_density_si = liquid_density * si_density_factor
    gas_density_si = gas_density * si_density_factor
    surface_tension_si = gas_liquid_surface_tension * dyne_per_cm_to_newton_per_m
    pressure_si = max(pressure * si_pressure_factor, 1.0)

    buoyancy_term = max(
        standard_gravity_si
        * diameter_si
        * surface_tension_si
        * (1.0 + math.sin(inclination_from_vertical))
        * (liquid_density_si - gas_density_si)
        / liquid_density_si**2,
        0.0,
    )
    inclination_factor = (1.22 + 1.22 * math.cos(inclination_from_vertical)) ** (
        standard_atmosphere_si / pressure_si
    )
    drift_velocity_si = 2.9 * buoyancy_term**0.25 * inclination_factor
    drift_velocity = drift_velocity_si / si_length_factor if si_length_factor > 0.0 else 0.0

    void_fraction = superficial_gas_velocity / (
        distribution_coefficient * mixture_velocity + drift_velocity
    )
    return min(max(void_fraction, 0.0), 1.0)


@numba.njit(cache=True, error_model="numpy")
def compute_segment_drop(
    model: WoldesemayatGhajarWellbore,
    length: Number,
    inclination_from_vertical: Number,
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    liquid_density: Number,
    gas_density: Number,
    liquid_viscosity: Number,
    gas_viscosity: Number,
    gas_liquid_surface_tension: Number,
    pressure: Number,
    apply_acceleration: Boolean,
) -> PressureDrop:
    """
    Computes the pressure drop across one tubing segment.

    Both gravity and friction use the same in-situ (void-fraction-weighted)
    mixture density and viscosity, following this correlation's own
    primary-source recommendation rather than mixing a no-slip friction
    term with a slip gravity term the way Beggs & Brill does.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param length: Along-wellbore segment length.
    :param inclination_from_vertical: Segment inclination, in radians. `0` is vertical.
    :param superficial_liquid_velocity: Liquid rate divided by cross-sectional area.
    :param superficial_gas_velocity: Gas rate divided by cross-sectional area.
    :param liquid_density: Combined oil-and-water density.
    :param gas_density: Gas density.
    :param liquid_viscosity: Combined oil-and-water viscosity.
    :param gas_viscosity: Gas viscosity.
    :param gas_liquid_surface_tension: Gas-liquid surface tension.
    :param pressure: Local pressure, passed through to the void-fraction calculation. It is
        also the pressure of the acceleration correction.
    :param apply_acceleration: Whether to add the acceleration drop of a producer, as `1 - Ek`
        at `pressure`. An injector, or a pressure that is only a surface one, leaves it out.
    :returns: Pressure drop for this segment.
    """
    mixture_velocity = superficial_liquid_velocity + superficial_gas_velocity
    void_fraction = compute_woldesemayat_ghajar_void_fraction(
        superficial_liquid_velocity=superficial_liquid_velocity,
        superficial_gas_velocity=superficial_gas_velocity,
        liquid_density=liquid_density,
        gas_density=gas_density,
        gas_liquid_surface_tension=gas_liquid_surface_tension,
        tubing_inner_diameter=model.tubing_inner_diameter,
        inclination_from_vertical=inclination_from_vertical,
        pressure=pressure,
        si_length_factor=model.si_length_factor,
        si_density_factor=model.si_density_factor,
        si_pressure_factor=model.si_pressure_factor,
        standard_gravity_si=model.standard_gravity_si,
        standard_atmosphere_si=model.standard_atmosphere_si,
        dyne_per_cm_to_newton_per_m=model.dyne_per_cm_to_newton_per_m,
    )
    in_situ_holdup = 1.0 - void_fraction
    in_situ_density = liquid_density * in_situ_holdup + gas_density * void_fraction
    in_situ_viscosity = liquid_viscosity * in_situ_holdup + gas_viscosity * void_fraction

    vertical_length = length * math.cos(inclination_from_vertical)
    hydrostatic_drop = (
        in_situ_density
        * model.gravitational_acceleration
        * vertical_length
        * model.hydrostatic_scale
    )

    relative_roughness = (
        0.0
        if math.isnan(model.tubing_roughness)
        else model.tubing_roughness / model.tubing_inner_diameter
    )
    # Reynolds number must come out the same regardless of unit system, since it's
    # what compute_friction_factor's laminar/turbulent thresholds and Darcy/Colebrook
    # formulas are calibrated against - none of that has any unit-system slack built
    # in. density/velocity/diameter are already correctly rescaled between unit
    # systems by model construction, and viscosity needs its own conversion too,
    # since it's reported in a different unit (cP) than the mass/length/time units
    # density/velocity/diameter are built from - computing the ratio directly in
    # native units would silently pick up a spurious unit-system dependence unless
    # everything is converted to one consistent system first. SI is the one already
    # available via si_length_factor/si_density_factor; centipoise_to_pascal_second
    # converts viscosity the same way, per `unit_system` (1.0 for an SI model, since
    # SI already reports viscosity in Pa*s, not cP).
    # dyne_per_cm_to_newton_per_m already applies to surface tension.
    reynolds_number = (
        (in_situ_density * model.si_density_factor)
        * (mixture_velocity * model.si_length_factor)
        * (model.tubing_inner_diameter * model.si_length_factor)
        / (in_situ_viscosity * model.centipoise_to_pascal_second)
    )
    if reynolds_number <= 0.0:
        friction_drop = 0.0
    else:
        friction_factor = compute_friction_factor(
            reynolds_number=reynolds_number,
            relative_roughness=relative_roughness,
            method=model.friction_method,
            laminar_reynolds_limit=model.laminar_reynolds_limit,
            turbulent_reynolds_limit=model.turbulent_reynolds_limit,
            friction_max_iterations=model.friction_max_iterations,
            friction_tolerance=model.friction_tolerance,
        )
        friction_drop = (
            friction_factor
            * (length / model.tubing_inner_diameter)
            * (in_situ_density * mixture_velocity**2 / 2.0)
            * model.hydrostatic_scale
        )

    # The gas speeding up as the pressure falls, as `1 - Ek` at `pressure`, with the in-situ density,
    # the same as Beggs and Brill.
    acceleration_drop = 0.0
    if apply_acceleration:
        acceleration_drop = compute_acceleration_drop(
            friction_and_hydrostatic_drop=hydrostatic_drop + friction_drop,
            density=in_situ_density,
            mixture_velocity=mixture_velocity,
            superficial_gas_velocity=superficial_gas_velocity,
            hydrostatic_scale=model.hydrostatic_scale,
            local_pressure=pressure,
        )
    return PressureDrop(
        hydrostatic=hydrostatic_drop,
        friction=friction_drop,
        acceleration=acceleration_drop,
    )


@numba.njit(cache=True, error_model="numpy")
def walk_perforation_pressures(
    model: WoldesemayatGhajarWellbore,
    reference_depth: Number,
    reference_measured_depth: Number,
    reference_pressure: Number,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_fluids: ConnectionFluids,
    is_injector: Boolean,
    hydrostatic_divisor: Number,
    branches: BranchTree,
    pressures: NumberArray[OneDimension],
) -> None:
    """
    Writes the flowing pressure at each connection into `pressures`, walking outward from
    `reference_depth`.

    The wellbore is walked first down through the connections at or below `reference_depth`, then
    up through the connections above it, nearest connection first. Each segment carries the
    combined rate of every connection beneath it, since a producer's flow rises past them and an
    injector's falls to them. Friction acts against the flow, so it adds to the pressure going
    against the flow and subtracts going with it. Hydrostatic head follows each segment's vertical
    extent, and friction its length along the wellbore. A segment with no flow holds the
    saturation-weighted reservoir fluid of the connection it ends at.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_measured_depth: Measured depth along the wellbore of `reference_depth`.
    :param reference_pressure: Pressure at `reference_depth`.
    :param connection_oil_rates: Each connection's own oil rate, at reservoir conditions.
    :param connection_water_rates: Each connection's own water rate, at reservoir conditions.
    :param connection_gas_rates: Each connection's own gas rate, at reservoir conditions.
    :param representative_depths: One vertical depth per connection.
    :param representative_measured_depths: One measured depth along the wellbore per connection.
    :param connection_fluids: Reservoir conditions at each connection.
    :param is_injector: Whether this well is an injector.
    :param hydrostatic_divisor: The model's unit system's gravitational factor times its
        hydrostatic area factor, which turns the weight of a static column into a pressure.
    :param branches: How the branches of the wellbore join, with no laterals for a single bore.
    :param pressures: Output array, one entry per connection. A connection with no flow beneath
        it whose saturations sum to zero gets `NaN`.
    """
    walk = plan_tree_walk(
        reference_depth=reference_depth,
        reference_measured_depth=reference_measured_depth,
        representative_depths=representative_depths,
        representative_measured_depths=representative_measured_depths,
        connection_oil_rates=connection_oil_rates,
        connection_water_rates=connection_water_rates,
        connection_gas_rates=connection_gas_rates,
        branches=branches,
    )
    count = connection_oil_rates.shape[0]
    nodes = (
        pressures
        if pressures.shape[0] == walk.node_count
        else np.empty(walk.node_count, dtype=pressures.dtype)
    )
    friction_sign = -1.0 if is_injector else 1.0
    for step in range(walk.connection_indices.shape[0]):
        idx = walk.connection_indices[step]
        previous = walk.previous_indices[step]
        previous_pressure = reference_pressure if previous < 0 else nodes[previous]
        geometric_sign = walk.geometric_signs[step]
        remaining_rates = PhaseValues(
            oil=walk.carried_oil_rates[step],
            water=walk.carried_water_rates[step],
            gas=walk.carried_gas_rates[step],
        )
        densities = PhaseValues(
            oil=connection_fluids.oil_densities[idx],  # type: ignore[arg-type]
            water=connection_fluids.water_densities[idx],  # type: ignore[arg-type]
            gas=connection_fluids.gas_densities[idx],  # type: ignore[arg-type]
        )
        viscosities = PhaseValues(
            oil=connection_fluids.oil_viscosities[idx],  # type: ignore[arg-type]
            water=connection_fluids.water_viscosities[idx],  # type: ignore[arg-type]
            gas=connection_fluids.gas_viscosities[idx],  # type: ignore[arg-type]
        )

        if remaining_rates.oil + remaining_rates.water + remaining_rates.gas == 0:
            mixture_density = compute_static_mixture_density(
                saturations=PhaseValues(
                    oil=connection_fluids.oil_saturations[idx],  # type: ignore[arg-type]
                    water=connection_fluids.water_saturations[idx],  # type: ignore[arg-type]
                    gas=connection_fluids.gas_saturations[idx],  # type: ignore[arg-type]
                ),
                densities=densities,
            )
            hydrostatic = (
                mixture_density * model.gravitational_acceleration * walk.vertical_distances[step]
            ) / hydrostatic_divisor
            nodes[walk.end_nodes[step]] = previous_pressure + geometric_sign * hydrostatic
        else:
            (
                liquid_rate,
                gas_rate,
                liquid_density,
                gas_density,
                liquid_viscosity,
                gas_viscosity,
            ) = pool_liquid_phase(
                rates=remaining_rates,
                densities=densities,
                viscosities=viscosities,
            )
            drop = compute_segment_drop(
                model=model,
                length=walk.segment_lengths[step],
                inclination_from_vertical=walk.inclinations_from_vertical[step],  # type: ignore[arg-type]
                superficial_liquid_velocity=compute_superficial_velocity(
                    rate=liquid_rate,
                    tubing_inner_diameter=model.tubing_inner_diameter,
                    rate_time_factor=model.rate_time_factor,
                ),
                superficial_gas_velocity=compute_superficial_velocity(
                    rate=gas_rate,
                    tubing_inner_diameter=model.tubing_inner_diameter,
                    rate_time_factor=model.rate_time_factor,
                ),
                liquid_density=liquid_density,
                gas_density=gas_density,
                liquid_viscosity=liquid_viscosity,
                gas_viscosity=gas_viscosity,
                gas_liquid_surface_tension=connection_fluids.gas_liquid_surface_tensions[idx],  # type: ignore[arg-type]
                pressure=connection_fluids.pressures[idx],  # type: ignore[arg-type]
                apply_acceleration=not is_injector,
            )
            nodes[walk.end_nodes[step]] = previous_pressure + combine_segment_drop(
                drop=drop,
                geometric_sign=geometric_sign,
                friction_direction=friction_sign
                * walk.flow_directions[step]
                * walk.walk_signs[step],
            )
    if pressures.shape[0] != walk.node_count:
        pressures[:] = nodes[:count]


def compute_perforation_pressures(
    model: WoldesemayatGhajarWellbore,
    reference_depth: Number,
    reference_measured_depth: Number,
    reference_pressure: Number,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_fluids: ConnectionFluids,
    is_injector: Boolean,
    branches: BranchTree | None = None,
    out: NumberArray[OneDimension] | None = None,
    dtype: npt.DTypeLike = None,
) -> NumberArray[OneDimension]:
    """
    Computes the flowing pressure at each connection.

    See `walk_perforation_pressures` for how the wellbore is walked.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_measured_depth: Measured depth along the wellbore of `reference_depth`.
    :param reference_pressure: Pressure at `reference_depth`.
    :param connection_oil_rates: Each connection's own oil rate, at reservoir conditions.
    :param connection_water_rates: Each connection's own water rate, at reservoir conditions.
    :param connection_gas_rates: Each connection's own gas rate, at reservoir conditions.
    :param representative_depths: One vertical depth per connection.
    :param representative_measured_depths: One measured depth along the wellbore per connection.
    :param connection_fluids: Reservoir conditions at each connection.
    :param is_injector: Whether this well is an injector.
    :param branches: How the branches of the wellbore join. A single bore, with no laterals, if
        not given.
    :param out: Optional preallocated output array, one entry per connection.
    :param dtype: Optional output array data type. Ignored if `out` is given. The data type of
        `representative_depths` if not given.
    :returns: Pressure at each connection.
    :raises ValueError: If the per-connection inputs don't all have the same length, or `out`
        is the wrong length.
    """
    count = len(representative_depths)
    if not (
        len(representative_measured_depths)
        == len(connection_oil_rates)
        == len(connection_water_rates)
        == len(connection_gas_rates)
        == len(connection_fluids.pressures)
        == count
    ):
        raise ValueError("All per-connection inputs must have the same length.")
    if out is not None and len(out) != count:
        raise ValueError("If given, `out` must have one entry per connection.")

    pressures: NumberArray[OneDimension]
    if out is not None:
        pressures = typing.cast("NumberArray[OneDimension]", out)
    else:
        pressures = typing.cast(
            "NumberArray[OneDimension]",
            np.empty(
                count,
                dtype=np.dtype(dtype)
                if dtype is not None
                else np.asarray(representative_depths).dtype,
            ),
        )

    walk_perforation_pressures(
        model=model,
        reference_depth=reference_depth,
        reference_measured_depth=reference_measured_depth,
        reference_pressure=reference_pressure,
        connection_oil_rates=connection_oil_rates,
        connection_water_rates=connection_water_rates,
        connection_gas_rates=connection_gas_rates,
        representative_depths=representative_depths,
        representative_measured_depths=representative_measured_depths,
        branches=make_single_bore_tree(dtype=pressures.dtype) if branches is None else branches,
        connection_fluids=connection_fluids,
        is_injector=is_injector,
        hydrostatic_divisor=get_hydrostatic_divisor(model.unit_system),
        pressures=pressures,
    )
    return pressures


@numba.njit(cache=True, error_model="numpy")
def compute_tubing_head_pressure(
    model: WoldesemayatGhajarWellbore,
    reference_depth: Number,
    reference_pressure: Number,
    rates: PhaseValues,
    surface_sample: SurfaceSample,
    is_injector: Boolean,
) -> Number:
    """
    Computes tubing head pressure at surface.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_pressure: Pressure at `reference_depth`.
    :param rates: Rate of each phase, at reservoir conditions.
    :param surface_sample: Fluid properties at surface
        conditions. `densities`, `viscosities`, and
        `gas_liquid_surface_tension` are all required, as this
        correlation needs a real liquid/gas split, not just a single
        mixture value.
    :param is_injector: Whether this well is an injector.
    :returns: Tubing head pressure. `NaN` if `densities`, `viscosities` or
        `gas_liquid_surface_tension` is `NaN`, or if the well has no flow and `density` is `NaN`.
    """
    dz = 0.0 - reference_depth
    total_rate = rates.oil + rates.water + rates.gas
    friction_sign = -1.0 if is_injector else 1.0

    if total_rate == 0:
        static_density = surface_sample.density
        return (
            reference_pressure
            - static_density * model.gravitational_acceleration * abs(dz) * model.hydrostatic_scale
        )

    densities = surface_sample.densities
    viscosities = surface_sample.viscosities
    gas_liquid_surface_tension = surface_sample.gas_liquid_surface_tension
    if not has_two_phase_surface_properties(
        densities=densities,
        viscosities=viscosities,
        gas_liquid_surface_tension=gas_liquid_surface_tension,
    ):
        return math.nan

    (
        liquid_rate,
        gas_rate,
        liquid_density,
        gas_density,
        liquid_viscosity,
        gas_viscosity,
    ) = pool_liquid_phase(
        rates=rates,
        densities=densities,
        viscosities=viscosities,
    )
    drop = compute_segment_drop(
        model=model,
        length=abs(dz),
        inclination_from_vertical=0.0,
        superficial_liquid_velocity=compute_superficial_velocity(
            rate=liquid_rate,
            tubing_inner_diameter=model.tubing_inner_diameter,
            rate_time_factor=model.rate_time_factor,
        ),
        superficial_gas_velocity=compute_superficial_velocity(
            rate=gas_rate,
            tubing_inner_diameter=model.tubing_inner_diameter,
            rate_time_factor=model.rate_time_factor,
        ),
        liquid_density=liquid_density,
        gas_density=gas_density,
        liquid_viscosity=liquid_viscosity,
        gas_viscosity=gas_viscosity,
        gas_liquid_surface_tension=gas_liquid_surface_tension,
        pressure=reference_pressure,
        apply_acceleration=False,
    )
    return (
        reference_pressure - (drop.hydrostatic + drop.acceleration) - friction_sign * drop.friction
    )


@numba.njit(cache=True, error_model="numpy")
def march_segment_from_table(
    model: WoldesemayatGhajarWellbore,
    pressure: Number,
    length: Number,
    inclination_from_vertical: Number,
    geometric_sign: Number,
    flow_direction: Number,
    walk_sign: Number,
    surface_rates: PhaseValues,
    tubing_fluid_table: TubingFluidTable,
    is_injector: Boolean,
    sub_segment_count: Integer,
) -> Number:
    """
    Finds the pressure at the far end of a stretch of the wellbore, by marching along it in
    equal sub-segments with the fluids of each read from `tubing_fluid_table` at its own pressure.

    Acceleration is neglected.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param pressure: Pressure at the near end of the stretch.
    :param length: Length of the stretch along the wellbore.
    :param inclination_from_vertical: Inclination of the stretch from vertical, in radians.
    :param geometric_sign: One if the far end is deeper than the near end, negative one if it is
        shallower.
    :param surface_rates: Rate of each phase carried along the stretch, at surface
        conditions. The gas rate is the total, free and dissolved.
    :param tubing_fluid_table: The well's fluid properties against pressure.
    :param flow_direction: `1` if the stretch carries flow the way the well flows, `-1` if
        connections that flow against the well have turned it around.
    :param walk_sign: `1` if the march goes against the well's flow, `-1` if it goes with it.
    :param is_injector: Whether this well is an injector.
    :param sub_segment_count: Number of sub-segments to march in.
    :returns: Pressure at the far end.
    """
    oil_rate = surface_rates.oil
    water_rate = surface_rates.water
    gas_rate = surface_rates.gas
    friction_sign = -1.0 if is_injector else 1.0
    sub_length = length / sub_segment_count
    previous_change = 0.0
    table_min_pressure = tubing_fluid_table.pressures[0]
    for _ in range(sub_segment_count):
        end_pressure = pressure + previous_change
        for _ in range(MARCH_ITERATIONS):
            mean_pressure = 0.5 * (pressure + end_pressure)
            # A pressure below the table's lowest is read as the lowest, which a THP search
            # can probe when a candidate BHP is too low to lift the fluid.
            local_pressure = max(mean_pressure, table_min_pressure)
            flow = compute_two_phase_flow(
                table=tubing_fluid_table,
                pressure=local_pressure,
                surface_oil_rate=oil_rate,
                surface_water_rate=water_rate,
                surface_gas_rate=gas_rate,
                tubing_inner_diameter=model.tubing_inner_diameter,
                rate_time_factor=model.rate_time_factor,
            )
            drop = compute_segment_drop(
                model=model,
                length=sub_length,
                inclination_from_vertical=inclination_from_vertical,
                superficial_liquid_velocity=flow.superficial_liquid_velocity,
                superficial_gas_velocity=flow.superficial_gas_velocity,
                liquid_density=flow.liquid_density,
                gas_density=flow.gas_density,
                liquid_viscosity=flow.liquid_viscosity,
                gas_viscosity=flow.gas_viscosity,
                gas_liquid_surface_tension=flow.gas_liquid_surface_tension,
                pressure=local_pressure,
                apply_acceleration=not is_injector,
            )
            next_end_pressure = pressure + combine_segment_drop(
                drop=drop,
                geometric_sign=geometric_sign,
                friction_direction=friction_sign * flow_direction * walk_sign,
            )
            end_pressure = next_end_pressure
        previous_change = end_pressure - pressure
        pressure = end_pressure
    return pressure


@numba.njit(cache=True, error_model="numpy")
def compute_tubing_head_pressure_from_table(
    model: WoldesemayatGhajarWellbore,
    reference_depth: Number,
    reference_pressure: Number,
    surface_rates: PhaseValues,
    tubing_fluid_table: TubingFluidTable,
    is_injector: Boolean,
    static_density: Number,
) -> Number:
    """
    Computes tubing head pressure by marching up the tubing in segments, with the fluids of each
    segment read from `tubing_fluid_table` at that segment's own pressure.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_pressure: Pressure at `reference_depth`.
    :param surface_rates: Rate of each phase at surface conditions. The gas rate is the
        total, free and dissolved.
    :param tubing_fluid_table: The well's fluid properties against pressure.
    :param is_injector: Whether this well is an injector.
    :param static_density: Density of the column when the well has no flow. `NaN` if unknown.
    :returns: Tubing head pressure. `NaN` if the well has no flow and `static_density` is `NaN`.
    """
    length = abs(0.0 - reference_depth)
    if surface_rates.oil + surface_rates.water + surface_rates.gas == 0:
        density = static_density
        return (
            reference_pressure
            - density * model.gravitational_acceleration * length * model.hydrostatic_scale
        )
    return march_segment_from_table(
        model=model,
        pressure=reference_pressure,
        length=length,
        inclination_from_vertical=0.0,
        geometric_sign=-1.0,
        flow_direction=1.0,
        walk_sign=-1.0,
        surface_rates=surface_rates,
        tubing_fluid_table=tubing_fluid_table,
        is_injector=is_injector,
        sub_segment_count=tubing_fluid_table.segment_count,
    )


@numba.njit(cache=True, error_model="numpy")
def walk_perforation_pressures_from_table(
    model: WoldesemayatGhajarWellbore,
    reference_depth: Number,
    reference_measured_depth: Number,
    reference_pressure: Number,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_fluids: ConnectionFluids,
    tubing_fluid_table: TubingFluidTable,
    is_injector: Boolean,
    branches: BranchTree,
    pressures: NumberArray[OneDimension],
) -> None:
    """
    Writes the flowing pressure at each connection into `pressures`, walking outward from
    `reference_depth` as `walk_perforation_pressures` does, but with the fluids in every stretch
    of the wellbore read from `tubing_fluid_table` at the pressure there.

    The rates are turned into surface-condition rates first, so that the gas that expands and the
    gas that comes out of solution at the lower pressure inside the wellbore is counted, rather
    than the volumes at the pressure of the connected cell. A stretch with no flow holds the
    saturation-weighted reservoir fluid of the connection it ends at.

    :param model: This well's `WoldesemayatGhajarWellbore`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_measured_depth: Measured depth along the wellbore of `reference_depth`.
    :param reference_pressure: Pressure at `reference_depth`.
    :param connection_oil_rates: Each connection's own oil rate, at reservoir conditions.
    :param connection_water_rates: Each connection's own water rate, at reservoir conditions.
    :param connection_gas_rates: Each connection's own gas rate, at reservoir conditions.
    :param representative_depths: One vertical depth per connection.
    :param representative_measured_depths: One measured depth along the wellbore per connection.
    :param connection_fluids: Reservoir conditions at each connection.
    :param tubing_fluid_table: The well's fluid properties against pressure.
    :param is_injector: Whether this well is an injector.
    :param branches: How the branches of the wellbore join, with no laterals for a single bore.
    :param pressures: Output array, one entry per connection. A connection with no flow beneath
        it whose saturations sum to zero gets `NaN`.
    """
    surface_oil_rates, surface_water_rates, surface_gas_rates = compute_connection_surface_rates(
        connection_oil_rates=connection_oil_rates,
        connection_water_rates=connection_water_rates,
        connection_gas_rates=connection_gas_rates,
        oil_formation_volume_factors=connection_fluids.oil_formation_volume_factors,
        water_formation_volume_factors=connection_fluids.water_formation_volume_factors,
        gas_formation_volume_factors=connection_fluids.gas_formation_volume_factors,
        solution_gas_oil_ratios=connection_fluids.solution_gas_oil_ratios,
        vaporized_oil_gas_ratios=connection_fluids.vaporized_oil_gas_ratios,
        solution_gas_water_ratios=connection_fluids.solution_gas_water_ratios,
        vaporized_water_gas_ratios=connection_fluids.vaporized_water_gas_ratios,
        stb_to_volume_factor=tubing_fluid_table.stb_to_volume_factor,
        is_injector=is_injector,
    )
    walk = plan_tree_walk(
        reference_depth=reference_depth,
        reference_measured_depth=reference_measured_depth,
        representative_depths=representative_depths,
        representative_measured_depths=representative_measured_depths,
        connection_oil_rates=surface_oil_rates,
        connection_water_rates=surface_water_rates,
        connection_gas_rates=surface_gas_rates,
        branches=branches,
    )
    count = connection_oil_rates.shape[0]
    nodes = (
        pressures
        if pressures.shape[0] == walk.node_count
        else np.empty(walk.node_count, dtype=pressures.dtype)
    )
    target_length = np.sum(walk.segment_lengths) / tubing_fluid_table.segment_count
    for step in range(walk.connection_indices.shape[0]):
        idx = walk.connection_indices[step]
        previous = walk.previous_indices[step]
        previous_pressure = reference_pressure if previous < 0 else nodes[previous]
        geometric_sign = walk.geometric_signs[step]
        remaining_rates = PhaseValues(
            oil=walk.carried_oil_rates[step],
            water=walk.carried_water_rates[step],
            gas=walk.carried_gas_rates[step],
        )
        if remaining_rates.oil + remaining_rates.water + remaining_rates.gas == 0:
            mixture_density = compute_static_mixture_density(
                saturations=PhaseValues(
                    oil=connection_fluids.oil_saturations[idx],  # type: ignore[arg-type]
                    water=connection_fluids.water_saturations[idx],  # type: ignore[arg-type]
                    gas=connection_fluids.gas_saturations[idx],  # type: ignore[arg-type]
                ),
                densities=PhaseValues(
                    oil=connection_fluids.oil_densities[idx],  # type: ignore[arg-type]
                    water=connection_fluids.water_densities[idx],  # type: ignore[arg-type]
                    gas=connection_fluids.gas_densities[idx],  # type: ignore[arg-type]
                ),
            )
            nodes[walk.end_nodes[step]] = (
                previous_pressure
                + geometric_sign
                * mixture_density
                * model.gravitational_acceleration
                * walk.vertical_distances[step]
                * model.hydrostatic_scale
            )
        else:
            sub_segment_count = 1
            if target_length > 0.0:
                sub_segment_count = max(
                    1, int(np.ceil(walk.segment_lengths[step] / target_length))
                )
            nodes[walk.end_nodes[step]] = march_segment_from_table(
                model=model,
                pressure=previous_pressure,  # type: ignore[arg-type]
                length=walk.segment_lengths[step],
                inclination_from_vertical=walk.inclinations_from_vertical[step],  # type: ignore[arg-type]
                geometric_sign=geometric_sign,
                flow_direction=walk.flow_directions[step],
                walk_sign=walk.walk_signs[step],
                surface_rates=remaining_rates,
                tubing_fluid_table=tubing_fluid_table,
                is_injector=is_injector,
                sub_segment_count=sub_segment_count,
            )
    if pressures.shape[0] != walk.node_count:
        pressures[:] = nodes[:count]
