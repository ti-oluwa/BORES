"""
Hagedorn & Brown (1965) two-phase slip wellbore hydraulics, with the Griffith bubble-flow correction.

References:
    Hagedorn, A. R. and Brown, K. E. (1965). Experimental study of pressure gradients occurring
        during continuous two-phase flow in small-diameter vertical conduits. Journal of Petroleum
        Technology 17(4), 475-484.
    Griffith, P. and Wallis, G. B. (1961). Two-phase slug flow. Journal of Heat Transfer 83(3),
        307-318 (to verify that this is the bubble-slip source).

The Griffith bubble-flow correction applies at low gas fractions; the slip velocity is
`GRIFFITH_BUBBLE_SLIP_VELOCITY_FEET_PER_SECOND` in `bores.constants` (0.8 ft/s, to verify against
the source).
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
    smooth_step,
    validate_tubing_fluid_options,
)
from bores.wells.hydraulics.tubing_fluids import (
    MARCH_ITERATIONS,
    TubingFluidTable,
    compute_connection_surface_rates,
    compute_two_phase_flow,
)

__all__ = [
    "HagedornBrownWellbore",
    "compute_bubble_flow_weight",
    "compute_griffith_holdup",
    "compute_hagedorn_brown_holdup",
    "compute_perforation_pressures",
    "compute_regime_segment_drop",
    "compute_secondary_correlation_factor",
    "compute_segment_drop",
    "compute_tubing_head_pressure",
    "compute_tubing_head_pressure_from_table",
    "hagedorn_brown_wellbore",
    "is_griffith_bubble_flow",
    "march_segment_from_table",
    "walk_perforation_pressures_from_table",
]


class HagedornBrownWellbore(typing.NamedTuple):
    """Configuration for the Hagedorn & Brown two-phase slip wellbore hydraulics model."""

    tubing_inner_diameter: Number
    """Tubing inner diameter."""

    tubing_roughness: Number
    """Absolute pipe roughness. `NaN` for a smooth pipe."""

    friction_method: Integer
    """
    Which single-phase friction-factor correlation is used: `0` for the
    simplified correlation, `1` for Colebrook.
    """

    gravitational_acceleration: Number
    """Acceleration due to gravity, in this model's unit system."""

    griffith_slip_velocity: Number
    """
    Bubble rise velocity used by the Griffith correlation, for the
    bubble-flow regime. In this model's unit system.
    """

    flow_pattern_transition_band: Number
    """
    Half-width of the smooth blend between the bubble-flow and the Hagedorn and Brown results, as
    a fraction of the bubble-flow boundary's gas fraction. `0.0` keeps the published abrupt
    switch, where the pressure drop jumps.
    """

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

    viscosity_scale: Number
    """
    `c.VISCOSITY_SCALE_<unit_system>` - converts a viscosity from this
    unit system's reporting unit (cP for FIELD/METRIC/LAB, already Pa*s
    for SI) to the coherent unit the Reynolds number needs.
    """

    field_length_factor: Number
    """
    Multiplies a length in this model's own unit system to get feet.
    `1.0` for a FIELD model. Used only by `is_griffith_bubble_flow`,
    whose empirical flow-regime boundary is a dimensional fit valid
    only in ft/s and ft.
    """

    field_density_factor: Number
    """Multiplies a density in this model's own unit system to get lbm/ft3. `1.0` for FIELD."""

    field_viscosity_factor: Number
    """Multiplies a viscosity in this model's own unit system to get cP. `1.0` for FIELD."""

    field_pressure_factor: Number
    """Multiplies a pressure in this model's own unit system to get psi. `1.0` for FIELD."""

    hydrostatic_scale: Number
    """
    Unit-conversion factor converting a `density * velocity-squared` or
    `density * gravitational_acceleration * length` term into this
    model's own pressure unit. Applied to both the hydrostatic and the
    friction term, since both are that same kind of quantity before
    conversion.
    """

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
        return self._replace(
            tubing_inner_diameter=scale(self.tubing_inner_diameter, length_factor),
            tubing_roughness=scale(self.tubing_roughness, length_factor),
            gravitational_acceleration=scale(self.gravitational_acceleration, length_factor),
            griffith_slip_velocity=scale(self.griffith_slip_velocity, length_factor),
            rate_time_factor=get_unit_system_constant(
                prefix="RATE_TIME_FACTOR", unit_system=target
            ),
            viscosity_scale=get_unit_system_constant(prefix="VISCOSITY_SCALE", unit_system=target),
            field_length_factor=get_conversion_factors(target, UnitSystem.FIELD, table=table)[
                "length"
            ],
            field_density_factor=get_conversion_factors(target, UnitSystem.FIELD, table=table)[
                "density"
            ],
            field_viscosity_factor=get_conversion_factors(target, UnitSystem.FIELD, table=table)[
                "viscosity"
            ],
            field_pressure_factor=get_conversion_factors(target, UnitSystem.FIELD, table=table)[
                "pressure"
            ],
            hydrostatic_scale=1.0
            / (
                get_unit_system_constant(prefix="GRAVITATIONAL_FACTOR", unit_system=target)
                * get_unit_system_constant(prefix="HYDROSTATIC_AREA_FACTOR", unit_system=target)
            ),
            unit_system_tag=UNIT_SYSTEM_TAGS[target],
        )


def hagedorn_brown_wellbore(
    *,
    tubing_inner_diameter: Number,
    tubing_roughness: Number | None = None,
    friction_method: FrictionMethod = "simplified",
    unit_system: UnitSystem = UnitSystem.FIELD,
    gravitational_acceleration: Number | None = None,
    griffith_slip_velocity: Number | None = None,
    flow_pattern_transition_band: Number | None = None,
    laminar_reynolds_limit: Number | None = None,
    turbulent_reynolds_limit: Number | None = None,
    friction_max_iterations: Integer | None = None,
    friction_tolerance: Number | None = None,
    tubing_fluid_table: TubingFluidTable | None = None,
    use_tubing_fluid_table: Boolean = False,
) -> WellBoreModel:
    """
    Builds a `WellBoreModel` wrapping a fully configured `HagedornBrownWellbore`.

    Hagedorn & Brown was built from a vertical test well and doesn't
    correct its liquid holdup for pipe inclination the way Beggs & Brill
    does, so it is best suited to wells that are vertical or close to it.
    It is generally regarded as one of the more reliable correlations for
    oil wells in that range.

    :param tubing_inner_diameter: Tubing inner diameter.
    :param tubing_roughness: Absolute pipe roughness. `None` for a smooth pipe.
    :param friction_method: Which single-phase friction-factor correlation to use.
    :param unit_system: This model's unit system.
    :param gravitational_acceleration: Acceleration due to gravity. Resolved
        from `unit_system`'s standard gravity if not given.
    :param griffith_slip_velocity: Bubble rise velocity for the Griffith
        bubble-flow correction. Resolved from a standard value if not given.
    :param flow_pattern_transition_band: Half-width of the smooth blend between the bubble-flow
        result and the Hagedorn and Brown result, as a fraction of the bubble-flow boundary's gas
        fraction. The published method switches abruptly there, so the pressure drop jumps. `0.0`
        keeps that. `c.WELLBORE_FLOW_PATTERN_TRANSITION_BAND` if not given.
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
    :returns: `WellBoreModel(name="hagedorn_brown", options=<HagedornBrownWellbore>)`.
    """
    validate_tubing_fluid_options(
        tubing_fluid_table=tubing_fluid_table,
        use_tubing_fluid_table=use_tubing_fluid_table,
        unit_system=unit_system,
    )
    if unit_system != UnitSystem.FIELD:
        factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
        length_factor = factors["length"]
    else:
        length_factor = 1.0

    if gravitational_acceleration is None:
        gravitational_acceleration = (
            c.ACCELERATION_DUE_TO_GRAVITY_FEET_PER_SECONDS_SQUARE * length_factor
        )
    if griffith_slip_velocity is None:
        griffith_slip_velocity = c.GRIFFITH_BUBBLE_SLIP_VELOCITY_FEET_PER_SECOND * length_factor

    options = HagedornBrownWellbore(
        tubing_inner_diameter=tubing_inner_diameter,
        tubing_roughness=tubing_roughness if tubing_roughness is not None else float("nan"),
        friction_method=1 if friction_method == "colebrook" else 0,
        gravitational_acceleration=typing.cast(Number, gravitational_acceleration),
        griffith_slip_velocity=typing.cast(Number, griffith_slip_velocity),
        flow_pattern_transition_band=(
            flow_pattern_transition_band
            if flow_pattern_transition_band is not None
            else c.WELLBORE_FLOW_PATTERN_TRANSITION_BAND
        ),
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
        viscosity_scale=get_unit_system_constant(
            prefix="VISCOSITY_SCALE", unit_system=unit_system
        ),
        field_length_factor=get_conversion_factors(unit_system, UnitSystem.FIELD)["length"],
        field_density_factor=get_conversion_factors(unit_system, UnitSystem.FIELD)["density"],
        field_viscosity_factor=get_conversion_factors(unit_system, UnitSystem.FIELD)["viscosity"],
        field_pressure_factor=get_conversion_factors(unit_system, UnitSystem.FIELD)["pressure"],
        hydrostatic_scale=1.0
        / (
            get_unit_system_constant(prefix="GRAVITATIONAL_FACTOR", unit_system=unit_system)
            * get_unit_system_constant(prefix="HYDROSTATIC_AREA_FACTOR", unit_system=unit_system)
        ),
        unit_system_tag=UNIT_SYSTEM_TAGS[unit_system],
    )
    return WellBoreModel(
        name="hagedorn_brown",
        options=options,
        tubing_fluid_table=tubing_fluid_table,
        use_tubing_fluid_table=use_tubing_fluid_table,
    )


@numba.njit(cache=True, error_model="numpy")
def compute_liquid_velocity_number(
    superficial_liquid_velocity: Number, liquid_density: Number, liquid_surface_tension: Number
) -> Number:
    """
    Computes Hagedorn & Brown's dimensionless liquid velocity number, NLV.

    Field units throughout: velocity in ft/s, density in lbm/ft3, surface
    tension in dyne/cm.

    :param superficial_liquid_velocity: Liquid rate divided by cross-sectional area.
    :param liquid_density: Combined oil-and-water density.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :returns: NLV.
    """
    return 1.938 * superficial_liquid_velocity * (liquid_density / liquid_surface_tension) ** 0.25


@numba.njit(cache=True, error_model="numpy")
def compute_gas_velocity_number(
    superficial_gas_velocity: Number, liquid_density: Number, liquid_surface_tension: Number
) -> Number:
    """
    Computes Hagedorn & Brown's dimensionless gas velocity number, NGV.

    Field units throughout, same as `compute_liquid_velocity_number`.

    :param superficial_gas_velocity: Gas rate divided by cross-sectional area.
    :param liquid_density: Combined oil-and-water density.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :returns: NGV.
    """
    return 1.938 * superficial_gas_velocity * (liquid_density / liquid_surface_tension) ** 0.25


@numba.njit(cache=True, error_model="numpy")
def compute_pipe_diameter_number(
    tubing_inner_diameter: Number, liquid_density: Number, liquid_surface_tension: Number
) -> Number:
    """
    Computes Hagedorn & Brown's dimensionless pipe diameter number, ND.

    Field units throughout: diameter in ft, density in lbm/ft3, surface
    tension in dyne/cm.

    :param tubing_inner_diameter: Tubing inner diameter.
    :param liquid_density: Combined oil-and-water density.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :returns: ND.
    """
    return 120.872 * tubing_inner_diameter * (liquid_density / liquid_surface_tension) ** 0.5


@numba.njit(cache=True, error_model="numpy")
def compute_liquid_viscosity_number(
    liquid_viscosity: Number, liquid_density: Number, liquid_surface_tension: Number
) -> Number:
    """
    Computes Hagedorn & Brown's dimensionless liquid viscosity number, NL.

    Field units throughout: viscosity in cP, density in lbm/ft3, surface
    tension in dyne/cm.

    :param liquid_viscosity: Combined oil-and-water viscosity.
    :param liquid_density: Combined oil-and-water density.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :returns: NL.
    """
    return (
        0.15726 * liquid_viscosity * (1.0 / (liquid_density * liquid_surface_tension**3)) ** 0.25
    )


SECONDARY_GROUP_FIRST_JOIN = 0.025
"""Secondary group value where the curve fit of the secondary correlation factor changes from its cubic to its quadratic."""

SECONDARY_GROUP_SECOND_JOIN = 0.055
"""Secondary group value where the curve fit of the secondary correlation factor changes from its quadratic to its line."""

SECONDARY_GROUP_BLEND_FRACTION = 0.1
"""
Half-width of the blend across each join of the curve fit, as a fraction of the join's value.
The fit's pieces do not meet at the joins, and this closes the gap while leaving the published
fit unchanged elsewhere.
"""


@numba.njit(cache=True, error_model="numpy")
def compute_secondary_correlation_factor(secondary_group: Number) -> Number:
    """
    Computes the secondary correlation factor of Hagedorn and Brown from its dimensionless
    secondary group, using the curve fit of the original chart.

    The fit is a cubic, then a quadratic, then a straight line, and the pieces do not meet where
    they join: the factor steps by 0.6% at the first join and 0.9% at the second, which is about
    20 psi on a well with a 2500 psi liquid column. The chart itself is continuous. Within a
    narrow band around each join the factor is a smooth blend of the two neighbouring pieces, so
    it has no step, and away from the joins it is the published fit.

    :param secondary_group: Dimensionless secondary group, `NGV * NLV**0.38 / ND**2.14`.
    :returns: The secondary correlation factor.
    """
    x = secondary_group
    first_low = SECONDARY_GROUP_FIRST_JOIN * (1.0 - SECONDARY_GROUP_BLEND_FRACTION)
    first_high = SECONDARY_GROUP_FIRST_JOIN * (1.0 + SECONDARY_GROUP_BLEND_FRACTION)
    second_low = SECONDARY_GROUP_SECOND_JOIN * (1.0 - SECONDARY_GROUP_BLEND_FRACTION)
    second_high = SECONDARY_GROUP_SECOND_JOIN * (1.0 + SECONDARY_GROUP_BLEND_FRACTION)

    cubic = 27170.0 * x**3 - 317.52 * x**2 + 0.5472 * x + 0.9999
    if x <= first_low:
        return cubic

    quadratic = -533.33 * x**2 + 58.524 * x + 0.1171
    if x < first_high:
        weight = smooth_step((x - first_low) / (first_high - first_low))
        return (1.0 - weight) * cubic + weight * quadratic

    if x <= second_low:
        return quadratic

    line = 2.5714 * x + 1.5962
    if x < second_high:
        weight = smooth_step((x - second_low) / (second_high - second_low))
        return (1.0 - weight) * quadratic + weight * line
    return line


@numba.njit(cache=True, error_model="numpy")
def compute_hagedorn_brown_holdup(
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    liquid_density: Number,
    liquid_viscosity: Number,
    liquid_surface_tension: Number,
    tubing_inner_diameter: Number,
    pressure: Number,
) -> Number:
    """
    Computes in-situ liquid holdup per Hagedorn & Brown (1965), using the
    curve-fit form of the original correlation charts.

    Field units throughout: velocities in ft/s, density in lbm/ft3,
    viscosity in cP, surface tension in dyne/cm, diameter in ft, pressure
    in psia.

    :param superficial_liquid_velocity: Liquid rate divided by cross-sectional area.
    :param superficial_gas_velocity: Gas rate divided by cross-sectional area.
    :param liquid_density: Combined oil-and-water density.
    :param liquid_viscosity: Combined oil-and-water viscosity.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :param tubing_inner_diameter: Tubing inner diameter.
    :param pressure: Local pressure, for the H group's pressure term.
    :returns: In-situ liquid holdup, always at least the no-slip holdup.
    """
    mixture_velocity = superficial_liquid_velocity + superficial_gas_velocity
    no_slip_holdup = superficial_liquid_velocity / mixture_velocity

    nlv = compute_liquid_velocity_number(
        superficial_liquid_velocity, liquid_density, liquid_surface_tension
    )
    ngv = compute_gas_velocity_number(
        superficial_gas_velocity, liquid_density, liquid_surface_tension
    )
    nd = compute_pipe_diameter_number(
        tubing_inner_diameter, liquid_density, liquid_surface_tension
    )
    nl = compute_liquid_viscosity_number(liquid_viscosity, liquid_density, liquid_surface_tension)

    viscosity_number_coefficient = 0.061 * nl**3 - 0.0929 * nl**2 + 0.0505 * nl + 0.0019
    primary_group = (
        (nlv / ngv**0.575) * (pressure / 14.7) ** 0.1 * viscosity_number_coefficient / nd
    )
    secondary_group = (ngv * nlv**0.38) / nd**2.14

    psi = compute_secondary_correlation_factor(secondary_group)

    holdup_ratio = math.sqrt(
        (0.0047 + 1123.32 * primary_group + 729489.64 * primary_group**2)
        / (1.0 + 1097.1566 * primary_group + 722153.97 * primary_group**2)
    )
    holdup = holdup_ratio * psi
    return max(holdup, no_slip_holdup)


@numba.njit(cache=True, error_model="numpy")
def is_griffith_bubble_flow(
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    tubing_inner_diameter: Number,
    field_length_factor: Number,
) -> Boolean:
    """
    Checks whether flow falls in the bubble-flow regime Griffith's
    correlation applies to, per the boundary Hagedorn & Brown adopted for it.

    The `1.071`/`0.2218` boundary is a dimensional empirical fit from the
    original paper, only valid with velocity in ft/s and diameter in ft -
    unlike every other quantity in this module, it isn't something a
    unit-system scale *factor* can fix, since the coefficients themselves
    carry implicit units. `field_length_factor` converts the velocity and
    diameter to ft/s and ft for this one check; the boolean result needs
    no converting back.

    :param superficial_liquid_velocity: Liquid rate divided by
        cross-sectional area, in this model's own unit system.
    :param superficial_gas_velocity: Gas rate divided by cross-sectional
        area, in this model's own unit system.
    :param tubing_inner_diameter: Tubing inner diameter, in this model's
        own unit system.
    :param field_length_factor: `HagedornBrownWellbore.field_length_factor` -
        multiplies a length (or, here, a velocity - both scale the same
        way under a pure length-unit change) in this model's own unit
        system to get feet (or ft/s). `1.0` for a FIELD model.
    :returns: Whether the bubble-flow correction applies.
    """
    liquid_velocity_fps = superficial_liquid_velocity * field_length_factor
    gas_velocity_fps = superficial_gas_velocity * field_length_factor
    diameter_ft = tubing_inner_diameter * field_length_factor
    mixture_velocity_fps = liquid_velocity_fps + gas_velocity_fps
    no_slip_gas_fraction = gas_velocity_fps / mixture_velocity_fps
    bubble_flow_boundary = max(1.071 - 0.2218 * mixture_velocity_fps**2 / diameter_ft, 0.13)
    return no_slip_gas_fraction < bubble_flow_boundary


@numba.njit(cache=True, error_model="numpy")
def compute_bubble_flow_weight(
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    tubing_inner_diameter: Number,
    field_length_factor: Number,
    flow_pattern_transition_band: Number,
) -> Number:
    """
    Computes how much of the bubble-flow result a segment's pressure drop takes, the rest coming
    from the Hagedorn and Brown result.

    With no transition band the weight is one in bubble flow and zero outside it, the published
    abrupt switch. With a band, the weight eases smoothly from one to zero across it, centred on
    the bubble-flow boundary.

    :param superficial_liquid_velocity: Superficial liquid velocity.
    :param superficial_gas_velocity: Superficial gas velocity.
    :param tubing_inner_diameter: Tubing inner diameter.
    :param field_length_factor: Multiplies a length in this model's unit system to get feet.
    :param flow_pattern_transition_band: Half-width of the blend, as a fraction of the boundary's
        gas fraction. `0.0` for the abrupt switch.
    :returns: A weight between zero and one for the bubble-flow result.
    """
    if flow_pattern_transition_band <= 0.0:
        in_bubble_flow = is_griffith_bubble_flow(
            superficial_liquid_velocity=superficial_liquid_velocity,
            superficial_gas_velocity=superficial_gas_velocity,
            tubing_inner_diameter=tubing_inner_diameter,
            field_length_factor=field_length_factor,
        )
        return 1.0 if in_bubble_flow else 0.0

    gas_velocity_fps = superficial_gas_velocity * field_length_factor
    mixture_velocity_fps = (superficial_liquid_velocity + superficial_gas_velocity) * (
        field_length_factor
    )
    diameter_ft = tubing_inner_diameter * field_length_factor
    boundary = max(1.071 - 0.2218 * mixture_velocity_fps**2 / diameter_ft, 0.13)
    distance = (boundary - gas_velocity_fps / mixture_velocity_fps) / (
        flow_pattern_transition_band * boundary
    )
    return smooth_step(0.5 * (distance + 1.0))


@numba.njit(cache=True, error_model="numpy")
def compute_griffith_holdup(
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    griffith_slip_velocity: Number,
) -> Number:
    """
    Computes liquid holdup in the bubble-flow regime, per Griffith's
    correlation as adopted by Hagedorn & Brown.

    :param superficial_liquid_velocity: Liquid rate divided by cross-sectional area.
    :param superficial_gas_velocity: Gas rate divided by cross-sectional area.
    :param griffith_slip_velocity: Bubble rise velocity, `HagedornBrownWellbore.griffith_slip_velocity`.
    :returns: In-situ liquid holdup for bubble flow.
    """
    mixture_velocity = superficial_liquid_velocity + superficial_gas_velocity
    velocity_ratio = mixture_velocity / griffith_slip_velocity
    return 1.0 - 0.5 * (
        1.0
        + velocity_ratio
        - math.sqrt(
            (1.0 + velocity_ratio) ** 2 - 4.0 * superficial_gas_velocity / griffith_slip_velocity
        )
    )


@numba.njit(cache=True, error_model="numpy")
def compute_regime_segment_drop(
    model: HagedornBrownWellbore,
    length: Number,
    inclination_from_vertical: Number,
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    liquid_density: Number,
    gas_density: Number,
    liquid_viscosity: Number,
    gas_viscosity: Number,
    liquid_surface_tension: Number,
    pressure: Number,
    is_injector: Boolean,
    bubble_flow: Boolean,
) -> PressureDrop:
    """
    Computes the pressure drop across one tubing segment in either the bubble-flow regime or
    the Hagedorn and Brown regime, as `bubble_flow` says.

    Follows the original Hagedorn & Brown (1965) pressure gradient
    equation exactly: the same in-situ (slip) mixture density is used for
    the gravity, friction, and acceleration terms, and the Reynolds number
    uses that same density with a holdup-weighted viscosity. Some later
    software revisions use a different density for the friction term;
    this follows the original paper's own derivation, not those revisions.

    In the bubble-flow regime (per `is_griffith_bubble_flow`), holdup
    switches to the Griffith correlation, and the friction and Reynolds
    number terms switch to using the liquid phase alone rather than the mixture.

    :param model: This well's `HagedornBrownWellbore`.
    :param length: Along-wellbore segment length.
    :param inclination_from_vertical: Segment inclination, in radians. `0`
        is vertical. Hagedorn & Brown's own holdup correlation has no
        inclination correction, so this only affects the vertical
        projection of the segment length, the same as a purely vertical
        correlation would.
    :param superficial_liquid_velocity: Liquid rate divided by cross-sectional area.
    :param superficial_gas_velocity: Gas rate divided by cross-sectional area.
    :param liquid_density: Combined oil-and-water density.
    :param gas_density: Gas density.
    :param liquid_viscosity: Combined oil-and-water viscosity.
    :param gas_viscosity: Gas viscosity.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :param pressure: Local pressure, needed by the holdup correlation.
    :param is_injector: Whether this well is an injector.
    :returns: Pressure drop for this segment, `NaN` if the holdup-weighted viscosity overflows.
    """
    mixture_velocity = superficial_liquid_velocity + superficial_gas_velocity

    if superficial_liquid_velocity <= 0.0:
        in_situ_holdup = 0.0
    elif bubble_flow:
        in_situ_holdup = compute_griffith_holdup(
            superficial_liquid_velocity=superficial_liquid_velocity,
            superficial_gas_velocity=superficial_gas_velocity,
            griffith_slip_velocity=model.griffith_slip_velocity,
        )
    else:
        # The correlation is a dimensional fit (ft/s, lbm/ft3, cP, dyne/cm, ft, psi), so its
        # inputs are converted to those units. The surface tension is in dyne/cm already, and
        # the holdup it returns is a fraction.
        in_situ_holdup = compute_hagedorn_brown_holdup(
            superficial_liquid_velocity=superficial_liquid_velocity * model.field_length_factor,
            superficial_gas_velocity=superficial_gas_velocity * model.field_length_factor,
            liquid_density=liquid_density * model.field_density_factor,
            liquid_viscosity=liquid_viscosity * model.field_viscosity_factor,
            liquid_surface_tension=liquid_surface_tension,
            tubing_inner_diameter=model.tubing_inner_diameter * model.field_length_factor,
            pressure=pressure * model.field_pressure_factor,
        )

    if superficial_liquid_velocity > 0.0:
        # The holdup correlation is fitted to charts and can leave the physical range when the
        # dimensionless groups do. Liquid holdup is never below the no-slip holdup, and never
        # above one.
        in_situ_holdup = min(
            max(in_situ_holdup, superficial_liquid_velocity / mixture_velocity), 1.0
        )

    in_situ_density = liquid_density * in_situ_holdup + gas_density * (1.0 - in_situ_holdup)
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

    if bubble_flow:
        # Griffith's own treatment: friction and the Reynolds number use
        # the liquid phase alone, not the mixture.
        friction_density = liquid_density
        friction_velocity = superficial_liquid_velocity
        reynolds_number = (
            liquid_density
            * superficial_liquid_velocity
            * model.tubing_inner_diameter
            / (liquid_viscosity * model.viscosity_scale)
        )
    else:
        # The original paper's own friction term: the same in-situ
        # mixture density used above for gravity, not a separate
        # no-slip value.
        friction_density = in_situ_density
        friction_velocity = mixture_velocity
        holdup_weighted_viscosity = liquid_viscosity**in_situ_holdup * gas_viscosity ** (
            1.0 - in_situ_holdup
        )
        if math.isinf(holdup_weighted_viscosity):
            return PressureDrop(hydrostatic=math.nan, friction=math.nan, acceleration=math.nan)
        reynolds_number = (
            in_situ_density
            * mixture_velocity
            * model.tubing_inner_diameter
            / (holdup_weighted_viscosity * model.viscosity_scale)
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
            * (friction_density * friction_velocity**2 / 2.0)
            * model.hydrostatic_scale
        )

    # The acceleration is left to the caller: `add_acceleration_drop` for a walk, and the exact
    # difference of the end kinetic energies for a march.
    return PressureDrop(
        hydrostatic=hydrostatic_drop,
        friction=friction_drop,
        acceleration=0.0,
    )


@numba.njit(cache=True, error_model="numpy")
def compute_segment_drop(
    model: HagedornBrownWellbore,
    length: Number,
    inclination_from_vertical: Number,
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    liquid_density: Number,
    gas_density: Number,
    liquid_viscosity: Number,
    gas_viscosity: Number,
    liquid_surface_tension: Number,
    pressure: Number,
    is_injector: Boolean,
) -> PressureDrop:
    """
    Computes the pressure drop across one tubing segment.

    In the bubble-flow regime the pressure drop follows Griffith's correlation, and outside it
    the original Hagedorn and Brown one. Where the model has a flow pattern transition band, a
    segment near the boundary takes a smooth blend of the two instead of switching abruptly.

    :param model: Wellbore configuration.
    :param length: Length of the segment.
    :param inclination_from_vertical: Angle of the segment from vertical, in radians.
    :param superficial_liquid_velocity: Superficial liquid velocity.
    :param superficial_gas_velocity: Superficial gas velocity.
    :param liquid_density: Liquid density.
    :param gas_density: Gas density.
    :param liquid_viscosity: Liquid viscosity.
    :param gas_viscosity: Gas viscosity.
    :param liquid_surface_tension: Gas-liquid surface tension.
    :param pressure: Pressure in the segment.
    :param is_injector: Whether the well injects.
    :returns: Pressure drop for this segment, `NaN` if the holdup-weighted viscosity overflows.
    """
    weight = compute_bubble_flow_weight(
        superficial_liquid_velocity=superficial_liquid_velocity,
        superficial_gas_velocity=superficial_gas_velocity,
        tubing_inner_diameter=model.tubing_inner_diameter,
        field_length_factor=model.field_length_factor,
        flow_pattern_transition_band=model.flow_pattern_transition_band,
    )
    if weight >= 1.0:
        return compute_regime_segment_drop(
            model=model,
            length=length,
            inclination_from_vertical=inclination_from_vertical,
            superficial_liquid_velocity=superficial_liquid_velocity,
            superficial_gas_velocity=superficial_gas_velocity,
            liquid_density=liquid_density,
            gas_density=gas_density,
            liquid_viscosity=liquid_viscosity,
            gas_viscosity=gas_viscosity,
            liquid_surface_tension=liquid_surface_tension,
            pressure=pressure,
            is_injector=is_injector,
            bubble_flow=True,
        )

    outside = compute_regime_segment_drop(
        model=model,
        length=length,
        inclination_from_vertical=inclination_from_vertical,
        superficial_liquid_velocity=superficial_liquid_velocity,
        superficial_gas_velocity=superficial_gas_velocity,
        liquid_density=liquid_density,
        gas_density=gas_density,
        liquid_viscosity=liquid_viscosity,
        gas_viscosity=gas_viscosity,
        liquid_surface_tension=liquid_surface_tension,
        pressure=pressure,
        is_injector=is_injector,
        bubble_flow=False,
    )
    if weight <= 0.0:
        return outside

    bubble = compute_regime_segment_drop(
        model=model,
        length=length,
        inclination_from_vertical=inclination_from_vertical,
        superficial_liquid_velocity=superficial_liquid_velocity,
        superficial_gas_velocity=superficial_gas_velocity,
        liquid_density=liquid_density,
        gas_density=gas_density,
        liquid_viscosity=liquid_viscosity,
        gas_viscosity=gas_viscosity,
        liquid_surface_tension=liquid_surface_tension,
        pressure=pressure,
        is_injector=is_injector,
        bubble_flow=True,
    )
    return PressureDrop(
        hydrostatic=weight * bubble.hydrostatic + (1.0 - weight) * outside.hydrostatic,
        friction=weight * bubble.friction + (1.0 - weight) * outside.friction,
        acceleration=weight * bubble.acceleration + (1.0 - weight) * outside.acceleration,
    )


@numba.njit(cache=True, error_model="numpy")
def add_acceleration_drop(
    model: HagedornBrownWellbore,
    drop: PressureDrop,
    length: Number,
    inclination_from_vertical: Number,
    superficial_liquid_velocity: Number,
    superficial_gas_velocity: Number,
    liquid_density: Number,
    gas_density: Number,
    local_pressure: Number,
) -> PressureDrop:
    """
    Adds the acceleration drop of a producer to a segment drop, as `1 - Ek` at `local_pressure`.

    The in-situ density is recovered from the hydrostatic drop, or taken as the velocity-weighted
    one for a near-horizontal segment. Not for the table march, which subtracts the exact
    difference of the end kinetic energies instead.

    :param model: Wellbore configuration.
    :param drop: The segment's drop, without acceleration.
    :param length: Length of the segment.
    :param inclination_from_vertical: Angle of the segment from vertical, in radians.
    :param superficial_liquid_velocity: Superficial liquid velocity.
    :param superficial_gas_velocity: Superficial gas velocity.
    :param liquid_density: Liquid density.
    :param gas_density: Gas density.
    :param local_pressure: Pressure the velocities refer to.
    :returns: The same drop with its acceleration set.
    """
    vertical_extent = length * abs(math.cos(inclination_from_vertical))
    mixture_velocity = superficial_liquid_velocity + superficial_gas_velocity
    if vertical_extent > 0.1 * length:
        in_situ_density = drop.hydrostatic / (
            model.gravitational_acceleration * vertical_extent * model.hydrostatic_scale
        )
    else:
        in_situ_density = (
            liquid_density * superficial_liquid_velocity + gas_density * superficial_gas_velocity
        ) / mixture_velocity
    return PressureDrop(
        hydrostatic=drop.hydrostatic,
        friction=drop.friction,
        acceleration=compute_acceleration_drop(
            friction_and_hydrostatic_drop=drop.hydrostatic + drop.friction,
            density=in_situ_density,
            mixture_velocity=mixture_velocity,
            superficial_gas_velocity=superficial_gas_velocity,
            hydrostatic_scale=model.hydrostatic_scale,
            local_pressure=local_pressure,
        ),
    )


@numba.njit(cache=True, error_model="numpy")
def walk_perforation_pressures(
    model: HagedornBrownWellbore,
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

    :param model: This well's `HagedornBrownWellbore`.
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
                liquid_surface_tension=connection_fluids.gas_liquid_surface_tensions[idx],  # type: ignore[arg-type]
                pressure=connection_fluids.pressures[idx],  # type: ignore[arg-type]
                is_injector=is_injector,
            )
            if not is_injector:
                drop = add_acceleration_drop(
                    model=model,
                    drop=drop,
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
                    local_pressure=connection_fluids.pressures[idx],  # type: ignore[arg-type]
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
    model: HagedornBrownWellbore,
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

    :param model: This well's `HagedornBrownWellbore`.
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
    model: HagedornBrownWellbore,
    reference_depth: Number,
    reference_pressure: Number,
    rates: PhaseValues,
    surface_sample: SurfaceSample,
    is_injector: Boolean,
) -> Number:
    """
    Computes tubing head pressure at surface.

    :param model: This well's `HagedornBrownWellbore`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_pressure: Pressure at `reference_depth`.
    :param rates: Rate of each phase, at reservoir conditions.
    :param surface_sample: Fluid properties at surface conditions.
        `densities`, `viscosities`, and `gas_liquid_surface_tension`
        are all required, as a two-phase correlation needs a real liquid/gas
        split, not just a single mixture value.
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
        liquid_surface_tension=gas_liquid_surface_tension,
        pressure=reference_pressure,
        is_injector=is_injector,
    )
    return (
        reference_pressure - (drop.hydrostatic + drop.acceleration) - friction_sign * drop.friction
    )


@numba.njit(cache=True, error_model="numpy")
def march_segment_from_table(
    model: HagedornBrownWellbore,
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

    The kinetic energy term of the original 1965 correlation is applied in every sub-segment,
    from the mixture velocity at each end of it and its in-situ mixture density.

    :param model: This well's `HagedornBrownWellbore`.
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
        start = compute_two_phase_flow(
            table=tubing_fluid_table,
            pressure=max(pressure, table_min_pressure),
            surface_oil_rate=oil_rate,
            surface_water_rate=water_rate,
            surface_gas_rate=gas_rate,
            tubing_inner_diameter=model.tubing_inner_diameter,
            rate_time_factor=model.rate_time_factor,
        )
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
            end = compute_two_phase_flow(
                table=tubing_fluid_table,
                pressure=max(end_pressure, table_min_pressure),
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
                liquid_surface_tension=flow.gas_liquid_surface_tension,
                pressure=local_pressure,
                is_injector=is_injector,
            )
            vertical_extent = sub_length * abs(math.cos(inclination_from_vertical))
            if vertical_extent > 0.1 * sub_length:
                in_situ_density = drop.hydrostatic / (
                    model.gravitational_acceleration * vertical_extent * model.hydrostatic_scale
                )
            else:
                in_situ_density = (
                    flow.liquid_density * flow.superficial_liquid_velocity
                    + flow.gas_density * flow.superficial_gas_velocity
                ) / (flow.superficial_liquid_velocity + flow.superficial_gas_velocity)

            start_velocity = start.superficial_liquid_velocity + start.superficial_gas_velocity
            end_velocity = end.superficial_liquid_velocity + end.superficial_gas_velocity
            kinetic_drop = (
                in_situ_density
                * 0.5
                * (end_velocity * end_velocity - start_velocity * start_velocity)
                * model.hydrostatic_scale
            )
            next_end_pressure = (
                pressure
                + combine_segment_drop(
                    drop=drop,
                    geometric_sign=geometric_sign,
                    friction_direction=friction_sign * flow_direction * walk_sign,
                )
                - kinetic_drop
            )
            end_pressure = next_end_pressure
        previous_change = end_pressure - pressure
        pressure = end_pressure
    return pressure


@numba.njit(cache=True, error_model="numpy")
def compute_tubing_head_pressure_from_table(
    model: HagedornBrownWellbore,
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

    :param model: This well's `HagedornBrownWellbore`.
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
    model: HagedornBrownWellbore,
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

    :param model: This well's `HagedornBrownWellbore`.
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
                    oil=connection_fluids.oil_saturations[idx],  # type: ignore
                    water=connection_fluids.water_saturations[idx],  # type: ignore
                    gas=connection_fluids.gas_saturations[idx],  # type: ignore
                ),
                densities=PhaseValues(
                    oil=connection_fluids.oil_densities[idx],  # type: ignore
                    water=connection_fluids.water_densities[idx],  # type: ignore
                    gas=connection_fluids.gas_densities[idx],  # type: ignore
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
