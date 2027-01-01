"""Base relative permeability tables for multi-phase flow simulations."""

import typing
import warnings

import attrs
import numpy as np
import numpy.typing as npt
from numba import types as nb_types
from numba.extending import overload
from typing_extensions import Self

from bores.blackoil.interpolation import CubicCurve
from bores.blackoil.satfunc.curves import (
    DEFAULT_CURVE_INTERPOLATION,
    CurveInterpolation,
    build_curve_interpolant,
    validate_curve_interpolation,
)
from bores.blackoil.satfunc.relperm.mixing_rules import (
    MixingRule,
    get_mixing_rule,
    get_mixing_rule_partial_derivatives,
)
from bores.blackoil.satfunc.relperm.scaled import (
    gas_oil_table_points,
    query_scaled_gas_oil_system,
    query_scaled_gas_water_system,
    query_scaled_oil_water_system,
)
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers
from bores.blackoil.satfunc.utils import (
    reject_unknown_keywords,
    validate_strictly_increasing,
)
from bores.constants import c
from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.precision import COMPUTE_DTYPE
from bores.types import (
    Boolean,
    FluidPhase,
    Integer,
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    RelativePermeabilities,
    RelativePermeabilityDerivatives,
    Spacing,
)
from bores.utils import is_scalar_like
from bores.validation import ValidationReport, validator

__all__ = ["RelPermEndpoints", "ThreePhaseRelPermTable", "TwoPhaseRelPermTable"]

SATURATION_MATCH_TOLERANCE = 1e-6
"""How close two saturations of two tables are to be the same point when the tables are joined."""

RELPERM_ZERO_TOLERANCE = 1e-12
"""Largest relative permeability that counts as zero when finding a table's critical saturations."""


def show_invalid_saturation(val: NumberOrArray[NDimension], *, max_display: int = 20) -> str:
    if is_scalar_like(val) and (val < 0 or val > 1):
        return str(val)

    invalid = val[(val < 0) | (val > 1)]  # type: ignore
    length = len(invalid)
    if length == 0:
        return "OK"
    if length == 1:
        return str(invalid[0])
    return (
        f"{invalid}" if length <= max_display else f"{invalid[:max_display]} ... (count={length})"
    )


AUTOMATIC_MINIMUM_RELPERM = 1e-8
"""The minimum relative permeability `"auto"` stands for."""

#: Sentinel type for the `minimum_*_relperm` attributes on relperm tables and
#: analytical models. `"auto"` derives the min_value a fixed small value;
#: `None` disables the min/floor value entirely; a `Number` sets an explicit min_value.
MinimumRelPerm = typing.Literal["auto"] | None | Number


def resolve_min_relperm(min_value: MinimumRelPerm) -> Number | None:
    """
    Resolves a `MinimumRelPerm` sentinel to a concrete Number or `None`.

    `"auto"` - `AUTOMATIC_MINIMUM_RELPERM` (1e-8), consistent with the
    approach used by CMG IMEX/GEM for minimum mobility min_values: tight enough
    that it does not distort the physics, but sufficient to prevent
    near-singular transmissibility rows in the Jacobian.

    `None` - `None` (no min_value; kr can reach zero exactly).

    `Number` - that value, used as-is after a sign / sanity check.

    :param min_value: Sentinel value from a relperm table or analytical model.
    :return: Resolved Number min_value or `None`.
    """
    if min_value is None:
        return None

    if min_value == "auto":
        return AUTOMATIC_MINIMUM_RELPERM

    if not isinstance(min_value, (int, Number, np.floating, np.integer)):
        raise ValidationError(
            f"`min_*_relperm` must be 'auto', None, or a Number. Got {min_value!r}."
        )

    if min_value < 0.0:
        raise ValidationError(f"`min_*_relperm` min_value must be non-negative. Got {min_value}.")
    return min_value


def validate_saturation_range(
    sw: NumberArray[NDimension], so: NumberArray[NDimension], sg: NumberArray[NDimension]
) -> None:
    """
    Raises if a saturation is outside `[0, 1]`, the same check for values and for derivatives.

    :param sw: Water saturation.
    :param so: Oil saturation.
    :param sg: Gas saturation.
    :raises ValidationError: If any saturation is below 0 or above 1.
    """
    if np.any((sw < 0) | (sw > 1) | (so < 0) | (so > 1) | (sg < 0) | (sg > 1)):
        raise ValidationError(
            f"Saturations must be between 0 and 1. "
            f"Sw: {show_invalid_saturation(sw)}, "
            f"So: {show_invalid_saturation(so)}, "
            f"Sg: {show_invalid_saturation(sg)}"
        )


def _match_float_dtype(result: typing.Any, reference: typing.Any) -> typing.Any:
    """
    Casts `result` to the dtype of `reference` when that is a floating dtype.

    A no-op for Python scalars and for integer `reference` arrays, whose floored result must
    stay floating point.
    """
    dtype = getattr(reference, "dtype", None)
    if dtype is None or not np.issubdtype(dtype, np.floating):
        return result
    return result.astype(dtype, copy=False)


def _is_float_array(numba_type: typing.Any) -> bool:
    """Checks whether a numba type is an array with a floating point dtype."""
    return isinstance(numba_type, nb_types.Array) and isinstance(numba_type.dtype, nb_types.Float)


def clamp_relperm(
    kr: NumberOrArray[NDimension],
    min_value: Number | None,
) -> NumberOrArray[NDimension]:
    """
    Clamps `kr` to `[min_value, ∞)` in-place-compatible fashion.

    Smoothly transitions from the raw `kr` values to the min_value value, avoiding
    non-differentiability and ensuring well-behaved derivatives for solvers.

    When `min_value` is `None` the input is returned unchanged.

    Works on scalars and arrays, both from Python and from `numba.njit` code (see the
    `overload` registered below, which provides the compiled implementations).

    :param kr: Relative permeability value(s).
    :param min_value: Resolved min_value/minimum value or `None`.
    :return: Floored relative permeability value(s).
    """
    if min_value is None:
        return kr
    return _match_float_dtype(np.sqrt(kr**2 + min_value**2), kr)


@overload(clamp_relperm, inline="always")
def _overload_clamp_relperm(kr, min_value):
    """Provides the compiled `clamp_relperm` for scalar and array `kr`, with `min_value` a number or `None`."""
    if isinstance(min_value, nb_types.NoneType):
        return lambda kr, min_value: kr

    if _is_float_array(kr):

        def impl(kr, min_value):
            return np.sqrt(kr**2 + min_value**2).astype(kr.dtype)

    else:
        # Scalars, and integer arrays (the floored result must stay floating point)
        def impl(kr, min_value):
            return np.sqrt(kr**2 + min_value**2)

    return impl


def clamp_relperm_derivative(
    dkr: NumberOrArray[NDimension],
    kr_raw: NumberOrArray[NDimension],
    min_value: Number | None,
) -> NumberOrArray[NDimension]:
    """
    Returns smoothly clamp the derivative of `kr` to zero in the min_value region.
    When `kr` is above the min_value, the derivative is unchanged. As `kr` approaches
    and falls below the min_value, the derivative transitions smoothly to zero, ensuring
    that the Jacobian remains well-conditioned and solvers remain stable.

    When `min_value` is `None` the derivative is returned unchanged.

    `clamp_relperm` returns `sqrt(kr**2 + min_value**2)`, so by the chain rule its
    derivative w.r.t. any variable is::

        dkr * kr / sqrt(kr**2 + min_value**2)

    This tends to `dkr` where `kr >> min_value` and to zero where `kr` is at or below
    the floor, matching the floored kr value exactly.

    :param dkr: Derivative of the raw (pre-min_value) kr w.row.t. some variable.
    :param kr_raw: Raw (pre-min_value) kr value(s), used to identify min_value cells.
    :param min_value: Resolved min_value/minimum value or `None`.
    :return: Derivative of the floored kr.
    """
    if min_value is None:
        return dkr
    floored_derivative = dkr * kr_raw / np.sqrt(kr_raw**2 + min_value**2)  # type: ignore[operator]
    return _match_float_dtype(floored_derivative, dkr)


@overload(clamp_relperm_derivative, inline="always")
def _overload_clamp_relperm_derivative(dkr, kr_raw, min_value):
    """Provides the compiled `clamp_relperm_derivative` for scalar and array inputs."""
    if isinstance(min_value, nb_types.NoneType):
        return lambda dkr, kr_raw, min_value: dkr

    if _is_float_array(dkr):

        def impl(dkr, kr_raw, min_value):
            return (dkr * kr_raw / np.sqrt(kr_raw**2 + min_value**2)).astype(dkr.dtype)

    else:

        def impl(dkr, kr_raw, min_value):
            return dkr * kr_raw / np.sqrt(kr_raw**2 + min_value**2)

    return impl


@attrs.frozen
class RelPermEndpoints:
    """
    Relative permeability endpoint values for all three phases.

    All values are dimensionless and in [0, 1] for normalized tables.
    """

    oil: Number
    """
    Oil relative permeability at connate water saturation with no gas (krocw).
    Reference value for three-phase mixing rule normalization.
    """

    water: Number
    """
    Water relative permeability endpoint (krw at residual oil saturation, Sor).
    Used as the injector mobility min_value reference for water injectors.
    """

    gas: Number
    """
    Gas relative permeability endpoint (krg at connate water + residual oil).
    Used as the injector mobility min_value reference for gas injectors.
    """


@attrs.frozen
class SaturationEndpoints:
    """
    Saturation endpoint values (connate/residual/critical) for all three
    phases - the saturations *at which* mobility starts/stops, as opposed
    to `RelPermEndpoints`, which is the relative permeability *value* at
    those points.

    All values are dimensionless fractions in [0, 1].
    """

    connate_water: Number
    """Connate/critical water saturation (swco) below which water is immobile."""

    residual_oil_water: Number
    """Residual oil saturation after water flood (sorw); oil is immobile below this."""

    residual_oil_gas: Number
    """Residual oil saturation after gas flood (sorg); oil is immobile below this."""

    residual_gas: Number
    """Residual/critical gas saturation (sgr) below which gas is immobile."""

    critical_water: Number
    """Critical water saturation (swcr): the largest water saturation at which water is immobile."""

    maximum_water: Number
    """Largest water saturation the curves are defined for (swu)."""

    connate_gas: Number
    """Smallest gas saturation the curves are defined for (sgl)."""

    maximum_gas: Number
    """Largest gas saturation the curves are defined for (sgu)."""


class RelativePermeabilityTable:
    """
    Base class for a relative permeability model/table that
    computes relative permeabilities based on fluid saturations.
    """

    def get_oil_water_wetting_phase(self) -> FluidPhase:
        raise NotImplementedError

    def get_gas_oil_wetting_phase(self) -> FluidPhase:
        raise NotImplementedError

    def get_oil_relperm_endpoint(self) -> Number:
        """Returns oil relative permeability at connate water saturation (krocw). Defaults to 1.0."""
        return 1.0

    def get_water_relperm_endpoint(self) -> Number:
        """
        Returns water relative permeability endpoint (krw at residual oil saturation).

        Returns the maximum krw value from the two-phase oil-water table.
        Defaults to 1.0 for unit-normalized tables and analytical models.
        """
        return 1.0

    def get_gas_relperm_endpoint(self) -> Number:
        """
        Returns gas relative permeability endpoint (krg at connate water + residual oil).

        Returns the maximum krg value from the two-phase gas-oil table.
        Defaults to 1.0 for unit-normalized tables and analytical models.
        """
        return 1.0

    def get_relperm_endpoints(self) -> RelPermEndpoints:
        """
        Computes all three phase relative permeability endpoints in a single call.

        Returns a `RelPermEndpoints` container holding kro, krw, and krg endpoint
        values. For unit-normalized tables all three are 1.0. For unnormalized
        tabular data the values are read from the stored kr arrays.

        :return: `RelPermEndpoints` with oil, water, and gas endpoint values.
        """
        return RelPermEndpoints(
            oil=self.get_oil_relperm_endpoint(),
            water=self.get_water_relperm_endpoint(),
            gas=self.get_gas_relperm_endpoint(),
        )

    def get_connate_water_saturation(self) -> Number:
        """
        Returns the connate/critical water saturation (swco) below which water is
        immobile.

        Defaults to `0.0` for models/tables that don't carry this
        information (e.g. a unit-normalized table with no known floor).
        """
        return 0.0

    def get_residual_oil_saturation_water(self) -> Number:
        """
        Returns the residual oil saturation after water flood (sorw); oil is immobile
        below this in the oil-water system.

        Defaults to `0.0`.
        """
        return 0.0

    def get_residual_oil_saturation_gas(self) -> Number:
        """
        Returns the residual oil saturation after gas flood (sorg); oil is immobile
        below this in the gas-oil system.

        Defaults to `0.0`.
        """
        return 0.0

    def get_residual_gas_saturation(self) -> Number:
        """
        Returns the residual/critical gas saturation (sgr) below which gas is immobile.

        Defaults to `0.0`.
        """
        return 0.0

    def get_critical_water_saturation(self) -> Number:
        """
        Returns the critical water saturation (swcr), the largest water saturation at which
        water is immobile. Defaults to the connate water saturation.
        """
        return self.get_connate_water_saturation()

    def get_maximum_water_saturation(self) -> Number:
        """Returns the largest water saturation the curves are defined for. Defaults to `1.0`."""
        return 1.0

    def get_connate_gas_saturation(self) -> Number:
        """Returns the smallest gas saturation the curves are defined for. Defaults to `0.0`."""
        return 0.0

    def get_maximum_gas_saturation(self) -> Number:
        """
        Returns the largest gas saturation the curves are defined for. Defaults to what connate
        water leaves.
        """
        return max(0.0, 1.0 - self.get_connate_water_saturation())

    def get_saturation_endpoints(self) -> SaturationEndpoints:
        """
        Computes all the saturation endpoints in a single call.

        :return: `SaturationEndpoints` with the connate, critical and maximum saturations.
        """
        return SaturationEndpoints(
            connate_water=self.get_connate_water_saturation(),
            residual_oil_water=self.get_residual_oil_saturation_water(),
            residual_oil_gas=self.get_residual_oil_saturation_gas(),
            residual_gas=self.get_residual_gas_saturation(),
            critical_water=self.get_critical_water_saturation(),
            maximum_water=self.get_maximum_water_saturation(),
            connate_gas=self.get_connate_gas_saturation(),
            maximum_gas=self.get_maximum_gas_saturation(),
        )

    def evaluate(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        **kwargs: typing.Any,
    ) -> RelativePermeabilities:
        """
        Computes relative permeabilities for water, oil, and gas.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param kwargs: Other key word arguments for computing the relative peremabilities.
        :return: `RelativePermeabilities` dictionary with keys "water", "oil", "gas".
        """
        raise NotImplementedError

    def derivatives(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        **kwargs: typing.Any,
    ) -> RelativePermeabilityDerivatives:
        """
        Computes relative permeability derivatives for water, oil, and gas.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param kwargs: Other key word arguments for computing the derivatives.
        :return: `RelativePermeabilityDerivatives` dictionary.
        """
        raise NotImplementedError

    def evaluate_with_derivatives(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        **kwargs: typing.Any,
    ) -> tuple[RelativePermeabilities, RelativePermeabilityDerivatives]:
        """
        Computes the relative permeabilities and their derivatives together.

        Models that can share work between the two computations override this. The default
        evaluates the relative permeabilities and then the derivatives, so it gives the same
        results as calling `evaluate` and `derivatives` separately.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param kwargs: Other key word arguments, passed to both `evaluate` and `derivatives`.
        :return: Tuple of the `RelativePermeabilities` and `RelativePermeabilityDerivatives`
            dictionaries.
        """
        return (
            self.evaluate(
                water_saturation=water_saturation,
                oil_saturation=oil_saturation,
                gas_saturation=gas_saturation,
                **kwargs,
            ),
            self.derivatives(
                water_saturation=water_saturation,
                oil_saturation=oil_saturation,
                gas_saturation=gas_saturation,
                **kwargs,
            ),
        )

    def __call__(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        **kwargs: typing.Any,
    ) -> RelativePermeabilities:
        """
        Computes relative permeabilities for water, oil, and gas.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param kwargs: Other key word arguments for computing the relative peremabilities.
        :return: `RelativePermeabilities` dictionary.
        """
        return self.evaluate(
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            **kwargs,
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the table. A table that defines no checks of its own has nothing extra to check.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        return


def merge_table_axes(
    *,
    axis: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    other_axis: NumberArray[OneDimension],
    other_values: NumberArray[OneDimension],
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Puts the curves of two tables on one saturation axis that has the points of both, so neither
    curve loses a point it turns at, such as its critical saturation.

    :param axis: The saturations of the first table, ascending. The result spans what this spans.
    :param values: The curve of the first table.
    :param other_axis: The saturations of the second table in the terms of the first, ascending.
    :param other_values: The curve of the second table.
    :returns: The saturations and the two curves on them, each linear between its own points and
        level beyond them.
    """
    inside = (other_axis > axis[0]) & (other_axis < axis[-1])
    extra = other_axis[inside]
    # A point of one table that is a rounding error from a point of the other is the same point
    extra = extra[np.abs(extra[:, None] - axis[None, :]).min(axis=1) > SATURATION_MATCH_TOLERANCE]
    merged = np.union1d(axis, extra).astype(COMPUTE_DTYPE, copy=False)
    return (
        merged,
        np.interp(merged, axis, values).astype(COMPUTE_DTYPE, copy=False),
        np.interp(merged, other_axis, other_values).astype(COMPUTE_DTYPE, copy=False),
    )


@attrs.frozen(slots=True)
class TwoPhaseRelPermTable(RelativePermeabilityTable):
    """
    Two-phase relative permeability lookup table backed by a PCHIP interpolant.

    Interpolates relative permeabilities for two fluid phases based on a
    reference saturation value. The reference saturation can be either the
    wetting or non-wetting phase saturation, depending on how the table was
    constructed (e.g. from lab data indexed by Sg vs So).

    Supports both scalar and array inputs up to 3D.

    Examples:

    - Oil-Water system (water-wet): reference is Sw (wetting phase),
      `reference_phase="wetting"`
    - Gas-Oil system indexed by So: reference is So (wetting phase),
      `reference_phase="wetting"`
    - Gas-Oil system indexed by Sg: reference is Sg (non-wetting phase),
      `reference_phase="non_wetting"`

    **Grid scaling** (`number_of_base_points` / `number_of_endpoint_extra_points`):

    When `number_of_base_points > 0` and the raw knot count is smaller than
    `number_of_base_points`, the table expands the knot grid to `number_of_base_points`
    base points (plus `number_of_endpoint_extra_points` extra knots in each boundary
    decade) before fitting the PCHIP interpolant. This gives smoother curves
    and better derivative accuracy near residual saturations without requiring
    the caller to pre-supply a dense grid. Pass `number_of_base_points=0` to
    disable scaling entirely and use the raw knots directly.

    **Minimum relperm min_values** (`minimum_wetting_relperm` / `minimum_non_wetting_relperm`):

    When non-`None`, a min_value is applied to the interpolated kr value and
    the derivative is zeroed out wherever the raw (pre-min_value) kr is at or
    below the min_value. This gives a derivative that is exactly consistent with
    the min_value kr, preventing Jacobian-residual mismatches that cause MBE.

    `"auto"` is a fixed small min_value:
    `AUTOMATIC_MINIMUM_RELPERM` (1e-8). `None` disables the min_value (kr can
    reach zero exactly).

    **dtype**:

    All stored arrays and all returned scalars / arrays use `dtype`. Query
    methods always cast their output to `dtype` before returning. Defaults to
    `COMPUTE_DTYPE` when not specified.
    """

    wetting_phase: FluidPhase | str = attrs.field(converter=FluidPhase)
    """The wetting fluid phase, e.g. WATER (oil-water) or OIL (gas-oil)."""

    non_wetting_phase: FluidPhase | str = attrs.field(converter=FluidPhase)
    """The non-wetting fluid phase, e.g. OIL (oil-water) or GAS (gas-oil)."""

    reference_saturation: NumberArray[OneDimension]
    """
    Saturation values used as the x-axis for interpolation, monotonically
    increasing. May represent either the wetting or non-wetting phase
    saturation depending on `reference_phase`.
    """

    wetting_phase_relative_permeability: NumberArray[OneDimension]
    """Relative permeability values for the wetting phase at each reference saturation."""

    non_wetting_phase_relative_permeability: NumberArray[OneDimension]
    """Relative permeability values for the non-wetting phase at each reference saturation."""

    reference_phase: typing.Literal["wetting", "non_wetting"] = attrs.field(default="wetting")
    """
    Which phase the `reference_saturation` axis represents.

    - `"wetting"` - `reference_saturation` holds wetting phase saturation
      values. krw increases and krnw decreases as `reference_saturation`
      increases.
    - `"non_wetting"` - `reference_saturation` holds non-wetting phase
      saturation values. krnw increases and krw decreases as
      `reference_saturation` increases.

    This does not change the interpolation mechanics. It only records which
    physical saturation the caller must supply when querying the table, so
    that `ThreePhaseRelPermTable` (and any other consumer) can dispatch the
    correct saturation grid without hard-coding assumptions.
    """

    minimum_wetting_relperm: MinimumRelPerm = None
    """
    Minimum min_value for the wetting-phase relative permeability.

    `"auto"` - `AUTOMATIC_MINIMUM_RELPERM` (1e-8).
    `None` - no min_value; kr can reach zero exactly.
    `Number` - explicit user-supplied min_value value.

    The min_value is applied to the interpolated kr value, and the derivative is
    zeroed out in the min_value region so that the Jacobian is consistent with
    the kr value (no MBE from mismatched kr/derivative pairs).
    """

    minimum_non_wetting_relperm: MinimumRelPerm = None
    """
    Minimum min_value for the non-wetting-phase relative permeability.

    Same semantics as `minimum_wetting_relperm`.
    """

    number_of_base_points: int = attrs.field(default=200)
    """
    Target number of base knot points used when expanding the raw saturation
    grid before fitting the PCHIP interpolant.

    When the number of raw knots is already >= `number_of_base_points`, no
    expansion is performed and the raw knots are used as-is.
    Pass `0` to disable grid scaling entirely.
    """

    number_of_endpoint_extra_points: int = attrs.field(default=30)
    """
    Number of extra knots injected into the first and last 10 % of the
    saturation range during grid expansion (see `number_of_base_points`).

    These additional knots improve derivative accuracy near residual
    saturations where kr curves vary most rapidly.
    Pass `0` to disable endpoint enrichment.
    """

    spacing: Spacing = attrs.field(default="cosine")
    """
    Grid spacing mode used when building the expanded knot grid.

    Typical values are `"cosine"` (default, clusters points near endpoints) and
    `"linear"` (uniform).
    """

    curve_interpolation: CurveInterpolation = attrs.field(default=DEFAULT_CURVE_INTERPOLATION)
    """
    How the curves are interpolated between the table's points: `"linear"` follows the table's
    straight segments and `"smooth"` fits a monotone cubic through them. The grid expansion
    options (`number_of_base_points`, `number_of_endpoint_extra_points` and `spacing`) apply to
    a smooth curve only.
    """

    dtype: npt.DTypeLike = attrs.field(init=False, default=COMPUTE_DTYPE)
    """The dtype of all arrays, which is the compute precision."""

    _remembered: dict[typing.Hashable, typing.Any] = attrs.field(
        init=False, repr=False, eq=False, factory=dict
    )
    """What scaling derives from the table alone, kept so it is derived once. See `remember`."""

    _wetting_interp: CubicCurve = attrs.field(init=False, repr=False)
    _wetting_d_interp: CubicCurve = attrs.field(init=False, repr=False)
    _non_wetting_interp: CubicCurve = attrs.field(init=False, repr=False)
    _non_wetting_d_interp: CubicCurve = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.reference_phase not in ("wetting", "non_wetting"):
            raise ValidationError(
                f"`reference_phase` must be 'wetting' or 'non_wetting', "
                f"got {self.reference_phase!r}"
            )
        if len(self.reference_saturation) != len(self.wetting_phase_relative_permeability):
            raise ValidationError(
                f"`reference_saturation` and wetting phase kr arrays must have same "
                f"length. Got {len(self.reference_saturation)} vs "
                f"{len(self.wetting_phase_relative_permeability)}"
            )
        if len(self.reference_saturation) != len(self.non_wetting_phase_relative_permeability):
            raise ValidationError(
                f"`reference_saturation` and non-wetting phase kr arrays must have "
                f"same length. Got {len(self.reference_saturation)} vs "
                f"{len(self.non_wetting_phase_relative_permeability)}"
            )
        if len(self.reference_saturation) < 2:
            raise ValidationError("At least 2 points required for interpolation")

        validate_strictly_increasing(values=self.reference_saturation, name="reference_saturation")

        dtype = COMPUTE_DTYPE
        object.__setattr__(
            self,
            "reference_saturation",
            np.asarray(self.reference_saturation, dtype=dtype),
        )
        object.__setattr__(
            self,
            "wetting_phase_relative_permeability",
            np.asarray(self.wetting_phase_relative_permeability, dtype=dtype),
        )
        object.__setattr__(
            self,
            "non_wetting_phase_relative_permeability",
            np.asarray(self.non_wetting_phase_relative_permeability, dtype=dtype),
        )

        validate_curve_interpolation(self.curve_interpolation)

        # Validate `min_value` sentinels eagerly so errors surface at construction time
        resolve_min_relperm(self.minimum_wetting_relperm)
        resolve_min_relperm(self.minimum_non_wetting_relperm)

        # Build interpolants
        wetting_interp, wetting_d_interp = build_curve_interpolant(
            reference_saturation=self.reference_saturation,
            values=self.wetting_phase_relative_permeability,
            curve_interpolation=self.curve_interpolation,
            number_of_base_points=self.number_of_base_points,
            number_of_endpoint_extra_points=self.number_of_endpoint_extra_points,
            spacing=self.spacing,
        )
        non_wetting_interp, non_wetting_d_interp = build_curve_interpolant(
            reference_saturation=self.reference_saturation,
            values=self.non_wetting_phase_relative_permeability,
            curve_interpolation=self.curve_interpolation,
            number_of_base_points=self.number_of_base_points,
            number_of_endpoint_extra_points=self.number_of_endpoint_extra_points,
            spacing=self.spacing,
        )
        object.__setattr__(self, "_wetting_interp", wetting_interp)
        object.__setattr__(self, "_wetting_d_interp", wetting_d_interp)
        object.__setattr__(self, "_non_wetting_interp", non_wetting_interp)
        object.__setattr__(self, "_non_wetting_d_interp", non_wetting_d_interp)

    def get_oil_water_wetting_phase(self) -> FluidPhase:
        return typing.cast(FluidPhase, self.wetting_phase)

    def get_gas_oil_wetting_phase(self) -> FluidPhase:
        return typing.cast(FluidPhase, self.wetting_phase)

    def resolve_reference_saturation(
        self,
        wetting_saturation: NumberOrArray[NDimension],
        non_wetting_saturation: NumberOrArray[NDimension],
    ) -> NumberOrArray[NDimension]:
        """
        Returns whichever saturation array corresponds to the reference axis.

        :param wetting_saturation: Current wetting phase saturation (scalar or array).
        :param non_wetting_saturation: Current non-wetting phase saturation (scalar or array).
        :return: The saturation to use as the interpolation x-value.
        """
        if self.reference_phase == "non_wetting":
            return non_wetting_saturation
        return wetting_saturation

    def _query(
        self,
        interpolant: CubicCurve,
        reference: NumberOrArray[NDimension],
    ) -> NumberOrArray[NDimension]:
        """
        Evaluates a bounded curve at `reference`, which holds its end values outside the
        knots. Result is cast to `self.dtype`.

        :param interpolant: The curve of the property.
        :param reference: Query saturation value(s) - scalar or array.
        :return: Interpolated value(s) cast to `self.dtype`, with the same shape as `reference`.
        """
        dtype = self.dtype
        is_scalar = np.isscalar(reference)
        sat = np.atleast_1d(reference)
        result = interpolant(sat).astype(dtype, copy=False)
        if is_scalar:
            return typing.cast(Number, dtype.type(result.item()))  # type: ignore
        return typing.cast("NumberArray[NDimension]", result)

    def _d_query(
        self,
        d_interpolant: CubicCurve,
        reference: NumberOrArray[NDimension],
    ) -> NumberOrArray[NDimension]:
        """
        Evaluates a bounded slope curve at `reference`, which is zero outside the knots.
        Result is cast to `self.dtype`.

        :param d_interpolant: The curve of the property's slope.
        :param reference: Query saturation value(s) - scalar or array.
        :return: Derivative value(s) cast to `self.dtype`, with the same shape as `reference`.
        """
        dtype = self.dtype
        is_scalar = np.isscalar(reference)
        sat = np.atleast_1d(reference)
        result = d_interpolant(sat).astype(dtype, copy=False)
        if is_scalar:
            return typing.cast(Number, dtype.type(result.item()))  # type: ignore
        return typing.cast("NumberArray[NDimension]", result)

    def get_wetting_phase_relative_permeability(
        self,
        wetting_saturation: NumberOrArray[NDimension],
        non_wetting_saturation: NumberOrArray[NDimension] | None = None,
    ) -> NumberOrArray[NDimension]:
        """
        Gets wetting phase relative permeability.

        When `reference_phase="wetting"`, only `wetting_saturation` is
        needed. When `reference_phase="non_wetting"`, `non_wetting_saturation` must be supplied.

        The `minimum_wetting_relperm` min_value (if set) is applied to the result.
        The returned value is always cast to `self.dtype`.

        :param wetting_saturation: Wetting phase saturation (scalar or array).
        :param non_wetting_saturation: Non-wetting phase saturation (scalar or array).
            Required when `reference_phase="non_wetting"`.
        :return: Relative permeability value(s) in `self.dtype`.
        """
        ref = self.resolve_reference_saturation(
            wetting_saturation,
            non_wetting_saturation if non_wetting_saturation is not None else wetting_saturation,
        )
        kr = self._query(self._wetting_interp, ref)
        min_value = resolve_min_relperm(self.minimum_wetting_relperm)
        return clamp_relperm(kr, min_value)

    def get_non_wetting_phase_relative_permeability(
        self,
        wetting_saturation: NumberOrArray[NDimension],
        non_wetting_saturation: NumberOrArray[NDimension] | None = None,
    ) -> NumberOrArray[NDimension]:
        """
        Gets non-wetting phase relative permeability.

        When `reference_phase="wetting"`, only `wetting_saturation` is
        needed. When `reference_phase="non_wetting"`, `non_wetting_saturation` must be supplied.

        The `minimum_non_wetting_relperm` min_value (if set) is applied to the result.
        The returned value is always cast to `self.dtype`.

        :param wetting_saturation: Wetting phase saturation (scalar or array).
        :param non_wetting_saturation: Non-wetting phase saturation (scalar or array).
            Required when `reference_phase="non_wetting"`.
        :return: Relative permeability value(s) in `self.dtype`.
        """
        ref = self.resolve_reference_saturation(
            wetting_saturation,
            non_wetting_saturation if non_wetting_saturation is not None else wetting_saturation,
        )
        kr = self._query(self._non_wetting_interp, ref)
        min_value = resolve_min_relperm(self.minimum_non_wetting_relperm)
        return clamp_relperm(kr, min_value)

    def remember(
        self, key: typing.Hashable, compute: typing.Callable[[], typing.Any]
    ) -> typing.Any:
        """
        Returns what `compute` gives for `key`, computing it the first time only. The table never
        changes, so what is derived from it does not either.

        :param key: What the result depends on besides the table.
        :param compute: Derives the result.
        :returns: The result.
        """
        if key not in self._remembered:
            self._remembered[key] = compute()
        return self._remembered[key]

    def get_phase_curve(self, phase: FluidPhase) -> tuple[CubicCurve, Number]:
        """
        Returns the curve of a phase's relative permeability over the table's axis, and its floor.

        :param phase: The phase, wetting or non-wetting.
        :returns: The bounded curve, whose `x`, `values` and `slopes` a kernel can read, and the
            floor `clamp_relperm` applies to it, `NaN` for none.
        """
        if self.wetting_phase == phase:
            curve, floor = self._wetting_interp, resolve_min_relperm(self.minimum_wetting_relperm)
        else:
            curve, floor = (
                self._non_wetting_interp,
                resolve_min_relperm(self.minimum_non_wetting_relperm),
            )
        return curve, np.nan if floor is None else floor

    def get_two_phase_relative_permeabilities(
        self,
        wetting_saturation: NumberOrArray[NDimension],
        non_wetting_saturation: NumberOrArray[NDimension] | None = None,
    ) -> tuple[NumberOrArray[NDimension], NumberOrArray[NDimension]]:
        """
        Gets both wetting and non-wetting phase relative permeabilities.

        :param wetting_saturation: Wetting phase saturation (scalar or array).
        :param non_wetting_saturation: Non-wetting phase saturation (scalar or array).
            Required when `reference_phase="non_wetting"`.
        :return: Tuple of `(wetting_kr, non_wetting_kr)` in `self.dtype`.
        """
        kr_wetting = self.get_wetting_phase_relative_permeability(
            wetting_saturation, non_wetting_saturation
        )
        kr_non_wetting = self.get_non_wetting_phase_relative_permeability(
            wetting_saturation, non_wetting_saturation
        )
        return kr_wetting, kr_non_wetting

    def get_wetting_phase_relative_permeability_derivative(
        self,
        wetting_saturation: NumberOrArray[NDimension],
        non_wetting_saturation: NumberOrArray[NDimension] | None = None,
    ) -> NumberOrArray[NDimension]:
        """
        Returns derivative of the wetting-phase relative permeability with respect to
        the reference saturation axis of this table, evaluated from the
        analytical PCHIP derivative.

        The derivative is zero (in `self.dtype`) outside the tabulated saturation
        range (constant extrapolation = zero slope).

        Where the `minimum_wetting_relperm` min_value is active (raw kr ≤ min_value),
        the derivative is zeroed out to be consistent with the min_value
        (constant) kr value, preventing Jacobian-residual mismatches.

        :param wetting_saturation: Wetting-phase saturation (scalar or array).
        :param non_wetting_saturation: Non-wetting-phase saturation (scalar or array).
            Required when `reference_phase="non_wetting"`.
        :return: Derivative value(s) in `self.dtype` with the same shape as the input.
        """
        ref = self.resolve_reference_saturation(
            wetting_saturation,
            non_wetting_saturation if non_wetting_saturation is not None else wetting_saturation,
        )
        dkr = self._d_query(self._wetting_d_interp, ref)
        min_value = resolve_min_relperm(self.minimum_wetting_relperm)
        if min_value is None:
            return dkr

        kr_raw = self._query(self._wetting_interp, ref)
        return clamp_relperm_derivative(dkr, kr_raw, min_value)

    def get_non_wetting_phase_relative_permeability_derivative(
        self,
        wetting_saturation: NumberOrArray[NDimension],
        non_wetting_saturation: NumberOrArray[NDimension] | None = None,
    ) -> NumberOrArray[NDimension]:
        """
        Returns derivative of the non-wetting-phase relative permeability with respect
        to the reference saturation axis of this table, evaluated from the
        analytical PCHIP derivative.

        The derivative is zero (in `self.dtype`) outside the tabulated saturation
        range (constant extrapolation = zero slope).

        Where the `minimum_non_wetting_relperm` min_value is active (raw kr ≤
        min_value), the derivative is zeroed out to be consistent with the min_value
        (constant) kr value, preventing Jacobian-residual mismatches.

        :param wetting_saturation: Wetting-phase saturation (scalar or array).
        :param non_wetting_saturation: Non-wetting-phase saturation (scalar or array).
            Required when `reference_phase="non_wetting"`.
        :return: Derivative value(s) in `self.dtype` with the same shape as the input.
        """
        ref = self.resolve_reference_saturation(
            wetting_saturation,
            non_wetting_saturation if non_wetting_saturation is not None else wetting_saturation,
        )
        dkr = self._d_query(self._non_wetting_d_interp, ref)
        min_value = resolve_min_relperm(self.minimum_non_wetting_relperm)
        if min_value is None:
            return dkr

        kr_raw = self._query(self._non_wetting_interp, ref)
        return clamp_relperm_derivative(dkr, kr_raw, min_value)

    def get_oil_relperm_endpoint(self) -> Number:
        if self.non_wetting_phase == FluidPhase.OIL:
            return np.max(self.non_wetting_phase_relative_permeability)
        elif self.wetting_phase == FluidPhase.OIL:
            return np.max(self.wetting_phase_relative_permeability)
        return 1.0

    def get_water_relperm_endpoint(self) -> Number:
        phases = {self.wetting_phase, self.non_wetting_phase}
        if FluidPhase.WATER not in phases:
            return 1.0
        if self.wetting_phase == FluidPhase.WATER:
            return np.max(self.wetting_phase_relative_permeability)
        return np.max(self.non_wetting_phase_relative_permeability)

    def get_gas_relperm_endpoint(self) -> Number:
        phases = {self.wetting_phase, self.non_wetting_phase}
        if FluidPhase.GAS not in phases:
            return 1.0
        if self.wetting_phase == FluidPhase.GAS:
            return np.max(self.wetting_phase_relative_permeability)
        return np.max(self.non_wetting_phase_relative_permeability)

    def get_reference_axis_phase(self) -> FluidPhase:
        """Returns which physical phase `reference_saturation` represents."""
        return typing.cast(
            FluidPhase,
            self.wetting_phase if self.reference_phase == "wetting" else self.non_wetting_phase,
        )

    def get_oil_relative_permeability(self) -> NumberArray[OneDimension]:
        """Returns the oil relative permeability column, or an empty array if there is no oil."""
        if self.wetting_phase == FluidPhase.OIL:
            return self.wetting_phase_relative_permeability
        if self.non_wetting_phase == FluidPhase.OIL:
            return self.non_wetting_phase_relative_permeability
        return typing.cast(
            "NumberArray[OneDimension]", self.wetting_phase_relative_permeability[:0]
        )

    def get_gas_relative_permeability(self) -> NumberArray[OneDimension]:
        """Returns the gas relative permeability column, or an empty array if there is no gas."""
        if self.wetting_phase == FluidPhase.GAS:
            return self.wetting_phase_relative_permeability
        if self.non_wetting_phase == FluidPhase.GAS:
            return self.non_wetting_phase_relative_permeability
        return typing.cast(
            "NumberArray[OneDimension]", self.wetting_phase_relative_permeability[:0]
        )

    def get_reference_saturation_where_relperm_stops(
        self, relative_permeability: NumberArray[OneDimension]
    ) -> Number | None:
        """
        Returns the reference-axis saturation at which a relative permeability that falls to zero
        along the axis first reaches it, or `None` if it never does.
        """
        zero = relative_permeability <= RELPERM_ZERO_TOLERANCE
        if not zero.any():
            return None
        return self.reference_saturation[int(np.argmax(zero))]

    def get_reference_saturation_where_relperm_starts(
        self, relative_permeability: NumberArray[OneDimension]
    ) -> Number | None:
        """
        Returns the reference-axis saturation of the last point at which a relative permeability
        that rises from zero along the axis is still zero, or `None` if it never is.
        """
        zero = relative_permeability <= RELPERM_ZERO_TOLERANCE
        if not zero.any():
            return None
        return self.reference_saturation[len(zero) - 1 - int(np.argmax(zero[::-1]))]

    def get_water_relative_permeability_column(self) -> NumberArray[OneDimension]:
        """Returns the water relative permeability column, or an empty array if there is no water."""
        if self.wetting_phase == FluidPhase.WATER:
            return self.wetting_phase_relative_permeability
        if self.non_wetting_phase == FluidPhase.WATER:
            return self.non_wetting_phase_relative_permeability
        return typing.cast(
            "NumberArray[OneDimension]", self.wetting_phase_relative_permeability[:0]
        )

    def get_critical_water_saturation(self) -> Number:
        """
        Returns the critical water saturation (swcr) of a table with water: the largest water
        saturation at which the water relative permeability is still zero. The connate water
        saturation if the water relative permeability is never zero, or if there is no water.
        """
        if FluidPhase.WATER not in {self.wetting_phase, self.non_wetting_phase}:
            return 0.0
        water = self.get_water_relative_permeability_column()
        if self.get_reference_axis_phase() == FluidPhase.WATER:
            start = self.get_reference_saturation_where_relperm_starts(water)
            return self.get_connate_water_saturation() if start is None else start
        stop = self.get_reference_saturation_where_relperm_stops(water)
        return self.get_connate_water_saturation() if stop is None else max(0.0, 1.0 - stop)

    def get_maximum_water_saturation(self) -> Number:
        """Returns the largest water saturation on the table's axis, `1.0` if it has no water."""
        if FluidPhase.WATER not in {self.wetting_phase, self.non_wetting_phase}:
            return 1.0
        if self.get_reference_axis_phase() == FluidPhase.WATER:
            return self.reference_saturation[-1]
        return 1.0 - self.reference_saturation[0]

    def get_connate_gas_saturation(self) -> Number:
        """
        Returns the smallest gas saturation on the table's axis, `0.0` if it has no gas. A table
        that is not indexed by gas has no water information of its own, so it takes connate
        water as zero, see `resolve_connate_gas_saturation`.
        """
        if FluidPhase.GAS not in {self.wetting_phase, self.non_wetting_phase}:
            return 0.0
        if self.get_reference_axis_phase() == FluidPhase.GAS:
            return self.reference_saturation[0]
        return max(0.0, 1.0 - self.reference_saturation[-1])

    def get_maximum_gas_saturation(self) -> Number:
        """
        Returns the largest gas saturation on the table's axis, `0.0` if it has no gas. A table
        that is not indexed by gas takes connate water as zero, see
        `resolve_maximum_gas_saturation`.
        """
        if FluidPhase.GAS not in {self.wetting_phase, self.non_wetting_phase}:
            return 0.0
        if self.get_reference_axis_phase() == FluidPhase.GAS:
            return self.reference_saturation[-1]
        return max(0.0, 1.0 - self.reference_saturation[0])

    def get_connate_water_saturation(self) -> Number:
        """
        Returns connate/critical water saturation (swco), read off this table's own
        saturation axis. `0.0` if this table doesn't have water as one of its two
        phases (a table with no water has no water-saturation information).

        - Water axis: the axis minimum, `swco = Sw_min`.
        - Oil axis (oil-water table): the oil saturation is largest at connate water,
          so `swco = 1 - So_max`.
        - Gas axis (gas-water table): the gas saturation is largest at connate water,
          so `swco = 1 - Sg_max`.
        """
        if FluidPhase.WATER not in {self.wetting_phase, self.non_wetting_phase}:
            return 0.0
        if self.get_reference_axis_phase() == FluidPhase.WATER:
            return self.reference_saturation[0]
        return 1.0 - self.reference_saturation[-1]

    def get_residual_oil_saturation_water(self) -> Number:
        """
        Returns residual oil saturation after water flood (sorw) of an oil-water table (`0.0`
        otherwise): the oil saturation at which the oil relative permeability reaches zero. A
        table that runs on to `Sw = 1` has no oil beyond `1 - sorw`, so the end of its axis says
        nothing about it. The end of the axis is used only if the oil relative permeability never
        reaches zero.
        """
        phases = {self.wetting_phase, self.non_wetting_phase}
        if phases != {FluidPhase.OIL, FluidPhase.WATER}:
            return 0.0
        oil = self.get_oil_relative_permeability()
        if self.get_reference_axis_phase() == FluidPhase.WATER:
            stop = self.get_reference_saturation_where_relperm_stops(oil)
            if stop is None:
                stop = self.reference_saturation[-1]
            return max(0.0, 1.0 - stop)
        start = self.get_reference_saturation_where_relperm_starts(oil)
        return self.reference_saturation[0] if start is None else start

    def get_residual_gas_saturation(self) -> Number:
        """
        Returns residual/critical gas saturation (sgr) of a table indexed by gas saturation: the
        largest gas saturation at which the gas relative permeability is still zero. That is
        where the gas starts to flow, which a table that starts at `Sg = 0` does not show at its
        first row. `0.0` if the table has no gas, or is not indexed by gas.
        """
        if self.get_reference_axis_phase() != FluidPhase.GAS:
            if {self.wetting_phase, self.non_wetting_phase} in (
                {FluidPhase.WATER, FluidPhase.GAS},
                {FluidPhase.OIL, FluidPhase.GAS},
            ):
                # A gas table indexed by the other phase (taken as `1 - Sg`, so with no connate
                # water): the gas flows up to where its curve stops
                stop = self.get_reference_saturation_where_relperm_stops(
                    self.get_gas_relative_permeability()
                )
                return 0.0 if stop is None else max(0.0, 1.0 - stop)
            return 0.0
        start = self.get_reference_saturation_where_relperm_starts(
            self.get_gas_relative_permeability()
        )
        return self.reference_saturation[0] if start is None else start

    def get_residual_oil_saturation_gas(self) -> Number:
        """
        Returns residual oil saturation after gas flood (sorg) of a gas-oil table (`0.0`
        otherwise): the oil saturation at which the oil relative permeability reaches zero.

        Standalone two-phase interpretation: this table alone has no connate-water information,
        so this implicitly assumes `swco = 0`. `ThreePhaseRelPermTable.get_residual_oil_saturation_gas`
        overrides this with the more accurate `1 - swco - Sg`, combining this table with its
        sibling oil-water table's own connate water.
        """
        phases = {self.wetting_phase, self.non_wetting_phase}
        if phases != {FluidPhase.OIL, FluidPhase.GAS}:
            return 0.0
        oil = self.get_oil_relative_permeability()
        if self.get_reference_axis_phase() == FluidPhase.GAS:
            stop = self.get_reference_saturation_where_relperm_stops(oil)
            if stop is None:
                stop = self.reference_saturation[-1]
            return max(0.0, 1.0 - stop)
        start = self.get_reference_saturation_where_relperm_starts(oil)
        return self.reference_saturation[0] if start is None else start

    def evaluate(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        endpoints: CellEndpoints | None = None,
        axis_buffers: TableAxisBuffers | None = None,
        **kwargs: typing.Any,
    ) -> RelativePermeabilities:
        """
        Computes relative permeabilities for all three phases from a two-phase table.

        With `endpoints` each cell's curves are scaled to its own end-points, see
        `bores.blackoil.satfunc.relperm.scaled`, and `axis_buffers` holds the buffers.

        The absent phase always returns zero (in `self.dtype`). The reference saturation
        dispatched to the underlying PCHIP interpolant is chosen by inspecting which
        phases this table covers and what `reference_phase` is declared:

        - **Oil-water table** (phases are OIL and WATER): krg = 0. Sw or So is
          forwarded to the interpolant according to `reference_phase`.
        - **Gas-oil table** (phases are GAS and OIL): krw = 0. So or Sg is
          forwarded according to `reference_phase`.

        Minimum relperm min_values declared on the table are applied automatically
        inside the underlying query methods and propagate transparently.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :return: `RelativePermeabilities` dict with keys `"water"`, `"oil"`, `"gas"`.
        """
        reject_unknown_keywords(kwargs, owner="TwoPhaseRelPermTable.evaluate")
        dtype = self.dtype
        is_scalar = (
            np.isscalar(water_saturation)
            and np.isscalar(oil_saturation)
            and np.isscalar(gas_saturation)
        )
        sw = np.atleast_1d(water_saturation)
        so = np.atleast_1d(oil_saturation)
        sg = np.atleast_1d(gas_saturation)
        sw, so, sg = np.broadcast_arrays(sw, so, sg)
        zeros = np.zeros(sw.shape, dtype=dtype)
        phases = {self.wetting_phase, self.non_wetting_phase}

        if endpoints is not None:
            return self.scaled_evaluate(
                water_saturation=sw,  # type: ignore[arg-type]
                gas_saturation=sg,  # type: ignore[arg-type]
                zeros=zeros,  # type: ignore[arg-type]
                is_scalar=is_scalar,
                endpoints=endpoints,
                axis_buffers=typing.cast(TableAxisBuffers, axis_buffers),
            )

        if phases == {FluidPhase.OIL, FluidPhase.WATER}:
            if self.wetting_phase == FluidPhase.WATER:
                krw = self.get_wetting_phase_relative_permeability(sw, non_wetting_saturation=so)
                kro = self.get_non_wetting_phase_relative_permeability(
                    sw, non_wetting_saturation=so
                )
            else:
                kro = self.get_wetting_phase_relative_permeability(so, non_wetting_saturation=sw)
                krw = self.get_non_wetting_phase_relative_permeability(
                    so, non_wetting_saturation=sw
                )
            if is_scalar:
                return RelativePermeabilities(
                    water=dtype.type(krw.item()),  # type: ignore
                    oil=dtype.type(kro.item()),  # type: ignore
                    gas=dtype.type(0),  # type: ignore
                )
            return RelativePermeabilities(water=krw, oil=kro, gas=zeros)  # type: ignore[typeddict-item]

        if phases == {FluidPhase.OIL, FluidPhase.GAS}:
            if self.wetting_phase == FluidPhase.OIL:
                kro = self.get_wetting_phase_relative_permeability(so, non_wetting_saturation=sg)
                krg = self.get_non_wetting_phase_relative_permeability(
                    so, non_wetting_saturation=sg
                )
            else:
                krg = self.get_wetting_phase_relative_permeability(sg, non_wetting_saturation=so)
                kro = self.get_non_wetting_phase_relative_permeability(
                    sg, non_wetting_saturation=so
                )
            if is_scalar:
                return RelativePermeabilities(
                    water=dtype.type(0),  # type: ignore
                    oil=dtype.type(kro.item()),  # type: ignore
                    gas=dtype.type(krg.item()),  # type: ignore
                )
            return RelativePermeabilities(water=zeros, oil=kro, gas=krg)  # type: ignore[typeddict-item]

        if phases == {FluidPhase.WATER, FluidPhase.GAS} and self.wetting_phase == FluidPhase.WATER:
            krw = self.get_wetting_phase_relative_permeability(sw, non_wetting_saturation=sg)
            krg = self.get_non_wetting_phase_relative_permeability(sw, non_wetting_saturation=sg)
            if is_scalar:
                return RelativePermeabilities(
                    water=dtype.type(krw.item()),  # type: ignore
                    oil=dtype.type(0),  # type: ignore
                    gas=dtype.type(krg.item()),  # type: ignore
                )
            return RelativePermeabilities(water=krw, oil=zeros, gas=krg)  # type: ignore[typeddict-item]

        raise ValidationError(
            f"Cannot dispatch three-phase saturations to a two-phase table with phases "
            f"{self.wetting_phase!r} / {self.non_wetting_phase!r}. "
            f"Expected OIL+WATER, OIL+GAS or WATER+GAS with water as the wetting phase."
        )

    def derivatives(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        endpoints: CellEndpoints | None = None,
        axis_buffers: TableAxisBuffers | None = None,
        **kwargs: typing.Any,
    ) -> RelativePermeabilityDerivatives:
        """
        Computes the nine partial derivatives of three-phase relative permeabilities
        for a two-phase table, of each cell's own scaled curves with `endpoints`.

        The absent phase contributes zero (in `self.dtype`) to every derivative.
        The two active phases contribute only along their natural saturation axis;
        all cross derivatives (e.g. dkrw/dsg for an oil-water table) are zero.

        Where a minimum relperm min_value is active on this table (raw kr ≤ min_value),
        the corresponding derivative is zeroed out by the underlying query method,
        keeping the Jacobian consistent with the min_value kr value.

        Returned layout (same as `ThreePhaseRelPermTable`):

            dkrw_dsw, dkro_dsw, dkrg_dsw,
            dkrw_dso, dkro_dso, dkrg_dso,
            dkrw_dsg, dkro_dsg, dkrg_dsg

        :param water_saturation: Water saturation (fraction, 0 to 1).
        :param oil_saturation: Oil saturation (fraction, 0 to 1).
        :param gas_saturation: Gas saturation (fraction, 0 to 1).
        :return: `RelativePermeabilityDerivatives` dictionary with all values in `self.dtype`.
        """
        reject_unknown_keywords(kwargs, owner="TwoPhaseRelPermTable.derivatives")
        dtype = self.dtype
        sw = np.atleast_1d(water_saturation)
        so = np.atleast_1d(oil_saturation)
        sg = np.atleast_1d(gas_saturation)
        sw, so, sg = np.broadcast_arrays(sw, so, sg)
        zeros = np.zeros(sw.shape, dtype=dtype)
        is_scalar = (
            np.isscalar(water_saturation)
            and np.isscalar(oil_saturation)
            and np.isscalar(gas_saturation)
        )
        phases = {self.wetting_phase, self.non_wetting_phase}

        if endpoints is not None:
            return self.scaled_derivatives(
                water_saturation=sw,  # type: ignore[arg-type]
                gas_saturation=sg,  # type: ignore[arg-type]
                zeros=zeros,  # type: ignore[arg-type]
                is_scalar=is_scalar,
                endpoints=endpoints,
                axis_buffers=typing.cast(TableAxisBuffers, axis_buffers),
            )

        if phases == {FluidPhase.OIL, FluidPhase.WATER}:
            if self.wetting_phase == FluidPhase.WATER:
                dkrw = self.get_wetting_phase_relative_permeability_derivative(
                    sw, non_wetting_saturation=so
                )
                dkro = self.get_non_wetting_phase_relative_permeability_derivative(
                    sw, non_wetting_saturation=so
                )
                if self.reference_phase == "wetting":
                    dkrw_dsw, dkrw_dso, dkrw_dsg = dkrw, zeros, zeros
                    dkro_dsw, dkro_dso, dkro_dsg = dkro, zeros, zeros
                else:
                    dkrw_dsw, dkrw_dso, dkrw_dsg = zeros, dkrw, zeros
                    dkro_dsw, dkro_dso, dkro_dsg = zeros, dkro, zeros
            else:
                dkro = self.get_wetting_phase_relative_permeability_derivative(
                    so, non_wetting_saturation=sw
                )
                dkrw = self.get_non_wetting_phase_relative_permeability_derivative(
                    so, non_wetting_saturation=sw
                )
                if self.reference_phase == "wetting":
                    dkro_dsw, dkro_dso, dkro_dsg = zeros, dkro, zeros
                    dkrw_dsw, dkrw_dso, dkrw_dsg = zeros, dkrw, zeros
                else:
                    dkro_dsw, dkro_dso, dkro_dsg = dkro, zeros, zeros
                    dkrw_dsw, dkrw_dso, dkrw_dsg = dkrw, zeros, zeros

            results = (
                dkrw_dsw,
                dkro_dsw,
                zeros,
                dkrw_dso,
                dkro_dso,
                zeros,
                dkrw_dsg,
                dkro_dsg,
                zeros,
            )
            if is_scalar:
                results = tuple(dtype.type(row.item()) for row in results)  # type: ignore
            return RelativePermeabilityDerivatives(
                dkrw_dsw=results[0],
                dkro_dsw=results[1],
                dkrg_dsw=results[2],
                dkrw_dso=results[3],
                dkro_dso=results[4],
                dkrg_dso=results[5],
                dkrw_dsg=results[6],
                dkro_dsg=results[7],
                dkrg_dsg=results[8],
            )

        if phases == {FluidPhase.OIL, FluidPhase.GAS}:
            if self.wetting_phase == FluidPhase.OIL:
                dkro = self.get_wetting_phase_relative_permeability_derivative(
                    so, non_wetting_saturation=sg
                )
                dkrg = self.get_non_wetting_phase_relative_permeability_derivative(
                    so, non_wetting_saturation=sg
                )
                if self.reference_phase == "wetting":
                    dkro_dsw, dkro_dso, dkro_dsg = zeros, dkro, zeros
                    dkrg_dsw, dkrg_dso, dkrg_dsg = zeros, dkrg, zeros
                else:
                    dkro_dsw, dkro_dso, dkro_dsg = zeros, zeros, dkro
                    dkrg_dsw, dkrg_dso, dkrg_dsg = zeros, zeros, dkrg
            else:
                dkrg = self.get_wetting_phase_relative_permeability_derivative(
                    sg, non_wetting_saturation=so
                )
                dkro = self.get_non_wetting_phase_relative_permeability_derivative(
                    sg, non_wetting_saturation=so
                )
                if self.reference_phase == "wetting":
                    dkrg_dsw, dkrg_dso, dkrg_dsg = zeros, zeros, dkrg
                    dkro_dsw, dkro_dso, dkro_dsg = zeros, zeros, dkro
                else:
                    dkrg_dsw, dkrg_dso, dkrg_dsg = zeros, dkrg, zeros
                    dkro_dsw, dkro_dso, dkro_dsg = zeros, dkro, zeros

            results = (
                zeros,
                dkro_dsw,
                dkrg_dsw,
                zeros,
                dkro_dso,
                dkrg_dso,
                zeros,
                dkro_dsg,
                dkrg_dsg,
            )
            if is_scalar:
                results = tuple(dtype.type(row.item()) for row in results)  # type: ignore
            return RelativePermeabilityDerivatives(
                dkrw_dsw=results[0],
                dkro_dsw=results[1],
                dkrg_dsw=results[2],
                dkrw_dso=results[3],
                dkro_dso=results[4],
                dkrg_dso=results[5],
                dkrw_dsg=results[6],
                dkro_dsg=results[7],
                dkrg_dsg=results[8],
            )

        if phases == {FluidPhase.WATER, FluidPhase.GAS} and self.wetting_phase == FluidPhase.WATER:
            dkrw = self.get_wetting_phase_relative_permeability_derivative(
                sw, non_wetting_saturation=sg
            )
            dkrg = self.get_non_wetting_phase_relative_permeability_derivative(
                sw, non_wetting_saturation=sg
            )
            if self.reference_phase == "wetting":
                dkrw_dsw, dkrw_dsg = dkrw, zeros
                dkrg_dsw, dkrg_dsg = dkrg, zeros
            else:
                dkrw_dsw, dkrw_dsg = zeros, dkrw
                dkrg_dsw, dkrg_dsg = zeros, dkrg

            results = (
                dkrw_dsw,
                zeros,
                dkrg_dsw,
                zeros,
                zeros,
                zeros,
                dkrw_dsg,
                zeros,
                dkrg_dsg,
            )
            if is_scalar:
                results = tuple(dtype.type(row.item()) for row in results)  # type: ignore
            return RelativePermeabilityDerivatives(
                dkrw_dsw=results[0],
                dkro_dsw=results[1],
                dkrg_dsw=results[2],
                dkrw_dso=results[3],
                dkro_dso=results[4],
                dkrg_dso=results[5],
                dkrw_dsg=results[6],
                dkro_dsg=results[7],
                dkrg_dsg=results[8],
            )

        raise ValidationError(
            f"Cannot dispatch three-phase derivatives to a two-phase table with phases "
            f"{self.wetting_phase!r} / {self.non_wetting_phase!r}. "
            f"Expected OIL+WATER, OIL+GAS or WATER+GAS with water as the wetting phase."
        )

    def get_scaled_curves(
        self,
        *,
        water_saturation: NumberArray[OneDimension],
        gas_saturation: NumberArray[OneDimension],
        endpoints: CellEndpoints,
        axis_buffers: TableAxisBuffers,
        derivative: Boolean,
    ) -> tuple[NumberOrArray[NDimension], NumberOrArray[NDimension], FluidPhase, FluidPhase]:
        """
        Reads the table's two phases for cells with their own end-points.

        :returns: The two phases' values, or their slopes with respect to the saturation the
            system is read over (water saturation, or gas saturation for a gas-oil table), and
            the two phases, in the order of the values.
        """
        phases = {self.wetting_phase, self.non_wetting_phase}
        if phases == {FluidPhase.OIL, FluidPhase.WATER}:
            first, second = query_oil_water_system(
                table=self,
                water_saturation=water_saturation,
                derivative=derivative,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )
            return first, second, FluidPhase.WATER, FluidPhase.OIL  # type: ignore[return-value]

        if phases == {FluidPhase.OIL, FluidPhase.GAS}:
            first, second = query_gas_oil_system(
                table=self,
                gas_saturation=gas_saturation,
                connate_water_saturation=0.0,
                derivative=derivative,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )
            return first, second, FluidPhase.GAS, FluidPhase.OIL  # type: ignore[return-value]

        if phases == {FluidPhase.WATER, FluidPhase.GAS}:
            first, second = query_scaled_gas_water_system(
                table=self,
                water_saturation=water_saturation,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
                derivative=derivative,
            )
            return first, second, FluidPhase.WATER, FluidPhase.GAS  # type: ignore[return-value]
        raise ValidationError(
            f"Cannot dispatch three-phase saturations to a two-phase table with phases "
            f"{self.wetting_phase!r} / {self.non_wetting_phase!r}."
        )

    def scaled_evaluate(
        self,
        *,
        water_saturation: NumberArray[OneDimension],
        gas_saturation: NumberArray[OneDimension],
        zeros: NumberArray[OneDimension],
        is_scalar: Boolean,
        endpoints: CellEndpoints,
        axis_buffers: TableAxisBuffers,
    ) -> RelativePermeabilities:
        """Returns the three relative permeabilities of cells with their own end-points."""
        dtype = self.dtype
        first, second, first_phase, second_phase = self.get_scaled_curves(
            water_saturation=water_saturation,
            gas_saturation=gas_saturation,
            endpoints=endpoints,
            axis_buffers=axis_buffers,
            derivative=False,
        )
        values = {FluidPhase.WATER: zeros, FluidPhase.OIL: zeros, FluidPhase.GAS: zeros}
        values[first_phase] = np.asarray(first, dtype=dtype)  # type: ignore[assignment]
        values[second_phase] = np.asarray(second, dtype=dtype)  # type: ignore[assignment]
        if is_scalar:
            return RelativePermeabilities(
                water=dtype.type(values[FluidPhase.WATER].item()),  # type: ignore
                oil=dtype.type(values[FluidPhase.OIL].item()),  # type: ignore
                gas=dtype.type(values[FluidPhase.GAS].item()),  # type: ignore
            )
        return RelativePermeabilities(
            water=values[FluidPhase.WATER],  # type: ignore[typeddict-item]
            oil=values[FluidPhase.OIL],  # type: ignore[typeddict-item]
            gas=values[FluidPhase.GAS],  # type: ignore[typeddict-item]
        )

    def scaled_derivatives(
        self,
        *,
        water_saturation: NumberArray[OneDimension],
        gas_saturation: NumberArray[OneDimension],
        zeros: NumberArray[OneDimension],
        is_scalar: Boolean,
        endpoints: CellEndpoints,
        axis_buffers: TableAxisBuffers,
    ) -> RelativePermeabilityDerivatives:
        """
        Returns the nine slopes of cells with their own end-points. Each phase's slope along the
        system's saturation is put where the unscaled table puts it: against the saturation the
        table is indexed by, negated when that is the oil saturation of an oil-water or gas-oil
        system, or the gas saturation of a gas-water one.
        """
        dtype = self.dtype
        first, second, first_phase, second_phase = self.get_scaled_curves(
            water_saturation=water_saturation,
            gas_saturation=gas_saturation,
            endpoints=endpoints,
            axis_buffers=axis_buffers,
            derivative=True,
        )
        axis = self.get_reference_axis_phase()
        # The system is read over water (oil-water, gas-water) or gas (gas-oil) saturation
        read_over = (
            FluidPhase.GAS
            if FluidPhase.OIL in (first_phase, second_phase)
            and (FluidPhase.GAS in (first_phase, second_phase))
            else FluidPhase.WATER
        )
        sign = 1.0 if axis == read_over else -1.0
        slots = {
            (phase, wrt): zeros
            for phase in (FluidPhase.WATER, FluidPhase.OIL, FluidPhase.GAS)
            for wrt in (FluidPhase.WATER, FluidPhase.OIL, FluidPhase.GAS)
        }
        for phase, value in ((first_phase, first), (second_phase, second)):
            slots[phase, axis] = np.asarray(sign * np.asarray(value), dtype=dtype)  # type: ignore[assignment]

        results = tuple(
            slots[phase, wrt]
            for wrt in (FluidPhase.WATER, FluidPhase.OIL, FluidPhase.GAS)
            for phase in (FluidPhase.WATER, FluidPhase.OIL, FluidPhase.GAS)
        )
        if is_scalar:
            results = tuple(dtype.type(row.item()) for row in results)  # type: ignore
        return RelativePermeabilityDerivatives(
            dkrw_dsw=results[0],
            dkro_dsw=results[1],
            dkrg_dsw=results[2],
            dkrw_dso=results[3],
            dkro_dso=results[4],
            dkrg_dso=results[5],
            dkrw_dsg=results[6],
            dkro_dsg=results[7],
            dkrg_dsg=results[8],
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        satnum: Integer = 1,
        *,
        system: typing.Literal["oil_water", "gas_oil", "gas_water"],
        keyword_family: typing.Literal["first", "second"] = "first",
        aqueous_slot: typing.Literal["oil", "water"] = "water",
        number_of_base_points: int = 200,
        number_of_endpoint_extra_points: int = 30,
        spacing: Spacing = "cosine",
        curve_interpolation: CurveInterpolation = DEFAULT_CURVE_INTERPOLATION,
        minimum_wetting_relperm: MinimumRelPerm = None,
        minimum_non_wetting_relperm: MinimumRelPerm = None,
    ) -> Self:
        """
        Builds a `TwoPhaseRelPermTable` for one saturation region from a `DeckFile`.

        **First keyword family** (`SWOF` / `SGOF`):

        The first family packs both relperm curves and capillary pressure into a
        single keyword. Only the relperm columns are consumed here; capillary
        pressure is handled by `TwoPhaseCapillaryPressureTable.from_deck`.

        - Oil-water: reads `SWOF` -> `(sw, krw, krow)`. Reference phase is `"wetting"`
          (Sw axis), wetting phase is WATER, non-wetting is OIL.
        - Gas-oil:   reads `SGOF` -> `(sg, krg, krog)`. Reference phase is `"non_wetting"`
          (Sg axis), wetting phase is OIL, non-wetting is GAS.

        **Second keyword family** (`SWFN` / `SGFN` + `SOF2` / `SOF3`):

        The second family separates water/gas curves from the oil curve.

        - Oil-water: reads `SWFN` -> `(sw, krw)` for krw. For krow, reads `SOF2`
          (two-phase) or `SOF3` (three-phase, takes `krow` column). The So axis of
          `SOF2`/`SOF3` is inverted to Sw using `Sw = 1 - So` before building the
          table, so the final table is indexed by Sw matching the `SWFN` convention.
        - Gas-oil:   reads `SGFN` -> `(sg, krg)` for krg. For krog, reads `SOF3`
          (takes `krog` column). The So axis of `SOF3` is inverted to Sg using
          `Sg = 1 - Sw_connate - So`.

        When `SOF3` is absent but `SOF2` is present and `system="gas_oil"`, a
        warning is raised and `krog` defaults to the `kro` column of `SOF2`.

        **Gas-water system** (`system="gas_water"`, a model with no oil):

        The table is indexed by gas saturation, water is the wetting phase and gas the
        non-wetting phase. It is read from `SGWFN` -> `(sg, krg, krw)`, or from `SWFN` and `SGFN`
        together when `SGWFN` is absent, with the water curve moved onto the gas axis through
        `Sw = 1 - Sg`. For a CO2 storage deck whose oil slot holds brine (`aqueous_slot="oil"`),
        it is read from `SGOF` -> `(sg, krg, krog)`, where the `krog` column is the brine
        relative permeability.

        :param deck_file: Parsed `DeckFile` containing `PROPS`-section keywords.
        :param satnum: 1-based saturation region number (default region = 1).
            Region index is given as `region_index = max(satnum - 1, 0)`.
        :param system: `"oil_water"`, `"gas_oil"` or `"gas_water"`.
        :param keyword_family: `"first"` (`SWOF`/`SGOF`) or `"second"` (`SWFN`/`SGFN`+`SOF`).
            A gas-water system reads the second family unless `aqueous_slot` is `"oil"`.
        :param aqueous_slot: `"oil"` when the deck uses its oil phase for brine (a CO2 storage
            deck declaring `OIL GAS CO2STOR`), otherwise `"water"`. Only used with
            `system="gas_water"`.
        :param number_of_base_points: Passed to PCHIP grid scaling.
        :param number_of_endpoint_extra_points: Passed to PCHIP endpoint enrichment.
        :param spacing: Grid spacing mode for PCHIP scaling.
        :param curve_interpolation: How the curves are interpolated between the table's points.
        :param minimum_wetting_relperm: Min-value sentinel for wetting phase kr.
        :param minimum_non_wetting_relperm: Min-value sentinel for non-wetting phase kr.
        :returns: `TwoPhaseRelPermTable` for the specified region and system.
        :raises ValidationError: When required keywords are missing or the region
            index is out of range.
        """
        region_index = max(satnum - 1, 0)

        def get_rows(keyword: str) -> list[dict[str, typing.Any]]:
            """Extracts rows for `region_index` from a deck keyword, or returns []."""
            all_regions = deck_file.get_shared(keyword)
            if all_regions is None:
                return []
            if region_index >= len(all_regions):
                return []
            return all_regions[region_index]

        def require(keyword: str) -> list[dict[str, typing.Any]]:
            rows = get_rows(keyword)
            if not rows:
                raise ValidationError(
                    f"Keyword `{keyword}` not found or region index {region_index} "
                    f"is out of range in the provided `DeckFile`."
                )
            return rows

        if system == "oil_water":
            if keyword_family == "first":
                # SWOF: (sw, krw, krow, pcow) - take sw, krw, krow
                rows = require("SWOF")
                sw = np.array([row["sw"] for row in rows], dtype=COMPUTE_DTYPE)
                krw = np.array([row["krw"] for row in rows], dtype=COMPUTE_DTYPE)
                krow = np.array([row["krow"] for row in rows], dtype=COMPUTE_DTYPE)
                return cls(
                    wetting_phase=FluidPhase.WATER,
                    non_wetting_phase=FluidPhase.OIL,
                    reference_saturation=sw,  # type: ignore[arg-type]
                    wetting_phase_relative_permeability=krw,  # type: ignore[arg-type]
                    non_wetting_phase_relative_permeability=krow,  # type: ignore[arg-type]
                    reference_phase="wetting",
                    minimum_wetting_relperm=minimum_wetting_relperm,
                    minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                    number_of_base_points=number_of_base_points,
                    number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                    spacing=spacing,
                    curve_interpolation=curve_interpolation,
                )
            else:
                # Second family: SWFN for krw, SOF3 (preferred) or SOF2 for krow
                swfn_rows = require("SWFN")
                sw = np.array([row["sw"] for row in swfn_rows], dtype=COMPUTE_DTYPE)
                krw = np.array([row["krw"] for row in swfn_rows], dtype=COMPUTE_DTYPE)

                sof3_rows = get_rows("SOF3")
                sof2_rows = get_rows("SOF2")

                if sof3_rows:
                    # SOF3: (so, krow, krog) - take krow column, invert So -> Sw
                    so = np.array([row["so"] for row in sof3_rows], dtype=COMPUTE_DTYPE)
                    krow = np.array([row["krow"] for row in sof3_rows], dtype=COMPUTE_DTYPE)
                elif sof2_rows:
                    so = np.array([row["so"] for row in sof2_rows], dtype=COMPUTE_DTYPE)
                    krow = np.array([row["kro"] for row in sof2_rows], dtype=COMPUTE_DTYPE)
                else:
                    raise ValidationError(
                        "Second saturation-function family requires `SOF2` or `SOF3` for "
                        "the oil relative permeability column (krow). "
                        "Neither was found in the `DeckFile`."
                    )

                # Invert So -> Sw: Sw = 1 - So, then reverse arrays so Sw is ascending
                sw_from_so = (COMPUTE_DTYPE.type(1) - so)[::-1]  # type: ignore[attr-defined]
                krow_on_sw = krow[::-1]

                sw, krw, krow_interp = merge_table_axes(
                    axis=sw, values=krw, other_axis=sw_from_so, other_values=krow_on_sw
                )
                return cls(
                    wetting_phase=FluidPhase.WATER,
                    non_wetting_phase=FluidPhase.OIL,
                    reference_saturation=sw,  # type: ignore[arg-type]
                    wetting_phase_relative_permeability=krw,  # type: ignore[arg-type]
                    non_wetting_phase_relative_permeability=krow_interp,  # type: ignore[arg-type]
                    reference_phase="wetting",
                    minimum_wetting_relperm=minimum_wetting_relperm,
                    minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                    number_of_base_points=number_of_base_points,
                    number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                    spacing=spacing,
                    curve_interpolation=curve_interpolation,
                )

        elif system == "gas_oil":
            if keyword_family == "first":
                # SGOF: (sg, krg, krog, pcog) - take sg, krg, krog
                rows = require("SGOF")
                sg = np.array([row["sg"] for row in rows], dtype=COMPUTE_DTYPE)
                krg = np.array([row["krg"] for row in rows], dtype=COMPUTE_DTYPE)
                krog = np.array([row["krog"] for row in rows], dtype=COMPUTE_DTYPE)
                # SGOF is indexed by Sg: wetting is OIL, non-wetting is GAS,
                # reference_phase="non_wetting" because the axis is Sg
                return cls(
                    wetting_phase=FluidPhase.OIL,
                    non_wetting_phase=FluidPhase.GAS,
                    reference_saturation=sg,  # type: ignore[arg-type]
                    wetting_phase_relative_permeability=krog,  # type: ignore[arg-type]
                    non_wetting_phase_relative_permeability=krg,  # type: ignore[arg-type]
                    reference_phase="non_wetting",
                    minimum_wetting_relperm=minimum_wetting_relperm,
                    minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                    number_of_base_points=number_of_base_points,
                    number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                    spacing=spacing,
                    curve_interpolation=curve_interpolation,
                )
            else:
                # Second family: SGFN for krg, SOF3 (preferred) or SOF2 for krog
                sgfn_rows = require("SGFN")
                sg = np.array([row["sg"] for row in sgfn_rows], dtype=COMPUTE_DTYPE)
                krg = np.array([row["krg"] for row in sgfn_rows], dtype=COMPUTE_DTYPE)

                sof3_rows = get_rows("SOF3")
                sof2_rows = get_rows("SOF2")

                if sof3_rows:
                    so = np.array([row["so"] for row in sof3_rows], dtype=COMPUTE_DTYPE)
                    krog = np.array([row["krog"] for row in sof3_rows], dtype=COMPUTE_DTYPE)
                elif sof2_rows:
                    warnings.warn(
                        "`SOF3` not found; using `SOF2` `kro` column for `krog` in gas-oil "
                        "table. This is only appropriate for two-phase (gas-oil) runs.",
                        UserWarning,
                        stacklevel=2,
                    )
                    so = np.array([row["so"] for row in sof2_rows], dtype=COMPUTE_DTYPE)
                    krog = np.array([row["kro"] for row in sof2_rows], dtype=COMPUTE_DTYPE)
                else:
                    raise ValidationError(
                        "Second saturation-function family requires `SOF3` for the gas-oil "
                        "krog column. `SOF3` (and fallback `SOF2`) not found in the `DeckFile`."
                    )

                # Invert So -> Sg: Sg = 1 - Swco - So. The `krog` column of `SOF3` is the
                # gas-oil oil relative permeability at connate water, and the first `SWFN`
                # row is the connate water saturation (swco).
                swfn_rows = get_rows("SWFN")
                if swfn_rows:
                    connate_water_saturation = min(float(row["sw"]) for row in swfn_rows)
                else:
                    warnings.warn(
                        "`SWFN` not found; assuming zero connate water saturation when "
                        "converting the oil saturation axis to gas saturation. The gas-oil "
                        "`krog` curve is shifted if the connate water is not zero.",
                        UserWarning,
                        stacklevel=2,
                    )
                    connate_water_saturation = 0.0
                swco = COMPUTE_DTYPE.type(connate_water_saturation)  # type: ignore[attr-defined]
                sg_from_so = (COMPUTE_DTYPE.type(1) - swco - so)[::-1]  # type: ignore[attr-defined]
                krog_on_sg = krog[::-1]

                sg, krg, krog_interp = merge_table_axes(
                    axis=sg, values=krg, other_axis=sg_from_so, other_values=krog_on_sg
                )
                return cls(
                    wetting_phase=FluidPhase.OIL,
                    non_wetting_phase=FluidPhase.GAS,
                    reference_saturation=sg,  # type: ignore[arg-type]
                    wetting_phase_relative_permeability=krog_interp,  # type: ignore[arg-type]
                    non_wetting_phase_relative_permeability=krg,  # type: ignore[arg-type]
                    reference_phase="non_wetting",
                    minimum_wetting_relperm=minimum_wetting_relperm,
                    minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                    number_of_base_points=number_of_base_points,
                    number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                    spacing=spacing,
                    curve_interpolation=curve_interpolation,
                )
        elif system == "gas_water":
            if aqueous_slot == "oil":
                rows = require("SGOF")
                sg = np.array([row["sg"] for row in rows], dtype=COMPUTE_DTYPE)
                krg = np.array([row["krg"] for row in rows], dtype=COMPUTE_DTYPE)
                krw = np.array([row["krog"] for row in rows], dtype=COMPUTE_DTYPE)
            elif keyword_family == "first":
                raise ValidationError(
                    "The first saturation-function family (`SWOF`/`SGOF`) has no gas-water "
                    "keyword. Use `SGWFN`, or `SWFN` with `SGFN`."
                )
            else:
                sgwfn_rows = get_rows("SGWFN")
                if sgwfn_rows:
                    sg = np.array([row["sg"] for row in sgwfn_rows], dtype=COMPUTE_DTYPE)
                    krg = np.array([row["krg"] for row in sgwfn_rows], dtype=COMPUTE_DTYPE)
                    krw = np.array([row["krw"] for row in sgwfn_rows], dtype=COMPUTE_DTYPE)
                else:
                    sgfn_rows = get_rows("SGFN")
                    swfn_rows = get_rows("SWFN")
                    if not sgfn_rows or not swfn_rows:
                        raise ValidationError(
                            "A gas-water system needs `SGWFN`, or both `SWFN` and `SGFN`, for "
                            f"saturation region {satnum}."
                        )
                    sg = np.array([row["sg"] for row in sgfn_rows], dtype=COMPUTE_DTYPE)
                    krg = np.array([row["krg"] for row in sgfn_rows], dtype=COMPUTE_DTYPE)
                    sw = np.array([row["sw"] for row in swfn_rows], dtype=COMPUTE_DTYPE)
                    krw_on_sw = np.array([row["krw"] for row in swfn_rows], dtype=COMPUTE_DTYPE)
                    sg_from_sw = (COMPUTE_DTYPE.type(1) - sw)[::-1]  # type: ignore[attr-defined]
                    sg, krg, krw = merge_table_axes(
                        axis=sg, values=krg, other_axis=sg_from_sw, other_values=krw_on_sw[::-1]
                    )
            return cls(
                wetting_phase=FluidPhase.WATER,
                non_wetting_phase=FluidPhase.GAS,
                reference_saturation=sg,  # type: ignore[arg-type]
                wetting_phase_relative_permeability=krw,  # type: ignore[arg-type]
                non_wetting_phase_relative_permeability=krg,  # type: ignore[arg-type]
                reference_phase="non_wetting",
                minimum_wetting_relperm=minimum_wetting_relperm,
                minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                number_of_base_points=number_of_base_points,
                number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                spacing=spacing,
                curve_interpolation=curve_interpolation,
            )
        raise ValidationError(
            f"`system` must be 'oil_water', 'gas_oil' or 'gas_water'; got {system!r}."
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that saturations lie in [0, 1], relative permeabilities are finite and in [0, 1], and that each phase's relative permeability moves the way it physically should.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        saturation = self.reference_saturation
        report.require(
            condition=saturation.min() >= 0.0 and saturation.max() <= 1.0,
            source=self,
            message="`reference_saturation` must lie in [0, 1].",
        )
        for name, values in (
            ("wetting_phase_relative_permeability", self.wetting_phase_relative_permeability),
            (
                "non_wetting_phase_relative_permeability",
                self.non_wetting_phase_relative_permeability,
            ),
        ):
            if not np.isfinite(values).all():
                report.error(source=self, message=f"`{name}` contains NaN or infinite values.")
            elif values.min() < 0.0 or values.max() > 1.0:
                report.error(source=self, message=f"`{name}` must lie in [0, 1].")

        # The wetting phase gains permeability as its own saturation rises, the other loses it.
        wetting_sign = 1.0 if self.reference_phase == "wetting" else -1.0
        if (wetting_sign * np.diff(self.wetting_phase_relative_permeability) < 0.0).any():
            report.warn(
                source=self,
                message="The wetting phase relative permeability does not rise with its own saturation everywhere.",
            )
        if (wetting_sign * np.diff(self.non_wetting_phase_relative_permeability) > 0.0).any():
            report.warn(
                source=self,
                message="The non-wetting phase relative permeability does not fall as the wetting saturation rises, everywhere.",
            )


def resolve_residual_oil_saturation_gas(
    gas_oil_table: "RelativePermeabilityTable",
    connate_water_saturation: Number,
) -> Number:
    """
    Returns residual oil saturation after gas flood (`sorg`) of a gas-oil table, accounting for
    the connate water saturation.

    A gas-oil table has no water information of its own. When it is indexed by gas
    saturation, the oil is immobile from `Sg = 1 - swc - sorg`, so reading `sorg` from the
    table alone (`1 - Sg`) would overstate it by `swc`. Here `swc` is supplied. A table indexed
    by oil saturation reports `sorg` directly.

    :param gas_oil_table: Gas-oil table (two-phase tabular, or a parametric model).
    :param connate_water_saturation: Connate water saturation of the system.
    :return: Residual oil saturation to gas flood.
    """
    if not isinstance(gas_oil_table, TwoPhaseRelPermTable):
        return gas_oil_table.get_residual_oil_saturation_gas()

    phases = {gas_oil_table.wetting_phase, gas_oil_table.non_wetting_phase}
    if FluidPhase.GAS not in phases:
        return gas_oil_table.get_residual_oil_saturation_gas()
    if gas_oil_table.get_reference_axis_phase() != FluidPhase.GAS:
        return gas_oil_table.get_residual_oil_saturation_gas()

    stop = gas_oil_table.get_reference_saturation_where_relperm_stops(
        gas_oil_table.get_oil_relative_permeability()
    )
    sg_zero = gas_oil_table.reference_saturation[-1] if stop is None else stop
    return max(0.0, 1.0 - connate_water_saturation - sg_zero)


def resolve_connate_gas_saturation(
    gas_oil_table: RelativePermeabilityTable, connate_water_saturation: Number
) -> Number:
    """
    Returns the smallest gas saturation of a gas-oil table, accounting for the connate water
    saturation when the table is indexed by oil saturation, whose smallest gas saturation is
    `1 - swc - So_max`.

    :param gas_oil_table: Gas-oil table (two-phase tabular, or a parametric model).
    :param connate_water_saturation: Connate water saturation of the system.
    :return: The smallest gas saturation.
    """
    if (
        not isinstance(gas_oil_table, TwoPhaseRelPermTable)
        or FluidPhase.GAS not in {gas_oil_table.wetting_phase, gas_oil_table.non_wetting_phase}
        or gas_oil_table.get_reference_axis_phase() == FluidPhase.GAS
    ):
        return gas_oil_table.get_connate_gas_saturation()
    return max(0.0, 1.0 - connate_water_saturation - gas_oil_table.reference_saturation[-1])


def resolve_maximum_gas_saturation(
    gas_oil_table: RelativePermeabilityTable, connate_water_saturation: Number
) -> Number:
    """
    Returns the largest gas saturation of a gas-oil table, accounting for the connate water
    saturation when the table is indexed by oil saturation, whose largest gas saturation is
    `1 - swc - So_min`.

    :param gas_oil_table: Gas-oil table (two-phase tabular, or a parametric model).
    :param connate_water_saturation: Connate water saturation of the system.
    :return: The largest gas saturation.
    """
    if (
        not isinstance(gas_oil_table, TwoPhaseRelPermTable)
        or FluidPhase.GAS not in {gas_oil_table.wetting_phase, gas_oil_table.non_wetting_phase}
        or gas_oil_table.get_reference_axis_phase() == FluidPhase.GAS
    ):
        return gas_oil_table.get_maximum_gas_saturation()
    return max(0.0, 1.0 - connate_water_saturation - float(gas_oil_table.reference_saturation[0]))


def query_two_phase_pair(
    table: TwoPhaseRelPermTable,
    wetting_saturation: NumberOrArray[NDimension],
    non_wetting_saturation: NumberOrArray[NDimension],
    derivative: Boolean = False,
) -> tuple[NumberOrArray[NDimension], NumberOrArray[NDimension]]:
    """
    Queries a two-phase table for its wetting and non-wetting phase relative permeability
    (or their derivatives with respect to the table's reference-axis saturation).

    :param table: Two-phase table.
    :param wetting_saturation: Saturation of the table's wetting phase in its own system.
    :param non_wetting_saturation: Saturation of the table's non-wetting phase in its own system.
    :param derivative: Return the derivatives instead of the values.
    :return: Two-tuple of `(wetting_phase, non_wetting_phase)` values or derivatives.
    """
    if derivative:
        return (
            table.get_wetting_phase_relative_permeability_derivative(
                wetting_saturation, non_wetting_saturation=non_wetting_saturation
            ),
            table.get_non_wetting_phase_relative_permeability_derivative(
                wetting_saturation, non_wetting_saturation=non_wetting_saturation
            ),
        )
    return (
        table.get_wetting_phase_relative_permeability(
            wetting_saturation, non_wetting_saturation=non_wetting_saturation
        ),
        table.get_non_wetting_phase_relative_permeability(
            wetting_saturation, non_wetting_saturation=non_wetting_saturation
        ),
    )


def query_oil_water_system(
    table: TwoPhaseRelPermTable,
    water_saturation: NumberOrArray[NDimension],
    derivative: Boolean = False,
    endpoints: CellEndpoints | None = None,
    axis_buffers: TableAxisBuffers | None = None,
) -> tuple[NumberOrArray[NDimension], NumberOrArray[NDimension]]:
    """
    Queries an oil-water table at the current water saturation, with the oil saturation
    of the two-phase system `So = 1 - Sw`.

    With `endpoints` the cells are scaled to their own end-points, see
    `bores.blackoil.satfunc.relperm.scaled`. `axis_buffers` is then needed too.

    With `derivative=True`, the result is the derivative with respect to `Sw`, with the
    sign handled for a table whose reference axis is oil.

    :return: Two-tuple of `(water_kr, oil_kr)` values or `Sw` derivatives.
    """
    if endpoints is not None:
        return query_scaled_oil_water_system(
            table,
            water_saturation,
            endpoints=endpoints,
            axis_buffers=typing.cast(TableAxisBuffers, axis_buffers),
            derivative=derivative,
        )
    oil_saturation = np.clip(1.0 - water_saturation, 0.0, 1.0)
    if table.wetting_phase == FluidPhase.WATER:
        krw, kro = query_two_phase_pair(table, water_saturation, oil_saturation, derivative)
    else:
        kro, krw = query_two_phase_pair(table, oil_saturation, water_saturation, derivative)

    if derivative and table.get_reference_axis_phase() != FluidPhase.WATER:
        # The table's axis is So = 1 - Sw
        return -krw, -kro  # type: ignore[operator,return-value]
    return krw, kro  # type: ignore[return-value]


def query_gas_oil_system(
    table: TwoPhaseRelPermTable,
    gas_saturation: NumberOrArray[NDimension],
    connate_water_saturation: Number,
    derivative: Boolean = False,
    endpoints: CellEndpoints | None = None,
    axis_buffers: TableAxisBuffers | None = None,
) -> tuple[NumberOrArray[NDimension], NumberOrArray[NDimension]]:
    """
    Queries a gas-oil table at the current gas saturation, with the oil saturation of the
    two-phase system at connate water, `So = 1 - swc - Sg`.

    With `endpoints` the cells are scaled to their own end-points, and `swc` of each is theirs.

    With `derivative=True`, the result is the derivative with respect to `Sg`, with the
    sign handled for a table whose reference axis is oil.

    :return: Two-tuple of `(gas_kr, oil_kr)` values or `Sg` derivatives.
    """
    if endpoints is not None:
        return query_scaled_gas_oil_system(
            table,
            gas_saturation,
            connate_water_saturation,
            endpoints=endpoints,
            axis_buffers=typing.cast(TableAxisBuffers, axis_buffers),
            derivative=derivative,
        )
    oil_saturation = np.clip(1.0 - connate_water_saturation - gas_saturation, 0.0, 1.0)
    if table.wetting_phase == FluidPhase.OIL:
        kro, krg = query_two_phase_pair(table, oil_saturation, gas_saturation, derivative)
    else:
        krg, kro = query_two_phase_pair(table, gas_saturation, oil_saturation, derivative)

    if derivative and table.get_reference_axis_phase() != FluidPhase.GAS:
        # The table's axis is So = 1 - swc - Sg
        return -krg, -kro  # type: ignore[operator,return-value]
    return krg, kro  # type: ignore[return-value]


class DeckSaturationSystems(typing.NamedTuple):
    """Which saturation-function systems a deck defines for one saturation region."""

    family: typing.Literal["first", "second"]
    """Keyword family the region is read with."""

    oil_water: Boolean
    """Whether the oil-water system (water relative permeability and oil-in-water) is complete."""

    gas_oil: Boolean
    """Whether the gas-oil system (gas relative permeability and oil-in-gas) is complete."""

    gas_water: Boolean
    """
    Whether the deck defines a gas-water system and no oil system: `SGWFN`, or `SWFN` with `SGFN`
    and no `SOF2`/`SOF3`.
    """

    keywords_present: tuple[str, ...]
    """Saturation-function keywords the deck holds for the region, for error messages."""


def detect_saturation_systems(
    deck_file: DeckFile,
    satnum: Integer,
    keyword_family: typing.Literal["first", "second", "auto"] = "auto",
) -> DeckSaturationSystems:
    """
    Returns work out which saturation-function systems a deck defines for a saturation region.

    With `keyword_family="auto"` the first family (`SWOF`/`SGOF`) is used when it defines both
    systems, otherwise the second family (`SWFN`/`SGFN` + `SOF2`/`SOF3`) is used when it does. A deck
    that completes neither falls back to the family that has any keyword, preferring the first.

    :param deck_file: Parsed `DeckFile`.
    :param satnum: 1-based saturation region number.
    :param keyword_family: `"first"`, `"second"` or `"auto"`.
    :return: The systems found.
    :raises ValidationError: If `"auto"` finds no saturation-function keyword at all.
    """
    region_index = max(satnum - 1, 0)

    def has(keyword: str) -> bool:
        if not deck_file.has(keyword):
            return False
        all_regions = deck_file.get_shared(keyword)
        assert all_regions is not None
        return region_index < len(all_regions) and bool(all_regions[region_index])

    present = tuple(
        keyword
        for keyword in ("SWOF", "SGOF", "SWFN", "SGFN", "SGWFN", "SOF2", "SOF3")
        if has(keyword)
    )
    systems = {
        "first": (has("SWOF"), has("SGOF")),
        "second": (has("SWFN") and (has("SOF3") or has("SOF2")), has("SGFN") and has("SOF3")),
    }
    gas_water = has("SGWFN") or (
        has("SWFN")
        and has("SGFN")
        and not any(has(keyword) for keyword in ("SWOF", "SGOF", "SOF2", "SOF3"))
    )
    family: typing.Literal["first", "second"]
    if keyword_family == "auto":
        if all(systems["first"]):
            family = "first"
        elif all(systems["second"]):
            family = "second"
        elif "SWOF" in present or "SGOF" in present:
            family = "first"
        elif any(keyword in present for keyword in ("SWFN", "SGFN", "SGWFN")):
            family = "second"
        else:
            raise ValidationError(
                "No recognised saturation-function keywords found in the DeckFile "
                f"for `SATNUM` {satnum}. Expected one of: "
                "`SWOF`, `SGOF` (first family) or `SWFN`, `SGFN`, `SGWFN` (second family)."
            )
    else:
        family = keyword_family

    oil_water, gas_oil = systems[family]
    return DeckSaturationSystems(
        family=family,
        oil_water=oil_water,
        gas_oil=gas_oil,
        gas_water=gas_water,
        keywords_present=present,
    )


@attrs.frozen(slots=True)
class ThreePhaseRelPermTable(RelativePermeabilityTable):
    """
    Three-phase relative permeability lookup table, with mixing rules.

    Interpolates relative permeabilities for water, oil, and gas based on
    saturation values. Uses two `TwoPhaseRelPermTable` instances (oil-water
    and gas-oil) and a mixing rule for oil in the three-phase system.

    Each two-phase table declares its own `reference_phase` ("wetting" or
    "non_wetting"), so the correct saturation is dispatched automatically -
    no assumptions are hard-coded about whether a table is indexed by So or Sg.

    **dtype**:

    The `oil_water_table` and `gas_oil_table` must share the same dtype.
    This is validated at construction time. All outputs (kr values and
    derivatives) are cast to that shared dtype. The mixing rule result is
    also cast to the shared dtype before being returned.

    Minimum relperm `min_values` on the two-phase tables propagate automatically
    into this three-phase table since the two-phase table methods apply the
    min_value before returning. For the mixing-rule chain rule the min_value
    derivative (zeroed in the flat region) is also used consistently, so the
    assembled Jacobian never disagrees with the kr values.

    Supported mixing rules: `baker_linear_rule`, `stone_I_rule`, `stone_II_rule` and `min_rule`.
    """

    oil_water_table: TwoPhaseRelPermTable
    """Relative permeability table for the oil-water system."""

    gas_oil_table: TwoPhaseRelPermTable
    """Relative permeability table for the gas-oil system."""

    mixing_rule: MixingRule | str | None = None
    """
    Mixing rule function or name to compute oil relative permeability in the
    three-phase system. Signature:

        rule(kro_w, kro_g, krw, krg, kr_max,
             water_saturation, oil_saturation, gas_saturation) -> kro

    If `None`, falls back to `min(kro_w, kro_g)`.
    """

    stone_exponent: Number = 1.0
    """
    The exponent of a mixing rule that takes one (`stone_I_rule`), for this table's region. The
    deck gives it as `STONE1EX`. Ignored by the other rules.
    """

    supports_vector: Boolean = attrs.field(init=False, repr=False, default=True)
    """Flag indicating support for array inputs."""

    def __attrs_post_init__(self) -> None:
        if {
            self.oil_water_table.wetting_phase,
            self.oil_water_table.non_wetting_phase,
        } != {FluidPhase.WATER, FluidPhase.OIL}:
            raise ValidationError("`oil_water_table` must be between water and oil phases.")

        if {
            self.gas_oil_table.wetting_phase,
            self.gas_oil_table.non_wetting_phase,
        } != {FluidPhase.OIL, FluidPhase.GAS}:
            raise ValidationError("`gas_oil_table` must be between oil and gas phases.")

        mixing_rule = self.mixing_rule
        if isinstance(mixing_rule, str):
            object.__setattr__(self, "mixing_rule", get_mixing_rule(mixing_rule))

        if not (np.isfinite(self.stone_exponent) and self.stone_exponent > 0.0):
            raise ValidationError(
                f"`stone_exponent` must be a positive number, got {self.stone_exponent!r}."
            )

    @property
    def dtype(self) -> np.dtype:
        """Returns shared `dtype` of the two underlying two-phase tables."""
        return np.dtype(self.oil_water_table.dtype)

    def get_oil_water_wetting_phase(self) -> FluidPhase:
        return self.oil_water_table.wetting_phase  # type: ignore[return-value]

    def get_gas_oil_wetting_phase(self) -> FluidPhase:
        return self.gas_oil_table.wetting_phase  # type: ignore[return-value]

    def get_oil_relperm_endpoint(self) -> Number:
        return self.oil_water_table.get_oil_relperm_endpoint()

    def get_water_relperm_endpoint(self) -> Number:
        return self.oil_water_table.get_water_relperm_endpoint()

    def get_gas_relperm_endpoint(self) -> Number:
        return self.gas_oil_table.get_gas_relperm_endpoint()

    def get_connate_water_saturation(self) -> Number:
        return self.oil_water_table.get_connate_water_saturation()

    def get_residual_oil_saturation_water(self) -> Number:
        return self.oil_water_table.get_residual_oil_saturation_water()

    def get_residual_gas_saturation(self) -> Number:
        """
        Returns the critical gas saturation of the gas-oil table. A table indexed by oil
        saturation shows it in its own frame, `1 - swc - So`, so it takes the connate water
        saturation of the oil-water table.
        """
        gas_oil_table = self.gas_oil_table
        if (
            isinstance(gas_oil_table, TwoPhaseRelPermTable)
            and FluidPhase.GAS in {gas_oil_table.wetting_phase, gas_oil_table.non_wetting_phase}
            and gas_oil_table.get_reference_axis_phase() != FluidPhase.GAS
        ):
            return gas_oil_table_points(
                gas_oil_table, self.oil_water_table.get_connate_water_saturation()
            )[0]
        return gas_oil_table.get_residual_gas_saturation()

    def get_residual_oil_saturation_gas(self) -> Number:
        """
        Returns residual oil saturation after gas flood (sorg), combining the gas-oil table
        with the oil-water table's connate water saturation. See
        `resolve_residual_oil_saturation_gas`.
        """
        return resolve_residual_oil_saturation_gas(
            self.gas_oil_table, self.oil_water_table.get_connate_water_saturation()
        )

    def get_critical_water_saturation(self) -> Number:
        return self.oil_water_table.get_critical_water_saturation()

    def get_maximum_water_saturation(self) -> Number:
        return self.oil_water_table.get_maximum_water_saturation()

    def get_connate_gas_saturation(self) -> Number:
        return resolve_connate_gas_saturation(
            self.gas_oil_table, self.oil_water_table.get_connate_water_saturation()
        )

    def get_maximum_gas_saturation(self) -> Number:
        return resolve_maximum_gas_saturation(
            self.gas_oil_table, self.oil_water_table.get_connate_water_saturation()
        )

    def get_mixing_inputs(self, endpoints: CellEndpoints | None) -> dict[str, typing.Any]:
        """
        Returns what the mixing rule needs besides the two-phase values: the oil relative
        permeability at connate water and the connate water and residual oil saturations. Those
        of the table, or, for cells with their own end-points, each cell's. A cell that gives no
        `KRO` keeps the table's oil relative permeability. A rule that takes an exponent also gets
        the table's, as `stone_exponent`.

        :param endpoints: End-points of the cells, or `None` for those of the table.
        :returns: Keyword arguments of the mixing rule.
        """
        if endpoints is None:
            inputs = dict(
                kr_max=self.get_oil_relperm_endpoint(),
                irreducible_water_saturation=self.get_connate_water_saturation(),
                residual_oil_saturation_water=self.get_residual_oil_saturation_water(),
                residual_oil_saturation_gas=self.get_residual_oil_saturation_gas(),
            )
        else:
            inputs = dict(
                kr_max=np.where(
                    np.isnan(endpoints.maximum_oil_relperm),
                    self.get_oil_relperm_endpoint(),
                    endpoints.maximum_oil_relperm,
                ),
                irreducible_water_saturation=endpoints.connate_water,
                residual_oil_saturation_water=endpoints.critical_oil_water,
                residual_oil_saturation_gas=endpoints.critical_oil_gas,
            )

        if getattr(self.mixing_rule, "takes_exponent", False):
            inputs["stone_exponent"] = self.stone_exponent  # type: ignore[arg-type]
        return inputs

    def reads_oil_curves_at_oil_saturation(self) -> bool:
        """Whether the mixing rule takes the two oil curves read at the cell's oil saturation."""
        return bool(getattr(self.mixing_rule, "reads_at_oil_saturation", False))

    def get_oil_curve_saturations(
        self,
        water_saturation: NumberArray[NDimension],
        gas_saturation: NumberArray[NDimension],
        endpoints: CellEndpoints | None,
    ) -> tuple[NumberArray[NDimension], NumberArray[NDimension], NumberArray[NDimension]]:
        """
        The saturations a rule that reads the oil curves at the oil saturation reads them at.

        `kro_w` is read at `Sw + Sg` (one minus the oil saturation) and `kro_g` at `Sg + Sw - swc`,
        with `Sw` held at `swc` where it is below, as there is no water to move.

        :param water_saturation: Water saturation of the cells.
        :param gas_saturation: Gas saturation of the cells.
        :param endpoints: End-points of the cells, or `None` for those of the table.
        :returns: The saturation of the oil-water curve, of the gas-oil curve, and `1.0` where the
            water saturation is above connate and `0.0` where it is not, which is where `kro_w`
            and `kro_g` move with it.
        """
        connate = (
            self.get_connate_water_saturation() if endpoints is None else endpoints.connate_water
        )
        above = np.maximum(water_saturation, connate)
        moves = (water_saturation > connate).astype(np.float64)
        return above + gas_saturation, gas_saturation + above - connate, moves  # type: ignore[return-value]

    @staticmethod
    def _normalize_saturations(
        water_saturation: NumberArray[NDimension],
        oil_saturation: NumberArray[NDimension],
        gas_saturation: NumberArray[NDimension],
        saturation_epsilon: Number | None = None,
    ) -> tuple[
        NumberArray[NDimension],
        NumberArray[NDimension],
        NumberArray[NDimension],
        NumberArray[NDimension] | None,
    ]:
        """
        Rescales cells whose saturations do not sum to one beyond the supplied
        saturation tolerance.

        Shared by `evaluate` and `derivatives` so both are taken at the same point.

        :param water_saturation: Water saturation array.
        :param oil_saturation: Oil saturation array.
        :param gas_saturation: Gas saturation array.
        :param saturation_epsilon: Saturation-normalization tolerance.
            Defaults to the `SATURATION_EPSILON` constant.
        :return: `(water_saturation, oil_saturation, gas_saturation, scale)`. `scale`
            is the per-cell factor `1 / (Sw + So + Sg)` (`1` for cells that were not
            rescaled), or `None` when nothing needed rescaling.
        """
        if saturation_epsilon is None:
            saturation_epsilon = c.SATURATION_EPSILON
        total_saturation = water_saturation + oil_saturation + gas_saturation
        needs_norm = typing.cast(
            "NumberArray[NDimension]",
            (np.abs(total_saturation - 1.0) > saturation_epsilon) & (total_saturation > 0.0),
        )
        if not np.any(needs_norm):
            return water_saturation, oil_saturation, gas_saturation, None

        water_saturation = np.where(  # type: ignore
            needs_norm, water_saturation / total_saturation, water_saturation
        )
        oil_saturation = np.where(needs_norm, oil_saturation / total_saturation, oil_saturation)  # type: ignore
        gas_saturation = np.where(needs_norm, gas_saturation / total_saturation, gas_saturation)  # type: ignore
        scale = np.where(
            needs_norm,
            1.0 / np.where(needs_norm, total_saturation, 1.0),
            1.0,
        )
        return typing.cast(
            "tuple[NumberArray[NDimension], NumberArray[NDimension], NumberArray[NDimension], NumberArray[NDimension] | None]",
            (water_saturation, oil_saturation, gas_saturation, scale),
        )

    def evaluate(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        endpoints: CellEndpoints | None = None,
        axis_buffers: TableAxisBuffers | None = None,
        **kwargs: typing.Any,
    ) -> RelativePermeabilities:
        """
        Computes relative permeabilities for water, oil, and gas.

        Each two-phase table is queried using its declared `reference_phase`:

        - `reference_phase="wetting"` - the wetting phase saturation is passed.
        - `reference_phase="non_wetting"` - the non-wetting phase saturation is passed.

        Minimum relperm `min_values` declared on the two-phase tables are applied
        automatically inside the table query methods and propagate into the
        mixing-rule inputs transparently. All returned values are cast to the
        shared `self.dtype`.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :return: `RelativePermeabilities` dict with keys `"water"`, `"oil"`, `"gas"` in `self.dtype`.
        """
        reject_unknown_keywords(kwargs, owner="ThreePhaseRelPermTable.evaluate")
        dtype = self.dtype
        sw = np.atleast_1d(water_saturation)
        so = np.atleast_1d(oil_saturation)
        sg = np.atleast_1d(gas_saturation)
        sw, so, sg = np.broadcast_arrays(sw, so, sg)
        is_scalar = (
            np.isscalar(water_saturation)
            and np.isscalar(oil_saturation)
            and np.isscalar(gas_saturation)
        )

        validate_saturation_range(sw, so, sg)

        sw, so, sg, _ = self._normalize_saturations(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_epsilon=c.SATURATION_EPSILON,
        )

        connate_water_saturation = self.get_connate_water_saturation()
        krw, kro_w = query_oil_water_system(
            self.oil_water_table, sw, endpoints=endpoints, axis_buffers=axis_buffers
        )
        krg, kro_g = query_gas_oil_system(
            self.gas_oil_table,
            sg,
            connate_water_saturation,
            endpoints=endpoints,
            axis_buffers=axis_buffers,
        )
        if self.reads_oil_curves_at_oil_saturation():
            # What the scaled reads above may share with the next read, so the values are kept
            krw, krg = np.array(krw), np.array(krg)
            oil_water_axis, gas_oil_axis, _ = self.get_oil_curve_saturations(sw, sg, endpoints)
            _, kro_w = query_oil_water_system(
                self.oil_water_table,
                oil_water_axis,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )
            _, kro_g = query_gas_oil_system(
                self.gas_oil_table,
                gas_oil_axis,
                connate_water_saturation,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )

        if self.mixing_rule is not None:
            kro = self.mixing_rule(  # type: ignore
                kro_w=kro_w,
                kro_g=kro_g,
                krw=krw,
                krg=krg,
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                **self.get_mixing_inputs(endpoints),
            )
        else:
            kro = np.minimum(kro_w, kro_g)

        # Cast mixing rule output to shared dtype
        kro = kro.astype(dtype, copy=False)  # type: ignore[attr-defined]

        if is_scalar:
            return RelativePermeabilities(
                water=dtype.type(krw.item()),  # type: ignore[attr-defined]
                oil=dtype.type(kro.item()),
                gas=dtype.type(krg.item()),  # type: ignore[attr-defined]
            )
        return RelativePermeabilities(
            water=krw.astype(dtype, copy=False),  # type: ignore[attr-defined]
            oil=kro,
            gas=krg.astype(dtype, copy=False),  # type: ignore[attr-defined]
        )

    def derivatives(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        endpoints: CellEndpoints | None = None,
        axis_buffers: TableAxisBuffers | None = None,
        **kwargs: typing.Any,
    ) -> RelativePermeabilityDerivatives:
        """
        Computes all nine partial derivatives of the three-phase relative
        permeabilities with respect to water saturation, oil saturation, and
        gas saturation.

        Returns a dictionary containing:

            dkrw_dsw, dkro_dsw, dkrg_dsw,
            dkrw_dso, dkro_dso, dkrg_dso,
            dkrw_dsg, dkro_dsg, dkrg_dsg

        Water and gas relative permeability derivatives are computed analytically
        from the slopes of the underlying two-phase lookup tables. Where a
        minimum relperm min_value is active on a two-phase table, the derivative
        returned by that table is already zeroed out in the min_value region,
        so the assembled nine-derivative Jacobian is automatically consistent
        with the min_value kr values.

        Oil relative permeability derivatives use the full extended chain rule
        through the three-phase mixing rule:

            dkro/dSalpha = (dkro/dkro_w) * (dkro_w/d_Salpha)
                         + (dkro/dkro_g) * (dkro_g/d_Salpha)
                         + (dkro/dkrw)   * (dkrw/d_Salpha)
                         + (dkro/dkrg)   * (dkrg/d_Salpha)
                         + (dkro/d_Salpha)_explicit_in_mixing_rule

        Saturations that do not sum to one are rescaled exactly as in `evaluate`. The solver
        only uses differences of these partials along `Sw + So + Sg = const` (for example
        `dkro_dsw - dkro_dso`), and along that direction the rescaling is a constant factor
        `1 / (Sw + So + Sg)`. So the partials are taken at the normalised point and multiplied
        by that factor, which makes those differences exact. Nothing changes when the
        saturations already sum to one.

        All returned values are cast to `self.dtype`.

        :param water_saturation: Water saturation (fraction, 0 to 1).
        :param oil_saturation: Oil saturation (fraction, 0 to 1).
        :param gas_saturation: Gas saturation (fraction, 0 to 1).
        :return: `RelativePermeabilityDerivatives` dictionary with all values in `self.dtype`.
        """
        reject_unknown_keywords(kwargs, owner="ThreePhaseRelPermTable.derivatives")
        dtype = self.dtype
        is_scalar = (
            np.isscalar(water_saturation)
            and np.isscalar(oil_saturation)
            and np.isscalar(gas_saturation)
        )
        sw = np.atleast_1d(water_saturation)
        so = np.atleast_1d(oil_saturation)
        sg = np.atleast_1d(gas_saturation)
        sw, so, sg = np.broadcast_arrays(sw, so, sg)
        validate_saturation_range(sw, so, sg)
        sw, so, sg, normalization_scale = self._normalize_saturations(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_epsilon=c.SATURATION_EPSILON,
        )
        zeros = np.zeros(sw.shape, dtype=dtype)

        oil_water_table = self.oil_water_table
        gas_oil_table = self.gas_oil_table
        connate_water_saturation = self.get_connate_water_saturation()

        # krw and kro_w depend on Sw only. krg and kro_g depend on Sg only.
        dkrw_dsw, dkro_w_dsw = query_oil_water_system(
            oil_water_table, sw, derivative=True, endpoints=endpoints, axis_buffers=axis_buffers
        )
        dkrw_dso, dkrw_dsg = zeros.copy(), zeros.copy()
        dkro_w_dso, dkro_w_dsg = zeros.copy(), zeros.copy()
        dkrg_dsg, dkro_g_dsg = query_gas_oil_system(
            gas_oil_table,
            sg,
            connate_water_saturation,
            derivative=True,
            endpoints=endpoints,
            axis_buffers=axis_buffers,
        )
        dkrg_dsw, dkrg_dso = zeros.copy(), zeros.copy()
        dkro_g_dsw, dkro_g_dso = zeros.copy(), zeros.copy()

        # Forward two-phase kr values for mixing rule
        krw, kro_w = query_oil_water_system(
            oil_water_table, sw, endpoints=endpoints, axis_buffers=axis_buffers
        )
        krg, kro_g = query_gas_oil_system(
            gas_oil_table,
            sg,
            connate_water_saturation,
            endpoints=endpoints,
            axis_buffers=axis_buffers,
        )

        if self.reads_oil_curves_at_oil_saturation():
            # The oil curves are read at the oil saturation, where they move with both `Sw`
            # and `Sg` by their own slope
            dkrw_dsw, dkrg_dsg = np.array(dkrw_dsw), np.array(dkrg_dsg)
            krw, krg = np.array(krw), np.array(krg)
            oil_water_axis, gas_oil_axis, moves = self.get_oil_curve_saturations(sw, sg, endpoints)
            _, dkro_w_dsw = query_oil_water_system(
                oil_water_table,
                oil_water_axis,
                derivative=True,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )
            _, dkro_g_dsg = query_gas_oil_system(
                gas_oil_table,
                gas_oil_axis,
                connate_water_saturation,
                derivative=True,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )
            _, kro_w = query_oil_water_system(
                oil_water_table, oil_water_axis, endpoints=endpoints, axis_buffers=axis_buffers
            )
            _, kro_g = query_gas_oil_system(
                gas_oil_table,
                gas_oil_axis,
                connate_water_saturation,
                endpoints=endpoints,
                axis_buffers=axis_buffers,
            )
            dkro_w_dsg = np.array(dkro_w_dsw)
            dkro_g_dsw = np.array(dkro_g_dsg) * moves
            dkro_w_dsw = dkro_w_dsg * moves

        # Mixing rule partial derivatives
        mixing_rule = typing.cast("MixingRule | None", self.mixing_rule)
        if mixing_rule is None:
            # Strict on one side so a tie (e.g. both zero below the residual oil) is
            # not double counted
            dkro_dkro_w = np.where(kro_w <= kro_g, 1.0, 0.0)
            dkro_dkro_g = np.where(kro_g < kro_w, 1.0, 0.0)
            dkro_dkrw = zeros.copy()
            dkro_dkrg = zeros.copy()
            dkro_dsw_explicit = zeros.copy()
            dkro_dso_explicit = zeros.copy()
            dkro_dsg_explicit = zeros.copy()
        else:
            derivatives = get_mixing_rule_partial_derivatives(
                rule=mixing_rule,  # type: ignore[arg-type]
                kro_w=kro_w,
                kro_g=kro_g,
                krw=krw,
                krg=krg,
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                **self.get_mixing_inputs(endpoints),
                epsilon=c.FINITE_DIFFERENCE_EPSILON,
            )
            dkro_dkro_w = derivatives["dkro_dkro_w"]
            dkro_dkro_g = derivatives["dkro_dkro_g"]
            dkro_dkrw = derivatives["dkro_dkrw"]
            dkro_dkrg = derivatives["dkro_dkrg"]
            dkro_dsw_explicit = derivatives["dkro_dsw_explicit"]
            dkro_dso_explicit = derivatives["dkro_dso_explicit"]
            dkro_dsg_explicit = derivatives["dkro_dsg_explicit"]

        # Extended chain rule - cast all results to shared dtype
        dkro_dsw = (
            dkro_dkro_w * dkro_w_dsw
            + dkro_dkro_g * dkro_g_dsw
            + dkro_dkrw * dkrw_dsw
            + dkro_dkrg * dkrg_dsw
            + dkro_dsw_explicit
        ).astype(dtype, copy=False)  # type: ignore[attr-defined]
        dkro_dso = (
            dkro_dkro_w * dkro_w_dso
            + dkro_dkro_g * dkro_g_dso
            + dkro_dkrw * dkrw_dso
            + dkro_dkrg * dkrg_dso
            + dkro_dso_explicit
        ).astype(dtype, copy=False)  # type: ignore[attr-defined]
        dkro_dsg = (
            dkro_dkro_w * dkro_w_dsg
            + dkro_dkro_g * dkro_g_dsg
            + dkro_dkrw * dkrw_dsg
            + dkro_dkrg * dkrg_dsg
            + dkro_dsg_explicit
        ).astype(dtype, copy=False)  # type: ignore[attr-defined]

        results = (
            dkrw_dsw.astype(dtype, copy=False),  # type: ignore[attr-defined]
            dkro_dsw,
            dkrg_dsw.astype(dtype, copy=False),  # type: ignore[attr-defined]
            dkrw_dso.astype(dtype, copy=False),  # type: ignore[attr-defined]
            dkro_dso,
            dkrg_dso.astype(dtype, copy=False),  # type: ignore[attr-defined]
            dkrw_dsg.astype(dtype, copy=False),  # type: ignore[attr-defined]
            dkro_dsg,
            dkrg_dsg.astype(dtype, copy=False),  # type: ignore[attr-defined]
        )

        if normalization_scale is not None:
            results = tuple(
                (row * normalization_scale).astype(dtype, copy=False) for row in results
            )

        if is_scalar:
            results = tuple(dtype.type(row.item()) for row in results)  # type: ignore
            return RelativePermeabilityDerivatives(
                dkrw_dsw=results[0],
                dkro_dsw=results[1],
                dkrg_dsw=results[2],
                dkrw_dso=results[3],
                dkro_dso=results[4],
                dkrg_dso=results[5],
                dkrw_dsg=results[6],
                dkro_dsg=results[7],
                dkrg_dsg=results[8],
            )

        return RelativePermeabilityDerivatives(
            dkrw_dsw=results[0],
            dkro_dsw=results[1],
            dkrg_dsw=results[2],
            dkrw_dso=results[3],
            dkro_dso=results[4],
            dkrg_dso=results[5],
            dkrw_dsg=results[6],
            dkro_dsg=results[7],
            dkrg_dsg=results[8],
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        satnum: Integer = 1,
        *,
        mixing_rule: MixingRule | str | None = None,
        keyword_family: typing.Literal["first", "second", "auto"] = "auto",
        number_of_base_points: int = 200,
        number_of_endpoint_extra_points: int = 30,
        spacing: Spacing = "cosine",
        curve_interpolation: CurveInterpolation = DEFAULT_CURVE_INTERPOLATION,
        minimum_wetting_relperm: MinimumRelPerm = None,
        minimum_non_wetting_relperm: MinimumRelPerm = None,
        stone_exponent: Number = 1.0,
    ) -> "ThreePhaseRelPermTable":
        """
        Builds a `ThreePhaseRelPermTable` for one saturation region from a `DeckFile`.

        Detects which saturation-function keyword family is present and
        builds the oil-water and gas-oil two-phase sub-tables automatically:

        **First family** (detected when `SWOF` or `SGOF` is present):

        `SWOF` supplies the oil-water system `(sw, krw, krow)`.
        `SGOF` supplies the gas-oil system `(sg, krg, krog)`.

        Both keywords must be present for a three-phase table. If only one
        is found a warning is issued and a `TwoPhaseRelPermTable` should be
        used instead.

        **Second family** (detected when `SWFN` or `SGFN` is present):

        `SWFN` + `SOF3` supplies the oil-water system.
        `SGFN` + `SOF3` supplies the gas-oil system.

        `SOF3` must be present and provide both `krow` and `krog` columns.
        Falls back to `SOF2` for the oil-water krow column with a warning.

        **`auto` detection** (default):

        Checks for `SWOF`/`SGOF` first (first family), then `SWFN`/`SGFN`
        (second family). Raises `ValidationError` when neither is found.

        When the deck does not contain enough keywords for a full three-phase
        table (e.g. only `SWOF` without `SGOF`), a warning is emitted
        explaining which keyword is missing and how to build a two-phase table
        instead.

        :param deck_file: Parsed `DeckFile` containing `PROPS`-section keywords.
        :param satnum: 1-based saturation region number (default region = 1).
            Region index is given as `region_index = max(satnum - 1, 0)`.
        :param mixing_rule: Three-phase oil mixing rule (name or callable).
        :param stone_exponent: The exponent of the mixing rule when it takes one, the region's
            `STONE1EX`.
            `None` falls back to `min(kro_w, kro_g)`.
        :param keyword_family: `"first"`, `"second"`, or `"auto"` (default).
        :param number_of_base_points: Passed to PCHIP grid scaling.
        :param number_of_endpoint_extra_points: Passed to PCHIP endpoint enrichment.
        :param spacing: Grid spacing mode for PCHIP scaling.
        :param curve_interpolation: How the curves are interpolated between the table's points.
        :param minimum_wetting_relperm: Min-value sentinel for wetting phase kr in
            both sub-tables.
        :param minimum_non_wetting_relperm: Min-value sentinel for non-wetting phase kr
            in both sub-tables.
        :returns: `ThreePhaseRelPermTable` for the specified region.
        :raises ValidationError: When required keywords are missing.
        """
        shared_kwargs: dict[str, typing.Any] = dict(
            satnum=satnum,
            number_of_base_points=number_of_base_points,
            number_of_endpoint_extra_points=number_of_endpoint_extra_points,
            spacing=spacing,
            curve_interpolation=curve_interpolation,
            minimum_wetting_relperm=minimum_wetting_relperm,
            minimum_non_wetting_relperm=minimum_non_wetting_relperm,
        )

        systems = detect_saturation_systems(deck_file, satnum, keyword_family)
        family = systems.family
        has_oil_water_table = systems.oil_water
        has_gas_oil_table = systems.gas_oil
        found = ", ".join(f"`{keyword}`" for keyword in systems.keywords_present) or "none"

        if not has_oil_water_table:
            oil_water_keyword = "`SWOF`" if family == "first" else "`SWFN` + `SOF3`/`SOF2`"
            warnings.warn(
                f"Oil-water keyword(s) {oil_water_keyword} not found for `SATNUM` "
                f"{satnum}. Cannot build a three-phase table. "
                "Use `TwoPhaseRelPermTable.from_deck(..., system='gas_oil')` "
                "to build a gas-oil only table.",
                UserWarning,
                stacklevel=2,
            )
            raise ValidationError(
                f"Oil-water keyword(s) {oil_water_keyword} required for {cls.__name__} "
                f"not found at SATNUM {satnum} (keyword family {family!r}; the deck has "
                f"{found} for this region). Pass `allow_two_phase=True` to "
                "`SatFunc.from_deck` to build a two-phase table instead."
            )

        if not has_gas_oil_table:
            gas_oil_keyword = "`SGOF`" if family == "first" else "`SGFN` + `SOF3`"
            warnings.warn(
                f"Gas-oil keyword(s) {gas_oil_keyword} not found for `SATNUM` "
                f"{satnum}. Cannot build a three-phase table. "
                "Use `TwoPhaseRelPermTable.from_deck(..., system='oil_water')` "
                "to build an oil-water only table.",
                UserWarning,
                stacklevel=2,
            )
            raise ValidationError(
                f"Gas-oil keyword(s) {gas_oil_keyword} required for {cls.__name__} "
                f"not found at `SATNUM` {satnum} (keyword family {family!r}; the deck has "
                f"{found} for this region). Pass `allow_two_phase=True` to "
                "`SatFunc.from_deck` to build a two-phase table instead."
            )

        oil_water_table = TwoPhaseRelPermTable.from_deck(
            deck_file=deck_file,
            system="oil_water",
            keyword_family=family,
            **shared_kwargs,
        )
        gas_oil_table = TwoPhaseRelPermTable.from_deck(
            deck_file=deck_file,
            system="gas_oil",
            keyword_family=family,
            **shared_kwargs,
        )
        return cls(
            oil_water_table=oil_water_table,
            gas_oil_table=gas_oil_table,
            mixing_rule=mixing_rule,
            stone_exponent=stone_exponent,
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the oil-water and gas-oil tables.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        with report.scope(label="oil-water table"):
            self.oil_water_table.validate(report=report)

        with report.scope(label="gas-oil table"):
            self.gas_oil_table.validate(report=report)
