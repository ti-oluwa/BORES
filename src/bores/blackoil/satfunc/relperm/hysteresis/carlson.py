"""
Carlson (1981) scanning curves for the non-wetting phases.

The non-wetting phase is the only one that scans. Drainage follows the drainage curve. After a
reversal at the saturation `s_hst` the scanning curve is the imbibition curve translated along the
saturation axis by `Δ`, chosen so that the translated curve passes through the reversal point:

    kr_imb(s_hst + Δ) = kr_drain(s_hst),        kr_scan(s) = kr_imb(s + Δ)

The scanning curve is retraced when the saturation rises again, and the drainage curve is rejoined at
`s_hst`. Every scanning curve is the same imbibition curve, only shifted, so scanning curves are
parallel. The trapped saturation is where the translated curve reaches zero, so it needs no separate
trapping model.

- Carlson, F.M. (1981). "Simulation of Relative Permeability Hysteresis to the Non-Wetting Phase".
  SPE 10157.
- Rasmussen, A.F. et al. (2021). "The Open Porous Media Flow Reservoir Simulator", Computers &
  Mathematics with Applications 81, section 2.1.5, which describes the same translation.
"""

import typing

import attrs
import numba
import numpy as np

from bores.blackoil.satfunc.relperm.hysteresis.base import (
    BoundingCurves,
    HysteresisRelPermTable,
    ScaledFrame,
    get_imbibition_kwargs,
    query_gas_oil_curves,
    query_oil_water_curves,
)
from bores.blackoil.satfunc.relperm.scaled import (
    gas_oil_table_points,
    make_table_curve,
    read_table,
)
from bores.blackoil.satfunc.relperm.tables import (
    RelativePermeabilityTable,
    ThreePhaseRelPermTable,
    TwoPhaseRelPermTable,
)
from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers, TableCurve
from bores.blackoil.satfunc.utils import element_at
from bores.errors import ValidationError
from bores.types import (
    Boolean,
    BooleanArray,
    FloatArray,
    FluidPhase,
    Integer,
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    RelativePermeabilities,
    RelativePermeabilityDerivatives,
)

__all__ = [
    "CarlsonRelPermTable",
    "ImbibitionEnvelope",
    "apply_translation_shift",
    "apply_translation_shift_parallel",
    "compute_scaled_translation_shift",
    "translate_scanning_saturation",
]

SHIFT_CURVE_POINTS = 513
"""Points on the saturation axis at which the translation `Δ` is tabulated, once per table."""


@numba.njit(cache=True, error_model="numpy")
def translate_scanning_saturation(
    size: Integer,
    saturation: NumberArray[OneDimension],
    reversal_saturation: NumberArray[OneDimension],
    shift_axis: NumberArray[OneDimension],
    shift: NumberArray[OneDimension],
    vertical_scale: NumberArray[OneDimension],
    reflect: Boolean,
    out_saturation: NumberArray[OneDimension],
    out_vertical_scale: NumberArray[OneDimension],
) -> None:
    """
    Returns saturation at which to read the imbibition curve for each cell, and the factor that keeps the
    scanning curve on the drainage curve at the reversal.

    The translation `Δ` and the vertical factor are read off their tabulated curves by linear
    interpolation at the cell's reversal saturation, in one pass and without intermediate arrays.
    A reversal outside the tabulated axis takes the nearest tabulated value.

    The non-wetting phase scans along its own saturation, which is the saturation given for gas.
    Oil in a water-wet system scans along its own saturation too, `1 - s` of the water saturation
    that is given, so `reflect` maps the water saturation and its minimum onto the oil axis, and
    the translated oil saturation back onto water.

    :param size: Number of cells.
    :param saturation: Each cell's saturation.
    :param reversal_saturation: Each cell's reversal saturation: the peak of a non-wetting phase,
        or the minimum water saturation when `reflect` is set. May be one shared value.
    :param shift_axis: Ascending saturations of the scanning phase at which the curves are
        tabulated.
    :param shift: Translation `Δ` of the scanning phase at each tabulated saturation.
    :param vertical_scale: Factor on the imbibition curve at each tabulated saturation, 1 where
        the translated curve reaches the drainage value by itself.
    :param reflect: Whether the scanning phase is the complement of the saturation given.
    :param out_saturation: Receives the saturation to read the imbibition curve at.
    :param out_vertical_scale: Receives the factor to multiply the imbibition values and slopes by.
    """
    last = shift_axis.size - 1
    for i in range(size):
        reversal = (
            reversal_saturation[i] if reversal_saturation.size > 1 else reversal_saturation[0]
        )
        current = saturation[i] if saturation.size > 1 else saturation[0]
        if reflect:
            reversal = 1.0 - reversal
        if reversal <= shift_axis[0]:
            delta = shift[0]
            factor = vertical_scale[0]
        elif reversal >= shift_axis[last]:
            delta = shift[last]
            factor = vertical_scale[last]
        else:
            upper = np.searchsorted(shift_axis, reversal)
            lower = upper - 1
            fraction = (reversal - shift_axis[lower]) / (shift_axis[upper] - shift_axis[lower])
            delta = shift[lower] + fraction * (shift[upper] - shift[lower])
            factor = vertical_scale[lower] + fraction * (
                vertical_scale[upper] - vertical_scale[lower]
            )
        translated = 1.0 - ((1.0 - current) + delta) if reflect else current + delta
        # A shift can carry a saturation a rounding error past an end, where no table is read
        out_saturation[i] = min(max(translated, 0.0), 1.0)
        out_vertical_scale[i] = factor


class ImbibitionEnvelope(typing.NamedTuple):
    """
    Where a table's imbibition curve of a non-wetting phase first reaches each value, in the
    phase's own saturation and the table's frame, so the curve can be inverted.
    """

    curve: TableCurve
    """Where the curve starts, bends and ends in the table, and its values there."""

    levels: FloatArray[OneDimension]
    """The values the curve rises through, ascending and distinct."""

    saturation: FloatArray[OneDimension]
    """The saturation at which the curve first reaches each of `levels`."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def interpolate_ascending(
    value: Number, levels: FloatArray[OneDimension], points: FloatArray[OneDimension]
) -> Number:
    """Interpolates `points` linearly over ascending `levels`, holding the end values beyond them."""
    last = levels.size - 1
    if value <= levels[0]:
        return points[0]
    if value >= levels[last]:
        return points[last]
    upper = np.searchsorted(levels, value)
    lower = upper - 1
    fraction = (value - levels[lower]) / (levels[upper] - levels[lower])
    return points[lower] + fraction * (points[upper] - points[lower])


@numba.njit(cache=True, error_model="numpy")
def compute_scaled_translation_shift(
    size: Integer,
    curve: Integer,
    reversal_saturation: NumberArray[OneDimension],
    reversal_relperm: NumberArray[OneDimension],
    reflect: Boolean,
    endpoints: CellEndpoints,
    table_low: Number,
    table_middle: Number,
    table_high: Number,
    table_middle_value: Number,
    table_maximum: Number,
    levels: FloatArray[OneDimension],
    level_saturation: FloatArray[OneDimension],
    epsilon: Number,
    out_shift: NumberArray[OneDimension],
    out_vertical_scale: NumberArray[OneDimension],
) -> None:
    """
    Finds how far each cell's saturation is translated along its own imbibition curve, scaled to the cell's
    imbibition end-points, so the translated curve passes through the drainage value at the
    reversal, as `translate_scanning_saturation` does for the table's own curves.

    The translation `Δ` solves `kr_imb(s_hst + Δ) = kr_drn(s_hst)` with both curves the cell's.
    The drainage value at the reversal is given. It is taken off the cell's height scaling to a
    value of the table, the table's imbibition curve is inverted at it through `levels`, and the
    saturation found is mapped back from the table's range onto the cell's. Where the drainage
    value is above the most the cell's imbibition curve reaches, the curve's top is put at the
    reversal and lifted onto the drainage value by the factor returned.

    :param size: Number of cells.
    :param curve: `scaling_common.GAS_RELPERM`, or `scaling_common.OIL_WATER_RELPERM` for oil scanning over water.
    :param reversal_saturation: Each cell's peak gas, or minimum water, saturation.
    :param reversal_relperm: The non-wetting phase's drainage relative permeability at the
        reversal, scaled to the cell.
    :param reflect: Whether the scanning phase is the complement of the saturation given.
    :param endpoints: The cells' imbibition end-points.
    :param table_low: Where the table's imbibition curve starts, in the phase's saturation.
    :param table_middle: Its middle point.
    :param table_high: Where it ends.
    :param table_middle_value: Its value at the middle point.
    :param table_maximum: Its value at the end.
    :param levels: The values the table's curve rises through, ascending.
    :param level_saturation: Where it first reaches each of `levels`.
    :param epsilon: The width at or below which a saturation range counts as having none.
    :param out_shift: Receives the translation `reached - reversal`, in the scanning phase's
        saturation, which a cell's saturation is moved by (see `apply_translation_shift`).
    :param out_vertical_scale: Receives the factor to multiply its values and slopes by.
    """
    top = levels[levels.size - 1]
    for i in range(size):
        reversal = element_at(array=reversal_saturation, index=i)
        if reflect:
            reversal = 1.0 - reversal
        target = reversal_relperm[i]

        if curve == scaling_common.GAS_RELPERM:
            maximum = element_at(array=endpoints.maximum_gas_relperm, index=i)
            middle = element_at(array=endpoints.gas_relperm_at_critical_oil, index=i)
        else:
            maximum = element_at(array=endpoints.maximum_oil_relperm, index=i)
            middle = element_at(array=endpoints.oil_relperm_at_critical_water, index=i)
        end_value = table_maximum if np.isnan(maximum) else maximum

        # The cell's curve is the table's scaled in height, so the top and the value sought are
        # carried between the two through that scaling, segment by segment.
        three_point = not np.isnan(middle) and table_middle_value > 0.0
        two_point = (
            not three_point
            and not (np.isnan(maximum) and np.isnan(middle))
            and table_maximum > 0.0
        )
        if three_point:
            upper_span = table_maximum - table_middle_value
            upper_factor = (end_value - middle) / upper_span if upper_span != 0.0 else 1.0
            if top <= table_middle_value:
                top_value = top * middle / table_middle_value
            else:
                top_value = middle + (top - table_middle_value) * upper_factor
            if target <= middle:
                table_value = target * table_middle_value / middle if middle > 0.0 else 0.0
            elif upper_factor != 0.0:
                table_value = table_middle_value + (target - middle) / upper_factor
            else:
                table_value = top
        elif two_point:
            factor = end_value / table_maximum
            top_value = top * factor
            table_value = target / factor if factor > 0.0 else top
        else:
            top_value = top
            table_value = target

        vertical_scale = 1.0
        if top_value > 0.0 and target > top_value:
            vertical_scale = target / top_value
            table_value = top
        table_saturation = interpolate_ascending(
            value=table_value, levels=levels, points=level_saturation
        )

        low, cell_middle, high, _ = scaling_common.get_curve_points(
            curve=curve, endpoints=endpoints, index=i
        )
        reached = scaling_common.unmap_saturation(
            table_saturation=table_saturation,
            low=low,
            middle=cell_middle,
            high=high,
            table_low=table_low,
            table_middle=table_middle,
            table_high=table_high,
            three_point=endpoints.three_point,
            epsilon=epsilon,
        )
        out_shift[i] = reached - reversal
        out_vertical_scale[i] = vertical_scale


@numba.njit(cache=True, inline="always", error_model="numpy")
def translate_cell(saturation: Number, shift: Number, reflect: Boolean) -> Number:
    """Moves one cell's saturation by its translation, and keeps it in `[0, 1]`."""
    current = 1.0 - saturation if reflect else saturation
    translated = current + shift
    return min(max(1.0 - translated if reflect else translated, 0.0), 1.0)


@numba.njit(cache=True, error_model="numpy")
def apply_translation_shift(
    size: Integer,
    saturation: NumberArray[OneDimension],
    shift: NumberArray[OneDimension],
    reflect: Boolean,
    out_saturation: NumberArray[OneDimension],
) -> None:
    """Moves each cell's saturation by its translation, on one thread."""
    for i in range(size):
        out_saturation[i] = translate_cell(
            saturation=element_at(array=saturation, index=i), shift=shift[i], reflect=reflect
        )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def apply_translation_shift_parallel(
    size: Integer,
    saturation: NumberArray[OneDimension],
    shift: NumberArray[OneDimension],
    reflect: Boolean,
    out_saturation: NumberArray[OneDimension],
) -> None:
    """Moves each cell's saturation by its translation, across the threads."""
    for i in numba.prange(size):
        out_saturation[i] = translate_cell(
            saturation=element_at(array=saturation, index=i), shift=shift[i], reflect=reflect
        )


def tabulate_translation(
    *,
    axis: NumberArray[OneDimension],
    drainage_values: NumberArray[OneDimension],
    imbibition_values: NumberArray[OneDimension],
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Tabulates the translation `Δ(s_hst)` from `kr_imb(s_hst + Δ) = kr_drain(s_hst)` along `axis`,
    and the vertical factor that makes the scanning curve meet the drainage curve when the
    imbibition curve cannot reach it.

    The imbibition curve is inverted by interpolation. Where the drainage value is above the most
    the imbibition curve ever reaches, the translation puts the curve's top at the reversal
    saturation, and the factor `kr_drain(s_hst) / max(kr_imb)` lifts that top onto the drainage
    value, so the scanning curve starts on the drainage curve instead of below it. Everywhere else
    the factor is exactly 1.

    :param axis: Ascending saturations, from zero to the largest the system reaches.
    :param drainage_values: Drainage relative permeability along `axis`.
    :param imbibition_values: Imbibition relative permeability along `axis`.
    :returns: The translation and the vertical factor at every point of `axis`.
    """
    rising = np.maximum.accumulate(np.asarray(imbibition_values, dtype=np.float64))
    levels, first = np.unique(rising, return_index=True)
    drainage = np.asarray(drainage_values, dtype=np.float64)
    inverse = np.interp(drainage, levels, np.asarray(axis)[first])
    shift = inverse - np.asarray(axis, dtype=np.float64)
    top = float(levels[-1])
    factor = np.ones_like(drainage)
    if top > 0.0:
        unreachable = drainage > top
        factor[unreachable] = drainage[unreachable] / top
    return (
        typing.cast("NumberArray[OneDimension]", shift),
        typing.cast("NumberArray[OneDimension]", factor),
    )


def get_two_phase_table(table: RelativePermeabilityTable, *, gas: Boolean) -> TwoPhaseRelPermTable:
    """
    Returns the two-phase table a tabulated table reads one system from.

    :param table: A two-phase table, or a three-phase one.
    :param gas: Whether the gas-oil system is wanted, rather than the oil-water one.
    :returns: The two-phase table.
    """
    if isinstance(table, ThreePhaseRelPermTable):
        return typing.cast(
            TwoPhaseRelPermTable, table.gas_oil_table if gas else table.oil_water_table
        )
    return typing.cast(TwoPhaseRelPermTable, table)


@attrs.frozen(slots=True)
class CarlsonRelPermTable(HysteresisRelPermTable):
    """
    Carlson relative permeability hysteresis for the non-wetting phases: gas in the gas-oil system,
    and oil in the oil-water system when water is the wetting phase.

    A non-wetting phase follows its drainage curve while its saturation rises and, once it falls
    from a peak, the imbibition curve translated to pass through the reversal point (see the
    module notes). Gas peaks at its historical maximum saturation, oil at `1` minus the historical
    minimum water saturation, so the saturation history must carry both. The wetting phases
    follow their drainage curves, or their imbibition curves when `wetting_phase_uses_imbibition`
    is set. The three-phase mixing rule then combines the curves exactly as it does for the
    Killough model.

    The translation is tabulated once, when the table is built, from the two curves, so a
    timestep only reads it. Land trapping is not used: the trapped saturation is where the
    translated curve reaches zero.

    The translated curve can pass through the reversal point only if the imbibition curve reaches
    the drainage value there. Where it tops out lower, the scanning curve is lifted by the factor
    that puts its top on the drainage value, so it still starts on the drainage curve and kr is
    continuous at the reversal.

    The saturation history is passed as keyword arguments, as for the Killough model. A system
    without history, or without an imbibition table, stays on its drainage curves. Oil in an
    oil-wet system is not supported: that needs water as the scanning phase of the oil-water
    system, so an oil-water imbibition table is rejected there unless it only serves the wetting
    phase.
    """

    supports_oil_saturation_rules: typing.ClassVar[bool] = True
    """`eclipse_rule` reads the oil curves at the oil saturation here."""

    wetting_phase_uses_imbibition: Boolean = False
    """
    Whether the wetting phase takes its imbibition curve rather than its drainage curve, as
    `EHYSTR` codes 1 and 3 ask. It applies to water in the oil-water system and to oil in the
    gas-oil system.
    """

    gas_shift_axis: NumberArray[OneDimension] = attrs.field(init=False, repr=False, eq=False)
    """Gas saturations at which the translation of the gas imbibition curve is tabulated."""

    gas_shift: NumberArray[OneDimension] = attrs.field(init=False, repr=False, eq=False)
    """Translation `Δ` of the gas imbibition curve at each of `gas_shift_axis`."""

    gas_scale: NumberArray[OneDimension] = attrs.field(init=False, repr=False, eq=False)
    """Vertical factor of the gas imbibition curve at each of `gas_shift_axis`."""

    oil_shift_axis: NumberArray[OneDimension] = attrs.field(init=False, repr=False, eq=False)
    """Oil saturations at which the translation of the oil-water imbibition curve is tabulated."""

    oil_shift: NumberArray[OneDimension] = attrs.field(init=False, repr=False, eq=False)
    """Translation `Δ` of the oil-water imbibition curve at each of `oil_shift_axis`."""

    oil_scale: NumberArray[OneDimension] = attrs.field(init=False, repr=False, eq=False)
    """Vertical factor of the oil-water imbibition curve at each of `oil_shift_axis`."""

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if (
            self.oil_water_imbibition_table is not None
            and not self.wetting_phase_uses_imbibition
            and self.get_oil_water_wetting_phase() != FluidPhase.WATER
        ):
            raise ValidationError(
                "Carlson scanning of water as the non-wetting phase of an oil-wet oil-water "
                "system is not supported. Give no `oil_water_imbibition_table`, or set "
                "`wetting_phase_uses_imbibition` so that it serves the wetting phase."
            )

        for prefix, tabulated in (
            ("gas", self._tabulate_gas_translation()),
            ("oil", self._tabulate_oil_translation()),
        ):
            axis, shift, scale = tabulated
            object.__setattr__(self, f"{prefix}_shift_axis", axis)
            object.__setattr__(self, f"{prefix}_shift", shift)
            object.__setattr__(self, f"{prefix}_scale", scale)

    @staticmethod
    def _no_translation() -> tuple[
        NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]
    ]:
        """Returns the translation of a phase that does not scan: none, at either end of its axis."""
        return (
            typing.cast("NumberArray[OneDimension]", np.array([0.0, 1.0])),
            typing.cast("NumberArray[OneDimension]", np.zeros(2)),
            typing.cast("NumberArray[OneDimension]", np.ones(2)),
        )

    def _tabulate_gas_translation(
        self,
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
        """Tabulates the translation of the gas imbibition curve, or none when there is none."""
        imbibition_table = self.gas_oil_imbibition_table
        if imbibition_table is None or self.get_gas_oil_wetting_phase() == FluidPhase.GAS:
            return self._no_translation()

        connate_water = self.get_connate_water_saturation()
        axis = typing.cast(
            "NumberArray[OneDimension]", np.linspace(0.0, 1.0 - connate_water, SHIFT_CURVE_POINTS)
        )
        arguments = dict(
            water_saturation=np.full_like(axis, connate_water),
            oil_saturation=np.maximum(1.0 - connate_water - axis, 0.0),
            gas_saturation=axis,
            connate_water_saturation=connate_water,
            with_derivatives=False,
        )
        _, drainage_krg, _, _ = query_gas_oil_curves(
            table=self.gas_oil_drainage_table,
            **arguments,  # type: ignore[arg-type]
        )
        _, imbibition_krg, _, _ = query_gas_oil_curves(table=imbibition_table, **arguments)  # type: ignore[arg-type]
        shift, scale = tabulate_translation(
            axis=axis,
            drainage_values=typing.cast("NumberArray[OneDimension]", np.asarray(drainage_krg)),
            imbibition_values=typing.cast("NumberArray[OneDimension]", np.asarray(imbibition_krg)),
        )
        return axis, shift, scale

    def _tabulate_oil_translation(
        self,
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        Tabulates the translation of the oil-water imbibition curve along the oil saturation, or
        none when oil is not the non-wetting phase or there is no imbibition curve.
        """
        imbibition_table = self.oil_water_imbibition_table
        if imbibition_table is None or self.get_oil_water_wetting_phase() != FluidPhase.WATER:
            return self._no_translation()

        connate_water = self.get_connate_water_saturation()
        axis = typing.cast(
            "NumberArray[OneDimension]", np.linspace(0.0, 1.0 - connate_water, SHIFT_CURVE_POINTS)
        )
        arguments = dict(
            water_saturation=1.0 - axis,
            oil_saturation=axis,
            gas_saturation=np.zeros_like(axis),
            with_derivatives=False,
        )
        _, drainage_kro, _, _ = query_oil_water_curves(
            table=self.oil_water_drainage_table,
            **arguments,  # type: ignore[arg-type]
        )
        _, imbibition_kro, _, _ = query_oil_water_curves(table=imbibition_table, **arguments)  # type: ignore[arg-type]
        shift, scale = tabulate_translation(
            axis=axis,
            drainage_values=typing.cast("NumberArray[OneDimension]", np.asarray(drainage_kro)),
            imbibition_values=typing.cast("NumberArray[OneDimension]", np.asarray(imbibition_kro)),
        )
        return axis, shift, scale

    def get_imbibition_envelope(self, *, gas: Boolean) -> ImbibitionEnvelope:
        """
        Returns where the imbibition table's curve of a non-wetting phase first reaches each
        value, in the phase's own saturation and the table's frame, worked out once.

        :param gas: The gas curve of the gas-oil table if set, else the oil curve of the
            oil-water table.
        :returns: The envelope, with the curve's start, middle and end points in the table.
        """

        def build() -> ImbibitionEnvelope:
            if gas:
                table = get_two_phase_table(
                    table=typing.cast(RelativePermeabilityTable, self.gas_oil_imbibition_table),
                    gas=True,
                )
                connate_water = self.get_table_connate_water(gas_oil_table=True)
                critical_gas, maximum_gas, _, critical_oil = gas_oil_table_points(
                    table=table, connate_water=connate_water
                )
                curve = make_table_curve(
                    table=table,
                    phase=FluidPhase.GAS,
                    low=critical_gas,
                    middle=1.0 - critical_oil - connate_water,
                    high=maximum_gas,
                    complement=1.0 - connate_water,
                )
                phase = FluidPhase.GAS
            else:
                table = get_two_phase_table(
                    table=typing.cast(RelativePermeabilityTable, self.oil_water_imbibition_table),
                    gas=False,
                )
                connate_water = table.get_connate_water_saturation()
                curve = make_table_curve(
                    table=table,
                    phase=FluidPhase.OIL,
                    low=table.get_residual_oil_saturation_water(),
                    middle=1.0 - table.get_critical_water_saturation(),
                    high=1.0 - connate_water,
                    complement=1.0,
                )
                phase = FluidPhase.OIL

            own = np.linspace(0.0, 1.0 - connate_water, SHIFT_CURVE_POINTS)
            axis = own if curve.axis_is_own else curve.complement - own
            rising = np.maximum.accumulate(read_table(table, phase, axis, derivative=False))  # type: ignore[arg-type]
            levels, first = np.unique(rising, return_index=True)
            return ImbibitionEnvelope(
                curve=curve,
                levels=typing.cast("FloatArray[OneDimension]", levels.astype(np.float64)),
                saturation=typing.cast("FloatArray[OneDimension]", own[first]),
            )

        return self.remember(
            key="carlson_gas_envelope" if gas else "carlson_oil_envelope",
            frame=None,
            build=build,
        )

    def get_table_connate_water(self, *, gas_oil_table: Boolean) -> Number:
        """
        Returns the connate water the imbibition table of a system is read at, which places a
        gas-oil table indexed by oil.

        :param gas_oil_table: The gas-oil table's if set, else the oil-water table's.
        :returns: Its connate water saturation.
        """
        table = self.gas_oil_imbibition_table if gas_oil_table else self.oil_water_imbibition_table
        if isinstance(table, ThreePhaseRelPermTable) or not gas_oil_table:
            return typing.cast(RelativePermeabilityTable, table).get_connate_water_saturation()
        return self.get_connate_water_saturation()

    def translate_scaled(
        self,
        *,
        frame: ScaledFrame,
        size: Integer,
        saturation: NumberArray[OneDimension],
        reversal_saturation: NumberArray[OneDimension],
        gas: Boolean,
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        Returns the saturation at which each cell reads its imbibition curve, and the factor on
        it, for cells with their own end-points (see `compute_scaled_translation_shift`).

        How far a cell is translated and the factor depend on the cell's end-points and its
        reversal alone, which stay as they are through a step, so they are worked out when the
        reversals change and each evaluation only moves the saturations by them.

        :param frame: The cells' end-points.
        :param size: Number of cells.
        :param saturation: Each cell's gas saturation, or water saturation for the oil.
        :param reversal_saturation: Each cell's peak gas, or minimum water, saturation.
        :param gas: Whether gas scans, rather than oil over water.
        :returns: The translated gas, or water, saturation, and the vertical factor, which is
            shared with later calls, so not to be written to.
        """
        shift, factor = self.get_translation(
            frame=frame, size=size, reversal_saturation=reversal_saturation, gas=gas
        )

        translated = np.empty(size, dtype=np.float64)
        move = (
            apply_translation_shift_parallel
            if size >= scaling_common.PARALLEL_CELLS
            else apply_translation_shift
        )
        move(
            size=size,
            saturation=saturation,
            shift=shift,
            reflect=not gas,
            out_saturation=translated,
        )
        return translated, factor

    def get_translation(
        self,
        *,
        frame: ScaledFrame,
        size: Integer,
        reversal_saturation: NumberArray[OneDimension],
        gas: Boolean,
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        Returns how far each cell's saturation is translated and the vertical factor, worked out
        again only when the cells' reversals have changed since the last call.

        :param frame: The cells' end-points.
        :param size: Number of cells.
        :param reversal_saturation: Each cell's peak gas, or minimum water, saturation.
        :param gas: Whether gas scans, rather than oil over water.
        :returns: The translation and the factor, which are shared with later calls, so not to be
            written to.
        """
        entry = self.remember(
            key="gas_translation" if gas else "oil_translation",
            frame=frame,
            build=lambda: [None, None, None],
        )
        reversal = np.broadcast_to(reversal_saturation, (size,))  # type: ignore[arg-type]
        if entry[0] is None or not np.array_equal(entry[0], reversal):
            shift, factor = self.compute_translation(
                frame=frame, size=size, reversal_saturation=reversal_saturation, gas=gas
            )
            entry[:] = [np.array(reversal, dtype=np.float64), shift, factor]
        return entry[1], entry[2]

    def compute_translation(
        self,
        *,
        frame: ScaledFrame,
        size: Integer,
        reversal_saturation: NumberArray[OneDimension],
        gas: Boolean,
    ) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
        """
        Works out how far each cell's saturation is translated and the vertical factor, from the
        cell's reversal. See `translate_scaled`.

        :param frame: The cells' end-points.
        :param size: Number of cells.
        :param reversal_saturation: Each cell's peak gas, or minimum water, saturation.
        :param gas: Whether gas scans, rather than oil over water.
        :returns: The translation of the scanning phase's saturation, and the vertical factor.
        """
        envelope = self.get_imbibition_envelope(gas=gas)
        reversal = typing.cast(
            "NumberArray[OneDimension]",
            np.ascontiguousarray(np.broadcast_to(reversal_saturation, (size,))),  # type: ignore[arg-type]
        )
        if gas:
            # Gas is read at the cells' connate water, as its drainage curve was tabulated.
            connate_water = np.broadcast_to(frame.drainage.connate_water, (size,))  # type: ignore[arg-type]
            reversal_relperm = query_gas_oil_curves(
                table=self.gas_oil_drainage_table,
                water_saturation=typing.cast("NumberArray[OneDimension]", connate_water),
                oil_saturation=typing.cast(
                    "NumberArray[OneDimension]", np.maximum(1.0 - connate_water - reversal, 0.0)
                ),
                gas_saturation=reversal,
                connate_water_saturation=self.get_connate_water_saturation(),
                with_derivatives=False,
                endpoints=frame.drainage,
                axis_buffers=frame.axis_buffers,
            ).non_wetting_relperm
        else:
            reversal_relperm = query_oil_water_curves(
                table=self.oil_water_drainage_table,
                water_saturation=reversal,
                oil_saturation=typing.cast(
                    "NumberArray[OneDimension]", np.maximum(1.0 - reversal, 0.0)
                ),
                gas_saturation=typing.cast("NumberArray[OneDimension]", np.zeros(size)),
                with_derivatives=False,
                endpoints=frame.drainage,
                axis_buffers=frame.axis_buffers,
            ).non_wetting_relperm

        shift = np.empty(size, dtype=np.float64)
        factor = np.empty(size, dtype=np.float64)
        curve = envelope.curve
        compute_scaled_translation_shift(
            size=size,
            curve=scaling_common.GAS_RELPERM if gas else scaling_common.OIL_WATER_RELPERM,
            reversal_saturation=reversal_saturation,
            reversal_relperm=typing.cast(
                "NumberArray[OneDimension]",
                np.ascontiguousarray(reversal_relperm, dtype=np.float64),
            ),
            reflect=not gas,
            endpoints=frame.imbibition,
            table_low=curve.low,
            table_middle=curve.middle,
            table_high=curve.high,
            table_middle_value=curve.middle_value,
            table_maximum=curve.maximum,
            levels=envelope.levels,
            level_saturation=envelope.saturation,
            epsilon=scaling_common.RANGE_EPSILON,
            out_shift=shift,
            out_vertical_scale=factor,
        )
        return shift, factor

    def compute(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        *,
        with_derivatives: Boolean,
        max_water_saturation: NumberOrArray[NDimension] | None = None,
        max_gas_saturation: NumberOrArray[NDimension] | None = None,
        water_imbibition_flag: bool | BooleanArray[NDimension] | None = None,
        gas_imbibition_flag: bool | BooleanArray[NDimension] | None = None,
        water_reversal_saturation: NumberOrArray[NDimension] | None = None,
        gas_reversal_saturation: NumberOrArray[NDimension] | None = None,
        min_water_saturation: NumberOrArray[NDimension] | None = None,
        min_gas_saturation: NumberOrArray[NDimension] | None = None,
        endpoints: CellEndpoints | None = None,
        imbibition_endpoints: CellEndpoints | None = None,
        axis_buffers: TableAxisBuffers | None = None,
        **kwargs: typing.Any,
    ) -> tuple[RelativePermeabilities, RelativePermeabilityDerivatives | None]:
        """
        Returns relative permeabilities, and optionally their nine derivatives, in one pass.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param with_derivatives: Whether to also compute the derivatives.
        :param max_water_saturation: Historical maximum water saturation per cell. Switches oil
            hysteresis on together with `water_imbibition_flag` and `min_water_saturation`.
        :param max_gas_saturation: Historical maximum gas saturation per cell. Switches gas
            hysteresis on together with `gas_imbibition_flag`.
        :param water_imbibition_flag: Per-cell water imbibition flag.
        :param gas_imbibition_flag: Per-cell gas imbibition flag.
        :param water_reversal_saturation: Water saturation at the last reversal. Not used: the
            oil peak is read off `min_water_saturation`.
        :param gas_reversal_saturation: Gas saturation at the last reversal, the peak the
            scanning curve starts from. Defaults to `max_gas_saturation`.
        :param min_gas_saturation: Historical minimum gas saturation per cell. Not used by this
            model.
        :param min_water_saturation: Historical minimum water saturation per cell, where oil, the
            non-wetting phase of a water-wet system, peaked.
        :param endpoints: Each cell's drainage end-points, or `None` for the tables' own. With
            them every curve is scaled, drainage to these and imbibition to
            `imbibition_endpoints`, and each cell's translation is worked out between its own
            curves.
        :param imbibition_endpoints: Each cell's imbibition end-points. Those of the imbibition
            table when not given and `endpoints` is.
        :param axis_buffers: Scaling buffers, at least as large as the number of cells.
        :param kwargs: Extra arguments forwarded to the backing tables.
        :return: The relative permeabilities and, when requested, their derivatives
            (otherwise `None`).
        """
        inputs, history = self.prepare_scan_inputs(
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            max_water_saturation=max_water_saturation,
            max_gas_saturation=max_gas_saturation,
            water_imbibition_flag=water_imbibition_flag,
            gas_imbibition_flag=gas_imbibition_flag,
            water_reversal_saturation=water_reversal_saturation,
            gas_reversal_saturation=gas_reversal_saturation,
            min_water_saturation=min_water_saturation,
        )
        size = inputs.size
        sw, so, sg = inputs.sw, inputs.so, inputs.sg
        # Only a non-wetting phase scans, and only when there is an imbibition curve to translate.
        gas_table = self.gas_oil_imbibition_table
        water_table = self.oil_water_imbibition_table
        use_gas_hysteresis = (
            inputs.use_gas_hysteresis and gas_table is not None and inputs.gas_is_non_wetting
        )
        oil_is_non_wetting = self.get_oil_water_wetting_phase() == FluidPhase.WATER
        use_oil_hysteresis = (
            inputs.use_water_hysteresis
            and water_table is not None
            and oil_is_non_wetting
            and min_water_saturation is not None
        )
        inputs = inputs._replace(
            use_water_hysteresis=use_oil_hysteresis, use_gas_hysteresis=use_gas_hysteresis
        )
        if use_oil_hysteresis:
            # The step weight of the water side compares water with its minimum.
            history = history._replace(water_reversal_saturation=inputs.minimum_water)

        frame = self.resolve_frame(
            size=size,
            endpoints=endpoints,
            imbibition_endpoints=imbibition_endpoints,
            axis_buffers=axis_buffers,
        )
        drainage_water_system = self.oil_water_drainage_table
        drainage_gas_system = self.gas_oil_drainage_table
        curve_arguments = dict(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            with_derivatives=with_derivatives,
        )
        gas_oil_arguments = {
            **curve_arguments,
            "connate_water_saturation": self.get_connate_water_saturation(),
        }
        drainage_scaling: dict[str, typing.Any] = {}
        imbibition_scaling: dict[str, typing.Any] = {}
        if frame is not None:
            drainage_scaling = {"endpoints": frame.drainage, "axis_buffers": frame.axis_buffers}
            imbibition_scaling = {
                "endpoints": frame.imbibition,
                "axis_buffers": frame.axis_buffers,
            }

        krw_d, kro_water_d, dkrw_d, dkro_water_d = query_oil_water_curves(
            table=drainage_water_system, **curve_arguments, **drainage_scaling, **kwargs
        )
        kro_gas_d, krg_d, dkro_gas_d, dkrg_d = query_gas_oil_curves(
            table=drainage_gas_system, **gas_oil_arguments, **drainage_scaling, **kwargs
        )

        # The saturations each oil curve is read at: its own system's, or those the oil
        # saturation puts it at for a rule that asks so. The other curves keep their own
        oil_water_saturation = sw
        oil_curve_arguments = curve_arguments
        oil_gas_arguments = gas_oil_arguments
        oil_moves = None
        if getattr(self.mixing_rule, "reads_at_oil_saturation", False):
            connate: typing.Any = (
                self.get_connate_water_saturation()
                if frame is None
                else frame.drainage.connate_water
            )
            above = np.maximum(sw, connate)
            oil_water_saturation = typing.cast("NumberArray[OneDimension]", above + sg)
            oil_moves = typing.cast(
                "NumberArray[OneDimension]", np.asarray(sw > connate, dtype=np.float64)
            )
            oil_curve_arguments = {
                **curve_arguments,
                "water_saturation": oil_water_saturation,
                "oil_saturation": np.maximum(1.0 - oil_water_saturation, 0.0),
                "gas_saturation": np.zeros_like(sg),
            }
            oil_gas_saturation = sg + above - connate
            oil_gas_arguments = {
                **gas_oil_arguments,
                "gas_saturation": oil_gas_saturation,
                "oil_saturation": np.maximum(1.0 - connate - oil_gas_saturation, 0.0),
                "water_saturation": np.zeros_like(sw) + connate,
            }
            _, kro_water_d, _, dkro_water_d = query_oil_water_curves(
                table=drainage_water_system, **oil_curve_arguments, **drainage_scaling, **kwargs
            )
            kro_gas_d, _, dkro_gas_d, _ = query_gas_oil_curves(
                table=drainage_gas_system, **oil_gas_arguments, **drainage_scaling, **kwargs
            )

        water_kwargs = {
            **get_imbibition_kwargs(
                table=water_table, drainage_table=drainage_water_system, kwargs=kwargs
            ),
            **imbibition_scaling,
        }
        gas_kwargs = {
            **get_imbibition_kwargs(
                table=gas_table, drainage_table=drainage_gas_system, kwargs=kwargs
            ),
            **imbibition_scaling,
        }
        # The wetting phases have no scanning curve, only a choice of curve.
        if self.wetting_phase_uses_imbibition:
            if water_table is not None and oil_is_non_wetting:
                krw_d, _, dkrw_d, _ = query_oil_water_curves(
                    table=water_table, **curve_arguments, **water_kwargs
                )
            if gas_table is not None and self.get_gas_oil_wetting_phase() != FluidPhase.GAS:
                kro_gas_d, _, dkro_gas_d, _ = query_gas_oil_curves(
                    table=gas_table, **oil_gas_arguments, **gas_kwargs
                )

        krw_i, kro_water_i, dkrw_i, dkro_water_i = krw_d, kro_water_d, dkrw_d, dkro_water_d
        kro_gas_i, krg_i, dkro_gas_i, dkrg_i = kro_gas_d, krg_d, dkro_gas_d, dkrg_d

        if use_oil_hysteresis:
            assert water_table is not None
            if frame is not None:
                translated_water, oil_factor = self.translate_scaled(
                    frame=frame,
                    size=size,
                    saturation=oil_water_saturation,
                    reversal_saturation=inputs.minimum_water,
                    gas=False,
                )
            else:
                translated_water = np.empty_like(sw)
                oil_factor = np.empty_like(sw)
                translate_scanning_saturation(
                    size=size,
                    saturation=oil_water_saturation,
                    reversal_saturation=inputs.minimum_water,
                    shift_axis=self.oil_shift_axis,
                    shift=self.oil_shift,
                    vertical_scale=self.oil_scale,
                    reflect=True,
                    out_saturation=translated_water,
                    out_vertical_scale=oil_factor,
                )
            _, kro_water_i, _, dkro_water_i = query_oil_water_curves(
                table=water_table,
                **{
                    **oil_curve_arguments,
                    "water_saturation": translated_water,
                    "oil_saturation": np.maximum(
                        1.0 - translated_water - oil_curve_arguments["gas_saturation"], 0.0
                    ),
                },
                **water_kwargs,
            )
            kro_water_i = kro_water_i * oil_factor
            if with_derivatives:
                assert dkro_water_i is not None
                dkro_water_i = typing.cast(
                    "NumberOrArray[OneDimension]", dkro_water_i * oil_factor
                )

        if use_gas_hysteresis:
            assert gas_table is not None
            if frame is not None:
                translated_gas, gas_factor = self.translate_scaled(
                    frame=frame,
                    size=size,
                    saturation=sg,
                    reversal_saturation=inputs.gas_reversal,
                    gas=True,
                )
            else:
                translated_gas = np.empty_like(sg)
                gas_factor = np.empty_like(sg)
                translate_scanning_saturation(
                    size=size,
                    saturation=sg,
                    reversal_saturation=inputs.gas_reversal,
                    shift_axis=self.gas_shift_axis,
                    shift=self.gas_shift,
                    vertical_scale=self.gas_scale,
                    reflect=False,
                    out_saturation=translated_gas,
                    out_vertical_scale=gas_factor,
                )
            _, krg_i, _, dkrg_i = query_gas_oil_curves(
                table=gas_table,
                **{
                    **gas_oil_arguments,
                    "gas_saturation": translated_gas,
                    "oil_saturation": np.maximum(1.0 - sw - translated_gas, 0.0),
                },
                **gas_kwargs,
            )
            krg_i = krg_i * gas_factor
            if with_derivatives:
                assert dkrg_i is not None
                dkrg_i = typing.cast("NumberOrArray[OneDimension]", dkrg_i * gas_factor)

        curves = BoundingCurves(
            krw_d=typing.cast("NumberOrArray[OneDimension]", krw_d),
            krw_i=typing.cast("NumberOrArray[OneDimension]", krw_i),
            kro_water_d=typing.cast("NumberOrArray[OneDimension]", kro_water_d),
            kro_water_i=typing.cast("NumberOrArray[OneDimension]", kro_water_i),
            kro_gas_d=typing.cast("NumberOrArray[OneDimension]", kro_gas_d),
            kro_gas_i=typing.cast("NumberOrArray[OneDimension]", kro_gas_i),
            krg_d=typing.cast("NumberOrArray[OneDimension]", krg_d),
            krg_i=typing.cast("NumberOrArray[OneDimension]", krg_i),
            dkrw_d=typing.cast("NumberOrArray[OneDimension] | None", dkrw_d),
            dkrw_i=typing.cast("NumberOrArray[OneDimension] | None", dkrw_i),
            dkro_water_d=typing.cast("NumberOrArray[OneDimension] | None", dkro_water_d),
            dkro_water_i=typing.cast("NumberOrArray[OneDimension] | None", dkro_water_i),
            dkro_gas_d=typing.cast("NumberOrArray[OneDimension] | None", dkro_gas_d),
            dkro_gas_i=typing.cast("NumberOrArray[OneDimension] | None", dkro_gas_i),
            dkrg_d=typing.cast("NumberOrArray[OneDimension] | None", dkrg_d),
            dkrg_i=typing.cast("NumberOrArray[OneDimension] | None", dkrg_i),
        )
        return self.scan_bounding_curves(
            inputs=inputs,
            history=history,
            curves=curves,
            scanning_exponent=1.0,
            gas_translated_scanning=True,
            water_translated_scanning=True,
            with_derivatives=with_derivatives,
            frame=frame,
            oil_moves=oil_moves,
        )
