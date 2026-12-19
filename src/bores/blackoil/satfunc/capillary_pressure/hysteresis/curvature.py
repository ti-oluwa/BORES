"""
Killough (1976) capillary pressure scanning curves with a curvature parameter.

The capillary pressure on a scanning curve is a weighted average of the drainage and imbibition
curves, `pc = pc_drn + F * (pc_imb - pc_drn)`, with `F` rising from 0 on the drainage curve to 1 on
the imbibition curve. The weight is not a power of the saturation's progress through the scanning
range, as the Killough model of this library has it, but depends on a small curvature `ε`:

    imbibition scan:  F = [1 / (s - s_low + ε) - 1 / ε] / [1 / (s_high - s_low + ε) - 1 / ε]
    drainage scan:    F = 1 - [1 / (s_high - s + ε) - 1 / ε] / [1 / (s_high - s_low + ε) - 1 / ε]

where `s_low` is the lowest wetting phase saturation reached, `s_high` the highest, and the curve
is on the drainage curve at `s_low` and on the imbibition curve at `s_high`. The closer `ε` is to
zero, the sooner the scanning curve moves over to the other bound. This is `EHYSTR` item 1.

- Killough, J.E. (1976). "Reservoir Simulation With History-Dependent Saturation Functions".
  SPE 5106.
"""

import math
import typing

import attrs
import numba
import numpy as np

from bores.blackoil.satfunc.capillary_pressure.hysteresis.base import (
    AnyCapillaryTable,
    CapillaryCurve,
    EvaluationMemo,
    HysteresisCapillaryPressureTable,
    query_gas_oil_curve,
    query_oil_water_curve,
)
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers
from bores.blackoil.satfunc.utils import element_at, flatten_kernel_input
from bores.constants import c
from bores.errors import ValidationError
from bores.types import (
    Boolean,
    BooleanArray,
    CapillaryPressureDerivatives,
    CapillaryPressures,
    FluidPhase,
    Integer,
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
)

__all__ = [
    "CurvatureCapillaryPressureTable",
    "compute_curvature_scanning_weight",
    "scan_curve",
]


@numba.njit(cache=True, error_model="numpy")
def compute_curvature_scanning_weight(
    saturation: Number,
    lowest_saturation: Number,
    highest_saturation: Number,
    is_imbibition: Number,
    curvature: Number,
    numerical_epsilon: Number,
) -> tuple[Number, Number]:
    """
    Computes the weight `F` of the imbibition curve on a scanning curve, and its derivative with
    respect to the saturation.

    With `x` the distance travelled from the end the curve left, and `X` the length of the
    scanning range, both forms reduce to `x * (X + ε) / (X * (x + ε))`, which is 0 at the start,
    1 at the far end, and bends faster the smaller `ε` is. An imbibition scan leaves the drainage
    curve at the lowest saturation and travels up, so `F` is that value. A drainage scan leaves the
    imbibition curve at the highest saturation and travels down, so the weight of the imbibition
    curve is one minus it. A saturation outside the range is on a bounding curve, where the
    derivative is zero. A collapsed range has no scanning curve, so the drainage curve is used.

    :param saturation: The wetting phase saturation.
    :param lowest_saturation: Lowest saturation reached, where an imbibition scan starts and a
        drainage scan ends.
    :param highest_saturation: Highest saturation reached, where a drainage scan starts and an
        imbibition scan ends.
    :param is_imbibition: Non-zero while the wetting phase is imbibing, so rising.
    :param curvature: The curvature `ε`, not negative.
    :param numerical_epsilon: Smallest range that is scanned.
    :returns: The weight of the imbibition curve, and its derivative.
    """
    span = highest_saturation - lowest_saturation
    if span <= numerical_epsilon:
        return 0.0, 0.0

    if is_imbibition != 0:
        travelled = saturation - lowest_saturation
    else:
        travelled = highest_saturation - saturation

    if travelled <= 0.0:
        fraction = 0.0
        fraction_slope = 0.0
    elif travelled >= span:
        fraction = 1.0
        fraction_slope = 0.0
    else:
        fraction = travelled * (span + curvature) / (span * (travelled + curvature))
        fraction_slope = (span + curvature) * curvature / (span * (travelled + curvature) ** 2)

    if is_imbibition != 0:
        return fraction, fraction_slope
    return 1.0 - fraction, fraction_slope


@numba.njit(cache=True, error_model="numpy")
def scan_curve_kernel(
    size: Integer,
    saturation: NumberArray[OneDimension],
    reversal_saturation: NumberArray[OneDimension],
    maximum_saturation: NumberArray[OneDimension],
    minimum_saturation: NumberArray[OneDimension],
    is_imbibition: NumberArray[OneDimension],
    curvature: Number,
    numerical_epsilon: Number,
    mirror: Boolean,
    retrace: Boolean,
    drainage_value: NumberArray[OneDimension],
    imbibition_value: NumberArray[OneDimension],
    drainage_derivative: NumberArray[OneDimension],
    imbibition_derivative: NumberArray[OneDimension],
    with_derivatives: Boolean,
    out_value: NumberArray[OneDimension],
    out_derivative: NumberArray[OneDimension],
) -> None:
    """
    Scans one capillary pressure curve between its bounds for every cell, writing the value and
    optionally the derivative in a single pass.

    An imbibing cell scans up from `reversal_saturation`, where it left the drainage curve, to
    `maximum_saturation`. A draining cell scans down from `reversal_saturation`, where it left the
    imbibition curve, to `minimum_saturation`. With `mirror` set, for a non-wetting phase, the cell
    scans down from `reversal_saturation`, its peak, to `minimum_saturation`, whichever way its
    saturation moves, and the imbibition flag and `maximum_saturation` are not read. With `retrace`
    set, a wetting phase scans one curve between `minimum_saturation` and `maximum_saturation`
    whichever way it moves, so the flag and the reversal are not read. Every array
    argument is flat and holds either one value per cell or one value shared by all cells.
    """
    for i in range(size):
        reversal = element_at(array=reversal_saturation, index=i)
        if mirror:
            # The non-wetting phase scans downward from its peak to its minimum, retracing the
            # same curve in both directions, which is the imbibition form on the mirrored axis.
            weight, mirrored_derivative = compute_curvature_scanning_weight(
                saturation=-element_at(array=saturation, index=i),
                lowest_saturation=-reversal,
                highest_saturation=-element_at(array=minimum_saturation, index=i),
                is_imbibition=1.0,
                curvature=curvature,
                numerical_epsilon=numerical_epsilon,
            )
            weight_derivative = -mirrored_derivative
        else:
            imbibing = element_at(array=is_imbibition, index=i)
            if retrace:
                # One scanning curve between the lowest and the highest saturation reached, so
                # a reversal part-way along it goes back the way it came.
                imbibing = 1.0
                lowest = element_at(array=minimum_saturation, index=i)
                highest = element_at(array=maximum_saturation, index=i)
            elif imbibing != 0:
                lowest = reversal
                highest = element_at(array=maximum_saturation, index=i)
            else:
                lowest = element_at(array=minimum_saturation, index=i)
                highest = reversal

            weight, weight_derivative = compute_curvature_scanning_weight(
                saturation=element_at(array=saturation, index=i),
                lowest_saturation=lowest,
                highest_saturation=highest,
                is_imbibition=imbibing,
                curvature=curvature,
                numerical_epsilon=numerical_epsilon,
            )

        drainage = element_at(array=drainage_value, index=i)
        imbibition = element_at(array=imbibition_value, index=i)
        out_value[i] = drainage + (imbibition - drainage) * weight
        if with_derivatives:
            drainage_slope = element_at(array=drainage_derivative, index=i)
            imbibition_slope = element_at(array=imbibition_derivative, index=i)
            out_derivative[i] = (
                drainage_slope
                + (imbibition_slope - drainage_slope) * weight
                + (imbibition - drainage) * weight_derivative
            )


def scan_curve(
    *,
    size: Integer,
    saturation: NumberArray[OneDimension],
    maximum_saturation: NumberArray[OneDimension],
    minimum_saturation: NumberArray[OneDimension],
    imbibition_flag: NumberArray[OneDimension],
    reversal_saturation: NumberArray[OneDimension],
    curvature: Number,
    drainage: CapillaryCurve,
    imbibition: CapillaryCurve,
    with_derivatives: Boolean,
    mirror: Boolean = False,
    retrace: Boolean = False,
) -> CapillaryCurve:
    """
    Scans one capillary pressure curve between its drainage and imbibition bounds, with the curvature
    weight.

    :param size: Number of cells.
    :param saturation: Wetting phase saturation the curve is scanned over (flat).
    :param maximum_saturation: Historical maximum of that saturation (flat).
    :param minimum_saturation: Historical minimum of that saturation (flat).
    :param imbibition_flag: Imbibition flag of that phase (flat).
    :param reversal_saturation: Saturation at the last reversal (flat).
    :param curvature: The curvature `ε`.
    :param drainage: Drainage pressure and slope.
    :param imbibition: Imbibition pressure and slope.
    :param with_derivatives: Whether the slopes are present and wanted.
    :param mirror: Scan a non-wetting phase down from its peak, see `scan_curve_kernel`.
    :param retrace: Scan a wetting phase along one curve in both directions, see
        `scan_curve_kernel`.
    :return: Scanned pressure and slope (the slope is `None` when it is not wanted).
    """
    drainage_value = typing.cast(
        "NumberArray[OneDimension]", np.asarray(drainage.pressure).reshape(-1)
    )
    imbibition_value = typing.cast(
        "NumberArray[OneDimension]", np.asarray(imbibition.pressure).reshape(-1)
    )
    dtype = drainage_value.dtype if drainage_value.dtype.kind == "f" else np.dtype(np.float64)
    placeholder = typing.cast("NumberArray[OneDimension]", np.zeros(1, dtype=dtype))
    drainage_slope = placeholder
    imbibition_slope = placeholder
    if with_derivatives and drainage.pressure_slope is not None:
        drainage_slope = typing.cast(
            "NumberArray[OneDimension]", np.asarray(drainage.pressure_slope).reshape(-1)
        )
    if with_derivatives and imbibition.pressure_slope is not None:
        imbibition_slope = typing.cast(
            "NumberArray[OneDimension]", np.asarray(imbibition.pressure_slope).reshape(-1)
        )

    value = typing.cast("NumberArray[OneDimension]", np.empty(size, dtype=dtype))
    slope = typing.cast(
        "NumberArray[OneDimension]", np.empty(size if with_derivatives else 1, dtype=dtype)
    )
    scan_curve_kernel(
        size=size,
        saturation=saturation,
        reversal_saturation=reversal_saturation,
        maximum_saturation=maximum_saturation,
        minimum_saturation=minimum_saturation,
        is_imbibition=imbibition_flag,
        curvature=curvature,
        numerical_epsilon=1e-12,
        mirror=mirror,
        retrace=retrace,
        drainage_value=drainage_value,
        imbibition_value=imbibition_value,
        drainage_derivative=drainage_slope,
        imbibition_derivative=imbibition_slope,
        with_derivatives=with_derivatives,
        out_value=value,
        out_derivative=slope,
    )
    return CapillaryCurve(
        pressure=typing.cast("NumberOrArray[OneDimension]", value),
        pressure_slope=(
            typing.cast("NumberOrArray[OneDimension]", slope) if with_derivatives else None
        ),
    )


@attrs.frozen(slots=True)
class CurvatureCapillaryPressureTable(HysteresisCapillaryPressureTable):
    """
    Capillary pressure hysteresis with Killough's scanning curves and a curvature parameter (see the
    module notes), with the curvature set by `EHYSTR` item 1.

    The oil-water capillary pressure scans over water saturation, between the lowest water
    saturation reached, the highest, and the saturation of the last reversal, which are all in the
    saturation history. Water has to be the wetting phase of the oil-water system for an oil-water
    imbibition table to scan, since the scanning range is then in the wetting phase's saturation.

    The gas-oil capillary pressure scans over gas saturation, the non-wetting phase, down from the
    peak gas saturation to the lowest gas saturation reached, where it meets the imbibition
    curve. That scanning curve is retraced when gas rises again, so it needs no imbibition flag.
    Gas has to be the non-wetting phase of the gas-oil system for a gas-oil imbibition table to
    scan.

    Saturation history is passed as keyword arguments to `evaluate`, `derivatives` and
    `evaluate_with_derivatives`. A system whose history is not supplied stays on its drainage curve.
    """

    scanning_curvature: Number = attrs.field(
        factory=lambda: typing.cast(Number, c.HYSTERESIS_CAPILLARY_PRESSURE_CURVATURE)
    )
    """
    Curvature `ε` of the scanning curves. The closer it is to zero, the sooner a scanning curve
    moves over to the other bound. Not negative.
    """

    retrace_scanning_curves: Boolean = True
    """
    What the oil-water capillary pressure does when water reverses part-way along a scanning
    curve. When True, it goes back the way it came: one curve joins the lowest and the highest water
    saturation reached, and the cell is on it whichever way water is moving. Otherwise a reversal
    starts a new scanning curve, a drainage one from the point where imbibition turned around, and
    the two together close a loop. The gas-oil capillary pressure is always retraced.
    """

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if self.scanning_curvature < 0.0:
            raise ValidationError("`scanning_curvature` must not be negative.")
        if (
            self.gas_oil_imbibition_table is not None
            and self.get_gas_oil_wetting_phase() == FluidPhase.GAS
        ):
            raise ValidationError(
                "The curvature strategy scans gas-oil capillary pressure over gas saturation as the "
                "non-wetting phase, so gas cannot be the wetting phase."
            )
        if (
            self.oil_water_imbibition_table is not None
            and self.get_oil_water_wetting_phase() != FluidPhase.WATER
        ):
            raise ValidationError(
                "The curvature strategy scans oil-water capillary pressure over water saturation, "
                "so water has to be the wetting phase."
            )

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
    ) -> tuple[CapillaryPressures, CapillaryPressureDerivatives | None]:
        """
        Returns capillary pressures, and optionally their derivatives, in one pass.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param with_derivatives: Whether to also compute the derivatives.
        :param max_water_saturation: Historical maximum water saturation per cell.
        :param max_gas_saturation: Historical maximum gas saturation per cell, the peak a gas scan
            starts from. Defaults the peak of `gas_reversal_saturation`.
        :param water_imbibition_flag: Per-cell flag, true while water is imbibing, so rising.
        :param gas_imbibition_flag: Per-cell gas imbibition flag. Not used: the gas scanning curve
            is retraced.
        :param water_reversal_saturation: Water saturation at the last reversal. Defaults to
            `max_water_saturation`.
        :param gas_reversal_saturation: Gas saturation at the last reversal, the peak. Defaults
            to `max_gas_saturation`.
        :param min_water_saturation: Historical minimum water saturation per cell, where a
            drainage scan ends.
        :param min_gas_saturation: Historical minimum gas saturation per cell, where a gas scan
            meets the imbibition curve.
        :param endpoints: Each cell's drainage end-points, which the drainage curves are scaled
            to, or `None` for the tables' own.
        :param imbibition_endpoints: Each cell's imbibition end-points, which the imbibition
            curves are scaled to, or `None` for the tables' own. The scanning curves run
            between the two scaled curves.
        :param axis_buffers: Scaling buffers, at least as large as the number of cells.
        :param kwargs: Extra arguments forwarded to the backing tables.
        :return: The capillary pressures and, when requested, their derivatives (otherwise `None`).
        """
        is_scalar = (
            np.isscalar(water_saturation)
            and np.isscalar(oil_saturation)
            and np.isscalar(gas_saturation)
        )
        use_water_hysteresis = (
            max_water_saturation is not None
            and water_imbibition_flag is not None
            and min_water_saturation is not None
            and self.is_distinct_imbibition(
                imbibition_table=self.oil_water_imbibition_table,
                drainage_table=self.oil_water_drainage_table,
                endpoints=endpoints,
                imbibition_endpoints=imbibition_endpoints,
            )
        )

        gas_peak = gas_reversal_saturation if max_gas_saturation is None else max_gas_saturation
        gas_peak = gas_reversal_saturation if gas_reversal_saturation is not None else gas_peak
        use_gas_hysteresis = (
            gas_peak is not None
            and min_gas_saturation is not None
            and self.get_gas_oil_wetting_phase() != FluidPhase.GAS
            and self.is_distinct_imbibition(
                imbibition_table=self.gas_oil_imbibition_table,
                drainage_table=self.gas_oil_drainage_table,
                endpoints=endpoints,
                imbibition_endpoints=imbibition_endpoints,
            )
        )

        inputs = [water_saturation, oil_saturation, gas_saturation]
        if use_gas_hysteresis:
            inputs += [gas_peak, min_gas_saturation]
        if use_water_hysteresis:
            inputs += [max_water_saturation, water_imbibition_flag, min_water_saturation]
            if water_reversal_saturation is not None:
                inputs.append(water_reversal_saturation)

        shape = np.broadcast_shapes(*(np.asarray(value).shape for value in inputs))
        flat_shape = shape or (1,)
        size = math.prod(flat_shape)

        sw = flatten_kernel_input(value=water_saturation, shape=flat_shape)
        so = flatten_kernel_input(value=oil_saturation, shape=flat_shape)
        sg = flatten_kernel_input(value=gas_saturation, shape=flat_shape)

        memo: EvaluationMemo = {}
        axis_buffers = self.resolve_axis_buffers(
            size=size,
            endpoints=endpoints,
            imbibition_endpoints=imbibition_endpoints,
            axis_buffers=axis_buffers,
        )
        drainage_scaling = {"endpoints": endpoints, "axis_buffers": axis_buffers}
        imbibition_scaling = {"endpoints": imbibition_endpoints, "axis_buffers": axis_buffers}
        arguments = dict(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            with_derivatives=with_derivatives,
            memo=memo,
        )
        oil_water_drainage = query_oil_water_curve(
            table=self.oil_water_drainage_table, **arguments, **drainage_scaling, **kwargs
        )
        connate_water_saturation = self.get_connate_water_saturation()
        gas_oil_drainage = query_gas_oil_curve(
            table=self.gas_oil_drainage_table,
            connate_water_saturation=connate_water_saturation,
            **arguments,
            **drainage_scaling,
            **kwargs,
        )
        gas_oil, gas_oil_slope = gas_oil_drainage
        if use_gas_hysteresis:
            gas_oil_imbibition = query_gas_oil_curve(
                table=typing.cast("AnyCapillaryTable", self.gas_oil_imbibition_table),
                connate_water_saturation=connate_water_saturation,
                **arguments,
                **imbibition_scaling,
                **kwargs,
            )
            peak = flatten_kernel_input(value=gas_peak, shape=flat_shape)
            gas_oil, gas_oil_slope = scan_curve(
                size=size,
                saturation=sg,
                maximum_saturation=peak,
                minimum_saturation=flatten_kernel_input(
                    value=min_gas_saturation, shape=flat_shape
                ),
                imbibition_flag=peak,
                reversal_saturation=peak,
                curvature=self.scanning_curvature,
                drainage=gas_oil_drainage,
                imbibition=gas_oil_imbibition,
                with_derivatives=with_derivatives,
                mirror=True,
            )

        oil_water, oil_water_slope = oil_water_drainage
        if use_water_hysteresis:
            oil_water_imbibition = query_oil_water_curve(
                table=typing.cast("AnyCapillaryTable", self.oil_water_imbibition_table),
                **arguments,
                **imbibition_scaling,
                **kwargs,
            )
            maximum = flatten_kernel_input(value=max_water_saturation, shape=flat_shape)
            oil_water, oil_water_slope = scan_curve(
                size=size,
                saturation=sw,
                maximum_saturation=maximum,
                minimum_saturation=flatten_kernel_input(
                    value=min_water_saturation, shape=flat_shape
                ),
                imbibition_flag=flatten_kernel_input(
                    value=water_imbibition_flag, shape=flat_shape, as_float=False
                ),
                reversal_saturation=maximum
                if water_reversal_saturation is None
                else flatten_kernel_input(value=water_reversal_saturation, shape=flat_shape),
                curvature=self.scanning_curvature,
                drainage=oil_water_drainage,
                imbibition=oil_water_imbibition,
                with_derivatives=with_derivatives,
                retrace=self.retrace_scanning_curves,
            )

        def finish(
            array: NumberOrArray[OneDimension] | None,
        ) -> NumberOrArray[NDimension]:
            assert array is not None
            result = np.asarray(array)
            if result.size == 1 and size > 1:
                result = np.broadcast_to(result, (size,))

            result = result.reshape(shape)
            if is_scalar:
                return typing.cast("Number", result.item())
            return typing.cast("NumberArray[NDimension]", result)

        zero_pressure = finish(array=np.zeros(size, dtype=np.asarray(oil_water).dtype))
        pressures = CapillaryPressures(
            oil_water=finish(array=oil_water),
            gas_oil=finish(array=gas_oil),
            gas_water=zero_pressure,
        )
        if not with_derivatives:
            return pressures, None
        assert oil_water_slope is not None and gas_oil_slope is not None
        zero = zero_pressure
        return pressures, CapillaryPressureDerivatives(
            dpcow_dsw=finish(array=oil_water_slope),
            dpcow_dso=zero,
            dpcgo_dsg=finish(array=gas_oil_slope),
            dpcgo_dso=zero,
            dpcgw_dsg=zero,
        )
