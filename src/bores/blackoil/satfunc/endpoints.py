"""The end-points that scale a saturation function to a cell, and the table's own to scale from."""

import typing

import numpy as np

from bores.types import Boolean, FloatArray, IntArray, Number, OneDimension

__all__ = [
    "CellEndpoints",
    "ScalingScratch",
    "TableCurve",
    "make_scaling_scratch",
]


class CellEndpoints(typing.NamedTuple):
    """
    The end-points of the saturation functions in a set of cells.

    Every array holds either one value for each cell or a single value shared by all of them,
    which kernels read with `element_at`, so an end-point that does not vary costs one float. The
    saturations are resolved: the cell takes its table's value where the deck gives none. A
    relative permeability or capillary pressure value is `NaN` where nothing scales it.
    """

    connate_water: FloatArray[OneDimension]
    """`SWL`: where the water saturation of the oil-water system starts, and the connate water of the gas-oil system."""

    critical_water: FloatArray[OneDimension]
    """`SWCR`: the water saturation below which water does not flow."""

    maximum_water: FloatArray[OneDimension]
    """`SWU`: the largest water saturation."""

    connate_gas: FloatArray[OneDimension]
    """`SGL`: the smallest gas saturation."""

    critical_gas: FloatArray[OneDimension]
    """`SGCR`: the gas saturation below which gas does not flow."""

    maximum_gas: FloatArray[OneDimension]
    """`SGU`: the largest gas saturation."""

    critical_oil_water: FloatArray[OneDimension]
    """`SOWCR`: the oil saturation below which oil does not flow in the oil-water system."""

    critical_oil_gas: FloatArray[OneDimension]
    """`SOGCR`: the oil saturation below which oil does not flow in the gas-oil system."""

    capillary_connate_water: FloatArray[OneDimension]
    """`SWLPC`: where the oil-water capillary pressure curve starts, the connate water if the deck gives none."""

    capillary_connate_gas: FloatArray[OneDimension]
    """`SGLPC`: where the gas-oil capillary pressure curve starts, the connate gas if the deck gives none."""

    maximum_water_relperm: FloatArray[OneDimension]
    """`KRW`: the water relative permeability at `SWU`."""

    water_relperm_at_critical_oil: FloatArray[OneDimension]
    """`KRWR`: the water relative permeability at the critical oil-in-water saturation."""

    maximum_oil_relperm: FloatArray[OneDimension]
    """`KRO`: the oil relative permeability at connate water and no gas."""

    oil_relperm_at_critical_water: FloatArray[OneDimension]
    """`KRORW`: the oil relative permeability at the critical water saturation."""

    oil_relperm_at_critical_gas: FloatArray[OneDimension]
    """`KRORG`: the oil relative permeability at the critical gas saturation."""

    maximum_gas_relperm: FloatArray[OneDimension]
    """`KRG`: the gas relative permeability at `SGU`."""

    gas_relperm_at_critical_oil: FloatArray[OneDimension]
    """`KRGR`: the gas relative permeability at the critical oil-in-gas saturation."""

    maximum_oil_water_capillary_pressure: FloatArray[OneDimension]
    """`PCW`: the oil-water capillary pressure at its largest."""

    maximum_gas_oil_capillary_pressure: FloatArray[OneDimension]
    """`PCG`: the gas-oil capillary pressure at its largest."""

    three_point: Boolean
    """Whether the critical saturations are scaled too (`SCALECRS YES`)."""

    def select(self, cells: IntArray[OneDimension]) -> "CellEndpoints":
        """
        Returns the end-points of some of the cells.

        :param cells: Indices of the cells, in the order they should come out.
        :returns: End-points with one value for each of those cells. An array that holds a single
            value is passed through, not copied.
        """
        return CellEndpoints(
            *(
                value[cells] if isinstance(value, np.ndarray) and value.size != 1 else value
                for value in self
            )
        )  # type: ignore[arg-type]


class TableCurve(typing.NamedTuple):
    """Where a curve of a table starts, bends and ends, in the saturation of the curve's own phase."""

    low: Number
    """Where the curve starts: the critical saturation, or where a capillary pressure curve starts."""

    middle: Number
    """The saturation of the middle point, one critical saturation short of the other end. `NaN` if none."""

    high: Number
    """Where the curve ends."""

    middle_value: Number
    """The value at the middle point. `NaN` if none."""

    maximum: Number
    """The value at the end of the curve, or the largest absolute pressure of a capillary pressure curve."""

    axis_is_own: Boolean
    """Whether the table is indexed by the curve's own phase, or by the one it adds up to."""

    complement: Number
    """What the saturation the table is indexed by adds up to with the curve's own phase."""


class ScalingScratch(typing.NamedTuple):
    """
    Buffers that scaling reuses for every curve and every call, sized to the largest group of
    cells, so that scaling allocates nothing of its own.
    """

    axis_saturation: FloatArray[OneDimension]
    """The saturation to read the table at, for each cell."""

    axis_slope: FloatArray[OneDimension]
    """The derivative of that saturation with respect to the saturation the curve is queried at."""


def make_scaling_scratch(*, size: int, dtype: np.dtype | type) -> ScalingScratch:
    """
    Returns scratch buffers for scaling up to `size` cells at once.

    :param size: The largest number of cells scaled in one call.
    :param dtype: Floating-point type of the buffers.
    :returns: The buffers.
    """
    return ScalingScratch(
        axis_saturation=np.empty(size, dtype=dtype),  # type: ignore[arg-type]
        axis_slope=np.empty(size, dtype=dtype),  # type: ignore[arg-type]
    )
