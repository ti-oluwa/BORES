"""The end-points that scale a saturation function to a cell, and the table's own to scale from."""

import typing

import numpy as np

from bores.types import Boolean, FloatArray, IntArray, Number, OneDimension

__all__ = [
    "CapillaryTableEndpoints",
    "CellEndpoints",
    "RelPermTableEndpoints",
    "ScalingScratch",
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


class RelPermTableEndpoints(typing.NamedTuple):
    """The end-points of a relative permeability table, which its cells are scaled from."""

    connate_water: Number
    """`SWL`: connate water saturation."""

    critical_water: Number
    """`SWCR`: critical water saturation."""

    maximum_water: Number
    """`SWU`: largest water saturation."""

    connate_gas: Number
    """`SGL`: smallest gas saturation."""

    critical_gas: Number
    """`SGCR`: critical gas saturation."""

    maximum_gas: Number
    """`SGU`: largest gas saturation."""

    critical_oil_water: Number
    """`SOWCR`: critical oil saturation in the oil-water system."""

    critical_oil_gas: Number
    """`SOGCR`: critical oil saturation in the gas-oil system."""

    maximum_water_relperm: Number
    """Water relative permeability at `SWU`."""

    water_relperm_at_critical_oil: Number
    """Water relative permeability at `1 - SOWCR`."""

    maximum_oil_water_relperm: Number
    """Oil relative permeability in the oil-water system at connate water."""

    oil_relperm_at_critical_water: Number
    """Oil relative permeability in the oil-water system at `SWCR`."""

    maximum_gas_relperm: Number
    """Gas relative permeability at `SGU`."""

    gas_relperm_at_critical_oil: Number
    """Gas relative permeability at `1 - SOGCR - SWL`."""

    maximum_oil_gas_relperm: Number
    """Oil relative permeability in the gas-oil system at `SGL`."""

    oil_relperm_at_critical_gas: Number
    """Oil relative permeability in the gas-oil system at `SGCR`."""


class CapillaryTableEndpoints(typing.NamedTuple):
    """The end-points of a capillary pressure table, which its cells are scaled from."""

    connate_water: Number
    """`SWL`: where the oil-water curve starts."""

    maximum_water: Number
    """`SWU`: where the oil-water curve ends."""

    connate_gas: Number
    """`SGL`: where the gas-oil curve starts."""

    maximum_gas: Number
    """`SGU`: where the gas-oil curve ends."""

    maximum_oil_water_capillary_pressure: Number
    """Largest absolute oil-water capillary pressure on the table."""

    maximum_gas_oil_capillary_pressure: Number
    """Largest absolute gas-oil capillary pressure on the table."""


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
