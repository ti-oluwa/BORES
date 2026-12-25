"""
The end-points that scale a saturation function to a cell, and the table's own to scale from.

Method: end-point scaling, which maps a table's normalized saturation axis onto a cell's own
connate, critical, residual and maximum saturations and rescales the curve's maximum value. It
follows the documented behaviour of the `ENDSCALE`, `SCALECRS` and end-point array keywords. No
primary paper is cited for the scaling (to verify whether one should be).
"""

import typing

import attrs
import numpy as np
import numpy.typing as npt

from bores.types import (
    Boolean,
    BooleanArray,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
)

if typing.TYPE_CHECKING:
    from bores.blackoil.satfunc.relperm.tables import RelativePermeabilityTable

__all__ = [
    "IDENTITY_TOLERANCE",
    "SATURATION_FIELDS",
    "VALUE_FIELDS",
    "CellEndpoints",
    "GroupedEndpoints",
    "TableAxisBuffers",
    "TableCurve",
    "collapse",
    "gather_by_region",
    "get_capillary_overrides",
    "get_imbibition_overrides",
    "get_relperm_overrides",
    "get_table_saturations",
    "make_table_axis_buffers",
    "pick",
]


class CellEndpoints(typing.NamedTuple):
    """
    The end-points of the saturation functions in a set of cells.

    Every array holds either one value for each cell or a single value shared by all of them,
    which kernels read with `element_at`, so an end-point that does not vary costs one float. The
    saturations are resolved: the cell takes its table's value where the deck gives none. A
    relative permeability or capillary pressure value is `NaN` where nothing scales it.
    """

    connate_water: NumberArray[OneDimension]
    """`SWL`: where the water saturation of the oil-water system starts, and the connate water of the gas-oil system."""

    critical_water: NumberArray[OneDimension]
    """`SWCR`: the water saturation below which water does not flow."""

    maximum_water: NumberArray[OneDimension]
    """`SWU`: the largest water saturation."""

    connate_gas: NumberArray[OneDimension]
    """`SGL`: the smallest gas saturation."""

    critical_gas: NumberArray[OneDimension]
    """`SGCR`: the gas saturation below which gas does not flow."""

    maximum_gas: NumberArray[OneDimension]
    """`SGU`: the largest gas saturation."""

    critical_oil_water: NumberArray[OneDimension]
    """`SOWCR`: the oil saturation below which oil does not flow in the oil-water system."""

    critical_oil_gas: NumberArray[OneDimension]
    """`SOGCR`: the oil saturation below which oil does not flow in the gas-oil system."""

    capillary_connate_water: NumberArray[OneDimension]
    """`SWLPC`: where the oil-water capillary pressure curve starts, the connate water if the deck gives none."""

    capillary_connate_gas: NumberArray[OneDimension]
    """`SGLPC`: where the gas-oil capillary pressure curve starts, the connate gas if the deck gives none."""

    maximum_water_relperm: NumberArray[OneDimension]
    """`KRW`: the water relative permeability at `SWU`."""

    water_relperm_at_critical_oil: NumberArray[OneDimension]
    """`KRWR`: the water relative permeability at the critical oil-in-water saturation."""

    maximum_oil_relperm: NumberArray[OneDimension]
    """`KRO`: the oil relative permeability at connate water and no gas."""

    oil_relperm_at_critical_water: NumberArray[OneDimension]
    """`KRORW`: the oil relative permeability at the critical water saturation."""

    oil_relperm_at_critical_gas: NumberArray[OneDimension]
    """`KRORG`: the oil relative permeability at the critical gas saturation."""

    maximum_gas_relperm: NumberArray[OneDimension]
    """`KRG`: the gas relative permeability at `SGU`."""

    gas_relperm_at_critical_oil: NumberArray[OneDimension]
    """`KRGR`: the gas relative permeability at the critical oil-in-gas saturation."""

    maximum_oil_water_capillary_pressure: NumberArray[OneDimension]
    """`PCW`: the oil-water capillary pressure at its largest."""

    maximum_gas_oil_capillary_pressure: NumberArray[OneDimension]
    """`PCG`: the gas-oil capillary pressure at its largest."""

    three_point: Boolean
    """Whether the critical saturations are scaled too (`SCALECRS YES`)."""

    def repeat(self, count: Integer) -> "CellEndpoints":
        """
        Returns the end-points with each cell's repeated `count` times in a row, as when every
        cell is sampled at several depths. An array that holds a single value is passed through.

        :param count: Number of times to repeat each cell.
        :returns: End-points with `count` times as many values.
        """
        return CellEndpoints(
            *(  # type: ignore[arg-type]
                np.repeat(value, count)
                if isinstance(value, np.ndarray) and value.size != 1
                else value
                for value in self
            )
        )

    def select(self, cells: IntArray[OneDimension]) -> "CellEndpoints":
        """
        Returns the end-points of some of the cells.

        :param cells: Indices of the cells, in the order they should come out.
        :returns: End-points with one value for each of those cells. An array that holds a single
            value is passed through, not copied.
        """
        return CellEndpoints(
            *(  # type: ignore[arg-type]
                value[cells] if isinstance(value, np.ndarray) and value.size != 1 else value
                for value in self
            )
        )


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


class TableAxisBuffers(typing.NamedTuple):
    """
    Buffers that scaling reuses for every curve and every call, sized to the largest group of
    cells, so that scaling allocates nothing of its own.
    """

    axis_saturation: NumberArray[OneDimension]
    """The saturation to read the table at, for each cell."""

    axis_slope: NumberArray[OneDimension]
    """The derivative of that saturation with respect to the saturation the curve is queried at."""


def make_table_axis_buffers(*, size: Integer, dtype: npt.DTypeLike) -> TableAxisBuffers:
    """
    Returns axis buffers for scaling up to `size` cells at once.

    :param size: The largest number of cells scaled in one call.
    :param dtype: Floating-point type of the buffers.
    :returns: The buffers.
    """
    return TableAxisBuffers(
        axis_saturation=np.empty(size, dtype=dtype),  # type: ignore[arg-type]
        axis_slope=np.empty(size, dtype=dtype),  # type: ignore[arg-type]
    )


IDENTITY_TOLERANCE = 1e-6
"""How close a cell's end-point is to its table's for the cell to count as using the table's own."""

SATURATION_FIELDS = (
    "connate_water",
    "critical_water",
    "maximum_water",
    "connate_gas",
    "critical_gas",
    "maximum_gas",
    "critical_oil_water",
    "critical_oil_gas",
)
"""The saturation end-points that a relative permeability table has of its own."""

VALUE_FIELDS = (
    "maximum_water_relperm",
    "water_relperm_at_critical_oil",
    "maximum_oil_relperm",
    "oil_relperm_at_critical_water",
    "oil_relperm_at_critical_gas",
    "maximum_gas_relperm",
    "gas_relperm_at_critical_oil",
    "maximum_oil_water_capillary_pressure",
    "maximum_gas_oil_capillary_pressure",
)
"""The end-points that scale the height of a curve. `NaN` where a cell has none."""


def get_table_saturations(table: "RelativePermeabilityTable") -> dict[str, Number]:
    """Returns the saturation end-points of a relative permeability table, by `CellEndpoints` name."""
    return {
        "connate_water": table.get_connate_water_saturation(),
        "critical_water": table.get_critical_water_saturation(),
        "maximum_water": table.get_maximum_water_saturation(),
        "connate_gas": table.get_connate_gas_saturation(),
        "critical_gas": table.get_residual_gas_saturation(),
        "maximum_gas": table.get_maximum_gas_saturation(),
        "critical_oil_water": table.get_residual_oil_saturation_water(),
        "critical_oil_gas": table.get_residual_oil_saturation_gas(),
    }


def gather_by_region(
    *, regions: IntCellArray, values: dict[int, Number]
) -> NumberArray[OneDimension]:
    """
    Returns each cell's value, given the value of every region, in one gather.

    :param regions: Region number of every cell. Every one of them must be a key of `values`.
    :param values: The value of each region.
    :returns: The value of every cell.
    """
    lookup = np.full(int(max(values)) + 1, np.nan, dtype=np.float64)
    lookup[list(values)] = list(values.values())
    return lookup[regions]  # type: ignore[return-value]


def collapse(values: NumberArray[OneDimension]) -> NumberArray[OneDimension]:
    """Returns a one-element array if every value is the same, else the values as they are."""
    if values.size > 1 and np.all(values == values[0]):
        return values[:1].copy()  # type: ignore[return-value]
    return values


@attrs.frozen(slots=True)
class GroupedEndpoints:
    """The end-points of a simulation's cells, grouped as its saturation function regions are."""

    drainage: tuple[CellEndpoints | None, ...]
    """
    The end-points of each group's cells, in the order of the groups. `None` for a group that
    takes its table's own end-points, which is read as it always has been.
    """

    imbibition: tuple[CellEndpoints | None, ...]
    """
    The end-points of each group's imbibition curves, in the order of the groups. `None` for a
    group without hysteresis, and for one that takes its tables' own end-points. A group with
    hysteresis has both or neither, so its scanning curves are worked out in one frame.
    """

    relperm_overrides: tuple[dict[str, NumberArray[OneDimension]] | None, ...]
    """
    For each group whose relative permeability is a parametric model, the end-points it is
    evaluated with, as the keywords it takes. `None` for a group that is scaled as a table, or
    that takes its model's own parameters.
    """

    capillary_overrides: tuple[dict[str, NumberArray[OneDimension]] | None, ...]
    """The same for the capillary pressure of each group, whose water end-point is `SWLPC`."""

    imbibition_overrides: tuple[dict[str, NumberArray[OneDimension]] | None, ...]
    """
    For each group whose relative permeability is a hysteresis table built on parametric curves
    that read their imbibition end-points, those end-points as the keywords the imbibition curves
    take. `None` for any other group.
    """

    axis_buffers: TableAxisBuffers
    """Buffers for scaling, large enough for the largest group."""


def get_relperm_overrides(
    *, endpoints: CellEndpoints, size: Integer, maxima: tuple[Number, Number, Number]
) -> dict[str, NumberArray[OneDimension]]:
    """
    Returns the end-points a parametric relative permeability model is evaluated with, as the
    keywords it takes. Its curve is its parameters, so no axis map is applied.

    A cell that gives a maximum relative permeability (`KRW`, `KRO`, `KRG`) takes it, and one
    that does not keeps the model's own. A keyword no cell gives is left out, so the model
    reads its own number.

    :param endpoints: The end-points of the cells.
    :param size: Number of cells, which every array is broadcast to without copying.
    :param maxima: The model's own water, oil and gas maxima, which a cell that gives none keeps.
    :returns: `swc` (the critical water saturation), `sorw`, `sorg` and `sgr`, per cell, and
        the maxima that some cell gives.
    """
    shape = (int(size),)
    overrides = typing.cast(
        "dict[str, NumberArray[OneDimension]]",
        {
            "irreducible_water_saturation": np.broadcast_to(endpoints.critical_water, shape),
            "residual_oil_saturation_water": np.broadcast_to(endpoints.critical_oil_water, shape),
            "residual_oil_saturation_gas": np.broadcast_to(endpoints.critical_oil_gas, shape),
            "residual_gas_saturation": np.broadcast_to(endpoints.critical_gas, shape),
        },
    )
    for keyword, given, own in (
        ("maximum_water_relperm", endpoints.maximum_water_relperm, maxima[0]),
        ("maximum_oil_relperm", endpoints.maximum_oil_relperm, maxima[1]),
        ("maximum_gas_relperm", endpoints.maximum_gas_relperm, maxima[2]),
    ):
        missing = np.isnan(given)
        if missing.all():
            continue
        overrides[keyword] = np.broadcast_to(np.where(missing, np.float64(own), given), shape)  # type: ignore[assignment]
    return overrides


def get_imbibition_overrides(
    *, endpoints: CellEndpoints, size: Integer, table: "RelativePermeabilityTable"
) -> dict[str, NumberArray[OneDimension]] | None:
    """
    Returns the end-points the imbibition curves of a hysteresis table built on parametric models
    are evaluated with, as the keywords they take, or `None` for a table that does not read them.

    :param endpoints: The imbibition end-points of the cells.
    :param size: Number of cells.
    :param table: The relative permeability table of the cells' region.
    :returns: The keywords of `get_relperm_overrides`, a cell that gives no maximum keeping the
        imbibition table's own.
    """
    from bores.blackoil.satfunc.relperm.hysteresis.base import HysteresisRelPermTable

    if not isinstance(table, HysteresisRelPermTable) or not table.scales_parametric_imbibition:
        return None
    oil_water = table.oil_water_imbibition_table or table.oil_water_drainage_table
    gas_oil = table.gas_oil_imbibition_table or table.gas_oil_drainage_table
    return get_relperm_overrides(
        endpoints=endpoints,
        size=size,
        maxima=(
            oil_water.get_water_relperm_endpoint(),
            oil_water.get_oil_relperm_endpoint(),
            gas_oil.get_gas_relperm_endpoint(),
        ),
    )


def get_capillary_overrides(
    *, endpoints: CellEndpoints, size: Integer
) -> dict[str, NumberArray[OneDimension]]:
    """
    Returns the end-points a parametric capillary pressure model is evaluated with. Its water
    and gas end-points are the connate ones (`SWLPC` and `SGLPC`), never the critical ones.

    :param endpoints: The end-points of the cells.
    :param size: Number of cells, which every array is broadcast to without copying.
    :returns: The same keywords as `get_relperm_overrides`, per cell.
    """
    shape = (int(size),)
    return typing.cast(
        "dict[str, NumberArray[OneDimension]]",
        {
            "irreducible_water_saturation": np.broadcast_to(
                endpoints.capillary_connate_water, shape
            ),
            "residual_oil_saturation_water": np.broadcast_to(endpoints.critical_oil_water, shape),
            "residual_oil_saturation_gas": np.broadcast_to(endpoints.critical_oil_gas, shape),
            "residual_gas_saturation": np.broadcast_to(endpoints.capillary_connate_gas, shape),
        },
    )


def pick(
    endpoints: CellEndpoints,
    cells: "IntArray[OneDimension] | BooleanArray[OneDimension] | slice | None",
) -> CellEndpoints:
    """
    Returns the end-points of some cells.

    :param endpoints: End-points of every cell.
    :param cells: Indices or a mask of the cells, a slice, or `None` for all of them.
    :returns: The end-points of those cells.
    """
    if cells is None or isinstance(cells, slice):
        return endpoints
    indices = np.flatnonzero(cells) if cells.dtype == np.bool_ else cells
    return endpoints.select(indices)  # type: ignore[arg-type]
