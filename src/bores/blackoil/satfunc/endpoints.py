"""The end-points that scale a saturation function to a cell, and the table's own to scale from."""

import typing
import warnings

import attrs
import numpy as np

from bores.types import (
    Boolean,
    BooleanArray,
    FloatArray,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    OneDimension,
)

if typing.TYPE_CHECKING:
    from bores.blackoil.satfunc.regions import SatFunc
    from bores.blackoil.satfunc.relperm.tables import RelativePermeabilityTable
    from bores.reservoir.regions import RegionGroups
    from bores.reservoir.rock.model import Rock

__all__ = [
    "CellEndpoints",
    "EndpointScaling",
    "GroupedEndpoints",
    "ScalingScratch",
    "TableCurve",
    "build_endpoint_scaling",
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

    def repeat(self, count: int) -> "CellEndpoints":
        """
        Returns the end-points with each cell's repeated `count` times in a row, as when every
        cell is sampled at several depths. An array that holds a single value is passed through.

        :param count: Number of times to repeat each cell.
        :returns: End-points with `count` times as many values.
        """
        return CellEndpoints(
            *(
                np.repeat(value, count)
                if isinstance(value, np.ndarray) and value.size != 1
                else value
                for value in self
            )
        )  # type: ignore[arg-type]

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


def collapse(values: FloatArray[OneDimension]) -> FloatArray[OneDimension]:
    """Returns a one-element array if every value is the same, else the values as they are."""
    if values.size > 1 and np.all(values == values[0]):
        return values[:1].copy()
    return values


@attrs.frozen(slots=True)
class GroupedEndpoints:
    """The end-points of a simulation's cells, grouped as its saturation function regions are."""

    drainage: tuple[CellEndpoints | None, ...]
    """
    The end-points of each group's cells, in the order of the groups. `None` for a group that
    takes its table's own end-points, which is read as it always has been.
    """

    scratch: ScalingScratch
    """Buffers for scaling, large enough for the largest group."""


@attrs.frozen(slots=True)
class EndpointScaling:
    """
    The end-points that scale each cell's saturation functions, resolved for the whole grid. A
    saturation the deck does not give is that of the cell's own table. Built once for a case, and
    shared by the initialization and the simulator so both see the same curves.
    """

    drainage: CellEndpoints
    """End-points of every cell, each array one value per cell or a single shared value."""

    n_cells: Integer
    """Number of cells."""

    def select(
        self, cells: "IntArray[OneDimension] | BooleanArray[OneDimension] | slice | None"
    ) -> CellEndpoints:
        """
        Returns the end-points of some cells.

        :param cells: Indices or a mask of the cells, a slice, or `None` for all of them.
        :returns: The end-points of those cells.
        """
        if cells is None or isinstance(cells, slice):
            return self.drainage
        indices = np.flatnonzero(cells) if cells.dtype == np.bool_ else cells
        return self.drainage.select(indices)

    def for_groups(self, *, region_groups: "RegionGroups", satfunc: "SatFunc") -> GroupedEndpoints:
        """
        Splits the end-points as the regions are grouped. A group whose cells all have their
        table's own end-points, and no relative permeability or capillary pressure values, gets
        `None`.

        :param region_groups: The cells grouped by region.
        :param satfunc: The saturation functions the groups are evaluated with.
        :returns: The end-points of each group and the scratch buffers to scale them with.
        """
        groups: list[CellEndpoints | None] = []
        largest = 1
        for saturation_region, imbibition_region, cells in zip(
            region_groups.saturation_regions,
            region_groups.imbibition_regions,
            region_groups.cell_indices,
            strict=True,
        ):
            largest = max(largest, self.n_cells if cells is None else len(cells))
            endpoints = self.select(cells)
            table = satfunc.resolve(saturation_region, imbibition_region).relative_permeability
            groups.append(None if is_table_own(endpoints, table) else endpoints)
        return GroupedEndpoints(
            drainage=tuple(groups),
            scratch=make_scaling_scratch(size=largest, dtype=np.float64),
        )


def is_table_own(endpoints: CellEndpoints, table: "RelativePermeabilityTable") -> bool:
    """Returns whether every cell has its table's end-points and no value to scale a curve to."""
    if any(not np.all(np.isnan(getattr(endpoints, name))) for name in VALUE_FIELDS):
        return False
    own = get_table_saturations(table)
    own["capillary_connate_water"] = own["connate_water"]
    own["capillary_connate_gas"] = own["connate_gas"]
    return all(
        np.all(np.abs(getattr(endpoints, name) - value) <= IDENTITY_TOLERANCE)
        for name, value in own.items()
    )


def warn_on_unscaled_tables(tables: dict[int, "RelativePermeabilityTable"]) -> None:
    """
    Warns that a region's relative permeability is not scaled to its end-points, naming the
    regions. Only tabulated curves of the drainage branch are, a parametric model takes the
    saturations as its own parameters, and the imbibition branch of a hysteresis table is not yet.
    """
    from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable

    unscaled = sorted(
        region for region, table in tables.items() if not isinstance(table, ThreePhaseRelPermTable)
    )
    if unscaled:
        warnings.warn(
            f"End point scaling does not rescale the relative permeability curves of saturation "
            f"regions {unscaled}, because they are not tabulated drainage curves. A parametric "
            "model reads its saturations as parameters, and hysteresis curves are not scaled.",
            UserWarning,
            stacklevel=3,
        )


def build_endpoint_scaling(
    *,
    rock: "Rock",
    satfunc: "SatFunc",
    saturation_region: IntCellArray,
) -> EndpointScaling | None:
    """
    Resolves the end-points of every cell from the rock, filling what it does not give from the
    cell's own saturation function table.

    :param rock: The rock, whose end-point arrays and `endpoint_values` are read.
    :param satfunc: The saturation functions, by region.
    :param saturation_region: `SATNUM` of every cell.
    :returns: The end-points, or `None` if scaling is off. Scaling is off when
        `rock.endpoint_scaling` is `False`, and, when it is left to decide (`None`), when no cell
        differs from its table.
    """
    if rock.endpoint_scaling is False:
        return None
    n_cells = len(saturation_region)
    given: dict[str, FloatArray[OneDimension] | None] = {
        "connate_water": rock.connate_water_saturation,
        "critical_water": rock.irreducible_water_saturation,
        "maximum_water": rock.maximum_water_saturation,
        "connate_gas": rock.connate_gas_saturation,
        "critical_gas": rock.residual_gas_saturation,
        "maximum_gas": rock.maximum_gas_saturation,
        "critical_oil_water": rock.residual_oil_saturation_water,
        "critical_oil_gas": rock.residual_oil_saturation_gas,
        "capillary_connate_water": rock.capillary_connate_water_saturation,
        "capillary_connate_gas": rock.capillary_connate_gas_saturation,
    }
    resolved: dict[str, FloatArray[OneDimension]] = {}
    tables = {
        int(region): satfunc.region(region).relative_permeability
        for region in np.unique(saturation_region)
    }
    for name, values in given.items():
        if values is not None:
            resolved[name] = np.ascontiguousarray(values, dtype=np.float64)
            continue
        # What the deck did not give is the table's own, which for a capillary pressure
        # curve is where its relative permeability curves start.
        table_name = {
            "capillary_connate_water": "connate_water",
            "capillary_connate_gas": "connate_gas",
        }.get(name, name)
        filled = np.empty(n_cells, dtype=np.float64)
        for region, table in tables.items():
            filled[saturation_region == region] = get_table_saturations(table)[table_name]
        resolved[name] = filled

    values = rock.endpoint_values
    for name, field in (
        ("maximum_water_relperm", "maximum_water_relative_permeability"),
        ("water_relperm_at_critical_oil", "water_relative_permeability_at_residual_oil"),
        ("maximum_oil_relperm", "maximum_oil_relative_permeability"),
        ("oil_relperm_at_critical_water", "oil_relative_permeability_at_critical_water"),
        ("oil_relperm_at_critical_gas", "oil_relative_permeability_at_critical_gas"),
        ("maximum_gas_relperm", "maximum_gas_relative_permeability"),
        ("gas_relperm_at_critical_oil", "gas_relative_permeability_at_residual_oil"),
        ("maximum_oil_water_capillary_pressure", "maximum_oil_water_capillary_pressure"),
        ("maximum_gas_oil_capillary_pressure", "maximum_gas_oil_capillary_pressure"),
    ):
        array = getattr(values, field, None) if values is not None else None
        resolved[name] = (
            np.full(1, np.nan) if array is None else np.ascontiguousarray(array, dtype=np.float64)
        )

    endpoints = CellEndpoints(
        **{name: collapse(array) for name, array in resolved.items()},
        three_point=rock.scale_critical_saturations,
    )
    scaling = EndpointScaling(drainage=endpoints, n_cells=n_cells)
    if rock.endpoint_scaling is None and all(
        is_table_own(scaling.select(np.flatnonzero(saturation_region == region)), table)
        for region, table in tables.items()
    ):
        return None
    warn_on_unscaled_tables(tables)
    return scaling
