"""
Building the end-points that scale each cell's saturation functions, and what scaling needs of the rock and the tables.

`SWATINIT` behaviour followed: the initial water saturation of a cell is kept, and the oil-water
capillary pressure curve of the cell is scaled so that it is in equilibrium at that saturation.
This is the documented behaviour of the keyword. No primary paper is cited (to verify).
"""

import typing
import warnings

import attrs
import numpy as np

from bores.blackoil.satfunc.scaling.endpoints import (
    IDENTITY_TOLERANCE,
    VALUE_FIELDS,
    CellEndpoints,
    GroupedEndpoints,
    collapse,
    gather_by_region,
    get_capillary_overrides,
    get_imbibition_overrides,
    get_relperm_overrides,
    get_table_saturations,
    make_table_axis_buffers,
    pick,
)
from bores.schedule.changes import list_names
from bores.types import (
    Boolean,
    BooleanArray,
    FluidPhase,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
)

if typing.TYPE_CHECKING:
    from bores.blackoil.satfunc.capillary_pressure.tables import CapillaryPressureTable
    from bores.blackoil.satfunc.regions import SatFunc
    from bores.blackoil.satfunc.relperm.tables import RelativePermeabilityTable
    from bores.reservoir.regions import RegionGroups
    from bores.reservoir.rock.model import Rock
    from bores.validation import ValidationReport

__all__ = [
    "EndpointScaling",
    "build_endpoint_scaling",
    "capillary_pressure_uses_rock",
    "check_capillary_keywords_have_curves",
    "get_jfunction_capillary_maxima",
    "get_leverett_rock_arguments",
    "get_leverett_rock_arguments_by_group",
    "get_maximum_gas_oil_capillary_pressure",
    "get_maximum_water_capillary_pressure",
    "get_table_endpoints",
    "is_scalable",
    "resolve_imbibition_endpoints",
]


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

    imbibition: CellEndpoints | None = None
    """
    End-points of every cell's imbibition curves, from the `I*` arrays and, where a cell has
    none, from its `IMBNUM` table. `None` without hysteresis.
    """

    def select(
        self, cells: "IntArray[OneDimension] | BooleanArray[OneDimension] | slice | None"
    ) -> CellEndpoints:
        """
        Returns the end-points of some cells.

        :param cells: Indices or a mask of the cells, a slice, or `None` for all of them.
        :returns: The end-points of those cells.
        """
        return pick(endpoints=self.drainage, cells=cells)

    def for_groups(self, *, region_groups: "RegionGroups", satfunc: "SatFunc") -> GroupedEndpoints:
        """
        Splits the end-points as the regions are grouped. A group whose cells all have their
        tables' own end-points, and no relative permeability or capillary pressure values, gets
        `None`. A group with hysteresis is scaled when either its drainage or its imbibition
        end-points differ from those of their tables, and then gets both.

        :param region_groups: The cells grouped by region.
        :param satfunc: The saturation functions the groups are evaluated with.
        :returns: The end-points of each group and the axis buffers to scale them with.
        """
        drainage_groups: list[CellEndpoints | None] = []
        relperm_overrides: list[dict[str, NumberArray[OneDimension]] | None] = []
        capillary_overrides: list[dict[str, NumberArray[OneDimension]] | None] = []
        imbibition_overrides: list[dict[str, NumberArray[OneDimension]] | None] = []
        imbibition_groups: list[CellEndpoints | None] = []
        largest = 1
        for saturation_region, imbibition_region, cells in zip(
            region_groups.saturation_regions,
            region_groups.imbibition_regions,
            region_groups.cell_indices,
            strict=True,
        ):
            size = self.n_cells if cells is None else len(cells)
            largest = max(largest, size)
            drainage = self.select(cells)
            resolved = satfunc.resolve(saturation_region, imbibition_region)
            table = resolved.relative_permeability
            scaled = not is_table_own(endpoints=drainage, table=table)
            imbibition = None
            if self.imbibition is not None and satfunc.hysteresis is not None:
                imbibition = pick(endpoints=self.imbibition, cells=cells)
                imbibition_table = satfunc.region(imbibition_region).relative_permeability
                scaled = scaled or not is_table_own(endpoints=imbibition, table=imbibition_table)

            drainage_groups.append(drainage if scaled else None)
            parametric = scaled and not is_scalable(table)
            relperm_overrides.append(
                get_relperm_overrides(
                    endpoints=drainage,
                    size=size,
                    maxima=(
                        table.get_water_relperm_endpoint(),
                        table.get_oil_relperm_endpoint(),
                        table.get_gas_relperm_endpoint(),
                    ),
                )
                if parametric
                else None
            )
            imbibition_overrides.append(
                get_imbibition_overrides(endpoints=imbibition, size=size, table=table)
                if parametric and imbibition is not None
                else None
            )
            capillary_overrides.append(
                get_capillary_overrides(endpoints=drainage, size=size)
                if scaled
                and resolved.capillary_pressure is not None
                and not is_scalable(resolved.capillary_pressure)
                else None
            )
            imbibition_groups.append(imbibition if scaled else None)
        return GroupedEndpoints(
            drainage=tuple(drainage_groups),
            imbibition=tuple(imbibition_groups),
            relperm_overrides=tuple(relperm_overrides),
            capillary_overrides=tuple(capillary_overrides),
            imbibition_overrides=tuple(imbibition_overrides),
            axis_buffers=make_table_axis_buffers(size=largest, dtype=np.float64),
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


def get_table_endpoints(
    table: "RelativePermeabilityTable", *, three_point: Boolean = False
) -> CellEndpoints:
    """
    Returns a table's own end-points as those of a cell, one shared value each and no value to
    scale a curve to, for a curve whose cells give none of their own.

    :param table: The relative permeability table.
    :param three_point: Whether the critical saturations are scaled too.
    :returns: The end-points.
    """
    own = get_table_saturations(table)
    return CellEndpoints(
        **{name: np.full(1, value, dtype=np.float64) for name, value in own.items()},
        capillary_connate_water=np.full(1, own["connate_water"], dtype=np.float64),
        capillary_connate_gas=np.full(1, own["connate_gas"], dtype=np.float64),
        **{name: np.full(1, np.nan) for name in VALUE_FIELDS},
        three_point=three_point,
    )  # type: ignore[arg-type]


def is_scalable(table: "RelativePermeabilityTable | CapillaryPressureTable | None") -> Boolean:
    """
    Returns whether a table's curves are read through each cell's end-points: tabulated curves
    are, drainage ones and those of a hysteresis table alike. A parametric model takes its
    saturations as its own parameters instead.

    :param table: A relative permeability or capillary pressure table, or `None`.
    :returns: Whether `endpoints=` scales it.
    """
    from bores.blackoil.satfunc.capillary_pressure.hysteresis.base import (
        HysteresisCapillaryPressureTable,
    )
    from bores.blackoil.satfunc.capillary_pressure.tables import (
        ThreePhaseCapillaryPressureTable,
        TwoPhaseCapillaryPressureTable,
    )
    from bores.blackoil.satfunc.relperm.hysteresis.base import HysteresisRelPermTable
    from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable

    if isinstance(
        table,
        (
            ThreePhaseRelPermTable,
            ThreePhaseCapillaryPressureTable,
            TwoPhaseRelPermTable,
            TwoPhaseCapillaryPressureTable,
        ),
    ):
        return True
    if isinstance(table, (HysteresisRelPermTable, HysteresisCapillaryPressureTable)):
        return table.has_tabular_curves()
    return False


def warn_on_unscaled_tables(tables: dict[int, "RelativePermeabilityTable"]) -> None:
    """
    Warns that a region's relative permeability is not scaled to its end-points, naming the
    regions. Tabulated curves are, a hysteresis table's included, and a parametric model takes the
    end-points as its parameters. Only a hysteresis table built on parametric curves is left.

    :param tables: The relative permeability table each region's cells are evaluated with.
    """
    from bores.blackoil.satfunc.relperm.hysteresis.base import HysteresisRelPermTable

    unscaled = sorted(
        region
        for region, table in tables.items()
        if isinstance(table, HysteresisRelPermTable)
        and not is_scalable(table)
        and not table.scales_parametric_imbibition
    )
    if unscaled:
        warnings.warn(
            f"End point scaling does not rescale the relative permeability curves of saturation "
            f"regions {unscaled}, because they are hysteresis tables built on parametric models, "
            f"which only the blended Killough model scales.",
            UserWarning,
            stacklevel=3,
        )


IMBIBITION_SATURATION_FIELDS: tuple[tuple[str, str], ...] = (
    ("connate_water", "connate_water_saturation"),
    ("critical_water", "critical_water_saturation"),
    ("maximum_water", "maximum_water_saturation"),
    ("connate_gas", "connate_gas_saturation"),
    ("critical_gas", "critical_gas_saturation"),
    ("maximum_gas", "maximum_gas_saturation"),
    ("critical_oil_water", "residual_oil_saturation_water"),
    ("critical_oil_gas", "residual_oil_saturation_gas"),
)
"""Each imbibition saturation end-point, by its `CellEndpoints` and `ImbibitionEndpoints` names."""

IMBIBITION_VALUE_FIELDS: tuple[tuple[str, str], ...] = (
    ("maximum_water_relperm", "maximum_water_relative_permeability"),
    ("water_relperm_at_critical_oil", "water_relative_permeability_at_residual_oil"),
    ("maximum_oil_relperm", "maximum_oil_relative_permeability"),
    ("oil_relperm_at_critical_water", "oil_relative_permeability_at_critical_water"),
    ("oil_relperm_at_critical_gas", "oil_relative_permeability_at_critical_gas"),
    ("maximum_gas_relperm", "maximum_gas_relative_permeability"),
    ("gas_relperm_at_critical_oil", "gas_relative_permeability_at_residual_oil"),
    ("maximum_oil_water_capillary_pressure", "maximum_oil_water_capillary_pressure"),
    ("maximum_gas_oil_capillary_pressure", "maximum_gas_oil_capillary_pressure"),
)
"""Each imbibition curve height, by its `CellEndpoints` and `ImbibitionEndpoints` names."""


def resolve_imbibition_endpoints(
    *,
    rock: "Rock",
    satfunc: "SatFunc",
    imbibition_region: IntCellArray,
) -> CellEndpoints:
    """
    Resolves the end-points of every cell's imbibition curves, from the rock's `I*` arrays and,
    where a cell has none, from the relative permeability table of its `IMBNUM` region, as
    Eclipse does. An `ISWLPC` or `ISGLPC` a cell does not give is its imbibition connate
    saturation. A curve height a cell does not give is `NaN`, so that curve keeps its table's.

    :param rock: The rock, whose `imbibition_endpoints` are read.
    :param satfunc: The saturation functions, by region.
    :param imbibition_region: `IMBNUM` of every cell.
    :returns: The imbibition end-points of every cell.
    """
    given = rock.imbibition_endpoints
    own = {
        int(region): get_table_saturations(satfunc.region(region).relative_permeability)
        for region in np.unique(imbibition_region)
    }
    resolved: dict[str, NumberArray[OneDimension]] = {}
    for name, field in IMBIBITION_SATURATION_FIELDS:
        filled = gather_by_region(
            regions=imbibition_region,
            values={region: saturations[name] for region, saturations in own.items()},
        )
        array = getattr(given, field) if given is not None else None
        if array is not None:
            values = np.asarray(array, dtype=np.float64)
            filled = np.where(np.isnan(values), filled, values)
        resolved[name] = filled  # type: ignore[assignment]

    for name, field, connate in (
        ("capillary_connate_water", "capillary_connate_water_saturation", "connate_water"),
        ("capillary_connate_gas", "capillary_connate_gas_saturation", "connate_gas"),
    ):
        array = getattr(given, field) if given is not None else None
        if array is None:
            resolved[name] = resolved[connate]
        else:
            values = np.asarray(array, dtype=np.float64)
            resolved[name] = np.where(np.isnan(values), resolved[connate], values)  # type: ignore[assignment]

    for name, field in IMBIBITION_VALUE_FIELDS:
        array = getattr(given, field) if given is not None else None
        resolved[name] = (  # type: ignore[assignment]
            np.full(1, np.nan) if array is None else np.ascontiguousarray(array, dtype=np.float64)
        )
    return CellEndpoints(
        **{name: collapse(array) for name, array in resolved.items()},
        three_point=rock.scale_critical_saturations,
    )  # type: ignore[arg-type]


def get_maximum_water_capillary_pressure(
    capillary_pressure: "CapillaryPressureTable | None",
) -> tuple[Number, str] | None:
    """
    Returns the largest absolute pressure of the water curve of a tabulated capillary pressure
    table, which a cell's `PCW` is a multiple of, and the key its pressure is returned under
    (`oil_water`, or `gas_water` for a table with no oil). `None` for a table without one.
    """
    from bores.blackoil.satfunc.capillary_pressure.tables import (
        ThreePhaseCapillaryPressureTable,
        TwoPhaseCapillaryPressureTable,
    )

    if isinstance(capillary_pressure, ThreePhaseCapillaryPressureTable):
        table, key = capillary_pressure.oil_water_table, "oil_water"
    elif isinstance(capillary_pressure, TwoPhaseCapillaryPressureTable):
        phases = {capillary_pressure.wetting_phase, capillary_pressure.non_wetting_phase}
        if phases == {FluidPhase.WATER, FluidPhase.OIL}:
            table, key = capillary_pressure, "oil_water"
        elif phases == {FluidPhase.WATER, FluidPhase.GAS}:
            table, key = capillary_pressure, "gas_water"
        else:
            return None
    else:
        return None
    return np.max(np.abs(table.capillary_pressure)), key


def get_maximum_gas_oil_capillary_pressure(
    capillary_pressure: "CapillaryPressureTable | None",
) -> tuple[Number, str] | None:
    """
    Returns the largest absolute pressure of the gas-oil curve of a tabulated capillary pressure
    table, which a cell's `PCG` is a multiple of, and the key its pressure is returned under.
    `None` for a table without one.
    """
    from bores.blackoil.satfunc.capillary_pressure.tables import (
        ThreePhaseCapillaryPressureTable,
        TwoPhaseCapillaryPressureTable,
    )

    if isinstance(capillary_pressure, ThreePhaseCapillaryPressureTable):
        table = capillary_pressure.gas_oil_table
    elif isinstance(capillary_pressure, TwoPhaseCapillaryPressureTable) and {
        capillary_pressure.wetting_phase,
        capillary_pressure.non_wetting_phase,
    } == {FluidPhase.OIL, FluidPhase.GAS}:
        table = capillary_pressure
    else:
        return None
    return np.max(np.abs(table.capillary_pressure)), "gas_oil"


def get_jfunction_capillary_maxima(
    *, rock: "Rock", satfunc: "SatFunc", saturation_region: IntCellArray
) -> dict[str, NumberArray[OneDimension]]:
    """
    Returns the `PCW` and `PCG` that the rock's `JFUNC` gives each cell: its tables' largest `J`
    times the cell's `sigma * U * phi**beta / K**alpha`. `NaN` where a cell's region has no
    tabulated curve to scale.

    :param rock: The rock, whose `j_function`, porosity and permeability are read.
    :param satfunc: The saturation functions, by region.
    :param saturation_region: `SATNUM` of every cell.
    :returns: The heights by `CellEndpoints` field name, only for the curves `JFUNC` names.
    """
    j_function = rock.j_function
    assert j_function is not None
    permeability = rock.absolute_permeability
    regions = np.unique(saturation_region)
    heights: dict[str, NumberArray[OneDimension]] = {}
    for field, applies, tension, find in (
        (
            "maximum_oil_water_capillary_pressure",
            j_function.scales_water,
            j_function.oil_water_surface_tension,
            get_maximum_water_capillary_pressure,
        ),
        (
            "maximum_gas_oil_capillary_pressure",
            j_function.scales_gas,
            j_function.gas_oil_surface_tension,
            get_maximum_gas_oil_capillary_pressure,
        ),
    ):
        if not applies:
            continue
        maxima: dict[int, Number] = {}
        for region in regions.tolist():
            found = find(satfunc.region(region).capillary_pressure)
            maxima[region] = np.nan if found is None else found[0]
        factor = j_function.get_capillary_pressure_scale(
            surface_tension=tension,  # type: ignore[arg-type]
            porosity=rock.porosity,
            permeability_x=permeability.x,
            permeability_y=permeability.y,
            permeability_z=permeability.z,
            unit_system=rock.unit_system,
        )
        heights[field] = gather_by_region(regions=saturation_region, values=maxima) * factor  # type: ignore[assignment]
    return heights


def capillary_pressure_uses_rock(capillary_pressure: "CapillaryPressureTable | None") -> Boolean:
    """Returns whether a capillary pressure table computes its curve from the cell's rock."""
    from bores.blackoil.satfunc.capillary_pressure.models.leverett_j import (
        LeverettJCapillaryPressureTable,
    )

    return isinstance(capillary_pressure, LeverettJCapillaryPressureTable)


def get_leverett_rock_arguments(
    *, rock: "Rock", cells: "IntArray[OneDimension] | BooleanArray[OneDimension] | slice | None"
) -> dict[str, NumberArray[OneDimension]]:
    """
    Returns each cell's porosity and permeability under the keywords a Leverett J-function
    capillary pressure table is evaluated with. Its permeability is the mean of the horizontal
    ones, `(PERMX + PERMY) / 2`, as `JFUNC` reads by default.

    :param rock: The rock.
    :param cells: Indices or a mask of the cells, a slice, or `None` for all of them.
    :returns: `porosity` and `permeability`, one value per cell.
    """
    permeability = rock.absolute_permeability
    horizontal = 0.5 * (permeability.x + permeability.y)
    index = slice(None) if cells is None else cells
    return typing.cast(
        "dict[str, NumberArray[OneDimension]]",
        {"porosity": rock.porosity[index], "permeability": horizontal[index]},
    )


def get_leverett_rock_arguments_by_group(
    *, rock: "Rock", satfunc: "SatFunc", region_groups: "RegionGroups"
) -> tuple[dict[str, NumberArray[OneDimension]] | None, ...] | None:
    """
    Returns, for each region group, the porosity and permeability of its cells where its
    capillary pressure depends on them (a Leverett J-function), and `None` elsewhere.

    :param rock: The rock.
    :param satfunc: The saturation functions, by region.
    :param region_groups: The cells grouped by region.
    :returns: One entry per group, or `None` when no group's capillary pressure depends on the
        rock, so that there is nothing to pass on.
    """
    groups = tuple(
        get_leverett_rock_arguments(rock=rock, cells=cells)  # type: ignore[arg-type]
        if capillary_pressure_uses_rock(satfunc.resolve(saturation, imbibition).capillary_pressure)
        else None
        for saturation, imbibition, cells in zip(
            region_groups.saturation_regions,
            region_groups.imbibition_regions,
            region_groups.cell_indices,
            strict=True,
        )
    )
    return groups if any(group is not None for group in groups) else None


def check_capillary_keywords_have_curves(
    *,
    rock: "Rock",
    satfunc: "SatFunc",
    saturation_region: IntCellArray | None,
    report: "ValidationReport",
) -> None:
    """
    Reports what the rock's `JFUNC` and `SWATINIT` cannot do with the capillary pressure tables
    of the regions they apply to: they scale a tabulated curve, so a region with none (or with a
    Leverett J-function model, which already depends on the rock) is left as it is.

    :param rock: The rock, whose `j_function` and `initial_water_saturation` are read.
    :param satfunc: The saturation functions, by region.
    :param saturation_region: `SATNUM` of every cell, `None` for one region.
    :param report: Report to add findings to.
    """
    from bores.blackoil.satfunc.capillary_pressure.models.leverett_j import (
        LeverettJCapillaryPressureTable,
    )

    j_function = rock.j_function
    initial_water = rock.initial_water_saturation
    if j_function is None and initial_water is None:
        return
    wants_initial = initial_water is not None and bool(np.isfinite(initial_water).any())
    if j_function is None and not wants_initial:
        return

    n_cells = len(rock.porosity)
    regions = np.ones(n_cells, dtype=np.int32) if saturation_region is None else saturation_region
    leverett_regions: list[str] = []
    unscaled_curves: dict[str, list[str]] = {}
    unscaled_initial_water: list[str] = []
    for region in np.unique(regions).tolist():
        if region not in satfunc.tables:
            continue

        pressure = satfunc.region(region).capillary_pressure
        if j_function is not None:
            if isinstance(pressure, LeverettJCapillaryPressureTable):
                leverett_regions.append(str(region))
                continue

            for curve, applies, found in (
                (
                    "oil-water",
                    j_function.scales_water,
                    get_maximum_water_capillary_pressure(pressure),
                ),
                (
                    "gas-oil",
                    j_function.scales_gas,
                    get_maximum_gas_oil_capillary_pressure(pressure),
                ),
            ):
                if applies and found is None:
                    unscaled_curves.setdefault(curve, []).append(str(region))

        if wants_initial and get_maximum_water_capillary_pressure(pressure) is None:
            held = initial_water[regions == region]  # type: ignore[index]
            count = int(np.count_nonzero(np.isfinite(held)))
            if count:
                unscaled_initial_water.append(f"{region} ({count} cell(s))")

    if leverett_regions:
        report.warn(
            source="Rock",
            message=f"`JFUNC` is in the deck, but the capillary pressure of saturation region(s) "
            f"{list_names(leverett_regions)} ({len(leverett_regions)} in all) is a Leverett "
            "J-function model that already depends on porosity and permeability, so `JFUNC` "
            "has no effect there.",
        )

    for curve, curve_regions in unscaled_curves.items():
        report.warn(
            source="Rock",
            message=f"`JFUNC` scales the {curve} curve, but saturation region(s) "
            f"{list_names(curve_regions)} ({len(curve_regions)} in all) have no tabulated "
            f"{curve} capillary pressure curve, so it has no effect there.",
        )

    if unscaled_initial_water:
        report.warn(
            source="Rock",
            message=f"`SWATINIT` is given in saturation region(s) "
            f"{list_names(unscaled_initial_water)} ({len(unscaled_initial_water)} in all), "
            "which have no tabulated water capillary pressure curve to scale, so those cells "
            "keep the saturation equilibrium gives them.",
        )


def build_endpoint_scaling(
    *,
    rock: "Rock",
    satfunc: "SatFunc",
    saturation_region: IntCellArray,
    imbibition_region: IntCellArray | None = None,
) -> EndpointScaling | None:
    """
    Resolves the end-points of every cell from the rock, filling what it does not give from the
    cell's own saturation function table.

    With hysteresis, and `imbibition_region` given, the imbibition curves get their own
    end-points, from the rock's `I*` arrays and the cell's `IMBNUM` table (see
    `resolve_imbibition_endpoints`).

    :param rock: The rock, whose end-point arrays, `drainage_endpoints` and
        `imbibition_endpoints` are read.
    :param satfunc: The saturation functions, by region.
    :param saturation_region: `SATNUM` of every cell.
    :param imbibition_region: `IMBNUM` of every cell. Without it the imbibition curves are not
        scaled, which is all an initialization needs, since it starts on the drainage curves.
    :returns: The end-points, or `None` if scaling is off. Scaling is off when
        `rock.endpoint_scaling` is `False`, and, when it is left to decide (`None`), when no cell
        differs from its tables.
    """
    if rock.endpoint_scaling is False:
        return None

    n_cells = len(saturation_region)
    given = {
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
    resolved: dict[str, NumberArray[OneDimension]] = {}
    tables = {
        int(region): satfunc.region(region).relative_permeability
        for region in np.unique(saturation_region)
    }
    own = {region: get_table_saturations(table) for region, table in tables.items()}
    for name, values in given.items():
        if values is not None:
            resolved[name] = np.ascontiguousarray(values, dtype=np.float64)  # type: ignore[assignment]
            continue

        # What the deck did not give is the table's own. A capillary pressure curve's
        # connate saturation (`SWLPC`, `SGLPC`) defaults to the cell's own `SWL` or `SGL`.
        if name in ("capillary_connate_water", "capillary_connate_gas"):
            resolved[name] = resolved[name.removeprefix("capillary_")]
            continue
        table_name = name
        resolved[name] = gather_by_region(
            regions=saturation_region,
            values={region: saturations[table_name] for region, saturations in own.items()},
        )

    values = rock.drainage_endpoints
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
        resolved[name] = (  # type: ignore[assignment]
            np.full(1, np.nan) if array is None else np.ascontiguousarray(array, dtype=np.float64)
        )

    if rock.j_function is not None:
        replaced = 0
        for name, height in get_jfunction_capillary_maxima(
            rock=rock, satfunc=satfunc, saturation_region=saturation_region
        ).items():
            given_height = resolved[name]
            replaced += np.count_nonzero(np.isfinite(given_height) & np.isfinite(height))
            resolved[name] = np.where(np.isnan(given_height), height, given_height)  # type: ignore[assignment]
        if replaced:
            warnings.warn(
                f"`PCW` or `PCG` is given in {replaced} cell(s) that `JFUNC` also sets the height "
                "of, so the given value is used there.",
                category=UserWarning,
                stacklevel=2,
            )

    endpoints = CellEndpoints(
        **{name: collapse(array) for name, array in resolved.items()},
        three_point=rock.scale_critical_saturations,
    )
    imbibition = (
        resolve_imbibition_endpoints(
            rock=rock, satfunc=satfunc, imbibition_region=imbibition_region
        )
        if satfunc.hysteresis is not None and imbibition_region is not None
        else None
    )
    scaling = EndpointScaling(drainage=endpoints, n_cells=n_cells, imbibition=imbibition)
    if (
        rock.endpoint_scaling is None
        and all(
            is_table_own(
                endpoints=scaling.select(np.flatnonzero(saturation_region == region)),  # type: ignore[arg-type]
                table=table,
            )
            for region, table in tables.items()
        )
        and (
            imbibition is None
            or imbibition_region is None
            or all(
                is_table_own(
                    endpoints=pick(
                        endpoints=imbibition,
                        cells=np.flatnonzero(imbibition_region == region),  # type: ignore[arg-type]
                    ),
                    table=satfunc.region(region).relative_permeability,
                )
                for region in np.unique(imbibition_region)
            )
        )
    ):
        return None

    if satfunc.hysteresis is not None and imbibition_region is not None:
        # The cells of a region are evaluated with its drainage tables paired with the
        # imbibition tables of their own `IMBNUM`, so it is those pairs that must scale.
        evaluated: dict[int, RelativePermeabilityTable] = {}
        pairs = np.unique(np.stack((saturation_region, imbibition_region), axis=1), axis=0)
        for region, imbibition_number in pairs.tolist():
            table = satfunc.resolve(region, imbibition_number).relative_permeability
            if region not in evaluated or is_scalable(evaluated[region]):
                evaluated[region] = table
        warn_on_unscaled_tables(evaluated)
    else:
        warn_on_unscaled_tables(tables)
    return scaling
