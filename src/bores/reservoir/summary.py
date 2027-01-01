"""
Summary vectors that report on the reservoir itself: the fluids in place, the average pressure
and pore volume, and the values in individual grid cells.

Vectors come in three scopes, named by their leading letter:

- Field vectors (`F...`) cover every cell, e.g. `FOIP` for the oil in place in the whole field.
- Region vectors (`R...`) cover one fluid-in-place region, e.g. `ROIP:2`. A model with no
  fluid-in-place regions has a single region, number 1, that covers every cell.
- Block vectors (`B...`) report one grid cell. They take the cell as 0-based `i`, `j`, `k`, like
  `Grid.flat_index`, and name it with 1-based indices in their report key, e.g. `"BPR:1,1,1"` for
  the first cell.

Every volume is in the model's own unit system and is stock-tank volume (standard volume for
gas), so FIELD reports cubic feet, not barrels. This differs from the well vectors of
`bores.wells.summary`, which report stock-tank barrels of oil and water in FIELD. Pressures are oil phase pressures.
Every class has a short alias named after its deck mnemonic (`FOIP = FieldOilInPlace`).
"""

import enum
import typing

import attrs
import numpy as np

from bores.constants import c
from bores.errors import SummaryError
from bores.schedule.base import ScheduleContext
from bores.schedule.summary import Summary, SummaryReport, get_shared_value, get_workspace
from bores.types import Boolean, CellArray, IntCellArray, Integer, Number, UnitSystem

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel
    from bores.simulation.case.workspace import SimulationWorkspace

__all__ = [
    "AAQP",
    "AAQR",
    "AAQT",
    "ANQP",
    "ANQR",
    "ANQT",
    "BGKR",
    "BGSAT",
    "BOKR",
    "BOSAT",
    "BPORV",
    "BPR",
    "BPRESSUR",
    "BRS",
    "BRV",
    "BSGAS",
    "BSOIL",
    "BSWAT",
    "BWKR",
    "BWSAT",
    "FGIP",
    "FGIPG",
    "FGIPL",
    "FOIP",
    "FOIPG",
    "FOIPL",
    "FPORV",
    "FPR",
    "FPRH",
    "FPRP",
    "FWIP",
    "FWIPG",
    "FWIPL",
    "RGFR",
    "RGFT",
    "RGFTG",
    "RGFTL",
    "RGIP",
    "RGIPG",
    "RGIPL",
    "ROFR",
    "ROFT",
    "ROFTG",
    "ROFTL",
    "ROIP",
    "ROIPG",
    "ROIPL",
    "RPORV",
    "RPR",
    "RPRH",
    "RPRP",
    "RWFR",
    "RWFT",
    "RWIP",
    "RWIPG",
    "RWIPL",
    "AnalyticAquiferPressure",
    "AnalyticAquiferVector",
    "AnalyticAquiferWaterInflux",
    "AnalyticAquiferWaterRate",
    "AquiferAveragePressure",
    "AquiferVector",
    "AquiferWaterInflux",
    "AquiferWaterRate",
    "BlockGasOilRatio",
    "BlockGasRelativePermeability",
    "BlockGasSaturation",
    "BlockGasSaturationBSGAS",
    "BlockOilRelativePermeability",
    "BlockOilSaturation",
    "BlockOilSaturationBSOIL",
    "BlockPoreVolume",
    "BlockPressure",
    "BlockPressureBPRESSUR",
    "BlockVaporizedOilGasRatio",
    "BlockVector",
    "BlockWaterRelativePermeability",
    "BlockWaterSaturation",
    "BlockWaterSaturationBSWAT",
    "FieldAveragePressure",
    "FieldGasInPlace",
    "FieldGasInPlaceDissolved",
    "FieldGasInPlaceFree",
    "FieldHydrocarbonAveragePressure",
    "FieldOilInPlace",
    "FieldOilInPlaceInGas",
    "FieldOilInPlaceInOil",
    "FieldPoreVolume",
    "FieldPoreVolumeAveragePressure",
    "FieldWaterInPlace",
    "FieldWaterInPlaceInGas",
    "FieldWaterInPlaceInWater",
    "InPlaceQuantity",
    "PressureWeight",
    "RegionAveragePressure",
    "RegionFlowVector",
    "RegionGasFlowRate",
    "RegionGasFlowTotal",
    "RegionGasFlowTotalDissolved",
    "RegionGasFlowTotalFree",
    "RegionGasInPlace",
    "RegionGasInPlaceDissolved",
    "RegionGasInPlaceFree",
    "RegionHydrocarbonAveragePressure",
    "RegionOilFlowRate",
    "RegionOilFlowTotal",
    "RegionOilFlowTotalInGas",
    "RegionOilFlowTotalInOil",
    "RegionOilInPlace",
    "RegionOilInPlaceInGas",
    "RegionOilInPlaceInOil",
    "RegionPoreVolume",
    "RegionPoreVolumeAveragePressure",
    "RegionWaterFlowRate",
    "RegionWaterFlowTotal",
    "RegionWaterInPlace",
    "RegionWaterInPlaceInGas",
    "RegionWaterInPlaceInWater",
    "compute_cell_in_place",
    "get_stock_tank_barrels_per_volume",
]


class InPlaceQuantity(enum.Enum):
    """A fluid volume that a cell holds, as stock-tank (or standard) volume."""

    OIL = "oil"
    """All stock-tank oil: the oil in the oil phase plus the oil vaporized in free gas."""

    OIL_IN_OIL_PHASE = "oil_in_oil_phase"
    """Stock-tank oil that sits in the oil phase."""

    OIL_IN_GAS_PHASE = "oil_in_gas_phase"
    """Stock-tank oil vaporized in free gas. Zero where the model has no vaporized oil-gas ratio."""

    GAS = "gas"
    """All gas: free gas, plus gas dissolved in the oil, plus gas dissolved in the water."""

    GAS_IN_LIQUID = "gas_in_liquid"
    """Gas dissolved in the oil and in the water."""

    GAS_FREE = "gas_free"
    """Free gas, the gas in the gas phase."""

    WATER = "water"
    """Stock-tank water: the water in the water phase plus the water vaporized in free gas."""

    WATER_IN_WATER_PHASE = "water_in_water_phase"
    """Stock-tank water that sits in the water phase."""

    WATER_IN_GAS_PHASE = "water_in_gas_phase"
    """Stock-tank water vaporized in free gas. Zero where the model has no vaporized water-gas ratio."""


class PressureWeight(enum.Enum):
    """What an average pressure is weighted by."""

    PORE_VOLUME = "pore_volume"
    """Weight each cell's pressure by its pore volume."""

    HYDROCARBON_PORE_VOLUME = "hydrocarbon_pore_volume"
    """Weight each cell's pressure by the pore volume its oil and gas fill."""


def get_stock_tank_barrels_per_volume(unit_system: UnitSystem) -> Number:
    """
    Returns the factor between a volume in the model's own volume unit and stock-tank barrels.

    The gas-oil, oil-gas and gas-water ratios are per stock-tank barrel in FIELD units, while
    the volumes the vectors report are in cubic feet. Every other unit system states these
    ratios per unit of volume, so nothing needs converting.

    :param unit_system: The model's unit system.
    :returns: Stock-tank barrels per cubic foot for FIELD, `1` for every other unit system.
    """
    return c.CUBIC_FEET_TO_STB if unit_system == UnitSystem.FIELD else 1.0


def finite_or_zero(values: CellArray) -> CellArray:
    """
    Replaces the `NaN` entries of a per-cell ratio with zero.

    :param values: A per-cell ratio that is `NaN` where the model doesn't track it.
    :returns: `values`, with `NaN` read as `0`.
    """
    return typing.cast("CellArray", np.nan_to_num(values, nan=0.0))


def get_shared_cells(
    *,
    context: ScheduleContext | None,
    name: typing.Hashable,
    compute: typing.Callable[[], CellArray],
) -> CellArray:
    """
    Returns a per-cell array that the vectors recorded together can share.

    :param context: The current moment's context, `None` to compute without sharing.
    :param name: What identifies the array among those the call shares.
    :param compute: Computes the array when it has not been computed in this call.
    :returns: The array. Do not change it.
    """
    if context is None:
        return compute()
    return get_shared_value(context=context, key=("cells", name), compute=compute)


BRINE_QUANTITIES: typing.Mapping[InPlaceQuantity, InPlaceQuantity] = {
    InPlaceQuantity.OIL: InPlaceQuantity.WATER,
    InPlaceQuantity.OIL_IN_OIL_PHASE: InPlaceQuantity.WATER_IN_WATER_PHASE,
    InPlaceQuantity.OIL_IN_GAS_PHASE: InPlaceQuantity.WATER_IN_GAS_PHASE,
}
"""The volume of the model that each oil volume of a deck is where its oil phase is brine."""

WATER_QUANTITIES = frozenset(BRINE_QUANTITIES.values())
"""The water volumes, which a deck whose oil phase is brine has none of."""


def is_brine_reported_as_oil(context: ScheduleContext | None) -> Boolean:
    """
    :param context: The current moment's context, whose `extra["runspec"]` is the run's run spec.
    :returns: Whether the run's deck names its brine oil (`OIL GAS CO2STORE`).
    """
    runspec = getattr(context, "extra", {}).get("runspec")
    options = getattr(runspec, "output_options", None)
    return options is not None and options.brine_as_oil


def compute_cell_in_place(
    *,
    quantity: InPlaceQuantity,
    workspace: "SimulationWorkspace",
    pore_volumes: CellArray,
    unit_system: UnitSystem,
    context: ScheduleContext | None = None,
) -> CellArray:
    """
    Computes the volume of one fluid in every cell, at the pressures the run holds now.

    The terms that several quantities are built from (the oil in the oil phase, the free gas)
    are shared between the vectors recorded in one `RecordSummary` call, so each is computed
    once however many vectors need it.

    :param quantity: Which fluid volume to compute.
    :param workspace: The run's workspace.
    :param pore_volumes: Shape `(n_cells,)` pore volume of every cell at the current pressure.
    :param unit_system: The model's unit system.
    :param context: The current moment's context, which says what may be shared. Nothing is
        shared if not given.
    :returns: Shape `(n_cells,)` volume of `quantity` in every cell, in the model's volume unit.
    """
    if is_brine_reported_as_oil(context):
        if quantity in WATER_QUANTITIES:
            return typing.cast("CellArray", np.zeros_like(pore_volumes))
        # What the model holds as water is what the deck asks for as oil
        quantity = BRINE_QUANTITIES.get(quantity, quantity)

    state = workspace.reservoir
    pvt = workspace.physics.pvt
    barrels_per_volume = get_stock_tank_barrels_per_volume(unit_system)

    def shared(name: str, compute: typing.Callable[[], CellArray]) -> CellArray:
        return get_shared_cells(context=context, name=("term", name), compute=compute)

    def water_volume() -> CellArray:
        return shared(
            "water",
            lambda: typing.cast(
                "CellArray",
                state.water_saturation * pore_volumes / pvt.water_formation_volume_factor,
            ),
        )

    def oil_in_oil_phase() -> CellArray:
        return shared(
            "oil",
            lambda: typing.cast(
                "CellArray",
                state.oil_saturation * pore_volumes / pvt.oil_formation_volume_factor,
            ),
        )

    def water_vapor_ratio() -> CellArray:
        # NaN says the cell's gas is saturated with its vapor, which the PVT cache gives
        return shared(
            "water_vapor_ratio",
            lambda: typing.cast(
                "CellArray",
                np.where(
                    np.isnan(state.vaporized_water_gas_ratio),
                    finite_or_zero(pvt.vaporized_water_gas_ratio),
                    state.vaporized_water_gas_ratio,
                ),
            ),
        )

    def free_gas() -> CellArray:
        # The cache's gas volume factor is that of gas saturated with its vapor. Gas that holds
        # less takes the volume of the vapor it holds
        def compute() -> CellArray:
            gas_volume_factor = pvt.gas_formation_volume_factor
            if state.water_vapor_volume_ratio.any():
                k = state.water_vapor_volume_ratio
                gas_volume_factor = (
                    gas_volume_factor
                    * (1.0 + k * water_vapor_ratio())
                    / (1.0 + k * finite_or_zero(pvt.vaporized_water_gas_ratio))
                )
            return typing.cast(
                "CellArray", state.gas_saturation * pore_volumes / gas_volume_factor
            )

        return shared("free_gas", compute)

    def vaporized_water() -> CellArray:
        return shared(
            "vaporized_water",
            lambda: typing.cast(
                "CellArray", water_vapor_ratio() * free_gas() / barrels_per_volume
            ),
        )

    def vaporized_oil() -> CellArray:
        return shared(
            "vaporized_oil",
            lambda: typing.cast(
                "CellArray",
                finite_or_zero(pvt.vaporized_oil_gas_ratio) * free_gas() / barrels_per_volume,
            ),
        )

    if quantity is InPlaceQuantity.WATER:
        return shared(
            "total_water",
            lambda: typing.cast(
                "CellArray",
                water_volume() + vaporized_water(),
            ),
        )
    if quantity is InPlaceQuantity.WATER_IN_WATER_PHASE:
        return water_volume()
    if quantity is InPlaceQuantity.WATER_IN_GAS_PHASE:
        return vaporized_water()
    if quantity is InPlaceQuantity.OIL_IN_OIL_PHASE:
        return oil_in_oil_phase()
    if quantity is InPlaceQuantity.GAS_FREE:
        return free_gas()
    if quantity is InPlaceQuantity.OIL_IN_GAS_PHASE:
        return vaporized_oil()
    if quantity is InPlaceQuantity.OIL:
        return shared(
            "total_oil",
            lambda: typing.cast("CellArray", oil_in_oil_phase() + vaporized_oil()),
        )

    gas_in_oil = shared(
        "gas_in_oil",
        lambda: typing.cast(
            "CellArray",
            finite_or_zero(pvt.solution_gas_oil_ratio) * oil_in_oil_phase() * barrels_per_volume,
        ),
    )
    gas_in_water = shared(
        "gas_in_water",
        lambda: typing.cast(
            "CellArray",
            finite_or_zero(state.gas_solubility_in_water) * water_volume() * barrels_per_volume,
        ),
    )
    if quantity is InPlaceQuantity.GAS_IN_LIQUID:
        return shared("gas_in_liquid", lambda: typing.cast("CellArray", gas_in_oil + gas_in_water))
    return shared(
        "total_gas", lambda: typing.cast("CellArray", free_gas() + gas_in_oil + gas_in_water)
    )


@attrs.frozen(kw_only=True, slots=True)
class CellSelection:
    """
    The cells a vector reports on, and the per-cell arrays restricted to them.

    A field vector covers every cell and reads each array whole. A region vector covers the
    cells of one region, which sit together in a stable ordering of the grid's cells by region
    number. Each array is put in that order once for all the vectors recorded together, and a
    region reads a slice of it. A stable order keeps each region's cells in grid order, so a
    sum over the slice adds the same numbers in the same sequence as a sum over a mask would,
    and gives the same value to the last bit.
    """

    context: ScheduleContext | None
    """The current moment's context, which holds what the vectors share. `None` shares nothing."""

    ordering: IntCellArray | None = None
    """The cells sorted by region number, `None` for a selection that covers every cell."""

    start: Integer = 0
    """Where the selection's cells start in `ordering`."""

    stop: Integer = 0
    """Where the selection's cells end in `ordering`."""

    def cells(self, name: typing.Hashable, compute: typing.Callable[[], CellArray]) -> CellArray:
        """
        Returns one per-cell array restricted to the selection, in grid order.

        :param name: What identifies the array among those shared in this call.
        :param compute: Computes the array over every cell, when it is not already computed.
        :returns: The array over the selection's cells. Do not change it.
        """
        everywhere = get_shared_cells(context=self.context, name=name, compute=compute)
        ordering = self.ordering
        if ordering is None:
            return everywhere

        ordered = get_shared_cells(
            context=self.context,
            name=("ordered", name),
            compute=lambda: typing.cast("CellArray", everywhere[ordering]),
        )
        return typing.cast("CellArray", ordered[self.start : self.stop])


def is_co2_storage(context: ScheduleContext | None) -> Boolean:
    """
    :param context: The current moment's context, whose `extra["runspec"]` is the run's run spec.
    :returns: Whether the run is of a CO2 storage model.
    """
    runspec = getattr(context, "extra", {}).get("runspec")
    phases = getattr(runspec, "phases", None)
    return phases is not None and phases.co2_storage


def compute_average_pressure(
    *,
    weight: PressureWeight,
    selection: CellSelection,
    workspace: "SimulationWorkspace",
    pore_volumes: CellArray,
) -> Number:
    """
    Computes the weighted average oil phase pressure over a set of cells.

    :param weight: What each cell's pressure is weighted by.
    :param selection: The cells to average over.
    :param workspace: The run's workspace.
    :param pore_volumes: Shape `(n_cells,)` pore volume of every cell at the current pressure.
    :returns: The weighted average pressure, or `NaN` when the cells have no pore volume. A
        hydrocarbon-weighted average over cells that hold no oil or gas is weighted by pore volume,
        as is every average of a CO2 storage model, whose gas is what is stored and no reserve.
    """
    state = workspace.reservoir
    weights = None
    total_weight = 0.0
    if weight is PressureWeight.HYDROCARBON_PORE_VOLUME and not is_co2_storage(selection.context):
        weights = selection.cells(
            "hydrocarbon_pore_volume",
            lambda: typing.cast(
                "CellArray", (state.oil_saturation + state.gas_saturation) * pore_volumes
            ),
        )
        total_weight = weights.sum()

    if weights is None or total_weight <= 0.0:
        weights = selection.cells("pore_volumes", lambda: pore_volumes)
        total_weight = weights.sum()

    if total_weight <= 0.0:
        return float("nan")
    pressure = selection.cells("pressure", lambda: state.pressure)
    return (pressure * weights).sum() / total_weight


def get_pore_volumes(
    *, model: "CompiledBlackOilModel", workspace: "SimulationWorkspace", context: ScheduleContext
) -> CellArray:
    """
    Computes every cell's pore volume at the run's current pressure, once for all the vectors
    recorded together.

    :param model: The model to read the reservoir from.
    :param workspace: The run's workspace.
    :param context: The current moment's context.
    :returns: Shape `(n_cells,)` pore volumes. Do not change it.
    """
    return get_shared_value(
        context=context,
        key="pore_volumes",
        compute=lambda: model.reservoir.compute_pore_volumes(workspace.reservoir.pressure),
    )


REGION_ORDERING_KEY = "region_ordering"
"""Key in `SummaryReport.run_cache` of the cells' ordering by fluid-in-place region."""


def get_report(*, context: ScheduleContext | None) -> SummaryReport | None:
    """
    Finds the run's summary report in the context.

    :param context: The current moment's context, which may be `None` outside a run.
    :returns: The report, or `None` if the context has none.
    """
    report = getattr(context, "extra", {}).get("summary_report")
    return report if isinstance(report, SummaryReport) else None


def get_region_ordering(
    *, regions: IntCellArray, context: ScheduleContext | None
) -> tuple[IntCellArray, IntCellArray]:
    """
    Orders the cells by their fluid-in-place region number, once for the run.

    The regions of a run do not change, so the ordering is kept with the run's summary report
    when there is one, and built again for each recording otherwise. It is never kept on the
    model, which a copy of the case shares.

    :param regions: Shape `(n_cells,)` fluid-in-place region number of every cell.
    :param context: The current moment's context.
    :returns: `(ordering, ordered_regions)`: the cells sorted by region number, ties in grid
        order, and their region numbers in that order.
    """

    def build() -> tuple[IntCellArray, IntCellArray]:
        ordering = np.argsort(regions, kind="stable")
        return typing.cast("IntCellArray", ordering), typing.cast(
            "IntCellArray", regions[ordering]
        )

    report = get_report(context=context)
    if report is None:
        return get_shared_value(context=context, key=REGION_ORDERING_KEY, compute=build)

    cached = report.run_cache.get(REGION_ORDERING_KEY)
    if cached is not None and cached[0] is regions:
        return cached[1]
    ordered = build()
    report.run_cache[REGION_ORDERING_KEY] = (regions, ordered)
    return ordered


@attrs.frozen(kw_only=True, slots=True)
class FieldVector(Summary["CompiledBlackOilModel"]):
    """
    Base for a vector over every cell of the field.

    Subclasses set `mnemonic` and implement `get_value`.
    """

    mnemonic: typing.ClassVar[str] = ""

    @property
    def key(self) -> str:
        """
        Returns this vector's report key.

        :returns: The mnemonic, e.g. `"FOIP"`.
        """
        return self.mnemonic

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        """
        Computes this vector's value over a set of cells. Must be overridden.

        :param selection: The cells to report on, here every cell.
        :param pore_volumes: Shape `(n_cells,)` pore volume of every cell at the current pressure.
        :param workspace: The run's workspace.
        :param unit_system: The model's unit system.
        :returns: The vector's value.
        """
        raise NotImplementedError

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Computes this vector's value over every cell.

        :param model: The model to read the pore volumes from.
        :param context: The current moment's context, carrying the workspace.
        :returns: The vector's value, at the pore volume the run holds now.
        """
        workspace = get_workspace(context=context)
        pore_volumes = get_pore_volumes(model=model, workspace=workspace, context=context)
        return self.get_value(
            selection=CellSelection(context=context),
            pore_volumes=pore_volumes,
            workspace=workspace,
            unit_system=model.unit_system,
        )


@attrs.frozen(kw_only=True, slots=True)
class RegionVector(Summary["CompiledBlackOilModel"]):
    """
    Base for a vector over the cells of one fluid-in-place region.

    Subclasses set `mnemonic` and implement `get_value`. A model with no fluid-in-place regions
    has a single region, number 1, covering every cell.
    """

    mnemonic: typing.ClassVar[str] = ""

    region: Integer = 1
    """The fluid-in-place region number to report on."""

    @property
    def key(self) -> str:
        """
        Returns this vector's report key.

        :returns: The mnemonic and region number, e.g. `"ROIP:2"`.
        """
        return f"{self.mnemonic}:{self.region}"

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        """
        Computes this vector's value over the cells of the region. Must be overridden.

        :param selection: The region's cells.
        :param pore_volumes: Shape `(n_cells,)` pore volume of every cell at the current pressure.
        :param workspace: The run's workspace.
        :param unit_system: The model's unit system.
        :returns: The vector's value.
        """
        raise NotImplementedError

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Computes this vector's value over the cells of `region`.

        :param model: The model to read the regions and pore volumes from.
        :param context: The current moment's context, carrying the workspace.
        :returns: The vector's value, at the pore volume the run holds now.
        :raises SummaryError: If the region has no cells.
        """
        workspace = get_workspace(context=context)
        reservoir = model.reservoir
        pore_volumes = get_pore_volumes(model=model, workspace=workspace, context=context)
        fluid_in_place_regions = (
            reservoir.regions.fluid_in_place_region if reservoir.regions is not None else None
        )
        if fluid_in_place_regions is None:
            # One region, number 1, covers every cell
            selection = CellSelection(context=context)
            has_cells = self.region == 1 and pore_volumes.size > 0
        else:
            ordering, ordered_regions = get_region_ordering(
                regions=fluid_in_place_regions, context=context
            )
            start = int(np.searchsorted(ordered_regions, self.region, side="left"))
            stop = int(np.searchsorted(ordered_regions, self.region, side="right"))
            selection = CellSelection(context=context, ordering=ordering, start=start, stop=stop)
            has_cells = stop > start

        if not has_cells:
            raise SummaryError(
                f"{self.mnemonic}: fluid-in-place region {self.region} has no cells."
            )
        return self.get_value(
            selection=selection,
            pore_volumes=pore_volumes,
            workspace=workspace,
            unit_system=model.unit_system,
        )


@attrs.frozen(kw_only=True, slots=True)
class FieldInPlace(FieldVector):
    """Base for the volume of one fluid in the whole field. Subclasses set `quantity`."""

    quantity: typing.ClassVar[InPlaceQuantity]

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        return get_in_place_volume(
            quantity=self.quantity,
            selection=selection,
            pore_volumes=pore_volumes,
            workspace=workspace,
            unit_system=unit_system,
        )


@attrs.frozen(kw_only=True, slots=True)
class RegionInPlace(RegionVector):
    """Base for the volume of one fluid in a fluid-in-place region. Subclasses set `quantity`."""

    quantity: typing.ClassVar[InPlaceQuantity]

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        return get_in_place_volume(
            quantity=self.quantity,
            selection=selection,
            pore_volumes=pore_volumes,
            workspace=workspace,
            unit_system=unit_system,
        )


def get_in_place_volume(
    *,
    quantity: InPlaceQuantity,
    selection: CellSelection,
    pore_volumes: CellArray,
    workspace: "SimulationWorkspace",
    unit_system: UnitSystem,
) -> Number:
    """
    Sums the volume of one fluid over a set of cells.

    :param quantity: Which fluid volume to total.
    :param selection: The cells to total over.
    :param pore_volumes: Shape `(n_cells,)` pore volume of every cell at the current pressure.
    :param workspace: The run's workspace.
    :param unit_system: The model's unit system.
    :returns: The volume of `quantity` in the selected cells.
    """
    volumes = selection.cells(
        ("in_place", quantity),
        lambda: compute_cell_in_place(
            quantity=quantity,
            workspace=workspace,
            pore_volumes=pore_volumes,
            unit_system=unit_system,
            context=selection.context,
        ),
    )
    return volumes.sum()


@attrs.frozen(kw_only=True, slots=True)
class FieldAveragePressure(FieldVector):
    """
    Average oil phase pressure of the whole field, weighted by hydrocarbon pore volume (`FPR`), so
    cells that hold only water, such as an aquifer's, do not pull it. It is weighted by pore
    volume where there is no hydrocarbon at all and in a CO2 storage model. `FPRP` always weights
    by pore volume.
    """

    mnemonic = "FPR"
    weight: typing.ClassVar[PressureWeight] = PressureWeight.HYDROCARBON_PORE_VOLUME

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        return compute_average_pressure(
            weight=self.weight,
            selection=selection,
            pore_volumes=pore_volumes,
            workspace=workspace,
        )


@attrs.frozen(kw_only=True, slots=True)
class FieldHydrocarbonAveragePressure(FieldAveragePressure):
    """Average oil phase pressure of the whole field, weighted by hydrocarbon pore volume (`FPRH`)."""

    mnemonic = "FPRH"


@attrs.frozen(kw_only=True, slots=True)
class FieldPoreVolumeAveragePressure(FieldAveragePressure):
    """Average oil phase pressure of the whole field, weighted by pore volume (`FPRP`)."""

    mnemonic = "FPRP"
    weight: typing.ClassVar[PressureWeight] = PressureWeight.PORE_VOLUME


@attrs.frozen(kw_only=True, slots=True)
class RegionAveragePressure(RegionVector):
    """
    Average oil phase pressure of a fluid-in-place region, weighted by hydrocarbon pore volume
    (`RPR`). `RPRP` weights by pore volume instead.
    """

    mnemonic = "RPR"
    weight: typing.ClassVar[PressureWeight] = PressureWeight.HYDROCARBON_PORE_VOLUME

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        return compute_average_pressure(
            weight=self.weight,
            selection=selection,
            pore_volumes=pore_volumes,
            workspace=workspace,
        )


@attrs.frozen(kw_only=True, slots=True)
class RegionHydrocarbonAveragePressure(RegionAveragePressure):
    """
    Average oil phase pressure of a fluid-in-place region, weighted by hydrocarbon pore volume
    (`RPRH`).
    """

    mnemonic = "RPRH"


@attrs.frozen(kw_only=True, slots=True)
class RegionPoreVolumeAveragePressure(RegionAveragePressure):
    """Average oil phase pressure of a fluid-in-place region, weighted by pore volume (`RPRP`)."""

    mnemonic = "RPRP"
    weight: typing.ClassVar[PressureWeight] = PressureWeight.PORE_VOLUME


@attrs.frozen(kw_only=True, slots=True)
class FieldPoreVolume(FieldVector):
    """Pore volume of the whole field at the pressures the run holds now (`FPORV`)."""

    mnemonic = "FPORV"

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        return selection.cells("pore_volumes", lambda: pore_volumes).sum()


@attrs.frozen(kw_only=True, slots=True)
class RegionPoreVolume(RegionVector):
    """Pore volume of a fluid-in-place region at the pressures the run holds now (`RPORV`)."""

    mnemonic = "RPORV"

    def get_value(
        self,
        *,
        selection: CellSelection,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        unit_system: UnitSystem,
    ) -> Number:
        return selection.cells("pore_volumes", lambda: pore_volumes).sum()


@attrs.frozen(kw_only=True, slots=True)
class FieldOilInPlace(FieldInPlace):
    """
    Stock-tank oil in the whole field (`FOIP`).

    Counts the oil in the oil phase plus the oil vaporized in free gas, when the model has a
    vaporized oil-gas ratio.
    """

    mnemonic = "FOIP"
    quantity = InPlaceQuantity.OIL


@attrs.frozen(kw_only=True, slots=True)
class FieldOilInPlaceInOil(FieldInPlace):
    """Stock-tank oil in the whole field that sits in the oil phase (`FOIPL`)."""

    mnemonic = "FOIPL"
    quantity = InPlaceQuantity.OIL_IN_OIL_PHASE


@attrs.frozen(kw_only=True, slots=True)
class FieldOilInPlaceInGas(FieldInPlace):
    """Stock-tank oil in the whole field that is vaporized in free gas (`FOIPG`)."""

    mnemonic = "FOIPG"
    quantity = InPlaceQuantity.OIL_IN_GAS_PHASE


@attrs.frozen(kw_only=True, slots=True)
class FieldGasInPlace(FieldInPlace):
    """
    Gas in the whole field (`FGIP`): free gas, plus gas dissolved in the oil, plus gas dissolved
    in the water when the model has a gas solubility in water.
    """

    mnemonic = "FGIP"
    quantity = InPlaceQuantity.GAS


@attrs.frozen(kw_only=True, slots=True)
class FieldGasInPlaceDissolved(FieldInPlace):
    """Gas in the whole field that is dissolved in the oil and the water (`FGIPL`)."""

    mnemonic = "FGIPL"
    quantity = InPlaceQuantity.GAS_IN_LIQUID


@attrs.frozen(kw_only=True, slots=True)
class FieldGasInPlaceFree(FieldInPlace):
    """Free gas in the whole field (`FGIPG`)."""

    mnemonic = "FGIPG"
    quantity = InPlaceQuantity.GAS_FREE


@attrs.frozen(kw_only=True, slots=True)
class FieldWaterInPlace(FieldInPlace):
    """Stock-tank water in the whole field (`FWIP`)."""

    mnemonic = "FWIP"
    quantity = InPlaceQuantity.WATER


@attrs.frozen(kw_only=True, slots=True)
class FieldWaterInPlaceInWater(FieldInPlace):
    """Stock-tank water in the whole field that sits in the water phase (`FWIPL`)."""

    mnemonic = "FWIPL"
    quantity = InPlaceQuantity.WATER_IN_WATER_PHASE


@attrs.frozen(kw_only=True, slots=True)
class FieldWaterInPlaceInGas(FieldInPlace):
    """Stock-tank water in the whole field that is vaporized in free gas (`FWIPG`)."""

    mnemonic = "FWIPG"
    quantity = InPlaceQuantity.WATER_IN_GAS_PHASE


@attrs.frozen(kw_only=True, slots=True)
class RegionOilInPlace(RegionInPlace):
    """
    Stock-tank oil in a fluid-in-place region (`ROIP`).

    Counts the oil in the oil phase plus the oil vaporized in free gas, when the model has a
    vaporized oil-gas ratio.
    """

    mnemonic = "ROIP"
    quantity = InPlaceQuantity.OIL


@attrs.frozen(kw_only=True, slots=True)
class RegionOilInPlaceInOil(RegionInPlace):
    """Stock-tank oil in a fluid-in-place region that sits in the oil phase (`ROIPL`)."""

    mnemonic = "ROIPL"
    quantity = InPlaceQuantity.OIL_IN_OIL_PHASE


@attrs.frozen(kw_only=True, slots=True)
class RegionOilInPlaceInGas(RegionInPlace):
    """Stock-tank oil in a fluid-in-place region that is vaporized in free gas (`ROIPG`)."""

    mnemonic = "ROIPG"
    quantity = InPlaceQuantity.OIL_IN_GAS_PHASE


@attrs.frozen(kw_only=True, slots=True)
class RegionGasInPlace(RegionInPlace):
    """
    Gas in a fluid-in-place region (`RGIP`): free gas, plus gas dissolved in the oil, plus gas
    dissolved in the water when the model has a gas solubility in water.
    """

    mnemonic = "RGIP"
    quantity = InPlaceQuantity.GAS


@attrs.frozen(kw_only=True, slots=True)
class RegionGasInPlaceDissolved(RegionInPlace):
    """Gas in a fluid-in-place region that is dissolved in the oil and the water (`RGIPL`)."""

    mnemonic = "RGIPL"
    quantity = InPlaceQuantity.GAS_IN_LIQUID


@attrs.frozen(kw_only=True, slots=True)
class RegionGasInPlaceFree(RegionInPlace):
    """Free gas in a fluid-in-place region (`RGIPG`)."""

    mnemonic = "RGIPG"
    quantity = InPlaceQuantity.GAS_FREE


@attrs.frozen(kw_only=True, slots=True)
class RegionWaterInPlace(RegionInPlace):
    """Stock-tank water in a fluid-in-place region (`RWIP`)."""

    mnemonic = "RWIP"
    quantity = InPlaceQuantity.WATER


@attrs.frozen(kw_only=True, slots=True)
class RegionWaterInPlaceInWater(RegionInPlace):
    """Stock-tank water in a fluid-in-place region that sits in the water phase (`RWIPL`)."""

    mnemonic = "RWIPL"
    quantity = InPlaceQuantity.WATER_IN_WATER_PHASE


@attrs.frozen(kw_only=True, slots=True)
class RegionWaterInPlaceInGas(RegionInPlace):
    """Stock-tank water in a fluid-in-place region that is vaporized in free gas (`RWIPG`)."""

    mnemonic = "RWIPG"
    quantity = InPlaceQuantity.WATER_IN_GAS_PHASE


@attrs.frozen(kw_only=True, slots=True)
class RegionFlowVector(Summary["CompiledBlackOilModel"]):
    """
    Base for the flow of a component from one fluid-in-place region to another.

    The flow is the surface volume that crosses the connections between the cells of the two
    regions, at the converged state of every accepted step: connections between neighbouring
    cells, non-neighbour connections and the bridges over removed cells. Wells and aquifers are
    not among them. It is positive from `first` to `second`, so the flow the other way round is
    its negative. A rate is the flow of the last accepted step, and a total is what the rates have
    added up to over the run. Stock-tank oil and water are in the wells' units (barrels in
    FIELD), and gas, in standard cubic feet in FIELD, counts the gas dissolved in the oil and
    water with the free gas.

    Subclasses set `mnemonic`, `terms` and `cumulative`.
    """

    mnemonic: typing.ClassVar[str] = ""

    terms: typing.ClassVar[tuple[int, ...]] = ()
    """The parts of the flow the vector adds up, as indexes into `flow_regions.FLOW_TERMS`."""

    cumulative: typing.ClassVar[bool] = False
    """Whether the vector is the total over the run and not the rate of the last step."""

    first: Integer = 1
    """The region the flow leaves."""

    second: Integer = 2
    """The region the flow enters."""

    @property
    def key(self) -> str:
        """
        Returns this vector's report key.

        :returns: The mnemonic and the two region numbers, e.g. `"ROFR:1-2"`.
        """
        return f"{self.mnemonic}:{self.first}-{self.second}"

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Reads the flow from `first` to `second`.

        :param model: The model, which is not read.
        :param context: The current moment's context, carrying the solver workspace.
        :returns: The flow, zero if no connection joins the two regions.
        :raises SummaryError: If the run's solver workspace keeps no flows between regions.
        """
        workspace = context.extra.get("solver_workspace")
        flows = getattr(workspace, "flow_regions", None)
        if flows is None:
            raise SummaryError(
                f"{self.key}: the run's solver workspace keeps no flow between regions, which "
                "it does when it is built from a case whose schedule records such a vector."
            )
        return flows.read(
            first=self.first,
            second=self.second,
            terms=self.terms,
            cumulative=self.cumulative,
        )


@attrs.frozen(kw_only=True, slots=True)
class RegionOilFlowRate(RegionFlowVector):
    """Rate of stock-tank oil from one region to another, as liquid and as vapor in the gas (`ROFR`)."""

    mnemonic = "ROFR"
    terms = (0, 1)


@attrs.frozen(kw_only=True, slots=True)
class RegionOilFlowTotal(RegionFlowVector):
    """Stock-tank oil that has gone from one region to another, as liquid and as vapor in the gas (`ROFT`)."""

    mnemonic = "ROFT"
    terms = (0, 1)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class RegionOilFlowTotalInOil(RegionFlowVector):
    """Stock-tank oil that has gone from one region to another in the oil phase (`ROFTL`)."""

    mnemonic = "ROFTL"
    terms = (0,)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class RegionOilFlowTotalInGas(RegionFlowVector):
    """Stock-tank oil that has gone from one region to another as vapor in the gas phase (`ROFTG`)."""

    mnemonic = "ROFTG"
    terms = (1,)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class RegionGasFlowRate(RegionFlowVector):
    """Rate of gas from one region to another, free and dissolved in the oil and water (`RGFR`)."""

    mnemonic = "RGFR"
    terms = (2, 3)


@attrs.frozen(kw_only=True, slots=True)
class RegionGasFlowTotal(RegionFlowVector):
    """Gas that has gone from one region to another, free and dissolved in the oil and water (`RGFT`)."""

    mnemonic = "RGFT"
    terms = (2, 3)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class RegionGasFlowTotalDissolved(RegionFlowVector):
    """Gas that has gone from one region to another dissolved in the oil and water (`RGFTL`)."""

    mnemonic = "RGFTL"
    terms = (2,)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class RegionGasFlowTotalFree(RegionFlowVector):
    """Gas that has gone from one region to another as free gas (`RGFTG`)."""

    mnemonic = "RGFTG"
    terms = (3,)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class RegionWaterFlowRate(RegionFlowVector):
    """Rate of stock-tank water from one region to another, liquid and vaporized in the gas (`RWFR`)."""

    mnemonic = "RWFR"
    terms = (4,)


@attrs.frozen(kw_only=True, slots=True)
class RegionWaterFlowTotal(RegionFlowVector):
    """Stock-tank water that has gone from one region to another, liquid and vaporized in the gas (`RWFT`)."""

    mnemonic = "RWFT"
    terms = (4,)
    cumulative = True


@attrs.frozen(kw_only=True, slots=True)
class AquiferVector(Summary["CompiledBlackOilModel"]):
    """
    Base for a vector over the cells of one numerical aquifer (`AQUNUM`).

    Subclasses set `mnemonic` and implement `get_value`. An aquifer's only outlet is its
    connections to the reservoir, so the water it has lost since the start is what it has put
    into the reservoir.
    """

    mnemonic: typing.ClassVar[str] = ""

    aquifer: Integer = 1
    """The numerical aquifer's number."""

    initial_water_volume: Number | None = None
    """
    The stock-tank water the aquifer held at the start. If `None`, it is the volume at the first
    call, so what the aquifer gave before then is missed.
    """

    memory: dict[str, Number] = attrs.field(factory=dict, eq=False, repr=False)
    """
    What the vector keeps between calls when it is read outside a run (one with no summary
    report in its context): the volume it started from, and the last call. In a run this is kept
    with the run's `SummaryReport`, so a schedule that more than one run shares keeps nothing
    from one run to the next.
    """

    @property
    def key(self) -> str:
        """
        Returns this vector's report key.

        :returns: The mnemonic and aquifer number, e.g. `"ANQT:1"`.
        """
        return f"{self.mnemonic}:{self.aquifer}"

    def get_value(
        self,
        *,
        cells: IntCellArray,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        time: Number,
        memory: dict[str, Number],
    ) -> Number:
        """
        Computes this vector's value over the aquifer's cells. Must be overridden.

        :param cells: The aquifer's cell indices.
        :param pore_volumes: Shape `(n_cells,)` pore volume of every cell at the current pressure.
        :param workspace: The run's workspace.
        :param time: The elapsed time.
        :param memory: What this vector keeps from one call to the next in this run.
        :returns: The vector's value.
        """
        raise NotImplementedError

    def get_water_volume(
        self, *, cells: IntCellArray, pore_volumes: CellArray, workspace: "SimulationWorkspace"
    ) -> Number:
        """The stock-tank water in the aquifer's cells now: the water at each cell's own pressure
        brought to the surface through its water formation volume factor."""
        saturation = workspace.reservoir.water_saturation
        volume_factor = workspace.physics.pvt.water_formation_volume_factor
        return (pore_volumes[cells] * saturation[cells] / volume_factor[cells]).sum()

    def get_influx(
        self,
        *,
        cells: IntCellArray,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        memory: dict[str, Number],
    ) -> Number:
        """
        The stock-tank water the aquifer has put into the reservoir so far.

        The aquifer's only outlet is its connections, so the stock-tank water that has left its
        cells is the water that has crossed them. Counting the stock-tank volume, not the pore
        volume the water leaves, keeps the water's own expansion, and the rock's, in the influx.
        """
        now = self.get_water_volume(cells=cells, pore_volumes=pore_volumes, workspace=workspace)
        initial = self.initial_water_volume
        if initial is None:
            initial = memory.setdefault("initial", now)
        return initial - now

    def resolve(
        self, *, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> tuple[IntCellArray, "SimulationWorkspace", CellArray, dict[str, Number]]:
        """
        Finds what this vector reads: the aquifer's cells, the run's workspace, the pore volumes
        and the memory the vector keeps in this run.

        :param model: The model to read the aquifer's cells and the pore volumes from.
        :param context: The current moment's context, carrying the workspace.
        :returns: The cells, the workspace, the pore volumes and the memory.
        :raises SummaryError: If the model has no such numerical aquifer.
        """
        workspace = get_workspace(context=context)
        reservoir = model.reservoir
        numbers = reservoir.regions.numerical_aquifer if reservoir.regions is not None else None
        cells = np.flatnonzero(numbers == self.aquifer) if numbers is not None else np.empty(0)
        if cells.size == 0:
            raise SummaryError(f"{self.mnemonic}: there is no numerical aquifer {self.aquifer}.")
        report = get_report(context=context)
        memory = self.memory if report is None else report.run_memory.setdefault(self.key, {})
        return (
            cells,  # type: ignore[return-value]
            workspace,
            get_pore_volumes(model=model, workspace=workspace, context=context),
            memory,
        )

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Computes this vector's value over the cells of `aquifer`.

        :param model: The model to read the aquifer's cells and the pore volumes from.
        :param context: The current moment's context, carrying the workspace.
        :returns: The vector's value.
        :raises SummaryError: If the model has no such numerical aquifer.
        """
        cells, workspace, pore_volumes, memory = self.resolve(model=model, context=context)
        return self.get_value(
            cells=cells,
            pore_volumes=pore_volumes,
            workspace=workspace,
            time=context.time,
            memory=memory,
        )


@attrs.frozen(kw_only=True, slots=True)
class AquiferWaterInflux(AquiferVector):
    """Water a numerical aquifer has put into the reservoir so far (`ANQT`), at stock-tank conditions."""

    mnemonic = "ANQT"

    def get_value(
        self,
        *,
        cells: IntCellArray,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        time: Number,
        memory: dict[str, Number],
    ) -> Number:
        return self.get_influx(
            cells=cells, pore_volumes=pore_volumes, workspace=workspace, memory=memory
        )


@attrs.frozen(kw_only=True, slots=True)
class AquiferWaterRate(AquiferVector):
    """
    Rate a numerical aquifer puts water into the reservoir at (`ANQR`), at stock-tank conditions.

    Like the well rates, it is the rate at the end of the last step, the step's influx over its
    size, and not a mean over the report interval. The influx at the end of each step is kept by
    `track`, which the summary schedule runs at the end of every step (`TrackSummary`); read without it,
    the rate is the influx since the vector was last read over the time since then.
    """

    mnemonic = "ANQR"

    def get_value(
        self,
        *,
        cells: IntCellArray,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        time: Number,
        memory: dict[str, Number],
    ) -> Number:
        influx = self.get_influx(
            cells=cells, pore_volumes=pore_volumes, workspace=workspace, memory=memory
        )
        tracked_time = memory.get("tracked_time")
        if tracked_time is None:
            start_time, start_influx = memory.get("time", 0.0), memory.get("influx", 0.0)
        elif tracked_time == time:
            start_time, start_influx = (
                memory.get("earlier_time", 0.0),
                memory.get("earlier_influx", 0.0),
            )
        else:
            start_time, start_influx = tracked_time, memory.get("tracked_influx", 0.0)

        elapsed = time - start_time
        rate = (influx - start_influx) / elapsed if elapsed > 0.0 else memory.get("rate", 0.0)
        memory.update(time=time, influx=influx, rate=rate)
        return rate

    def track(self, *, model: "CompiledBlackOilModel", context: ScheduleContext) -> None:
        """
        Keeps the influx at the end of this step and of the one before it.

        :param model: The model to read the aquifer from.
        :param context: The current moment's context, at the end of a step.
        """
        cells, workspace, pore_volumes, memory = self.resolve(model=model, context=context)
        if memory.get("tracked_time") == context.time:
            return
        influx = self.get_influx(
            cells=cells, pore_volumes=pore_volumes, workspace=workspace, memory=memory
        )
        memory["earlier_time"] = memory.get("tracked_time", 0.0)
        memory["earlier_influx"] = memory.get("tracked_influx", 0.0)
        memory["tracked_time"] = context.time
        memory["tracked_influx"] = influx


@attrs.frozen(kw_only=True, slots=True)
class AquiferAveragePressure(AquiferVector):
    """Pore-volume weighted average pressure of a numerical aquifer's cells (`ANQP`)."""

    mnemonic = "ANQP"

    def get_value(
        self,
        *,
        cells: IntCellArray,
        pore_volumes: CellArray,
        workspace: "SimulationWorkspace",
        time: Number,
        memory: dict[str, Number],
    ) -> Number:
        weights = pore_volumes[cells]
        return (workspace.reservoir.pressure[cells] * weights).sum() / weights.sum()


@attrs.frozen(kw_only=True, slots=True)
class AnalyticAquiferVector(Summary["CompiledBlackOilModel"]):
    """
    Base for a vector over one analytic aquifer (`AQUCT` or `AQUFETP`), read from the aquifer's
    committed state, as of the last accepted step.

    Subclasses set `mnemonic` and implement `get_value`.
    """

    mnemonic: typing.ClassVar[str] = ""

    aquifer: Integer = 1
    """The aquifer's number, the id its `AQUCT` or `AQUFETP` record gives."""

    memory: dict[str, Number] = attrs.field(factory=dict, eq=False, repr=False)
    """What the vector keeps between calls when it is read outside a run."""

    @property
    def key(self) -> str:
        """
        Returns this vector's report key.

        :returns: The mnemonic and aquifer number, e.g. `"AAQT:1"`.
        """
        return f"{self.mnemonic}:{self.aquifer}"

    def get_value(
        self, *, row: Integer, state: typing.Any, time: Number, memory: dict[str, Number]
    ) -> Number:
        """
        Computes this vector's value for one aquifer. Must be overridden.

        :param row: The aquifer's row in the compiled aquifers and the aquifer workspace.
        :param state: The run's `AquiferWorkspace`.
        :param time: The elapsed time.
        :param memory: What this vector keeps from one call to the next in this run.
        :returns: The vector's value.
        """
        raise NotImplementedError

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Computes this vector's value for its aquifer.

        :param model: The model whose compiled boundary conditions name the aquifer.
        :param context: The current moment's context, carrying the workspace.
        :returns: The vector's value.
        :raises SummaryError: If the model has no such analytic aquifer.
        """
        workspace = get_workspace(context=context)
        compiled = model.boundary_conditions
        name = f"aquifer_{self.aquifer}"
        if compiled is None or name not in compiled.aquifer_names or workspace.aquifers is None:
            raise SummaryError(f"{self.mnemonic}: there is no analytic aquifer {self.aquifer}.")
        report = get_report(context=context)
        memory = self.memory if report is None else report.run_memory.setdefault(self.key, {})
        return self.get_value(
            row=compiled.aquifer_names.index(name),
            state=workspace.aquifers,
            time=context.time,
            memory=memory,
        )


@attrs.frozen(kw_only=True, slots=True)
class AnalyticAquiferWaterInflux(AnalyticAquiferVector):
    """Water an analytic aquifer has put into the reservoir so far (`AAQT`), at reservoir conditions."""

    mnemonic = "AAQT"

    def get_value(
        self, *, row: Integer, state: typing.Any, time: Number, memory: dict[str, Number]
    ) -> Number:
        return float(state.previous_cumulative_influx[row])


@attrs.frozen(kw_only=True, slots=True)
class AnalyticAquiferWaterRate(AnalyticAquiferVector):
    """
    Rate an analytic aquifer puts water into the reservoir at (`AAQR`), at reservoir conditions:
    its influx since the last time the vector was read, over the time since then.
    """

    mnemonic = "AAQR"

    def get_value(
        self, *, row: Integer, state: typing.Any, time: Number, memory: dict[str, Number]
    ) -> Number:
        influx = float(state.previous_cumulative_influx[row])
        committed = float(state.previous_time[row])
        elapsed = committed - memory.get("time", float(state.origin_time[row]))
        rate = (
            (influx - memory.get("influx", 0.0)) / elapsed
            if elapsed > 0.0
            else memory.get("rate", 0.0)
        )
        memory.update(time=committed, influx=influx, rate=rate)
        return rate


@attrs.frozen(kw_only=True, slots=True)
class AnalyticAquiferPressure(AnalyticAquiferVector):
    """
    Pressure of an analytic aquifer (`AAQP`): a Fetkovich aquifer's own declining pressure, and
    for a Carter-Tracy aquifer, which has none of its own, the pressure it saw at its connections.
    """

    mnemonic = "AAQP"

    def get_value(
        self, *, row: Integer, state: typing.Any, time: Number, memory: dict[str, Number]
    ) -> Number:
        return float(state.previous_aquifer_pressure[row])


@attrs.frozen(kw_only=True, slots=True)
class BlockVector(Summary["CompiledBlackOilModel"]):
    """Base for a per-cell vector. Subclasses set `mnemonic` and implement `get_value`."""

    mnemonic: typing.ClassVar[str] = ""

    i: Integer
    """The cell's 0-based x index."""

    j: Integer
    """The cell's 0-based y index."""

    k: Integer
    """The cell's 0-based z index."""

    @property
    def key(self) -> str:
        """
        Returns this vector's report key.

        :returns: The mnemonic and the cell's 1-based indices, e.g. `"BPR:1,1,1"`.
        """
        return f"{self.mnemonic}:{self.i + 1},{self.j + 1},{self.k + 1}"

    fills_unknown_with_zero: typing.ClassVar[Boolean] = False
    """Whether a `NaN` in the array `get_cells` gives reads as `0`, for a quantity the model does not track."""

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        """
        Gives the array of every cell this vector reads its value from, so that vectors of the
        same kind are read together with one gather. A vector whose value is not a read from
        one such array returns `None` and is read with `get_value`.

        :param model: The model the cells belong to.
        :param workspace: The run's workspace.
        :param context: The current moment's context, which holds what the vectors recorded
            together share. `None` shares nothing.
        :returns: Shape `(n_cells,)` values of every cell, or `None`. Do not change it.
        """
        return None

    def get_value(
        self,
        *,
        cell_index: Integer,
        workspace: "SimulationWorkspace",
        model: "CompiledBlackOilModel",
    ) -> Number:
        """
        Reads this vector's value for one cell. A vector with no `get_cells` must override it.

        :param cell_index: The cell's flat index.
        :param workspace: The run's workspace.
        :param model: The model the cell belongs to.
        :returns: The cell's value.
        """
        cells = self.get_cells(model=model, workspace=workspace, context=None)
        if cells is None:
            raise NotImplementedError
        value = cells[cell_index]
        return 0.0 if self.fills_unknown_with_zero and np.isnan(value) else value

    def locate_cell(self, *, model: "CompiledBlackOilModel") -> Integer:
        """
        Finds this vector's cell in the model's grid.

        :param model: The model to look the cell up in.
        :returns: The cell's flat index.
        :raises SummaryError: If the cell is outside the model's grid, or the grid has no
            `i`, `j`, `k` layout.
        """
        dimensions = model.reservoir.grid.dimensions
        if dimensions is None:
            raise SummaryError(f"{self.mnemonic}: the model's grid has no `i`, `j`, `k` layout.")

        if not (
            0 <= self.i < dimensions.nx
            and 0 <= self.j < dimensions.ny
            and 0 <= self.k < dimensions.nz
        ):
            raise SummaryError(
                f"{self.key}: cell is outside the {dimensions.nx} x {dimensions.ny} x "
                f"{dimensions.nz} grid."
            )
        return dimensions.flat_index(self.i, self.j, self.k)

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Reads this vector's value for the cell at `i`, `j`, `k`.

        :param model: The model to look the cell up in.
        :param context: The current moment's context, carrying the workspace.
        :returns: The cell's value.
        :raises SummaryError: If the cell is outside the model's grid, or the grid has no
            `i`, `j`, `k` layout.
        """
        return self.get_value(
            cell_index=self.locate_cell(model=model),
            workspace=get_workspace(context=context),
            model=model,
        )


@attrs.frozen(kw_only=True, slots=True)
class BlockPressure(BlockVector):
    """Oil phase pressure in a cell (`BPR`, also written `BPRESSUR`)."""

    mnemonic = "BPR"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        return workspace.reservoir.pressure


@attrs.frozen(kw_only=True, slots=True)
class BlockPressureBPRESSUR(BlockPressure):
    """`BPR` under its other name, `BPRESSUR`, which the vector is then written as."""

    mnemonic = "BPRESSUR"


@attrs.frozen(kw_only=True, slots=True)
class BlockPoreVolume(BlockVector):
    """Pore volume of a cell at the pressure the run holds now (`BPORV`)."""

    mnemonic = "BPORV"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        if context is None:
            return model.reservoir.compute_pore_volumes(workspace.reservoir.pressure)
        return get_pore_volumes(model=model, workspace=workspace, context=context)

    def __call__(self, model: "CompiledBlackOilModel", context: ScheduleContext) -> Number:
        """
        Reads the cell's pore volume from the pore volumes of every cell, which the vectors
        recorded together compute once rather than once for each block.

        :param model: The model to look the cell up in.
        :param context: The current moment's context, carrying the workspace.
        :returns: The cell's pore volume.
        :raises SummaryError: If the cell is outside the model's grid, or the grid has no
            `i`, `j`, `k` layout.
        """
        cell_index = self.locate_cell(model=model)
        workspace = get_workspace(context=context)
        return get_pore_volumes(model=model, workspace=workspace, context=context)[cell_index]


@attrs.frozen(kw_only=True, slots=True)
class BlockGasSaturation(BlockVector):
    """Gas saturation in a cell (`BGSAT`, also written `BSGAS`)."""

    mnemonic = "BGSAT"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        return workspace.reservoir.gas_saturation


@attrs.frozen(kw_only=True, slots=True)
class BlockGasSaturationBSGAS(BlockGasSaturation):
    """`BGSAT` under its other name, `BSGAS`, which the vector is then written as."""

    mnemonic = "BSGAS"


@attrs.frozen(kw_only=True, slots=True)
class BlockOilSaturation(BlockVector):
    """
    Oil saturation in a cell (`BOSAT`, also written `BSOIL`). It is the brine's where the deck
    names its brine oil.
    """

    mnemonic = "BOSAT"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        if is_brine_reported_as_oil(context):
            return workspace.reservoir.water_saturation
        return workspace.reservoir.oil_saturation


@attrs.frozen(kw_only=True, slots=True)
class BlockOilSaturationBSOIL(BlockOilSaturation):
    """`BOSAT` under its other name, `BSOIL`, which the vector is then written as."""

    mnemonic = "BSOIL"


@attrs.frozen(kw_only=True, slots=True)
class BlockWaterSaturation(BlockVector):
    """Water saturation in a cell (`BWSAT`, also written `BSWAT`)."""

    mnemonic = "BWSAT"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        if is_brine_reported_as_oil(context):
            return workspace.reservoir.oil_saturation
        return workspace.reservoir.water_saturation


@attrs.frozen(kw_only=True, slots=True)
class BlockWaterSaturationBSWAT(BlockWaterSaturation):
    """`BWSAT` under its other name, `BSWAT`, which the vector is then written as."""

    mnemonic = "BSWAT"


@attrs.frozen(kw_only=True, slots=True)
class BlockGasOilRatio(BlockVector):
    """Gas dissolved in the oil of a cell (`BRS`), per unit of stock-tank oil, as the solve evaluated it. `0` where the model doesn't track it."""

    mnemonic = "BRS"

    fills_unknown_with_zero = True
    """A cell the model does not track holds `NaN` here, which reads as `0`."""

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        if is_brine_reported_as_oil(context):
            return workspace.reservoir.gas_solubility_in_water
        return workspace.physics.pvt.solution_gas_oil_ratio


@attrs.frozen(kw_only=True, slots=True)
class BlockVaporizedOilGasRatio(BlockVector):
    """Oil vaporized in the gas of a cell (`BRV`), per unit of gas. `0` where the model doesn't track it."""

    mnemonic = "BRV"

    fills_unknown_with_zero = True
    """A cell the model does not track holds `NaN` here, which reads as `0`."""

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        return workspace.physics.pvt.vaporized_oil_gas_ratio


@attrs.frozen(kw_only=True, slots=True)
class BlockOilRelativePermeability(BlockVector):
    """Oil relative permeability in a cell (`BOKR`)."""

    mnemonic = "BOKR"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        return workspace.physics.satfunc.oil_relative_permeability


@attrs.frozen(kw_only=True, slots=True)
class BlockWaterRelativePermeability(BlockVector):
    """Water relative permeability in a cell (`BWKR`)."""

    mnemonic = "BWKR"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        return workspace.physics.satfunc.water_relative_permeability


@attrs.frozen(kw_only=True, slots=True)
class BlockGasRelativePermeability(BlockVector):
    """Gas relative permeability in a cell (`BGKR`)."""

    mnemonic = "BGKR"

    def get_cells(
        self,
        *,
        model: "CompiledBlackOilModel",
        workspace: "SimulationWorkspace",
        context: ScheduleContext | None,
    ) -> CellArray | None:
        return workspace.physics.satfunc.gas_relative_permeability


FPR = FieldAveragePressure
FPRH = FieldHydrocarbonAveragePressure
FPRP = FieldPoreVolumeAveragePressure
FPORV = FieldPoreVolume
FOIP = FieldOilInPlace
FOIPL = FieldOilInPlaceInOil
FOIPG = FieldOilInPlaceInGas
FGIP = FieldGasInPlace
FGIPL = FieldGasInPlaceDissolved
FGIPG = FieldGasInPlaceFree
FWIP = FieldWaterInPlace
FWIPL = FieldWaterInPlaceInWater
FWIPG = FieldWaterInPlaceInGas
AAQT = AnalyticAquiferWaterInflux
AAQR = AnalyticAquiferWaterRate
AAQP = AnalyticAquiferPressure
ANQT = AquiferWaterInflux
ANQR = AquiferWaterRate
ANQP = AquiferAveragePressure
RPR = RegionAveragePressure
RPRH = RegionHydrocarbonAveragePressure
RPRP = RegionPoreVolumeAveragePressure
RPORV = RegionPoreVolume
ROIP = RegionOilInPlace
ROIPL = RegionOilInPlaceInOil
ROIPG = RegionOilInPlaceInGas
RGIP = RegionGasInPlace
RGIPL = RegionGasInPlaceDissolved
RGIPG = RegionGasInPlaceFree
RWIP = RegionWaterInPlace
RWIPL = RegionWaterInPlaceInWater
RWIPG = RegionWaterInPlaceInGas
ROFR = RegionOilFlowRate
ROFT = RegionOilFlowTotal
ROFTL = RegionOilFlowTotalInOil
ROFTG = RegionOilFlowTotalInGas
RGFR = RegionGasFlowRate
RGFT = RegionGasFlowTotal
RGFTL = RegionGasFlowTotalDissolved
RGFTG = RegionGasFlowTotalFree
RWFR = RegionWaterFlowRate
RWFT = RegionWaterFlowTotal
BPORV = BlockPoreVolume
BPR = BlockPressure
BPRESSUR = BlockPressureBPRESSUR
BGSAT = BlockGasSaturation
BSGAS = BlockGasSaturationBSGAS
BOSAT = BlockOilSaturation
BSOIL = BlockOilSaturationBSOIL
BWSAT = BlockWaterSaturation
BSWAT = BlockWaterSaturationBSWAT
BRS = BlockGasOilRatio
BRV = BlockVaporizedOilGasRatio
BOKR = BlockOilRelativePermeability
BWKR = BlockWaterRelativePermeability
BGKR = BlockGasRelativePermeability
