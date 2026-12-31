"""
Flow of the components between fluid-in-place regions (`ROFR`, `ROFT`, `RGFR`, `RGFT`, `RWFR`,
`RWFT` and their parts), at stock-tank conditions.

The pairs of regions to report, the connections that join them and the orientation of each are
found once, when the solver workspace is built. After every accepted step one compiled kernel
evaluates, at the converged iterate and with the upwind directions the last assembly used, the flux
of each (component, phase) pair across those connections only, and adds it to the running totals.
A run that asks for no such vector has no `FlowRegions`, and nothing here runs.

Wells, aquifers and the boundary are not connections between two cells, so they are not counted: a
well perforated in two regions is reported by the well vectors only.
"""

import typing

import attrs
import numba
import numpy as np

from bores.solvers.assembly.topology import Connections
from bores.types import (
    FloatArray,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel
    from bores.schedule.base import ScheduleItem
    from bores.solvers.workspace import SolverWorkspace

__all__ = [
    "FLOW_TERMS",
    "N_FLOW_TERMS",
    "FlowRegions",
    "accumulate_flow_between_regions",
    "build_flow_regions",
    "get_pair_code",
    "get_requested_flow_regions",
]

FLOW_TERMS: tuple[str, ...] = (
    "oil in the oil phase",
    "oil in the gas phase",
    "gas in the liquid phases",
    "gas in the gas phase",
    "water",
)
"""The parts of the flow that are kept for every pair of regions, in the order of their columns."""

N_FLOW_TERMS = len(FLOW_TERMS)
"""How many parts of the flow are kept for a pair of regions."""

CODE_STRIDE = 1 << 31
"""What the first region of a pair is multiplied by to make the pair's code."""

OIL, WATER, GAS = 0, 1, 2

TERM_OF_PAIR = np.full((3, 3), -1, dtype=np.int64)
"""Shape `(3, 3)`. The column of `FlowRegions.rates` that the flux of a (component, phase) pair
adds to: indexed by component then phase, -1 for a pair that carries no mass."""
TERM_OF_PAIR[OIL, OIL] = 0
TERM_OF_PAIR[OIL, GAS] = 1
TERM_OF_PAIR[GAS, OIL] = 2
TERM_OF_PAIR[GAS, WATER] = 2
TERM_OF_PAIR[GAS, GAS] = 3
TERM_OF_PAIR[WATER, WATER] = 4
TERM_OF_PAIR[WATER, GAS] = 4


def get_pair_code(*, first: Integer, second: Integer) -> int:
    """
    The code of a pair of regions, which orders and identifies it.

    :param first: The lower region number.
    :param second: The higher region number.
    :returns: A number that is the same for the pair and for no other.
    """
    return int(first) * CODE_STRIDE + int(second)


@attrs.define(kw_only=True, slots=True, eq=False)
class FlowRegions:
    """
    The pairs of regions whose flow is reported, the connections between them, and the flow of the
    last accepted step and of the run so far. Each pair is kept once, lower region first, and a
    flow from the higher region to the lower is its negative.
    """

    pair_codes: IntArray[OneDimension]
    """Shape `(n_pairs,)` int64, ascending. `get_pair_code` of each pair."""

    border_connections: IntArray[OneDimension]
    """Shape `(n_border,)` int64. The index in `Connections` of each connection that joins the
    cells of two regions of a pair."""

    border_pairs: IntArray[OneDimension]
    """Shape `(n_border,)` int64. The position among `pair_codes` of each border connection's
    pair."""

    border_signs: IntArray[OneDimension]
    """Shape `(n_border,)` int64. +1 where the owner row of the connection is in the lower region
    of its pair, so the flux from owner to neighbour is from the lower region to the higher; -1
    where it is the other way round."""

    rates: NumberArray[TwoDimensions]
    """Shape `(n_pairs, N_FLOW_TERMS)`. The flow from the lower region to the higher over the last
    accepted step, as a surface volume per unit of time in the units the wells report (stock-tank
    barrels or cubic metres of oil and water, standard cubic length of gas)."""

    totals: NumberArray[TwoDimensions]
    """Shape `(n_pairs, N_FLOW_TERMS)`. What `rates` has added up to over the accepted steps, as
    surface volumes."""

    to_reporting: NumberArray[OneDimension]
    """Shape `(3,)`. What a surface volume of oil, water and gas is multiplied by to be in the
    units the wells report."""

    def read(
        self,
        *,
        first: Integer,
        second: Integer,
        terms: tuple[int, ...],
        cumulative: bool,
    ) -> Number:
        """
        Reads the flow from one region to another.

        :param first: The region the flow leaves.
        :param second: The region the flow enters.
        :param terms: The columns to add: indexes into `FLOW_TERMS`.
        :param cumulative: Whether to read the total over the run, not the rate of the last step.
        :returns: The flow, negative where it runs from the higher region to the lower, and zero
            for two regions no connection joins or for a region with itself.
        """
        if first == second:
            return 0.0

        lower, higher = (first, second) if first < second else (second, first)
        code = get_pair_code(first=lower, second=higher)
        position = int(np.searchsorted(self.pair_codes, code))
        if position >= self.pair_codes.shape[0] or self.pair_codes[position] != code:
            return 0.0

        source = self.totals if cumulative else self.rates
        value = float(source[position, list(terms)].sum())
        return value if first < second else -value


def get_requested_flow_regions(
    *, items: typing.Iterable["ScheduleItem[CompiledBlackOilModel]"]
) -> list[tuple[int, int]]:
    """
    Finds the pairs of regions whose flow the summary vectors of a schedule record.

    :param items: The items of the schedule.
    :returns: The pairs, as the vectors name them, none if no vector asks for such a flow.
    """
    from bores.reservoir.summary import RegionFlowVector
    from bores.schedule.summary import RecordSummary

    requested: list[tuple[int, int]] = []
    # `Summary` types are protocols, which are slow to check an instance against, and a schedule
    # repeats a few types over many items
    asks_for_flow: dict[type, bool] = {}
    for item in items:
        if not isinstance(item.action, RecordSummary):
            continue
        for quantity in item.action.quantities:
            kind = type(quantity)
            if kind not in asks_for_flow:
                asks_for_flow[kind] = issubclass(kind, RegionFlowVector)
            if asks_for_flow[kind]:
                requested.append((int(quantity.first), int(quantity.second)))  # type: ignore[attr-defined]
    return requested


def build_flow_regions(
    *,
    requested: typing.Iterable[tuple[Integer, Integer]],
    regions: IntCellArray,
    row_to_cell: IntArray[OneDimension],
    connections: Connections,
    stb_to_volume_factor: Number,
) -> FlowRegions | None:
    """
    Finds the connections that join the pairs of regions asked for.

    :param requested: The pairs of region numbers whose flow is reported, in either order.
    :param regions: Shape `(n_cells,)`. The fluid-in-place region number of every cell.
    :param row_to_cell: Shape `(n_rows,)`. The cell of every row.
    :param connections: The connections of the model, with the flux positive from owner to
        neighbour.
    :param stb_to_volume_factor: The volume of a stock-tank barrel in the model's units.
    :returns: The flows to keep, or `None` if no pair asked for has two different regions to join.
    """
    pairs = sorted({
        (int(min(first, second)), int(max(first, second)))
        for first, second in requested
        if first != second and min(first, second) > 0
    })
    if not pairs or connections.get_count() == 0:
        return None

    pair_codes = np.array(
        [get_pair_code(first=first, second=second) for first, second in pairs], dtype=np.int64
    )
    row_regions = np.asarray(regions)[row_to_cell].astype(np.int64)
    owner_region = row_regions[connections.rows[:, 0]]
    neighbour_region = row_regions[connections.rows[:, 1]]
    lower = np.minimum(owner_region, neighbour_region)
    higher = np.maximum(owner_region, neighbour_region)
    codes = lower * CODE_STRIDE + higher
    position = np.minimum(np.searchsorted(pair_codes, codes), pair_codes.shape[0] - 1)
    joins = (pair_codes[position] == codes) & (owner_region != neighbour_region)
    border = np.flatnonzero(joins)
    return FlowRegions(
        pair_codes=pair_codes,  # type: ignore[arg-type]
        border_connections=border.astype(np.int64),  # type: ignore[arg-type]
        border_pairs=position[border].astype(np.int64),  # type: ignore[arg-type]
        border_signs=np.where(owner_region[border] < neighbour_region[border], 1, -1).astype(  # type: ignore[arg-type]
            np.int64
        ),
        rates=np.zeros((pair_codes.shape[0], N_FLOW_TERMS), dtype=np.float64),  # type: ignore[arg-type]
        totals=np.zeros((pair_codes.shape[0], N_FLOW_TERMS), dtype=np.float64),  # type: ignore[arg-type]
        to_reporting=np.array(
            [1.0 / stb_to_volume_factor, 1.0 / stb_to_volume_factor, 1.0], dtype=np.float64
        ),  # type: ignore[arg-type]
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def add_border_flows(
    *,
    border_connections: IntArray[OneDimension],
    border_pairs: IntArray[OneDimension],
    border_signs: IntArray[OneDimension],
    pairs: IntArray[TwoDimensions],
    term_of_pair: IntArray[TwoDimensions],
    connection_rows: IntArray[TwoDimensions],
    transmissibility: FloatArray[OneDimension],
    depth_difference: FloatArray[OneDimension],
    threshold_pressure: NumberArray[OneDimension],
    frozen_upwind: IntArray[TwoDimensions],
    phase_pressures: FloatArray[TwoDimensions],
    densities: FloatArray[TwoDimensions],
    mobilities: FloatArray[TwoDimensions],
    multipliers: FloatArray[OneDimension],
    surface_densities: FloatArray[TwoDimensions],
    to_reporting: NumberArray[OneDimension],
    time_step_size: Number,
    out_rates: NumberArray[TwoDimensions],
    out_totals: NumberArray[TwoDimensions],
) -> None:
    """
    Sets the rates of every pair to the flow across its border connections, and adds the step's
    volumes to the totals.

    The flux is the one `assemble_rows` puts in the residual: the upwind mobility of the
    (component, phase) pair times the potential difference, less the threshold pressure, times the
    transmissibility and the mean multiplier of the two cells. It is a mass rate, so it is divided
    by the stock-tank density of the component in the cell of the lower region of the pair.

    :param border_connections: `FlowRegions.border_connections`.
    :param border_pairs: `FlowRegions.border_pairs`.
    :param border_signs: `FlowRegions.border_signs`.
    :param pairs: Shape `(n_pairs, 2)` (component, phase) pairs, `PhaseSystem.pairs`.
    :param term_of_pair: `TERM_OF_PAIR`.
    :param connection_rows: Shape `(n_connections, 2)` owner and neighbour row.
    :param transmissibility: Shape `(n_connections,)` flow transmissibility.
    :param depth_difference: Shape `(n_connections,)` `gamma * (depth_owner - depth_neighbour)`.
    :param threshold_pressure: Shape `(n_connections,)` threshold pressure.
    :param frozen_upwind: `UpwindState.frozen`.
    :param phase_pressures: Shape `(n_rows, 3)` phase pressures at the iterate.
    :param densities: Shape `(n_rows, 3)` phase densities at the iterate.
    :param mobilities: Shape `(n_rows, n_pairs)` mobility of each (component, phase) pair.
    :param multipliers: Shape `(n_rows,)` transmissibility multiplier of each row.
    :param surface_densities: Shape `(n_rows, 3)` stock-tank density of each component.
    :param to_reporting: Shape `(3,)` what a surface volume of each component is multiplied by to
        be in the units the wells report.
    :param time_step_size: The step size.
    :param out_rates: Shape `(n_region_pairs, N_FLOW_TERMS)`, overwritten.
    :param out_totals: Shape `(n_region_pairs, N_FLOW_TERMS)`, added to.
    """
    for pair in range(out_rates.shape[0]):
        for term in range(out_rates.shape[1]):
            out_rates[pair, term] = 0.0

    for border in range(border_connections.shape[0]):
        connection = border_connections[border]
        owner = connection_rows[connection, 0]
        neighbour = connection_rows[connection, 1]
        sign = border_signs[border]
        lower = owner if sign > 0 else neighbour
        weight = transmissibility[connection] * 0.5 * (multipliers[owner] + multipliers[neighbour])
        depth = depth_difference[connection]
        threshold = threshold_pressure[connection]
        for pair in range(pairs.shape[0]):
            component = pairs[pair, 0]
            phase = pairs[pair, 1]
            potential = (
                phase_pressures[owner, phase]
                - phase_pressures[neighbour, phase]
                - 0.5 * (densities[owner, phase] + densities[neighbour, phase]) * depth
            )
            held = frozen_upwind[connection, phase]
            if held > 0:
                upwind = owner
            elif held < 0:
                upwind = neighbour
            else:
                upwind = owner if potential >= 0.0 else neighbour

            if threshold > 0.0:
                if abs(potential) <= threshold:
                    potential = 0.0
                elif potential > 0.0:
                    potential -= threshold
                else:
                    potential += threshold

            mass_rate = mobilities[upwind, pair] * potential * weight
            volume_rate = (
                sign * mass_rate / surface_densities[lower, component] * to_reporting[component]
            )
            out_rates[border_pairs[border], term_of_pair[component, phase]] += volume_rate

    for pair in range(out_rates.shape[0]):
        for term in range(out_rates.shape[1]):
            out_totals[pair, term] += out_rates[pair, term] * time_step_size


def accumulate_flow_between_regions(
    *, workspace: "SolverWorkspace", time_step_size: Number
) -> None:
    """
    Evaluates the flow between regions at the converged iterate of an accepted step and adds it to
    the totals. Does nothing for a run that reports no such flow.

    :param workspace: The solver workspace, assembled at the converged iterate of the step.
    :param time_step_size: The step size.
    """
    flows = workspace.flow_regions
    if flows is None:
        return

    connections = workspace.topology.connections
    properties = workspace.properties
    static = workspace.static
    system = workspace.phase_system
    add_border_flows(
        border_connections=flows.border_connections,
        border_pairs=flows.border_pairs,
        border_signs=flows.border_signs,
        pairs=system.pairs,
        term_of_pair=TERM_OF_PAIR,
        connection_rows=connections.rows,
        transmissibility=connections.transmissibility,
        depth_difference=connections.depth_difference,
        threshold_pressure=connections.threshold_pressure,
        frozen_upwind=workspace.upwind.frozen,  # type: ignore[union-attr]
        phase_pressures=properties.phase_pressures,
        densities=properties.densities,
        mobilities=properties.mobilities,
        multipliers=properties.transmissibility_multipliers,
        surface_densities=static.surface_densities,
        to_reporting=flows.to_reporting,
        time_step_size=time_step_size,
        out_rates=flows.rates,
        out_totals=flows.totals,
    )
