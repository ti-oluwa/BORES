"""
Numerical aquifers (`AQUNUM` and `AQUCON`).

A numerical aquifer is a chain of grid cells that are given an aquifer's volume, depth and rock
and are joined to the reservoir by non-neighbour connections. The solver sees ordinary cells and
ordinary connections, so nothing in it knows about them: `NumericalAquifers.apply` rewrites the
grid, rock and regions, and the aquifer is what the rewritten cells and connections are.
"""

import typing

import attrs
import numba
import numpy as np
from typing_extensions import Self

from bores.datastructures import GridDimensions
from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.grids.base import CellStatus, Grid
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Permeability, Rock
from bores.reservoir.state import ReservoirState
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    IntArray,
    Integer,
    Number,
    NumberOrArray,
    OneDimension,
)
from bores.utils import get_darcy_flow_constant

__all__ = [
    "AquiferConnection",
    "NumericalAquifer",
    "NumericalAquiferCell",
    "NumericalAquifers",
    "compute_aquifer_cell_transmissibility",
    "compute_chain_transmissibilities",
    "compute_connection_transmissibility",
]

FACES = ("I-", "I+", "J-", "J+", "K-", "K+")
"""The faces of a cell a connection can be made to."""


def compute_aquifer_cell_transmissibility(
    *,
    area: NumberOrArray[OneDimension],
    length: NumberOrArray[OneDimension],
    permeability: NumberOrArray[OneDimension],
) -> NumberOrArray[OneDimension]:
    """
    The geometric transmissibility of half an aquifer cell, `2 k A / L`: from its centre to its
    end, `k A / (L / 2)`.

    :param area: Cross-section of the cell, or of each of several cells.
    :param length: Length of the cell along the flow, or of each cell.
    :param permeability: Permeability, or of each cell.
    :returns: The geometric transmissibility, before the Darcy constant, of one cell or of each.
    """
    return 2.0 * permeability * area / length  # type: ignore[return-value]


def compute_chain_transmissibilities(
    *,
    areas: CellArray,
    lengths: CellArray,
    permeabilities: CellArray,
    darcy_constant: Number,
) -> CellArray:
    """
    The flow transmissibility between each cell of an aquifer and the next one, the two halves in
    series: `1 / (1 / T_i + 1 / T_{i+1})` with `T = 2 k A / L`.

    :param areas: Shape `(n,)`, the cells' cross-sections, in record order.
    :param lengths: Shape `(n,)`, the cells' lengths.
    :param permeabilities: Shape `(n,)`, the cells' permeabilities.
    :param darcy_constant: `get_darcy_flow_constant` of the unit system.
    :returns: Shape `(n - 1,)`, the transmissibility of each link.
    """
    half = np.asarray(
        compute_aquifer_cell_transmissibility(
            area=areas, length=lengths, permeability=permeabilities
        )
    )
    return darcy_constant * half[:-1] * half[1:] / (half[:-1] + half[1:])  # type: ignore[return-value]


def compute_connection_transmissibility(
    *,
    aquifer_half: NumberOrArray[OneDimension],
    reservoir_half: NumberOrArray[OneDimension],
    multiplier: Number,
    darcy_constant: Number,
) -> NumberOrArray[OneDimension]:
    """
    The flow transmissibility between an aquifer's first cell and a reservoir cell: the two
    halves in series, times the record's multiplier.

    :param aquifer_half: Geometric half-transmissibility of the aquifer cell, or of each connection.
    :param reservoir_half: Geometric half-transmissibility of the reservoir cell's face, or of each
        connection.
    :param multiplier: `AQUCON`'s transmissibility multiplier.
    :param darcy_constant: `get_darcy_flow_constant` of the unit system.
    :returns: The transmissibility.
    """
    return (  # type: ignore[return-value]
        darcy_constant
        * multiplier
        * aquifer_half
        * reservoir_half
        / (aquifer_half + reservoir_half)
    )


@numba.njit(cache=True)
def compute_reservoir_face_halves(
    i_first: Integer,
    i_last: Integer,
    j_first: Integer,
    j_last: Integer,
    k_first: Integer,
    k_last: Integer,
    nx: Integer,
    ny: Integer,
    nz: Integer,
    direction: Integer,
    step: Integer,
    lengths: CellArray,
    volumes: CellArray,
    permeability: CellArray,
    net_to_gross: CellArray,
    multipliers: CellArray,
    has_multipliers: Boolean,
    reservoir_active: BooleanCellArray,
    allow_internal: Boolean,
) -> tuple[IntArray[OneDimension], CellArray, CellArray]:
    """
    The geometric half-transmissibility of one face of each reservoir cell of a box, `2 m k A / d`
    with `d` the cell's size across the face and `A` its area (volume over `d`). Net-to-gross
    scales the permeability of the `I` and `J` faces only.

    A cell is left out if it is not a reservoir cell (inactive, or an aquifer cell), if its
    neighbour across the face is a reservoir cell and `allow_internal` is off, or if the half is
    not positive. Nothing is allocated beyond the three results, and the box is walked, not listed.

    :param i_first: First `i` of the box, 0-based.
    :param i_last: Last `i` of the box, inclusive.
    :param j_first: First `j` of the box.
    :param j_last: Last `j` of the box.
    :param k_first: First `k` of the box.
    :param k_last: Last `k` of the box.
    :param nx: Cells in x.
    :param ny: Cells in y.
    :param nz: Cells in z.
    :param direction: The axis of the face, 0, 1 or 2.
    :param step: `1` for a face on the positive side of its cell, `-1` for the negative one.
    :param lengths: Shape `(n_cells,)`, each cell's size along `direction`.
    :param volumes: Shape `(n_cells,)`.
    :param permeability: Shape `(n_cells,)`, along `direction`.
    :param net_to_gross: Shape `(n_cells,)`.
    :param multipliers: Shape `(n_cells,)`, the `MULT` of the face's side; unread if
        `has_multipliers` is off.
    :param has_multipliers: Whether `multipliers` applies.
    :param reservoir_active: Shape `(n_cells,)`, the cells the aquifer may connect to.
    :param allow_internal: Whether a face with an active neighbour is kept.
    :returns: The cells kept, their halves and their face areas.
    """
    count = (i_last - i_first + 1) * (j_last - j_first + 1) * (k_last - k_first + 1)
    cells = np.empty(count, dtype=np.int64)
    halves = np.empty(count, dtype=np.float64)
    areas = np.empty(count, dtype=np.float64)
    kept = 0
    for k in range(k_first, k_last + 1):
        for j in range(j_first, j_last + 1):
            for i in range(i_first, i_last + 1):
                cell = i + nx * (j + ny * k)
                if not reservoir_active[cell]:
                    continue
                if not allow_internal:
                    ni = i + (step if direction == 0 else 0)
                    nj = j + (step if direction == 1 else 0)
                    nk = k + (step if direction == 2 else 0)
                    if (
                        0 <= ni < nx
                        and 0 <= nj < ny
                        and 0 <= nk < nz
                        and reservoir_active[ni + nx * (nj + ny * nk)]
                    ):
                        continue
                length = lengths[cell]
                if not length > 0.0:
                    continue
                area = volumes[cell] / length
                face_permeability = permeability[cell]
                if direction < 2:
                    face_permeability *= net_to_gross[cell]
                half = 2.0 * face_permeability * area / length
                if has_multipliers:
                    half *= multipliers[cell]
                if not half > 0.0:
                    continue
                cells[kept] = cell
                halves[kept] = half
                areas[kept] = area
                kept += 1
    return cells[:kept], halves[:kept], areas[:kept]  # type: ignore[return-value]


@attrs.frozen
class NumericalAquiferCell:
    """A grid cell turned into part of a numerical aquifer (one `AQUNUM` record)."""

    aquifer_id: Integer
    """The aquifer the cell belongs to."""

    cell: Integer
    """0-based flat index of the cell in the grid."""

    area: Number
    """Cross-section of the cell perpendicular to the flow."""

    length: Number
    """Length of the cell along the flow."""

    porosity: Number | None = None
    """Porosity; the cell's own if `None`."""

    permeability: Number | None = None
    """Permeability the cell's transmissibilities are computed with; the cell's own if `None`."""

    depth: Number | None = None
    """Depth of the cell's centre; the cell's own if `None`."""

    initial_pressure: Number | None = None
    """Pressure at `depth`; equilibration gives it if `None`."""

    pvt_region: Integer | None = None
    """PVT region; the cell's own if `None`."""

    saturation_region: Integer | None = None
    """Saturation region; the cell's own if `None`."""


@attrs.frozen
class AquiferConnection:
    """One `AQUCON` record: the reservoir cells of a box whose face the aquifer touches."""

    aquifer_id: Integer
    """The aquifer that is connected."""

    lower: tuple[Integer, Integer, Integer]
    """0-based `(i, j, k)` of the box's first cell."""

    upper: tuple[Integer, Integer, Integer]
    """0-based `(i, j, k)` of the box's last cell, inclusive."""

    face: str
    """The face of those cells the aquifer touches, one of `FACES`."""

    multiplier: Number = 1.0
    """Multiplies the transmissibility of each connection."""

    uses_face_area: Boolean = False
    """Whether the aquifer's half is computed with the face's area (`TRANS_OPTION 1`) and not the
    aquifer cell's cross-section."""

    allow_internal_cells: Boolean = False
    """Whether a face that adjoins an active cell is connected too."""


@attrs.frozen
class NumericalAquifer:
    """A numerical aquifer: its cells in chain order, and what they are connected to."""

    aquifer_id: Integer
    """The aquifer's number."""

    cells: tuple[NumericalAquiferCell, ...]
    """The cells, in record order. The first one is what the reservoir is connected to."""

    connections: tuple[AquiferConnection, ...] = ()
    """The connections to the reservoir."""


def get_direction(face: str) -> Integer:
    """The axis of a face, 0 for `I`, 1 for `J` and 2 for `K`."""
    return "IJK".index(face[0])


class AquiferCellData(typing.NamedTuple):
    """The records of every aquifer cell as arrays in record order."""

    area: CellArray
    """Cross-sections."""

    length: CellArray
    """Lengths."""

    porosity: CellArray
    """Porosities, the grid cell's own where the record has none."""

    permeability: CellArray
    """Permeabilities, the grid cell's own where the record has none."""

    record_depth: CellArray
    """Depths of the records, `nan` where there is none."""

    pvt_region: IntArray[OneDimension]
    """PVT regions of the records, `0` where there is none."""

    saturation_region: IntArray[OneDimension]
    """Saturation regions of the records, `0` where there is none."""


@attrs.frozen
class NumericalAquifers:
    """The numerical aquifers of a deck."""

    aquifers: tuple[NumericalAquifer, ...]
    """The aquifers, in the order of their first record."""

    @property
    def cells(self) -> IntArray[OneDimension]:
        """0-based flat indices of every aquifer cell."""
        return np.array(  # type: ignore[return-value]
            [cell.cell for aquifer in self.aquifers for cell in aquifer.cells], dtype=np.int64
        )

    @classmethod
    def from_deck(cls, deck_file: DeckFile, *, dimensions: GridDimensions) -> Self | None:
        """
        Reads `AQUNUM` and `AQUCON`.

        :param deck_file: The deck.
        :param dimensions: The grid's dimensions, to turn each record's IJK into a cell.
        :returns: The aquifers, `None` if the deck has none.
        :raises ValidationError: If a cell is in the deck's aquifers twice, a cell or box is outside
            the grid, or a connection names an aquifer that has no cells.
        """
        if not deck_file.has("AQUNUM"):
            return None

        def index(i: Integer, j: Integer, k: Integer, *, source: str) -> Integer:
            if not (
                1 <= i <= dimensions.nx and 1 <= j <= dimensions.ny and 1 <= k <= dimensions.nz
            ):
                raise ValidationError(
                    f"{source} names cell ({i}, {j}, {k}), outside the {dimensions.nx} x "
                    f"{dimensions.ny} x {dimensions.nz} grid."
                )
            return int(dimensions.flat_index(i - 1, j - 1, k - 1))

        cells_of: dict[Integer, list[NumericalAquiferCell]] = {}
        seen: set[Integer] = set()
        for record in deck_file.get("AQUNUM"):  # type: ignore[union-attr]
            cell = index(record["i"], record["j"], record["k"], source="`AQUNUM`")
            if cell in seen:
                raise ValidationError(
                    f"`AQUNUM` names cell ({record['i']}, {record['j']}, {record['k']}) twice."
                )
            seen.add(cell)
            for name in ("area", "length"):
                if not record[name] > 0.0:
                    raise ValidationError(f"`AQUNUM` {name} must be positive; got {record[name]}.")
            cells_of.setdefault(int(record["aquifer_id"]), []).append(
                NumericalAquiferCell(
                    aquifer_id=int(record["aquifer_id"]),
                    cell=cell,
                    area=float(record["area"]),
                    length=float(record["length"]),
                    porosity=to_optional(record["porosity"], float),
                    permeability=to_optional(record["permeability"], float),
                    depth=to_optional(record["depth"], float),
                    initial_pressure=to_optional(record["initial_pressure"], float),
                    pvt_region=to_optional(record["pvt_table_number"], int),
                    saturation_region=to_optional(record["saturation_table_number"], int),
                )
            )

        connections_of: dict[Integer, list[AquiferConnection]] = {}
        if deck_file.has("AQUCON"):
            for record in deck_file.get("AQUCON"):  # type: ignore[union-attr]
                aquifer_id = int(record["aquifer_id"])
                if aquifer_id not in cells_of:
                    raise ValidationError(
                        f"`AQUCON` connects aquifer {aquifer_id}, which `AQUNUM` does not define."
                    )
                for i, j, k in (
                    (record["i1"], record["j1"], record["k1"]),
                    (record["i2"], record["j2"], record["k2"]),
                ):
                    index(i, j, k, source="`AQUCON`")
                if (
                    record["i1"] > record["i2"]
                    or record["j1"] > record["j2"]
                    or (record["k1"] > record["k2"])
                ):
                    raise ValidationError(f"`AQUCON` box of aquifer {aquifer_id} is empty.")
                connections_of.setdefault(aquifer_id, []).append(
                    AquiferConnection(
                        aquifer_id=aquifer_id,
                        lower=(record["i1"] - 1, record["j1"] - 1, record["k1"] - 1),
                        upper=(record["i2"] - 1, record["j2"] - 1, record["k2"] - 1),
                        face=record["face"],
                        multiplier=float(record["transmissibility_multiplier"]),
                        uses_face_area=record["transmissibility_option"] == 1,
                        allow_internal_cells=record["allow_internal_cells"] == "YES",
                    )
                )

        return cls(
            aquifers=tuple(
                NumericalAquifer(
                    aquifer_id=aquifer_id,
                    cells=tuple(cells),
                    connections=tuple(connections_of.get(aquifer_id, ())),
                )
                for aquifer_id, cells in cells_of.items()
            )
        )

    def apply(self, *, grid: Grid, rock: Rock, regions: Regions) -> tuple[Grid, Rock, Regions]:
        """
        Makes the aquifer cells what the aquifers say they are.

        Each aquifer cell becomes active with the volume `area * length`, the depth, porosity,
        permeability and regions of its record, and a net-to-gross of one. The faces it had are
        cut, by zero transmissibility multipliers on all six of its sides, so the only flow
        into it is through the connections made here: a chain of connections between the cells
        of an aquifer, and one from its first cell to each reservoir cell of its `AQUCON`
        records. These are appended to the grid's non-neighbour connections.

        The connections are computed from the arrays as they are given, before anything is
        written, so a reservoir cell is never read after an aquifer cell has been changed, and
        only the arrays that change are copied.

        :param grid: The grid, with the aquifer cells in it (active or not).
        :param rock: The rock, in the grid's unit system.
        :param regions: The regions.
        :returns: The grid, rock and regions with the aquifers applied.
        :raises ValidationError: If a cell's porosity or permeability, from its record or its
            own, is not positive.
        """
        assert grid.cell_volumes is not None and grid.cell_centroids is not None
        assert grid.cell_statuses is not None and grid.dimensions is not None
        darcy = get_darcy_flow_constant(grid.unit_system)
        dimensions = grid.dimensions
        cells = self.cells
        permeabilities = (
            rock.absolute_permeability.x,
            rock.absolute_permeability.y,
            rock.absolute_permeability.z,
        )
        lengths = (grid.cell_length_x, grid.cell_length_y, grid.cell_length_z)
        reservoir_active = grid.cell_statuses == int(CellStatus.ACTIVE)
        reservoir_active[cells] = False

        data = self.get_cell_data(porosity=rock.porosity, permeability=permeabilities[0])
        bad = ~((data.porosity > 0.0) & (data.permeability > 0.0))
        if bad.any():
            raise ValidationError(
                f"Numerical aquifer cell {int(cells[bad][0])} needs a positive porosity and "
                f"permeability; got {float(data.porosity[bad][0])} and "
                f"{float(data.permeability[bad][0])}."
            )

        rows: list[IntArray[OneDimension]] = []
        values: list[CellArray] = []
        offset = 0
        for aquifer in self.aquifers:
            count = len(aquifer.cells)
            part = slice(offset, offset + count)
            offset += count
            first = int(cells[part][0])
            chain = compute_chain_transmissibilities(
                areas=data.area[part],  # type: ignore[arg-type]
                lengths=data.length[part],  # type: ignore[arg-type]
                permeabilities=data.permeability[part],  # type: ignore[arg-type]
                darcy_constant=darcy,
            )
            rows.append(np.stack([cells[part][:-1], cells[part][1:]], axis=1))  # type: ignore[arg-type]
            values.append(chain)

            for connection in aquifer.connections:
                direction = get_direction(connection.face)
                name = (
                    f"{'positive' if connection.face[1] == '+' else 'negative'}_"
                    f"{'xyz'[direction]}_transmissibility_multipliers"
                )
                side = getattr(grid, name)
                reservoir_cells, reservoir_half, face_area = compute_reservoir_face_halves(
                    i_first=connection.lower[0],
                    i_last=connection.upper[0],
                    j_first=connection.lower[1],
                    j_last=connection.upper[1],
                    k_first=connection.lower[2],
                    k_last=connection.upper[2],
                    nx=dimensions.nx,
                    ny=dimensions.ny,
                    nz=dimensions.nz,
                    direction=direction,
                    step=1 if connection.face[1] == "+" else -1,
                    lengths=lengths[direction],
                    volumes=grid.cell_volumes,
                    permeability=permeabilities[direction],
                    net_to_gross=rock.net_to_gross,
                    multipliers=side if side is not None else rock.net_to_gross[:0],  # type: ignore[arg-type]
                    has_multipliers=side is not None,
                    reservoir_active=reservoir_active,
                    allow_internal=connection.allow_internal_cells,
                )
                aquifer_half = compute_aquifer_cell_transmissibility(
                    area=face_area if connection.uses_face_area else data.area[part][0],
                    length=data.length[part][0],
                    permeability=data.permeability[part][0],
                )
                rows.append(
                    np.stack([np.full_like(reservoir_cells, first), reservoir_cells], axis=1)  # type: ignore[arg-type]
                )
                values.append(
                    compute_connection_transmissibility(  # type: ignore[arg-type]
                        aquifer_half=aquifer_half,
                        reservoir_half=reservoir_half,
                        multiplier=connection.multiplier,
                        darcy_constant=darcy,
                    )
                )

        pairs = np.concatenate(rows) if rows else np.empty((0, 2), dtype=np.int64)
        flow = np.concatenate(values) if values else np.empty(0)
        if grid.nnc_cell_indices is not None and len(grid.nnc_cell_indices):
            assert grid.nnc_transmissibilities is not None
            pairs = np.concatenate([np.asarray(grid.nnc_cell_indices), pairs])
            flow = np.concatenate([np.asarray(grid.nnc_transmissibilities), flow])

        statuses = grid.cell_statuses.copy()
        statuses[cells] = int(CellStatus.ACTIVE)
        volumes = grid.cell_volumes.copy()
        volumes[cells] = data.area * data.length
        centroids = grid.cell_centroids.copy()
        has_depth = ~np.isnan(data.record_depth)
        centroids[cells[has_depth], 2] = data.record_depth[has_depth]
        multipliers = {}
        for name in MULTIPLIER_NAMES:
            current = getattr(grid, name)
            values_of = (
                np.ones(grid.n_cells, dtype=np.float64) if current is None else current.copy()
            )
            values_of[cells] = 0.0
            multipliers[name] = values_of

        porosity = rock.porosity.copy()
        porosity[cells] = data.porosity
        net_to_gross = rock.net_to_gross.copy()
        net_to_gross[cells] = 1.0
        components = []
        for component in permeabilities:
            component = component.copy()
            component[cells] = data.permeability
            components.append(component)

        pvt_region = regions.pvt_region
        if pvt_region is not None:
            pvt_region = pvt_region.copy()
            pvt_region[cells] = np.where(
                data.pvt_region > 0, data.pvt_region, np.maximum(pvt_region[cells], 1)
            )
        saturation_region = regions.saturation_region
        if saturation_region is not None:
            saturation_region = saturation_region.copy()
            saturation_region[cells] = np.where(
                data.saturation_region > 0,
                data.saturation_region,
                np.maximum(saturation_region[cells], 1),
            )

        new_grid = attrs.evolve(
            grid,
            cell_statuses=statuses,
            cell_volumes=volumes,
            cell_centroids=centroids,
            nnc_cell_indices=pairs if len(pairs) else None,
            nnc_transmissibilities=flow if len(pairs) else None,
            **multipliers,
        )
        new_rock = attrs.evolve(
            rock,
            porosity=porosity,
            net_to_gross=net_to_gross,
            absolute_permeability=Permeability(  # type: ignore[arg-type]
                x=components[0], y=components[1], z=components[2]
            ),
        )
        new_regions = attrs.evolve(
            regions, pvt_region=pvt_region, saturation_region=saturation_region
        )
        return new_grid, new_rock, new_regions

    def get_cell_data(
        self,
        *,
        porosity: CellArray,
        permeability: CellArray,
    ) -> AquiferCellData:
        """
        The aquifer cells' records as arrays, in record order, with a defaulted field taken from
        the grid cell itself.

        :param porosity: Shape `(n_cells,)`, the rock's porosity.
        :param permeability: Shape `(n_cells,)`, the rock's `x` permeability.
        :returns: The records as arrays.
        """
        entries = [entry for aquifer in self.aquifers for entry in aquifer.cells]
        cells = self.cells

        def column(name: str, *, default: Number) -> CellArray:
            return np.array(  # type: ignore[return-value]
                [
                    default if getattr(entry, name) is None else getattr(entry, name)
                    for entry in entries
                ],
                dtype=np.float64,
            )

        record_porosity = column("porosity", default=np.nan)
        record_permeability = column("permeability", default=np.nan)
        return AquiferCellData(
            area=column("area", default=np.nan),
            length=column("length", default=np.nan),
            porosity=np.where(np.isnan(record_porosity), porosity[cells], record_porosity),  # type: ignore[arg-type]
            permeability=np.where(  # type: ignore[arg-type]
                np.isnan(record_permeability), permeability[cells], record_permeability
            ),
            record_depth=column("depth", default=np.nan),
            pvt_region=column("pvt_region", default=0.0).astype(np.int64),  # type: ignore[arg-type]
            saturation_region=column("saturation_region", default=0.0).astype(np.int64),  # type: ignore[arg-type]
        )

    def apply_initial_state(self, state: ReservoirState) -> ReservoirState:
        """
        Fills the aquifer cells with water at their record's pressure.

        Equilibration has already run, at the cells' depths, so the pressure is what it gave
        unless the record has one. Every aquifer cell holds only water, whatever the equilibrium
        contacts say: its saturations are one, zero and zero.

        :param state: The initial state, from equilibration.
        :returns: The state with the aquifer cells filled.
        """
        pressure = np.asarray(state.pressure).copy()
        water = np.asarray(state.water_saturation).copy()
        oil = np.asarray(state.oil_saturation).copy()
        gas = np.asarray(state.gas_saturation).copy()
        for aquifer in self.aquifers:
            for entry in aquifer.cells:
                water[entry.cell] = 1.0
                oil[entry.cell] = 0.0
                gas[entry.cell] = 0.0
                if entry.initial_pressure is not None:
                    pressure[entry.cell] = entry.initial_pressure
        return attrs.evolve(
            state,
            pressure=pressure,
            water_saturation=water,
            oil_saturation=oil,
            gas_saturation=gas,
        )


MULTIPLIER_NAMES = (
    "positive_x_transmissibility_multipliers",
    "negative_x_transmissibility_multipliers",
    "positive_y_transmissibility_multipliers",
    "negative_y_transmissibility_multipliers",
    "positive_z_transmissibility_multipliers",
    "negative_z_transmissibility_multipliers",
)


def to_optional(value: typing.Any, kind: type) -> typing.Any:
    """`value` as `kind`, `None` for a defaulted field."""
    return None if value is None else kind(value)
