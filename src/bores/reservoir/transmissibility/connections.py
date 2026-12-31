"""
Connection transmissibilities for unstructured polyhedral grids.

References:
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.
    Peaceman, D. W. (1977). Fundamentals of Numerical Reservoir Simulation. Elsevier, Amsterdam.

Interior faces use the harmonic mean of the two half-transmissibilities, boundary faces the half-
transmissibility alone; the formulas are the standard two-point flux ones and the code states them
at `compute_connection_transmissibilities`.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.grids.base import Grid
from bores.precision import get_compute_dtype
from bores.reservoir.transmissibility.edits import (
    edit_connections,
    replace_face_transmissibilities,
)
from bores.reservoir.transmissibility.region_multipliers import apply_region_multipliers
from bores.types import (
    IntArray,
    Integer,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import (
    build_unit_conversion_table,
    get_conversion_factors,
    get_darcy_flow_constant,
)
from bores.utils import scale

if typing.TYPE_CHECKING:
    from bores.reservoir.regions import Regions
    from bores.reservoir.rock import Rock

__all__ = ["ConnectionTransmissibilities", "compute_connection_transmissibilities"]


class ConnectionTransmissibilities(typing.NamedTuple):
    """Precomputed transmissibilities for all connections in a reservoir."""

    interior: NumberArray[OneDimension]
    """
    Shape `(n_interior_faces,)` float64 - TPFA transmissibility for
    every interior face (mD·ft in FIELD units).
    """

    boundary: NumberArray[OneDimension]
    """
    Shape `(n_boundary_faces,)` float64 - half-transmissibility for
    every boundary face.
    """

    nnc: NumberArray[OneDimension] | None
    """
    Shape `(n_nnc,)` float64 or `None` - flow transmissibility of each non-neighbour connection,
    exactly as supplied on the grid. Unlike `interior` and `boundary`, which are geometric
    (permeability x area / length), it already includes the Darcy unit conversion constant, so
    it multiplies mobility and pressure difference directly. 
    
    Same order as `Grid.nnc_cell_indices`; `None` when the grid has no NNCs.
    """

    unit_system: UnitSystem

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `ConnectionTransmissibilities` with transmissibilities
        rescaled to *target*.

        :param target: Target `UnitSystem`.
        :returns: New `ConnectionTransmissibilities` in *target* units.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        # Transmissibility is K * A/d
        transmissibility_factor = factors["permeability"] * factors["area"] / factors["length"]
        return self._replace(
            interior=scale(self.interior, transmissibility_factor),
            boundary=scale(self.boundary, transmissibility_factor),
            nnc=(
                None
                if self.nnc is None
                else scale(
                    self.nnc,
                    factors["reservoir_rate"] * factors["viscosity"] / factors["pressure"],
                )
            ),
            unit_system=target,
        )


def compute_connection_transmissibilities(
    grid: Grid,
    rock: "Rock",
    *,
    regions: "Regions | None" = None,
    net_to_gross: NumberOrArray[OneDimension] | None = None,
    unit_system: UnitSystem | None = None,
    dtype: npt.DTypeLike = None,
) -> ConnectionTransmissibilities:
    """
    Computes TPFA transmissibilities for all connections in an unstructured grid.

    Each cell's half-transmissibility toward a face is
    `A · |(K n) · c| / |c|²`, with `c` the vector from the cell centroid to the face centroid
    and `K = diag(Kx, Ky, Kz)`. This is exact for orthogonal grids and stays consistent for
    tilted and skewed faces.

    **Interior / boundary faces** use the standard harmonic-mean / half-T formulas.

    **NNC transmissibilities** are returned as given on the grid. They are flow
    transmissibilities (the Darcy constant is already included) and, since an NNC has no shared
    surface, nothing is computed from rock properties.

    **Multiplier application**:

    - Directional MULT arrays (MULTX, MULTX-, MULTY, MULTY-, MULTZ, MULTZ-) are
      applied only to regular face-based connections (interior, boundary, and fault).
      NNCs are not directional and are not affected.
    - `MULTFLT` is applied to face-based fault connections only.
    - `EDITNNC` multiplies and `EDITNNCR` replaces the NNCs and the interior faces between cells
      that are not neighbours in the grid's indices, before `MULTREGT`, so that the region
      multiplier applies once to the edited value.
    - `MULTREGT` (from `regions`) is applied to interior faces and NNCs, never to boundary
      faces, after the directional and fault multipliers and the edits.
    - `TRANX`, `TRANY` and `TRANZ` (`rock.transmissibility_edits`) come last. They replace an
      interior face's value and no multiplier is applied to it.

    Note: On construction the transmissibilities are normalised to the
        declared `unit_system` (defaults to the grid's own unit system).
        However, it is advised that both grid and rock are in the same unit
        system.

    :param grid: Fully constructed `bores.grids.base.Grid`.
    :param rock: `Rock` with `absolute_permeability` and `net_to_gross`. Net-to-gross scales
        Kx and Ky only, not Kz.
    :param regions: Optional regions. Their `MULTREGT` multipliers, if any, scale the interior
        faces and the NNCs.
    :param net_to_gross: Optional override for the NTG array.
    :param dtype: NumPy floating dtype for output arrays. Defaults to `bores.get_compute_dtype()`.
    :returns: `ConnectionTransmissibilities` named tuple.
    :raises ValueError: If permeability or NTG array lengths do not match `grid.n_cells`.
    """
    dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
    target_unit_system = unit_system if unit_system is not None else grid.unit_system
    unit_conversion_table: UnitConversionTable | None = None
    if target_unit_system != grid.unit_system:
        unit_conversion_table = build_unit_conversion_table()
        # Normalise grid to the target unit system.
        grid = grid.convert(target_unit_system, table=unit_conversion_table)

    # Normalise rock to the target unit system (if needed).
    rock = rock.convert(target_unit_system, table=unit_conversion_table)

    kx = rock.absolute_permeability.x.astype(dtype, copy=False)
    ky = rock.absolute_permeability.y.astype(dtype, copy=False)
    kz = rock.absolute_permeability.z.astype(dtype, copy=False)
    ntg = np.asarray(rock.net_to_gross if net_to_gross is None else net_to_gross, dtype=dtype)

    n_cells = grid.n_cells
    for name, array in (("Kx", kx), ("Ky", ky), ("Kz", kz), ("NTG", ntg)):
        if array.shape != (n_cells,):
            raise ValueError(f"{name} array has shape {array.shape}; expected ({n_cells},).")

    # Net-to-gross reduces horizontal flow only. Vertical flow crosses the whole gross
    # thickness of the cell, so Kz is not scaled.
    effective_kx = kx * ntg
    effective_ky = ky * ntg
    effective_kz = kz

    interior_face_indices = grid.interior_face_indices
    boundary_face_indices = grid.boundary_face_indices

    # The cell index is `i + j * nx + k * nx * ny` only where the dimensions say so.
    n_columns = n_rows = 0
    if grid.dimensions is not None and (
        grid.dimensions.nx * grid.dimensions.ny * grid.dimensions.nz == n_cells
    ):
        n_columns, n_rows = grid.dimensions.nx, grid.dimensions.ny

    side_offsets = (
        grid.face_side_offsets
        if grid.face_side_offsets is not None
        else np.empty((0, 2, 3), dtype=np.float64)
    )

    interior_transmissibilities = compute_interior_tpfa_transmissibilities(
        interior_face_indices=interior_face_indices,
        face_cell_indices=grid.face_cell_indices,
        face_centroids=grid.face_centroids,
        face_areas=grid.face_areas,
        face_unit_normals=grid.face_unit_normals,
        cell_centroids=grid.cell_centroids,  # type: ignore[arg-type]
        effective_kx=effective_kx,  # type: ignore[arg-type]
        effective_ky=effective_ky,  # type: ignore[arg-type]
        effective_kz=effective_kz,  # type: ignore[arg-type]
        face_side_offsets=side_offsets,
        n_columns=n_columns,
        n_rows=n_rows,
        dtype=dtype,
    )

    boundary_transmissibilities = compute_boundary_half_transmissibilities(
        boundary_face_indices=boundary_face_indices,
        face_cell_indices=grid.face_cell_indices,
        face_centroids=grid.face_centroids,
        face_areas=grid.face_areas,
        face_unit_normals=grid.face_unit_normals,
        cell_centroids=grid.cell_centroids,  # type: ignore[arg-type]
        effective_kx=effective_kx,  # type: ignore[arg-type]
        effective_ky=effective_ky,  # type: ignore[arg-type]
        effective_kz=effective_kz,  # type: ignore[arg-type]
        face_side_offsets=side_offsets,
        dtype=dtype,
    )

    if grid.has_transmissibility_multipliers:
        interior_transmissibilities, boundary_transmissibilities = apply_directional_multipliers(
            interior_transmissibilities=interior_transmissibilities,
            boundary_transmissibilities=boundary_transmissibilities,
            interior_face_indices=interior_face_indices,
            boundary_face_indices=boundary_face_indices,
            face_cell_indices=grid.face_cell_indices,
            face_unit_normals=grid.face_unit_normals,
            positive_x_multipliers=grid.positive_x_transmissibility_multipliers,
            negative_x_multipliers=grid.negative_x_transmissibility_multipliers,
            positive_y_multipliers=grid.positive_y_transmissibility_multipliers,
            negative_y_multipliers=grid.negative_y_transmissibility_multipliers,
            positive_z_multipliers=grid.positive_z_transmissibility_multipliers,
            negative_z_multipliers=grid.negative_z_transmissibility_multipliers,
            n_columns=n_columns,
            n_rows=n_rows,
        )

    nnc_transmissibilities: NumberArray[OneDimension] | None = None
    if grid.n_nnc > 0 and grid.nnc_transmissibilities is not None:
        nnc_transmissibilities = typing.cast(
            "NumberArray[OneDimension]", grid.nnc_transmissibilities.astype(dtype, copy=True)
        )

    # Apply `MULTFLT` to face-based connections
    if grid.fault_face_indices is not None and grid.fault_transmissibility_multipliers is not None:
        interior_transmissibilities, boundary_transmissibilities = apply_fault_face_multipliers(
            interior_transmissibilities=interior_transmissibilities,
            boundary_transmissibilities=boundary_transmissibilities,
            interior_face_indices=interior_face_indices,
            boundary_face_indices=boundary_face_indices,
            fault_face_indices=grid.fault_face_indices,
            fault_transmissibility_multipliers=grid.fault_transmissibility_multipliers,
        )

    edits = rock.transmissibility_edits
    darcy_constant = get_darcy_flow_constant(target_unit_system)
    face_cells = grid.face_cell_indices[interior_face_indices]
    if edits is not None and (edits.has_cell_transmissibilities or edits.n_edits > 0):
        if n_columns == 0:
            raise ValueError(
                "`TRANX`, `TRANY`, `TRANZ`, `EDITNNC` and `EDITNNCR` need a grid whose cell index "
                "is `i + j * nx + k * nx * ny`, and this grid's dimensions do not say so."
            )
        interior_transmissibilities = interior_transmissibilities.astype(dtype, copy=False)
        # `EDITNNC` and `EDITNNCR` come before `MULTREGT`, which then multiplies the edited
        # value once, as it multiplies any connection.
        edit_connections(
            edits,
            interior_transmissibilities=interior_transmissibilities,
            face_cells=face_cells,  # type: ignore[arg-type]
            nnc_transmissibilities=nnc_transmissibilities,
            nnc_cells=grid.nnc_cell_indices if nnc_transmissibilities is not None else None,
            n_columns=n_columns,
            n_rows=n_rows,
            darcy_constant=darcy_constant,
        )

    if regions is not None and regions.transmissibility_multipliers:
        interior_transmissibilities = interior_transmissibilities.astype(dtype, copy=False)
        apply_region_multipliers(
            tables=regions.transmissibility_multipliers,
            regions=regions,
            interior_transmissibilities=interior_transmissibilities,
            interior_face_indices=interior_face_indices,
            face_cell_indices=grid.face_cell_indices,
            face_unit_normals=grid.face_unit_normals,
            nnc_transmissibilities=nnc_transmissibilities,
            nnc_cell_indices=grid.nnc_cell_indices,
            dimensions=(
                (grid.dimensions.nx, grid.dimensions.ny, grid.dimensions.nz)
                if grid.dimensions is not None
                and grid.dimensions.nx * grid.dimensions.ny * grid.dimensions.nz == n_cells
                else None
            ),
        )

    if edits is not None and edits.has_cell_transmissibilities:
        # The deck's transmissibility of a face is the face's own: no multiplier is applied to it
        replace_face_transmissibilities(
            edits,
            interior_transmissibilities=interior_transmissibilities,
            face_cells=face_cells,  # type: ignore[arg-type]
            n_columns=n_columns,
            n_rows=n_rows,
            darcy_constant=darcy_constant,
        )

    return ConnectionTransmissibilities(
        interior=interior_transmissibilities.astype(dtype, copy=False),
        boundary=boundary_transmissibilities.astype(dtype, copy=False),
        nnc=nnc_transmissibilities,
        unit_system=target_unit_system,
    )


@numba.njit(cache=True, inline="always")
def compute_half_transmissibility(
    kx: Number,
    ky: Number,
    kz: Number,
    normal_x: Number,
    normal_y: Number,
    normal_z: Number,
    area: Number,
    offset_x: Number,
    offset_y: Number,
    offset_z: Number,
) -> Number:
    """
    Returns one cell's half-transmissibility toward a face.

    `T = A · |(K n) · c| / |c|²`, with `c` the vector from the cell centroid to the face
    centroid and `n` the face normal. For a diagonal permeability tensor `K`. For a face
    perpendicular to an axis through the cell centroid this reduces to `K A / d`; on a skewed
    or tilted face it keeps the flow driven by the permeability along `c` and the distance
    along `c`, rather than treating the normal as the flow direction.

    :param kx: Effective permeability along x.
    :param ky: Effective permeability along y.
    :param kz: Effective permeability along z.
    :param normal_x: x component of the face unit normal.
    :param normal_y: y component of the face unit normal.
    :param normal_z: z component of the face unit normal.
    :param area: Face area.
    :param offset_x: x of the vector from the cell centroid to the face centroid.
    :param offset_y: y of that vector.
    :param offset_z: z of that vector.
    :returns: The half-transmissibility, zero for a cell centroid on its own face.
    """
    squared_distance = offset_x * offset_x + offset_y * offset_y + offset_z * offset_z
    if squared_distance <= 0.0:
        return 0.0
    projected = kx * normal_x * offset_x + ky * normal_y * offset_y + kz * normal_z * offset_z
    return area * abs(projected) / squared_distance


@numba.njit(cache=True, inline="always")
def compute_directional_half_transmissibility(
    permeability: Number,
    normal_x: Number,
    normal_y: Number,
    normal_z: Number,
    area: Number,
    offset_x: Number,
    offset_y: Number,
    offset_z: Number,
) -> Number:
    """
    Returns one cell's half-transmissibility toward a face, with a single permeability.

    `T = A K |n . c| / |c|^2`, with `c` the vector from the cell's centre to the centre of its
    own side that holds the face and `K` the cell's permeability along the grid direction of
    the face.

    :param permeability: Effective permeability of the cell along the face's grid direction.
    :param normal_x: x component of the face unit normal.
    :param normal_y: y component of the face unit normal.
    :param normal_z: z component of the face unit normal.
    :param area: Face area.
    :param offset_x: x of the vector from the cell centre to the centre of its side.
    :param offset_y: y of that vector.
    :param offset_z: z of that vector.
    :returns: The half-transmissibility, zero for a cell centre on its own side.
    """
    squared_distance = offset_x * offset_x + offset_y * offset_y + offset_z * offset_z
    if squared_distance <= 0.0:
        return 0.0
    projected = normal_x * offset_x + normal_y * offset_y + normal_z * offset_z
    return area * permeability * abs(projected) / squared_distance


@numba.njit(cache=True, inline="always")
def get_face_direction(
    owner: Integer,
    neighbour: Integer,
    n_columns: Integer,
    n_rows: Integer,
    normal_x: Number,
    normal_y: Number,
    normal_z: Number,
) -> Integer:
    """
    Returns the grid direction of a face: `0` for x, `1` for y and `2` for z.

    Between two cells of a grid with `nx * ny * nz` cells the direction follows from their
    positions: a different `i` is x, otherwise a different `j` is y, otherwise the same column
    is z. A boundary face, or a grid of unknown dimensions (`n_columns` of zero), takes the dominant
    component of the face normal.

    :param owner: Flat index of the owner cell.
    :param neighbour: Flat index of the neighbour cell, negative on a boundary face.
    :param n_columns: Cells in x, or zero when the dimensions are unknown.
    :param n_rows: Cells in y.
    :param normal_x: x component of the face unit normal.
    :param normal_y: y component of the face unit normal.
    :param normal_z: z component of the face unit normal.
    :returns: The direction.
    """
    if n_columns > 0 and neighbour >= 0:
        layer = n_columns * n_rows
        if neighbour % n_columns != owner % n_columns:
            return 0
        if (neighbour % layer) // n_columns != (owner % layer) // n_columns:
            return 1
        return 2
    ax = abs(normal_x)
    ay = abs(normal_y)
    az = abs(normal_z)
    if ax >= ay and ax >= az:
        return 0
    if ay >= ax and ay >= az:
        return 1
    return 2


@numba.njit(cache=True, inline="always")
def get_directional_permeability(kx: Number, ky: Number, kz: Number, direction: Integer) -> Number:
    """
    Returns the permeability along a grid direction.

    :param kx: Effective permeability along x.
    :param ky: Effective permeability along y.
    :param kz: Effective permeability along z.
    :param direction: `0` for x, `1` for y, `2` for z.
    :returns: The permeability of that direction.
    """
    if direction == 0:
        return kx
    if direction == 1:
        return ky
    return kz


@numba.njit(parallel=True, cache=True)
def compute_interior_tpfa_transmissibilities(
    interior_face_indices: IntArray[OneDimension],
    face_cell_indices: IntArray[TwoDimensions],
    face_centroids: NumberArray[TwoDimensions],
    face_areas: NumberArray[OneDimension],
    face_unit_normals: NumberArray[TwoDimensions],
    cell_centroids: NumberArray[TwoDimensions],
    effective_kx: NumberArray[OneDimension],
    effective_ky: NumberArray[OneDimension],
    effective_kz: NumberArray[OneDimension],
    face_side_offsets: NumberArray[ThreeDimensions],
    n_columns: Integer,
    n_rows: Integer,
    dtype: npt.DTypeLike,
) -> NumberArray[OneDimension]:
    """
    Returns harmonic-mean TPFA transmissibilities for all interior faces.

    With `face_side_offsets` each cell's half-T comes from
    `compute_directional_half_transmissibility`, with the permeability along the face's grid
    direction (`get_face_direction`). Without them it comes from `compute_half_transmissibility`
    with the vector from the cell centroid to the face centroid. Full harmonic T:
    `T_A · T_B / (T_A + T_B)`.

    :param interior_face_indices: Shape `(n_interior,)`.
    :param face_cell_indices: Shape `(n_faces, 2)`.
    :param face_centroids: Shape `(n_faces, 3)`.
    :param face_areas: Shape `(n_faces,)`.
    :param face_unit_normals: Shape `(n_faces, 3)`.
    :param cell_centroids: Shape `(n_cells, 3)`.
    :param effective_kx: Shape `(n_cells,)`.
    :param effective_ky: Shape `(n_cells,)`.
    :param effective_kz: Shape `(n_cells,)`.
    :param face_side_offsets: Shape `(n_faces, 2, 3)` vector from each cell's centre to the
        centre of its own side that holds the face, or shape `(0, 2, 3)` for none.
    :param n_columns: Cells in x, or zero when the cell index is not `i + j * nx + k * nx * ny`.
    :param n_rows: Cells in y.
    :param dtype: Output dtype.
    :returns: Shape `(n_interior,)` transmissibility array.
    """
    n_interior = interior_face_indices.shape[0]
    transmissibilities = np.zeros(n_interior, dtype=dtype)

    for idx in numba.prange(n_interior):  # type: ignore
        face_idx = interior_face_indices[idx]
        owner = face_cell_indices[face_idx, 0]
        neighbour = face_cell_indices[face_idx, 1]

        nx = face_unit_normals[face_idx, 0]
        ny = face_unit_normals[face_idx, 1]
        nz = face_unit_normals[face_idx, 2]
        area = face_areas[face_idx]

        if face_side_offsets.shape[0] > 0:
            direction = get_face_direction(
                owner=owner,
                neighbour=neighbour,
                n_columns=n_columns,
                n_rows=n_rows,
                normal_x=nx,
                normal_y=ny,
                normal_z=nz,
            )
            T_a = compute_directional_half_transmissibility(
                permeability=get_directional_permeability(
                    kx=effective_kx[owner],  # type: ignore[arg-type]
                    ky=effective_ky[owner],  # type: ignore[arg-type]
                    kz=effective_kz[owner],  # type: ignore[arg-type]
                    direction=direction,
                ),
                normal_x=nx,
                normal_y=ny,
                normal_z=nz,
                area=area,  # type: ignore[arg-type]
                offset_x=face_side_offsets[face_idx, 0, 0],
                offset_y=face_side_offsets[face_idx, 0, 1],
                offset_z=face_side_offsets[face_idx, 0, 2],
            )
            T_b = compute_directional_half_transmissibility(
                permeability=get_directional_permeability(
                    kx=effective_kx[neighbour],  # type: ignore[arg-type]
                    ky=effective_ky[neighbour],  # type: ignore[arg-type]
                    kz=effective_kz[neighbour],  # type: ignore[arg-type]
                    direction=direction,
                ),
                normal_x=nx,
                normal_y=ny,
                normal_z=nz,
                area=area,  # type: ignore[arg-type]
                offset_x=face_side_offsets[face_idx, 1, 0],
                offset_y=face_side_offsets[face_idx, 1, 1],
                offset_z=face_side_offsets[face_idx, 1, 2],
            )
            if T_a + T_b > 0.0:
                transmissibilities[idx] = (T_a * T_b) / (T_a + T_b)
            continue

        fx = face_centroids[face_idx, 0]
        fy = face_centroids[face_idx, 1]
        fz = face_centroids[face_idx, 2]

        T_a = compute_half_transmissibility(
            kx=effective_kx[owner],  # type: ignore[arg-type]
            ky=effective_ky[owner],  # type: ignore[arg-type]
            kz=effective_kz[owner],  # type: ignore[arg-type]
            normal_x=nx,
            normal_y=ny,
            normal_z=nz,
            area=area,  # type: ignore[arg-type]
            offset_x=fx - cell_centroids[owner, 0],
            offset_y=fy - cell_centroids[owner, 1],
            offset_z=fz - cell_centroids[owner, 2],
        )
        T_b = compute_half_transmissibility(
            kx=effective_kx[neighbour],  # type: ignore[arg-type]
            ky=effective_ky[neighbour],  # type: ignore[arg-type]
            kz=effective_kz[neighbour],  # type: ignore[arg-type]
            normal_x=nx,
            normal_y=ny,
            normal_z=nz,
            area=area,  # type: ignore[arg-type]
            offset_x=fx - cell_centroids[neighbour, 0],
            offset_y=fy - cell_centroids[neighbour, 1],
            offset_z=fz - cell_centroids[neighbour, 2],
        )

        if T_a + T_b > 0.0:
            transmissibilities[idx] = (T_a * T_b) / (T_a + T_b)

    return transmissibilities


@numba.njit(parallel=True, cache=True)
def compute_boundary_half_transmissibilities(
    boundary_face_indices: IntArray[OneDimension],
    face_cell_indices: IntArray[TwoDimensions],
    face_centroids: NumberArray[TwoDimensions],
    face_areas: NumberArray[OneDimension],
    face_unit_normals: NumberArray[TwoDimensions],
    cell_centroids: NumberArray[TwoDimensions],
    effective_kx: NumberArray[OneDimension],
    effective_ky: NumberArray[OneDimension],
    effective_kz: NumberArray[OneDimension],
    face_side_offsets: NumberArray[ThreeDimensions],
    dtype: npt.DTypeLike,
) -> NumberArray[OneDimension]:
    """
    Returns owner half-transmissibilities for all boundary faces.

    The half-T comes from `compute_directional_half_transmissibility` when `face_side_offsets`
    are given, with the permeability along the dominant direction of the face normal, and
    otherwise from `compute_half_transmissibility`.

    :param boundary_face_indices: Shape `(n_boundary,)`.
    :param face_cell_indices: Shape `(n_faces, 2)`.
    :param face_centroids: Shape `(n_faces, 3)`.
    :param face_areas: Shape `(n_faces,)`.
    :param face_unit_normals: Shape `(n_faces, 3)`.
    :param cell_centroids: Shape `(n_cells, 3)`.
    :param effective_kx: Shape `(n_cells,)`.
    :param effective_ky: Shape `(n_cells,)`.
    :param effective_kz: Shape `(n_cells,)`.
    :param face_side_offsets: Shape `(n_faces, 2, 3)` vector from each cell's centre to the
        centre of its own side that holds the face, or shape `(0, 2, 3)` for none.
    :param dtype: Output dtype.
    :returns: Shape `(n_boundary,)` half-transmissibility array.
    """
    n_boundary = boundary_face_indices.shape[0]
    transmissibilities = np.zeros(n_boundary, dtype=dtype)

    for idx in numba.prange(n_boundary):  # type: ignore
        face_idx = boundary_face_indices[idx]
        owner = face_cell_indices[face_idx, 0]

        if face_side_offsets.shape[0] > 0:
            direction = get_face_direction(
                owner=owner,
                neighbour=-1,
                n_columns=0,
                n_rows=0,
                normal_x=face_unit_normals[face_idx, 0],
                normal_y=face_unit_normals[face_idx, 1],
                normal_z=face_unit_normals[face_idx, 2],
            )
            transmissibilities[idx] = compute_directional_half_transmissibility(
                permeability=get_directional_permeability(
                    kx=effective_kx[owner],  # type: ignore[arg-type]
                    ky=effective_ky[owner],  # type: ignore[arg-type]
                    kz=effective_kz[owner],  # type: ignore[arg-type]
                    direction=direction,
                ),
                normal_x=face_unit_normals[face_idx, 0],
                normal_y=face_unit_normals[face_idx, 1],
                normal_z=face_unit_normals[face_idx, 2],
                area=face_areas[face_idx],  # type: ignore[arg-type]
                offset_x=face_side_offsets[face_idx, 0, 0],
                offset_y=face_side_offsets[face_idx, 0, 1],
                offset_z=face_side_offsets[face_idx, 0, 2],
            )
            continue

        transmissibilities[idx] = compute_half_transmissibility(
            kx=effective_kx[owner],  # type: ignore[arg-type]
            ky=effective_ky[owner],  # type: ignore[arg-type]
            kz=effective_kz[owner],  # type: ignore[arg-type]
            normal_x=face_unit_normals[face_idx, 0],
            normal_y=face_unit_normals[face_idx, 1],
            normal_z=face_unit_normals[face_idx, 2],
            area=face_areas[face_idx],  # type: ignore[arg-type]
            offset_x=face_centroids[face_idx, 0] - cell_centroids[owner, 0],
            offset_y=face_centroids[face_idx, 1] - cell_centroids[owner, 1],
            offset_z=face_centroids[face_idx, 2] - cell_centroids[owner, 2],
        )

    return transmissibilities


@numba.njit(cache=True)
def apply_directional_multipliers(
    interior_transmissibilities: NumberArray[OneDimension],
    boundary_transmissibilities: NumberArray[OneDimension],
    interior_face_indices: IntArray[OneDimension],
    boundary_face_indices: IntArray[OneDimension],
    face_cell_indices: IntArray[TwoDimensions],
    face_unit_normals: NumberArray,
    positive_x_multipliers: NumberArray[OneDimension] | None,
    negative_x_multipliers: NumberArray[OneDimension] | None,
    positive_y_multipliers: NumberArray[OneDimension] | None,
    negative_y_multipliers: NumberArray[OneDimension] | None,
    positive_z_multipliers: NumberArray[OneDimension] | None,
    negative_z_multipliers: NumberArray[OneDimension] | None,
    n_columns: Integer,
    n_rows: Integer,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Scales face transmissibilities by per-cell directional MULT arrays (in-place).

    The direction of a face between two cells is the one in which their `i, j, k` differ (x
    for a different `i`, otherwise y for a different `j`, otherwise z), and the owner sits on
    the negative side of the face when its index is the smaller one in that direction. Where
    the cell index has no `i, j, k` (`n_columns` of zero), or on a boundary face, the direction
    is the dominant component of the unit normal, which points from the owner cell to the
    neighbour cell (outward from the owner for a boundary face), and the owner sits on the
    negative side when that component is positive. The owner's positive multiplier (`MULTX`)
    and the neighbour's negative multiplier (`MULTX-`) apply when the owner is on the negative
    side, and the roles are swapped otherwise. A boundary face uses the owner's positive
    multiplier when its normal points in the positive direction and the owner's negative
    multiplier otherwise.

    NNCs are not affected.

    :param interior_transmissibilities: Shape `(n_interior,)`.
    :param boundary_transmissibilities: Shape `(n_boundary,)`.
    :param interior_face_indices: Global face indices for interior faces.
    :param boundary_face_indices: Global face indices for boundary faces.
    :param face_cell_indices: Shape `(n_faces, 2)`.
    :param face_unit_normals: Shape `(n_faces, 3)`.
    :param positive_x_multipliers: MULTX or `None`.
    :param negative_x_multipliers: MULTX- or `None`.
    :param positive_y_multipliers: MULTY or `None`.
    :param negative_y_multipliers: MULTY- or `None`.
    :param positive_z_multipliers: MULTZ or `None`.
    :param negative_z_multipliers: MULTZ- or `None`.
    :param n_columns: Cells in x, or zero when the cell index is not `i + j * nx + k * nx * ny`.
    :param n_rows: Cells in y.
    :returns: Updated `(interior_transmissibilities, boundary_transmissibilities)`.
    """
    n_interior = len(interior_face_indices)
    n_boundary = len(boundary_face_indices)

    for idx in range(n_interior):
        face_idx = interior_face_indices[idx]
        owner = face_cell_indices[face_idx, 0]
        neighbour = face_cell_indices[face_idx, 1]

        nx = face_unit_normals[face_idx, 0]
        ny = face_unit_normals[face_idx, 1]
        nz = face_unit_normals[face_idx, 2]

        direction = get_face_direction(
            owner=owner,
            neighbour=neighbour,
            n_columns=n_columns,
            n_rows=n_rows,
            normal_x=nx,
            normal_y=ny,
            normal_z=nz,
        )
        if n_columns > 0:
            layer = n_columns * n_rows
            if direction == 0:
                owner_first = neighbour % n_columns > owner % n_columns
            elif direction == 1:
                owner_first = (neighbour % layer) // n_columns > (owner % layer) // n_columns
            else:
                owner_first = neighbour // layer > owner // layer
        elif direction == 0:
            owner_first = nx >= 0.0
        elif direction == 1:
            owner_first = ny >= 0.0
        else:
            owner_first = nz >= 0.0

        multiplier = 1.0
        if direction == 0:
            owner_side = positive_x_multipliers if owner_first else negative_x_multipliers
            neighbour_side = negative_x_multipliers if owner_first else positive_x_multipliers
        elif direction == 1:
            owner_side = positive_y_multipliers if owner_first else negative_y_multipliers
            neighbour_side = negative_y_multipliers if owner_first else positive_y_multipliers
        else:
            owner_side = positive_z_multipliers if owner_first else negative_z_multipliers
            neighbour_side = negative_z_multipliers if owner_first else positive_z_multipliers

        if owner_side is not None:
            multiplier *= owner_side[owner]
        if neighbour_side is not None:
            multiplier *= neighbour_side[neighbour]
        interior_transmissibilities[idx] *= multiplier

    for idx in range(n_boundary):
        face_idx = boundary_face_indices[idx]
        owner = face_cell_indices[face_idx, 0]

        nx = face_unit_normals[face_idx, 0]
        ny = face_unit_normals[face_idx, 1]
        nz = face_unit_normals[face_idx, 2]
        ax = abs(nx)
        ay = abs(ny)
        az = abs(nz)

        if ax >= ay and ax >= az:
            owner_side = positive_x_multipliers if nx >= 0.0 else negative_x_multipliers
        elif ay >= ax and ay >= az:
            owner_side = positive_y_multipliers if ny >= 0.0 else negative_y_multipliers
        else:
            owner_side = positive_z_multipliers if nz >= 0.0 else negative_z_multipliers

        if owner_side is not None:
            boundary_transmissibilities[idx] *= owner_side[owner]

    return interior_transmissibilities, boundary_transmissibilities


def apply_fault_face_multipliers(
    interior_transmissibilities: NumberArray[OneDimension],
    boundary_transmissibilities: NumberArray[OneDimension],
    interior_face_indices: IntArray[OneDimension],
    boundary_face_indices: IntArray[OneDimension],
    fault_face_indices: typing.Mapping[str, IntArray[OneDimension]],
    fault_transmissibility_multipliers: typing.Mapping[str, Number],
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Applies `MULTFLT` multipliers to face-based fault connections (in-place).

    Only faces tagged with `ConnectionType.*_FAULT_FACE` (i.e. present in
    `fault_face_indices`) are affected. NNCs are handled separately. A face that belongs
    to more than one fault is scaled by each fault's multiplier.

    :param interior_transmissibilities: Shape `(n_interior,)`.
    :param boundary_transmissibilities: Shape `(n_boundary,)`.
    :param interior_face_indices: Global face indices for interior faces.
    :param boundary_face_indices: Global face indices for boundary faces.
    :param fault_face_indices: `{name: face_indices}`.
    :param fault_transmissibility_multipliers: `{name: multiplier}`.
    :returns: Updated transmissibility arrays.
    """
    # interior_face_indices = np.asarray(interior_face_indices)
    # boundary_face_indices = np.asarray(boundary_face_indices)
    interior_order = np.argsort(interior_face_indices, kind="stable")
    boundary_order = np.argsort(boundary_face_indices, kind="stable")
    sorted_interior = interior_face_indices[interior_order]
    sorted_boundary = boundary_face_indices[boundary_order]

    for fault_name, face_indices in fault_face_indices.items():
        multiplier = fault_transmissibility_multipliers.get(fault_name, 1.0)
        if multiplier == 1:
            continue
        faces = np.asarray(face_indices)
        if faces.size == 0:
            continue

        if sorted_interior.size > 0:
            found = np.searchsorted(sorted_interior, faces)
            found = np.minimum(found, sorted_interior.size - 1)
            is_interior = sorted_interior[found] == faces
            np.multiply.at(
                interior_transmissibilities, interior_order[found[is_interior]], multiplier
            )
        else:
            is_interior = np.zeros(faces.shape, dtype=np.bool_)

        remaining = faces[~is_interior]
        if remaining.size > 0 and sorted_boundary.size > 0:
            found = np.searchsorted(sorted_boundary, remaining)
            found = np.minimum(found, sorted_boundary.size - 1)
            is_boundary = sorted_boundary[found] == remaining
            np.multiply.at(
                boundary_transmissibilities, boundary_order[found[is_boundary]], multiplier
            )

    return interior_transmissibilities, boundary_transmissibilities
