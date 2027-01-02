"""
Compiled, array-based boundary condition structures.

Only the analytic aquifers (Carter-Tracy and Fetkovich) are compiled here. A numerical aquifer
(`AQUNUM`, `AQUCON`) is made of cells and connections that the grid holds, so the solver reads
it as part of the reservoir and it has no compiled form (see `aquifers.numerical`).
"""

import enum
import math
import types
import typing
import warnings

import numpy as np

from bores.constants import c
from bores.errors import ValidationError
from bores.precision import COMPUTE_DTYPE
from bores.reservoir.boundary.aquifers.carter_tracy import CarterTracyAquifer
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.reservoir.boundary.base import FluxBasis
from bores.reservoir.boundary.conditions import BoundaryConditions
from bores.reservoir.boundary.types import (
    ConstantFluxBoundary,
    ConstantPressureBoundary,
    ProductivityIndexBoundary,
)
from bores.reservoir.model import Reservoir
from bores.types import (
    Boolean,
    BooleanArray,
    FluidPhase,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)
from bores.units import get_conversion_factors, get_hydrostatic_gradient_factor

__all__ = [
    "CARTER_TRACY_AQUIFER_KIND",
    "FETKOVICH_AQUIFER_KIND",
    "AquiferKind",
    "AquiferSource",
    "CompiledAquifers",
    "CompiledBoundaryConditions",
    "CompiledProductivityIndices",
    "compile_boundary_conditions",
    "drop_boundaries",
    "get_unconstrained_face_mask",
    "restrict_to_faces",
    "share_total_fluxes",
]


class AquiferKind(enum.IntEnum):
    """Tag value for `CompiledAquifers.kinds`."""

    CARTER_TRACY = 0
    FETKOVICH = 1


# Plain-int mirrors of AquiferKind's own values, for use inside `@numba.njit`
# code, where comparing against an IntEnum member directly is best avoided.
CARTER_TRACY_AQUIFER_KIND: Integer = AquiferKind.CARTER_TRACY.value
FETKOVICH_AQUIFER_KIND: Integer = AquiferKind.FETKOVICH.value


PHASE_TAGS: dict[FluidPhase, int] = {FluidPhase.OIL: 0, FluidPhase.WATER: 1, FluidPhase.GAS: 2}
"""
Tag of each phase: its column in a `(n_cells, 3)` phase pressure array, and the value of
`wells.compile.FluidPhaseTag`. Kept here so the boundary package does not import the wells.
"""

AQUIFER_PHASE = FluidPhase.WATER
"""An analytic aquifer carries water."""

NO_PHASE_TAG = -1
"""Tag of a face that carries no flux or inflow."""


class CompiledProductivityIndices(typing.NamedTuple):
    """Every `ProductivityIndexBoundary` region's faces, flattened row-per-face."""

    owner_cells: IntArray[OneDimension]
    """Shape `(n_faces,)`. Each face's owner cell, precomputed once so no grid lookup on the hot path."""

    face_positions: IntArray[OneDimension]
    """Shape `(n_faces,)`. Positions into `Grid.boundary_face_indices`, same order as `owner_cells`."""

    row_of_face: IntArray[OneDimension]
    """Shape `(n_faces,)`. Which region (row into `pressure_boundary`/`productivity_index`) owns this face."""

    pressure_boundary: NumberArray[OneDimension]
    """Shape `(n_regions,)`. Each region's own reference boundary pressure."""

    productivity_index: NumberArray[OneDimension]
    """Shape `(n_regions,)`. Each region's own uniform productivity index."""

    phases: IntArray[OneDimension]
    """Shape `(n_regions,)`, int8. Each region's phase tag (`PHASE_TAGS`)."""


class CompiledAquifers(typing.NamedTuple):
    """
    Every analytic aquifer region (`CarterTracyAquifer`/`FetkovichAquifer`),
    flattened row-per-face for geometry and row-per-aquifer for parameters.

    Static parameters only. The evolving recursive state lives in `AquiferWorkspace`.

    Every field below is present for every row regardless of `kinds[row]`;
    a row's fields for the other kind are `NaN`/zero-filled and unused.
    """

    kinds: IntArray[OneDimension]
    """Shape `(n_aquifers,)`. An `AquiferKind` (`AQUIFER_KIND_*`) per row."""

    region_offsets: IntArray[OneDimension]
    """Shape `(n_aquifers + 1,)`."""

    owner_cells: IntArray[OneDimension]
    """Shape `(n_faces,)`. Each face's owner cell, precomputed once so no grid lookup on the hot path."""

    face_positions: IntArray[OneDimension]
    """Shape `(n_faces,)`. Positions into `Grid.boundary_face_indices`, same order as `owner_cells`."""

    face_weights: NumberArray[OneDimension]
    """
    Shape `(n_faces,)`, same order as `face_positions`. The share of its aquifer's influx
    that each face takes. The shares of one aquifer's faces add up to `1.0`.
    """

    initial_pressures: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Both kinds' own `initial_pressure`."""

    face_heads: NumberArray[OneDimension]
    """
    Shape `(n_faces,)`, same order as `face_positions`. How much higher the aquifer's pressure is
    at each face's depth than at the weighted mean depth of the aquifer's faces, which is where
    `initial_pressures` holds. The weighted mean of one aquifer's heads is zero.
    """

    # Carter-Tracy fields

    influence_table_offsets: IntArray[OneDimension]
    """
    Shape `(n_aquifers + 1,)`. Row `r`'s `AQUTAB` influence table is
    `influence_table_times[offsets[r]:offsets[r + 1]]`. A row with no table, which uses
    the built-in influence function, has an empty slice.
    """

    influence_table_times: NumberArray[OneDimension]
    """Every influence table's `tD` column, one table after another."""

    influence_table_pressures: NumberArray[OneDimension]
    """Every influence table's `pD` column, in the same order as `influence_table_times`."""

    aquifer_constants: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Carter-Tracy only."""

    dimensionless_time_scales: NumberArray[OneDimension]
    """
    Shape `(n_aquifers,)`. Carter-Tracy only. `tD = dimensionless_time_scales[row] * time`,
    already resolved from whichever of `hydraulic_diffusivity/inner_radius^2` (physical mode) 
    or `dimensionless_time_scale` (calibrated mode, `1.0` if that was left unset) applies.
    """

    bounded: BooleanArray[OneDimension]
    """Shape `(n_aquifers,)`. Carter-Tracy only."""

    dimensionless_radius_ratios: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Carter-Tracy only."""

    bessel_roots: NumberArray[TwoDimensions]
    """Shape `(n_aquifers, AQUIFER_BESSEL_SERIES_TERMS)`. Carter-Tracy, `bounded=True` rows only."""

    pd_coefficients: NumberArray[TwoDimensions]
    """Shape `(n_aquifers, AQUIFER_BESSEL_SERIES_TERMS)`. Carter-Tracy, `bounded=True` rows only."""

    pd_prime_coefficients: NumberArray[TwoDimensions]
    """Shape `(n_aquifers, AQUIFER_BESSEL_SERIES_TERMS)`. Carter-Tracy, `bounded=True` rows only."""

    linear_coefficients: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Carter-Tracy, `bounded=True` rows only."""

    constant_coefficients: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Carter-Tracy, `bounded=True` rows only."""

    # Fetkovich fields

    productivity_indices: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Fetkovich only."""

    encroachable_waters: NumberArray[OneDimension]
    """Shape `(n_aquifers,)`. Fetkovich only."""

    def region_rows(self, *, row: Integer) -> range:
        """
        Returns one aquifer's own face-row range, without the caller needing to
        know about `region_offsets`.

        :param row: The aquifer's row.
        :returns: `range(start, end)` over this aquifer's face rows.
        """
        return range(self.region_offsets[row], self.region_offsets[row + 1])


class AquiferSource(typing.NamedTuple):
    """What an analytic aquifer was compiled from, which the result files state."""

    condition: "CarterTracyAquifer | FetkovichAquifer"
    """The aquifer as the model gave it, in the reservoir's unit system."""

    directions: dict[int, int]
    """The side of its owner cell each face position is on: 1 to 6 for `I-`, `I+`, `J-`, `J+`,
    `K-` and `K+`."""

    areas: dict[int, Number]
    """The area of each face position, in the reservoir's length unit squared."""

    water_density: Number
    """The water density the aquifer's gradient stands for, 0 if it has none."""


class CompiledBoundaryConditions(typing.NamedTuple):
    """
    Every boundary condition in a model, compiled to flat arrays.

    `static_pressure_values`/`static_flux_values`/`static_is_dirichlet` are filled
    once, here, from every `ConstantFluxBoundary`/`ConstantPressureBoundary` region.

    This is genuinely static, since neither depends on anything that changes during a run.
    Every other face position is zero/`False` here and gets filled in by
    `compute_boundary_cache` every call, from `productivity_indices` or `aquifers`.
    """

    n_faces: Integer
    """
    Number of faces a condition can attach to: the grid's boundary faces, `n_boundary_faces`, and
    then the interior faces an aquifer or a flux is attached to, in the order of `interior_faces`.
    A face's position is its index among them.
    """

    interior_faces: IntArray[OneDimension]
    """
    Shape `(n_interior,)`. Global indices of the interior faces that are attached to. The face at
    position `len(Grid.boundary_face_indices) + i` is `interior_faces[i]`.
    """

    interior_owners: IntArray[OneDimension]
    """
    Shape `(n_interior,)`. The cell each of `interior_faces` is attached on, which receives what
    the condition delivers there.
    """

    static_pressure_values: NumberArray[OneDimension]
    """Shape `(n_faces,)`. Every `ConstantPressureBoundary` face's value; `0.0` elsewhere."""

    static_flux_values: NumberArray[OneDimension]
    """Shape `(n_faces,)`. Every `ConstantFluxBoundary` face's value; `0.0` elsewhere."""

    static_is_dirichlet: BooleanArray[OneDimension]
    """Shape `(n_faces,)`. `True` only at a `ConstantPressureBoundary` face."""

    static_flux_phases: IntArray[OneDimension]
    """
    Shape `(n_faces,)`, int8. Phase tag (`PHASE_TAGS`) of a `ConstantFluxBoundary` face's
    flux; `-1` elsewhere. A productivity index face's tag is in `productivity_indices.phases`
    and an aquifer's phase is `AQUIFER_PHASE`.
    """

    static_flux_surface: BooleanArray[OneDimension]
    """
    Shape `(n_faces,)`. `True` where a `ConstantFluxBoundary` face's flux is a surface
    volume (`ConstantFluxBoundary.surface`), `False` for a reservoir volume and elsewhere.
    """

    static_inflow_phases: IntArray[OneDimension]
    """
    Shape `(n_faces,)`, int8. Phase tag of the fluid entering through a
    `ConstantPressureBoundary` face; `-1` elsewhere.
    """

    productivity_indices: CompiledProductivityIndices
    """Every `ProductivityIndexBoundary` region, empty if there are none."""

    productivity_index_names: tuple[str, ...]
    """Each `productivity_indices` region's own name, same row order. Reporting only."""

    aquifers: CompiledAquifers
    """Every analytic aquifer region, empty if there are none."""

    aquifer_names: tuple[str, ...]
    """Each `aquifers` region's own name, same row order. Reporting and `decompile_aquifer` only."""

    aquifer_owner_depths: NumberArray[OneDimension]
    """
    Shape `(n_aquifer_faces,)`, same order as `aquifers.face_positions`. The depth of each
    face's owner cell, in the reservoir's unit system, so that `restrict_to_faces` can move
    an aquifer's pressure to the faces it keeps.
    """

    aquifer_water_gradients: NumberArray[OneDimension]
    """
    Shape `(n_aquifers,)`. Each aquifer's pressure gradient from its datum to its connections,
    `0.0` for an aquifer without a datum.
    """

    static_flux_regions: IntArray[OneDimension]
    """
    Shape `(n_faces,)`. The row of `flux_region_totals` a `ConstantFluxBoundary` face
    belongs to, `-1` elsewhere.
    """

    flux_region_totals: NumberArray[OneDimension]
    """
    Shape `(n_flux_regions,)`. The total flux of a flux region that has a `TOTAL` basis, which
    its faces share, and `NaN` for a region that has another basis.
    """

    aquifer_sources: typing.Mapping[str, AquiferSource] = types.MappingProxyType({})
    """What each analytic aquifer was compiled from, by its name. Reporting only."""


def compute_constant_flux_values(
    *,
    condition: ConstantFluxBoundary,
    region_name: str,
    face_weights: NumberArray[OneDimension] | None,
    face_areas: NumberArray[OneDimension],
) -> NumberArray[OneDimension]:
    """
    Returns the flux through each face of a `ConstantFluxBoundary` region, according to its `basis`.

    :param condition: The condition, already in the reservoir's unit system.
    :param region_name: The region's name, for error messages.
    :param face_weights: The region's `face_weights`, or `None`.
    :param face_areas: Shape `(n_faces,)`. The area of each of the region's faces.
    :returns: Shape `(n_faces,)` flux of each face. The faces add up to `condition.flux` for a
        `TOTAL` basis.
    :raises ValidationError: If a `TOTAL` basis has weights, or areas, that add up to zero.
    """
    if condition.basis is FluxBasis.PER_FACE:
        weights = 1.0 if face_weights is None else face_weights
        return typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(condition.flux * weights * np.ones(face_areas.shape[0])),
        )
    if condition.basis is FluxBasis.PER_AREA:
        weights = 1.0 if face_weights is None else face_weights
        return typing.cast(
            "NumberArray[OneDimension]", np.asarray(condition.flux * face_areas * weights)
        )

    shares = face_areas if face_weights is None else face_weights
    total_share = float(np.sum(shares))
    if not total_share > 0.0:
        raise ValidationError(
            f"Boundary region {region_name!r}: a total flux needs faces whose weights or areas "
            "add up to more than zero to share it between."
        )
    return typing.cast(
        "NumberArray[OneDimension]", np.asarray(condition.flux * shares / total_share)
    )


def build_aquifer_source(
    *,
    reservoir: Reservoir,
    condition: "CarterTracyAquifer | FetkovichAquifer",
    face_positions: IntArray[OneDimension],
    owner_cells: IntArray[OneDimension],
    face_indices: IntArray[OneDimension],
) -> AquiferSource:
    """
    Gathers what the result files state of one aquifer.

    :param reservoir: Supplies `.grid`.
    :param condition: The aquifer.
    :param face_positions: The positions of the faces it keeps.
    :param owner_cells: The cell of each of those faces.
    :param face_indices: The grid face of every position.
    :returns: The aquifer's source.
    """
    grid = reservoir.grid
    faces = face_indices[face_positions]
    normals = np.asarray(grid.face_unit_normals, dtype=np.float64)[faces]
    # A normal points away from the first cell of its face
    normals = np.where(
        (np.asarray(grid.face_cell_indices)[faces, 0] == owner_cells)[:, None], normals, -normals
    )
    axes = np.abs(normals).argmax(axis=1)
    sides = 2 * axes + 1 + (normals[np.arange(axes.shape[0]), axes] > 0.0)
    positions = face_positions.tolist()
    density = (
        float(condition.water_gradient) / get_hydrostatic_gradient_factor(condition.unit_system)
        if condition.datum_depth is not None
        else 0.0
    )
    return AquiferSource(
        condition=condition,
        directions=dict(zip(positions, sides.tolist(), strict=True)),
        areas=dict(zip(positions, np.asarray(grid.face_areas)[faces].tolist(), strict=True)),
        water_density=density,
    )


def resolve_owner_cells(
    reservoir: Reservoir,
    face_positions: IntArray[OneDimension],
    interior_owners: IntArray[OneDimension],
) -> IntArray[OneDimension]:
    """
    Resolves face positions to their owner cells, once, at compile time.

    :param reservoir: Supplies `.grid`.
    :param face_positions: Positions of boundary faces, then of the interior faces after them.
    :param interior_owners: The cell of each interior face, in the order of the positions after
        the last boundary face.
    :returns: Matching owner cell indices, same order and shape.
    """
    grid = reservoir.grid
    boundary_indices = grid.boundary_face_indices
    is_boundary = face_positions < len(boundary_indices)
    owners = np.empty(face_positions.shape[0], dtype=np.int64)
    owners[is_boundary] = grid.face_cell_indices[boundary_indices[face_positions[is_boundary]], 0]
    owners[~is_boundary] = interior_owners[face_positions[~is_boundary] - len(boundary_indices)]
    return typing.cast("IntArray[OneDimension]", owners)


def compile_boundary_conditions(
    boundary_conditions: BoundaryConditions,
    reservoir: Reservoir,
) -> CompiledBoundaryConditions:
    """
    Compiles a rich `BoundaryConditions` into flat, array-based
    `CompiledBoundaryConditions`.

    Processes `boundary_conditions.regions` in list order, matching the
    "later region wins" convention `BoundaryConditions` itself documents.
    A region assigns its own faces regardless of kind, so a
    `ConstantPressureBoundary` region appearing after an aquifer region
    on the same faces correctly overrides it, and vice versa.

    :param boundary_conditions: The rich boundary condition set to compile. Converted to
        the reservoir's unit system first when the two differ.
    :param reservoir: Supplies `.grid`, for resolving owner cells once.
    :returns: `CompiledBoundaryConditions`.
    """
    if boundary_conditions.unit_system != reservoir.unit_system:
        boundary_conditions = boundary_conditions.convert(reservoir.unit_system)

    n_boundary_faces = len(reservoir.grid.boundary_face_indices)
    # An interior face is attached on one of its cells, so a face and a cell make one slot. The
    # slots come after the boundary faces, in the order the regions first name them.
    attached_faces: list[IntArray[OneDimension]] = []
    attached_owners: list[IntArray[OneDimension]] = []
    for region in boundary_conditions.regions:
        if region.interior_faces is None or region.interior_owners is None:
            continue
        if not isinstance(
            region.condition, (CarterTracyAquifer, FetkovichAquifer, ConstantFluxBoundary)
        ):
            raise ValidationError(
                f"Boundary region {region.name!r} is attached to interior faces, which only an "
                "aquifer or a constant flux can be."
            )
        attached_faces.append(np.asarray(region.interior_faces, dtype=np.int64))  # type: ignore[arg-type]
        attached_owners.append(np.asarray(region.interior_owners, dtype=np.int64))  # type: ignore[arg-type]

    # One slot per pair of face and owner, numbered in the order the regions first name the pairs
    all_faces = np.concatenate(attached_faces) if attached_faces else np.empty(0, dtype=np.int64)
    all_owners = (
        np.concatenate(attached_owners) if attached_owners else np.empty(0, dtype=np.int64)
    )
    owner_span = int(all_owners.max()) + 1 if len(all_owners) else 1
    pair_keys, first_naming, pair_inverse = np.unique(
        all_faces * owner_span + all_owners, return_index=True, return_inverse=True
    )
    naming_order = np.argsort(first_naming, kind="stable")
    slot_of_pair = np.empty(len(pair_keys), dtype=np.int64)
    slot_of_pair[naming_order] = n_boundary_faces + np.arange(len(pair_keys))
    slots_named = slot_of_pair[pair_inverse]
    interior_faces = all_faces[first_naming[naming_order]]
    interior_owners = all_owners[first_naming[naming_order]]
    face_indices = np.concatenate([reservoir.grid.boundary_face_indices, interior_faces])
    n_faces = n_boundary_faces + len(pair_keys)
    static_pressure_values = np.zeros(n_faces, dtype=COMPUTE_DTYPE)
    static_flux_values = np.zeros(n_faces, dtype=COMPUTE_DTYPE)
    static_is_dirichlet = np.zeros(n_faces, dtype=np.bool_)
    static_flux_phases = np.full(n_faces, NO_PHASE_TAG, dtype=np.int8)
    static_flux_surface = np.zeros(n_faces, dtype=np.bool_)
    static_inflow_phases = np.full(n_faces, NO_PHASE_TAG, dtype=np.int8)

    pi_regions: list[tuple[str, IntArray[OneDimension], Number, Number, FluidPhase]] = []
    aquifer_regions: list[
        tuple[
            str,
            IntArray[OneDimension],
            NumberArray[OneDimension] | None,
            CarterTracyAquifer | FetkovichAquifer,
        ]
    ] = []
    face_pi_row = np.full(n_faces, -1, dtype=np.int64)
    face_aquifer_row = np.full(n_faces, -1, dtype=np.int64)
    static_flux_regions = np.full(n_faces, -1, dtype=np.int64)
    flux_region_totals: list[Number] = []
    length_factor = get_conversion_factors(reservoir.grid.unit_system, reservoir.unit_system)[
        "length"
    ]

    named_before = 0
    for region in boundary_conditions.regions:
        face_positions = typing.cast(
            "IntArray[OneDimension]", np.asarray(region.face_positions, dtype=np.int64)
        )
        if region.interior_faces is not None and region.interior_owners is not None:
            named = len(region.interior_faces)
            face_positions = np.concatenate([
                face_positions,
                slots_named[named_before : named_before + named],
            ]).astype(np.int64)
            named_before += named
        if face_positions.shape[0] == 0:
            continue

        condition = region.condition
        # Clear any earlier assignment at these exact faces first, so a
        # later region of any kind correctly overrides an earlier one of
        # any (possibly different) kind.
        static_pressure_values[face_positions] = 0.0
        static_flux_values[face_positions] = 0.0
        static_is_dirichlet[face_positions] = False
        static_flux_phases[face_positions] = NO_PHASE_TAG
        static_flux_surface[face_positions] = False
        static_inflow_phases[face_positions] = NO_PHASE_TAG
        face_pi_row[face_positions] = -1
        face_aquifer_row[face_positions] = -1
        static_flux_regions[face_positions] = -1

        if isinstance(condition, ConstantPressureBoundary):
            static_pressure_values[face_positions] = condition.pressure
            static_is_dirichlet[face_positions] = True
            static_inflow_phases[face_positions] = PHASE_TAGS[condition.inflow_phase]
        elif isinstance(condition, ConstantFluxBoundary):
            static_flux_phases[face_positions] = PHASE_TAGS[condition.phase]
            static_flux_surface[face_positions] = condition.surface
            static_flux_regions[face_positions] = len(flux_region_totals)
            flux_region_totals.append(
                condition.flux if condition.basis is FluxBasis.TOTAL else math.nan
            )
            static_flux_values[face_positions] = compute_constant_flux_values(
                condition=condition,
                region_name=region.name,
                face_weights=region.face_weights,
                face_areas=typing.cast(
                    "NumberArray[OneDimension]",
                    reservoir.grid.face_areas[face_indices[face_positions]],
                ),
            )
        elif isinstance(condition, (CarterTracyAquifer, FetkovichAquifer)):
            row = len(aquifer_regions)
            aquifer_regions.append((region.name, face_positions, region.face_weights, condition))  # type: ignore[arg-type]
            face_aquifer_row[face_positions] = row
        elif isinstance(condition, ProductivityIndexBoundary):
            pi_condition = condition
            row = len(pi_regions)
            pi_regions.append((
                region.name,
                face_positions,  # type: ignore[arg-type]
                pi_condition.pressure_boundary,
                pi_condition.productivity_index,
                pi_condition.phase,
            ))
            face_pi_row[face_positions] = row
        else:
            raise ValidationError(
                f"Boundary region {region.name!r} has an unsupported condition type "
                f"{type(condition).__name__!r}."
            )

    # Productivity index table
    pi_owner_cells: list[Integer] = []
    pi_face_positions: list[Integer] = []
    pi_row_of_face: list[Integer] = []
    pi_pressure_boundary: list[Number] = []
    pi_productivity_index: list[Number] = []
    pi_phases: list[int] = []
    pi_names: list[str] = []
    for original_row, (
        name,
        face_positions,
        pressure_boundary,
        productivity_index,
        phase,
    ) in enumerate(pi_regions):
        # A region overridden by a later region on some of its faces keeps only the
        # faces it still owns.
        kept_positions = typing.cast(
            "IntArray[OneDimension]", face_positions[face_pi_row[face_positions] == original_row]
        )
        if kept_positions.shape[0] == 0:
            continue

        owner_cells = resolve_owner_cells(reservoir, kept_positions, interior_owners)  # type: ignore[arg-type]
        new_row = len(pi_names)
        pi_owner_cells.extend(owner_cells.tolist())
        pi_face_positions.extend(kept_positions.tolist())
        pi_row_of_face.extend([new_row] * kept_positions.shape[0])
        pi_pressure_boundary.append(pressure_boundary)
        pi_productivity_index.append(productivity_index)
        pi_phases.append(PHASE_TAGS[phase])
        pi_names.append(name)

    productivity_indices = CompiledProductivityIndices(
        owner_cells=typing.cast(
            "IntArray[OneDimension]", np.asarray(pi_owner_cells, dtype=np.int64)
        ),
        face_positions=typing.cast(
            "IntArray[OneDimension]", np.asarray(pi_face_positions, dtype=np.int64)
        ),
        row_of_face=typing.cast(
            "IntArray[OneDimension]", np.asarray(pi_row_of_face, dtype=np.int64)
        ),
        pressure_boundary=typing.cast(
            "NumberArray[OneDimension]", np.asarray(pi_pressure_boundary, dtype=COMPUTE_DTYPE)
        ),
        productivity_index=typing.cast(
            "NumberArray[OneDimension]", np.asarray(pi_productivity_index, dtype=COMPUTE_DTYPE)
        ),
        phases=typing.cast("IntArray[OneDimension]", np.asarray(pi_phases, dtype=np.int8)),
    )

    # Aquifer table
    n_terms = c.AQUIFER_BESSEL_SERIES_TERMS
    aquifer_region_offsets = [0]
    aquifer_owner_cells: list[Integer] = []
    aquifer_face_positions: list[Integer] = []
    aquifer_face_weights: list[Number] = []
    aquifer_face_heads: list[Number] = []
    aquifer_influence_table_offsets: list[Integer] = [0]
    aquifer_influence_table_times: list[Number] = []
    aquifer_influence_table_pressures: list[Number] = []
    aquifer_names: list[str] = []
    aquifer_kinds: list[Integer] = []
    aquifer_initial_pressures: list[Number] = []
    aquifer_aquifer_constants: list[Number] = []
    aquifer_dimensionless_time_scales: list[Number] = []
    aquifer_bounded: list[Boolean] = []
    aquifer_dimensionless_radius_ratios: list[Number] = []
    aquifer_bessel_roots: list[NumberArray[OneDimension]] = []
    aquifer_pd_coefficients: list[NumberArray[OneDimension]] = []
    aquifer_pd_prime_coefficients: list[NumberArray[OneDimension]] = []
    aquifer_linear_coefficients: list[Number] = []
    aquifer_constant_coefficients: list[Number] = []
    aquifer_productivity_indices: list[Number] = []
    aquifer_encroachable_waters: list[Number] = []
    aquifer_owner_depths: list[Number] = []
    aquifer_water_gradients: list[Number] = []
    aquifer_sources: dict[str, AquiferSource] = {}

    for original_row, (name, face_positions, region_weights, condition) in enumerate(
        aquifer_regions
    ):
        kept_mask = face_aquifer_row[face_positions] == original_row
        kept_positions = typing.cast("IntArray[OneDimension]", face_positions[kept_mask])
        if kept_positions.shape[0] == 0:
            continue

        if region_weights is not None:
            kept_weights = np.asarray(region_weights, dtype=np.float64)[kept_mask]
        else:
            kept_weights = reservoir.grid.face_areas[face_indices[kept_positions]].astype(
                np.float64
            )

        total_weight = kept_weights.sum()
        if not total_weight > 0.0:
            raise ValidationError(
                f"Aquifer region {name!r}: the faces' influx weights add up to zero, so "
                "there is nothing to share the aquifer's influx across."
            )

        owner_cells = resolve_owner_cells(reservoir, kept_positions, interior_owners)  # type: ignore[arg-type]
        normalized_weights = kept_weights / total_weight
        owner_depths = (
            np.asarray(reservoir.grid.cell_center_depths, dtype=np.float64)[owner_cells]
            * length_factor
        )
        # The aquifer's pressure is given at its datum depth, and its connections are at theirs
        # (the influx weights the depths of the cells the aquifer is attached to).
        pressure_at_connections = condition.initial_pressure
        if condition.datum_depth is not None:
            pressure_at_connections += condition.water_gradient * (
                np.dot(normalized_weights, owner_depths) - condition.datum_depth
            )

        aquifer_owner_cells.extend(owner_cells.tolist())
        aquifer_face_positions.extend(kept_positions.tolist())
        aquifer_face_weights.extend(normalized_weights.tolist())
        static_flux_surface[face_positions] = condition.surface
        aquifer_owner_depths.extend(owner_depths.tolist())
        gradient = condition.water_gradient if condition.datum_depth is not None else 0.0
        aquifer_face_heads.extend(
            (gradient * (owner_depths - np.dot(normalized_weights, owner_depths))).tolist()
        )
        aquifer_water_gradients.append(
            condition.water_gradient if condition.datum_depth is not None else 0.0
        )
        aquifer_region_offsets.append(len(aquifer_owner_cells))
        aquifer_names.append(name)
        aquifer_initial_pressures.append(pressure_at_connections)
        aquifer_sources[name] = build_aquifer_source(
            reservoir=reservoir,
            condition=condition,  # type: ignore[arg-type]
            face_positions=kept_positions,
            owner_cells=owner_cells,
            face_indices=face_indices,  # type: ignore[arg-type]
        )

        if isinstance(condition, CarterTracyAquifer):
            aquifer_kinds.append(AquiferKind.CARTER_TRACY)
            if condition.influence_table is not None:
                aquifer_influence_table_times.extend(condition.influence_table.times.tolist())
                aquifer_influence_table_pressures.extend(
                    condition.influence_table.pressures.tolist()
                )

            aquifer_aquifer_constants.append(condition.resolved_aquifer_constant)
            if condition.hydraulic_diffusivity is not None:
                assert condition.inner_radius is not None
                dt_scale = condition.hydraulic_diffusivity / (condition.inner_radius**2)
            elif condition.dimensionless_time_scale is not None:
                dt_scale = condition.dimensionless_time_scale
            else:
                dt_scale = 1.0

            aquifer_dimensionless_time_scales.append(dt_scale)
            aquifer_bounded.append(condition.bounded_aquifer)
            aquifer_dimensionless_radius_ratios.append(
                condition.resolved_dimensionless_radius_ratio
            )
            if condition.bounded_aquifer:
                aquifer_bessel_roots.append(condition.bessel_roots)
                aquifer_pd_coefficients.append(condition.pd_coefficients)
                aquifer_pd_prime_coefficients.append(condition.pd_prime_coefficients)
            else:
                aquifer_bessel_roots.append(np.zeros(n_terms, dtype=COMPUTE_DTYPE))  # type: ignore[arg-type]
                aquifer_pd_coefficients.append(np.zeros(n_terms, dtype=COMPUTE_DTYPE))  # type: ignore[arg-type]
                aquifer_pd_prime_coefficients.append(np.zeros(n_terms, dtype=COMPUTE_DTYPE))  # type: ignore[arg-type]

            aquifer_linear_coefficients.append(condition.linear_coefficient)
            aquifer_constant_coefficients.append(condition.constant_coefficient)
            aquifer_productivity_indices.append(np.nan)
            aquifer_encroachable_waters.append(np.nan)
        else:
            assert isinstance(condition, FetkovichAquifer)
            aquifer_kinds.append(AquiferKind.FETKOVICH)
            aquifer_aquifer_constants.append(np.nan)
            aquifer_dimensionless_time_scales.append(np.nan)
            aquifer_bounded.append(False)
            aquifer_dimensionless_radius_ratios.append(np.nan)
            aquifer_bessel_roots.append(np.zeros(n_terms, dtype=COMPUTE_DTYPE))  # type: ignore[arg-type]
            aquifer_pd_coefficients.append(np.zeros(n_terms, dtype=COMPUTE_DTYPE))  # type: ignore[arg-type]
            aquifer_pd_prime_coefficients.append(np.zeros(n_terms, dtype=COMPUTE_DTYPE))  # type: ignore[arg-type]
            aquifer_linear_coefficients.append(0.0)
            aquifer_constant_coefficients.append(0.0)
            aquifer_productivity_indices.append(condition.productivity_index)
            # The water the aquifer can give up per unit of pressure is a property of the
            # aquifer, not of where its pressure is measured.
            aquifer_encroachable_waters.append(
                condition.encroachable_water * pressure_at_connections / condition.initial_pressure
            )

        aquifer_influence_table_offsets.append(len(aquifer_influence_table_times))

    aquifers = CompiledAquifers(
        kinds=np.asarray(aquifer_kinds, dtype=np.int32),  # type: ignore[arg-type]
        region_offsets=np.asarray(aquifer_region_offsets, dtype=np.int64),  # type: ignore[arg-type]
        owner_cells=np.asarray(aquifer_owner_cells, dtype=np.int64),  # type: ignore[arg-type]
        face_positions=np.asarray(aquifer_face_positions, dtype=np.int64),  # type: ignore[arg-type]
        face_weights=np.asarray(aquifer_face_weights, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        face_heads=np.asarray(aquifer_face_heads, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        initial_pressures=np.asarray(aquifer_initial_pressures, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        influence_table_offsets=np.asarray(aquifer_influence_table_offsets, dtype=np.int64),  # type: ignore[arg-type]
        influence_table_times=np.asarray(aquifer_influence_table_times, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        influence_table_pressures=np.asarray(  # type: ignore[arg-type]
            aquifer_influence_table_pressures, dtype=COMPUTE_DTYPE
        ),
        aquifer_constants=np.asarray(aquifer_aquifer_constants, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        dimensionless_time_scales=np.asarray(  # type: ignore[arg-type]
            aquifer_dimensionless_time_scales, dtype=COMPUTE_DTYPE
        ),
        bounded=np.asarray(aquifer_bounded, dtype=np.bool_),  # type: ignore[arg-type]
        dimensionless_radius_ratios=np.asarray(  # type: ignore[arg-type]
            aquifer_dimensionless_radius_ratios, dtype=COMPUTE_DTYPE
        ),
        bessel_roots=(  # type: ignore[arg-type]
            np.stack(aquifer_bessel_roots).astype(COMPUTE_DTYPE)
            if aquifer_bessel_roots
            else np.zeros((0, n_terms), dtype=COMPUTE_DTYPE)
        ),
        pd_coefficients=(  # type: ignore[arg-type]
            np.stack(aquifer_pd_coefficients).astype(COMPUTE_DTYPE)
            if aquifer_pd_coefficients
            else np.zeros((0, n_terms), dtype=COMPUTE_DTYPE)
        ),
        pd_prime_coefficients=(  # type: ignore[arg-type]
            np.stack(aquifer_pd_prime_coefficients).astype(COMPUTE_DTYPE)
            if aquifer_pd_prime_coefficients
            else np.zeros((0, n_terms), dtype=COMPUTE_DTYPE)
        ),
        linear_coefficients=np.asarray(aquifer_linear_coefficients, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        constant_coefficients=np.asarray(aquifer_constant_coefficients, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        productivity_indices=np.asarray(aquifer_productivity_indices, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        encroachable_waters=np.asarray(aquifer_encroachable_waters, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
    )
    compiled = CompiledBoundaryConditions(
        n_faces=n_faces,
        interior_faces=interior_faces,  # type: ignore[arg-type]
        interior_owners=interior_owners,  # type: ignore[arg-type]
        static_pressure_values=typing.cast("NumberArray[OneDimension]", static_pressure_values),
        static_flux_values=typing.cast("NumberArray[OneDimension]", static_flux_values),
        static_is_dirichlet=static_is_dirichlet,
        static_flux_phases=typing.cast("IntArray[OneDimension]", static_flux_phases),
        static_flux_surface=static_flux_surface,
        static_inflow_phases=typing.cast("IntArray[OneDimension]", static_inflow_phases),
        productivity_indices=productivity_indices,
        productivity_index_names=tuple(pi_names),
        aquifers=aquifers,
        aquifer_names=tuple(aquifer_names),
        aquifer_sources=aquifer_sources,
        aquifer_owner_depths=np.asarray(aquifer_owner_depths, dtype=np.float64),  # type: ignore[arg-type]
        aquifer_water_gradients=np.asarray(aquifer_water_gradients, dtype=np.float64),  # type: ignore[arg-type]
        static_flux_regions=typing.cast("IntArray[OneDimension]", static_flux_regions),
        flux_region_totals=np.asarray(flux_region_totals, dtype=np.float64),  # type: ignore[arg-type]
    )
    # A later region may have taken faces of a `TOTAL` flux region: the faces it keeps share its total
    return compiled._replace(
        static_flux_values=share_total_fluxes(
            compiled, usable=np.ones(n_faces, dtype=np.bool_)
        ).astype(COMPUTE_DTYPE)
    )


def get_unconstrained_face_mask(
    compiled: CompiledBoundaryConditions,
) -> BooleanArray[OneDimension]:
    """
    Marks the boundary faces whose flow does not depend on the face's half-transmissibility: the
    faces of aquifers, productivity indices and flux conditions. They act even where the
    half-transmissibility is zero.

    :param compiled: The compiled boundary conditions.
    :returns: Shape `(n_faces,)`, `True` where the face has a condition that gives its
        flow without the half-transmissibility.
    """
    mask = (compiled.static_flux_values != 0.0) & ~compiled.static_is_dirichlet
    mask[compiled.productivity_indices.face_positions] = True
    mask[compiled.aquifers.face_positions] = True
    return typing.cast("BooleanArray[OneDimension]", mask)


def share_total_fluxes(
    compiled: CompiledBoundaryConditions, *, usable: BooleanArray[OneDimension]
) -> NumberArray[OneDimension]:
    """
    Shares each `TOTAL` flux region's total over the faces it still holds and that are usable.

    :param compiled: The compiled boundary conditions.
    :param usable: Shape `(n_faces,)`. `True` for each boundary face that may act.
    :returns: Shape `(n_faces,)` the flux of every face. A face that is not usable
        carries none of a `TOTAL` region's flux.
    """
    flux_values = compiled.static_flux_values.copy()
    for region in range(compiled.flux_region_totals.shape[0]):
        total = compiled.flux_region_totals[region]
        if math.isnan(total):
            continue
        members = compiled.static_flux_regions == region
        surviving = members & usable
        shared = flux_values[surviving].sum()
        if shared != 0.0:
            flux_values[surviving] *= total / shared
        flux_values[members & ~usable] = 0.0
    return flux_values


def restrict_to_faces(
    compiled: CompiledBoundaryConditions, *, usable: BooleanArray[OneDimension]
) -> CompiledBoundaryConditions:
    """
    Gives the share of an influx that belongs to faces with no solver row to the faces that
    have one. An aquifer's weights again add up to one over the faces it keeps, its pressure
    at the connections is moved to the depth of those faces, and a flux with a `TOTAL` basis
    is again the total over the faces it keeps.

    An aquifer left with no face at all can deliver nothing, and is given a zero aquifer
    constant or productivity index, with a warning.

    :param compiled: The compiled boundary conditions.
    :param usable: Shape `(n_faces,)`. `True` for each boundary face that has a row.
    :returns: The compiled boundary conditions of the faces that remain.
    """
    aquifers = compiled.aquifers
    n_aquifers = aquifers.kinds.shape[0]
    offsets = [0]
    kept_slices: list[IntArray[OneDimension]] = []
    new_weights: list[NumberArray[OneDimension]] = []
    pressures = aquifers.initial_pressures.copy()
    heads = aquifers.face_heads.copy()
    encroachable = aquifers.encroachable_waters.copy()
    constants = aquifers.aquifer_constants.copy()
    indices = aquifers.productivity_indices.copy()
    unattached = 0
    for row in range(n_aquifers):
        start, stop = aquifers.region_offsets[row], aquifers.region_offsets[row + 1]
        positions = aquifers.face_positions[start:stop]
        keep = np.flatnonzero(usable[positions]) + start
        if keep.shape[0] == positions.shape[0]:
            kept_slices.append(np.arange(start, stop))
            new_weights.append(aquifers.face_weights[start:stop])  # type: ignore[arg-type]
            offsets.append(offsets[-1] + positions.shape[0])
            continue

        kept_slices.append(keep)
        offsets.append(offsets[-1] + keep.shape[0])
        if keep.shape[0] == 0:
            unattached += 1
            new_weights.append(np.empty(0, dtype=aquifers.face_weights.dtype))  # type: ignore[arg-type]
            constants[row] = 0.0 if aquifers.kinds[row] == CARTER_TRACY_AQUIFER_KIND else np.nan
            indices[row] = 0.0 if aquifers.kinds[row] == FETKOVICH_AQUIFER_KIND else np.nan
            continue

        old_weights = aquifers.face_weights[start:stop]
        kept_weights = aquifers.face_weights[keep]
        kept_weights = kept_weights / kept_weights.sum()
        new_weights.append(kept_weights)
        gradient = compiled.aquifer_water_gradients[row]
        if gradient != 0.0:
            old_depth = np.dot(old_weights, compiled.aquifer_owner_depths[start:stop])
            new_depth = np.dot(kept_weights, compiled.aquifer_owner_depths[keep])
            heads[keep] = gradient * (compiled.aquifer_owner_depths[keep] - new_depth)
            moved = pressures[row] + gradient * (new_depth - old_depth)
            if aquifers.kinds[row] == FETKOVICH_AQUIFER_KIND:
                encroachable[row] *= moved / pressures[row]
            pressures[row] = moved

    keep_all = np.concatenate(kept_slices) if kept_slices else np.empty(0, dtype=np.int64)
    restricted_aquifers = aquifers._replace(
        region_offsets=np.asarray(offsets, dtype=np.int64),  # type: ignore[arg-type]
        owner_cells=aquifers.owner_cells[keep_all],
        face_positions=aquifers.face_positions[keep_all],
        face_weights=(np.concatenate(new_weights) if new_weights else aquifers.face_weights[:0]),  # type: ignore[arg-type]
        initial_pressures=pressures,
        face_heads=heads[keep_all],
        encroachable_waters=encroachable,
        aquifer_constants=constants,
        productivity_indices=indices,
    )

    if unattached:
        warnings.warn(
            f"{unattached} of {n_aquifers} aquifer(s) are attached to no cell that the solver "
            "has a row for, so they can deliver nothing.",
            UserWarning,
            stacklevel=2,
        )

    flux_values = share_total_fluxes(compiled, usable=usable)
    return compiled._replace(
        aquifers=restricted_aquifers,
        aquifer_owner_depths=compiled.aquifer_owner_depths[keep_all],
        static_flux_values=flux_values,
    )


def drop_boundaries(
    compiled: CompiledBoundaryConditions,
    *,
    aquifers: typing.Collection[str] | Boolean = False,
    constant_pressure: Boolean = False,
    constant_flux: Boolean = False,
    productivity_index: Boolean = False,
) -> CompiledBoundaryConditions:
    """
    Takes boundary conditions out of the compiled set. What is left is what the model would have
    compiled to without them, so every array stays consistent with the rows that remain.

    :param compiled: The compiled boundary conditions.
    :param aquifers: Names of the aquifers to take out, or `True` for every one.
    :param constant_pressure: Whether to take out every `ConstantPressureBoundary` face.
    :param constant_flux: Whether to take out every `ConstantFluxBoundary` face.
    :param productivity_index: Whether to take out every `ProductivityIndexBoundary` region.
    :returns: The compiled boundary conditions that remain, or `compiled` if nothing was asked.
    """
    changes: dict[str, typing.Any] = {}
    if aquifers is not False and len(compiled.aquifer_names) > 0:
        names = compiled.aquifer_names
        drop = np.array([aquifers is True or name in aquifers for name in names], dtype=np.bool_)  # type: ignore[operator]
        if drop.any():
            table = compiled.aquifers
            keep_rows = ~drop
            keep_faces = np.repeat(keep_rows, np.diff(table.region_offsets))
            table_lengths = np.diff(table.influence_table_offsets)
            keep_table = np.repeat(keep_rows, table_lengths)
            region_offsets = np.concatenate([
                [0],
                np.cumsum(np.diff(table.region_offsets)[keep_rows]),
            ])
            table_offsets = np.concatenate([[0], np.cumsum(table_lengths[keep_rows])])
            changes.update(
                aquifers=CompiledAquifers(
                    kinds=table.kinds[keep_rows],  # type: ignore[arg-type]
                    region_offsets=region_offsets.astype(table.region_offsets.dtype),  # type: ignore[arg-type]
                    owner_cells=table.owner_cells[keep_faces],  # type: ignore[arg-type]
                    face_positions=table.face_positions[keep_faces],  # type: ignore[arg-type]
                    face_weights=table.face_weights[keep_faces],  # type: ignore[arg-type]
                    face_heads=table.face_heads[keep_faces],  # type: ignore[arg-type]
                    initial_pressures=table.initial_pressures[keep_rows],  # type: ignore[arg-type]
                    influence_table_offsets=table_offsets.astype(
                        table.influence_table_offsets.dtype
                    ),  # type: ignore[arg-type]
                    influence_table_times=table.influence_table_times[keep_table],  # type: ignore[arg-type]
                    influence_table_pressures=table.influence_table_pressures[keep_table],  # type: ignore[arg-type]
                    aquifer_constants=table.aquifer_constants[keep_rows],  # type: ignore[arg-type]
                    dimensionless_time_scales=table.dimensionless_time_scales[keep_rows],  # type: ignore[arg-type]
                    bounded=table.bounded[keep_rows],  # type: ignore[arg-type]
                    dimensionless_radius_ratios=table.dimensionless_radius_ratios[keep_rows],  # type: ignore[arg-type]
                    bessel_roots=table.bessel_roots[keep_rows],  # type: ignore[arg-type]
                    pd_coefficients=table.pd_coefficients[keep_rows],  # type: ignore[arg-type]
                    pd_prime_coefficients=table.pd_prime_coefficients[keep_rows],  # type: ignore[arg-type]
                    linear_coefficients=table.linear_coefficients[keep_rows],  # type: ignore[arg-type]
                    constant_coefficients=table.constant_coefficients[keep_rows],  # type: ignore[arg-type]
                    productivity_indices=table.productivity_indices[keep_rows],  # type: ignore[arg-type]
                    encroachable_waters=table.encroachable_waters[keep_rows],  # type: ignore[arg-type]
                ),
                aquifer_names=tuple(
                    name for name, drop_one in zip(names, drop, strict=True) if not drop_one
                ),
                aquifer_owner_depths=compiled.aquifer_owner_depths[keep_faces],
                aquifer_water_gradients=compiled.aquifer_water_gradients[keep_rows],
            )

    if constant_pressure:
        changes.update(
            static_pressure_values=np.zeros_like(compiled.static_pressure_values),
            static_is_dirichlet=np.zeros_like(compiled.static_is_dirichlet),
            static_inflow_phases=np.full_like(compiled.static_inflow_phases, NO_PHASE_TAG),
        )
    if constant_flux:
        changes.update(
            static_flux_values=np.zeros_like(compiled.static_flux_values),
            static_flux_phases=np.full_like(compiled.static_flux_phases, NO_PHASE_TAG),
            static_flux_surface=np.zeros_like(compiled.static_flux_surface),
            static_flux_regions=np.full_like(compiled.static_flux_regions, -1),
            flux_region_totals=compiled.flux_region_totals[:0],
        )
    if productivity_index:
        empty = np.zeros(0, dtype=bool)
        changes.update(
            productivity_indices=CompiledProductivityIndices(
                *(array[empty] for array in compiled.productivity_indices)  # type: ignore[arg-type]
            ),
            productivity_index_names=(),
        )
    return compiled._replace(**changes) if changes else compiled
