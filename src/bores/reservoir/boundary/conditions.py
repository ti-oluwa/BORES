import logging
import typing
import warnings

import attrs
import numpy as np
from typing_extensions import Self

from bores.errors import ValidationError
from bores.reservoir.boundary.base import BoundaryCondition
from bores.reservoir.boundary.types import ConstantFluxBoundary
from bores.schedule.changes import list_names
from bores.types import (
    IntArray,
    NDimension,
    NumberArray,
    OneDimension,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import resolve_unit_conversion_table
from bores.validation import ValidationReport, validator

logger = logging.getLogger(__name__)

__all__ = ["BoundaryConditions", "BoundaryRegion"]


@attrs.frozen(slots=True, kw_only=True)
class BoundaryRegion:
    """
    Associates a named `BoundaryCondition` with a set of boundary faces.

    A `BoundaryRegion` is the unit of assignment. It defines what faces
    (identified by their positions in `Grid.boundary_face_indices`) are
    governed by what condition.

    **Face positions vs global face indices**

    `face_positions` stores positions (0-based offsets) into
    `Grid.boundary_face_indices`, not global face indices. This means that:

    - The solver can look up the boundary half-transmissibility directly as
      `transmissibilities.boundary[face_positions]` without a secondary
      mapping step.
    - Changing the grid (e.g. refining or coarsening) invalidates the
      positions, so regions must be rebuilt whenever the grid changes.

    **Name**

    The `name` field is purely informational. It is used in log messages
    and error reporting. It does not need to match any other identifier in
    the model and does not need to be unique within a `BoundaryConditions`
    container (though uniqueness is recommended for clarity).
    """

    name: str
    """Human-readable label for this region."""

    face_positions: IntArray[OneDimension]
    """
    Shape `(n_boundary,)` int32 - positions into `Grid.boundary_face_indices`.

    These are not global face indices. Use `grid.boundary_face_indices[face_positions]` 
    to recover global indices.
    """

    condition: BoundaryCondition
    """The boundary condition applied at the faces in this region."""

    interior_faces: IntArray[OneDimension] | None = None
    """
    Shape `(n_interior,)` int64 - global indices of interior faces (faces with a cell on both
    sides) the region is attached to as well, after its boundary faces. Only an aquifer or a
    flux condition can be attached to one: its flow enters the cell in `interior_owners` and
    depends on that cell alone, so the cell across the face takes no part. `None` for a region
    with only boundary faces.
    """

    interior_owners: IntArray[OneDimension] | None = None
    """
    Shape `(n_interior,)` int64 - the cell each of `interior_faces` belongs to, one of the two
    cells of the face. Given if and only if `interior_faces` is.
    """

    face_weights: NumberArray[OneDimension] | None = None
    """
    Shape `(n_faces,)`, same order as `face_positions` followed by `interior_faces`, not negative.

    For a `CarterTracyAquifer` or `FetkovichAquifer` it is how much of the aquifer's
    influx each face takes, in proportion to these values (for example each face's open
    area). `None` shares it in proportion to the faces' own areas.

    For a `ConstantFluxBoundary` what it does depends on the condition's `basis`. With
    `TOTAL` the region's flux is shared between the faces in proportion to these values
    (the faces' own areas when `None`). With `PER_FACE` a face's flux is
    `condition.flux * face_weights[i]`, and with `PER_AREA` it is
    `condition.flux * face_area * face_weights[i]`, where `None` weights every face by 1.
    The weights have no unit, so converting the region's unit system rescales only `flux`.

    Other conditions ignore it.
    """

    def __attrs_post_init__(self) -> None:
        face_positions = np.asarray(self.face_positions, dtype=np.int32)
        if face_positions.ndim != 1:
            raise ValidationError("`face_positions` must be a 1-D array.")
        if face_positions.size > 0 and face_positions.min() < 0:
            raise ValidationError(
                f"Boundary region {self.name!r}: `face_positions` must not be negative. A "
                "position counts from the first boundary face, never from the last."
            )
        if np.unique(face_positions).size != face_positions.size:
            raise ValidationError(
                f"Boundary region {self.name!r} lists a face position more than once."
            )
        object.__setattr__(self, "face_positions", face_positions)

        if (self.interior_faces is None) != (self.interior_owners is None):
            raise ValidationError(
                f"Boundary region {self.name!r}: `interior_faces` and `interior_owners` go "
                "together."
            )
        n_interior = 0
        if self.interior_faces is not None and self.interior_owners is not None:
            interior_faces = np.asarray(self.interior_faces, dtype=np.int64)
            interior_owners = np.asarray(self.interior_owners, dtype=np.int64)
            if interior_faces.ndim != 1 or interior_faces.shape != interior_owners.shape:
                raise ValidationError(
                    f"Boundary region {self.name!r}: `interior_faces` and `interior_owners` must "
                    "be 1-D arrays of one length."
                )
            if interior_faces.size > 0 and (interior_faces.min() < 0 or interior_owners.min() < 0):
                raise ValidationError(
                    f"Boundary region {self.name!r}: `interior_faces` and `interior_owners` must "
                    "not be negative."
                )
            if np.unique(np.stack([interior_faces, interior_owners]), axis=1).shape[1] != (
                interior_faces.size
            ):
                raise ValidationError(
                    f"Boundary region {self.name!r} lists an interior face more than once for "
                    "one cell."
                )
            object.__setattr__(self, "interior_faces", interior_faces)
            object.__setattr__(self, "interior_owners", interior_owners)
            n_interior = interior_faces.size

        if self.face_weights is not None:
            face_weights = np.asarray(self.face_weights, dtype=np.float64)
            if face_weights.shape != (face_positions.size + n_interior,):
                raise ValidationError("`face_weights` must have one value per face.")
            if np.any(face_weights < 0.0) or not np.all(np.isfinite(face_weights)):
                raise ValidationError("`face_weights` must be finite and not negative.")
            object.__setattr__(self, "face_weights", face_weights)

    @property
    def unit_system(self) -> UnitSystem:
        return self.condition.unit_system

    @property
    def n_faces(self) -> int:
        """Returns the number of faces the region holds, boundary and interior."""
        n_interior = 0 if self.interior_faces is None else len(self.interior_faces)
        return len(self.face_positions) + n_interior

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `BoundaryRegion` with the condition rescaled to *target*.

        `face_positions`, the interior faces, `face_weights` and `name` are copied unchanged.

        :param target: Target `UnitSystem`.
        :returns: New `BoundaryRegion` in *target* units.
        """
        return self.__class__(
            name=self.name,
            face_positions=self.face_positions.copy(),
            interior_faces=None if self.interior_faces is None else self.interior_faces.copy(),
            interior_owners=None if self.interior_owners is None else self.interior_owners.copy(),
            condition=self.condition.convert(target, table=table),
            face_weights=self.face_weights.copy() if self.face_weights is not None else None,
        )

    @classmethod
    def no_flow(
        cls,
        name: str,
        face_positions: IntArray[NDimension],
        unit_system: UnitSystem = UnitSystem.FIELD,
    ) -> Self:
        """
        Builds a sealed (no-flow) boundary region.

        Equivalent to `BoundaryRegion(name, face_positions, ConstantFluxBoundary(flux=0.0))`.

        :param name: Region label.
        :param face_positions: Boundary face positions.
        :param unit_system: Unit system label for the condition.
        :returns: `BoundaryRegion` with a no-flow `ConstantFluxBoundary`.
        """
        return cls(
            name=name,
            face_positions=typing.cast(
                "IntArray[OneDimension]", face_positions.astype(np.int32, copy=False)
            ),
            condition=ConstantFluxBoundary(flux=0.0, unit_system=unit_system),
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"n_faces={self.n_faces}, "
            f"condition={self.condition!r}, "
            f"unit_system={self.unit_system!r}"
            f")"
        )


@attrs.frozen(slots=True)
class BoundaryConditions:
    """
    Ordered collection of `BoundaryRegion` objects governing all boundary
    faces of a reservoir model.

    **Default behaviour**

    Any boundary face not covered by any `BoundaryRegion` in `regions`
    defaults to **zero flux** (no-flow, sealed boundary). This means an
    empty `BoundaryConditions()` gives a fully sealed reservoir.

    **Overlap handling**

    If two regions assign different conditions to the same face position,
    the region that appears later in `regions` wins at compile time.

    `compile_boundary_conditions` processes regions in order and
    overwrites earlier assignments. Overlapping regions are not an error
    but produce a warning here, at construction.

    **Unit system**

    All regions must share the same `unit_system` as the model. Use
    `convert(target)` to rescale the whole container before compiling it
    for a model that operates in a different unit system.
    """

    regions: list[BoundaryRegion] = attrs.field(factory=list)
    """
    Ordered list of boundary regions. Compiled in list order; 
    later regions override earlier ones on overlapping faces.
    """

    unit_system: UnitSystem | None = None
    """
    Target unit system for all regions. `None` requires every region in
    `regions` to already share the same unit system and then resolves to that
    shared value post-initialization. When given, every region is converted to it.
    """

    _regions_map: dict[str, BoundaryRegion] = attrs.field(
        factory=dict, init=False, repr=False, eq=False
    )
    """
    Precomputed `{region.name: region}`, built once here rather than a
    linear scan on every `get_region` call. The last region with a given
    name wins, matching `remove_region`'s/`get_region`'s own
    first-match-in-list-order semantics only for a unique name.
    """

    def __attrs_post_init__(self) -> None:
        # Warn once per region that takes over faces an earlier region already assigned.
        if self.regions:
            all_positions = np.concatenate([
                np.asarray(region.face_positions, dtype=np.int64) for region in self.regions
            ])
            unique_positions, counts = np.unique(all_positions, return_counts=True)
            contested = unique_positions[counts > 1]
            if contested.size > 0:
                owner_of_contested: dict[int, str] = {}
                overlaps: list[str] = []
                for region in self.regions:
                    positions = np.asarray(region.face_positions, dtype=np.int64)
                    taken = positions[np.isin(positions, contested)]
                    if taken.size > 0:
                        earlier = sorted({
                            owner_of_contested[int(p)]
                            for p in taken.tolist()
                            if int(p) in owner_of_contested
                        })
                        n_taken = sum(1 for p in taken.tolist() if int(p) in owner_of_contested)
                        if n_taken > 0:
                            overlaps.append(
                                f"{n_taken} face position(s) of region {region.name!r} are "
                                f"already assigned by region(s) {earlier}"
                            )
                        for p in taken.tolist():
                            owner_of_contested[int(p)] = region.name

                if overlaps:
                    warnings.warn(
                        f"{len(overlaps)} region(s) take over boundary faces an earlier region "
                        f"assigned, and the later region in the list takes effect: "
                        f"{list_names(overlaps)}.",
                        UserWarning,
                        stacklevel=3,
                    )

        unit_system = self.unit_system
        if unit_system is None:
            systems = {region.unit_system for region in self.regions}
            if len(systems) > 1:
                raise ValidationError(
                    "All regions must share the same unit system when "
                    "`unit_system` is not explicitly provided. "
                    f"Found: {sorted(s.value for s in systems)}. "
                    "Pass `unit_system` explicitly to convert all regions to "
                    "a common system."
                )
            resolved = systems.pop() if systems else UnitSystem.FIELD
            object.__setattr__(self, "unit_system", resolved)
        else:
            converted = [
                region if region.unit_system == unit_system else region.convert(unit_system)
                for region in self.regions
            ]
            object.__setattr__(self, "regions", converted)

        object.__setattr__(self, "_regions_map", {region.name: region for region in self.regions})

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the boundary conditions. Every check they need currently runs when they are built.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `BoundaryConditions` with every region's condition
        rescaled to *target*.

        Useful when the model unit system changes after the boundary conditions
        have been defined (e.g. loading a FIELD-unit deck and converting the
        entire model to `METRIC` for a METRIC-unit solver).

        :param target: Target `UnitSystem`.
        :returns: New `BoundaryConditions` in *target* units.
        """
        table = resolve_unit_conversion_table(table)
        return attrs.evolve(
            self,
            regions=[region.convert(target, table=table) for region in self.regions],
            unit_system=target,
        )

    def add_region(self, region: BoundaryRegion, unit_system: UnitSystem | None = None) -> Self:
        """
        Returns a new `BoundaryConditions` with *region* appended.

        Since `BoundaryConditions` is frozen, this does not mutate the
        current instance.

        :param region: `BoundaryRegion` to append.
        :returns: New `BoundaryConditions` with *region* at the end of the
            list (lowest override priority among overlapping faces relative to
            later additions).
        """
        return attrs.evolve(self, regions=[*self.regions, region], unit_system=unit_system)

    def override(self, other: Self) -> Self:
        """
        Returns a new `BoundaryConditions` merging `other` into `self` by
        region name. A region in `other` replaces a same-named region
        here, and a region with a new name is appended. Regions present
        here but absent from `other` are kept unchanged.

        Useful for taking boundary conditions loaded from a deck and
        selectively updating or overriding specific regions, e.g. a
        manually-specified `ConstantPressureBoundary` in place of a
        deck's `AQUCT` aquifer on the same flank, without having to
        rebuild the whole `BoundaryConditions`.

        :param other: Regions to merge in. Converted to `self.unit_system`
            if different.
        :returns: New, merged `BoundaryConditions`.
        """
        merged: dict[str, BoundaryRegion] = {region.name: region for region in self.regions}
        merged.update({region.name: region for region in other.regions})
        return attrs.evolve(self, regions=list(merged.values()), unit_system=self.unit_system)

    def remove_region(self, name: str) -> Self:
        """
        Returns a new `BoundaryConditions` with the named region removed.

        If no region with `name` exists, returns `self` unchanged and
        logs a warning.

        :param name: `BoundaryRegion.name` to remove.
        :returns: New `BoundaryConditions` without the named region.
        """
        remaining = [region for region in self.regions if region.name != name]
        if len(remaining) == len(self.regions):
            warnings.warn(
                f"No boundary region named {name!r} found. `remove_region` had no effect.",
                UserWarning,
                stacklevel=2,
            )
            return self
        return attrs.evolve(self, regions=remaining)

    def get_region(self, name: str) -> BoundaryRegion:
        """
        Returns the region with the given name.

        :param name: Region name.
        :returns: Matching `BoundaryRegion`.
        :raises KeyError: If no region with `name` is found.
        """
        try:
            return self._regions_map[name]
        except KeyError:
            available = list(self._regions_map)
            raise KeyError(
                f"No boundary region named {name!r}. Available regions: {available}."
            ) from None

    @property
    def n_regions(self) -> int:
        """Returns the number of boundary regions."""
        return len(self.regions)

    @property
    def all_no_flow(self) -> bool:
        """
        Returns `True` if every region applies a no-flow flux condition.

        An empty `BoundaryConditions` (no regions) also returns `True`
        since the default is no-flow everywhere.
        """
        return all(
            isinstance(region.condition, ConstantFluxBoundary) and region.condition.is_no_flow()
            for region in self.regions
        )

    def __repr__(self) -> str:
        region_names = [region.name for region in self.regions]
        return f"""
        {self.__class__.__name__}(
            n_regions={self.n_regions}, 
            regions={region_names}, 
            unit_system={self.unit_system!r},
        )
        """
