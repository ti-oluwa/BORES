"""Reservoir characterization and an assembly of grid, rock, faults, and regions."""

import typing

import numpy as np
from typing_extensions import Self

from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.reservoir.faults import Fault, apply_faults
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Rock
from bores.reservoir.transmissibility import (
    ConnectionTransmissibilities,
    compute_connection_transmissibilities,
)
from bores.types import (
    BooleanCellArray,
    CellArray,
    Number,
    NumberArray,
    OneDimension,
    UnitSystem,
)
from bores.units import (
    UnitConversionTable,
    build_unit_conversion_table,
    resolve_unit_conversion_table,
)
from bores.updates import UNSET, Change, Unset, collect_changes, resolve_values
from bores.validation import ValidationReport, validator

__all__ = ["Reservoir"]


def validate_rock(rock: Rock, n_cells: int) -> Rock:
    """
    Verifies that all per-cell arrays in `rock` have length `n_cells`.

    :param rock: `Rock` to validate.
    :param n_cells: Expected array length.
    :raises ValidationError: On any mismatch.
    """
    checks = {
        "rock.porosity": rock.porosity,
        "rock.absolute_permeability.x": rock.absolute_permeability.x,
        "rock.absolute_permeability.y": rock.absolute_permeability.y,
        "rock.absolute_permeability.z": rock.absolute_permeability.z,
        "rock.net_to_gross": rock.net_to_gross,
        "rock.connate_water_saturation": rock.connate_water_saturation,
        "rock.irreducible_water_saturation": rock.irreducible_water_saturation,
        "rock.residual_oil_saturation_water": (rock.residual_oil_saturation_water),
        "rock.residual_oil_saturation_gas": (rock.residual_oil_saturation_gas),
        "rock.residual_gas_saturation": rock.residual_gas_saturation,
    }
    for name, optional_array in (
        ("rock.connate_gas_saturation", rock.connate_gas_saturation),
        ("rock.maximum_gas_saturation", rock.maximum_gas_saturation),
        ("rock.maximum_water_saturation", rock.maximum_water_saturation),
        ("rock.capillary_connate_water_saturation", rock.capillary_connate_water_saturation),
        ("rock.capillary_connate_gas_saturation", rock.capillary_connate_gas_saturation),
        ("rock.pore_volume_multipliers", rock.pore_volume_multipliers),
    ):
        if optional_array is not None:
            checks[name] = optional_array

    for name, array in checks.items():
        if array.shape != (n_cells,):
            raise ValidationError(f"`{name}` has shape {array.shape}; expected ({n_cells},).")
    return rock


def validate_regions(regions: Regions, n_cells: int) -> Regions:
    """
    Verifies that every region array in `regions` has length `n_cells` and holds region
    numbers of at least 1.

    :param regions: `Regions` to validate.
    :param n_cells: Expected array length.
    :raises ValidationError: On any mismatch or region number below 1.
    """
    for name in (
        "pvt_region",
        "saturation_region",
        "imbibition_region",
        "equilibrium_region",
        "rock_region",
        "fluid_in_place_region",
        "multnum",
        "fluxnum",
        "opernum",
    ):
        array = getattr(regions, name)
        if array is None:
            continue
        if array.shape != (n_cells,):
            raise ValidationError(
                f"`regions.{name}` has shape {array.shape}; expected ({n_cells},)."
            )
        if array.size > 0 and int(array.min()) < 1:
            below = np.flatnonzero(array < 1)
            raise ValidationError(
                f"`regions.{name}` holds {below.size} region number(s) below 1 (first at cell "
                f"{int(below[0])}, which is {int(array[below[0]])}). Region numbers start at 1. "
                "Decks write 0 for inactive cells, which are ignored: build the regions with "
                "`Regions.from_deck(..., active=...)` to give those cells region 1."
            )
    return regions


class Reservoir:
    """
    Reservoir characterization.

    Binds a polyhedral `Grid` to per-cell rock, faults, regions, boundary conditions,
    etc. On construction all property groups are normalised to the
    declared `unit_system` (defaults to the grid's own unit system).
    """

    __slots__ = (
        "_transmissibilities",
        "faults",
        "grid",
        "regions",
        "rock",
        "unit_system",
    )

    def __init__(
        self,
        grid: Grid,
        rock: Rock,
        regions: Regions | None = None,
        faults: typing.Collection[Fault] | None = None,
        unit_system: UnitSystem | None = None,
    ) -> None:
        """
        Initializes the reservoir model.

        :param grid: Fully constructed `bores.grids.base.Grid`.
        :param rock: Static petrophysical properties. Array lengths must equal `grid.n_cells`.
        :param regions: Optional per-cell region assignments. Array lengths must equal `grid.n_cells`.
        :param faults: Optional collection of `Fault` objects to apply to the grid.
        :param unit_system: Target unit system for all property groups. When `None`, defaults
            to `grid.unit_system`.
        :raises ValidationError: If any array length in `rock` or `regions` does not match
            `grid.n_cells`, or a region number is below 1.
        """
        n_cells = grid.n_cells
        validate_rock(rock, n_cells)
        if regions is not None:
            validate_regions(regions, n_cells)

        target_unit_system = unit_system if unit_system is not None else grid.unit_system
        unit_conversion_table = build_unit_conversion_table()
        if target_unit_system != grid.unit_system:
            # Normalise grid to the target unit system.
            grid = grid.convert(target_unit_system, table=unit_conversion_table)

        # Normalise property groups to the target unit system.
        rock = rock.convert(target_unit_system, table=unit_conversion_table)
        if faults is not None:
            grid = apply_faults(grid, *faults)

        self.grid = grid
        """The unstructured polyhedral grid with all geometry and topology."""

        self.rock = rock
        """Static petrophysical properties in `unit_system`."""

        self.regions = regions
        """Per-cell region assignments metadata."""

        self.faults = faults
        """Optional collection of `Fault` objects applied to the grid."""

        self.unit_system = target_unit_system
        """
        Unit system in which all property groups are expressed.

        Matches `grid.unit_system` by construction.
        """
        self._transmissibilities: ConnectionTransmissibilities | None = None

    @property
    def n_cells(self) -> int:
        """Returns the total number of active cells in the grid."""
        return self.grid.n_cells

    @property
    def n_faces(self) -> int:
        """Returns the total number of faces (boundary + interior) in the grid."""
        return self.grid.n_faces

    @property
    def n_nnc(self) -> int:
        """Returns the total number of non-neighbour connections in the grid."""
        return self.grid.n_nnc

    @property
    def n_interior_faces(self) -> int:
        """Returns the number of interior faces (shared between two active cells)."""
        return self.grid.n_interior_faces

    @property
    def n_boundary_faces(self) -> int:
        """Returns the number of boundary faces (one side is the exterior domain)."""
        return self.grid.n_boundary_faces

    @property
    def depth(self) -> CellArray:
        """
        Returns shape `(n_cells,)` - depth of each cell centroid (positive downward).

        Alias for `grid.cell_center_depths`. Units follow `unit_system`.
        """
        return self.grid.cell_center_depths  # type: ignore[return-value]

    @property
    def elevation(self) -> CellArray:
        """
        Returns shape `(n_cells,)` - elevation of each cell centroid (positive upward).

        Alias for `grid.cell_center_elevations`. Units follow `unit_system`.
        """
        return self.grid.cell_center_elevations  # type: ignore[return-value]

    @property
    def pore_volumes(self) -> CellArray:
        """
        Returns shape `(n_cells,)` - bulk pore volume of each active cell.

        Computed as `φ x NTG x Vcell`, times the rock's pore volume multipliers (`MULTPV`) where it
        has them. This is the pore volume at the rock's reference pressure. Use `compute_pore_volumes` for the pore volume at another pressure.

        Units: ft³ (FIELD), m³ (METRIC / SI), cm³ (LAB).
        """
        assert self.grid.cell_volumes is not None, (
            "`grid.cell_volumes` is None; the grid was constructed without "
            "pre-computed volumes and the divergence-theorem computation failed."
        )
        pore_volumes = self.rock.porosity * self.rock.net_to_gross * self.grid.cell_volumes
        if self.rock.pore_volume_multipliers is not None:
            pore_volumes *= self.rock.pore_volume_multipliers
        return pore_volumes  # type: ignore[return-value]

    def compute_flow_mask(
        self, minimum_pore_volume: Number | NumberArray[OneDimension] | None
    ) -> BooleanCellArray:
        """
        Finds which cells are large enough in pore volume to take part in the flow (`MINPORV`,
        `MINPV` or `MINPVV`).

        A cell whose pore volume is below `minimum_pore_volume` is left out. The
        comparison is made on `pore_volumes`, the pore volume at the rock's reference pressure
        (with its `MULTPV` multiplier), and not on the pore volume at the current pressure. The
        mask is therefore fixed for the whole run: a cell does not drop out and come back as
        compaction changes its pore volume. The grid's own cell statuses are left as they are, so
        this is a mask to apply on top of them where the cells are solved for.

        :param minimum_pore_volume: Smallest pore volume a cell may have, in the unit of
            `pore_volumes`: one number for every cell, or an array with one for each cell. `None`
            keeps every cell.
        :returns: Shape `(n_cells,)`, `True` for the cells that take part in the flow.
        :raises ValidationError: If an array does not have a value for every cell.
        """
        if minimum_pore_volume is None:
            return typing.cast("BooleanCellArray", np.ones(self.grid.n_cells, dtype=np.bool_))
        if np.ndim(minimum_pore_volume) > 0 and np.shape(minimum_pore_volume) != (
            self.grid.n_cells,
        ):
            raise ValidationError(
                f"The minimum pore volume has {np.size(minimum_pore_volume)} values for "
                f"{self.grid.n_cells} cells."
            )
        return typing.cast("BooleanCellArray", self.pore_volumes >= minimum_pore_volume)

    def compute_pore_volumes(self, pressure: CellArray) -> CellArray:
        """
        Computes pore volume of each cell at `pressure`, with rock compaction.

        Returns `pore_volumes` times the rock's pore volume multiplier.
        Equal to `pore_volumes` when the rock has no compressibility data.

        :param pressure: Shape `(n_cells,)` cell pressures in `unit_system`.
        :returns: Pore volumes in the same units as `pore_volumes`.
        """
        multiplier = self.rock.get_pore_volume_multiplier(
            pressure=pressure,
            rock_region=self.regions.rock_region if self.regions is not None else None,
            dtype=self.pore_volumes.dtype,
        )
        return typing.cast(CellArray, self.pore_volumes * multiplier)

    def compute_pore_volumes_and_derivative(
        self,
        *,
        pressure: CellArray,
        reference_pore_volumes: CellArray,
        out: CellArray,
        out_derivative: CellArray,
    ) -> tuple[CellArray, CellArray]:
        """
        Computes the pore volume `PV = PVref * m(p)` and `dPV/dp = PVref * m'(p)` of each cell,
        into buffers the caller allocated once.

        `pressure` is the reference-phase (oil) pressure, the Eclipse convention for rock
        compaction. The caller passes `reference_pore_volumes` (this reservoir's `pore_volumes`,
        cached once) so the property is not recomputed on every call.

        :param pressure: Shape `(n_cells,)` cell pressures in `unit_system`.
        :param reference_pore_volumes: Shape `(n_cells,)` pore volumes at the rock's reference
            pressure.
        :param out: Shape `(n_cells,)` buffer that receives the pore volumes.
        :param out_derivative: Shape `(n_cells,)` buffer that receives their pressure derivative.
        :returns: `(out, out_derivative)`.
        """
        rock_region = self.regions.rock_region if self.regions is not None else None
        np.multiply(
            reference_pore_volumes,
            self.rock.get_pore_volume_multiplier(
                pressure=pressure, rock_region=rock_region, dtype=out.dtype
            ),
            out=out,
        )
        np.multiply(
            reference_pore_volumes,
            self.rock.get_pore_volume_multiplier_derivative(
                pressure=pressure, rock_region=rock_region, dtype=out.dtype
            ),
            out=out_derivative,
        )
        return out, out_derivative

    @property
    def hydrocarbon_pore_volumes(self) -> CellArray:
        """
        Returns shape `(n_cells,)` - hydrocarbon pore volume of each active cell.

        Computed as `pore_volumes x (1 - swc)` where swc is the connate
        water saturation from `rock`.

        Units: same as `pore_volumes`.
        """
        return (  # type: ignore[return-value]
            self.pore_volumes * (1.0 - self.rock.connate_water_saturation)
        )

    @property
    def transmissibilities(self) -> ConnectionTransmissibilities:
        """
        Returns TPFA connection transmissibilities, computed on first access and
        then cached for subsequent access.

        Returns a `ConnectionTransmissibilities` named tuple with:

        - `interior`      - shape `(n_interior,)` harmonic-mean T.
        - `boundary`      - shape `(n_boundary,)` owner half-T.
        - `nnc`           - shape `(n_nnc,)` or `None`.
        - `unit_system`   - the unit system the values are in.

        To force recomputation (e.g. after updating `rock`), call
        `invalidate_transmissibilities()` first.
        """
        if self._transmissibilities is None:
            transmissibilities = compute_connection_transmissibilities(
                grid=self.grid,
                rock=self.rock,
                regions=self.regions,
                unit_system=self.unit_system,
            )
            assert transmissibilities.unit_system == self.unit_system
            self._transmissibilities = transmissibilities
        return self._transmissibilities

    def invalidate_transmissibilities(self) -> None:
        """
        Clears the cached transmissibilities.

        Call this whenever `rock.absolute_permeability` or `rock.net_to_gross`
        is updated (e.g. history-matching) so the next access to
        `transmissibilities` triggers a fresh computation.
        """
        self._transmissibilities = None

    def update(
        self,
        *,
        grid: Change[Grid] | Unset = UNSET,
        rock: Change[Rock] | Unset = UNSET,
        regions: Change[Regions | None] | Unset = UNSET,
        faults: typing.Any = UNSET,
    ) -> Self:
        """
        Returns a reservoir with the grid, rock or regions changed, each as a new value or a
        function of the current one. See `bores.update`.

        A new grid is taken as it is: the faults are not applied to it again (they were applied
        to the one this reservoir holds, which does not keep the unfaulted grid), so give a grid
        that already has them. The transmissibilities are recomputed on first use.

        :param grid: The new grid, in this reservoir's unit system.
        :param rock: The new rock, in this reservoir's unit system.
        :param regions: The new regions, or `None` for none.
        :param faults: Not accepted: faults are applied when the reservoir is built.
        :returns: The new reservoir, or this one if nothing changes.
        :raises ValidationError: If `faults` is given, a component is in another unit system
            (convert it first), or an array does not have a value for every cell.
        """
        if not isinstance(faults, Unset):
            raise ValidationError(
                "Faults are applied to the grid when a Reservoir is built, and a Reservoir does "
                "not keep the unfaulted grid. Build a new `Reservoir(grid, rock, faults=...)`."
            )
        changes = collect_changes(locals())
        changes.pop("faults", None)
        resolved = resolve_values(
            "Reservoir",
            {"grid": self.grid, "rock": self.rock, "regions": self.regions},
            changes,
        )
        if not resolved:
            return self
        for name in ("grid", "rock"):
            component = resolved.get(name)
            if component is not None and component.unit_system != self.unit_system:
                raise ValidationError(
                    f"The new {name} is in {component.unit_system.value} units but the reservoir "
                    f"is in {self.unit_system.value}. Convert it first with `.convert(...)`."
                )
        new = object.__new__(type(self))
        new.grid = resolved.get("grid", self.grid)
        new.rock = resolved.get("rock", self.rock)
        new.regions = resolved.get("regions", self.regions)
        validate_rock(new.rock, new.grid.n_cells)
        if new.regions is not None:
            validate_regions(new.regions, new.grid.n_cells)
        new.faults = self.faults
        new.unit_system = self.unit_system
        new._transmissibilities = None
        return new

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the grid, rock and regions, and checks that the cells can hold fluid.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        self.grid.validate(report=report)
        self.rock.validate(report=report)
        if self.regions is not None:
            self.regions.validate(report=report)

        pore_volumes = self.pore_volumes
        if not np.isfinite(pore_volumes).all():
            report.error(
                source=self, message="Some cells have a pore volume that is NaN or infinite."
            )
        elif not (pore_volumes > 0.0).any():
            report.error(
                source=self,
                message="No cell has any pore volume, so there is nothing to simulate.",
            )
        else:
            empty = int((pore_volumes <= 0.0).sum())
            if empty:
                report.warn(
                    source=self, message=f"{empty} of {self.n_cells} cell(s) have no pore volume."
                )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `Reservoir` with all property groups rescaled to `target`.

        For a true coordinate reprojection (e.g. ft -> m for all vertex
        positions), use a grid factory or IO utility that rebuilds the grid.

        :param target: Desired `UnitSystem`.
        :returns: New `Reservoir` in `target` units.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)

        new_model = self.__class__(
            grid=self.grid.convert(target, table=table),
            rock=self.rock.convert(target, table=table),
            regions=self.regions,
            unit_system=target,
        )
        new_model.faults = self.faults
        # Transmissibility cache is invalidated automatically since rock was
        # converted and the new model starts with a clean cache.
        return new_model

    def get_face_transmissibility(self, face_index: int) -> Number:
        """
        Returns the transmissibility (or half-transmissibility for boundary) of a single face.

        :param face_index: Index into `grid.face_cell_indices`.
        :returns: Geometric transmissibility `K·A/d` (mD·ft in FIELD etc.), without the Darcy
            unit constant.
        :raises KeyError: If `face_index` is not a valid face.
        """
        position = np.flatnonzero(self.grid.interior_face_indices == face_index)
        if position.size > 0:
            return typing.cast(Number, self.transmissibilities.interior[position[0]])

        position = np.flatnonzero(self.grid.boundary_face_indices == face_index)
        if position.size > 0:
            return typing.cast(Number, self.transmissibilities.boundary[position[0]])
        raise KeyError(f"Face {face_index} not found in interior or boundary faces of this grid.")

    def summary(self) -> dict[str, typing.Any]:
        """
        Returns a lightweight diagnostic summary dictionary.

        Includes cell counts, pore-volume totals, pressure statistics, and
        saturation range checks. Useful for logging and quick sanity checks.

        :returns: Dictionary of scalar statistics.
        """
        return {
            "n_cells": self.n_cells,
            "n_faces": self.n_faces,
            "n_interior_faces": self.n_interior_faces,
            "n_boundary_faces": self.n_boundary_faces,
            "n_nnc": self.grid.n_nnc,
            "n_faults": len(self.faults) if self.faults else 0,
            "unit_system": self.unit_system.value,
            "total_pore_volume": float(self.pore_volumes.sum()),
            "has_transmissibility_multipliers": (self.grid.has_transmissibility_multipliers),
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"n_cells={self.n_cells}, "
            f"n_faces={self.n_faces}, "
            f"n_interior={self.n_interior_faces}, "
            f"n_boundary={self.n_boundary_faces}, "
            f"n_nnc={self.n_nnc}, "
            f"n_faults={len(self.faults) if self.faults else 0}, "
            f"unit_system={self.unit_system.value!r}, "
            f")"
        )
