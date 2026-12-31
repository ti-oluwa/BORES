"""
Well index (connection factor) computation.

Resolves each open perforation to a connection factor (index) per cell it
intersects.

First, an effective (direction-aware, geometric-mean) permeability is
derived first, then an effective drainage radius from that permeability
and the local cell geometry, then the well index itself from the standard
Peaceman equation.

Cells that aren't locally Cartesian-like fall back to an isotropic equivalent-radius
formulation instead, since Peaceman's anisotropic radius formula assumes a clean
local (dx, dy, dz) frame that a distorted or unstructured cell doesn't have.

References:
    Peaceman, D. W. (1978). Interpretation of well-block pressures in numerical reservoir
        simulation. SPE Journal 18(3), 183-194.
    Peaceman, D. W. (1983). Interpretation of well-block pressures in numerical reservoir
        simulation with nonsquare grid blocks and anisotropic permeability. SPE Journal 23(3),
        531-543.

Where the code differs from the published form: a cell that is not locally Cartesian-like uses an
isotropic equivalent-radius form instead of Peaceman's anisotropic radius, because the formula
needs a clean local frame. The additive constant of `ln(r0 / rw) + skin` is a constant of BORES,
set in `bores.constants` (`WELL_INDEX_REGIME_CONSTANT`).
"""

import typing

import attrs
import numba
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.types import (
    GridIntersectionMethod,
    Integer,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    Orientation,
    UnitConversionTable,
    UnitSystem,
)
from bores.units import get_conversion_factors, resolve_unit_conversion_table
from bores.utils import scale
from bores.wells.base import Perforation, Well, Wells
from bores.wells.indices.perforations import (
    PerforationIndex,
    resolve_known_perforations_indices,
    resolve_md_perforations_indices,
    resolve_perforations_indices,
)

__all__ = [
    "WellIndex",
    "build_well_index",
    "build_wells_indices",
    "compute_2D_effective_drainage_radius",
    "compute_3D_effective_drainage_radius",
    "compute_effective_permeability_for_well",
    "compute_equivalent_radius_well_index",
    "compute_peaceman_well_index",
    "is_locally_cartesian",
    "resolve_connection_factor",
    "resolve_connection_terms",
    "resolve_well_index_direction",
]


@attrs.frozen(kw_only=True, slots=True)
class WellIndex:
    """Computed well indices for all perforations of a single well."""

    well_name: str
    """Name of the well these indices belong to."""

    perforations: tuple[PerforationIndex, ...] = attrs.field(converter=tuple)
    """Resolved connection factor for each of this well's open perforations."""

    total_well_index: Number
    """Sum of every perforation's well index."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system these indices are expressed in."""

    def __attrs_post_init__(self) -> None:
        mismatched = [
            perforation
            for perforation in self.perforations
            if perforation.unit_system != self.unit_system
        ]
        if mismatched:
            raise ValidationError(
                f"All `perforations` must share this `WellIndex`'s `unit_system` "
                f"({self.unit_system.value}); found {mismatched[0].unit_system.value}."
            )

    def get_allocation_fraction(self, perforation: PerforationIndex) -> Number:
        """
        Gets the fraction of the well's total connection factor a given
        perforation contributes.

        :param perforation: One of this well's perforations.
        :returns: `perforation.well_index / total_well_index`, or `1.0` if
            `total_well_index` isn't positive.
        :raises ValidationError: If `perforation.well_index` hasn't been resolved.
        """
        if self.total_well_index <= 0:
            return 1.0
        if perforation.well_index is None:
            raise ValidationError(
                "`perforation.well_index` is None. This `PerforationIndex` "
                "hasn't been resolved by `build_wells_indices` yet."
            )
        return perforation.well_index / self.total_well_index

    def __iter__(self) -> typing.Iterator[PerforationIndex]:
        return iter(self.perforations)

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a  new `WellIndex` in the *target* unit system.

        :param target: Target unit system.
        :param table: Optional custom conversion table.
        :returns: New `WellIndex` with every `PerforationIndex` and
            `total_well_index` converted to target.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)
        factors = get_conversion_factors(self.unit_system, target, table=table)
        index_factor = factors["permeability"] * factors["length"]
        return attrs.evolve(
            self,
            perforations=tuple(
                perforation.convert(target, table=table) for perforation in self.perforations
            ),
            total_well_index=scale(self.total_well_index, index_factor),
            unit_system=target,
        )


def resolve_well_index_direction(
    perforation: Perforation, grid: Grid, cell_index: Integer
) -> Orientation:
    """
    Resolves which axis a Peaceman-style well index should treat as the
    "along-wellbore" direction for `perforation` in `cell_index`.

    Resolution order: `perforation.direction` if set (and not `UNSET`);
    otherwise the cell's geometrically thinnest axis. The well is assumed
    to pierce perpendicular to the layering, which for a typical grid is
    Z, but isn't guaranteed to be for a rotated or irregularly-shaped cell.

    :param perforation: The perforation being resolved.
    :param grid: Grid the cell belongs to.
    :param cell_index: Cell the perforation resolved into.
    :returns: `Orientation.X`, `Orientation.Y`, or `Orientation.Z`.
    """
    if perforation.direction is not None and perforation.direction is not Orientation.UNSET:
        return perforation.direction

    lengths = {
        Orientation.X: grid.cell_length_x[cell_index],
        Orientation.Y: grid.cell_length_y[cell_index],
        Orientation.Z: grid.cell_length_z[cell_index],
    }
    return min(lengths, key=lengths.get)  # type: ignore[arg-type]


def is_locally_cartesian(grid: Grid, cell_index: Integer, tolerance: Number | None = None) -> bool:
    """
    Decides whether a cell is "Cartesian-like enough" for Peaceman's
    formula to be valid, vs. requiring the equivalent-radius fallback.

    Compares the cell's true volume against the volume of its own AABB; if
    the ratio is within `tolerance` of 1.0, the cell is box-like enough for
    Peaceman.

    :param grid: Grid providing `cell_volumes`, `cell_length_x/y/z`.
    :param cell_index: Cell to classify.
    :param tolerance: Allowed fractional deviation from a perfect box.
        Defaults to the `LOCALLY_CARTESIAN_TOLERANCE` constant.
    :returns: `True` if Peaceman should be used, `False` for the fallback.
    """
    if tolerance is None:
        tolerance = c.LOCALLY_CARTESIAN_TOLERANCE
    aabb_volume = (
        grid.cell_length_x[cell_index]
        * grid.cell_length_y[cell_index]
        * grid.cell_length_z[cell_index]
    )
    if aabb_volume <= 0.0:
        return False

    assert grid.cell_volumes is not None
    ratio = grid.cell_volumes[cell_index] / aabb_volume
    return abs(ratio - 1.0) <= tolerance


@numba.njit(cache=True)
def compute_peaceman_well_index(
    permeability: Number,
    interval_thickness: Number,
    wellbore_radius: Number,
    effective_drainage_radius: Number,
    skin_factor: Number = 0.0,
    net_to_gross: Number = 1.0,
    regime_constant: Number = 0.0,
) -> Number:
    """
    Computes the well index for a given well using the Peaceman equation.

    W = (k * h * N/G) / (ln(re/rw) + C + s)

    :param permeability: Effective permeability at the cell (mD).
    :param interval_thickness: Completion length within the cell (ft).
    :param wellbore_radius: Radius of the wellbore (ft).
    :param effective_drainage_radius: Effective drainage radius (ft).
    :param skin_factor: Skin factor for the well (dimensionless).
    :param net_to_gross: Net-to-gross ratio of the reservoir interval.
    :param regime_constant: 0 with Peaceman's radius, which is the steady state one. -3/4 is for a
        drainage radius and the average pressure of a pseudo steady state well, and 1/2 for a
        transient one.
    :return: The well index (mD*ft). Zero where nothing flows, and `NaN` if the denominator is not
        positive, which leaves no pressure drop between the drainage radius and the wellbore.
    """
    permeability_thickness = permeability * interval_thickness * net_to_gross
    if permeability_thickness <= 0.0:
        return 0.0
    resistance = (
        np.log(effective_drainage_radius / wellbore_radius) + regime_constant + skin_factor
    )
    if resistance <= 0.0:
        return np.nan
    return permeability_thickness / resistance


@numba.njit(cache=True)
def compute_3D_effective_drainage_radius(
    interval_thickness: tuple[Number, Number, Number],
    permeability: tuple[Number, Number, Number],
    well_orientation: Orientation,
) -> Number:
    """
    Computes the effective drainage radius for a well in a 3D reservoir
    model using Peaceman's (1983) anisotropic effective drainage radius
    formula.

    :param interval_thickness: Tuple of cell dimensions (dx, dy, dz) in ft.
    :param permeability: Tuple of permeabilities (kx, ky, kz) in mD.
    :param well_orientation: Wellbore axis.
    :return: Effective drainage (Peaceman) radius in ft, or 0.0 if either
        perpendicular permeability is zero.
    """
    dx, dy, dz = interval_thickness
    kx, ky, kz = permeability

    # Peaceman's formula for the plane normal to the well, written for a Z well as
    # `sqrt(ky/kx) * dx**2 + sqrt(kx/ky) * dy**2`: each cell side is weighted by the root of the
    # permeability ratio of the *other* direction over its own. The X and Y wells use the same
    # form on their own planes, (y, z) and (x, z).
    if well_orientation == Orientation.X:
        if ky <= 0.0 or kz <= 0.0:
            return 0.0
        r1, r2 = kz / ky, ky / kz
        numerator = np.sqrt(r1) * dy**2 + np.sqrt(r2) * dz**2
        denominator = r1**0.25 + r2**0.25
    elif well_orientation == Orientation.Y:
        if kx <= 0.0 or kz <= 0.0:
            return 0.0
        r1, r2 = kz / kx, kx / kz
        numerator = np.sqrt(r1) * dx**2 + np.sqrt(r2) * dz**2
        denominator = r1**0.25 + r2**0.25
    elif well_orientation == Orientation.Z:
        if kx <= 0.0 or ky <= 0.0:
            return 0.0
        r1, r2 = ky / kx, kx / ky
        numerator = np.sqrt(r1) * dx**2 + np.sqrt(r2) * dy**2
        denominator = r1**0.25 + r2**0.25
    else:
        raise ValidationError("Invalid well orientation")

    return 0.28 * np.sqrt(numerator) / denominator


@numba.njit(cache=True)
def compute_2D_effective_drainage_radius(
    interval_thickness: tuple[Number, Number],
    permeability: tuple[Number, Number],
) -> Number:
    """
    Computes the effective drainage radius for a well in a 2D reservoir
    model using Peaceman's (1983) anisotropic formula.

    :param interval_thickness: Tuple of cell dimensions (dx, dy) in ft.
    :param permeability: Tuple of permeabilities (kx, ky) in mD.
    :return: Effective drainage (Peaceman) radius in ft, or 0.0 if either
        permeability is zero or negative.
    """
    kx, ky = permeability
    if kx <= 0.0 or ky <= 0.0:
        return 0.0

    dx, dy = interval_thickness[0], interval_thickness[1]
    r1, r2 = ky / kx, kx / ky
    numerator = np.sqrt(r1) * dx**2 + np.sqrt(r2) * dy**2
    denominator = r1**0.25 + r2**0.25
    return 0.28 * np.sqrt(numerator) / denominator


@numba.njit(cache=True, inline="always")
def compute_geometric_mean(values: typing.Sequence[Number]) -> Number:
    """Returns geometric mean of `values`, clamping any negative input to zero."""
    product = 1.0
    n = 0
    for v in values:
        product *= max(v, 0.0)
        n += 1
    if n == 0:
        raise ValidationError("No permeability values provided")
    return product ** (1.0 / n)


@numba.njit(cache=True)
def compute_effective_permeability_for_well(
    permeability: tuple[Number, Number, Number], orientation: Orientation
) -> Number:
    """
    Computes `k_eff` for Peaceman WI using geometric mean of the two
    permeabilities perpendicular to the well axis.

    :param permeability: `(kx, ky, kz)`.
    :param orientation: `Orientation.X`/`Y`/`Z`.
    :return: Effective (geometric-mean) permeability.
    """
    kx, ky, kz = permeability
    if orientation == Orientation.Z:
        return np.sqrt(max(kx, 0.0) * max(ky, 0.0))
    elif orientation == Orientation.X:
        return np.sqrt(max(ky, 0.0) * max(kz, 0.0))
    elif orientation == Orientation.Y:
        return np.sqrt(max(kx, 0.0) * max(kz, 0.0))
    return compute_geometric_mean((kx, ky, kz))


@numba.njit(cache=True)
def compute_equivalent_radius_well_index(
    permeability: Number,
    cell_volume: Number,
    completion_length: Number,
    wellbore_radius: Number,
    skin: Number,
    equivalent_radius: Number = 0.0,
    permeability_thickness: Number = 0.0,
    net_to_gross: Number = 1.0,
) -> Number:
    """
    Returns well index for a cell where `is_locally_cartesian` returned `False`.

    Isotropic equivalent-radius formulation: `r_0 = 0.14 * sqrt(2 * cell_volume
    / completion_length)`, the volume-per-unit-length analogue of
    Peaceman's `r_0 = 0.14 * sqrt(dx**2 + dy**2)`, valid without assuming a
    clean local (dx, dy) pair.

    Like `compute_peaceman_well_index` it returns `k * h / (ln(r0 / rw) + skin)` without the
    `2 * pi`, which `c.RADIAL_FLOW_CONSTANT_<unit system>` supplies when the index is turned into
    a rate. It has no regime constant.

    :param permeability: Isotropic (or geometric-mean) permeability (mD).
    :param cell_volume: `grid.cell_volumes[cell_index]`.
    :param completion_length: Perforation length within this cell (ft).
    :param wellbore_radius: Perforation or Well wellbore radius (ft).
    :param skin: Perforation skin factor.
    :param equivalent_radius: Pressure equivalent radius to use in place of the one worked out
        from the cell volume. Zero to work it out.
    :param permeability_thickness: Permeability times thickness to use in place of
        `permeability * completion_length * net_to_gross`. Zero to work it out. It is used as it
        stands, without net-to-gross.
    :param net_to_gross: Net-to-gross ratio of the interval, which scales the permeability
        thickness that is worked out.
    :returns: Well index (mD*ft). Zero where nothing flows, and `NaN` if the denominator is not
        positive, which leaves no pressure drop between the equivalent radius and the wellbore.
    """
    r0 = (
        equivalent_radius
        if equivalent_radius > 0.0
        else 0.14 * np.sqrt(2.0 * cell_volume / completion_length)
    )
    kh = (
        permeability_thickness
        if permeability_thickness > 0.0
        else permeability * completion_length * net_to_gross
    )
    if kh <= 0.0:
        return 0.0
    resistance = np.log(r0 / wellbore_radius) + skin
    if resistance <= 0.0:
        return np.nan
    return kh / resistance


def resolve_connection_terms(
    *,
    perforation: Perforation,
    grid: Grid,
    cell_index: Integer,
    partial_penetration_fraction: Number,
    wellbore_radius: Number,
    kx: Number,
    ky: Number,
    kz: Number,
    regime_constant: Number | None = None,
    net_to_gross: Number = 1.0,
) -> tuple[Number, Number | None]:
    """
    Resolves the connection factor and the connection conductivity for one
    (perforation, cell) pair in a single pass.

    The connection factor follows this order: `perforation.connection_factor_override`
    if set, scaled by `connection_factor_multiplier` if that is set too; otherwise
    Peaceman (`compute_peaceman_well_index`) if `is_locally_cartesian`; otherwise the
    equivalent-radius fallback (`compute_equivalent_radius_well_index`), which a connection found
    by walking a survey through the grid always takes. In the last two,
    `perforation.pressure_equivalent_radius` replaces the equivalent radius that would be worked
    out from the cell, and `perforation.permeability_thickness` replaces permeability times
    thickness.

    The conductivity is the part of the connection factor that does not depend on skin,
    so that the factor equals `conductivity / (resistance + skin)`. It is `None` for a
    connection with `connection_factor_override` that gives no permeability thickness, which has
    no such split.

    :param perforation: Source perforation (for skin, override).
    :param grid: Grid providing geometry.
    :param cell_index: Resolved cell.
    :param partial_penetration_fraction: From the matching `PerforationIndex`.
    :param wellbore_radius: Already-resolved radius (perforation override or
        well default).
    :param kx: Permeability along x at `cell_index`.
    :param ky: Permeability along y at `cell_index`.
    :param kz: Permeability along z at `cell_index`.
    :param regime_constant: Forwarded to `compute_peaceman_well_index`. Defaults to the
        `WELL_INDEX_REGIME_CONSTANT` constant.
    :param net_to_gross: Net-to-gross ratio of the interval. It scales the permeability thickness
        in both index calculations, unless the perforation gives its own.
    :returns: `(connection factor, conductivity)` for this (perforation, cell) pair.
    :raises ValidationError: If the wellbore is so wide for the cell that the index would not be
        positive.
    """
    multiplier = perforation.connection_factor_multiplier
    if perforation.connection_factor_override is not None:
        # The permeability thickness is the conductivity when it is given with the factor
        conductivity = perforation.permeability_thickness
        if multiplier is not None:
            if conductivity is not None:
                conductivity *= multiplier
            return perforation.connection_factor_override * multiplier, conductivity
        return perforation.connection_factor_override, conductivity

    assert grid.cell_volumes is not None
    regime_constant = typing.cast(
        "Number", c.WELL_INDEX_REGIME_CONSTANT if regime_constant is None else regime_constant
    )
    if perforation.top_md is not None and perforation.cell_index is None:
        # The path was walked through the grid, so the connection crosses the cell at any angle and
        # over part of it. There is no discrete axis to run Peaceman against so we use isotropic
        # equivalent-radius, using the geometric-mean permeability and this
        # connection's true (MD-fraction-scaled) length within the cell.
        effective_permeability = compute_geometric_mean((kx, ky, kz))
        completion_length = partial_penetration_fraction * perforation.length
        well_index = compute_equivalent_radius_well_index(
            permeability=effective_permeability,
            cell_volume=grid.cell_volumes[cell_index],
            completion_length=completion_length,
            wellbore_radius=wellbore_radius,
            skin=perforation.skin,
            equivalent_radius=perforation.pressure_equivalent_radius or 0.0,
            permeability_thickness=perforation.permeability_thickness or 0.0,
            net_to_gross=net_to_gross,
        )
        conductivity = (
            perforation.permeability_thickness
            if perforation.permeability_thickness is not None
            else effective_permeability * completion_length * net_to_gross
        )
    else:
        # A connection along one axis of a cell: one found by depth, or one a deck gives its cell.
        # Deck segments only place such a connection along the wellbore, its index stays that of
        # `COMPDAT`, whose record knows the direction and completes the whole cell.
        length_x = grid.cell_length_x[cell_index]
        length_y = grid.cell_length_y[cell_index]
        direction = resolve_well_index_direction(perforation, grid, cell_index)
        if direction is Orientation.X:
            length_along_well = length_x
        elif direction is Orientation.Y:
            length_along_well = length_y
        else:
            # The bounding-box height of a dipping cell includes the dip across it
            length_along_well = grid.cell_thickness[cell_index]
        completion_length = partial_penetration_fraction * length_along_well
        effective_permeability = compute_effective_permeability_for_well(
            permeability=(kx, ky, kz), orientation=direction
        )

        if is_locally_cartesian(grid, cell_index):
            if perforation.pressure_equivalent_radius is not None:
                effective_drainage_radius = perforation.pressure_equivalent_radius
            else:
                effective_drainage_radius = compute_3D_effective_drainage_radius(
                    interval_thickness=(length_x, length_y, grid.cell_thickness[cell_index]),
                    permeability=(kx, ky, kz),
                    well_orientation=direction,
                )

            if perforation.permeability_thickness is not None:
                # Used whole: net-to-gross and partial penetration are already in it
                permeability_for_index = perforation.permeability_thickness
                thickness_for_index = 1.0
                net_to_gross_for_index = 1.0
            else:
                permeability_for_index = effective_permeability
                thickness_for_index = completion_length
                net_to_gross_for_index = net_to_gross

            well_index = compute_peaceman_well_index(
                permeability=permeability_for_index,
                interval_thickness=thickness_for_index,
                wellbore_radius=wellbore_radius,
                effective_drainage_radius=effective_drainage_radius,
                skin_factor=perforation.skin,
                net_to_gross=net_to_gross_for_index,
                regime_constant=regime_constant,
            )
            conductivity = permeability_for_index * thickness_for_index * net_to_gross_for_index
        else:
            well_index = compute_equivalent_radius_well_index(
                permeability=effective_permeability,
                cell_volume=grid.cell_volumes[cell_index],
                completion_length=completion_length,
                wellbore_radius=wellbore_radius,
                skin=perforation.skin,
                equivalent_radius=perforation.pressure_equivalent_radius or 0.0,
                permeability_thickness=perforation.permeability_thickness or 0.0,
                net_to_gross=net_to_gross,
            )
            conductivity = (
                perforation.permeability_thickness
                if perforation.permeability_thickness is not None
                else effective_permeability * completion_length * net_to_gross
            )

    if np.isnan(well_index):
        raise ValidationError(
            f"The wellbore of the connection in cell {cell_index}, of radius {wellbore_radius}, is "
            "too wide for the cell: with its skin, there is no pressure drop left between the "
            "radius at which the cell's pressure holds and the wellbore, so the connection has no "
            "well index. Use larger cells or a narrower wellbore, or give the connection factor."
        )
    if multiplier is not None:
        well_index *= multiplier
        conductivity *= multiplier
    return well_index, conductivity


def resolve_connection_factor(
    perforation: Perforation,
    grid: Grid,
    cell_index: Integer,
    partial_penetration_fraction: Number,
    wellbore_radius: Number,
    permeabilities: typing.Mapping[Orientation, Number],
    regime_constant: Number | None = None,
    net_to_gross: Number = 1.0,
) -> Number:
    """
    Resolves the connection factor for one (perforation, cell) pair.

    Resolution order: `perforation.connection_factor_override` if set, scaled by
    `connection_factor_multiplier` if that is set too; otherwise Peaceman (`compute_peaceman_well_index`) if `is_locally_cartesian`;
    otherwise the equivalent-radius fallback (`compute_equivalent_radius_well_index`).

    :param perforation: Source perforation (for skin, override).
    :param grid: Grid providing geometry.
    :param cell_index: Resolved cell.
    :param partial_penetration_fraction: From the matching `PerforationIndex`.
    :param wellbore_radius: Already-resolved radius (perforation override or
        well default).
    :param permeabilities: Per-axis permeability at `cell_index`, keyed by
        `Orientation.X`/`Y`/`Z`.
    :param regime_constant: Forwarded to `compute_peaceman_well_index`. Defaults to the
        `WELL_INDEX_REGIME_CONSTANT` constant.
    :param net_to_gross: Forwarded to `compute_peaceman_well_index`.
    :returns: Connection factor / well index for this (perforation, cell) pair.
    """
    return resolve_connection_terms(
        perforation=perforation,
        grid=grid,
        cell_index=cell_index,
        partial_penetration_fraction=partial_penetration_fraction,
        wellbore_radius=wellbore_radius,
        kx=permeabilities[Orientation.X],
        ky=permeabilities[Orientation.Y],
        kz=permeabilities[Orientation.Z],
        regime_constant=regime_constant,
        net_to_gross=net_to_gross,
    )[0]


def build_well_index(
    grid: Grid,
    well: Well,
    *,
    permeabilities: typing.Mapping[Orientation, NumberArray[OneDimension]],
    regime_constant: Number | None = None,
    net_to_gross: NumberOrArray[OneDimension] = 1.0,
    horizontal_tolerance: Number | None = None,
    intersection_method: GridIntersectionMethod = "aabb",
    perforations: typing.Sequence[Perforation] | None = None,
) -> WellIndex:
    """
    Resolves one well against `grid` and computes the connection factor and
    conductivity of every resolved connection.

    :param grid: Grid to resolve against.
    :param well: The well to resolve. Not modified.
    :param permeabilities: Per-axis permeability arrays, shape `(n_cells,)`
        each, keyed by `Orientation.X`/`Y`/`Z`.
    :param regime_constant: Forwarded to `resolve_connection_terms`. Defaults to the
        `WELL_INDEX_REGIME_CONSTANT` constant.
    :param net_to_gross: Forwarded to `resolve_connection_terms`.
    :param horizontal_tolerance: Forwarded to `resolve_perforations_indices`.
    :param intersection_method: Forwarded to `resolve_perforations_indices`.
    :param perforations: Perforations to resolve, open or shut. Defaults to
        `well.open_perforations`.
    :returns: The well's `WellIndex`.
    :raises ValidationError: Propagated from the perforation resolvers for a
        well with a dangling completion.
    """
    targets = well.open_perforations if perforations is None else perforations
    if all(perforation.cell_index is not None for perforation in targets):
        perforation_indices = resolve_known_perforations_indices(
            grid=grid, well=well, perforations=targets
        )
    elif well.trajectory is None:
        perforation_indices = resolve_perforations_indices(
            grid=grid,
            well=well,
            horizontal_tolerance=horizontal_tolerance,
            intersection_method=intersection_method,
            perforations=targets,
        )
    else:
        perforation_indices = resolve_md_perforations_indices(
            grid=grid, well=well, perforations=targets
        )

    cell_indices = np.fromiter(
        (perforation_index.cell_index for perforation_index in perforation_indices),
        dtype=np.intp,
        count=len(perforation_indices),
    )
    kx = permeabilities[Orientation.X][cell_indices]
    ky = permeabilities[Orientation.Y][cell_indices]
    kz = permeabilities[Orientation.Z][cell_indices]
    net_to_gross_values = (
        net_to_gross[cell_indices] if isinstance(net_to_gross, np.ndarray) else None
    )

    resolved: list[PerforationIndex] = []
    total_well_index = 0.0
    for position, perforation_index in enumerate(perforation_indices):
        perforation = perforation_index.perforation
        well_index, conductivity = resolve_connection_terms(
            perforation=perforation,
            grid=grid,
            cell_index=perforation_index.cell_index,
            partial_penetration_fraction=perforation_index.partial_penetration_fraction,
            wellbore_radius=perforation.wellbore_radius,
            kx=kx[position],
            ky=ky[position],
            kz=kz[position],
            regime_constant=regime_constant,
            net_to_gross=(
                net_to_gross  # type: ignore[arg-type]
                if net_to_gross_values is None
                else net_to_gross_values[position]
            ),
        )
        resolved.append(
            attrs.evolve(perforation_index, well_index=well_index, conductivity=conductivity)
        )
        total_well_index += well_index

    return WellIndex(
        well_name=well.name,
        perforations=tuple(resolved),
        total_well_index=total_well_index,
        unit_system=well.unit_system,
    )


def build_wells_indices(
    grid: Grid,
    wells: Wells,
    *,
    permeabilities: typing.Mapping[Orientation, NumberArray[OneDimension]],
    regime_constant: Number | None = None,
    net_to_gross: NumberOrArray[OneDimension] = 1.0,
    horizontal_tolerance: Number | None = None,
    intersection_method: GridIntersectionMethod = "aabb",
) -> dict[str, WellIndex]:
    """
    Resolves every well in `wells` against `grid` and computes connection
    factors for every open perforation.

    :param grid: Grid to resolve against.
    :param wells: `Wells` container (all wells to resolve).
    :param permeabilities: Per-axis permeability arrays, shape `(n_cells,)`
        each, keyed by `Orientation.X`/`Y`/`Z`.
    :param regime_constant: Forwarded to `build_well_index`. Defaults to the
        `WELL_INDEX_REGIME_CONSTANT` constant.
    :param net_to_gross: Forwarded to `build_well_index`.
    :param horizontal_tolerance: Forwarded to `build_well_index`.
    :param intersection_method: Forwarded to `build_well_index`.
    :returns: Mapping from well name to `WellIndex`.
    :raises ValidationError: Propagated from the perforation resolvers for any
        well with a dangling completion.
    """
    if grid.unit_system != wells.unit_system:
        raise ValidationError(
            f"`Grid.unit_system` ({grid.unit_system.value}) != `Wells."
            f"unit_system` ({wells.unit_system.value})."
        )

    return {
        name: build_well_index(
            grid=grid,
            well=wells[name],
            permeabilities=permeabilities,
            regime_constant=regime_constant,
            net_to_gross=net_to_gross,
            horizontal_tolerance=horizontal_tolerance,
            intersection_method=intersection_method,
        )
        for name in wells
    }
