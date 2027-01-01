"""
Seed points for Voronoi grids: a hexagonal background and radial refinement around wells.

References:
    Palagi, C. L. and Aziz, K. (1994). Use of Voronoi grid in reservoir simulation.
    SPE Advanced Technology Series, 2(2), 69-77 (to verify): hexagonal and radial point
    arrangements combined in one grid.
"""

import numba
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from bores.errors import ValidationError
from bores.types import (
    BooleanArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "make_hexagonal_seeds",
    "make_radial_seeds",
    "merge_seeds",
    "refine_seeds_around_wells",
]


def make_hexagonal_seeds(
    bounding_box: npt.ArrayLike, spacing: Number
) -> NumberArray[TwoDimensions]:
    """
    Makes seed points on a hexagonal lattice over a rectangle.

    Every point is `spacing` away from its six nearest neighbours, so the Voronoi cells inside
    are regular hexagons. The lattice is centred in the rectangle and stays at least a quarter
    of `spacing` inside it.

    :param bounding_box: `(x_min, x_max, y_min, y_max)` rectangle.
    :param spacing: Distance between neighbouring points.
    :returns: Shape `(n_seeds, 2)` points, row by row from `y_min`.
    :raises ValidationError: If the spacing is not positive or the rectangle is empty.

    **Example**:
    ```python
    from bores.grids import make_hexagonal_seeds, make_voronoi_grid

    box = (0.0, 2000.0, 0.0, 1000.0)
    seeds = make_hexagonal_seeds(box, spacing=200.0)
    grid = make_voronoi_grid(seeds, bounding_box=box, z_top=5000.0, layer_thickness=20.0)
    ```
    """
    x_min, x_max, y_min, y_max = check_rectangle(bounding_box)
    if not spacing > 0.0:
        raise ValidationError(f"`spacing` must be positive, got {spacing}.")

    # Points sit on every other node of a lattice half a spacing wide and one row high
    half = 0.5 * spacing
    row = spacing * np.sqrt(3.0) / 2.0
    n_halves = max(int((x_max - x_min - half) // half), 0)
    n_rows = max(int((y_max - y_min - half) // row), 0)
    xs = 0.5 * (x_min + x_max - n_halves * half) + half * np.arange(n_halves + 1)
    ys = 0.5 * (y_min + y_max - n_rows * row) + row * np.arange(n_rows + 1)
    rows, columns = np.nonzero(
        (np.arange(n_rows + 1)[:, None] + np.arange(n_halves + 1)[None, :]) % 2 == 0
    )
    return np.column_stack([xs[columns], ys[rows]])


def make_radial_seeds(
    center: npt.ArrayLike,
    *,
    inner_radius: Number,
    outer_radius: Number,
    n_rings: Integer = 4,
    n_sectors: Integer = 8,
    include_center: bool = True,
) -> NumberArray[TwoDimensions]:
    """
    Makes seed points on rings around a point, such as a well.

    Ring radii grow geometrically from `inner_radius` to `outer_radius`, so cells are small at
    the well and grow away from it. Every other ring is turned by half a sector.

    :param center: `(x, y)` of the middle.
    :param inner_radius: Radius of the first ring.
    :param outer_radius: Radius of the last ring. Ignored for a single ring.
    :param n_rings: Number of rings.
    :param n_sectors: Points on each ring, at least 3.
    :param include_center: Whether the middle itself is a seed, which puts one cell around it.
    :returns: Shape `(n_seeds, 2)` points: the center first, then ring by ring outward.
    :raises ValidationError: If the radii or counts are out of range.

    **Example**:
    ```python
    from bores.grids import make_radial_seeds

    seeds = make_radial_seeds((500.0, 500.0), inner_radius=20.0, outer_radius=200.0)
    ```
    """
    middle = np.asarray(center, dtype=np.float64)
    if middle.shape != (2,):
        raise ValidationError(f"`center` must be `(x, y)`, got shape {middle.shape}.")

    radii = compute_ring_radii(inner_radius, outer_radius, n_rings)
    if n_sectors < 3:
        raise ValidationError(f"`n_sectors` must be at least 3, got {n_sectors}.")

    turns = np.arange(n_sectors)[None, :] + 0.5 * (np.arange(n_rings) % 2)[:, None]
    angles = (2.0 * np.pi / n_sectors) * turns
    rings = middle + np.stack(
        [radii[:, None] * np.cos(angles), radii[:, None] * np.sin(angles)], axis=-1
    ).reshape(-1, 2)
    return np.vstack([middle, rings]) if include_center else rings


def merge_seeds(*seed_sets: npt.ArrayLike, minimum_distance: Number) -> NumberArray[TwoDimensions]:
    """
    Joins sets of seed points, dropping those that sit on or too close to an earlier one.

    Points are taken in the order given, so put the set you care most about first. A point is
    dropped when it is within `minimum_distance` of a point already kept, including one of its
    own set.

    :param seed_sets: Any number of `(n, 2)` point arrays or lists.
    :param minimum_distance: Closest two kept points may be. Zero drops exact repeats only.
    :returns: Shape `(n_kept, 2)` points, in their original order.
    :raises ValidationError: If no set is given, a set has the wrong shape, or the distance is
        negative.

    **Example**:
    ```python
    from bores.grids import make_hexagonal_seeds, make_radial_seeds, merge_seeds

    well = make_radial_seeds((500.0, 500.0), inner_radius=25.0, outer_radius=100.0)
    background = make_hexagonal_seeds((0.0, 1000.0, 0.0, 1000.0), spacing=150.0)
    seeds = merge_seeds(well, background, minimum_distance=60.0)
    ```
    """
    if not seed_sets:
        raise ValidationError("At least one set of seeds is required.")
    if not minimum_distance >= 0.0:
        raise ValidationError(f"`minimum_distance` must not be negative, got {minimum_distance}.")

    seeds = np.vstack([check_points(points, name="seeds") for points in seed_sets])
    pairs = cKDTree(seeds).query_pairs(r=minimum_distance, output_type="ndarray")
    if not len(pairs):
        return seeds

    pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]
    keep = select_spaced_points(pairs=np.ascontiguousarray(pairs), n_points=len(seeds))
    return seeds[keep]


def refine_seeds_around_wells(
    seeds: npt.ArrayLike,
    well_locations: npt.ArrayLike,
    *,
    inner_radius: Number,
    outer_radius: Number,
    n_rings: Integer = 4,
    n_sectors: Integer = 8,
    bounding_box: npt.ArrayLike | None = None,
) -> NumberArray[TwoDimensions]:
    """
    Replaces the background seeds around each well with rings of seeds.

    Each well gets a seed of its own, so it sits in the middle of a small cell. Background
    points within the outer ring (and half a ring gap beyond it) are removed. Where the rings
    of two wells overlap, the earlier well keeps its points.

    :param seeds: Shape `(n_seeds, 2)` background points.
    :param well_locations: Shape `(n_wells, 2)` `(x, y)` of the wells.
    :param inner_radius: Radius of the first ring.
    :param outer_radius: Radius of the last ring.
    :param n_rings: Number of rings.
    :param n_sectors: Points on each ring.
    :param bounding_box: `(x_min, x_max, y_min, y_max)`. Ring points outside it are dropped.
    :returns: Shape `(n_kept, 2)` points: the wells first, in order, then rings, then the
        background.
    :raises ValidationError: If two wells are at the same place, a well is outside the
        rectangle, or the radii or counts are out of range.

    **Example**:
    ```python
    from bores.grids import make_hexagonal_seeds, make_voronoi_grid, refine_seeds_around_wells

    box = (0.0, 2000.0, 0.0, 2000.0)
    seeds = refine_seeds_around_wells(
        make_hexagonal_seeds(box, spacing=250.0),
        [(400.0, 400.0), (1600.0, 1600.0)],
        inner_radius=30.0,
        outer_radius=200.0,
        bounding_box=box,
    )
    grid = make_voronoi_grid(seeds, bounding_box=box, z_top=5000.0, layer_thickness=20.0)
    ```
    """
    background = check_points(seeds, name="seeds")
    wells = check_points(well_locations, name="well_locations")
    if len(merge_seeds(wells, minimum_distance=0.0)) != len(wells):
        raise ValidationError("Two wells are at the same place.")

    radii = compute_ring_radii(inner_radius, outer_radius, n_rings)
    rings = np.stack([
        make_radial_seeds(
            well,
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            n_rings=n_rings,
            n_sectors=n_sectors,
            include_center=False,
        )
        for well in wells
    ])
    # The tightest gap between ring points next to the outer ring, and next to a well
    outer_gap = 2.0 * np.pi * radii[-1] / n_sectors
    if len(radii) > 1:
        outer_gap = min(outer_gap, radii[-1] - radii[-2])
    inner_gap = min(2.0 * np.pi * radii[0] / n_sectors, radii[0])

    keep = np.ones(rings.shape[:2], dtype=np.bool_)
    covered = np.zeros(len(background), dtype=np.bool_)
    reach = radii[-1] + 0.5 * outer_gap
    for index, well in enumerate(wells):
        covered |= np.linalg.norm(background - well, axis=1) < reach
        # Later wells give way inside this well's rings, and all wells stay clear of it
        distances = np.linalg.norm(rings - well, axis=2)
        keep[index + 1 :] &= distances[index + 1 :] > reach
        others = np.arange(len(wells)) != index
        keep[others] &= distances[others] > 0.5 * inner_gap

    if bounding_box is not None:
        x_min, x_max, y_min, y_max = check_rectangle(bounding_box)
        low = np.array([x_min, y_min])
        high = np.array([x_max, y_max])
        if not np.all((wells > low) & (wells < high)):
            raise ValidationError("Every well must be inside `bounding_box`.")
        keep &= np.all((rings > low) & (rings < high), axis=2)

    return np.vstack([wells, rings[keep], background[~covered]])


def compute_ring_radii(
    inner_radius: Number, outer_radius: Number, n_rings: Integer
) -> NumberArray[OneDimension]:
    """
    Computes ring radii that grow geometrically.

    :param inner_radius: Radius of the first ring.
    :param outer_radius: Radius of the last ring. Ignored for a single ring.
    :param n_rings: Number of rings.
    :returns: Shape `(n_rings,)` radii.
    :raises ValidationError: If the count or radii are out of range.
    """
    if n_rings < 1:
        raise ValidationError(f"`n_rings` must be at least 1, got {n_rings}.")
    if not inner_radius > 0.0:
        raise ValidationError(f"`inner_radius` must be positive, got {inner_radius}.")
    if n_rings == 1:
        return np.array([inner_radius], dtype=np.float64)
    if not outer_radius > inner_radius:
        raise ValidationError(
            f"`outer_radius` ({outer_radius}) must be larger than `inner_radius` ({inner_radius})."
        )
    return np.geomspace(inner_radius, outer_radius, num=int(n_rings), dtype=np.float64)


def check_points(points: npt.ArrayLike, name: str) -> NumberArray[TwoDimensions]:
    """
    Converts points to a float array and checks its shape.

    :param points: `(n, 2)` array or list of `(x, y)` pairs.
    :param name: What the points are, for the error message.
    :returns: Shape `(n, 2)` float array.
    :raises ValidationError: If the shape is wrong or a value is not finite.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValidationError(f"`{name}` must have shape (N, 2), got {array.shape}.")
    if not np.isfinite(array).all():
        raise ValidationError(f"`{name}` must be finite.")
    return array


def check_rectangle(bounding_box: npt.ArrayLike) -> tuple[float, float, float, float]:
    """
    Checks an `(x_min, x_max, y_min, y_max)` rectangle.

    :param bounding_box: The four numbers.
    :returns: The four numbers as floats.
    :raises ValidationError: If there are not four, or the rectangle is empty.
    """
    values = np.asarray(bounding_box, dtype=np.float64)
    if values.shape != (4,):
        raise ValidationError("`bounding_box` must be `(x_min, x_max, y_min, y_max)`.")
    x_min, x_max, y_min, y_max = values.tolist()
    if not (x_max > x_min and y_max > y_min):
        raise ValidationError(f"Bounding box has zero or negative extent: {values.tolist()}.")
    return x_min, x_max, y_min, y_max


@numba.njit(cache=True)
def select_spaced_points(
    pairs: IntArray[TwoDimensions], n_points: Integer
) -> BooleanArray[OneDimension]:
    """
    Keeps points greedily in index order, dropping each one too close to a kept one.

    :param pairs: Shape `(n_pairs, 2)` pairs of points that are too close, lower index first,
        sorted by that lower index.
    :param n_points: Number of points.
    :returns: Whether each point is kept.
    """
    keep = np.ones(n_points, dtype=np.bool_)
    for pair in range(pairs.shape[0]):
        if keep[pairs[pair, 0]]:
            keep[pairs[pair, 1]] = False
    return keep  # type: ignore[return-value]
