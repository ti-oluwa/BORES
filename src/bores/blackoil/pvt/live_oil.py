"""
Per-`Rs` undersaturated branches for live oil (`PVTO` / `PVCO`) and reciprocal (`1/B`) interpolation.

Keeps one undersaturated branch per `Rs` node, all on a common pressure grid. For oil with an `Rs`
between two nodes `PVTTable` blends the two bounding branches linearly in `Rs`, each read as far
above its own bubble point as the oil is above its own
(`bores.blackoil.interpolation.evaluate_anchored_point`), so the blend meets the saturated curve at
the bubble point.

References:
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.

Behaviour followed: the undersaturated branches of a `PVTO`/`PVCO` table are interpolated in the
reciprocal formation volume factor `1/B`, and oil whose `Rs` lies between two nodes takes a linear
blend, in `Rs`, of the two bounding branches. The blend at equal distance above the bubble point is
our own design: at equal pressure the property would jump where a cell changes regime. Viscosity follows from `1/B` and
`1/(B·μ)`, each interpolated linearly between rows (and between `Rs` nodes, and for a wet gas
between `Rv` nodes and pressure groups), `μ` being their ratio (`compose_quotient_viscosity`,
`interpolate_fvf_viscosity`). This is how the deck keywords document their tables to be used. No
published paper is cited for it.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.constants import c

__all__ = [
    "build_live_oil_branch_tables",
    "compose_quotient_viscosity",
    "evaluate_interpolator",
    "interpolate_fvf_viscosity",
    "invert_interpolators",
    "linear_extrapolate",
]


def linear_extrapolate(
    x: npt.NDArray[np.floating],
    xp: npt.NDArray[np.floating],
    fp: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """
    Returns piecewise-linear interpolation of `(xp, fp)` at *x*, extrapolating linearly beyond both ends.

    Unlike `np.interp`, which holds the end values constant, the end segments' slopes are extended.
    This is the behaviour outside a branch's tabulated pressures.

    :param x: Query points.
    :param xp: Strictly increasing knots, at least two.
    :param fp: Values at the knots.
    :returns: Interpolated values, float64.
    """
    x = np.asarray(x, dtype=np.float64)
    xp = np.asarray(xp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    result = np.interp(x, xp, fp)
    if len(xp) < 2:
        return result

    below = x < xp[0]
    if np.any(below):
        result[below] = fp[0] + (fp[1] - fp[0]) / (xp[1] - xp[0]) * (x[below] - xp[0])

    above = x > xp[-1]
    if np.any(above):
        result[above] = fp[-1] + (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]) * (x[above] - xp[-1])
    return result


def build_live_oil_branch_tables(
    rs_nodes: npt.NDArray[np.floating],
    group_pressures: typing.Sequence[npt.NDArray[np.floating]],
    group_fvf: typing.Sequence[npt.NDArray[np.floating]],
    group_viscosity: typing.Sequence[npt.NDArray[np.floating]],
    pressures: npt.NDArray[np.floating],
    *,
    floor_fraction: float | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """
    Evaluates every Rs group's branch on a common pressure grid and builds the saturated envelope.

    Each group is one Rs node: rows of `(P, Bo, μo)` whose first row is the saturated (bubble-point)
    state and whose later rows are the undersaturated branch at that Rs.

    - **Branch tables** `(n_p, n_rs)`: group `k`'s `Bo` / `μo` at every grid pressure, between its
      rows by the same rule and linearly extrapolated beyond them, below its bubble point as well. Extrapolated values are floored at
      `floor_fraction` of the group's smallest tabulated value so a far extrapolation cannot go
      non-positive.
    - **Saturated envelope** `(n_p,)`: `Bo`, `μo` and `Rs` along the bubble curve, interpolated
      across the `(Pb, saturated value)` nodes for `P <= Pb_max`, by the rule that interpolates
      `1/B` and `1/(B·μ)` linearly (`interpolate_fvf_viscosity`; `Rs` linearly). Above the highest bubble
      point there are no saturated states, so the envelope continues on the highest-Rs group's branch
      (Rs held at its maximum).

    :param rs_nodes: Strictly increasing Rs value of each group.
    :param group_pressures: Per-group pressures, each strictly increasing; the first is `Pb`.
    :param group_fvf: Per-group `Bo` at those pressures.
    :param group_viscosity: Per-group `μo` at those pressures.
    :param pressures: Common pressure grid, strictly increasing.
    :returns: `(envelope_fvf, envelope_viscosity, envelope_rs, branch_fvf, branch_viscosity)`.
    """
    if floor_fraction is None:
        floor_fraction = c.LIVE_OIL_FLOOR_FRACTION

    rs_nodes = np.asarray(rs_nodes, dtype=np.float64)
    pressures = np.asarray(pressures, dtype=np.float64)
    n_p, n_rs = len(pressures), len(rs_nodes)

    branch_fvf = np.empty((n_p, n_rs))
    branch_viscosity = np.empty((n_p, n_rs))
    for k in range(n_rs):
        oil_fvf = np.asarray(group_fvf[k], dtype=np.float64)
        viscosity = np.asarray(group_viscosity[k], dtype=np.float64)
        branch_fvf[:, k], branch_viscosity[:, k] = interpolate_fvf_viscosity(
            pressures,
            group_pressures[k],
            oil_fvf,
            viscosity,
            floor_fraction=floor_fraction,  # type: ignore[arg-type]
        )

    bubble_points = np.array([
        np.asarray(pressure, dtype=np.float64)[0] for pressure in group_pressures
    ])
    saturated_fvf = np.array([np.asarray(fvf, dtype=np.float64)[0] for fvf in group_fvf])
    saturated_viscosity = np.array([
        np.asarray(viscosity, dtype=np.float64)[0] for viscosity in group_viscosity
    ])

    on_envelope = pressures <= bubble_points[-1]
    curve_fvf, curve_viscosity = interpolate_fvf_viscosity(
        pressures,
        bubble_points,
        saturated_fvf,
        saturated_viscosity,
        floor_fraction=floor_fraction,  # type: ignore[arg-type]
    )
    envelope_fvf = np.where(on_envelope, curve_fvf, branch_fvf[:, -1])
    envelope_viscosity = np.where(on_envelope, curve_viscosity, branch_viscosity[:, -1])
    envelope_rs = np.interp(pressures, bubble_points, rs_nodes)
    return envelope_fvf, envelope_viscosity, envelope_rs, branch_fvf, branch_viscosity


def evaluate_interpolator(interpolator: typing.Any, *args: typing.Any) -> typing.Any:
    """Calls `interpolator.ev(*args)` (a `RectBivariateSpline`) or `interpolator(*args)` otherwise."""
    return interpolator.ev(*args) if hasattr(interpolator, "ev") else interpolator(*args)


def invert_interpolators(
    inverse_value: typing.Any, inverse_derivative: typing.Any
) -> tuple[typing.Callable[..., typing.Any], typing.Callable[..., typing.Any]]:
    """
    Builds interpolators of `B` and `∂B/∂P` from interpolators of `1/B` and `∂(1/B)/∂P`.

    A formation volume factor is smoother in `1/B` than in `B` (ideal-gas `Bg ∝ 1/P`, so `1/Bg` is
    linear in `P`), which is why deck tables are interpolated in `1/B`. With `g = 1/B`:
    `B = 1/g` and `∂B/∂P = -g'/g²`.

    :param inverse_value: Interpolator of `1/B` (`.ev` or callable).
    :param inverse_derivative: Interpolator of `∂(1/B)/∂P`, same arguments.
    :returns: `(value, derivative)` callables taking the same arguments as the inputs.
    """

    def value(*args: typing.Any) -> typing.Any:
        return 1.0 / evaluate_interpolator(inverse_value, *args)

    def derivative(*args: typing.Any) -> typing.Any:
        inverse = evaluate_interpolator(inverse_value, *args)
        # Some derivative interpolators flatten their inputs; give the slope the value's shape
        slope = np.reshape(evaluate_interpolator(inverse_derivative, *args), np.shape(inverse))
        return -slope / (inverse * inverse)

    return value, derivative


def compose_quotient_viscosity(
    *,
    interpolants: dict[str, typing.Any],
    derivatives: dict[str, typing.Any],
    third_derivatives: dict[str, typing.Any],
    name: str,
    inverse_fvf: str,
    inverse_product: str,
) -> None:
    """
    Registers the viscosity read from two linear tables, `1/B` and `1/(B·μ)`, as their quotient.

    The tables of an oil or gas are read between rows by interpolating `g = 1/B` and
    `h = 1/(B·μ)` linearly, so `μ = g/h` follows. Its slopes are those of a quotient,
    `(g' - μ·h') / h`, along pressure and, for an undersaturated table, along `Rs` or `Rv`.
    The two inputs are removed from the registries, and the result carries the `1/(B·μ)` table
    marked `quotient` as `.table` for the compiled evaluation (`pvt.fused`).

    :param interpolants: Value interpolators by name, holding `inverse_fvf` and `inverse_product`.
    :param derivatives: Their `∂/∂P` interpolators.
    :param third_derivatives: Their slopes along the third axis, filled for an undersaturated name.
    :param name: The viscosity's name, registered here.
    :param inverse_fvf: Name of the `1/B` interpolators.
    :param inverse_product: Name of the `1/(B·μ)` interpolators.
    """
    g = interpolants.pop(inverse_fvf)
    h = interpolants.pop(inverse_product)
    g_slope = derivatives.pop(inverse_fvf)
    h_slope = derivatives.pop(inverse_product)

    def value(*args: typing.Any) -> typing.Any:
        return evaluate_interpolator(g, *args) / evaluate_interpolator(h, *args)

    def slope_of(g_slope: typing.Any, h_slope: typing.Any) -> typing.Callable[..., typing.Any]:
        def slope(*args: typing.Any) -> typing.Any:
            inverse = evaluate_interpolator(g, *args)
            product = evaluate_interpolator(h, *args)
            mu = inverse / product
            shape = np.shape(inverse)
            return (
                np.reshape(evaluate_interpolator(g_slope, *args), shape)
                - mu * np.reshape(evaluate_interpolator(h_slope, *args), shape)
            ) / product

        return slope

    table = getattr(h, "table", None)
    if table is not None:
        value.table = table._replace(quotient=True)  # type: ignore[attr-defined]
    interpolants[name] = value
    derivatives[name] = slope_of(g_slope, h_slope)
    if inverse_fvf in third_derivatives:
        third_derivatives[name] = slope_of(
            third_derivatives.pop(inverse_fvf), third_derivatives.pop(inverse_product)
        )


def interpolate_fvf_viscosity(
    x: npt.NDArray[np.floating],
    xp: npt.NDArray[np.floating],
    fvf: npt.NDArray[np.floating],
    viscosity: npt.NDArray[np.floating],
    *,
    floor_fraction: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Reads a row set's formation volume factor and viscosity at *x*, between its rows by the rule
    that interpolates `1/B` and `1/(B·μ)` linearly, and beyond them by their end slopes.

    Beyond the first and last row `B` and `μ` continue their end slopes (`linear_extrapolate`),
    floored at `floor_fraction` of the row set's smallest value so that a far extrapolation stays
    positive.

    :param x: Query points.
    :param xp: Strictly increasing row coordinates, at least two.
    :param fvf: `B` at the rows.
    :param viscosity: `μ` at the rows.
    :param floor_fraction: Fraction of the smallest row value that bounds the extrapolation.
    :returns: `B` and `μ` at *x*, float64.
    """
    x = np.asarray(x, dtype=np.float64)
    xp = np.asarray(xp, dtype=np.float64)
    fvf = np.asarray(fvf, dtype=np.float64)
    viscosity = np.asarray(viscosity, dtype=np.float64)
    inverse_fvf = np.interp(x, xp, 1.0 / fvf)
    inverse_product = np.interp(x, xp, 1.0 / (fvf * viscosity))
    inside = (x >= xp[0]) & (x <= xp[-1])
    out_fvf = np.where(inside, 1.0 / inverse_fvf, linear_extrapolate(x, xp, fvf))
    out_viscosity = np.where(
        inside, inverse_fvf / inverse_product, linear_extrapolate(x, xp, viscosity)
    )
    return (
        np.maximum(out_fvf, floor_fraction * fvf.min()),
        np.maximum(out_viscosity, floor_fraction * viscosity.min()),
    )
