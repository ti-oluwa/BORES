"""
Convergence measures of a Newton iterate.

The residual of the implicit system is already scaled by the inverse reference density of each
component, so a residual entry is a volume per day. Two measures of it, per component:

    CNV[c] = dt * max over rows of |R[i, c]| / PV[i]       the worst cell, as a pore volume fraction
    MB[c]  = dt * |sum over rows of R[i, c]| / sum PV      the mass balance over the whole model

`PV` is the reference pore volume of a row. Both are dimensionless. CNV says no cell is far
from balance, MB that nothing is being created or lost overall. A run accepts an iterate when
both are small, or, relaxed, when CNV is small except in a small fraction of the pore volume.

The loop is serial, so the result does not depend on the number of threads.

References:


The CNV and MB measures are the pore-volume-scaled largest residual and the material balance error
of the model, in common use for fully implicit simulators. No single source is cited (to verify
whether one should be).
"""

import typing

import numba
import numpy as np

from bores.types import Boolean, FloatArray, IntArray, Number, OneDimension, TwoDimensions

__all__ = ["ConvergenceReport", "compute_convergence"]


class ConvergenceReport(typing.NamedTuple):
    """The measures of one iterate, one entry per component unless noted."""

    cnv: FloatArray[OneDimension]
    """Largest `dt * |R| / PV` over the rows."""

    mass_balance: FloatArray[OneDimension]
    """`dt * |sum R| / sum PV`."""

    worst_row: IntArray[OneDimension]
    """Row where `cnv` is largest, -1 where the residual is not finite."""

    pore_volume_fraction_over: FloatArray[OneDimension]
    """Fraction of the pore volume in rows whose `dt * |R| / PV` exceeds the tolerance."""

    residual_norm: Number
    """Two-norm of the scaled residual, for reporting."""

    finite: Boolean
    """Whether every entry of the residual is finite."""


def compute_convergence(
    *,
    residual: FloatArray[TwoDimensions],
    pore_volumes: FloatArray[OneDimension],
    time_step_size: Number,
    cnv_tolerance: Number,
) -> ConvergenceReport:
    """
    Measures how far an iterate is from balance.

    :param residual: Shape `(n_rows, n_components)` scaled residual, `LinearSystem.residual`.
    :param pore_volumes: Shape `(n_rows,)` reference pore volume of each row.
    :param time_step_size: The step size `dt`.
    :param cnv_tolerance: The `CNV` above which a row counts toward `pore_volume_fraction_over`.
    :returns: The report. If any residual entry is not finite, `finite` is false and the other
        measures are `NaN` where they depend on it.
    """
    n_components = residual.shape[1]
    cnv = np.zeros(n_components)
    mass_balance = np.zeros(n_components)
    worst_row = np.zeros(n_components, dtype=np.int64)
    fraction_over = np.zeros(n_components)
    norm, finite = measure_residual(
        residual=residual,
        pore_volumes=pore_volumes,
        time_step_size=time_step_size,
        cnv_tolerance=cnv_tolerance,
        out_cnv=cnv,
        out_mass_balance=mass_balance,
        out_worst_row=worst_row,
        out_fraction_over=fraction_over,
    )
    return ConvergenceReport(
        cnv=cnv,
        mass_balance=mass_balance,
        worst_row=worst_row,
        pore_volume_fraction_over=fraction_over,
        residual_norm=norm,
        finite=finite,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def measure_residual(
    *,
    residual: FloatArray[TwoDimensions],
    pore_volumes: FloatArray[OneDimension],
    time_step_size: Number,
    cnv_tolerance: Number,
    out_cnv: FloatArray[OneDimension],
    out_mass_balance: FloatArray[OneDimension],
    out_worst_row: IntArray[OneDimension],
    out_fraction_over: FloatArray[OneDimension],
) -> tuple[Number, Boolean]:
    """
    Fills the per-component measures and returns the residual's two-norm and whether it is finite.

    :param residual: Shape `(n_rows, n_components)` scaled residual.
    :param pore_volumes: Shape `(n_rows,)` reference pore volume of each row.
    :param time_step_size: The step size.
    :param cnv_tolerance: The `CNV` above which a row counts as over.
    :param out_cnv: Shape `(n_components,)`, written.
    :param out_mass_balance: Shape `(n_components,)`, written.
    :param out_worst_row: Shape `(n_components,)`, written.
    :param out_fraction_over: Shape `(n_components,)`, written.
    :returns: `(two-norm, finite)`.
    """
    n_rows, n_components = residual.shape
    total_pore_volume = 0.0
    for row in range(n_rows):
        total_pore_volume += pore_volumes[row]

    if not total_pore_volume > 0.0:
        raise ValueError("The pore volumes must have a positive sum.")

    squares = 0.0
    finite = True
    for component in range(n_components):
        worst = 0.0
        worst_row = 0
        total = 0.0
        over = 0.0
        for row in range(n_rows):
            value = residual[row, component]
            if not np.isfinite(value):
                finite = False
                worst = np.nan
                worst_row = -1
                break

            squares += value * value
            total += value
            measure = time_step_size * abs(value) / pore_volumes[row]
            if measure > worst:
                worst = measure
                worst_row = row
            if measure > cnv_tolerance:
                over += pore_volumes[row]

        if worst_row < 0 and not finite:
            out_cnv[component] = np.nan
            out_mass_balance[component] = np.nan
            out_worst_row[component] = -1
            out_fraction_over[component] = np.nan
            continue

        out_cnv[component] = worst
        out_mass_balance[component] = time_step_size * abs(total) / total_pore_volume
        out_worst_row[component] = worst_row
        out_fraction_over[component] = over / total_pore_volume
    return np.sqrt(squares) if finite else np.nan, finite
