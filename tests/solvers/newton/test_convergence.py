"""Tests for `bores.solvers.newton.convergence`."""

import numpy as np
import pytest

from bores.solvers.newton.convergence import compute_convergence

PORE_VOLUMES = np.array([100.0, 200.0, 50.0, 150.0])


class TestMeasures:
    RESIDUAL = np.array([[1.0, 0.0], [-4.0, 2.0], [0.5, -2.0], [2.5, 0.0]])

    def report(self, tolerance: float = 0.01):
        return compute_convergence(
            residual=self.RESIDUAL,
            pore_volumes=PORE_VOLUMES,
            time_step_size=2.0,
            cnv_tolerance=tolerance,
        )

    def test_cnv_is_the_worst_row_as_a_fraction_of_its_pore_volume(self) -> None:
        # component 0: 2*[1/100, 4/200, 0.5/50, 2.5/150]; component 1: 2*[0, 2/200, 2/50, 0]
        assert self.report().cnv == pytest.approx([2 * 4.0 / 200.0, 2 * 2.0 / 50.0])

    def test_the_worst_row_is_reported(self) -> None:
        assert list(self.report().worst_row) == [1, 2]

    def test_mass_balance_is_the_net_residual_over_the_total_pore_volume(self) -> None:
        # sums: component 0 = 0, component 1 = 0
        assert self.report().mass_balance == pytest.approx([0.0, 0.0], abs=1e-15)
        shifted = compute_convergence(
            residual=self.RESIDUAL + 1.0,
            pore_volumes=PORE_VOLUMES,
            time_step_size=2.0,
            cnv_tolerance=1.0,
        )
        assert shifted.mass_balance == pytest.approx([2.0 * 4.0 / 500.0] * 2)

    def test_the_fraction_over_counts_pore_volume_not_rows(self) -> None:
        # per-row CNV of component 0: 0.02, 0.04, 0.02, 0.0333; over 0.025: rows 1 and 3
        report = self.report(tolerance=0.025)
        assert report.pore_volume_fraction_over[0] == pytest.approx((200.0 + 150.0) / 500.0)

    def test_the_residual_norm_is_the_two_norm(self) -> None:
        assert self.report().residual_norm == pytest.approx(np.linalg.norm(self.RESIDUAL))


class TestNonFiniteResidual:
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_any_nonfinite_entry_marks_the_report_not_finite(self, bad: float) -> None:
        residual = np.ones((4, 2))
        residual[2, 1] = bad
        report = compute_convergence(
            residual=residual, pore_volumes=PORE_VOLUMES, time_step_size=1.0, cnv_tolerance=0.01
        )
        assert not report.finite
        assert np.isnan(report.cnv[1])
        assert report.worst_row[1] == -1

    def test_a_finite_residual_is_finite(self) -> None:
        report = compute_convergence(
            residual=np.ones((4, 2)),
            pore_volumes=PORE_VOLUMES,
            time_step_size=1.0,
            cnv_tolerance=0.01,
        )
        assert report.finite
