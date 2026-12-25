"""Tests for `bores.solvers.linear.workspace`."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.solvers.linear.workspace import build_linear_workspace
from tests.solvers.linear.factories import make_grid_matrix


class TestBuildLinearWorkspace:
    """The workspace of a block pattern."""

    def test_it_finds_every_diagonal_block(self) -> None:
        matrix = make_grid_matrix(shape=(4, 3, 2), size=3)

        workspace = matrix.make_workspace()

        rows = np.arange(workspace.n_rows)
        np.testing.assert_array_equal(workspace.indices[workspace.diagonal_slots], rows)
        assert workspace.n_unknowns == 3 * 24

    def test_a_row_without_a_diagonal_block_is_refused(self) -> None:
        indptr = np.array([0, 1, 2], dtype=np.int32)
        indices = np.array([1, 0], dtype=np.int32)

        with pytest.raises(ValidationError, match="diagonal blocks"):
            build_linear_workspace(indptr=indptr, indices=indices, size=1)

    def test_the_pattern_is_copied_so_the_workspace_does_not_follow_a_changing_matrix(
        self,
    ) -> None:
        matrix = make_grid_matrix(shape=(3, 3, 1), size=1)
        workspace = matrix.make_workspace()

        matrix.indices[0] = 99

        assert workspace.indices[0] != 99

    def test_it_matches_its_own_pattern_only(self) -> None:
        matrix = make_grid_matrix(shape=(3, 3, 2), size=2)
        other = make_grid_matrix(shape=(3, 3, 3), size=2)
        workspace = matrix.make_workspace()

        assert workspace.matches(indptr=matrix.indptr, indices=matrix.indices)
        assert not workspace.matches(indptr=other.indptr, indices=other.indices)

    def test_a_work_vector_is_the_same_array_every_time(self) -> None:
        workspace = make_grid_matrix(shape=(3, 3, 2), size=3).make_workspace()

        first = workspace.get_vector("r")

        assert first.shape == (workspace.n_unknowns,)
        assert workspace.get_vector("r") is first
        assert workspace.get_vector("s") is not first


class TestThreadsStartedByTheWorkspace:
    """A serial compiled kernel run first in a fresh process must not crash."""

    def test_a_serial_kernel_runs_first_in_a_fresh_process(self) -> None:
        script = textwrap.dedent(
            """
            import numpy as np
            from bores.solvers.linear.preconditioners import jacobi
            from bores.solvers.linear.workspace import build_linear_workspace

            indptr = np.arange(0, 5, dtype=np.int32)
            indices = np.arange(4, dtype=np.int32)
            workspace = build_linear_workspace(indptr=indptr, indices=indices, size=3)
            values = np.tile(2.0 * np.eye(3), (4, 1, 1))
            first = jacobi.invert_range(
                block=workspace.block,
                values=values,
                diagonal_slots=workspace.diagonal_slots,
                inverses=workspace.inverses,
                start=0,
                stop=4,
                pivots=np.zeros(3),
            )
            assert first == -1
            assert abs(workspace.inverses[0, 0, 0] - 0.5) < 1e-14
            """
        )

        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )

        assert done.returncode == 0, done.stderr[-2000:]
