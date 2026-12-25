"""Tests for `bores.solvers.linear.checks`."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.solvers.linear import checks
from bores.solvers.linear.preconditioners.data import get_preconditioner_parameters
from bores.solvers.linear.solvers.bicgstab import get_bicgstab_parameters
from tests.solvers.linear.factories import make_grid_matrix, make_right_hand_side


def make_arguments(*, shape: tuple[int, int, int] = (4, 3, 2), size: int = 3) -> dict:
    """The arguments of a correct call."""
    matrix = make_grid_matrix(shape=shape, size=size, seed=1)
    workspace = matrix.make_workspace()
    return {
        "workspace": workspace,
        "indptr": workspace.indptr,
        "indices": workspace.indices,
        "values": matrix.values,
        "rhs": make_right_hand_side(matrix=matrix),
        "tolerance": 1e-8,
        "maximum_iterations": 50,
        "solver": get_bicgstab_parameters(),
        "preconditioner": get_preconditioner_parameters(),
    }


class TestCheckSolveArguments:
    """Each argument that does not fit is named."""

    def test_correct_arguments_pass(self) -> None:
        checks.check_solve_arguments(**make_arguments())

    @pytest.mark.parametrize(
        ("name", "change"),
        [
            ("indptr", lambda a: a["indptr"][:-1]),
            ("indptr", lambda a: a["indptr"].astype(np.int64)),
            ("indices", lambda a: a["indices"][:-1]),
            ("indices", lambda a: a["indices"].astype(np.int64)),
            ("values", lambda a: a["values"][:-1]),
            ("values", lambda a: a["values"].astype(np.float32)),
            ("values", lambda a: np.asfortranarray(a["values"])),
            ("rhs", lambda a: a["rhs"][:-1]),
            ("rhs", lambda a: np.repeat(a["rhs"], 2)[::2]),
            ("tolerance", lambda a: 0.0),
            ("tolerance", lambda a: float("nan")),
            ("tolerance", lambda a: float("inf")),
            ("maximum_iterations", lambda a: 0),
            ("solver", lambda a: "bicgstab"),
            ("preconditioner", lambda a: "cpr"),
        ],
    )
    def test_a_wrong_argument_raises_and_names_itself(self, name: str, change: object) -> None:
        arguments = make_arguments()
        arguments[name] = change(arguments)  # type: ignore[operator]

        with pytest.raises(ValidationError, match=f"`{name}`"):
            checks.check_solve_arguments(**arguments)

    def test_a_workspace_of_another_pattern_is_refused(self) -> None:
        arguments = make_arguments()
        other = make_arguments(shape=(5, 3, 2))
        arguments["indptr"] = other["indptr"]

        with pytest.raises(ValidationError, match="indptr"):
            checks.check_solve_arguments(**arguments)

    def test_a_pressure_position_outside_the_block_is_refused(self) -> None:
        arguments = make_arguments(size=2)
        arguments["preconditioner"] = get_preconditioner_parameters(pressure_index=2)

        with pytest.raises(ValidationError, match="pressure_index"):
            checks.check_solve_arguments(**arguments)

    def test_the_number_of_comparisons_does_not_depend_on_the_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        original = checks.check_array

        def counted(**arguments: object) -> None:
            calls.append(str(arguments["name"]))
            original(**arguments)  # type: ignore[arg-type]

        monkeypatch.setattr(checks, "check_array", counted)
        small = make_arguments(shape=(3, 3, 2))
        large = make_arguments(shape=(12, 12, 6))

        checks.check_solve_arguments(**small)
        count = len(calls)
        checks.check_solve_arguments(**large)

        assert count == 4
        assert len(calls) == 2 * count
