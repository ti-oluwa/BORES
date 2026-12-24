"""Tests for `bores.simulation.runspec.options.newton`."""

import pickle

import attrs
import pytest

from bores.simulation.runspec.options.newton import NewtonOptions
from bores.types import PreconditionerStr


class TestCompiledSolverEnabled:
    """The compiled solver is on for the block ILU with `use_compiled_solver`, and only then."""

    @pytest.mark.parametrize(
        ("use_compiled_solver", "preconditioner", "expected"),
        [
            (True, "block_ilu", True),
            (False, "block_ilu", False),
            (True, "block_jacobi", False),
            (True, None, False),
        ],
    )
    def test_it_follows_the_setting_and_the_preconditioner(
        self, use_compiled_solver: bool, preconditioner: PreconditionerStr | None, expected: bool
    ) -> None:
        options = NewtonOptions(
            use_compiled_solver=use_compiled_solver, linear_preconditioner=preconditioner
        )
        assert options.compiled_solver_enabled is expected

    @pytest.mark.parametrize(
        "changes",
        [{"linear_preconditioner": "cpr"}, {"use_compiled_solver": False}],
    )
    def test_it_is_derived_again_by_evolve_and_update(self, changes: dict) -> None:
        options = NewtonOptions()
        assert options.compiled_solver_enabled
        assert not attrs.evolve(options, **changes).compiled_solver_enabled
        assert not options.update(**changes).compiled_solver_enabled

    def test_it_survives_a_pickle(self) -> None:
        options = NewtonOptions(linear_preconditioner="block_jacobi")
        assert not pickle.loads(pickle.dumps(options)).compiled_solver_enabled

    def test_it_is_not_an_argument(self) -> None:
        with pytest.raises(TypeError):
            NewtonOptions(compiled_solver_enabled=False)  # type: ignore[call-arg]
