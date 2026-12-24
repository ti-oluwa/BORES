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


class TestLinearSolverNames:
    """The linear solver setting keeps names in an order that can be read again and again."""

    @pytest.mark.parametrize(
        "given",
        [
            ["bicgstab", "gmres"],
            ("bicgstab", "gmres"),
            (name for name in ("bicgstab", "gmres")),
        ],
    )
    def test_any_iterable_is_stored_as_a_tuple(self, given: object) -> None:
        options = NewtonOptions(linear_solver=given)  # type: ignore[arg-type]
        assert options.linear_solver == ("bicgstab", "gmres")
        assert options.linear_solver == ("bicgstab", "gmres")

    def test_a_single_name_stays_a_name(self) -> None:
        assert NewtonOptions(linear_solver="gcrotmk").linear_solver == "gcrotmk"

    def test_evolve_and_update_keep_the_names(self) -> None:
        options = NewtonOptions(linear_solver=["bicgstab", "gmres"])
        assert attrs.evolve(options, newton_tolerance=1e-4).linear_solver == ("bicgstab", "gmres")
        assert options.update(newton_tolerance=1e-4).linear_solver == ("bicgstab", "gmres")
        assert options.update(linear_solver=["lgmres"]).linear_solver == ("lgmres",)


class TestStrictWellNewtonIterations:
    """How many Newton iterations of a step solve the wells strictly."""

    @pytest.mark.parametrize("value", [0, 6, 100])
    def test_a_whole_number_of_iterations_is_accepted(self, value: int) -> None:
        assert (
            NewtonOptions(strict_well_newton_iterations=value).strict_well_newton_iterations
            == value
        )

    def test_a_negative_number_is_refused(self) -> None:
        with pytest.raises(ValueError, match="strict_well_newton_iterations"):
            NewtonOptions(strict_well_newton_iterations=-1)
