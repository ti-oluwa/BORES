"""Tests for `bores.simulation.runspec.options.newton`."""

import attrs
import pytest

from bores.errors import ValidationError
from bores.simulation.runspec.options.newton import NewtonOptions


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
        assert NewtonOptions(linear_solver="gmres").linear_solver == "gmres"

    def test_evolve_and_update_keep_the_names(self) -> None:
        options = NewtonOptions(linear_solver=["bicgstab", "gmres"])
        assert attrs.evolve(options, newton_tolerance=1e-4).linear_solver == ("bicgstab", "gmres")
        assert options.update(newton_tolerance=1e-4).linear_solver == ("bicgstab", "gmres")
        assert options.update(linear_solver=["gmres"]).linear_solver == ("gmres",)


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


class TestLinearSolverChains:
    """The solver and preconditioner settings are names, or ordered chains of them."""

    def test_the_default_is_the_compiled_solvers_on_cpr_then_the_block_ilu(self) -> None:
        options = NewtonOptions()
        assert options.get_solver_chain(preconditioner="cpr") == ("bicgstab", "fgmres", "idrs")
        assert options.get_solver_chain(preconditioner="block_ilu0") == ("gcrot",)
        assert options.get_preconditioner_chain() == ("cpr", "block_ilu0")

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            ("linear_solver", "lgmres"),
            ("linear_solver", ["bicgstab", "bicgstab"]),
            ("linear_solver", ["auto", "gmres"]),
            ("linear_solver", []),
            ("linear_preconditioner", "block_ilu"),
            ("linear_preconditioner", ["cpr", "cpr"]),
            ("linear_preconditioner", None),
            ("linear_scaling", "rows"),
            ("linear_scaling", ("row", "rows")),
        ],
    )
    def test_a_name_that_is_not_one_is_refused_with_the_names(
        self, setting: str, value: object
    ) -> None:
        with pytest.raises(ValidationError):
            NewtonOptions(**{setting: value})  # type: ignore[arg-type]

    def test_direct_must_come_last_in_a_chain(self) -> None:
        with pytest.raises(ValidationError, match="direct"):
            NewtonOptions(linear_solver=["direct", "gmres"])
        assert NewtonOptions(linear_solver=["gmres", "direct"]).linear_solver == (
            "gmres",
            "direct",
        )

    def test_a_set_has_no_order_and_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="order"):
            NewtonOptions(linear_solver={"bicgstab", "gmres"})  # type: ignore[arg-type]


class TestKCycle:
    """A K-cycle changes from one application to the next."""

    @pytest.mark.parametrize("solver", ["auto", "bicgstab", ("fgmres", "gmres")])
    def test_it_is_refused_with_a_solver_that_needs_a_fixed_preconditioner(
        self, solver: str | tuple[str, ...]
    ) -> None:
        with pytest.raises(ValidationError, match="K-cycle"):
            NewtonOptions(
                linear_solver=solver, linear_options={"cpr": {"pressure": {"cycle": "k"}}}
            )

    def test_it_is_accepted_with_a_flexible_solver_and_a_direct_fallback(self) -> None:
        options = NewtonOptions(
            linear_solver=("fgmres", "direct"),
            linear_options={"cpr": {"pressure": {"cycle": "k"}}},
        )

        assert options.linear_options.cpr.pressure.cycle == "k"

    def test_it_is_ignored_for_a_preconditioner_outside_the_chain(self) -> None:
        options = NewtonOptions(linear_options={"amg": {"cycle": "k"}})

        assert options.linear_options.amg.cycle == "k"
