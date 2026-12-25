"""Tests for `bores.simulation.runspec.options.newton`."""

import attrs
import pytest

from bores.errors import ValidationError
from bores.simulation.runspec.options.newton import NewtonOptions, upgrade_newton_options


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

    def test_the_default_is_the_compiled_solvers_on_the_block_ilu(self) -> None:
        options = NewtonOptions()
        assert options.get_solver_chain() == ("bicgstab", "gmres")
        assert options.get_preconditioner_chain() == ("block_ilu0",)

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


class TestUpgradeNewtonOptions:
    """Saved options of an earlier version are read as this version's."""

    def test_the_old_names_become_the_current_ones(self) -> None:
        upgraded = upgrade_newton_options({
            "linear_solver": ["lgmres", "direct", "gmres"],
            "linear_preconditioner": "block_ilu",
            "linear_scaling": None,
            "use_compiled_solver": True,
            "reuse_factorization": True,
            "fallback_to_direct": False,
        })
        options = NewtonOptions(**upgraded)
        assert options.linear_solver == ("gmres", "direct")
        assert options.linear_preconditioner == "block_ilu0"
        assert options.linear_scaling is False
        assert options.reuse_preconditioner
        assert options.linear_options.direct.maximum_rows == 0

    def test_current_data_passes_through_unchanged(self) -> None:
        data = {"linear_solver": "gmres", "linear_preconditioner": ("cpr",)}
        assert upgrade_newton_options(data) == data


class TestUpgradeOfRenamedForcingTerm:
    """The switch of the Eisenstat-Walker rule was renamed."""

    def test_a_saved_file_with_the_old_name_still_loads(self) -> None:
        upgraded = upgrade_newton_options({"eisenstat_walker": True})
        assert NewtonOptions(**upgraded).use_eisenstat_walker_forcing is True
