"""
Tests for an aquifer's low-rank border through `bores.solvers.linear.system.solve_linear_system`.

The reference of every solve here is a dense solve of the Jacobian with the aquifers' coupling
written as the dense block of entries (`build_coupling_matrix`), which shares no code with the
low-rank terms the compiled solve carries.
"""

import typing

import attrs
import numpy as np
import pytest
from scipy import sparse

from bores.reservoir.boundary.aquifers import FetkovichAquifer
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.assembly.boundary import get_aquifer_low_rank
from bores.solvers.assembly.wells import get_cross_entries
from bores.solvers.linear import merge
from bores.solvers.linear import system as linear_system
from bores.solvers.linear.border import Border, LowRankTerm, build_border
from bores.solvers.linear.merge import build_merged_blocks
from bores.solvers.linear.system import (
    LinearSolveResult,
    build_aquifer_border,
    build_coupling_matrix,
    build_jacobian_matrix,
    build_system_matrices,
    solve_linear_system,
)
from bores.solvers.workspace import SolverWorkspace
from bores.types import NumberArray
from tests.solvers.assembly.test_assembly import dense_jacobian
from tests.solvers.factories import (
    AQUIFER_MODELS,
    make_aquifer,
    make_bounded_case,
    make_case_with_wells,
)
from tests.solvers.linear.test_system import assert_same_update

STRONG_AQUIFER = FetkovichAquifer(
    initial_pressure=9000.0,
    aquifer_productivity_index=5000.0,
    initial_aquifer_water_volume=1e9,
    aquifer_compressibility=3e-6,
)
"""An aquifer whose coupling moves the update of a step by a third."""

TIME_STEP = 2.0
SOLVERS = pytest.mark.parametrize("solver", ["bicgstab", "gmres"])
PRECONDITIONERS = pytest.mark.parametrize("preconditioner", ["block_ilu0", "cpr"])


def make_assembled(*, case: str = "three_phase", sides: tuple[str, ...] = ("west", "east")):
    """
    A case with a strong aquifer on each of `sides` (each at a pressure of its own), assembled.

    :param case: The tiny case.
    :param sides: The sides of the grid that have an aquifer.
    :returns: The solver workspace.
    """
    aquifers = {
        side: attrs.evolve(
            STRONG_AQUIFER, initial_pressure=STRONG_AQUIFER.initial_pressure + 100.0 * index
        )
        for index, side in enumerate(sides)
    }
    _, workspace = make_bounded_case(name=case, sides=aquifers)
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=TIME_STEP, time=TIME_STEP)
    return workspace


def make_assembled_with_wells(
    *,
    name: str = "layered_five_spot",
    west: str = "fetkovich",
    controls: dict[str, float] | None = None,
    spread: bool = True,
) -> SolverWorkspace:
    """
    A case with its wells and an aquifer on its west and east sides, assembled at an iterate
    that is away from the corners of the relative permeability curves.

    :param name: The tiny case.
    :param west: The model of the west aquifer. The east one is a Fetkovich aquifer.
    :param controls: Keyword arguments of `make_bounded_case` that hold the wells.
    :param spread: Whether the saturations are moved over the table first.
    :returns: The solver workspace.
    """
    sides = {
        "west": make_aquifer(model=west, initial_pressure=9000.0),
        "east": make_aquifer(model="fetkovich", initial_pressure=9100.0),
    }
    _, workspace = make_bounded_case(name=name, sides=sides, with_wells=True, **(controls or {}))
    if spread:
        x = workspace.state.x
        x[:, 1] = 0.25 + 0.5 * np.random.default_rng(3).random(x.shape[0])
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=TIME_STEP, time=TIME_STEP)
    return workspace


def solve_densely(*, workspace: SolverWorkspace, coupled: bool = True) -> NumberArray:
    """
    The update of the system with the aquifers' coupling as dense entries.

    :param workspace: The assembled workspace.
    :param coupled: Whether the aquifers' coupling is in the matrix.
    :returns: The update, one row for each cell and one column for each unknown.
    """
    matrix = dense_jacobian(workspace)
    if coupled:
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None
        matrix = matrix + coupling.toarray()
    update = np.linalg.solve(matrix, -workspace.system.residual.ravel())
    return update.reshape(workspace.system.update.shape)


def iterative_options(*, solver: str, preconditioner: str) -> NewtonOptions:
    """Options for an iterative solve that may not fall back to the direct one."""
    return NewtonOptions(
        linear_solver=solver,
        linear_preconditioner=preconditioner,
        linear_tolerance=1e-12,
        maximum_linear_iterations=500,
        linear_options={"direct": {"maximum_rows": 0}},
    )


def solve(
    *, workspace: SolverWorkspace, options: NewtonOptions
) -> tuple[NumberArray, LinearSolveResult]:
    """Solves the workspace's system and returns a copy of the update and the result."""
    workspace.system.update[:] = 0.0
    result = solve_linear_system(workspace=workspace, newton_options=options)
    return workspace.system.update.copy(), result


@pytest.fixture
def borders(monkeypatch: pytest.MonkeyPatch) -> list[Border]:
    """Every border the solve builds, in order."""
    built: list[Border] = []
    original = linear_system.build_border

    def record(**arguments: typing.Any) -> Border:
        border = original(**arguments)
        built.append(border)
        return border

    monkeypatch.setattr(linear_system, "build_border", record)
    return built


class TestAquiferCouplingMatters:
    """The cases below are ones where leaving the aquifer out gives another update."""

    def test_the_update_without_the_coupling_is_another_one(self) -> None:
        workspace = make_assembled()
        with_coupling = solve_densely(workspace=workspace)
        without = solve_densely(workspace=workspace, coupled=False)
        difference = np.linalg.norm(with_coupling - without)
        assert difference > 0.1 * np.linalg.norm(with_coupling)

    def test_the_solve_carries_a_term_for_each_aquifer(self) -> None:
        terms = get_aquifer_low_rank(workspace=make_assembled())
        assert terms is not None
        assert terms.size == 2


class TestSolveWithBorder:
    """The compiled solve of a system with a border is the dense solve."""

    @pytest.mark.parametrize("sides", [("west",), ("west", "east")], ids=["one", "two"])
    @SOLVERS
    @PRECONDITIONERS
    def test_the_update_is_the_dense_solve(
        self, sides: tuple[str, ...], solver: str, preconditioner: str, borders: list[Border]
    ) -> None:
        workspace = make_assembled(sides=sides)
        expected = solve_densely(workspace=workspace)

        update, result = solve(
            workspace=workspace,
            options=iterative_options(solver=solver, preconditioner=preconditioner),
        )

        assert len(borders) == 1
        assert borders[0].rate_derivatives.shape[0] == len(sides)
        assert borders[0].y_rows.shape[0] == len(sides)
        assert_same_update(update, expected, rtol=1e-6)
        assert result.iterations > 0

    def test_the_direct_solve_is_the_dense_solve(self) -> None:
        workspace = make_assembled()
        expected = solve_densely(workspace=workspace)
        update, _ = solve(workspace=workspace, options=NewtonOptions(linear_solver="direct"))
        assert_same_update(update, expected, rtol=1e-6)

    @SOLVERS
    @PRECONDITIONERS
    def test_the_border_gives_what_the_merged_matrix_gives(
        self, solver: str, preconditioner: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = make_assembled()
        options = iterative_options(solver=solver, preconditioner=preconditioner)
        bordered, _ = solve(workspace=workspace, options=options)

        monkeypatch.setattr(linear_system, "get_aquifer_low_rank", lambda **_: None)
        merged, _ = solve(workspace=workspace, options=options)

        assert_same_update(bordered, merged, rtol=1e-6)

    @pytest.mark.parametrize("scaling", [False, "row", ("row", "column")])
    def test_a_scaled_system_is_solved_as_the_dense_one(self, scaling: object) -> None:
        workspace = make_assembled()
        expected = solve_densely(workspace=workspace)
        options = attrs.evolve(
            iterative_options(solver="bicgstab", preconditioner="block_ilu0"),
            linear_scaling=scaling,
        )
        update, _ = solve(workspace=workspace, options=options)
        assert_same_update(update, expected, rtol=1e-6)


SWAPPED_CONTROLS = {"producer_rate": 300.0, "injector_bhp": 4300.0}
"""A producer held to a liquid rate and an injector to a bottom-hole pressure."""


class TestAquiferNextToWells:
    """The cross entries of a well through its bottom-hole pressure are in the solved system."""

    def test_the_cross_entries_of_the_injector_join_cells_of_the_west_aquifer(self) -> None:
        workspace = make_assembled_with_wells()
        terms = get_aquifer_low_rank(workspace=workspace)
        assert terms is not None and workspace.wells is not None
        n_variables = workspace.state.x.shape[1]
        rows, columns, values = get_cross_entries(terms=workspace.wells)
        aquifer_rows = set((terms.v_rows // n_variables).tolist())
        joined = [
            (row, column)
            for row, column, value in zip(
                rows // n_variables, columns // n_variables, values, strict=True
            )
            if row != column and row in aquifer_rows and column in aquifer_rows and value != 0.0
        ]
        assert joined

    @pytest.mark.parametrize("controls", [None, SWAPPED_CONTROLS], ids=["deck", "swapped"])
    def test_leaving_the_cross_entries_out_gives_another_update(
        self, controls: dict[str, float] | None
    ) -> None:
        workspace = make_assembled_with_wells(controls=controls)
        with_wells = solve_densely(workspace=workspace)
        aquifers_only = np.linalg.solve(
            dense_jacobian(workspace)
            + build_coupling_matrix(workspace=workspace).toarray()  # type: ignore[union-attr]
            - self.wells_cross_entries(workspace=workspace),
            -workspace.system.residual.ravel(),
        ).reshape(with_wells.shape)
        assert np.linalg.norm(with_wells - aquifers_only) > 1e-3 * np.linalg.norm(with_wells)

    @staticmethod
    def wells_cross_entries(*, workspace: SolverWorkspace) -> NumberArray:
        """The wells' cross entries as a dense matrix."""
        assert workspace.wells is not None
        size = workspace.system.update.size
        rows, columns, values = get_cross_entries(terms=workspace.wells)
        dense = np.zeros((size, size))
        np.add.at(dense, (rows, columns), values)
        return dense

    @pytest.mark.parametrize("controls", [None, SWAPPED_CONTROLS], ids=["deck", "swapped"])
    @SOLVERS
    @PRECONDITIONERS
    def test_the_update_is_the_dense_solve(
        self, controls: dict[str, float] | None, solver: str, preconditioner: str
    ) -> None:
        workspace = make_assembled_with_wells(controls=controls)
        expected = solve_densely(workspace=workspace)
        update, result = solve(
            workspace=workspace,
            options=iterative_options(solver=solver, preconditioner=preconditioner),
        )
        assert_same_update(update, expected, rtol=1e-6)
        assert result.iterations > 0

    @pytest.mark.parametrize("model", AQUIFER_MODELS)
    @SOLVERS
    @PRECONDITIONERS
    def test_every_aquifer_model_gives_the_dense_solve(
        self, model: str, solver: str, preconditioner: str, borders: list[Border]
    ) -> None:
        workspace = make_assembled_with_wells(west=model)
        expected = solve_densely(workspace=workspace)
        update, _ = solve(
            workspace=workspace,
            options=iterative_options(solver=solver, preconditioner=preconditioner),
        )
        assert len(borders) == 1
        assert borders[0].rate_derivatives.shape[0] == 2
        assert_same_update(update, expected, rtol=1e-6)

    @pytest.mark.parametrize("model", AQUIFER_MODELS)
    def test_the_direct_solve_of_every_model_is_the_dense_solve(self, model: str) -> None:
        workspace = make_assembled_with_wells(west=model)
        expected = solve_densely(workspace=workspace)
        update, _ = solve(workspace=workspace, options=NewtonOptions(linear_solver="direct"))
        assert_same_update(update, expected, rtol=1e-6)

    @SOLVERS
    @PRECONDITIONERS
    def test_wells_under_a_group_limit_give_the_dense_solve(
        self, solver: str, preconditioner: str
    ) -> None:
        workspace = make_assembled_with_wells(name="three_phase_group_target", spread=False)
        expected = solve_densely(workspace=workspace)
        update, _ = solve(
            workspace=workspace,
            options=iterative_options(solver=solver, preconditioner=preconditioner),
        )
        assert_same_update(update, expected, rtol=1e-6)


class TestBorderThatCannotBeCorrected:
    """A border without its Woodbury correction still gives the same solution."""

    @SOLVERS
    @PRECONDITIONERS
    def test_a_border_too_large_to_correct_is_applied_in_the_product_alone(
        self, solver: str, preconditioner: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = make_assembled()
        expected = solve_densely(workspace=workspace)
        options = iterative_options(solver=solver, preconditioner=preconditioner)
        corrected, corrected_result = solve(workspace=workspace, options=options)

        built: list[Border] = []
        original = linear_system.build_border

        def without_room(**arguments: typing.Any) -> Border:
            border = original(**arguments, maximum_entries=1)
            built.append(border)
            return border

        monkeypatch.setattr(linear_system, "build_border", without_room)
        update, result = solve(workspace=workspace, options=options)

        assert built and all(border.y_rows.shape[0] == 0 for border in built)
        assert_same_update(corrected, expected, rtol=1e-6)
        assert_same_update(update, expected, rtol=1e-6)
        assert result.iterations <= 2 * corrected_result.iterations + 10

    @SOLVERS
    def test_a_singular_schur_complement_leaves_the_preconditioner_uncorrected(
        self, solver: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = make_assembled(sides=("west",))
        options = iterative_options(solver=solver, preconditioner="block_ilu0")
        original = linear_system.build_border
        terms: list[LowRankTerm] = []
        built: list[Border] = []

        def singular(*, term: LowRankTerm, **arguments: typing.Any) -> Border:
            # The rate that makes `1 / Λ + V^T M^-1 U` vanish for this preconditioner
            probe = original(term=term, **arguments)
            projected = float((term.v.T @ probe.y_rows.T)[0, 0])
            changed = term._replace(rate_derivatives=np.array([-1.0 / projected]))
            terms.append(changed)
            border = original(term=changed, **arguments)
            built.append(border)
            return border

        monkeypatch.setattr(linear_system, "build_border", singular)
        update, _ = solve(workspace=workspace, options=options)

        assert built and all(border.y_rows.shape[0] == 0 for border in built)
        # The matrix solved has the rate the border was made with
        expected = np.linalg.solve(
            self.dense_with_rate(workspace=workspace, rate=terms[-1].rate_derivatives),
            -workspace.system.residual.ravel(),
        ).reshape(update.shape)
        assert_same_update(update, expected, rtol=1e-5)

    @staticmethod
    def dense_with_rate(*, workspace: SolverWorkspace, rate: NumberArray) -> NumberArray:
        """The dense system with the aquifer's rate derivative set to `rate`, unscaled."""
        terms = get_aquifer_low_rank(workspace=workspace)
        assert terms is not None
        border = build_aquifer_border(terms=terms, size=workspace.system.update.size)
        return (
            dense_jacobian(workspace)
            - border.diagonal.toarray()
            + border.u.toarray() @ np.diag(rate) @ border.v.toarray().T
        )


class TestSchurComplementOfOneTerm:
    """With one term `S` is a number, whose condition number says nothing of its cancellation."""

    @pytest.mark.parametrize("offset", [0.0, 1.0, 4.0])
    def test_a_number_cancelled_to_rounding_error_is_not_inverted(self, offset: float) -> None:
        n = 10
        unit = sparse.csr_array(np.eye(n)[:, :1])
        # With M^-1 = I, S = 1 / Λ + 1 is a few units of the last place of what was added
        rate = 1.0 / (-1.0 + offset * np.finfo(float).eps)
        border = build_border(
            term=LowRankTerm(u=unit, v=unit, rate_derivatives=np.array([rate])),
            size=n,
            apply_preconditioner=lambda rhs, out: out.__setitem__(slice(None), rhs),
        )
        assert border.y_rows.shape[0] == 0

    def test_a_number_well_above_rounding_error_is_inverted(self) -> None:
        n = 10
        unit = sparse.csr_array(np.eye(n)[:, :1])
        border = build_border(
            term=LowRankTerm(u=unit, v=unit, rate_derivatives=np.array([2.0])),
            size=n,
            apply_preconditioner=lambda rhs, out: out.__setitem__(slice(None), rhs),
        )
        np.testing.assert_allclose(border.schur_inverse, [[1.0 / 1.5]])


class TestCrossEntriesBeyondTheLimit:
    """Past `MAXIMUM_EXTRA_PAIRS` the matrix is summed by SciPy, with the same entries."""

    def test_the_wells_cross_entries_are_summed_by_scipy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None and coupling.nnz > 0
        expected = build_jacobian_matrix(workspace=workspace).toarray() + coupling.toarray()

        monkeypatch.setattr(merge, "MAXIMUM_EXTRA_PAIRS", 0)
        assert build_merged_blocks(workspace=workspace) is None
        matrix, blocked = build_system_matrices(workspace=workspace)

        np.testing.assert_allclose(matrix.toarray(), expected, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(blocked.toarray(), expected, rtol=1e-14, atol=0.0)

    @SOLVERS
    @PRECONDITIONERS
    def test_the_solution_is_the_dense_solve(
        self, solver: str, preconditioner: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, workspace = make_case_with_wells(name="layered_five_spot")
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=TIME_STEP)
        options = iterative_options(solver=solver, preconditioner=preconditioner)
        merged, merged_result = solve(workspace=workspace, options=options)
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None
        expected = np.linalg.solve(
            dense_jacobian(workspace) + coupling.toarray(), -workspace.system.residual.ravel()
        ).reshape(merged.shape)

        monkeypatch.setattr(merge, "MAXIMUM_EXTRA_PAIRS", 0)
        summed, summed_result = solve(workspace=workspace, options=options)

        assert_same_update(merged, expected, rtol=1e-5)
        assert_same_update(summed, expected, rtol=1e-5)
        assert summed_result.iterations >= merged_result.iterations

    def test_the_aquifers_dense_coupling_is_summed_by_scipy_when_it_is_in_the_matrix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = make_assembled()
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None
        expected = build_jacobian_matrix(workspace=workspace).toarray() + coupling.toarray()

        monkeypatch.setattr(merge, "MAXIMUM_EXTRA_PAIRS", 0)
        matrix, _ = build_system_matrices(workspace=workspace)

        np.testing.assert_allclose(matrix.toarray(), expected, rtol=1e-14, atol=0.0)
        assert sparse.issparse(matrix)
