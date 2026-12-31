"""Tests for `bores.solvers.linear.system`."""

import contextlib
import typing

import attrs
import numpy as np
import pytest
from scipy import sparse

from bores.errors import SimulationError
from bores.profiling import (
    DIRECT_SOLVES,
    LINEAR_ITERATIONS,
    LINEAR_PRODUCTS,
    LINEAR_SOLVE,
    PRECONDITIONER_APPLICATIONS,
    new_profile,
)
from bores.reservoir.boundary.aquifers import FetkovichAquifer
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.assembly.boundary import get_aquifer_low_rank
from bores.solvers.linear.system import (
    LinearSolveMemory,
    LinearSolveResult,
    build_blocked_system,
    build_coupling_matrix,
    build_jacobian_matrix,
    build_system_matrices,
    compute_forcing_term,
    get_kernel_parameters,
    get_linear_workspace,
    get_static_strengths,
    solve_linear_system,
)
from bores.solvers.linear.workspace import LinearWorkspace
from bores.solvers.unknowns.update import update_variables
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.assembly.test_assembly import dense_jacobian
from tests.solvers.factories import make_bounded_case
from tests.solvers.scenarios import SCENARIOS, prepare_workspace, restore_workspace

TIME_STEP = 0.5
DIRECT = NewtonOptions(linear_solver="direct")

AQUIFER = FetkovichAquifer(
    initial_pressure=9000.0,
    aquifer_productivity_index=50.0,
    initial_aquifer_water_volume=1e9,
    aquifer_compressibility=3e-6,
)


@pytest.fixture(params=[s for s in SCENARIOS if s.tag is None], ids=repr)
def assembled(request: pytest.FixtureRequest) -> SolverWorkspace:
    """A workspace one small step away from its start, assembled."""
    workspace, saved = prepare_workspace(request.param)
    begin_step(workspace=workspace)
    workspace.state.x[:, 0] *= 1.001
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    yield workspace
    restore_workspace(workspace, saved)


@pytest.fixture
def layered(monkeypatch: pytest.MonkeyPatch) -> SolverWorkspace:
    """A five-spot of three layers, whose wells connect several cells, assembled."""
    from tests.factories import build_five_spot_text
    from tests.solvers.factories import DECKS, make_case_with_wells

    monkeypatch.setitem(DECKS, "_layered", lambda: build_five_spot_text(size=5, layers=3))
    _, workspace = make_case_with_wells(name="_layered")
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    return workspace


def make_aquifer_workspace(*, sides: list[str]) -> SolverWorkspace:
    """A three-phase case with an aquifer on each of `sides`, no wells, assembled."""
    aquifers = {
        side: attrs.evolve(AQUIFER, initial_pressure=AQUIFER.initial_pressure + 100.0 * index)
        for index, side in enumerate(sides)
    }
    _, workspace = make_bounded_case(name="three_phase", sides=aquifers)
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
    return workspace


def solve_update(
    *, workspace: SolverWorkspace, options: NewtonOptions
) -> tuple[np.ndarray, LinearSolveResult]:
    """Solves the workspace's system and returns a copy of its update and the result."""
    workspace.system.update[:] = 0.0
    result = solve_linear_system(workspace=workspace, newton_options=options)
    return workspace.system.update.copy(), result


def assert_same_update(actual: np.ndarray, expected: np.ndarray, *, rtol: float = 1e-6) -> None:
    """
    Each unknown is compared on its own scale: pressure is in hundreds, saturations are small. An
    unknown the update leaves almost unchanged is held to a floor of the largest, as its relative
    difference is noise.
    """
    norms = np.linalg.norm(expected, axis=0)
    # An iterative solve converges relative to the whole update, so it cannot resolve an
    # unknown below 1e-7 of the largest.
    floor = 1e-7 * norms.max()
    for column in range(expected.shape[1]):
        difference = np.linalg.norm(actual[:, column] - expected[:, column])
        assert difference <= rtol * max(norms[column], floor)


class TestJacobianMatrix:
    """The blocks of the workspace as a matrix."""

    def test_it_holds_the_blocks_at_their_rows_and_columns(
        self, assembled: SolverWorkspace
    ) -> None:
        np.testing.assert_array_equal(
            build_jacobian_matrix(workspace=assembled).toarray(), dense_jacobian(assembled)
        )


class TestDirectSolve:
    """The direct solve is the reference of the others."""

    def test_the_update_solves_the_linear_system(self, assembled: SolverWorkspace) -> None:
        update, result = solve_update(workspace=assembled, options=DIRECT)
        expected = np.linalg.solve(dense_jacobian(assembled), -assembled.system.residual.ravel())
        np.testing.assert_allclose(
            update.ravel(), expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max()
        )
        assert result.residual_norm < 1e-10
        assert result.iterations == 0

    def test_a_newton_step_reduces_the_residual(self, assembled: SolverWorkspace) -> None:
        before = np.linalg.norm(assembled.system.residual)
        solve_linear_system(workspace=assembled, newton_options=DIRECT)
        update_variables(workspace=assembled, relaxation=1.0, newton_options=NewtonOptions())
        assemble_system(workspace=assembled, time_step_size=TIME_STEP)
        assert np.linalg.norm(assembled.system.residual) < 0.5 * before


class TestIterativeSolve:
    """Each solver on each preconditioner reaches the update of the direct solve."""

    @pytest.mark.parametrize("solver", ["bicgstab", "gmres"])
    @pytest.mark.parametrize("preconditioner", ["cpr", "amg", "block_ilu0", "block_jacobi"])
    def test_the_update_matches_the_direct_solve(
        self, assembled: SolverWorkspace, solver: str, preconditioner: str
    ) -> None:
        direct, _ = solve_update(workspace=assembled, options=DIRECT)
        update, result = solve_update(
            workspace=assembled,
            options=NewtonOptions(
                linear_solver=solver,
                linear_preconditioner=preconditioner,
                linear_tolerance=1e-12,
                maximum_linear_iterations=500,
                linear_options={"direct": {"maximum_rows": 0}},
            ),
        )
        assert_same_update(update, direct)
        assert result.residual_norm < 1e-8
        assert result.iterations > 0

    def test_the_default_options_solve_it(self, assembled: SolverWorkspace) -> None:
        direct, _ = solve_update(workspace=assembled, options=DIRECT)
        update, result = solve_update(
            workspace=assembled, options=NewtonOptions(linear_tolerance=1e-10)
        )
        assert_same_update(update, direct, rtol=1e-4)
        assert result.residual_norm < 1e-8


class TestChainOfAttempts:
    """What happens when an attempt does not reach the tolerance."""

    HARD: typing.ClassVar[dict[str, object]] = {
        "linear_solver": "bicgstab",
        "linear_preconditioner": "block_jacobi",
        "linear_tolerance": 1e-14,
        "maximum_linear_iterations": 1,
    }

    def test_a_system_no_iterative_attempt_solves_is_solved_directly(
        self, assembled: SolverWorkspace
    ) -> None:
        update, result = solve_update(workspace=assembled, options=NewtonOptions(**self.HARD))
        # The one iteration of the attempt that failed
        assert result.iterations == 1
        assert result.residual_norm < 1e-8
        direct, _ = solve_update(workspace=assembled, options=DIRECT)
        np.testing.assert_allclose(update, direct, rtol=1e-8, atol=1e-10 * np.abs(direct).max())

    def test_it_fails_with_the_attempts_when_the_direct_solve_is_not_allowed(
        self, assembled: SolverWorkspace
    ) -> None:
        options = NewtonOptions(**self.HARD, linear_options={"direct": {"maximum_rows": 0}})
        with pytest.raises(SimulationError, match="bicgstab"):
            solve_linear_system(workspace=assembled, newton_options=options)

    def test_a_system_above_the_row_limit_is_not_solved_directly(
        self, assembled: SolverWorkspace
    ) -> None:
        rows = assembled.system.update.size
        options = NewtonOptions(**self.HARD, linear_options={"direct": {"maximum_rows": rows - 1}})
        with pytest.raises(SimulationError):
            solve_linear_system(workspace=assembled, newton_options=options)
        options = NewtonOptions(**self.HARD, linear_options={"direct": {"maximum_rows": rows}})
        assert solve_linear_system(workspace=assembled, newton_options=options).iterations == 1

    @pytest.mark.parametrize("direct", [True, False], ids=["solved-directly", "failed"])
    def test_the_profile_holds_the_work_of_the_attempts_that_failed(
        self, assembled: SolverWorkspace, direct: bool
    ) -> None:
        rows = assembled.system.update.size
        options = NewtonOptions(
            **self.HARD,
            linear_options={"direct": {"maximum_rows": rows if direct else 0}},
        )
        profile = new_profile()

        with contextlib.suppress(SimulationError):
            solve_linear_system(workspace=assembled, newton_options=options, profile=profile)

        assert profile[LINEAR_ITERATIONS] == 1
        # One BiCGSTAB iteration makes two products and two applications
        assert profile[PRECONDITIONER_APPLICATIONS] == 2
        assert profile[LINEAR_PRODUCTS] >= 2
        assert profile[DIRECT_SOLVES] == int(direct)
        assert profile[LINEAR_SOLVE] > 0

    def test_a_gmres_limit_counts_restart_cycles(self, assembled: SolverWorkspace) -> None:
        unlimited = NewtonOptions(
            linear_solver="gmres",
            linear_preconditioner="block_jacobi",
            linear_tolerance=1e-10,
            maximum_linear_iterations=500,
            linear_options={"gmres": {"restart": 4}, "direct": {"maximum_rows": 0}},
        )
        _, reference = solve_update(workspace=assembled, options=unlimited)
        cycles = -(-reference.iterations // 4)
        assert cycles < reference.iterations
        options = attrs.evolve(unlimited, maximum_linear_iterations=cycles)
        _, result = solve_update(workspace=assembled, options=options)
        assert result.iterations == reference.iterations
        assert result.residual_norm < 1e-8

    def test_a_deck_limit_of_fifteen_does_not_fall_through_to_the_direct_solve(
        self, assembled: SolverWorkspace
    ) -> None:
        options = NewtonOptions(
            linear_solver=["bicgstab", "gmres"],
            linear_preconditioner="block_jacobi",
            linear_tolerance=1e-10,
            maximum_linear_iterations=15,
            linear_options={"direct": {"maximum_rows": 0}},
        )
        _, result = solve_update(workspace=assembled, options=options)
        assert result.iterations > 0
        assert result.residual_norm < 1e-8

    def test_the_next_solver_of_the_chain_is_tried(self, assembled: SolverWorkspace) -> None:
        options = NewtonOptions(
            linear_solver=["bicgstab", "gmres"],
            linear_preconditioner="block_ilu0",
            linear_tolerance=1e-10,
            maximum_linear_iterations=500,
            linear_options={"bicgstab": {"maximum_restarts": 0}, "direct": {"maximum_rows": 0}},
        )
        _, result = solve_update(workspace=assembled, options=options)
        assert result.residual_norm < 1e-8


class TestScaledSolve:
    """A scaled solve gives the update of the system as assembled."""

    @pytest.mark.parametrize(
        "scaling", ["row", "column", "diagonal", ("row", "column"), ("column", "row")]
    )
    @pytest.mark.parametrize("solver", ["bicgstab", "gmres", "direct"])
    def test_the_update_is_the_one_of_the_system_as_assembled(
        self, assembled: SolverWorkspace, scaling: object, solver: str
    ) -> None:
        expected, _ = solve_update(workspace=assembled, options=DIRECT)
        update, result = solve_update(
            workspace=assembled,
            options=NewtonOptions(
                linear_solver=solver,
                linear_scaling=scaling,  # type: ignore[arg-type]
                linear_tolerance=1e-12,
                maximum_linear_iterations=500,
                linear_options={"direct": {"maximum_rows": 0}} if solver != "direct" else {},
            ),
        )
        assert_same_update(update, expected, rtol=1e-6)
        assert result.residual_norm < 1e-8

    def test_scaling_off_is_the_unscaled_path_bit_for_bit(
        self, assembled: SolverWorkspace
    ) -> None:
        first, _ = solve_update(workspace=assembled, options=NewtonOptions(linear_tolerance=1e-10))
        second, _ = solve_update(
            workspace=assembled,
            options=NewtonOptions(linear_tolerance=1e-10, linear_scaling=False),
        )
        np.testing.assert_array_equal(first, second)

    def test_the_blocks_of_the_workspace_are_not_scaled(self, assembled: SolverWorkspace) -> None:
        before = assembled.system.block_values.copy()
        solve_update(
            workspace=assembled,
            options=NewtonOptions(linear_scaling=("row", "column"), linear_tolerance=1e-10),
        )
        np.testing.assert_array_equal(assembled.system.block_values, before)


class TestMemoryAndReuse:
    """What the solves of one Newton loop keep."""

    def test_the_linear_workspace_is_kept_for_the_pattern(
        self, assembled: SolverWorkspace
    ) -> None:
        solve_linear_system(workspace=assembled, newton_options=NewtonOptions())
        kept = assembled.linear_cache["workspace"]  # type: ignore[index]
        solve_linear_system(workspace=assembled, newton_options=NewtonOptions())
        assert assembled.linear_cache["workspace"] is kept  # type: ignore[index]

    def test_the_kernel_parameters_are_made_once_per_options_object(
        self, assembled: SolverWorkspace
    ) -> None:
        options = NewtonOptions(linear_options={"gmres": {"restart": 40}})
        first = get_kernel_parameters(workspace=assembled, newton_options=options)
        assert get_kernel_parameters(workspace=assembled, newton_options=options) is first
        assert first.gmres.restart == 40

        other = NewtonOptions(linear_options={"gmres": {"restart": 12}})
        assert get_kernel_parameters(workspace=assembled, newton_options=other).gmres.restart == 12
        assert first.gmres.restart == 40

    def test_a_preconditioner_kept_by_reuse_gives_the_same_update(
        self, assembled: SolverWorkspace
    ) -> None:
        options = NewtonOptions(reuse_preconditioner=True, linear_tolerance=1e-10)
        memory = LinearSolveMemory()
        solve_linear_system(workspace=assembled, newton_options=options, memory=memory)
        first = assembled.system.update.copy()
        assembled.system.update[:] = 0.0
        solve_linear_system(workspace=assembled, newton_options=options, memory=memory)
        assert_same_update(assembled.system.update, first, rtol=1e-6)


class TestStaticStrengths:
    """The coupling that decides the multigrid aggregates comes from the grid alone."""

    @staticmethod
    def make_linear(workspace: SolverWorkspace) -> LinearWorkspace:
        blocked, _ = build_blocked_system(workspace=workspace, aquifers=True)
        return get_linear_workspace(workspace=workspace, blocked=blocked, size=3)

    def test_it_is_a_laplacian_of_the_transmissibilities_on_the_pattern(
        self, layered: SolverWorkspace
    ) -> None:
        linear = self.make_linear(layered)
        strengths = get_static_strengths(workspace=layered, linear=linear)
        matrix = sparse.csr_array(
            (strengths, linear.indices, linear.indptr), shape=(linear.n_rows, linear.n_rows)
        )
        np.testing.assert_allclose(matrix.sum(axis=1), 0.0, atol=1e-9 * np.abs(strengths).max())
        off_diagonal = matrix - sparse.diags_array(matrix.diagonal())
        assert off_diagonal.max() <= 0.0
        assert matrix.diagonal().min() > 0.0

    def test_it_is_kept_while_the_pattern_and_connections_are(
        self, layered: SolverWorkspace
    ) -> None:
        linear = self.make_linear(layered)
        first = get_static_strengths(workspace=layered, linear=linear)
        assert get_static_strengths(workspace=layered, linear=linear) is first


class TestForcingTerm:
    """The tolerance of an iterative solve, as Eisenstat and Walker choose it."""

    def term(
        self, *, current: float, previous: float | None, last: float = 0.1, **options: object
    ) -> float:
        return compute_forcing_term(
            newton_options=NewtonOptions(**{
                "maximum_forcing_term": 0.1,
                "linear_tolerance": 1e-8,
                "use_eisenstat_walker_forcing": True,
                **options,
            }),  # type: ignore[arg-type]
            current=current,
            previous=previous,
            last_term=last,
        )

    def test_the_first_iteration_is_held_to_the_loosest_tolerance(self) -> None:
        assert self.term(current=1.0, previous=None) == pytest.approx(0.1)

    def test_a_fast_drop_tightens_the_tolerance_with_the_square_of_the_ratio(self) -> None:
        assert self.term(current=0.01, previous=1.0, last=0.01) == pytest.approx(0.9e-4)

    def test_it_never_leaves_the_bounds(self) -> None:
        assert self.term(current=1e-12, previous=1.0, last=0.0) == pytest.approx(1e-8)
        assert self.term(current=5.0, previous=1.0) == pytest.approx(0.1)

    def test_it_is_the_fixed_tolerance_when_switched_off(self) -> None:
        term = self.term(current=0.5, previous=1.0, use_eisenstat_walker_forcing=False)
        assert term == pytest.approx(1e-8)


class TestSystemMatrices:
    """The blocks, with the wells' cross entries, are the matrix SciPy sums."""

    def test_the_matrix_is_the_blocks_plus_the_wells_coupling(
        self, layered: SolverWorkspace
    ) -> None:
        coupling = build_coupling_matrix(workspace=layered)
        assert coupling is not None and coupling.nnz > 0
        expected = build_jacobian_matrix(workspace=layered).tocsr() + coupling
        matrix, blocked = build_system_matrices(workspace=layered)
        np.testing.assert_allclose(matrix.toarray(), expected.toarray(), rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(blocked.toarray(), expected.toarray(), rtol=1e-14, atol=0.0)

    def test_the_pattern_is_kept_between_builds(self, layered: SolverWorkspace) -> None:
        _, first = build_system_matrices(workspace=layered)
        indptr, indices = first.indptr.copy(), first.indices.copy()
        assemble_system(workspace=layered, time_step_size=TIME_STEP)
        _, second = build_system_matrices(workspace=layered)
        np.testing.assert_array_equal(second.indptr, indptr)
        np.testing.assert_array_equal(second.indices, indices)

    def test_the_wells_are_solved_with_the_cells(self, layered: SolverWorkspace) -> None:
        direct, _ = solve_update(workspace=layered, options=DIRECT)
        update, result = solve_update(
            workspace=layered, options=NewtonOptions(linear_tolerance=1e-12)
        )
        assert_same_update(update, direct, rtol=1e-5)
        assert result.residual_norm < 1e-8


class TestSolveWithAquifer:
    """An aquifer's coupling is a low-rank term the compiled solve carries as a border."""

    @pytest.mark.parametrize("sides", [["west"], ["west", "east"]], ids=["one", "several"])
    @pytest.mark.parametrize("solver", ["bicgstab", "gmres"])
    @pytest.mark.parametrize("preconditioner", ["cpr", "block_ilu0"])
    def test_the_update_matches_the_direct_solve(
        self, sides: list[str], solver: str, preconditioner: str
    ) -> None:
        workspace = make_aquifer_workspace(sides=sides)
        terms = get_aquifer_low_rank(workspace=workspace)
        assert terms is not None and terms.size >= len(sides)

        direct, _ = solve_update(
            workspace=workspace, options=NewtonOptions(linear_solver="direct")
        )
        update, result = solve_update(
            workspace=workspace,
            options=NewtonOptions(
                linear_solver=solver,
                linear_preconditioner=preconditioner,
                linear_tolerance=1e-12,
                maximum_linear_iterations=500,
                linear_options={"direct": {"maximum_rows": 0}},
            ),
        )
        assert_same_update(update, direct, rtol=1e-6)
        assert result.residual_norm < 1e-8

    @pytest.mark.parametrize("scaling", ["row", ("row", "column")])
    def test_a_scaled_solve_scales_the_coupling_with_the_system(self, scaling: object) -> None:
        workspace = make_aquifer_workspace(sides=["west", "east"])
        direct, _ = solve_update(
            workspace=workspace, options=NewtonOptions(linear_solver="direct")
        )
        update, result = solve_update(
            workspace=workspace,
            options=NewtonOptions(
                linear_scaling=scaling,  # type: ignore[arg-type]
                linear_tolerance=1e-12,
                linear_options={"direct": {"maximum_rows": 0}},
            ),
        )
        assert_same_update(update, direct, rtol=1e-6)
        assert result.residual_norm < 1e-8

    def test_the_matrix_without_the_coupling_is_the_blocks(self) -> None:
        workspace = make_aquifer_workspace(sides=["west"])
        _, with_coupling = build_system_matrices(workspace=workspace)
        _, without = build_system_matrices(workspace=workspace, aquifers=False)
        difference = sparse.csr_array(with_coupling.tocsr() - without.tocsr())
        assert difference.nnz > 0
