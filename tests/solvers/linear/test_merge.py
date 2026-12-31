"""Tests for `bores.solvers.linear.merge`."""

import numpy as np

from bores.solvers.assembly.assembly import assemble_system, begin_step
from bores.solvers.linear.merge import (
    MergedPattern,
    build_merged_blocks,
    collect_coupled_pairs,
    get_merged_pattern,
)
from bores.solvers.linear.system import build_coupling_matrix, build_jacobian_matrix
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.factories import make_case_with_wells

TIME_STEP = 0.5


def assemble_case(*, name: str) -> SolverWorkspace:
    """A case with its wells, assembled."""
    _, workspace = make_case_with_wells(name=name)
    begin_step(workspace=workspace)
    assemble_system(workspace=workspace, time_step_size=TIME_STEP)
    return workspace


def block_keys(*, rows: np.ndarray, columns: np.ndarray, n_rows: int) -> set[int]:
    """The blocks of a list of pairs, one number each."""
    return set((rows * n_rows + columns).tolist())


def get_pair_keys(workspace: SolverWorkspace) -> set[int]:
    """The blocks the wells and groups couple now."""
    pairs = collect_coupled_pairs(workspace=workspace, terms=workspace.wells)
    assert pairs is not None
    return block_keys(rows=pairs[0], columns=pairs[1], n_rows=workspace.state.x.shape[0])


def off_diagonal(keys: set[int], *, n_rows: int) -> set[int]:
    """The blocks other than a row's own, which the cell pattern has."""
    return {key for key in keys if key // n_rows != key % n_rows}


def get_well_rows(workspace: SolverWorkspace, *, name: str) -> np.ndarray:
    """The rows of a well's cells."""
    terms = workspace.wells
    assert terms is not None
    well = terms.compiled.well_row(name=name)
    offsets = terms.compiled.perforations.well_offsets
    cells = terms.compiled.perforations.cell_indices[offsets[well] : offsets[well + 1]]
    return workspace.topology.active.cell_to_row[cells]


def get_square_keys(workspace: SolverWorkspace, *, names: tuple[str, ...]) -> set[int]:
    """The blocks of each well with itself."""
    n_rows = workspace.state.x.shape[0]
    keys: set[int] = set()
    for name in names:
        rows = get_well_rows(workspace, name=name)
        keys |= block_keys(
            rows=np.repeat(rows, rows.size), columns=np.tile(rows, rows.size), n_rows=n_rows
        )
    return keys


class TestCoupledPairs:
    """What a group adds to the pattern of the wells' own blocks."""

    def test_a_group_with_no_member_at_a_limit_adds_no_block(self) -> None:
        workspace = assemble_case(name="three_phase_two_producers")
        terms = workspace.wells
        assert terms is not None and terms.partner_offsets[-1] == 0

        n_rows = workspace.state.x.shape[0]
        squares = get_square_keys(workspace, names=tuple(terms.compiled.names))

        assert off_diagonal(get_pair_keys(workspace), n_rows=n_rows) == off_diagonal(
            squares, n_rows=n_rows
        )

    def test_a_member_at_a_limit_adds_only_the_blocks_of_those_that_follow_it(self) -> None:
        workspace = assemble_case(name="three_phase_group_shortfall")
        terms = workspace.wells
        assert terms is not None and terms.partner_offsets[-1] > 0

        n_rows = workspace.state.x.shape[0]
        follower = get_well_rows(workspace, name="PROD2")
        held = get_well_rows(workspace, name="PROD")
        rectangle = block_keys(
            rows=np.repeat(follower, held.size),
            columns=np.tile(held, follower.size),
            n_rows=n_rows,
        )
        squares = get_square_keys(workspace, names=tuple(terms.compiled.names))

        assert off_diagonal(get_pair_keys(workspace), n_rows=n_rows) == off_diagonal(
            squares | rectangle, n_rows=n_rows
        )


class TestMergedBlocks:
    """The blocks, with the wells' entries, are the matrix SciPy sums."""

    def test_the_matrix_is_the_sum_of_the_blocks_and_the_coupling(self) -> None:
        workspace = assemble_case(name="three_phase_group_shortfall")
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None

        merged = build_merged_blocks(workspace=workspace)

        assert merged is not None
        expected = build_jacobian_matrix(workspace=workspace).tocsr() + coupling
        np.testing.assert_allclose(merged.toarray(), expected.toarray(), rtol=1e-14, atol=0.0)

    def test_a_grown_pattern_keeps_the_blocks_it_had(self) -> None:
        workspace = assemble_case(name="three_phase_group_shortfall")
        terms = workspace.wells
        assert terms is not None
        # A pattern made while no member was held has no block for what follows one
        kept_offsets = terms.partner_offsets.copy()
        terms.partner_offsets[:] = 0
        before = get_merged_pattern(workspace=workspace, terms=terms)
        terms.partner_offsets[:] = kept_offsets
        assert before is not None

        merged = build_merged_blocks(workspace=workspace)

        assert merged is not None
        after = terms.matrix_cache["pattern"]
        assert count_blocks(after) > count_blocks(before)
        assert blocks_of(before) <= blocks_of(after)


def blocks_of(pattern: MergedPattern) -> set[tuple[int, int]]:
    """The row and column of every block of a pattern."""
    rows = np.repeat(np.arange(pattern.indptr.shape[0] - 1), np.diff(pattern.indptr))
    return set(zip(rows.tolist(), pattern.indices.tolist(), strict=True))


def count_blocks(pattern: MergedPattern) -> int:
    """The blocks of a pattern."""
    return int(pattern.indices.shape[0])
