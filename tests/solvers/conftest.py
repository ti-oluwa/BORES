"""Fixtures shared by the solver tests."""

from collections.abc import Iterator

import pytest

from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import SCENARIOS, prepare_workspace, restore_workspace


@pytest.fixture(params=SCENARIOS, ids=repr)
def workspace(request: pytest.FixtureRequest) -> Iterator[SolverWorkspace]:
    """The tiny case of each scenario, in its scenario's state, handed back afterwards."""
    built, saved = prepare_workspace(request.param)
    yield built
    restore_workspace(built, saved)
