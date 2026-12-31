"""Tests for `bores.solvers.assembly.conditions`."""

import numpy as np
import pytest

from bores.solvers.assembly import conditions
from bores.solvers.assembly.conditions import CellConditionsReader
from bores.types import Integer
from tests.solvers.factories import make_tiny_case


class TestCellConditionsReader:
    @pytest.fixture
    def evaluations(self, monkeypatch: pytest.MonkeyPatch) -> list[Integer]:
        calls: list[Integer] = []
        evaluate = conditions.evaluate_properties
        monkeypatch.setattr(
            conditions,
            "evaluate_properties",
            lambda *, workspace: (calls.append(len(calls)), evaluate(workspace=workspace))[1],
        )
        return calls

    def test_readings_at_one_version_evaluate_the_properties_once(
        self, evaluations: list[Integer]
    ) -> None:
        _, _, solver_workspace = make_tiny_case(name="three_phase")
        reader = CellConditionsReader(workspace=solver_workspace, get_version=lambda: 0)
        first = reader(np.array([0, 1]))
        second = reader(np.array([2]))
        assert len(evaluations) == 1
        assert first.mobilities.shape == (2, 3)
        assert second.mobilities.shape == (1, 3)

    def test_a_new_version_evaluates_the_properties_again(
        self, evaluations: list[Integer]
    ) -> None:
        _, _, solver_workspace = make_tiny_case(name="three_phase")
        version = [0]
        reader = CellConditionsReader(workspace=solver_workspace, get_version=lambda: version[0])
        reader(np.array([0]))
        version[0] = 1
        reader(np.array([0]))
        assert len(evaluations) == 2
