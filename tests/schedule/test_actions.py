"""Tests for `bores.schedule.actions`."""

import pytest

from bores.schedule.actions import EndRun, NoOp


class TestActionsThatEditNothing:
    """An action that changes nothing in the model says so, so firing it does not refresh the run."""

    @pytest.mark.parametrize("action", [EndRun(), NoOp()])
    def test_it_does_not_count_as_an_edit_of_the_model(self, action: object) -> None:
        assert action.edits_model is False  # type: ignore[attr-defined]
