"""Tests for `bores.simulation.case.results`."""

import copy
import pickle

from bores.simulation.case.results import RunSummary


class TestRunSummaryPickling:
    """A summary leaves the run it was made in without the closure that takes a checkpoint."""

    @staticmethod
    def make_summary() -> RunSummary:
        workspace = {"x": 1.0}

        def capture() -> dict[str, float]:
            return workspace

        summary = RunSummary(steps=3, rejections=1, time=12.5)
        summary.capture_checkpoint = capture  # type: ignore[assignment]
        return summary

    def test_a_summary_that_can_take_a_checkpoint_pickles_without_the_closure(self) -> None:
        summary = self.make_summary()
        arrived = pickle.loads(pickle.dumps(summary))
        assert (arrived.steps, arrived.rejections, arrived.time) == (3, 1, 12.5)
        assert arrived.capture_checkpoint is None
        assert summary.capture_checkpoint is not None

    def test_a_copy_does_not_carry_it_either(self) -> None:
        assert copy.deepcopy(self.make_summary()).capture_checkpoint is None
