"""Tests for `bores.simulation.ensemble.results.base`."""

from pathlib import Path

from bores.simulation.ensemble.results.base import EnsembleSummary, MemberResult
from bores.simulation.ensemble.scheduler import MemberState


class TestEnsembleSummary:
    def test_a_parameter_named_like_a_column_is_prefixed(self, tmp_path: Path) -> None:
        result = MemberResult(
            id="a",
            status=MemberState.FINISHED,
            parameters={"time": 3, "rate": 4},
            directory=tmp_path,
        )
        summary = EnsembleSummary(name="e", member_ids=("a",), results_by_id={"a": result})
        (row,) = summary.as_dataframe().to_dict(orient="records")
        assert (row["parameter_time"], row["rate"], row["time"]) == (3, 4, 0.0)

    def test_results_are_in_the_order_of_the_members_whatever_ended_first(
        self, tmp_path: Path
    ) -> None:
        results = {
            id: MemberResult(id=id, status=MemberState.FINISHED, directory=tmp_path)
            for id in ("b", "a")
        }
        summary = EnsembleSummary(name="e", member_ids=("a", "b"), results_by_id=results)
        assert list(summary.results) == ["a", "b"]
        assert summary.finished == ("a", "b")
