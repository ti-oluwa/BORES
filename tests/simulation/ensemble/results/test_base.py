"""Tests for `bores.simulation.ensemble.results.base`."""

from pathlib import Path

import pytest

from bores.errors import ValidationError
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


class TestIdsByStatus:
    def test_they_are_in_the_order_of_the_members_however_they_ended(self) -> None:
        ids = ("a", "b", "c", "d")
        summary = EnsembleSummary(name="e", member_ids=ids)
        for id in ("d", "a", "c"):
            status = MemberState.FAILED if id == "a" else MemberState.FINISHED
            summary.add(result=MemberResult(id=id, status=status, directory=Path("unused")))
        assert (summary.finished, summary.failed, summary.stopped) == (("c", "d"), ("a",), ())
        assert list(summary.results) == ["a", "c", "d"]
        with pytest.raises(ValidationError, match="'a'"):
            summary.add(result=summary.results["a"])
