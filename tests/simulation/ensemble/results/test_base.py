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


def make_summary(results: list[MemberResult]) -> EnsembleSummary:
    return EnsembleSummary(
        name="e",
        member_ids=tuple(result.id for result in results),
        results_by_id={result.id: result for result in results},
    )


class TestEnsembleSummaryAsDataframe:
    """The table of the members has the same columns and types whichever library builds it."""

    COLUMNS = (
        "steps rejections newton_iterations time maximum_mass_balance_error wall_time "
        "peak_memory attempts states failure message"
    ).split()

    @staticmethod
    def make_results(directory: Path) -> list[MemberResult]:
        from bores.simulation.case.results import RunSummary
        from bores.simulation.ensemble.results.base import MemberFailure
        from bores.simulation.ensemble.scheduler import FailureKind

        done = MemberResult(
            id="a",
            status=MemberState.FINISHED,
            parameters={"rate": 4, "mode": "fast", "scale": 0.5, "flag": True},
            summary=RunSummary(
                steps=12,
                rejections=2,
                newton_iterations=30,
                time=100.0,
                maximum_mass_balance_error=1e-7,
            ),
            wall_time=3.5,
            peak_memory=2**20,
            attempts=1,
            state_count=4,
            directory=directory,
        )
        failed = MemberResult(
            id="b",
            status=MemberState.FAILED,
            parameters={"rate": 5, "scale": 2, "flag": False},
            failure=MemberFailure(kind=FailureKind.SIMULATION, message="it diverged"),
            wall_time=1.0,
            attempts=2,
            directory=directory,
        )
        skipped = MemberResult(
            id="c",
            status=MemberState.SKIPPED,
            parameters={"rate": 6},
            reason="too many failures",
            directory=directory,
        )
        return [done, failed, skipped]

    def test_every_column_holds_what_the_member_did(self, backend: str, tmp_path: Path) -> None:
        from tests.factories import as_columns

        frame = make_summary(self.make_results(tmp_path)).as_dataframe(backend=backend)
        columns = as_columns(frame)
        assert list(columns) == [
            "member",
            "status",
            "rate",
            "mode",
            "scale",
            "flag",
            *self.COLUMNS,
        ]
        assert columns["member"] == ["a", "b", "c"]
        assert columns["status"] == ["finished", "failed", "skipped"]
        assert columns["rate"] == [4, 5, 6]
        assert columns["mode"] == ["fast", None, None]
        assert columns["scale"] == [0.5, 2.0, None]
        assert columns["flag"] == [True, False, None]
        assert columns["steps"] == [12, 0, 0]
        assert columns["rejections"] == [2, 0, 0]
        assert columns["newton_iterations"] == [30, 0, 0]
        assert columns["time"] == [100.0, 0.0, 0.0]
        assert columns["maximum_mass_balance_error"] == [1e-7, None, None]
        assert columns["wall_time"] == [3.5, 1.0, 0.0]
        assert columns["peak_memory"] == [2**20, None, None]
        assert columns["attempts"] == [1, 2, 0]
        assert columns["states"] == [4, 0, 0]
        assert columns["failure"] == [None, "simulation", None]
        assert columns["message"] == [None, "it diverged", "too many failures"]

    def test_integers_booleans_and_floats_keep_their_types(self, tmp_path: Path) -> None:
        frame = make_summary(self.make_results(tmp_path)).as_dataframe(backend="pandas")
        assert str(frame["rate"].dtype) == "int64"
        assert str(frame["flag"].dtype) == "boolean"
        assert str(frame["scale"].dtype) == "float64"
        assert str(frame["peak_memory"].dtype) == "Int64"
        assert str(frame["steps"].dtype) == "int64"

    def test_both_libraries_give_the_same_values(self, tmp_path: Path) -> None:
        from tests.factories import as_columns

        summary = make_summary(self.make_results(tmp_path))
        assert as_columns(summary.as_dataframe(backend="pandas")) == as_columns(
            summary.as_dataframe(backend="polars")
        )

    def test_no_member_that_ended_gives_the_columns_and_no_rows(
        self, backend: str, tmp_path: Path
    ) -> None:
        frame = EnsembleSummary(name="e", member_ids=("a",)).as_dataframe(backend=backend)
        assert frame.shape == (0, 13)
        assert list(frame.columns) == ["member", "status", *self.COLUMNS]

    def test_a_prefixed_name_that_is_taken_is_prefixed_again(
        self, backend: str, tmp_path: Path
    ) -> None:
        result = MemberResult(
            id="a",
            status=MemberState.FINISHED,
            parameters={"time": 1, "parameter_time": 2},
            directory=tmp_path,
        )
        frame = make_summary([result]).as_dataframe(backend=backend)
        assert (frame["parameter_time"][0], frame["parameter_parameter_time"][0]) == (1, 2)

    def test_a_parameter_that_is_not_a_number_is_text(self, backend: str, tmp_path: Path) -> None:
        from tests.factories import as_columns

        result = MemberResult(
            id="a",
            status=MemberState.FINISHED,
            parameters={"wells": ["A", "B"], "mixed": 1},
            directory=tmp_path,
        )
        other = MemberResult(
            id="b",
            status=MemberState.FINISHED,
            parameters={"wells": ["C"], "mixed": "x"},
            directory=tmp_path,
        )
        columns = as_columns(make_summary([result, other]).as_dataframe(backend=backend))
        assert columns["wells"] == ["['A', 'B']", "['C']"]
        assert columns["mixed"] == ["1", "x"]

    def test_an_unknown_backend_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="backend"):
            make_summary([]).as_dataframe(backend="arrow")  # type: ignore[call-overload]
