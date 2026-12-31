"""Tests for `bores.simulation.ensemble.results.directory`."""

import json
import os
import shutil
import stat
import sys
import typing
from pathlib import Path

import attrs
import pytest

from bores.errors import UnsafePathError, ValidationError
from bores.filesystem.locks import FileLock
from bores.outputs.run import OutputError
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.executors.attempts import AttemptHandle, execute_member
from bores.simulation.ensemble.executors.base import MemberEnded, MemberJob
from bores.simulation.ensemble.members import DeckMember, Member
from bores.simulation.ensemble.results import directory as directory_module
from bores.simulation.ensemble.results.base import MemberResult
from bores.simulation.ensemble.results.directory import ResultsDirectory
from bores.simulation.ensemble.results.files import (
    HISTORY_FILE,
    MANIFEST_FILE,
    REPORT_FILE,
    RESULT_FILE,
    EnsembleOutput,
    write_file,
)
from bores.simulation.ensemble.scheduler import MemberState
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.run import run
from bores.types import Number
from tests.simulation.ensemble.factories import Recorder, make_ensemble
from tests.simulation.factories import (
    build_case,
    build_failing_case,
    compute_step,
    drain,
    fail_to_build,
)


def build_another_case() -> SimulationCase:
    return build_case(days=5.0, title="another")


class TestResultsDirectory:
    """One ensemble at a time writes to a directory, and marks it when it starts."""

    @staticmethod
    def make(path: Path, *, resume: bool = False) -> ResultsDirectory:
        return ResultsDirectory(
            output=EnsembleOutput(directory=path, resume=resume), ensemble=make_ensemble("a")
        )

    @pytest.mark.parametrize("resume", [False, True])
    def test_a_directory_in_use_is_refused_until_it_is_released(
        self, resume: bool, tmp_path: Path
    ) -> None:
        first = self.make(tmp_path)
        with pytest.raises(ValidationError, match="Another ensemble"):
            self.make(tmp_path, resume=resume)
        first.release()
        self.make(tmp_path, resume=resume).release()

    def test_it_counts_as_used_only_once_the_manifest_is_written(self, tmp_path: Path) -> None:
        self.make(tmp_path).release()
        storage = self.make(tmp_path)
        storage.write_manifest()
        storage.release()
        with pytest.raises(ValidationError, match="resume=True"):
            self.make(tmp_path)

    @pytest.mark.parametrize(
        "change",
        [
            {"deck": "other.DATA"},
            {"title": "other"},
            {"options": {"compiled_at": 1.0}},
            {"changes": {"title": "other"}},
        ],
        ids=lambda change: next(iter(change)),
    )
    def test_a_member_from_another_deck_or_with_other_changes_is_not_resumed(
        self, change: dict[str, typing.Any], tmp_path: Path
    ) -> None:
        def make(deck: DeckMember) -> tuple[ResultsDirectory, Member]:
            ensemble = Ensemble([deck], output=EnsembleOutput(directory=tmp_path, resume=True))
            return ResultsDirectory(output=ensemble.output, ensemble=ensemble), ensemble.members[0]

        recipe = DeckMember(deck="first.DATA", changes={"title": "a"})
        storage, member = make(recipe)
        directory = storage.get_member_directory("0")
        storage.write_result(
            result=MemberResult(
                id="0", status=MemberState.FINISHED, summary=RunSummary(), directory=directory
            )
        )
        storage.release()
        storage, member = make(recipe)
        assert storage.read_finished(member=member, metrics=()) is not None
        storage.release()
        storage, member = make(attrs.evolve(recipe, **change))
        with pytest.raises(ValidationError, match="another case"):
            storage.read_finished(member=member, metrics=())
        storage.release()


class TestResumeOfADeckMovedElsewhere:
    """A finished member of a deck file is found again at another mount point or drive."""

    @staticmethod
    def make(*, deck: Path, results: Path) -> tuple[ResultsDirectory, Member]:
        recipe = DeckMember(deck=str(deck), changes={"title": "a"})
        ensemble = Ensemble([recipe], output=EnsembleOutput(directory=results, resume=True))
        return ResultsDirectory(output=ensemble.output, ensemble=ensemble), ensemble.members[0]

    def finish(self, *, deck: Path, results: Path) -> None:
        storage, _ = self.make(deck=deck, results=results)
        storage.write_result(
            result=MemberResult(
                id="0",
                status=MemberState.FINISHED,
                summary=RunSummary(),
                directory=storage.get_member_directory("0"),
            )
        )
        storage.release()

    def read(self, *, deck: Path, results: Path) -> MemberResult | None:
        storage, member = self.make(deck=deck, results=results)
        try:
            return storage.read_finished(member=member, metrics=())
        finally:
            storage.release()

    def test_a_project_copied_to_another_path_is_resumed(self, tmp_path: Path) -> None:
        first = tmp_path / "first"
        (first / "results").mkdir(parents=True)
        (first / "x.DATA").write_text("METRIC\n")
        self.finish(deck=first / "x.DATA", results=first / "results")
        shutil.copytree(first, tmp_path / "second")
        result = self.read(
            deck=tmp_path / "second" / "x.DATA", results=tmp_path / "second" / "results"
        )
        assert result is not None and result.resumed

    def test_a_deck_with_the_same_content_in_another_place_is_resumed(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b" / "deep").mkdir(parents=True)
        (tmp_path / "a" / "x.DATA").write_text("METRIC\n")
        (tmp_path / "b" / "deep" / "y.DATA").write_text("METRIC\n")
        self.finish(deck=tmp_path / "a" / "x.DATA", results=tmp_path / "a" / "results")
        shutil.copytree(tmp_path / "a" / "results", tmp_path / "b" / "results")
        result = self.read(
            deck=tmp_path / "b" / "deep" / "y.DATA", results=tmp_path / "b" / "results"
        )
        assert result is not None and result.resumed

    def test_another_deck_in_another_place_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b" / "deep").mkdir(parents=True)
        (tmp_path / "a" / "x.DATA").write_text("METRIC\n")
        (tmp_path / "b" / "deep" / "y.DATA").write_text("FIELD\n")
        self.finish(deck=tmp_path / "a" / "x.DATA", results=tmp_path / "a" / "results")
        shutil.copytree(tmp_path / "a" / "results", tmp_path / "b" / "results")
        with pytest.raises(ValidationError, match=r"another case.*size and content"):
            self.read(deck=tmp_path / "b" / "deep" / "y.DATA", results=tmp_path / "b" / "results")

    def test_a_result_written_before_alternatives_were_kept_is_refused_at_another_path(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "x.DATA").write_text("METRIC\n")
        (tmp_path / "b" / "x.DATA").write_text("METRIC\n")
        self.finish(deck=tmp_path / "a" / "x.DATA", results=tmp_path / "a" / "results")
        path = tmp_path / "a" / "results" / "members" / "0" / RESULT_FILE
        content = json.loads(path.read_text())
        del content["source_alternatives"]
        path.write_text(json.dumps(content))
        shutil.copytree(tmp_path / "a" / "results", tmp_path / "b" / "results")
        with pytest.raises(ValidationError, match="another case"):
            self.read(deck=tmp_path / "b" / "x.DATA", results=tmp_path / "b" / "results")


@pytest.mark.integration
class TestMemberFiles:
    """A member's own files, which a worker of a killed run may still write to."""

    @staticmethod
    def execute(*, directory: Path, lock: Path | None = None) -> MemberEnded:
        job = MemberJob(
            member_id="a",
            run_id="e/a",
            member=Member(id="a", case=build_another_case),
            directory=directory,
            lock=lock,
        )
        *_, events = execute_member(job=job, attempt=1, handle=AttemptHandle(id="e/a"))
        ended = events[-1]
        assert isinstance(ended, MemberEnded)
        return ended

    def test_a_member_another_process_writes_to_is_left_alone(self, tmp_path: Path) -> None:
        report = tmp_path / "a" / REPORT_FILE
        report.parent.mkdir()
        report.write_text("theirs")
        lock = FileLock(path=tmp_path / "a.lock").acquire()
        ended = self.execute(directory=tmp_path / "a", lock=lock.path)
        assert ended.failure is not None and "is held by process" in ended.failure.message
        assert report.read_text() == "theirs"
        lock.release()
        assert self.execute(directory=tmp_path / "a", lock=lock.path).failure is None
        # Free again, and the unfinished files are gone
        FileLock(path=lock.path).acquire().release()

    def test_what_a_killed_attempt_left_unfinished_is_removed(self, tmp_path: Path) -> None:
        (tmp_path / f"{REPORT_FILE}.123-abc.partial").touch()
        self.execute(directory=tmp_path)
        assert [path.name for path in tmp_path.iterdir()] == [REPORT_FILE]


class TestResultFilesOfAnotherAuthor:
    """A result file that is too large, nested too deeply or of the wrong types is run again."""

    @staticmethod
    def write_result(directory: Path) -> tuple[Path, dict[str, typing.Any]]:
        """A result file of a finished member, written by hand."""
        path = directory / "members" / "a" / RESULT_FILE
        path.parent.mkdir(parents=True)
        content = {
            "format": 1,
            "member": "a",
            "status": "finished",
            "reason": None,
            "attempts": 1,
            "wall_time": 1.5,
            "peak_memory": None,
            "parameters": {},
            "source": None,
            "source_alternatives": [],
            "warnings": [],
            "has_report": False,
            "states": None,
            "summary": {**attrs.asdict(RunSummary()), "report": None, "profile": None},
            "failure": None,
        }
        path.write_text(json.dumps(content))
        return path, content

    @staticmethod
    def read(directory: Path, *, states: bool = False) -> MemberResult | None:
        storage = ResultsDirectory(
            output=EnsembleOutput(directory=directory, resume=True, states=states or None),
            ensemble=make_ensemble("a"),
        )
        try:
            return storage.read_finished(member=Member(id="a", case=build_case), metrics=())
        finally:
            storage.release()

    def test_a_result_that_is_whole_is_read(self, tmp_path: Path) -> None:
        self.write_result(tmp_path)
        result = self.read(tmp_path)
        assert result is not None and result.attempts == 1

    @pytest.mark.parametrize(
        "damage",
        ["deep", "attempts", "bool attempts", "wall time", "warnings", "steps", "huge", "list"],
    )
    def test_a_result_file_that_is_not_to_be_trusted_is_run_again_with_a_warning(
        self,
        damage: str,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path, content = self.write_result(tmp_path)
        if damage == "deep":
            path.write_text("[" * 100_000 + "]" * 100_000)
        elif damage == "huge":
            monkeypatch.setattr(directory_module, "MAXIMUM_RESULT_BYTES", 100)
        elif damage == "list":
            path.write_text("[]")
        else:
            changes = {
                "attempts": ("attempts", "three"),
                "bool attempts": ("attempts", True),
                "wall time": ("wall_time", "slow"),
                "warnings": ("warnings", "one warning"),
                "steps": ("summary", {**content["summary"], "steps": "many"}),
            }
            key, value = changes[damage]
            path.write_text(json.dumps({**content, key: value}))
        with caplog.at_level("WARNING"):
            assert self.read(tmp_path) is None
        assert "is run again" in caplog.text

    def test_a_manifest_that_is_too_large_is_read_as_if_it_named_the_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        (tmp_path / MANIFEST_FILE).write_text(json.dumps({"files": {}}) + " " * 100)
        monkeypatch.setattr(directory_module, "MAXIMUM_RESULT_BYTES", 10)
        with caplog.at_level("WARNING"):
            ResultsDirectory(
                output=EnsembleOutput(directory=tmp_path, resume=True), ensemble=make_ensemble("a")
            ).release()
        assert "not in its manifest" in caplog.text


@pytest.mark.integration
class TestResults:
    """What an ensemble leaves on disk, and going on from it."""

    def test_a_second_run_takes_finished_members_from_the_directory(self, tmp_path: Path) -> None:
        built = []

        def build(*, name: str) -> SimulationCase:
            built.append(name)
            if name == "b" and len(built) < 4:
                raise RuntimeError("not the first time")
            return build_case()

        def make(*, resume: bool) -> Ensemble:
            return Ensemble(
                [Member(id=id, case=build, parameters={"name": id}) for id in ("a", "b", "c")],
                output=EnsembleOutput(directory=tmp_path / "results", resume=resume),
            )

        _, first = drain(make(resume=False))
        assert (first.finished, first.failed) == (("a", "c"), ("b",))
        recorder = Recorder()
        updates, second = drain(make(resume=True), observers=[recorder])
        assert built == ["a", "b", "c", "b"]
        assert second.finished == ("a", "b", "c")
        assert {update.member for update in updates} == {"b", None}
        assert recorder.info is not None and recorder.info.resumed_ids == ("a", "c")
        assert {id for id, result in second.results.items() if result.resumed} == {"a", "c"}
        assert second.results["a"].summary == first.results["a"].summary
        assert len(second.results["a"].load_report().records) > 0

    def test_a_finished_member_with_other_parameters_is_not_resumed(self, tmp_path: Path) -> None:
        def make(*, days: Number) -> Ensemble:
            return Ensemble(
                [Member(id="a", case=build_case, parameters={"days": days})],
                output=EnsembleOutput(directory=tmp_path, resume=True),
            )

        drain(make(days=5.0))
        with pytest.raises(ValidationError, match="other parameters"):
            drain(make(days=6.0))

    def test_a_member_put_in_front_does_not_get_the_result_of_another(
        self, tmp_path: Path
    ) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(Ensemble([build_another_case, build_case], output=output))
        with pytest.raises(ValidationError, match="another case"):
            drain(Ensemble([build_case, build_another_case, build_case], output=output))
        # The refused ensemble has let go of the directory
        _, summary = drain(Ensemble([build_another_case, build_case], output=output))
        assert all(result.resumed for result in summary.results.values())

    def test_a_built_case_is_resumed_only_if_it_is_the_same(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        case = build_another_case()
        drain(Ensemble([case], output=output))
        # What is computed from a case while it is used does not make it another
        assert case.workspace is not None
        _, summary = drain(Ensemble([case], output=output))
        assert summary.results["0"].resumed
        with pytest.raises(ValidationError, match="another case"):
            drain(Ensemble([case.update(title="changed")], output=output))

    def test_a_local_function_is_resumed_only_with_an_id(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path / "ids", resume=True)
        for resumed in (False, True):
            member = Member(id="a", case=lambda: build_another_case())
            _, summary = drain(Ensemble([member], output=output))
            assert summary.results["a"].resumed is resumed

        output = EnsembleOutput(directory=tmp_path / "positions", resume=True)
        drain(Ensemble([lambda: build_another_case()], output=output))
        with pytest.raises(ValidationError, match="Give the members ids"):
            drain(Ensemble([lambda: build_another_case()], output=output))

    def test_parameters_that_cannot_be_compared_are_run_again_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        def make() -> Ensemble:
            member = Member(id="a", case=build_another_case(), parameters={"f": lambda: 1})
            return Ensemble([member], output=EnsembleOutput(directory=tmp_path, resume=True))

        drain(make())
        _, summary = drain(make())
        assert summary.finished == ("a",) and not summary.results["a"].resumed
        assert "run again" in caplog.text

    @pytest.mark.parametrize(
        ("earlier_history", "history", "is_run_again"),
        [(False, True, True), (True, True, False), (False, False, False), (True, False, False)],
    )
    def test_a_member_finished_without_a_history_is_run_again_when_one_is_asked_for(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        earlier_history: bool,
        history: bool,
        is_run_again: bool,
    ) -> None:
        def make(*, history: bool) -> Ensemble:
            output = EnsembleOutput(directory=tmp_path, resume=True, history=history)
            return Ensemble([Member(id="a", case=build_case)], output=output)

        drain(make(history=earlier_history))
        _, summary = drain(make(history=history))
        assert summary.results["a"].resumed is not is_run_again
        assert ("history" in caplog.text) is is_run_again
        if history:
            assert len(summary.results["a"].load_history().steps_table()) > 0

    @pytest.mark.parametrize(
        ("earlier_states", "states", "is_run_again"),
        [(False, True, True), (True, True, False), (False, False, False), (True, False, False)],
    )
    def test_a_member_finished_without_states_is_run_again_when_they_are_asked_for(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        earlier_states: bool,
        states: bool,
        is_run_again: bool,
    ) -> None:
        def make(*, states: bool) -> Ensemble:
            output = EnsembleOutput(directory=tmp_path, resume=True, states=states)
            return Ensemble([Member(id="a", case=build_case)], output=output)

        drain(make(states=earlier_states))
        _, summary = drain(make(states=states))
        result = summary.results["a"]
        assert result.resumed is not is_run_again
        assert ("wrote no states" in caplog.text) is is_run_again
        if states:
            assert result.load_states().count == result.state_count > 0

    def test_a_member_finished_with_states_is_resumed_with_them_even_if_they_are_gone(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True, states=True)
        drain(make_ensemble("a", output=output))
        shutil.rmtree(tmp_path / "members" / "a" / "states.zarr")
        _, summary = drain(make_ensemble("a", output=output))
        result = summary.results["a"]
        assert result.resumed and "are gone" in caplog.text
        with pytest.raises(ValidationError, match="not at"):
            result.load_states()

    def test_a_directory_written_before_states_were_kept_is_resumed(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(make_ensemble("a", output=output))
        path = tmp_path / MANIFEST_FILE
        content = json.loads(path.read_text())
        del content["files"]["states"]
        path.write_text(json.dumps(content))
        _, summary = drain(make_ensemble("a", output=output))
        assert summary.results["a"].resumed

    def test_a_result_of_before_the_sources_were_kept_is_resumed(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(make_ensemble("a", output=output))
        path = tmp_path / "members" / "a" / RESULT_FILE
        content = json.loads(path.read_text())
        del content["source"], content["warnings"]
        path.write_text(json.dumps(content))
        _, summary = drain(make_ensemble("a", output=output))
        assert summary.results["a"].resumed

    def test_a_directory_with_results_is_not_written_over(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path)
        drain(Ensemble([fail_to_build], output=output))
        with pytest.raises(ValidationError, match="resume=True"):
            drain(Ensemble([fail_to_build], output=output))

    def test_a_damaged_result_is_run_again(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(make_ensemble("a", output=output))
        (tmp_path / "members" / "a" / "summary.json").write_text('{"format": 1, ')
        _, summary = drain(make_ensemble("a", output=output))
        assert summary.finished == ("a",)
        assert not summary.results["a"].resumed

    def test_a_result_another_host_wrote_is_found_after_the_directory_is_refreshed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(make_ensemble("a", output=output))
        member_directory = tmp_path / "members" / "a"
        real_read = Path.read_bytes
        real_open = os.open
        refreshed: list[bool] = []

        def read_bytes(self: Path) -> bytes:
            if self == member_directory / RESULT_FILE and not refreshed:
                raise FileNotFoundError(self)
            return real_read(self)

        def open_directory(name: typing.Any, flags: int, *rest: typing.Any) -> int:
            if Path(name) == member_directory:
                refreshed.append(True)
            return real_open(name, flags, *rest)

        monkeypatch.setattr(Path, "read_bytes", read_bytes)
        monkeypatch.setattr(os, "open", open_directory)
        _, summary = drain(make_ensemble("a", output=output))
        assert summary.results["a"].resumed

    @pytest.mark.parametrize("damage", ["no report", "no attempts", "no wall time"])
    def test_a_result_that_lacks_what_it_needs_is_run_again(
        self, damage: str, tmp_path: Path
    ) -> None:
        output = EnsembleOutput(directory=tmp_path, resume=True)
        drain(make_ensemble("a", output=output))
        directory = tmp_path / "members" / "a"
        if damage == "no report":
            (directory / "report.json").unlink()
        else:
            content = json.loads((directory / RESULT_FILE).read_text())
            del content[damage.removeprefix("no ").replace(" ", "_")]
            (directory / RESULT_FILE).write_text(json.dumps(content))
        _, summary = drain(make_ensemble("a", output=output))
        assert summary.finished == ("a",)
        assert not summary.results["a"].resumed

    def test_a_file_is_flushed_before_it_takes_its_name_and_the_directory_after(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls: list[str] = []
        fsync, replace = os.fsync, os.replace

        def record_fsync(descriptor: int) -> None:
            calls.append("fsync")
            fsync(descriptor)

        def record_replace(source: Path, target: Path) -> None:
            calls.append("replace")
            replace(source, target)

        monkeypatch.setattr(os, "fsync", record_fsync)
        monkeypatch.setattr(os, "replace", record_replace)
        write_file(path=tmp_path / "a.json", content=b"{}")
        assert calls == ["fsync", "replace", "fsync"]
        assert (tmp_path / "a.json").read_bytes() == b"{}"

    def test_temporary_files_last_as_long_as_a_result(self) -> None:
        result = drain([build_case])[1].results["0"]
        assert len(result.load_report().records) > 0
        directory = result.directory
        del result
        assert not directory.exists()

    def test_the_history_is_that_of_an_observer_of_the_run(self) -> None:
        metric = Metric(name="twice", compute=compute_step, every=2)
        expected = HistoryObserver()
        list(run(build_case(), observers=[expected], metrics=[metric]))
        ensemble = Ensemble([build_case], output=EnsembleOutput(history=True))
        _, summary = drain(ensemble, metrics=[metric])
        history = summary.results["0"].load_history()
        for table in ("steps_table", "wells_table"):
            frame, other = getattr(history, table)(), getattr(expected, table)()
            columns = other.columns.difference(["wall_time"])
            assert frame[columns].equals(other[columns])
        assert "twice" in history.steps_table()
        assert history.info is not None and history.info.metrics == (metric,)
        assert history.summary_table().equals(expected.summary_table())

    def test_the_history_of_a_failed_member_has_its_steps_and_its_error(self) -> None:
        ensemble = Ensemble([build_failing_case], output=EnsembleOutput(history=True))
        _, summary = drain(ensemble)
        history = summary.results["0"].load_history()
        member_summary = summary.results["0"].summary
        assert history.steps is not None
        assert member_summary is not None
        assert len(history.steps) == member_summary.steps > 0
        assert "the schedule broke" in str(history.error)

    def test_what_was_not_kept_is_an_error_that_says_so(self) -> None:
        _, summary = drain([build_case, fail_to_build])
        with pytest.raises(ValidationError, match="history=True"):
            summary.results["0"].load_history()
        with pytest.raises(ValidationError, match="no summary vectors"):
            summary.results["1"].load_report()


@pytest.mark.integration
class TestOutputErrorsOfALoadedSummary:
    def test_a_loaded_summary_lists_its_output_errors_as_a_run_does(self) -> None:
        error = OutputError(step=3, time=2.0, target="a.csv", kind="OSError", message="full")
        summary = RunSummary(output_errors=[error])
        loaded = directory_module._load_run_summary(attrs.asdict(summary))
        assert loaded.output_errors == [error]
        assert directory_module._load_run_summary(attrs.asdict(RunSummary())).output_errors == []


class TestResultFileNames:
    """The names of the files of a results directory are settings, kept in the manifest."""

    NAMES: typing.ClassVar[dict[str, typing.Any]] = {
        "manifest_file": "index.json",
        "result_file": "ended.json",
        "report_file": "vectors.json",
        "history_file": "steps.jsonl",
    }

    def test_they_default_to_the_constants(self) -> None:
        output = EnsembleOutput()
        assert (
            output.manifest_file,
            output.result_file,
            output.report_file,
            output.history_file,
        ) == (MANIFEST_FILE, RESULT_FILE, REPORT_FILE, HISTORY_FILE)

    def test_the_files_have_the_names_and_are_read_back(self, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, history=True, **self.NAMES)
        _, summary = drain(make_ensemble("a", output=output))
        member = tmp_path / "members" / "a"
        assert (tmp_path / "index.json").exists()
        assert {path.name for path in member.iterdir()} == {
            "ended.json",
            "vectors.json",
            "steps.jsonl",
        }
        result = summary.results["a"]
        assert len(result.load_report().records) > 0
        assert len(result.load_history().steps_table()) > 0

    def test_a_directory_written_with_other_names_resumes(self, tmp_path: Path) -> None:
        written = EnsembleOutput(directory=tmp_path, history=True, **self.NAMES)
        drain(make_ensemble("a", output=written))
        # The resume names the manifest only: the rest is in it
        resumed = EnsembleOutput(
            directory=tmp_path, resume=True, history=True, manifest_file="index.json"
        )
        _, summary = drain(make_ensemble("a", "b", output=resumed))
        assert summary.results["a"].resumed
        assert not summary.results["b"].resumed
        assert len(summary.results["a"].load_report().records) > 0
        assert len(summary.results["a"].load_history().steps_table()) > 0
        assert (tmp_path / "members" / "b" / "ended.json").exists()
        assert not (tmp_path / "members" / "b" / RESULT_FILE).exists()

    @pytest.mark.parametrize(
        ("setting", "name"),
        [
            ("manifest_file", ""),
            ("result_file", ""),
            ("report_file", "sub/report.json"),
            ("history_file", "sub\\history.jsonl"),
            ("result_file", ".."),
            ("report_file", MANIFEST_FILE),
            ("history_file", RESULT_FILE),
            # Names that Windows, or a file system that ignores case, cannot keep apart
            ("report_file", "NUL.json"),
            ("report_file", "com1"),
            ("report_file", "a:b.json"),
            ("report_file", "what?.json"),
            ("report_file", "report.json "),
            ("report_file", "report."),
            ("report_file", RESULT_FILE.upper()),
            # Names a glob pattern, a log or a hidden file of the directory would take for others
            ("states_file", "run[1]"),
            ("report_file", ".ssh"),
            ("result_file", ".bashrc"),
            ("history_file", "history\x1b[2K.jsonl"),
            ("report_file", "x" * 300),
        ],
    )
    def test_a_name_that_is_not_a_file_name_or_is_taken_is_refused(
        self, setting: str, name: str
    ) -> None:
        with pytest.raises(ValidationError):
            options: dict[str, typing.Any] = {setting: name}
            EnsembleOutput(**options)

    @pytest.mark.parametrize(
        "executor", ["serial", pytest.param("process", marks=pytest.mark.slow)]
    )
    def test_both_executors_write_the_names(self, executor: str, tmp_path: Path) -> None:
        output = EnsembleOutput(directory=tmp_path, history=True, **self.NAMES)
        _, summary = drain(make_ensemble("a", output=output, executor=executor, worker_count=1))
        assert summary.finished == ("a",)
        assert (tmp_path / "members" / "a" / "steps.jsonl").exists()
        assert len(summary.results["a"].load_report().records) > 0


class TestResultsDirectoryOnAMountWithLocalLocks:
    """Two machines could both hold the directory there, so it is refused."""

    def test_a_directory_on_nfs_with_nolock_is_refused_and_names_the_mount(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.filesystem import mounts

        point = mounts.Mount(mountpoint=str(tmp_path), fstype="nfs", options=("nolock",))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [point])
        with pytest.raises(ValidationError, match="nolock"):
            drain(make_ensemble("a", output=EnsembleOutput(directory=tmp_path / "results")))


class TestResultsDirectoryPathLength:
    """Windows without long paths fails on the longest file of a member, so the directory says so."""

    def test_a_directory_too_long_for_the_longest_member_id_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "bores.filesystem.names.are_long_paths_enabled", lambda *, platform: False
        )
        directory = ResultsDirectory.__new__(ResultsDirectory)
        directory.path = tmp_path / ("d" * (259 - len(str(tmp_path)) - 60))
        directory.files = EnsembleOutput().files
        ensemble = make_ensemble("m" * 200)
        with pytest.raises(ValidationError, match="Windows allows 259") as raised:
            directory._check_path_length(ensemble=ensemble, platform="win32")
        assert "200 characters" in str(raised.value)

    def test_a_short_directory_is_fine(self, tmp_path: Path) -> None:
        directory = ResultsDirectory.__new__(ResultsDirectory)
        directory.path = tmp_path
        directory.files = EnsembleOutput().files
        directory._check_path_length(ensemble=make_ensemble("a"), platform="win32")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows permissions are not modes")
class TestPrivateDirectory:
    """`private=True` makes the results directory the owner's alone, and refuses one that is not."""

    @pytest.fixture
    def open_umask(self) -> typing.Iterator[None]:
        previous = os.umask(0)
        yield
        os.umask(previous)

    def test_a_new_directory_is_made_private_under_any_umask(
        self, tmp_path: Path, open_umask: None
    ) -> None:
        output = EnsembleOutput(directory=tmp_path / "a" / "results", private=True)
        storage = ResultsDirectory(output=output, ensemble=make_ensemble("a"))
        storage.release()
        assert stat.S_IMODE((tmp_path / "a" / "results").stat().st_mode) == 0o700

    def test_without_it_the_umask_decides(self, tmp_path: Path, open_umask: None) -> None:
        output = EnsembleOutput(directory=tmp_path / "results")
        ResultsDirectory(output=output, ensemble=make_ensemble("a")).release()
        assert stat.S_IMODE((tmp_path / "results").stat().st_mode) == 0o777

    @pytest.mark.parametrize("mode", [0o755, 0o750, 0o701])
    def test_a_directory_that_others_can_open_is_refused_and_left_as_it_is(
        self, tmp_path: Path, mode: int
    ) -> None:
        directory = tmp_path / "results"
        directory.mkdir()
        directory.chmod(mode)
        with pytest.raises(ValidationError, match="open to others"):
            ResultsDirectory(
                output=EnsembleOutput(directory=directory, private=True),
                ensemble=make_ensemble("a"),
            )
        assert stat.S_IMODE(directory.stat().st_mode) == mode

    def test_a_directory_that_is_private_already_is_used(self, tmp_path: Path) -> None:
        directory = tmp_path / "results"
        directory.mkdir()
        directory.chmod(0o700)
        ResultsDirectory(
            output=EnsembleOutput(directory=directory, private=True), ensemble=make_ensemble("a")
        ).release()

    def test_a_temporary_directory_cannot_be_asked_for_private(self) -> None:
        with pytest.raises(ValidationError, match="directory"):
            EnsembleOutput(private=True)


@pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
class TestLinksInTheDirectory:
    """A results directory that holds a link is refused, and what the link points to is left alone."""

    @pytest.fixture
    def home(self, tmp_path: Path) -> Path:
        """What a link must not reach, with files that a resume would remove if it followed one."""
        home = tmp_path / "home"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh" / "authorized_keys").write_text("keys")
        (home / ".bashrc").write_text("rc")
        return home

    @staticmethod
    def snapshot(directory: Path) -> dict[str, str]:
        return {
            str(path.relative_to(directory)): path.read_text() if path.is_file() else ""
            for path in sorted(directory.rglob("*"))
        }

    @staticmethod
    def start(directory: Path) -> ResultsDirectory:
        return ResultsDirectory(
            output=EnsembleOutput(directory=directory, resume=True), ensemble=make_ensemble("a")
        )

    @pytest.mark.parametrize("place", ["members", "member", "locks", "member lock", "manifest"])
    def test_a_link_in_a_place_the_ensemble_uses_is_refused(
        self, tmp_path: Path, home: Path, place: str
    ) -> None:
        results = tmp_path / "results"
        (results / "members").mkdir(parents=True)
        (results / "locks").mkdir()
        before = self.snapshot(home)
        links = {
            "members": results / "members",
            "member": results / "members" / "a",
            "locks": results / "locks",
            "member lock": results / "locks" / "a.lock",
            "manifest": results / MANIFEST_FILE,
        }
        link = links[place]
        if place in ("members", "locks"):
            link.rmdir()
        link.symlink_to(home if place not in ("manifest", "member lock") else home / ".bashrc")
        with pytest.raises(UnsafePathError, match="symbolic link"):
            self.start(results)
        assert self.snapshot(home) == before

    def test_a_results_directory_that_is_itself_a_link_is_used(self, tmp_path: Path) -> None:
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "results"
        link.symlink_to(real)
        self.start(link).release()

    def test_a_member_directory_that_became_a_link_is_not_cleared_by_the_attempt(
        self, tmp_path: Path, home: Path
    ) -> None:
        output = EnsembleOutput(directory=tmp_path / "results")
        ensemble = make_ensemble("a", output=output)
        storage = ResultsDirectory(output=output, ensemble=ensemble)
        member = storage.get_member_directory("a")
        member.parent.mkdir(parents=True)
        member.symlink_to(home)
        before = self.snapshot(home)
        job = MemberJob(
            member_id="a",
            run_id="e/a",
            member=ensemble.members[0],
            directory=member,
            lock=None,
        )
        *_, events = execute_member(job=job, attempt=1, handle=AttemptHandle(id="e/a"))
        ended = events[-1]
        assert isinstance(ended, MemberEnded) and ended.failure is not None
        assert "symbolic link" in ended.failure.message
        assert self.snapshot(home) == before


class TestStatesFileOfAResult:
    """A result file may only name the store a member's states get in the directory."""

    @pytest.mark.parametrize(
        "name",
        ["/etc/passwd", "../../outside.zarr", "sub/states.zarr", "other.zarr", ["states.zarr"], 3],
    )
    def test_another_place_is_refused(self, tmp_path: Path, name: typing.Any) -> None:
        path, content = TestResultFilesOfAnotherAuthor.write_result(tmp_path)
        content["states"] = {"file": name, "count": 1, "failures": 0}
        path.write_text(json.dumps(content))
        with pytest.raises(UnsafePathError, match="states of a member"):
            TestResultFilesOfAnotherAuthor.read(tmp_path, states=True)

    @pytest.mark.parametrize("name", ["states.zarr", "states.h5"])
    def test_the_names_of_both_formats_are_read(self, tmp_path: Path, name: str) -> None:
        path, content = TestResultFilesOfAnotherAuthor.write_result(tmp_path)
        content["states"] = {"file": name, "count": 1, "failures": 0}
        path.write_text(json.dumps(content))
        result = TestResultFilesOfAnotherAuthor.read(tmp_path, states=True)
        assert result is not None and result.states_file == name
