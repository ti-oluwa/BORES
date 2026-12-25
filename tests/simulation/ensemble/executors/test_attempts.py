"""Tests for `bores.simulation.ensemble.executors.attempts`."""

import sys
import threading
from pathlib import Path

import attrs
import pytest

import bores.simulation.ensemble.executors.attempts as attempts
from bores.errors import UnsafePathError, ValidationError
from bores.simulation.ensemble.base import MESSAGE_CAUSES
from bores.simulation.ensemble.executors.attempts import (
    TEXT_LIMIT,
    AttemptHandle,
    GateObserver,
    clear_member_directory,
    describe_error,
)
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.results.files import ResultFiles
from bores.simulation.ensemble.scheduler import FailureKind
from bores.simulation.monitoring.reports import RunInfo
from tests.simulation.ensemble.factories import make_ensemble
from tests.simulation.factories import drain, fail_to_build


class TestGateObserver:
    """A member that is started while the pilot compiles waits before its first solve."""

    INFO = RunInfo(
        simulation_time=1.0, n_cells=1, n_active_cells=1, components=(), precision="float64"
    )

    def test_it_holds_the_run_until_the_gate_opens(self) -> None:
        handle = AttemptHandle(id="e/a", is_gated=True)
        observer = GateObserver(handle=handle)
        done = threading.Event()

        def start() -> None:
            observer.on_run_start(self.INFO)
            done.set()

        thread = threading.Thread(target=start, daemon=True)
        thread.start()
        assert not done.wait(timeout=0.3)
        handle.gate.set()
        assert done.wait(timeout=30.0)

    def test_it_lets_go_of_a_run_that_is_stopped(self) -> None:
        handle = AttemptHandle(id="e/a", is_gated=True)
        handle.stop("enough")
        GateObserver(handle=handle).on_run_start(self.INFO)

    def test_a_run_that_is_not_gated_is_not_held(self) -> None:
        GateObserver(handle=AttemptHandle(id="e/a")).on_run_start(self.INFO)


class TestFailureTextLimit:
    """An error with megabytes of text does not make every result as large."""

    def test_the_message_and_the_traceback_are_cut_and_say_so(self) -> None:
        failure = describe_error(error=ValueError("x" * 5_000_000), kind=FailureKind.SIMULATION)
        assert failure.message is not None
        assert failure.traceback is not None
        assert len(failure.message) < TEXT_LIMIT + 100
        assert "characters left out" in failure.message
        assert len(failure.traceback) < TEXT_LIMIT + 100
        assert failure.traceback.rstrip().endswith("x" * 100)

    def test_a_short_text_is_left_as_it_was(self) -> None:
        failure = describe_error(error=ValueError("short"), kind=FailureKind.SIMULATION)
        assert failure.message == "short"


class TestMessageCauses:
    """How many causes a failure message takes in is a setting."""

    @staticmethod
    def chain(*, length: int) -> Exception:
        error: Exception | None = None
        for index in range(length):
            try:
                raise ValueError(f"error {index}") from error
            except ValueError as raised:
                error = raised
        assert error is not None
        return error

    def test_it_defaults_to_the_constant(self) -> None:
        assert make_ensemble("a").message_causes == MESSAGE_CAUSES

    @pytest.mark.parametrize("causes", [1, 2, MESSAGE_CAUSES, 8])
    def test_it_limits_the_errors_in_the_message(self, causes: int) -> None:
        error = self.chain(length=10)
        failure = describe_error(error=error, kind=FailureKind.SIMULATION, message_causes=causes)
        assert failure.message.count("Caused by") == causes - 1

    def test_the_default_is_the_constant(self) -> None:
        failure = describe_error(error=self.chain(length=10), kind=FailureKind.SIMULATION)
        assert failure.message.count("Caused by") == MESSAGE_CAUSES - 1

    def test_a_member_fails_with_the_ensembles_limit(self) -> None:
        ensemble = make_ensemble("a", message_causes=1)
        ensemble = attrs.evolve(ensemble, members=(Member(id="a", case=fail_to_build),))
        _, summary = drain(ensemble)
        failure = summary.results["a"].failure
        assert failure is not None and "Caused by" not in failure.message

    def test_zero_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            make_ensemble("a", message_causes=0)


class TestErrorChain:
    """What an error comes down to is found however it is linked."""

    @pytest.mark.parametrize("is_named", [True, False], ids=["cause", "context"])
    def test_a_lack_of_memory_two_errors_deep_decides_the_kind(self, is_named: bool) -> None:
        try:
            try:
                try:
                    raise MemoryError
                except MemoryError:
                    raise ValueError("while cleaning up") from (KeyError() if is_named else None)
            except ValueError as error:
                raise RuntimeError("cannot load") from (error if is_named else None)
        except RuntimeError as error:
            failure = describe_error(error=error, kind=FailureKind.BUILD)
        assert failure.kind is FailureKind.OUT_OF_MEMORY
        assert failure.error_type == "RuntimeError"


@pytest.mark.integration
class TestReportThatCannotBeWritten:
    """The run is over by then, so it is not repeated and the others go on."""

    @pytest.mark.parametrize("error", [MemoryError(), TypeError("no form"), OSError("full")])
    def test_it_fails_its_member_only(
        self, error: Exception, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*, value: object, name: str) -> bytes:
            monkeypatch.undo()
            raise error

        monkeypatch.setattr(attempts, "dump_report", fail)
        _, summary = drain(make_ensemble("a", "b"))
        assert (summary.failed, summary.finished) == (("a",), ("b",))
        result = summary.results["a"]
        assert result.failure is not None and result.failure.kind is FailureKind.STORAGE
        assert result.failure.error_type == type(error).__name__
        assert result.attempts == 1
        assert result.summary is not None and result.summary.steps > 0


class TestClearMemberDirectory:
    """What an earlier attempt left is removed, and nothing else."""

    @pytest.mark.parametrize("name", ["summary.json", "report.json", "history.jsonl"])
    def test_a_directory_in_the_place_of_a_file_is_not_removed(
        self, tmp_path: Path, name: str
    ) -> None:
        (tmp_path / name).mkdir()
        (tmp_path / name / "precious.txt").write_text("keep")
        with pytest.raises(UnsafePathError, match="not removed"):
            clear_member_directory(directory=tmp_path, files=ResultFiles())
        assert (tmp_path / name / "precious.txt").read_text() == "keep"

    def test_the_files_of_an_attempt_and_its_stores_are_removed(self, tmp_path: Path) -> None:
        for name in ("summary.json", "report.json", "history.jsonl", "summary.json.1-ab.partial"):
            (tmp_path / name).write_text("{}")
        (tmp_path / "states.zarr").mkdir()
        (tmp_path / "states.zarr" / "chunk").write_text("x")
        (tmp_path / ".states.zarr.ab12.partial").mkdir()
        (tmp_path / "other.txt").write_text("keep")
        clear_member_directory(directory=tmp_path, files=ResultFiles())
        assert [path.name for path in tmp_path.iterdir()] == ["other.txt"]

    @pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
    def test_a_link_is_removed_and_not_followed(self, tmp_path: Path) -> None:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "precious.txt").write_text("keep")
        member = tmp_path / "member"
        member.mkdir()
        (member / "report.json").symlink_to(elsewhere)
        (member / "states.zarr").symlink_to(elsewhere)
        clear_member_directory(directory=member, files=ResultFiles())
        assert list(member.iterdir()) == []
        assert (elsewhere / "precious.txt").read_text() == "keep"
