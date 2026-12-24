"""Tests for `bores.simulation.ensemble.executors.attempts`."""

import attrs
import pytest

import bores.simulation.ensemble.executors.attempts as attempts
from bores.errors import ValidationError
from bores.simulation.ensemble.base import MESSAGE_CAUSES
from bores.simulation.ensemble.executors.attempts import describe_error
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.scheduler import FailureKind
from tests.simulation.ensemble.factories import make_ensemble
from tests.simulation.factories import drain, fail_to_build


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
        def fail(value: object) -> bytes:
            monkeypatch.undo()
            raise error

        monkeypatch.setattr(attempts, "safe_json_dumps", fail)
        _, summary = drain(make_ensemble("a", "b"))
        assert (summary.failed, summary.finished) == (("a",), ("b",))
        result = summary.results["a"]
        assert result.failure is not None and result.failure.kind is FailureKind.SIMULATION
        assert result.failure.error_type == type(error).__name__
        assert result.attempts == 1
        assert result.summary is not None and result.summary.steps > 0
