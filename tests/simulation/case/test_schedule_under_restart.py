"""The schedule under a restart and under a cut step: what it decides is decided once."""

import datetime
import typing

import attrs
import numpy as np
import pytest

import bores.simulation.case.run as case_run
from bores.schedule.base import Action, Schedule, ScheduleContext, ScheduleItem
from bores.schedule.events import (
    AllOf,
    AnyOf,
    ComparisonOperator,
    DateEvent,
    IntervalEvent,
    ThresholdEvent,
    TimeEvent,
    TimeStepEvent,
    TimeWindowEvent,
)
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.run import run_case
from tests.simulation.case.test_checkpoint import build_case

pytestmark = pytest.mark.integration

CHECKPOINT_STEP = 4


@attrs.frozen(kw_only=True, slots=True)
class Mark(Action):
    """Notes when it fires, in a list the test owns."""

    edits_model: typing.ClassVar[bool] = False

    label: str
    log: list = attrs.field(eq=False, repr=False)

    def __call__(self, model: typing.Any, context: ScheduleContext) -> typing.Any:
        self.log.append((self.label, round(float(context.time), 9)))
        return model


@attrs.frozen(kw_only=True, slots=True)
class AfterTwelveDays(ThresholdEvent):
    def get_value(self, *, model: typing.Any, context: ScheduleContext) -> float:
        return float(context.time)


def event_cases(start: datetime.datetime) -> dict[str, typing.Any]:
    return {
        "time-already-fired": TimeEvent(at=3.0),
        "time-not-yet-due": TimeEvent(at=25.0),
        "interval": IntervalEvent(every=7.0),
        "every-step": TimeStepEvent(at=2),
        "date": DateEvent(at=start + datetime.timedelta(days=11)),
        "threshold": AfterTwelveDays(op=ComparisonOperator.GE, threshold=12.0),
        "all-of": AllOf(events=(TimeWindowEvent(start=8.0, end=22.0), IntervalEvent(every=5.0))),
        "any-of": AnyOf(events=(TimeEvent(at=14.0), TimeEvent(at=16.0))),
    }


def build_scheduled_case(log: list) -> SimulationCase:
    case = build_case()
    start = case.runspec.start_date or datetime.datetime(2015, 1, 1)
    items = tuple(
        ScheduleItem(
            event=event,
            action=Mark(label=label, log=log),
            name=label,
            max_firings=100,
        )
        for label, event in event_cases(start).items()
    )
    return case.update(schedule=Schedule(items=(*case.schedule.items, *items)))


def finish_with_checkpoint(
    case: SimulationCase, *, restart: RunCheckpoint | None = None
) -> tuple[RunCheckpoint, typing.Any]:
    """Runs to the end and takes a checkpoint at the last item."""
    items = list(run_case(case, restart=restart))
    last = items[-1]
    assert last.capture_checkpoint is not None
    return last.capture_checkpoint(), last


def checkpoint_after(case: SimulationCase, *, steps: int, log: list) -> tuple[RunCheckpoint, list]:
    for item in run_case(case):
        if item.steps == steps:
            assert item.capture_checkpoint is not None
            return item.capture_checkpoint(), list(log)
    raise AssertionError("The run ended before the checkpoint.")


class TestEventsAcrossARestart:
    """Each kind of event fires neither twice nor never after a restart."""

    @pytest.fixture(scope="class")
    def runs(self) -> tuple[list, list, RunCheckpoint, RunCheckpoint, list]:
        whole_log: list = []
        whole, _ = finish_with_checkpoint(build_scheduled_case(whole_log))
        first_log: list = []
        checkpoint, before = checkpoint_after(
            build_scheduled_case(first_log), steps=CHECKPOINT_STEP, log=first_log
        )
        after_log: list = []
        restarted, _ = finish_with_checkpoint(build_scheduled_case(after_log), restart=checkpoint)
        return whole_log, before + after_log, whole, restarted, before

    def test_every_event_fires_as_often_and_when_it_did_in_the_whole_run(
        self, runs: tuple[list, list, RunCheckpoint, RunCheckpoint, list]
    ) -> None:
        whole_log, split_log, _, _, before = runs
        assert before, "The checkpoint must come after some events fired."
        assert {label for label, _ in whole_log} == set(event_cases(datetime.datetime(2015, 1, 1)))
        assert sorted(split_log) == sorted(whole_log)

    def test_the_counts_and_the_last_times_are_the_whole_runs(
        self, runs: tuple[list, list, RunCheckpoint, RunCheckpoint, list]
    ) -> None:
        _, _, whole, restarted, _ = runs
        assert restarted.firings_counts == whole.firings_counts
        assert restarted.firings_last_times == whole.firings_last_times
        assert restarted.firings_applied == whole.firings_applied


class FailOnce:
    """Stands in for `solve_timestep`: refuses one attempt after solving it, like a cut step."""

    def __init__(self, original: typing.Callable[..., typing.Any], *, at_attempt: int) -> None:
        self.original = original
        self.at_attempt = at_attempt
        self.calls = 0

    def __call__(self, *, workspace: typing.Any, **arguments: typing.Any) -> typing.Any:
        from bores.solvers.newton.newton import NewtonFailure
        from bores.solvers.newton.step import restore_step_start

        result = self.original(workspace=workspace, **arguments)
        self.calls += 1
        if self.calls == self.at_attempt:
            restore_step_start(workspace=workspace)
            return result._replace(converged=False, reason=NewtonFailure.MAX_ITERATIONS)
        return result


class TestACutStep:
    """A step that is refused and tried again is one step as far as the schedule is concerned."""

    @staticmethod
    def run_with_cut(monkeypatch: pytest.MonkeyPatch, *, at_attempt: int | None) -> tuple:
        log: list = []
        case = build_scheduled_case(log)
        if at_attempt is not None:
            monkeypatch.setattr(
                case_run,
                "solve_timestep",
                FailOnce(case_run.solve_timestep, at_attempt=at_attempt),
            )
        checkpoint, last = finish_with_checkpoint(case)
        return checkpoint, last, log, case

    @pytest.mark.parametrize("attempt", [2, 3, 4])
    def test_what_the_schedule_decides_is_the_same_with_a_cut(
        self, monkeypatch: pytest.MonkeyPatch, attempt: int
    ) -> None:
        direct, direct_last, direct_log, direct_case = self.run_with_cut(
            monkeypatch, at_attempt=None
        )
        cut, cut_last, cut_log, cut_case = self.run_with_cut(monkeypatch, at_attempt=attempt)
        assert cut_last.rejections == 1 and direct_last.rejections == 0
        # A cut changes the sizes of the steps and so the times of the steps, which decide when the
        # item of a step number fires and how often a level-triggered threshold is seen true
        by_step = {"threshold", "every-step"}
        assert sorted(entry for entry in cut_log if entry[0] not in by_step) == sorted(
            entry for entry in direct_log if entry[0] not in by_step
        )
        assert [entry[0] for entry in cut_log].count("every-step") == 1
        assert all(time >= 12.0 for label, time in cut_log if label == "threshold")
        assert {k: v for k, v in cut.firings_counts.items() if k not in by_step} == {
            k: v for k, v in direct.firings_counts.items() if k not in by_step
        }
        assert {k: v for k, v in cut.firings_last_times.items() if k not in by_step} == {
            k: v for k, v in direct.firings_last_times.items() if k not in by_step
        }
        assert cut.firings_applied == direct.firings_applied
        assert cut.time == pytest.approx(direct.time)
        assert cut.timer["elapsed_time"] == pytest.approx(direct.timer["elapsed_time"])
        assert cut_case.summary.keys() == direct_case.summary.keys()

    def test_an_edit_the_schedule_made_is_applied_once_whatever_the_cuts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def factors(checkpoint: RunCheckpoint) -> np.ndarray:
            name = next(
                path
                for path in checkpoint.arrays
                if path.endswith("perforations.well_indices") and "compiled" in path
            )
            return checkpoint.arrays[name]

        direct, _, _, _ = self.run_with_cut(monkeypatch, at_attempt=None)
        cut, _, _, _ = self.run_with_cut(monkeypatch, at_attempt=4)
        np.testing.assert_array_equal(factors(cut), factors(direct))
        # The producers' connection factors are halved once, not quartered
        before = build_case().model.wells.perforations.well_indices  # type: ignore[union-attr]
        ratio = factors(cut) / before
        assert set(np.round(ratio, 9).tolist()) == {0.5, 1.0}


EDIT_TIME = 10.0
END_TIME = 40.0


def make_action(name: str) -> Action:
    from bores.types import FluidPhase
    from bores.wells import schedule as wells_schedule
    from bores.wells.controls import (
        LimitKind,
        ProducerControlMode,
        WellTargetMode,
    )
    from bores.wells.groups import GroupControl, GroupProducerControlMode

    del FluidPhase
    actions: dict[str, typing.Callable[[], Action]] = {
        "ActivateWells": lambda: wells_schedule.ActivateWells(well_names=("PROD", "INJ")),
        "OpenWells": lambda: wells_schedule.OpenWells(well_names=("PROD",)),
        "ShutInWells": lambda: wells_schedule.ShutInWells(well_names=("INJ",)),
        "UpdateWellStatuses": lambda: wells_schedule.UpdateWellStatuses(
            well_names=("INJ",), status=wells_schedule.CompletionStatus.SHUT
        ),
        "MultiplyConnectionFactors": lambda: wells_schedule.MultiplyConnectionFactors(
            well_names=("PROD",), multiplier=0.5
        ),
        "ActivateCompletions": lambda: wells_schedule.ActivateCompletions(well_names=("PROD",)),
        "SetWellControls": lambda: wells_schedule.SetWellControls(
            well_names=("PROD",), mode=ProducerControlMode.OIL_RATE, target_rate=4000.0
        ),
        "SetWellTargets": lambda: wells_schedule.SetWellTargets(
            well_names=("PROD",), control_mode=WellTargetMode.OIL_RATE, value=4500.0
        ),
        "SetLimits": lambda: wells_schedule.SetLimits(
            well_names=("PROD",), kinds=(LimitKind.BHP,), min_values=1100.0
        ),
        "ClearLimits": lambda: wells_schedule.ClearLimits(
            well_names=("PROD",), kinds=(LimitKind.BHP,)
        ),
        "SetGroupControl": lambda: wells_schedule.SetGroupControl(
            group_name="G1",
            control=GroupControl(mode=GroupProducerControlMode.OIL_RATE, target_rate=3000.0),
        ),
        "SetGuideRates": lambda: wells_schedule.SetGuideRates(
            well_names=("PROD",), guide_rates=2.0
        ),
        "SetWellLift": lambda: wells_schedule.SetWellLift(well_name="PROD", efficiency_factor=0.9),
    }
    return actions[name]()


WELL_ACTIONS = [
    "ActivateWells",
    "OpenWells",
    "ShutInWells",
    "UpdateWellStatuses",
    "MultiplyConnectionFactors",
    "ActivateCompletions",
    "SetWellControls",
    "SetWellTargets",
    "SetLimits",
    "ClearLimits",
    "SetGroupControl",
    "SetGuideRates",
    "SetWellLift",
]


def build_group_case(action: str) -> SimulationCase:
    from bores.schedule.utils import at
    from tests.solvers.factories import make_fresh_case

    case, _, _ = make_fresh_case(name="three_phase_group_target")
    return case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=END_TIME)
        ),
        schedule=Schedule(
            items=(*case.schedule.items, at(time=EDIT_TIME, action=make_action(action)))
        ),
    )


@pytest.mark.parametrize("action", WELL_ACTIONS)
class TestEveryWellActionAcrossARestart:
    """A restart after each action of wells/schedule.py equals the run that was not interrupted."""

    def test_the_restart_is_bit_for_bit_the_whole_run(self, action: str) -> None:
        def final(case: SimulationCase, *, restart: RunCheckpoint | None = None) -> typing.Any:
            items = list(run_case(case, yield_states=True, restart=restart))
            return items[-1]

        whole = final(build_group_case(action))
        checkpoint = None
        for item in run_case(build_group_case(action)):
            if item.time > EDIT_TIME:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                break
        assert checkpoint is not None
        restarted = final(build_group_case(action), restart=checkpoint)
        np.testing.assert_array_equal(
            restarted.state.reservoir.pressure, whole.state.reservoir.pressure
        )
        np.testing.assert_array_equal(
            restarted.state.reservoir.water_saturation, whole.state.reservoir.water_saturation
        )
        assert restarted.summary.ledger == whole.summary.ledger


@attrs.frozen(kw_only=True, slots=True)
class Boom(Action):
    """Edits nothing a checkpoint holds, and fails when told to."""

    fail: bool
    edits_model: typing.ClassVar[bool] = False

    def __call__(self, model: typing.Any, context: ScheduleContext) -> typing.Any:
        if self.fail:
            raise RuntimeError("The action failed.")
        return model


@attrs.frozen(kw_only=True, slots=True)
class EditsTheReservoir(Action):
    """A user action that edits something a checkpoint does not carry, and says nothing of it."""

    def __call__(self, model: typing.Any, context: ScheduleContext) -> typing.Any:
        return model


def build_case_with(action: Action, *, at_time: float) -> SimulationCase:
    from bores.schedule.utils import at

    case = build_case()
    return case.update(
        schedule=Schedule(items=(*case.schedule.items, at(time=at_time, action=action)))
    )


class TestAFailingActionThenARestart:
    """A run that an action broke continues from its last checkpoint as the whole run would."""

    def test_the_restart_equals_the_run_whose_action_did_not_fail(self) -> None:
        from bores.errors import SimulationCaseError

        whole_items = list(
            run_case(build_case_with(Boom(fail=False), at_time=20.0), yield_states=True)
        )
        whole = whole_items[-1]
        checkpoint = None
        broken = build_case_with(Boom(fail=True), at_time=20.0)
        with pytest.raises(SimulationCaseError, match="Action failed"):
            for item in run_case(broken):
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
        assert checkpoint is not None and checkpoint.time < 20.0
        restarted = list(
            run_case(
                build_case_with(Boom(fail=False), at_time=20.0),
                yield_states=True,
                restart=checkpoint,
            )
        )[-1]
        np.testing.assert_array_equal(
            restarted.state.reservoir.pressure, whole.state.reservoir.pressure
        )
        assert restarted.summary.ledger == whole.summary.ledger
        assert restarted.summary.steps == whole.summary.steps


class TestActionsACheckpointDoesNotCarry:
    """What a checkpoint cannot restore is said at the restart, not left to differ silently."""

    def test_a_user_action_that_edits_the_model_is_listed_and_warned_about(self) -> None:
        case = build_case_with(EditsTheReservoir(), at_time=3.0)
        checkpoint = None
        for item in run_case(case):
            if item.time > 3.0:
                assert item.capture_checkpoint is not None
                checkpoint = item.capture_checkpoint()
                break
        assert checkpoint is not None
        assert list(checkpoint.firings_uncarried.values()) == ["EditsTheReservoir"]
        with pytest.warns(UserWarning, match="does not carry"):
            next(
                iter(
                    run_case(build_case_with(EditsTheReservoir(), at_time=3.0), restart=checkpoint)
                )
            )

    @pytest.mark.parametrize("action", WELL_ACTIONS)
    def test_the_actions_of_the_wells_are_carried(self, action: str) -> None:
        from bores.schedule.base import is_carried_by_checkpoint

        assert is_carried_by_checkpoint(make_action(action))

    def test_a_sequence_is_carried_only_if_every_action_in_it_is(self) -> None:
        from bores.schedule.actions import NoOp, RunSequence
        from bores.schedule.base import is_carried_by_checkpoint

        assert is_carried_by_checkpoint(RunSequence(actions=(NoOp(), make_action("SetWellLift"))))
        assert not is_carried_by_checkpoint(RunSequence(actions=(NoOp(), EditsTheReservoir())))


class TestACheckpointAfterACut:
    """A checkpoint taken once a step was cut restarts bit for bit, the timer's memory of the cut too."""

    def test_the_restart_equals_the_run_that_had_the_cut(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def final(case: SimulationCase, *, restart: RunCheckpoint | None = None) -> typing.Any:
            return list(run_case(case, yield_states=True, restart=restart))[-1]

        with monkeypatch.context() as patch:
            patch.setattr(
                case_run, "solve_timestep", FailOnce(case_run.solve_timestep, at_attempt=3)
            )
            whole = final(build_scheduled_case([]))
        assert whole.summary.rejections == 1

        checkpoint = None
        with monkeypatch.context() as patch:
            patch.setattr(
                case_run, "solve_timestep", FailOnce(case_run.solve_timestep, at_attempt=3)
            )
            for item in run_case(build_scheduled_case([])):
                if item.rejections:
                    assert item.capture_checkpoint is not None
                    checkpoint = item.capture_checkpoint()
                    break
        assert checkpoint is not None and checkpoint.rejections == 1
        restarted = final(build_scheduled_case([]), restart=checkpoint)
        np.testing.assert_array_equal(
            restarted.state.reservoir.pressure, whole.state.reservoir.pressure
        )
        assert restarted.summary.ledger == whole.summary.ledger
        assert restarted.summary.steps == whole.summary.steps
        assert restarted.summary.rejections == whole.summary.rejections
