"""Builtin `Action` implementations."""

import typing

import attrs

from bores.errors import StopSimulation
from bores.schedule.base import Action, ModelT, ScheduleContext, is_carried_by_checkpoint
from bores.schedule.changes import is_logging_changes, log_change, time_label

__all__ = ["EndRun", "NoOp", "RunSequence"]


@attrs.frozen(kw_only=True, slots=True)
class EndRun(Action[ModelT]):
    """
    Ends the simulation unconditionally when applied. Pair with an event
    for a manual stop condition, the schedule-driven equivalent of
    The `END` keyword, separate from the automatic end-run an
    economic limit's own `end_run` flag can already raise.
    """

    edits_model: typing.ClassVar[bool] = False
    """Ending the run changes nothing in the model."""

    reason: str = "Schedule requested an end to the run."
    """Carried on the `StopSimulation` this action raises."""

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Always raises. Never returns.

        :param model: The model being scheduled against. Unused.
        :param context: The current moment's context, for the log.
        :raises StopSimulation: Always, with `reason` as its message.
        """
        if is_logging_changes():
            log_change(
                subject="The run",
                change=f"ends ({self.reason})",
                time=context.time,
                time_unit=time_label(context.unit_system),
            )
        raise StopSimulation(self.reason)


@attrs.frozen(kw_only=True, slots=True)
class NoOp(Action[ModelT]):
    """Does nothing. Useful as a placeholder, or to pair with an event you only want logged."""

    edits_model: typing.ClassVar[bool] = False
    """A no-op changes nothing in the model."""

    label: str | None = None
    """Optional note on what this no-op stands in for."""

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Returns `model` unchanged.

        :param model: The model being scheduled against.
        :param context: The current moment's context. Unused.
        :returns: `model`, unchanged.
        """
        return model


@attrs.frozen(kw_only=True, slots=True)
class RunSequence(Action[ModelT]):
    """Applies `actions` in order, threading the model through each in turn."""

    actions: tuple[Action[ModelT], ...] = attrs.field(converter=tuple)
    """Every action to apply, in order."""

    @property
    def carried_by_checkpoint(self) -> bool:
        """Whether every action of the sequence is carried by a `RunCheckpoint`."""
        return all(is_carried_by_checkpoint(action) for action in self.actions)

    def __call__(self, model: ModelT, context: ScheduleContext) -> ModelT:
        """
        Applies every one of `actions` in order.

        :param model: The model to change.
        :param context: The current moment's context.
        :returns: The model after every action in `actions` has run.
        """
        for action in self.actions:
            model = action(model, context)
        return model
