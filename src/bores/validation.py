"""
Model validation.

Every major model has a `validate` method. A model's `validate` runs the checks that concern
the model itself and then calls `validate` on each of the objects it holds, so validating the
top of a model validates the whole tree.

Checks that must hold for an object to exist at all still run when the object is built. `validate`
holds the further checks, such as ranges that are legal but suspicious, and checks that need two
parts of the model to be seen together.

Problems are collected in a `ValidationReport` rather than raised one at a time, so a single call
reports everything that is wrong. Called on its own, `validate` raises one `ValidationError` listing
every error, and logs the warnings. Called with the report of the model above it, it only adds its
findings and leaves raising to that model.
"""

import contextlib
import enum
import functools
import logging
import typing

import attrs

from bores.errors import ValidationError
from bores.types import Boolean

__all__ = ["Severity", "ValidationIssue", "ValidationReport", "validator"]

logger = logging.getLogger(__name__)


class Severity(enum.Enum):
    """How serious a validation finding is."""

    INFO = "info"
    """Worth knowing, needs no action."""

    WARNING = "warning"
    """Legal but suspicious. The run goes ahead."""

    ERROR = "error"
    """The model cannot give a meaningful result. A run should not start."""


@attrs.frozen(kw_only=True, slots=True)
class ValidationIssue:
    """A single validation finding."""

    severity: Severity
    """How serious the finding is."""

    source: str
    """The kind of object that reported it, such as `Rock` or `Timer`."""

    message: str
    """What is wrong, written for the person who built the model."""

    def __str__(self) -> str:
        return f"[{self.severity.value}] {self.source}: {self.message}"


@attrs.define(slots=True)
class ValidationReport:
    """Everything a validation pass found."""

    issues: list[ValidationIssue] = attrs.field(factory=list)
    """Every finding, in the order it was reported."""

    @property
    def errors(self) -> list[ValidationIssue]:
        """Returns the findings that stop a run."""
        return [issue for issue in self.issues if issue.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Returns the findings that are suspicious but allowed."""
        return [issue for issue in self.issues if issue.severity is Severity.WARNING]

    @property
    def passed(self) -> bool:
        """Returns whether no error was found."""
        return not self.errors

    def add(self, severity: Severity, source: typing.Any, message: str) -> None:
        """
        Records a finding.

        :param severity: How serious it is.
        :param source: The object reporting it, or a name for it.
        :param message: What is wrong.
        """
        name = source if isinstance(source, str) else type(source).__name__
        if any(i.severity is severity and i.message == message for i in self.issues):
            return
        self.issues.append(ValidationIssue(severity=severity, source=name, message=message))

    @contextlib.contextmanager
    def scope(self, label: str) -> typing.Generator[None, None, None]:
        """
        Labels every finding reported inside the block with where it was found.

        Use it when an object holds several of the same kind, such as one table per region, so
        a finding says which one it came from.

        :param label: Where the findings come from, such as `"PVT region 2"`.
        """
        start = len(self.issues)
        try:
            yield
        finally:
            for index in range(start, len(self.issues)):
                issue = self.issues[index]
                self.issues[index] = attrs.evolve(issue, source=f"{label} > {issue.source}")

    def info(self, source: typing.Any, message: str) -> None:
        """
        Records a finding that needs no action.

        :param source: The object reporting it, or a name for it.
        :param message: What is wrong, written for the person who built the model.
        """
        self.add(severity=Severity.INFO, source=source, message=message)

    def warn(self, source: typing.Any, message: str) -> None:
        """
        Records a finding that is suspicious but allowed.

        :param source: The object reporting it, or a name for it.
        :param message: What is wrong, written for the person who built the model.
        """
        self.add(severity=Severity.WARNING, source=source, message=message)

    def error(self, source: typing.Any, message: str) -> None:
        """
        Records a finding that stops a run.

        :param source: The object reporting it, or a name for it.
        :param message: What is wrong, written for the person who built the model.
        """
        self.add(severity=Severity.ERROR, source=source, message=message)

    def require(self, condition: Boolean, source: typing.Any, message: str) -> Boolean:
        """
        Records an error unless `condition` holds.

        :param condition: What must be true.
        :param source: The object reporting the error, or a name for it.
        :param message: What is wrong if `condition` does not hold.
        :returns: `condition`, so a check can skip what depends on it.
        """
        if not condition:
            self.error(source=source, message=message)
        return bool(condition)

    def conclude(
        self,
        *,
        error_type: type[ValidationError] = ValidationError,
        logged: typing.Container[str] = (),
    ) -> None:
        """
        Logs the warnings and raises if any error was found.

        :param error_type: The error to raise.
        :param logged: Messages of warnings already logged, which are not logged again.
        :raises ValidationError: Listing every error found.
        """
        for issue in self.warnings:
            if issue.message not in logged:
                logger.warning(str(issue))

        errors = self.errors
        if errors:
            lines = "\n".join(f"  - {issue.source}: {issue.message}" for issue in errors)
            raise error_type(f"Validation found {len(errors)} error(s):\n{lines}")

    def __str__(self) -> str:
        return (
            f"{type(self).__class__}({len(self.errors)} error(s), {len(self.warnings)} warning(s), "
            f"{len(self.issues)} finding(s))"
        )


ModelT = typing.TypeVar("ModelT")


@typing.overload
def validator(
    func: typing.Callable[[ModelT, ValidationReport], None], /
) -> typing.Callable[..., ValidationReport]: ...
@typing.overload
def validator(
    *, error_type: type[ValidationError]
) -> typing.Callable[
    [typing.Callable[[typing.Any, ValidationReport], None]], typing.Callable[..., ValidationReport]
]: ...


def validator(
    func: typing.Callable[[ModelT, ValidationReport], None] | None = None,
    /,
    *,
    error_type: type[ValidationError] = ValidationError,
) -> typing.Any:
    """
    Makes a function that adds findings to a report into a `validate` method.

    The method takes an optional report. With one, it adds to it and returns it. Without one,
    it starts its own, and raises `ValidationError` if it finds any error.

    :param func: The function to wrap. Leave it out to give `error_type`.
    :param error_type: The error raised when the method starts its own report and finds an error.
    """

    def decorate(
        func: typing.Callable[[ModelT, ValidationReport], None],
    ) -> typing.Callable[..., ValidationReport]:
        @functools.wraps(func)
        def validate(self: ModelT, report: ValidationReport | None = None) -> ValidationReport:
            if report is not None:
                func(self, report)
                return report

            report = ValidationReport()
            func(self, report)
            report.conclude(error_type=error_type)
            return report

        return validate

    if func is not None:
        return decorate(func)
    return decorate
