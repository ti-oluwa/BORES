"""What a run writes and reports."""

import enum
import os
import typing

import attrs
from typing_extensions import Self

from bores.errors import ValidationError
from bores.profiling import PROFILE_FALSE_WORDS, PROFILE_TRUE_WORDS, default_profile
from bores.types import Boolean, Integer, Number
from bores.updates import update
from bores.validation import ValidationReport, validator

__all__ = [
    "HINTS_ENVIRONMENT_VARIABLE",
    "NON_FINITE_STATE_ACTION",
    "MessageLimits",
    "NonFiniteStateAction",
    "OutputOptions",
    "RFTRequest",
    "ReportRequest",
    "default_hints",
]


class NonFiniteStateAction(enum.Enum):
    """What a run does when a model state it builds holds a value that is not finite."""

    END = "end"
    """End the run with an error that names the field and the first cell. The states yielded so far stay with the caller."""

    WARN = "warn"
    """Warn once for the state, naming the field and the first cell, and go on with the run."""


NON_FINITE_STATE_ACTION = NonFiniteStateAction.END
"""The default of `OutputOptions.non_finite_state_action`."""


HINTS_ENVIRONMENT_VARIABLE = "BORES_HINTS"
"""The environment variable that sets whether runs give setup hints when their spec does not say.
It reads `1`, `true`, `on`, `yes` or `0`, `false`, `off`, `no`, in any case."""


def default_hints() -> Boolean:
    """
    Whether runs give setup hints unless a spec says otherwise.

    :returns: What `HINTS_ENVIRONMENT_VARIABLE` says, `False` when it is not set.
    :raises ValidationError: If it is set to something that is not a switch.
    """
    value = os.environ.get(HINTS_ENVIRONMENT_VARIABLE)
    if value is None:
        return False
    word = value.strip().lower()
    if word in PROFILE_TRUE_WORDS or word in PROFILE_FALSE_WORDS:
        return word in PROFILE_TRUE_WORDS
    raise ValidationError(
        f"The environment variable {HINTS_ENVIRONMENT_VARIABLE} is {value!r}, which is not a "
        f"switch. Use one of {sorted(PROFILE_TRUE_WORDS)} to have hints or "
        f"{sorted(PROFILE_FALSE_WORDS)} to not."
    )


@attrs.frozen(kw_only=True, slots=True)
class MessageLimits:
    """How many messages of each kind are printed, and how many of each stop the run (`MESSAGES`)."""

    message_print_limit: Integer = 1_000_000
    """Most ordinary messages printed."""

    comment_print_limit: Integer = 1_000_000
    """Most comments printed."""

    warning_print_limit: Integer = 10_000
    """Most warnings printed."""

    problem_print_limit: Integer = 100
    """Most problems printed."""

    error_print_limit: Integer = 100
    """Most errors printed."""

    bug_print_limit: Integer = 100
    """Most bugs printed."""

    message_stop_limit: Integer = 1_000_000
    """Ordinary messages after which the run stops."""

    comment_stop_limit: Integer = 1_000_000
    """Comments after which the run stops."""

    warning_stop_limit: Integer = 10_000
    """Warnings after which the run stops."""

    problem_stop_limit: Integer = 100
    """Problems after which the run stops."""

    error_stop_limit: Integer = 10
    """Errors after which the run stops."""

    bug_stop_limit: Integer = 1
    """Bugs after which the run stops."""

    group_print_limit: Integer = 10
    """Most messages of one group printed."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that no message limit is negative.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for field in attrs.fields(type(self)):
            value = getattr(self, field.name)
            report.require(
                condition=value >= 0, source=self, message=f"`{field.name}` cannot be negative."
            )

    def update(self, **changes: typing.Any) -> Self:
        """
        Returns a copy with the fields given changed, each as a new value or a function of the
        current one. See `bores.update`.

        :param changes: The fields to change, by name.
        :returns: The new object, or this one if nothing changes.
        :raises ValidationError: If a name is not a field that can be updated, or the result is
            not valid.
        """
        return update(self, **changes)


@attrs.frozen(kw_only=True, slots=True)
class ReportRequest:
    """One request in the deck for something to be reported, and from when it applies."""

    keyword: str
    """The keyword that made the request (`RPTPROPS`, `RPTSOL`, `RPTRST` or `RPTSCHED`)."""

    time: Number
    """When the request takes effect, in the time unit of the unit system (0 for the start)."""

    mnemonics: tuple[tuple[str, Number | None], ...]
    """The mnemonics asked for with their level, `None` where the mnemonic has no level, in the order written."""

    flags: tuple[Number | None, ...] = ()
    """The positional integers of an old-style request, `None` where a position is left to its
    default."""


@attrs.frozen(kw_only=True, slots=True)
class RFTRequest:
    """One request in the deck for the RFT of wells."""

    time: Number
    """When the request takes effect, in the time unit of the unit system (0 for the start)."""

    wells: tuple[str, ...]
    """The names or patterns of the wells, empty for every well."""

    mode: str
    """
    `"YES"` once, `"REPT"` at every report step from then, `"TIMESTEP"` at every time step from
    then, `"FOPN"` when the well first opens, `"NO"` no more, or `"WRFT"`, which is once, or when
    the well first opens for one that is not open.
    """


@attrs.frozen(kw_only=True, slots=True)
class OutputOptions:
    """
    What a run reports while it advances.

    Held on `RunSpec.output_options`.

    `output_frequency` and `output_at_report_times` decide which states a run yields for
    `yield_states=True`. The file and format flags and the report requests decide what a run
    given `outputs=True` or a directory writes. The echo flags and message limits are loaded from
    the deck and not read yet.
    """

    output_frequency: Integer = attrs.field(default=1, validator=attrs.validators.ge(1))
    """How many accepted time steps pass between the model states a run yields."""

    output_at_report_times: Boolean = True
    """
    Whether a state is also output at every report time of the case (a `TSTEP` or `DATES`

    boundary of a deck), whatever `output_frequency` says. The timer lands on each of them.
    """

    non_finite_state_action: NonFiniteStateAction = NON_FINITE_STATE_ACTION
    """
    What a run does when a model state it builds holds a value that is not finite (`NaN` or
    infinity) in a field that must be finite: the pressure, the saturations, the dissolved and
    vaporized ratios and the masses. The solve is not affected, as it checks its own residual, so
    `WARN` lets a run that solves go on and still reports the state.
    """

    profile: Boolean = attrs.field(factory=default_profile)
    """
    Whether a run times its phases and counts its work (`RunSummary.profile`,
    `StepReport.profile`). A run's own `profile` argument takes the place of it. Its default is
    set by the environment variable `BORES_PROFILE` and is on without it.
    """

    hints: Boolean = attrs.field(factory=default_hints)
    """
    Whether a run draws hints on its setup when it ends (`RunSummary.hints`, logged at `INFO`).
    They advise and change nothing. Its default is set by the environment variable `BORES_HINTS`
    and is off without it.
    """

    echo_input: Boolean = True
    """Whether the input is echoed to the log as it is read (`NOECHO` turns it off)."""

    formatted_input: Boolean = False
    """Whether input files are formatted rather than binary (`FMTIN`)."""

    formatted_output: Boolean = False
    """Whether output files are formatted rather than binary (`FMTOUT`)."""

    unified_input: Boolean = False
    """Whether restart input comes from one unified file (`UNIFIN`)."""

    unified_output: Boolean = False
    """Whether restart output goes to one unified file (`UNIFOUT`)."""

    multiple_restart_files: Boolean = False
    """Whether the deck asks for one restart file for each report step (`MULTOUT`)."""

    summary_at_reports_only: Boolean = False
    """Whether the summary is written only at report steps (`RPTONLY`, which `RPTONLYO` turns off)."""

    write_initial_file: Boolean = False
    """Whether the initial file of static properties is written (`INIT`)."""

    write_grid_file: Boolean = False
    """Whether the grid geometry file is written (`GRIDFILE` with its first item set)."""

    write_extended_grid_file: Boolean = True
    """Whether the extended grid geometry file is written, unless `GRIDFILE` turns its second item
    off."""

    brine_as_oil: Boolean = False
    """
    Whether the summary reports brine as oil, as a CO2 storage deck that declares `OIL GAS CO2STOR`
    names it. The brine's volumes, saturation and dissolved gas are then `FOIP`, `ROIP`, `BOSAT`
    and `BRS`, and the water ones are zero.
    """

    from_deck: Boolean = False
    """Whether these were read from a deck, whose keywords then say which files a run that asks
    for `outputs` writes. Without it the defaults of `OutputPlan` are taken."""

    file_name: str | None = None
    """The base name of the output files of the case, the name of the deck's file, or `None` to
    take one from the case's title."""

    write_run_summary: Boolean = False
    """Whether a run summary is written (`RUNSUM`)."""

    message_limits: MessageLimits | None = None
    """How many of each kind of message are printed and how many stop the run (`MESSAGES`). `None` when the deck sets none."""

    report_requests: tuple[ReportRequest, ...] = ()
    """What the deck asks to have reported and when (`RPTPROPS`, `RPTSOL`, `RPTRST`, `RPTSCHED`), ordered by the time they take effect."""

    rft_requests: tuple[RFTRequest, ...] = ()
    """What the deck asks for the RFT of wells (`WRFT`, `WRFTPLT`), in the order they take
    effect."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the message limits, if any.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        if self.message_limits is not None:
            self.message_limits.validate(report=report)

    def update(self, **changes: typing.Any) -> Self:
        """
        Returns a copy with the fields given changed, each as a new value or a function of the
        current one. See `bores.update`.

        :param changes: The fields to change, by name.
        :returns: The new object, or this one if nothing changes.
        :raises ValidationError: If a name is not a field that can be updated, or the result is
            not valid.
        """
        return update(self, **changes)
