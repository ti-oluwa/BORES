"""How much memory a run may use."""

import typing

import attrs
from typing_extensions import Self

from bores.types import Boolean, Number
from bores.updates import update
from bores.validation import ValidationReport, validator

__all__ = ["MemoryOptions"]


@attrs.frozen(kw_only=True, slots=True)
class MemoryOptions:
    """
    The memory a run may use, held on `RunSpec.memory_options`.

    The limit is on the memory of the whole process (its resident set): the smaller of
    `maximum_memory` and `memory_fraction` of what the process could hold, which is what it holds
    now plus what the system, or the container the process runs in, has free. A run is also held to
    leaving `minimum_free_memory` free on the machine, which other processes can take while it
    runs. A run whose estimated need is over either is refused before it allocates anything, and a
    run that grows past either is stopped between steps. Both raise `MemoryLimitError`.
    """

    limit_memory: Boolean = True
    """Whether the run is held to a limit at all. `False` costs the run nothing, not even a reading."""

    maximum_memory: Number | None = None
    """The most memory in bytes the process may hold. `None` for no absolute limit."""

    memory_fraction: Number | None = None
    """
    The part of the memory the process could hold that the run may use, between 0 (not included)
    and 1. `None` uses the `MEMORY_FRACTION` constant. It is not applied where the available memory
    cannot be read.
    """

    minimum_free_memory: Number | None = None
    """
    The memory in bytes the system, or the container, must keep free: a run stops when less than
    this is available, whatever its own use. `None` uses the `MEMORY_RESERVE` constant and `0`
    turns the check off.
    """

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that the limits are positive and the fraction is at most 1.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        report.require(
            condition=self.maximum_memory is None or self.maximum_memory > 0,
            source=self,
            message=f"`maximum_memory` must be positive or `None`, not {self.maximum_memory}.",
        )
        report.require(
            condition=self.minimum_free_memory is None or self.minimum_free_memory >= 0,
            source=self,
            message=(
                "`minimum_free_memory` must be at least 0 or `None`, not "
                f"{self.minimum_free_memory}."
            ),
        )
        fraction = self.memory_fraction
        report.require(
            condition=fraction is None or 0 < fraction <= 1,
            source=self,
            message=f"`memory_fraction` must be above 0 and at most 1, or `None`, not {fraction}.",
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
