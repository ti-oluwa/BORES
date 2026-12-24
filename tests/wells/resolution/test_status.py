"""Tests for `bores.wells.resolution.status`."""

import numpy as np
import pytest

from bores.errors import ValidationError, WellConvergenceError
from bores.wells.resolution import status
from bores.wells.resolution.status import (
    FAILURES,
    NON_FINITE_DERIVATIVE,
    NOT_CONVERGED,
    OUTSIDE_VFP_TABLE,
    RESOLVED,
    SHUT,
    format_failure,
    raise_well_failures,
)


def get_code_values() -> list[int]:
    """Every integer constant of the module that names an outcome or a failure."""
    names = [
        name
        for name, value in vars(status).items()
        if name.isupper()
        and isinstance(value, int)
        and not name.startswith(("NOTICE_", "DETAIL_"))
        and name not in ("DETAIL_COLUMNS", "MAXIMUM_LISTED_FAILURES")
    ]
    return [getattr(status, name) for name in names]


class TestFailureRegistry:
    """Every failure code has a meaning, and every meaning writes its message."""

    def test_the_codes_are_distinct(self) -> None:
        values = get_code_values()
        assert len(values) == len(set(values))

    def test_every_code_that_is_not_an_outcome_has_an_entry(self) -> None:
        outcomes = {status.NOT_ATTEMPTED, RESOLVED, SHUT}
        assert set(get_code_values()) - outcomes == set(FAILURES)

    @pytest.mark.parametrize("code", sorted(FAILURES))
    def test_every_template_fills_from_a_row_of_details(self, code: int) -> None:
        message = format_failure(code=code, details=np.arange(6, dtype=np.float64) + 1.0)
        assert message
        assert "{" not in message

    @pytest.mark.parametrize("code", sorted(FAILURES))
    def test_the_failure_is_named_as_its_code_is(self, code: int) -> None:
        assert getattr(status, FAILURES[code].name) == code

    def test_only_a_solve_that_did_not_settle_is_tried_again(self) -> None:
        assert {code for code, failure in FAILURES.items() if failure.retries} == {NOT_CONVERGED}

    def test_a_vfp_table_that_cannot_be_inverted_names_the_numbers_it_was_asked_at(self) -> None:
        message = format_failure(code=OUTSIDE_VFP_TABLE, details=[500.0, 0.25, 3.0, 0.0, 7.0, 3])
        assert "VFP table 3" in message
        assert "flow rate 500.0" in message
        assert "water fraction 0.25" in message


class TestRaiseWellFailures:
    """A pass that left failed wells raises the first, in row order, naming the rest."""

    @staticmethod
    def describe(row: int) -> str:
        return f"Well 'W{row}': "

    def test_it_does_nothing_when_no_well_failed(self) -> None:
        raise_well_failures(
            statuses=np.array([RESOLVED, SHUT], dtype=np.int16),
            rows=[0, 1],
            details=np.zeros((2, 6)),
            describe=self.describe,
        )

    def test_one_failure_gives_its_message_alone(self) -> None:
        statuses = np.array([RESOLVED, NON_FINITE_DERIVATIVE], dtype=np.int16)
        with pytest.raises(WellConvergenceError) as raised:
            raise_well_failures(
                statuses=statuses, rows=[0, 1], details=np.zeros((2, 6)), describe=self.describe
            )
        assert str(raised.value) == (
            "Well 'W1': the derivatives of its connection rates are not finite."
        )

    def test_the_first_failure_in_the_order_given_decides_the_exception(self) -> None:
        statuses = np.array([NON_FINITE_DERIVATIVE, OUTSIDE_VFP_TABLE], dtype=np.int16)
        with pytest.raises(ValidationError):
            raise_well_failures(
                statuses=statuses, rows=[1, 0], details=np.zeros((2, 6)), describe=self.describe
            )
        with pytest.raises(WellConvergenceError):
            raise_well_failures(
                statuses=statuses, rows=[0, 1], details=np.zeros((2, 6)), describe=self.describe
            )

    def test_the_others_are_listed_by_name_and_code_and_counted_past_ten(self) -> None:
        count = 14
        statuses = np.full(count, NON_FINITE_DERIVATIVE, dtype=np.int16)
        with pytest.raises(WellConvergenceError) as raised:
            raise_well_failures(
                statuses=statuses,
                rows=range(count),
                details=np.zeros((count, 6)),
                describe=self.describe,
            )
        message = str(raised.value)
        assert message.startswith("Well 'W0': ")
        assert "13 other well(s) failed too" in message
        assert "Well 'W10' (NON_FINITE_DERIVATIVE)" in message
        assert "Well 'W11'" not in message
        assert "and 3 more" in message
