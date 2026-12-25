"""Tests for `bores.solvers.linear.status`."""

import pytest

from bores.errors import SimulationError
from bores.solvers.linear import status


class TestDescribeFailure:
    """The message of each failure code."""

    @pytest.mark.parametrize("code", sorted(status.FAILURES))
    def test_every_failure_code_has_a_message(self, code: int) -> None:
        text = status.describe_failure(code=code, iterations=7, residual=0.5, target=1e-4, row=3)

        assert text
        assert "{" not in text

    def test_the_numbers_the_failure_kept_are_in_the_message(self) -> None:
        text = status.describe_failure(
            code=status.ITERATION_LIMIT, iterations=200, residual=0.25, target=1e-4
        )

        assert "200" in text
        assert "0.25" in text
        assert "0.0001" in text or "1e-04" in text

    def test_an_unknown_code_is_named_not_raised(self) -> None:
        assert "999" in status.describe_failure(code=999)

    def test_failure_codes_are_above_the_outcomes(self) -> None:
        assert all(code >= status.FIRST_FAILURE_CODE for code in status.FAILURES)
        assert status.CONVERGED < status.FIRST_FAILURE_CODE


class TestRaiseLinearFailure:
    """The error of a solve whose attempts all failed."""

    def test_the_message_lists_the_attempts_in_order(self) -> None:
        attempts = [
            status.Attempt(
                solver="bicgstab",
                preconditioner="cpr",
                code=status.ITERATION_LIMIT,
                iterations=200,
                residual=0.1,
                target=1e-4,
            ),
            status.Attempt(solver="gmres", preconditioner="cpr", code=status.STAGNATED),
            status.Attempt(solver="direct", preconditioner=None, code=status.SINGULAR_MATRIX),
        ]

        with pytest.raises(SimulationError) as error:
            status.raise_linear_failure(attempts=attempts, size=300)

        message = str(error.value)
        assert message.index("bicgstab with cpr") < message.index("gmres with cpr")
        assert message.index("gmres with cpr") < message.index("direct found")
        assert "300 unknowns" in message

    def test_a_long_list_is_cut_and_counted(self) -> None:
        attempts = [
            status.Attempt(solver="bicgstab", preconditioner="cpr", code=status.STAGNATED)
        ] * (status.MAXIMUM_LISTED_ATTEMPTS + 3)

        with pytest.raises(SimulationError, match="and 3 more attempts"):
            status.raise_linear_failure(attempts=attempts, size=10)

    def test_no_attempt_says_so(self) -> None:
        with pytest.raises(SimulationError, match="no solver was tried"):
            status.raise_linear_failure(attempts=[], size=10)
