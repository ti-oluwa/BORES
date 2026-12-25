"""Tests for `bores.wells.resolution.status`."""

import ast
import pathlib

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
        and name not in ("DETAIL_COLUMNS", "MAXIMUM_LISTED_FAILURES", "FIRST_FAILURE_CODE")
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


WELL_KERNEL_FILES = [
    *sorted(pathlib.Path(status.__file__).parent.glob("**/*.py")),
    *sorted((pathlib.Path(status.__file__).parents[1] / "hydraulics").glob("*.py")),
    pathlib.Path(status.__file__).parents[1] / "runtime" / "workspace.py",
]
"""The files of the well pass, whose kernels must not raise a Python exception for a bad number."""


def get_jit_decorators(path: pathlib.Path) -> list[tuple[str, ast.Call | ast.Attribute]]:
    """The `numba.njit` decorators of a file, with the name of what each decorates."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if isinstance(target, ast.Attribute) and target.attr == "njit":
                    found.append((node.name, decorator))
    return found


class TestKernelErrorModel:
    """A kernel divides and takes roots the way numpy does, so that a bad number is a value."""

    @pytest.mark.parametrize("path", WELL_KERNEL_FILES, ids=lambda path: path.name)
    def test_every_kernel_of_the_well_pass_uses_the_numpy_error_model(
        self, path: pathlib.Path
    ) -> None:
        missing = []
        for name, decorator in get_jit_decorators(path):
            keywords = decorator.keywords if isinstance(decorator, ast.Call) else []
            models = [
                keyword.value.value
                for keyword in keywords
                if keyword.arg == "error_model" and isinstance(keyword.value, ast.Constant)
            ]
            if models != ["numpy"]:
                missing.append(name)
        assert missing == []


class TestKernelsDoNotRaise:
    """A kernel returns a value or a code for a bad number, never an exception or an assertion."""

    @pytest.mark.parametrize("path", WELL_KERNEL_FILES, ids=lambda path: path.name)
    def test_no_compiled_function_of_the_well_pass_raises_or_asserts(
        self, path: pathlib.Path
    ) -> None:
        jitted = {name for name, _ in get_jit_decorators(path)}
        offending = []
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and node.name in jitted:
                offending.extend(
                    node.name
                    for child in ast.walk(node)
                    if isinstance(child, ast.Raise | ast.Assert)
                )
        assert offending == []
