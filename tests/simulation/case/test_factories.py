"""Tests for `bores.simulation.case.factories`. SPE1 built with it is in `tests/integration`."""

import pytest

import bores
from bores.errors import ValidationError


class TestBuildCase:
    """What is missing to make a case is said plainly."""

    @pytest.mark.parametrize(
        "arguments,message",
        [
            ({}, "one of"),
            ({"equilibrium": object(), "initial_state": object()}, "one of"),
            ({"equilibrium": object(), "report_times": []}, "empty"),
            ({"equilibrium": object(), "quantities": [object()]}, "report_times"),
        ],
    )
    def test_a_case_that_cannot_be_built_is_refused(self, arguments: dict, message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            bores.build_case(
                title="case",
                reservoir=None,  # type: ignore[arg-type]
                pvt=None,  # type: ignore[arg-type]
                satfunc=None,  # type: ignore[arg-type]
                temperature=200.0,
                **arguments,
            )
