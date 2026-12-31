"""Tests for `bores.simulation.case.hints`."""

import attrs
import pytest

import bores.simulation.case.run as run_module
from bores.errors import ValidationError
from bores.profiling import (
    DIRECT_SOLVES,
    LINEAR_ITERATIONS,
    LINEAR_SOLVE,
    NEWTON_ITERATIONS,
    RunProfile,
)
from bores.simulation.case.hints import LARGE_ROWS, make_hints
from bores.simulation.case.results import RunSummary
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.simulation.runspec.options.output import OutputOptions
from tests.solvers.factories import make_tiny_case


def make_profile(*, iterations: int = 0, newton: int = 0, direct: int = 0) -> RunProfile:
    profile = RunProfile()
    profile.accepted[LINEAR_ITERATIONS] = iterations
    profile.accepted[NEWTON_ITERATIONS] = newton
    profile.accepted[DIRECT_SOLVES] = direct
    profile.accepted[LINEAR_SOLVE] = 1_000_000
    return profile


def get_codes(
    *,
    options: NewtonOptions | None = None,
    profile: RunProfile | None = None,
    active_cells: int = 1000,
    steps: int = 100,
    rejections: int = 0,
    profiled: bool = True,
) -> list[str]:
    hints = make_hints(
        options=options or NewtonOptions(),
        active_cells=active_cells,
        steps=steps,
        rejections=rejections,
        profile=(profile or make_profile()) if profiled else None,
    )
    return [hint.code for hint in hints]


class TestHintsOfARun:
    """Each hint is given when what it is about is seen, and not otherwise."""

    def test_a_run_with_nothing_wrong_has_none(self) -> None:
        assert get_codes(profile=make_profile(iterations=300, newton=100)) == []

    @pytest.mark.parametrize(
        ("keywords", "code"),
        [
            ({"options": NewtonOptions(linear_tolerance=1e-8)}, "TIGHT_TOLERANCE"),
            ({"active_cells": LARGE_ROWS}, "SECOND_STAGE_MEMORY"),
            ({"rejections": 50}, "CUT_STEPS"),
            ({"profiled": False}, "PROFILE_OFF"),
            ({"profile": make_profile(direct=2)}, "DIRECT_SOLVES"),
            ({"profile": make_profile(iterations=5000, newton=100)}, "HIGH_LINEAR_ITERATIONS"),
        ],
    )
    def test_it_is_told_of_what_is_seen(self, keywords: dict, code: str) -> None:
        assert get_codes(**keywords) == [code]

    def test_a_direct_run_has_no_hint_on_iterative_solves(self) -> None:
        options = NewtonOptions(linear_solver="direct")
        profile = make_profile(iterations=5000, newton=100, direct=100)
        assert get_codes(options=options, profile=profile, active_cells=LARGE_ROWS) == []


class TestTheSwitch:
    """`OutputOptions.hints` follows `BORES_HINTS` and is off without it."""

    @pytest.mark.parametrize(("value", "expected"), [(None, False), ("1", True), ("Off", False)])
    def test_its_default_comes_from_the_environment(
        self, value: str | None, expected: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if value is None:
            monkeypatch.delenv("BORES_HINTS", raising=False)
        else:
            monkeypatch.setenv("BORES_HINTS", value)
        assert OutputOptions().hints is expected

    def test_a_value_that_is_no_switch_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BORES_HINTS", "perhaps")
        with pytest.raises(ValidationError, match="BORES_HINTS"):
            OutputOptions()


class TestHintsOfACase:
    """A run holds its hints when they are on, and is not failed by drawing them."""

    @staticmethod
    def run(*, hints: bool) -> RunSummary:
        case, _, _ = make_tiny_case(name="dead_oil_water")
        output = attrs.evolve(case.runspec.output_options, hints=hints)
        case = attrs.evolve(case, runspec=attrs.evolve(case.runspec, output_options=output))
        *_, summary = case.run(profile=False, display="none")
        return summary

    def test_they_are_on_the_summary_only_when_on(self) -> None:
        assert [hint.code for hint in self.run(hints=True).hints] == ["PROFILE_OFF"]
        assert self.run(hints=False).hints == ()

    def test_a_failure_to_draw_them_does_not_fail_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(**_: object) -> None:
            raise RuntimeError("broken")

        monkeypatch.setattr(run_module, "make_hints", broken)
        summary = self.run(hints=True)
        assert summary.steps > 0
        assert summary.hints == ()
