"""
Hints on the setup of a run, drawn from what it holds when it ends. They advise and change nothing.
"""

import typing

import attrs

from bores.profiling import (
    DIRECT_SOLVES,
    LINEAR_ITERATIONS,
    LINEAR_SOLVE,
    NEWTON_ITERATIONS,
    RunProfile,
)
from bores.simulation.runspec.options.newton import LINEAR_TOLERANCE, NewtonOptions
from bores.types import Integer, Number

__all__ = [
    "HIGH_ITERATIONS_PER_SOLVE",
    "LARGE_ROWS",
    "Hint",
    "make_hints",
]

HIGH_ITERATIONS_PER_SOLVE = 20
"""The linear iterations per Newton iteration above which a run is told its solves are costly."""

LARGE_ROWS = 100_000
"""The active cells from which the memory of the second stage of CPR is worth a hint."""

WASTED_STEP_SHARE = 0.2
"""The share of step attempts cut above which a run is told of them."""

MINIMUM_CUT_STEPS = 5
"""The cut steps below which their share says nothing."""


@attrs.frozen
class Hint:
    """A piece of advice on the setup of a run."""

    code: str
    """What the hint is about, for code that reads hints."""

    message: str
    """What was seen and what could be tried."""

    setting: str
    """The `NewtonOptions` field, run argument or deck item a user would change."""

    values: typing.Mapping[str, Number] = attrs.field(factory=dict)
    """The numbers the hint was drawn from."""


def make_hints(
    *,
    options: NewtonOptions,
    active_cells: Integer,
    steps: Integer,
    rejections: Integer,
    profile: RunProfile | None,
) -> tuple[Hint, ...]:
    """
    Draws the hints of a run from its options, its size and its profile.

    :param options: The Newton options the run started with.
    :param active_cells: The active cells of the model.
    :param steps: The accepted steps.
    :param rejections: The steps cut and retried.
    :param profile: The run profile, `None` for a run that was not profiled.
    :returns: The hints, none for a run nothing is to be said about.
    """
    hints: list[Hint] = []
    preconditioners = options.get_preconditioner_chain()
    iterative = options.get_solver_chain() != ("direct",)

    if options.linear_tolerance < LINEAR_TOLERANCE / 10:
        hints.append(
            Hint(
                code="TIGHT_TOLERANCE",
                message=(
                    f"`linear_tolerance` is {options.linear_tolerance:g}. The default "
                    f"{LINEAR_TOLERANCE:g} takes fewer linear iterations, and results at it "
                    "agreed with a reference on the SPE cases. It can take more Newton "
                    "iterations, so compare run times."
                ),
                setting="linear_tolerance",
                values={"linear_tolerance": options.linear_tolerance},
            )
        )

    second_stage = options.linear_options.cpr.second_stage
    if (
        iterative
        and active_cells >= LARGE_ROWS
        and preconditioners[0] == "cpr"
        and second_stage == "block_ilu0"
    ):
        hints.append(
            Hint(
                code="SECOND_STAGE_MEMORY",
                message=(
                    f"The model has {active_cells} active cells. The CPR second stage "
                    '`"block_dilu"` holds no copy of the matrix, which saves about a third of '
                    "the solver's memory."
                ),
                setting="linear_options",
                values={"active_cells": active_cells},
            )
        )

    attempts = steps + rejections
    if rejections >= MINIMUM_CUT_STEPS and rejections > WASTED_STEP_SHARE * attempts:
        hints.append(
            Hint(
                code="CUT_STEPS",
                message=(
                    f"{rejections} of {attempts} step attempts were cut. The warnings of the run "
                    "name the reasons. A smaller first step or maximum step may waste less."
                ),
                setting="TUNING",
                values={"rejections": rejections, "steps": steps},
            )
        )

    if profile is None:
        hints.append(
            Hint(
                code="PROFILE_OFF",
                message="Hints on the linear solves need the run profile, which is off.",
                setting="profile",
            )
        )
        return tuple(hints)

    if not iterative:
        return tuple(hints)

    direct_solves = profile.count(DIRECT_SOLVES)
    if direct_solves:
        hints.append(
            Hint(
                code="DIRECT_SOLVES",
                message=(
                    f"{direct_solves} linear systems were solved by sparse factorization after "
                    "every iterative attempt failed, which is slow on a large model. The "
                    "warnings of the run name the failures."
                    + (
                        ""
                        if preconditioners[0] == "cpr"
                        else ' The default preconditioner chain starts with `"cpr"`.'
                    )
                ),
                setting="linear_preconditioner",
                values={"direct_solves": direct_solves},
            )
        )

    newton_iterations = profile.count(NEWTON_ITERATIONS)
    if not newton_iterations:
        return tuple(hints)

    per_solve = profile.count(LINEAR_ITERATIONS) / newton_iterations
    timed = profile.timed_seconds()
    share = profile.seconds(LINEAR_SOLVE) / timed if timed > 0 else 0.0
    if per_solve > HIGH_ITERATIONS_PER_SOLVE and share > 0.5:
        advice = (
            'Try `linear_preconditioner="cpr"`, the default.'
            if preconditioners[0] != "cpr"
            else (
                'A K-cycle (`cycle="k"` of the CPR pressure solve) with `linear_solver="fgmres"` '
                "is the stronger option. It takes fewer iterations but each costs more, so "
                "compare run times."
            )
        )
        hints.append(
            Hint(
                code="HIGH_LINEAR_ITERATIONS",
                message=(
                    f"The linear solves took {per_solve:.0f} iterations per Newton iteration and "
                    f"{share:.0%} of the timed work. {advice}"
                ),
                setting="linear_preconditioner",
                values={"iterations_per_solve": per_solve, "linear_solve_share": share},
            )
        )
    return tuple(hints)
