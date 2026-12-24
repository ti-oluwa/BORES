"""How a step is solved: the Newton method and its linear solver, and how far a step may go."""

import typing
from collections.abc import Iterable, Sequence

import attrs
import numpy as np
from typing_extensions import Self

from bores.types import Boolean, Integer, Number, PreconditionerStr, SolverStr
from bores.updates import update
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = [
    "COMPILED_BORDER_SIZE_LIMIT",
    "MASS_BALANCE_TOLERANCE",
    "NEWTON_TOLERANCE",
    "RELAXED_NEWTON_TOLERANCE",
    "STRICT_WELL_NEWTON_ITERATIONS",
    "NewtonOptions",
    "StepLimitOptions",
]

NEWTON_TOLERANCE = 1e-4
"""
The default `NewtonOptions.newton_tolerance`, the `CNV` a step must reach. Reservoir simulators
take 1e-3. Against 1e-5, SPE1 and SPE3 with tubing take 6 to 8% fewer Newton iterations and end
within 1e-5 to 1e-4 of the same state.
"""

RELAXED_NEWTON_TOLERANCE = 1e-3
"""
The default `NewtonOptions.relaxed_newton_tolerance`, 10 times `NEWTON_TOLERANCE` as reservoir
simulators have it (a target of 1e-3 and a relaxed limit of 1e-2). On SPE1 it saves 5% of the
Newton iterations and moves the final state by under 1e-4. At 1e-2 it saves 10% and moves the
saturations by 2e-3.
"""

MASS_BALANCE_TOLERANCE = 1e-7
"""
The default `NewtonOptions.mass_balance_tolerance`, the `MB` a step must reach. Reservoir
simulators hold it far tighter than `CNV`, so loosening `CNV` does not loosen the mass balance.
"""

STRICT_WELL_NEWTON_ITERATIONS = 6
"""
The default `NewtonOptions.strict_well_newton_iterations`: the Newton iterations of a step in
which the wells are solved to `WellControlSpec.well_convergence_tolerance`. The later iterations of
a step use the relaxed tolerance, as OPM Flow's `strict-outer-iter-wells` does (its default is 6).
"""

COMPILED_BORDER_SIZE_LIMIT = 50_000_000
"""
The most entries `n * m` of the dense matrix `Y = M^-1 U` (`n` unknowns, `m` aquifer terms) a
compiled solve holds for an aquifer coupling, 400 MB. A system above it is solved by SciPy.
"""


def convert_solver_names(
    value: SolverStr | Iterable[SolverStr],
) -> SolverStr | tuple[SolverStr, ...]:
    """
    Turns the linear solver setting into a name or a tuple of names.

    :param value: A name, or any iterable of names (a list, a generator, ...).
    :returns: The name as it is, or the names as a tuple in the order given.
    """
    if isinstance(value, str):
        return value
    return tuple(value)


@attrs.frozen(kw_only=True, slots=True)
class NewtonOptions:
    """
    Newton-Raphson settings for the implicit solvers.

    Held on `RunSpec.newton_options`.
    """

    maximum_newton_iterations: Integer = attrs.field(
        default=10,
        validator=attrs.validators.and_(
            attrs.validators.ge(1),  # type: ignore[arg-type]
            attrs.validators.le(50),  # type: ignore[arg-type]
        ),
    )
    """Maximum Newton-Raphson non-linear iterations for implicit solvers."""

    minimum_newton_iterations: Integer = attrs.field(
        default=1,
        validator=attrs.validators.and_(
            attrs.validators.ge(0),  # type: ignore[arg-type]
            attrs.validators.le(50),  # type: ignore[arg-type]
        ),
    )
    """Newton updates a step takes before it can count as converged (`NEWTMN`). With 0, a step
    whose starting state already passes the tolerance is accepted unchanged, so the wells and the
    time-dependent terms never move the state. A step that reaches `maximum_newton_iterations`
    without converging is cut either way."""

    newton_tolerance: Number = attrs.field(
        default=NEWTON_TOLERANCE,
        validator=attrs.validators.and_(
            attrs.validators.ge(100.0 * np.finfo(np.float64).eps),  # type: ignore[arg-type]
            attrs.validators.le(1e-2),  # type: ignore[arg-type]
        ),
    )
    """Relative residual tolerance for Newton convergence in implicit solvers (`CNV`)."""

    mass_balance_tolerance: Number | None = attrs.field(
        default=MASS_BALANCE_TOLERANCE,
        validator=attrs.validators.optional(attrs.validators.gt(0.0)),  # type: ignore[arg-type]
    )
    """Tolerance of the mass balance error `MB`, `None` to use `newton_tolerance`. Reservoir
    simulators hold `MB` far tighter than `CNV` (`1e-7` against `1e-3`)."""

    relaxed_newton_tolerance: Number | None = attrs.field(
        default=RELAXED_NEWTON_TOLERANCE,
        validator=attrs.validators.optional(attrs.validators.gt(0.0)),  # type: ignore[arg-type]
    )
    """A looser `CNV` that is allowed in a small part of the pore volume (`XXXCNV` in a deck),
    `None` for none. A step converges if its `CNV` is within `newton_tolerance`, or within this
    over no more than `relaxed_pore_volume_fraction` of the pore volume."""

    relaxed_pore_volume_fraction: Number = attrs.field(
        default=0.03,
        validator=attrs.validators.and_(
            attrs.validators.ge(0.0),  # type: ignore[arg-type]
            attrs.validators.le(1.0),  # type: ignore[arg-type]
        ),
    )
    """The part of the pore volume whose `CNV` may be above `newton_tolerance` while it is within
    `relaxed_newton_tolerance`."""

    strict_well_newton_iterations: Integer = attrs.field(
        default=STRICT_WELL_NEWTON_ITERATIONS,
        validator=attrs.validators.ge(0),  # type: ignore[arg-type]
    )
    """
    The Newton iterations of a step in which the wells are solved to
    `WellControlSpec.well_convergence_tolerance`. From the next iteration on they are solved to
    `WellControlSpec.relaxed_well_convergence_tolerance`, which saves the late iterations of a
    step the cost of pinning the wells down while the reservoir is still moving. `0` relaxes the
    wells from the first iteration, and a number above `maximum_newton_iterations` never does.
    """

    maximum_newton_saturation_change: Number = attrs.field(
        default=0.2,
        validator=attrs.validators.and_(
            attrs.validators.gt(0.0),
            attrs.validators.le(1.0),
        ),
    )
    """
    The largest change of a saturation in a cell in one Newton iteration. A larger update is
    cut back to it, which keeps the upwind directions from flipping back and forth.
    """

    maximum_pressure_change_relative: Number = attrs.field(
        default=1.0,
        validator=attrs.validators.and_(
            attrs.validators.gt(0.0),
            attrs.validators.le(1.0),
        ),
    )
    """Largest pressure change of a cell in one Newton iteration, as a fraction of its pressure."""

    maximum_ratio_change_relative: Number = attrs.field(
        default=1.0,
        validator=attrs.validators.gt(0.0),
    )
    """
    Largest change of a dissolved or vaporized ratio that is an unknown, in one Newton iteration,
    as a fraction of the larger of its value and its saturated value.
    """

    linear_solver: SolverStr | Sequence[SolverStr] = attrs.field(
        default="auto", converter=convert_solver_names
    )
    """
    Solver(s) of the linear system of each Newton iteration (several are tried in order). A list,
    a generator or any other iterable of names is stored as a tuple, since the names are read
    more than once.
    `"direct"` is a sparse LU: exact, and the reference iterative solvers are checked against.
    `"auto"` solves a system of up to `direct_solve_row_limit` unknowns with the compiled BiCGSTAB
    at `linear_tolerance` (the forcing term is not used there, as a loose solve costs Newton
    iterations on a small system) and falls back to the sparse LU if that does not converge or
    cannot run compiled (see `use_compiled_solver`). Above the limit it is BiCGSTAB then GMRES at
    the forcing tolerance, where the cost of the sparse LU grows much faster than the unknowns.
    An explicit `"direct"` is always the sparse LU.
    """

    direct_solve_row_limit: Integer = attrs.field(default=5000, validator=attrs.validators.ge(1))
    """
    The most unknowns (rows of the Jacobian) for which `linear_solver="auto"` takes the small
    system path: compiled BiCGSTAB at `linear_tolerance`, then the sparse LU if it fails. A system
    that cannot run compiled (`use_compiled_solver` off, a preconditioner other than
    `"block_ilu"`, or not three unknowns per cell) is solved by the sparse LU up to this limit and
    iterated on above it, so the limit is where the sparse LU stops being affordable.
    """

    serial_row_limit: Integer = attrs.field(default=4096, validator=attrs.validators.ge(0))
    """
    The most rows (active cells) for which a step runs its compiled kernels on one thread. On a
    small system the cost of waking the other threads is more than a kernel takes. Zero always
    uses all of them.
    """

    use_compiled_solver: Boolean = True
    """
    Whether the compiled form of a solver (`"bicgstab"`, `"gmres"`, `"lgmres"` or `"gcrotmk"`)
    is used when the system has 3x3 blocks and `linear_preconditioner` is `"block_ilu"`. It
    is 2 to 4 times faster than SciPy's on a small system and about 1.1 times on a large one
    (Norne), where the preconditioner dominates. It solves to `linear_tolerance` (or the forcing
    term) like every other solver. `linear_scaling` works with it: the scaled matrix is put back
    into blocks and the solution is unscaled. `linear_solver="auto"` uses it for a small system too, at
    `linear_tolerance`, and with it off a small system is solved by the sparse LU. An unscaled aquifer coupling runs compiled too, as a low-rank term of the matrix
    (`U Λ V^T`) with a Woodbury correction in the preconditioner, up to
    `compiled_border_size_limit`. A solve that does not converge in `maximum_linear_iterations`
    (restart cycles for all but BiCGSTAB) is solved by SciPy, and so is one above that limit.
    """

    reuse_factorization: Boolean = False
    """
    Whether the compiled solves of one Newton loop keep the block ILU(0) of an iteration and
    precondition the next iterations' matrices with it, instead of factoring each. The first solve
    of a step always factors, and so does one that follows a solve of more than
    `factorization_refresh_iterations` iterations. A reused factorization that fails to converge is
    replaced by a fresh one before the solve is given up.
    """

    factorization_refresh_iterations: Integer = attrs.field(
        default=6, validator=attrs.validators.ge(0)
    )
    """The most iterations a solve may take for the next one to reuse its factorization."""

    linear_preconditioner: PreconditionerStr | None = "block_ilu"
    """Preconditioner of the iterative linear solvers, ignored by `"direct"`."""

    compiled_solver_enabled: bool = attrs.field(
        init=False,
        eq=False,
        repr=False,
        default=attrs.Factory(
            lambda self: bool(
                self.use_compiled_solver and self.linear_preconditioner == "block_ilu"
            ),
            takes_self=True,
        ),
    )
    """
    Whether a Krylov solve of a system of 3x3 blocks runs compiled: `use_compiled_solver` with
    `linear_preconditioner="block_ilu"`. It is derived when the options are made, also by `update`
    and `attrs.evolve`, so it cannot be set.
    """

    compiled_border_size_limit: Integer = attrs.field(
        default=COMPILED_BORDER_SIZE_LIMIT, validator=attrs.validators.ge(0)
    )
    """
    The most entries `n * m` (unknowns times aquifer terms) of the dense `Y = M^-1 U` that a
    compiled solve of a system with an aquifer coupling may hold, 8 bytes each. A system above it
    is solved by SciPy. Zero sends every system with an aquifer to SciPy.
    """

    linear_scaling: (
        typing.Literal["row", "column", "diagonal"]
        | tuple[typing.Literal["row", "column", "diagonal"], ...]
        | None
    ) = None
    """
    Scaling applied to the Jacobian and right-hand side of each Newton iteration before the linear

    solve, in the order given (`"row"`, `"column"`, `"diagonal"`). The solution is unscaled

    afterwards. `None` solves the system as assembled.
    """

    linear_tolerance: Number = attrs.field(default=1e-8, validator=attrs.validators.gt(0.0))
    """Relative residual an iterative linear solve must reach."""

    eisenstat_walker: Boolean = True
    """
    Whether an iterative linear solve is held to a tolerance that follows the Newton iteration
    (Eisenstat and Walker's second choice, `0.9 (r_k / r_{k-1})^2`, kept between
    `linear_tolerance` and `maximum_forcing_term`), not to `linear_tolerance` every time. Far from
    the solution the update need not be exact. A direct solve ignores it.
    """

    maximum_forcing_term: Number = attrs.field(default=0.1, validator=attrs.validators.gt(0.0))
    """The loosest relative residual `eisenstat_walker` lets an iterative solve stop at."""

    maximum_linear_iterations: Integer = attrs.field(default=200, validator=attrs.validators.ge(1))
    """Iteration limit of each iterative linear solver."""

    fallback_to_direct: Boolean = True
    """Whether a Newton iteration whose iterative solvers all fail is solved directly instead."""

    switch_tolerance: Number = attrs.field(
        default=1e-6,
        validator=attrs.validators.gt(0.0),
    )
    """How far a cell must pass the edge of its regime before its primary variable switches."""

    maximum_switches_per_step: Integer = attrs.field(
        default=8,
        validator=attrs.validators.and_(
            attrs.validators.ge(1),  # type: ignore[arg-type]
            attrs.validators.le(100),  # type: ignore[arg-type]
        ),
    )
    """Switches of one cell in one time step, after which its variable is held."""

    newton_stagnation_patience: Integer = attrs.field(
        default=4,
        validator=attrs.validators.ge(1),
    )
    """
    How many Newton iterations in a row may fail to reduce the worst residual by at least
    `newton_stagnation_improvement_threshold` before the step is declared stagnated and failed,
    so it is retried with a smaller time step. Lower values give up sooner, higher values put up
    with slow convergence for longer.
    """

    newton_stagnation_improvement_threshold: Number = attrs.field(
        default=0.005,
        validator=attrs.validators.gt(0),
    )
    """
    The smallest relative reduction of the worst residual between two Newton iterations that
    counts as progress: an iteration with `worst_k > worst_{k-1} * (1 - threshold)` is
    non-improving. The default `0.005` asks for at least 0.5% per iteration. Larger values are
    stricter and declare stagnation sooner.
    """

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Warns about Newton settings that make a nonlinear solve unlikely to converge or to be trusted.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        if self.newton_tolerance >= 1e-2:
            report.warn(
                source=self,
                message=f"`newton_tolerance` ({self.newton_tolerance:g}) is very loose.",
            )
        if self.maximum_newton_saturation_change > 1.0:
            report.warn(
                source=self,
                message="`maximum_newton_saturation_change` is above 1, so it limits nothing.",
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
class StepLimitOptions:
    """
    How much a time step may change the state before it is rejected or cut.

    Held on `RunSpec.step_limit_options`.
    """

    maximum_pressure_change: Number = attrs.field(default=1000.0, validator=attrs.validators.ge(0))
    """
    The most the pressure of any cell may change in one time step, in the pressure unit of the
    run's unit system (psi in `FIELD`). A converged step that changes more is rejected and the
    step is cut, which also keeps density, viscosity and well control from jumping within a step.
    `0` sets no limit.
    """

    maximum_saturation_change: Number = attrs.field(default=0.0, validator=attrs.validators.ge(0))
    """
    The most the saturation of any phase of any cell may change in one time step (a fraction, so
    `0.2` is twenty saturation points). A converged step that changes more is rejected and the
    step is cut. The timer also sizes the next step to stay within it. `0` sets no limit.
    """

    def convert(self, *, pressure_factor: Number) -> "StepLimitOptions":
        """
        Returns the limits in another unit system.

        :param pressure_factor: What to multiply a pressure by to express it in the new unit system.
        :returns: The limits, with the pressure change converted. The rest are dimensionless.
        """
        return attrs.evolve(
            self, maximum_pressure_change=scale(self.maximum_pressure_change, pressure_factor)
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that the limits are numbers a step can be held to.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for name in ("maximum_pressure_change", "maximum_saturation_change"):
            value = getattr(self, name)
            report.require(
                condition=0.0 <= value < np.inf,
                source=self,
                message=f"`{name}` must be finite and not negative, or 0 for no limit, not {value}.",
            )
        if 1.0 <= self.maximum_saturation_change < np.inf:
            report.warn(
                source=self,
                message=f"`maximum_saturation_change` is {self.maximum_saturation_change:g}, and no "
                "saturation can change by more than 1, so it limits nothing.",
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
