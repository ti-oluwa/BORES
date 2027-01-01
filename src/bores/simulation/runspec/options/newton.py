"""How a step is solved: the Newton method and its linear solver, and how far a step may go."""

import typing
from collections.abc import Sequence

import attrs
import numpy as np
from typing_extensions import Self

from bores.errors import ValidationError
from bores.simulation.runspec.options.linear import (
    DEFAULT_PRECONDITIONERS,
    FLEXIBLE_SOLVER_NAMES,
    ITERATIVE_SOLVER_NAMES,
    PRECONDITIONER_NAMES,
    LinearOptionSet,
    resolve_linear_options,
)
from bores.types import (
    Boolean,
    Integer,
    LinearScaling,
    Number,
    PreconditionerStr,
    SolverStr,
)
from bores.updates import update
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = [
    "AUTOMATIC_SOLVERS",
    "LINEAR_TOLERANCE",
    "LINEAR_TOLERANCE_THREE_DIMENSIONS",
    "MASS_BALANCE_TOLERANCE",
    "MINIMUM_NEWTON_TOLERANCE",
    "NEWTON_TOLERANCE",
    "OTHER_AUTOMATIC_SOLVERS",
    "RELAXED_NEWTON_TOLERANCE",
    "SCALING_NAMES",
    "SOLVER_NAMES",
    "STRICT_WELL_NEWTON_ITERATIONS",
    "NewtonOptions",
    "StepLimitOptions",
]

MINIMUM_NEWTON_TOLERANCE = 100.0 * float(np.finfo(np.float64).eps)
"""The tightest `NewtonOptions.newton_tolerance` taken."""

NEWTON_TOLERANCE = 1e-4
"""The default `NewtonOptions.newton_tolerance`, the `CNV` a step must reach."""

RELAXED_NEWTON_TOLERANCE = 1e-2
"""
The default `NewtonOptions.relaxed_newton_tolerance`, the `CNV` accepted for the cells that hold
at most `relaxed_pore_volume_fraction` of the pore volume.
"""

MASS_BALANCE_TOLERANCE = 1e-7
"""The default `NewtonOptions.mass_balance_tolerance`, the `MB` a step must reach."""

LINEAR_TOLERANCE = 1e-3
"""The default `NewtonOptions.linear_tolerance`, the relative residual of a linear solve."""

LINEAR_TOLERANCE_THREE_DIMENSIONS = 1e-2
"""
The `linear_tolerance` of a deck whose grid has more than one cell along every axis. A looser solve
takes a few more Newton iterations and much less linear work there. A cross-section can fail to
take its first step at it, so it keeps `LINEAR_TOLERANCE`.
"""

STRICT_WELL_NEWTON_ITERATIONS = 6
"""
The default `NewtonOptions.strict_well_newton_iterations`: the Newton iterations of a step in
which the wells are solved to `WellSolveOptions.well_convergence_tolerance`. The later iterations of
a step use the relaxed tolerance.
"""

SOLVER_NAMES: tuple[str, ...] = ("auto", *ITERATIVE_SOLVER_NAMES, "direct")
"""The names `NewtonOptions.linear_solver` takes."""

AUTOMATIC_SOLVERS: typing.Mapping[str, tuple[str, ...]] = {
    "cpr": ("bicgstab", "fgmres", "idrs"),
    "block_ilu0": ("gcrot",),
}
"""The solvers `"auto"` stands for with each preconditioner, in the order they are tried. A
preconditioner that is not named here has `OTHER_AUTOMATIC_SOLVERS`."""

OTHER_AUTOMATIC_SOLVERS: tuple[str, ...] = ("bicgstab", "gmres")
"""The solvers `"auto"` stands for with the preconditioners `AUTOMATIC_SOLVERS` does not name."""

SCALING_NAMES: tuple[str, ...] = ("row", "column", "diagonal")
"""The names `NewtonOptions.linear_scaling` takes."""


def convert_names(value: typing.Any) -> typing.Any:
    """
    Turns a setting that is a name or several into a name or a tuple of names.

    :param value: A name, or any ordered iterable of names (a list, a tuple, a generator, ...).
    :returns: The name as it is, or the names as a tuple in the order given.
    :raises ValidationError: If the value is a set, which has no order to try the names in.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (set, frozenset)):
        raise ValidationError(
            "A set of names has no order, so it cannot say which is tried first. Give a list or a "
            "tuple."
        )
    try:
        return tuple(value)
    except TypeError:
        raise ValidationError(f"Expected a name or a sequence of names, not {value!r}.") from None


def check_names(
    *,
    setting: str,
    value: typing.Any,
    names: typing.Sequence[str],
    alone: typing.Sequence[str] = (),
) -> None:
    """
    Checks a setting that is a name or an ordered sequence of names.

    :param setting: The name of the setting, for the message.
    :param value: The converted value.
    :param names: The names that are allowed.
    :param alone: The names that may stand only on their own, never in a sequence.
    :raises ValidationError: If a name is unknown, the sequence is empty or repeats a name, or a
        name that must stand alone is in a sequence.
    """
    given = (value,) if isinstance(value, str) else tuple(value)
    if not given:
        raise ValidationError(f"`{setting}` is empty: give at least one of {list(names)}.")

    for name in given:
        if name not in names:
            raise ValidationError(
                f"`{setting}` has an unknown name {name!r}: the names are {list(names)}."
            )

    if len(set(given)) != len(given):
        raise ValidationError(f"`{setting}` repeats a name: {list(given)}.")
    if not isinstance(value, str):
        for name in alone:
            if name in given:
                raise ValidationError(
                    f"`{setting}` has {name!r} in a sequence, where it cannot be."
                )


def validate_solver(instance: typing.Any, attribute: typing.Any, value: typing.Any) -> None:
    """
    Checks `NewtonOptions.linear_solver`: `"auto"` stands alone, and `"direct"` is last.

    :raises ValidationError: If the setting is not valid.
    """
    check_names(setting="linear_solver", value=value, names=SOLVER_NAMES, alone=("auto",))
    if not isinstance(value, str) and "direct" in value and value[-1] != "direct":
        raise ValidationError(
            f"`linear_solver` has 'direct' before the end of {list(value)}: it must be last, "
            "since it runs once, after every preconditioner has been tried."
        )


def validate_preconditioner(
    instance: typing.Any, attribute: typing.Any, value: typing.Any
) -> None:
    """
    Checks `NewtonOptions.linear_preconditioner`.

    :raises ValidationError: If the setting is not valid.
    """
    check_names(setting="linear_preconditioner", value=value, names=PRECONDITIONER_NAMES)


def validate_linear_options(
    instance: typing.Any, attribute: typing.Any, value: typing.Any
) -> None:
    """
    Checks that a K-cycle, which is not a linear operator, is only given to flexible solvers.

    :raises ValidationError: If a preconditioner of the chain uses the K-cycle and a solver of the
        chain needs a fixed preconditioner.
    """
    cycles = {"cpr": value.cpr.pressure.cycle, "amg": value.amg.cycle}
    preconditioners = instance.get_preconditioner_chain()
    using = [name for name, cycle in cycles.items() if cycle == "k" and name in preconditioners]
    if not using:
        return

    fixed = sorted({
        solver
        for preconditioner in using
        for solver in instance.get_solver_chain(preconditioner=preconditioner)
        if solver != "direct" and solver not in FLEXIBLE_SOLVER_NAMES
    })
    if fixed:
        raise ValidationError(
            f"{using} use the K-cycle, which changes from one application to the next, and "
            f"{fixed} need a fixed preconditioner. Use a flexible solver "
            f"({list(FLEXIBLE_SOLVER_NAMES)}) or `cycle='v'`."
        )


def validate_scaling(instance: typing.Any, attribute: typing.Any, value: typing.Any) -> None:
    """
    Checks `NewtonOptions.linear_scaling`.

    :raises ValidationError: If the setting is not valid.
    """
    if value is False:
        return
    check_names(setting="linear_scaling", value=value, names=SCALING_NAMES)


@attrs.frozen(kw_only=True, slots=True)
class NewtonOptions:
    """
    Newton-Raphson settings for the implicit solvers.

    Held on `RunSpec.newton_options`.
    """

    maximum_newton_iterations: Integer = attrs.field(
        default=10,
        validator=attrs.validators.ge(1),  # type: ignore[arg-type]
    )
    """Maximum Newton-Raphson non-linear iterations for implicit solvers."""

    minimum_newton_iterations: Integer = attrs.field(
        default=1,
        validator=attrs.validators.ge(0),  # type: ignore[arg-type]
    )
    """Newton updates a step takes before it can count as converged (`NEWTMN`). With 0, a step
    whose starting state already passes the tolerance is accepted unchanged, so the wells and the
    time-dependent terms never move the state. A step that reaches `maximum_newton_iterations`
    without converging is cut either way."""

    newton_tolerance: Number = attrs.field(
        default=NEWTON_TOLERANCE,
        validator=attrs.validators.and_(
            attrs.validators.ge(MINIMUM_NEWTON_TOLERANCE),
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

    initial_guess: typing.Literal["previous", "extrapolated"] = attrs.field(
        default="previous",
        validator=attrs.validators.in_(("previous", "extrapolated")),
    )
    """
    Where the Newton iteration of a step starts. `"previous"` starts from the values the last step
    ended with. `"extrapolated"` carries on the change of the last step, in proportion to the step
    sizes, for the pressure and the saturations of the cells whose phases did not change. It
    saves Newton iterations, and moves results within the convergence tolerances. A step after a
    refused one, and the first of a run or of a resumed run, start from the previous values.
    """

    strict_well_newton_iterations: Integer = attrs.field(
        default=STRICT_WELL_NEWTON_ITERATIONS,
        validator=attrs.validators.ge(0),  # type: ignore[arg-type]
    )
    """
    The Newton iterations of a step in which the wells are solved to
    `WellSolveOptions.well_convergence_tolerance`. From the next iteration on they are solved to
    `WellSolveOptions.relaxed_well_convergence_tolerance`, which saves the late iterations of a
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

    maximum_pressure_fall_relative: Number = attrs.field(
        default=0.5,
        validator=attrs.validators.and_(
            attrs.validators.gt(0.0),
            attrs.validators.le(1.0),
        ),
    )
    """
    Largest fall of the pressure of a cell in one Newton iteration, as a fraction of its pressure.
    `maximum_pressure_change_relative` limits it too, so the smaller of the two applies. A fall of
    the whole pressure lands the cell far below where the fluid tables and the wells are sensible,
    and Newton's method may not come back from there.
    """

    maximum_ratio_change_relative: Number = attrs.field(
        default=1.0,
        validator=attrs.validators.gt(0.0),
    )
    """
    Largest change of a dissolved or vaporized ratio that is an unknown, in one Newton iteration,
    as a fraction of the larger of its value and its saturated value.
    """

    linear_solver: SolverStr | Sequence[SolverStr] = attrs.field(  # type: ignore[assignment]
        default="auto", converter=convert_names, validator=validate_solver
    )
    """
    The solver or solvers of the linear system of each Newton iteration, tried in order: a name, or
    any ordered iterable of names (it is stored as a tuple). All the iterative ones are compiled
    and right-preconditioned, and each works with every preconditioner. The preconditioner decides
    far more of the cost than the solver.

    - `"auto"`, the default, stands alone: `("bicgstab", "fgmres", "idrs")` with `"cpr"`,
      `("gcrot",)` with `"block_ilu0"` and `("bicgstab", "gmres")` with the others.
    - `"bicgstab"`: little memory and the quickest with `"cpr"` on small and mid-sized models.
    - `"fgmres"` and `"gmres"`: the residual only falls, so they suit a system on which
      `"bicgstab"` breaks down. `"fgmres"` holds more vectors and also takes a preconditioner that
      changes between applications.
    - `"gcrot"`: flexible, restarted, and may keep directions from one cycle to the next.
    - `"idrs"`: short recurrences, a last resort that often succeeds where the others stall. It
      takes somewhat more iterations.
    - `"direct"`: a sparse LU of any size, with no preconditioner. It is exact and suits a few
      thousand unknowns; its time and memory grow much faster than the model. At the end of a
      sequence it runs once, after every preconditioner has been tried, whatever
      `DirectOptions.maximum_rows` says.
    """

    linear_preconditioner: PreconditionerStr | Sequence[PreconditionerStr] = attrs.field(  # type: ignore[assignment]
        default=DEFAULT_PRECONDITIONERS, converter=convert_names, validator=validate_preconditioner
    )
    """
    The preconditioner or preconditioners of the iterative solvers, tried in order, each with each
    solver. A single name means that one only. Ignored by `"direct"` alone.

    - `"cpr"`, first of the default chain: solves the pressure equations by multigrid and then
      sweeps the whole system with a block ILU(0). The one to use for two or three phases, from
      mid-sized models upwards and for any strongly heterogeneous one. Its advantage grows with
      the model and with a tighter `linear_tolerance`.
    - `"block_ilu0"`, second of the default chain: the block incomplete factorization. Cheap to set
      up, so it matches `"cpr"` on small or easy systems at the default tolerance, but its
      iterations grow with the model and with a tighter tolerance.
    - `"amg"`: multigrid on the coupled system. It takes several times as long as the two above on
      large coupled systems and may not converge when saturations dominate.
    - `"block_jacobi"`: the block diagonal. Cheapest to apply and weakest. It often fails to
      converge on large or tightly solved systems.

    Keep `"block_ilu0"` behind `"cpr"` in a chain, so that a failed CPR solve has somewhere to go.
    """

    linear_options: LinearOptionSet = attrs.field(
        factory=LinearOptionSet,
        converter=resolve_linear_options,
        validator=validate_linear_options,
    )
    """
    The settings of each solver and preconditioner, by name (`"bicgstab"`, `"fgmres"`, `"gmres"`,
    `"direct"`,
    `"cpr"`, `"amg"`, `"block_ilu0"`, `"block_jacobi"`): a class of
    `bores.simulation.runspec.options.linear` or a mapping of its fields
    (`{"gmres": {"restart": 40}}`). A name that is not given has the defaults. It is stored as a
    `LinearOptionSet`, which cannot be changed. A solver or preconditioner in a
    chain uses the settings of its own name. A K-cycle (`cycle="k"` of the `"cpr"` pressure
    solve or of `"amg"`) is only accepted when every iterative solver of the chain is flexible
    (`"fgmres"` or `"gcrot"`).
    """

    linear_scaling: LinearScaling = attrs.field(default=False, validator=validate_scaling)  # type: ignore[assignment]
    """
    Scaling of the blocks and the right-hand side before the solve, in the order given (`"row"`,
    `"column"`, `"diagonal"`), `False` for none. The solution is unscaled afterwards and the
    residual is checked on the system as assembled. Nothing is done and nothing allocated when it is
    `False`.
    """

    serial_row_limit: Integer = attrs.field(default=4096, validator=attrs.validators.ge(0))
    """
    The most rows (active cells) for which a step runs its compiled kernels on one thread. On a
    small system the cost of waking the other threads is more than a kernel takes. Zero always
    uses all of them.
    """

    relaxation_step: Number = attrs.field(
        default=0.1, validator=[attrs.validators.ge(0.0), attrs.validators.le(1.0)]
    )
    """How much a detected oscillation of the Newton iteration lowers the relaxation of the update."""

    minimum_relaxation: Number = attrs.field(
        default=0.5, validator=[attrs.validators.gt(0.0), attrs.validators.le(1.0)]
    )
    """The relaxation of the update never goes below this."""

    linear_tolerance: Number = attrs.field(
        default=LINEAR_TOLERANCE, validator=attrs.validators.gt(0.0)
    )
    """Relative residual an iterative linear solve must reach."""

    use_eisenstat_walker_forcing: Boolean = False
    """
    Whether an iterative linear solve is held to a tolerance that follows the Newton iteration
    (Eisenstat and Walker's second choice, `0.9 (r_k / r_{k-1})^2`, kept between
    `linear_tolerance` and `maximum_forcing_term`), not to `linear_tolerance` every time. Far from
    the solution the update need not be exact. A direct solve ignores it.
    """

    maximum_forcing_term: Number = attrs.field(default=0.1, validator=attrs.validators.gt(0.0))
    """The loosest relative residual `use_eisenstat_walker_forcing` lets an iterative solve stop at."""

    maximum_linear_iterations: Integer = attrs.field(default=200, validator=attrs.validators.ge(1))
    """
    The most work of each attempt of a linear solve, in the unit of the solver. BiCGSTAB makes at
    most this many iterations, each of two matrix products and two preconditioner applications,
    and IDR(s) twice as many iterations of one each. GMRES, FGMRES and GCROT make at most this
    many restart cycles, each of at most `restart` Krylov steps, so at most
    `maximum_linear_iterations * restart` steps. An attempt that reaches its
    limit has failed, and the next attempt or the direct solve follows. A deck's `LITMAX` sets
    this.
    """

    reuse_preconditioner: Boolean = False
    """
    Whether the values of a preconditioner are kept from one solve to the next of a Newton loop,
    instead of being set up again for each. The first solve of a step always sets up. `"cpr"` keeps
    only its pressure weights and multigrid hierarchy and refreshes its second stage every time, and
    sets all up again once a solve takes twice the iterations of the last one that set all up. The
    others keep everything, and set up again after a solve of more than
    `preconditioner_refresh_iterations` iterations. A kept preconditioner that fails is set up
    again once before the next attempt.

    It is off, as whole runs are slower with it: a kept preconditioner costs more in iterations
    than its setup saves, and more so the larger the model.
    """

    preconditioner_refresh_iterations: Integer = attrs.field(
        default=6, validator=attrs.validators.ge(0)
    )
    """
    The most iterations a solve may take for the next one to keep its preconditioner, for a
    preconditioner other than `"cpr"`.
    """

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

    def get_solver_chain(self, *, preconditioner: str | None = None) -> tuple[str, ...]:
        """
        The solvers that are tried, in order, with `"auto"` replaced by what it stands for.

        :param preconditioner: The preconditioner they are tried with. With `"auto"` and no
            preconditioner named, every solver of every preconditioner of the chain.
        :returns: Names of `SOLVER_NAMES` other than `"auto"`.
        """
        if not isinstance(self.linear_solver, str):
            return tuple(self.linear_solver)
        if self.linear_solver != "auto":
            return (self.linear_solver,)
        names = self.get_preconditioner_chain() if preconditioner is None else (preconditioner,)
        chain: list[str] = []
        for name in names:
            for solver in AUTOMATIC_SOLVERS.get(name, OTHER_AUTOMATIC_SOLVERS):
                if solver not in chain:
                    chain.append(solver)
        return tuple(chain)

    def get_preconditioner_chain(self) -> tuple[str, ...]:
        """
        The preconditioners that are tried, in order.

        :returns: Names of `PRECONDITIONER_NAMES`.
        """
        if isinstance(self.linear_preconditioner, str):
            return (self.linear_preconditioner,)
        return tuple(self.linear_preconditioner)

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
    A step whose change does not come down as it is cut, or that cannot be cut any further, is
    solved without the limit, with a warning. `0` sets no limit.
    """

    maximum_saturation_change: Number = attrs.field(default=0.0, validator=attrs.validators.ge(0))
    """
    The most the saturation of any phase of any cell may change in one time step (a fraction, so
    `0.2` is twenty saturation points). A converged step that changes more is rejected and the
    step is cut. The timer also sizes the next step to stay within it. `0` sets no limit.
    """

    def convert(self, *, pressure_factor: Number) -> Self:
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


def register_newton_options_loader() -> None:
    """Registers how saved Newton options are read and written, with their linear option set."""
    from bores.serde.base import converter

    def structure_newton_options(data: typing.Any, cls: type[NewtonOptions]) -> NewtonOptions:
        if isinstance(data, NewtonOptions):
            return data
        return converter.structure_attrs_fromdict(data, cls)  # type: ignore[attr-defined]

    def unstructure_newton_options(options: NewtonOptions) -> dict[str, typing.Any]:
        data = converter.unstructure_attrs_asdict(options)  # type: ignore[attr-defined]
        data["linear_options"] = {
            name: converter.unstructure(getattr(options.linear_options, name))
            for name in options.linear_options._fields
        }
        return data

    converter.register_structure_hook(NewtonOptions, structure_newton_options)
    converter.register_unstructure_hook(NewtonOptions, unstructure_newton_options)


register_newton_options_loader()
