"""How a step is solved: the Newton method and its linear solver, and how far a step may go."""

import logging
import typing
from collections.abc import Sequence

import attrs
import numpy as np
from typing_extensions import Self

from bores.errors import ValidationError
from bores.simulation.runspec.options.linear import (
    DEFAULT_PRECONDITIONERS,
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
    "MASS_BALANCE_TOLERANCE",
    "NEWTON_TOLERANCE",
    "RELAXED_NEWTON_TOLERANCE",
    "SCALING_NAMES",
    "SOLVER_NAMES",
    "STRICT_WELL_NEWTON_ITERATIONS",
    "NewtonOptions",
    "StepLimitOptions",
    "upgrade_newton_options",
]

NEWTON_TOLERANCE = 1e-4
"""The default `NewtonOptions.newton_tolerance`, the `CNV` a step must reach."""

RELAXED_NEWTON_TOLERANCE = 1e-2
"""
The default `NewtonOptions.relaxed_newton_tolerance`, the `CNV` accepted for the cells that hold
at most `relaxed_pore_volume_fraction` of the pore volume.
"""

MASS_BALANCE_TOLERANCE = 1e-7
"""The default `NewtonOptions.mass_balance_tolerance`, the `MB` a step must reach."""

LINEAR_TOLERANCE = 1e-4
"""The default `NewtonOptions.linear_tolerance`, the relative residual of a linear solve."""

STRICT_WELL_NEWTON_ITERATIONS = 6
"""
The default `NewtonOptions.strict_well_newton_iterations`: the Newton iterations of a step in
which the wells are solved to `WellSolveOptions.well_convergence_tolerance`. The later iterations of
a step use the relaxed tolerance.
"""

SOLVER_NAMES: tuple[str, ...] = ("auto", *ITERATIVE_SOLVER_NAMES, "direct")
"""The names `NewtonOptions.linear_solver` takes."""

AUTOMATIC_SOLVERS: tuple[str, ...] = ITERATIVE_SOLVER_NAMES
"""The solvers `"auto"` stands for, in the order they are tried."""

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
    any ordered iterable of names (it is stored as a tuple). `"bicgstab"` and `"gmres"` are
    compiled Krylov solvers, right-preconditioned. `"auto"` stands for `("bicgstab", "gmres")` and
    stands alone. `"direct"` alone is a sparse LU of any size, and sets up no preconditioner;
    at the end of a sequence it runs once, after every preconditioner has been tried, whatever
    `DirectOptions.maximum_rows` says.
    """

    linear_preconditioner: PreconditionerStr | Sequence[PreconditionerStr] = attrs.field(  # type: ignore[assignment]
        default=DEFAULT_PRECONDITIONERS, converter=convert_names, validator=validate_preconditioner
    )
    """
    The preconditioner or preconditioners of the iterative solvers, tried in order, each with each
    solver. `"cpr"` solves the pressure equations by multigrid and then sweeps the whole system with
    a block ILU(0); on SPE9 and a 30,000-cell model it needed fewer iterations but was not faster than `"block_ilu0"`, the default. `"amg"` is multigrid on the
    coupled system, which may not converge when saturations dominate. `"block_ilu0"` and
    `"block_jacobi"` are the block incomplete factorization and the block diagonal. A single name
    means that one only. Ignored by `"direct"` alone.
    """

    linear_options: LinearOptionSet = attrs.field(
        factory=LinearOptionSet, converter=resolve_linear_options
    )
    """
    The settings of each solver and preconditioner, by name (`"bicgstab"`, `"gmres"`, `"direct"`,
    `"cpr"`, `"amg"`, `"block_ilu0"`, `"block_jacobi"`): a class of
    `bores.simulation.runspec.options.linear` or a mapping of its fields
    (`{"gmres": {"restart": 40}}`). A name that is not given has the defaults. It is stored as a
    `LinearOptionSet`, which cannot be changed. A solver or preconditioner in a
    chain uses the settings of its own name.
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
    most this many iterations, each of two matrix products and two preconditioner applications.
    GMRES makes at most this many restart cycles, each of at most `GMRESOptions.restart` Krylov
    steps, so at most `maximum_linear_iterations * restart` steps. An attempt that reaches its
    limit has failed, and the next attempt or the direct solve follows. A deck's `LITMAX` sets
    this.
    """

    reuse_preconditioner: Boolean = False
    """
    Whether the values of a preconditioner are kept from one solve to the next of a Newton loop,
    instead of being set up again for each. The first solve of a step always sets up, and so does
    one that follows a solve of more than `preconditioner_refresh_iterations` iterations. A kept
    preconditioner that fails is set up again once before the next attempt.
    """

    preconditioner_refresh_iterations: Integer = attrs.field(
        default=6, validator=attrs.validators.ge(0)
    )
    """The most iterations a solve may take for the next one to keep its preconditioner."""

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

    def get_solver_chain(self) -> tuple[str, ...]:
        """
        The solvers that are tried, in order, with `"auto"` replaced by what it stands for.

        :returns: Names of `SOLVER_NAMES` other than `"auto"`.
        """
        if isinstance(self.linear_solver, str):
            return AUTOMATIC_SOLVERS if self.linear_solver == "auto" else (self.linear_solver,)
        return tuple(self.linear_solver)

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


REMOVED_NEWTON_FIELDS: tuple[str, ...] = (
    "direct_solve_row_limit",
    "use_compiled_solver",
    "compiled_solver_enabled",
    "compiled_border_size_limit",
)
"""The linear solver fields of earlier versions that have no counterpart now."""

RENAMED_NEWTON_FIELDS: typing.Mapping[str, str] = {
    "reuse_factorization": "reuse_preconditioner",
    "factorization_refresh_iterations": "preconditioner_refresh_iterations",
    "eisenstat_walker": "use_eisenstat_walker_forcing",
}
"""The linear solver fields of earlier versions that were renamed, by old name."""

logger = logging.getLogger(__name__)


# TODO: No need for all these backward compatibility machinery
def upgrade_solver_setting(value: typing.Any) -> typing.Any:
    """
    Rewrites a saved `linear_solver` of an earlier version: LGMRES and GCROT are GMRES, a repeat is
    dropped and `"direct"` goes last.

    :param value: A name or a sequence of names.
    :returns: The same, as the current version reads it.
    """
    if isinstance(value, str):
        return "gmres" if value in ("lgmres", "gcrotmk") else value
    names: list[str] = []
    for name in value:
        name = "gmres" if name in ("lgmres", "gcrotmk") else name
        if name not in names:
            names.append(name)
    if "direct" in names:
        names.remove("direct")
        names.append("direct")
    return tuple(names)


def upgrade_preconditioner_setting(value: typing.Any) -> typing.Any:
    """
    Rewrites a saved `linear_preconditioner` of an earlier version: the block ILU is `block_ilu0`
    and none is the block Jacobi.

    :param value: A name, `None` or a sequence of names.
    :returns: The same, as the current version reads it.
    """
    if value is None:
        return "block_jacobi"
    if isinstance(value, str):
        return "block_ilu0" if value in ("block_ilu", "ilu") else value

    names: list[str] = []
    for name in value:
        name = "block_ilu0" if name in ("block_ilu", "ilu") else name
        if name not in names:
            names.append(name)
    return tuple(names)


def upgrade_newton_options(data: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """
    Rewrites the saved Newton options of an earlier version into the names and values of this one.
    Data that has only the current names passes through unchanged.

    The old default preconditioner, the block ILU, becomes `block_ilu0`: a saved run keeps its
    preconditioner and does not move to CPR. A name that the data has in both forms is taken as the
    current one.

    :param data: The saved fields.
    :returns: The fields as this version reads them.
    """
    upgraded = dict(data)
    changes: list[str] = []

    for name in REMOVED_NEWTON_FIELDS:
        if upgraded.pop(name, None) is not None:
            changes.append(f"{name} dropped")

    for old, new in RENAMED_NEWTON_FIELDS.items():
        if old in upgraded:
            value = upgraded.pop(old)
            if new not in upgraded:
                upgraded[new] = value
            changes.append(f"{old} -> {new}")

    if "fallback_to_direct" in upgraded:
        if not upgraded.pop("fallback_to_direct"):
            options = dict(upgraded.get("linear_options") or {})
            options.setdefault("direct", {"maximum_rows": 0})
            upgraded["linear_options"] = options
        changes.append("fallback_to_direct -> linear_options['direct']")

    if "linear_solver" in upgraded:
        value = upgrade_solver_setting(upgraded["linear_solver"])
        if value != upgraded["linear_solver"] and not (
            isinstance(upgraded["linear_solver"], (list, tuple))
            and tuple(upgraded["linear_solver"]) == value
        ):
            changes.append("linear_solver")
        upgraded["linear_solver"] = value

    if "linear_preconditioner" in upgraded:
        value = upgrade_preconditioner_setting(upgraded["linear_preconditioner"])
        if value != upgraded["linear_preconditioner"] and not (
            isinstance(upgraded["linear_preconditioner"], (list, tuple))
            and tuple(upgraded["linear_preconditioner"]) == value
        ):
            changes.append("linear_preconditioner")
        upgraded["linear_preconditioner"] = value

    if "linear_scaling" in upgraded and upgraded["linear_scaling"] is None:
        upgraded["linear_scaling"] = False
        changes.append("linear_scaling")

    if changes:
        logger.info(
            "Saved Newton options of an earlier version were upgraded: %s", ", ".join(changes)
        )
    return upgraded


def register_newton_options_loader() -> None:
    """Makes the loader of saved data read the Newton options of earlier versions."""
    from bores.serde.base import converter

    def structure_newton_options(data: typing.Any, cls: type[NewtonOptions]) -> NewtonOptions:
        if isinstance(data, NewtonOptions):
            return data
        return converter.structure_attrs_fromdict(upgrade_newton_options(data), cls)  # type: ignore[attr-defined]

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
