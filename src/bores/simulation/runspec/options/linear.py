"""
The settings of each linear solver and preconditioner.

Every tunable of a compiled solver or preconditioner is a field of one frozen class here. The
default of a field is the constant of the module that holds the kernel, so the constants are the
defaults and nothing else. A class makes the `NamedTuple` of plain numbers that its kernel reads
(`to_kernel_parameters`); `NewtonOptions.linear_options` holds the classes by name.
"""

import typing

import attrs

from bores.errors import ValidationError
from bores.solvers.linear.krylov.bicgstab import (
    BREAKDOWN_FACTOR,
    MAXIMUM_RESTARTS,
    BiCGSTABParameters,
    get_bicgstab_parameters,
)
from bores.solvers.linear.krylov.fgmres import (
    FGMRES_RESTART,
    FGMRESParameters,
    get_fgmres_parameters,
)
from bores.solvers.linear.krylov.gcrot import (
    GCROT_RECYCLE,
    GCROT_RESTART,
    GCROTParameters,
    get_gcrot_parameters,
)
from bores.solvers.linear.krylov.gmres import (
    GMRES_RESTART,
    REORTHOGONALIZATION_FACTOR,
    GMRESParameters,
    get_gmres_parameters,
)
from bores.solvers.linear.krylov.idrs import (
    IDR_ANGLE,
    IDR_SHADOWS,
    IDRSParameters,
    get_idrs_parameters,
)
from bores.solvers.linear.krylov.matvec import MAXIMUM_REPLACEMENTS, STAGNATION_WINDOW
from bores.solvers.linear.preconditioners.amg import (
    AMG_CYCLES,
    AMG_SMOOTHERS,
    COARSE_SWEEPS,
    DEFAULT_MAXIMUM_COARSE_ROWS,
    DEFAULT_STRENGTH_THRESHOLD,
    DENSE_COARSE_LIMIT,
    JACOBI_CHUNK_ROWS,
    JACOBI_DAMPING,
    MAXIMUM_LEVELS,
    PAIRING_PASSES,
    POST_SWEEPS,
    STALL_RATIO,
    AmgParameters,
    get_amg_parameters,
)
from bores.solvers.linear.preconditioners.data import (
    DEFAULT_DAMPING,
    DEFAULT_DIRECT_PRESSURE_OPERATIONS,
    SECOND_STAGES,
    PreconditionerParameters,
    get_preconditioner_parameters,
)
from bores.types import AMGCycleStr, AMGSmootherStr, Boolean, Integer, Number

__all__ = [
    "DEFAULT_PRECONDITIONERS",
    "DIRECT_FALLBACK_ROW_LIMIT",
    "FLEXIBLE_SOLVER_NAMES",
    "ITERATIVE_SOLVER_NAMES",
    "LINEAR_OPTION_NAMES",
    "PRECONDITIONER_NAMES",
    "AMGOptions",
    "BiCGSTABOptions",
    "BlockILU0Options",
    "BlockJacobiOptions",
    "CPROptions",
    "DirectOptions",
    "FGMRESOptions",
    "GCROTOptions",
    "GMRESOptions",
    "IDRSOptions",
    "KernelParameters",
    "LinearOptionSet",
    "LinearOptions",
    "make_kernel_parameters",
    "resolve_linear_options",
]

DIRECT_FALLBACK_ROW_LIMIT = 12_000
"""
The default `DirectOptions.maximum_rows`: the most unknowns of a system that is solved directly
when every iterative attempt failed. The cost of the factorization grows much faster than the
unknowns, about a second at this many, so above this a failed solve fails the Newton iteration and
the step is cut.
"""

MAXIMUM_GMRES_RESTART = 1000
"""The largest restart of GMRES and FGMRES: the basis holds `restart + 1` vectors of the system's
size, and FGMRES `restart` more."""

MAXIMUM_SWEEPS = 100
"""The most sweeps a smoother makes where a count of them is set."""

ITERATIVE_SOLVER_NAMES: tuple[str, ...] = ("bicgstab", "fgmres", "gmres", "gcrot", "idrs")
"""The Krylov solvers."""

FLEXIBLE_SOLVER_NAMES: tuple[str, ...] = ("fgmres", "gcrot")
"""The Krylov solvers that allow a preconditioner that changes from one application to the next."""

PRECONDITIONER_NAMES: tuple[str, ...] = ("cpr", "amg", "block_ilu0", "block_jacobi")
"""The names `NewtonOptions.linear_preconditioner` takes."""

DEFAULT_PRECONDITIONERS: tuple[str, ...] = ("cpr", "block_ilu0")
"""
The default `NewtonOptions.linear_preconditioner`, in the order they are tried. `"cpr"` comes
first: its iteration count changes little from one model to another and its cost grows about in line
with the cells. `"block_ilu0"` follows when CPR cannot be set up or no solver converges with it.
"""

AMG_SMOOTHER_NAMES: tuple[str, ...] = tuple(AMG_SMOOTHERS)
"""The names `AMGOptions.smoother` takes."""

AMG_CYCLE_NAMES: tuple[str, ...] = tuple(AMG_CYCLES)
"""The names `AMGOptions.cycle` takes."""

SECOND_STAGE_NAMES: tuple[str, ...] = tuple(SECOND_STAGES)
"""The names `CPROptions.second_stage` takes."""


def bounded(
    *,
    minimum: Number | None = None,
    maximum: Number | None = None,
    open_minimum: bool = False,
    open_maximum: bool = False,
    whole: bool = False,
) -> typing.Callable[[typing.Any, typing.Any, typing.Any], None]:
    """
    Makes a validator of a number's range.

    :param minimum: The lower bound, none for `None`.
    :param maximum: The upper bound, none for `None`.
    :param open_minimum: Whether the lower bound is not itself allowed.
    :param open_maximum: Whether the upper bound is not itself allowed.
    :param whole: Whether the value must be a whole number.
    :returns: An attrs validator that raises `ValidationError`.
    """

    def validate(instance: typing.Any, attribute: typing.Any, value: typing.Any) -> None:
        label = f"`{type(instance).__name__}.{attribute.name}`"
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{label} must be a number, not {value!r}.")
        if whole and int(value) != value:
            raise ValidationError(f"{label} must be a whole number, not {value!r}.")
        if value != value:
            raise ValidationError(f"{label} must be a number, not NaN.")

        low = minimum is not None and (value <= minimum if open_minimum else value < minimum)
        high = maximum is not None and (value >= maximum if open_maximum else value > maximum)
        if low or high:
            lower = "-inf" if minimum is None else f"{'(' if open_minimum else '['}{minimum}"
            upper = "inf" if maximum is None else f"{maximum}{')' if open_maximum else ']'}"
            raise ValidationError(f"{label} must be in {lower}, {upper}, not {value!r}.")

    return validate


def one_of(
    names: typing.Sequence[str],
) -> typing.Callable[[typing.Any, typing.Any, typing.Any], None]:
    """
    Makes a validator of a name.

    :param names: The names that are allowed.
    :returns: An attrs validator that raises `ValidationError`.
    """

    def validate(instance: typing.Any, attribute: typing.Any, value: typing.Any) -> None:
        if value not in names:
            raise ValidationError(
                f"`{type(instance).__name__}.{attribute.name}` must be one of {list(names)}, "
                f"not {value!r}."
            )

    return validate


@attrs.frozen(kw_only=True, slots=True)
class BiCGSTABOptions:
    """
    Settings of the compiled BiCGSTAB solver.

    Little memory, and the first choice with `"cpr"`.
    """

    breakdown_factor: Number = attrs.field(
        default=BREAKDOWN_FACTOR,
        validator=bounded(minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True),
    )
    """A scalar of the method below this fraction of the product of the norms it is made from has
    vanished, and the method restarts from the true residual."""

    maximum_restarts: Integer = attrs.field(
        default=MAXIMUM_RESTARTS, validator=bounded(minimum=0, whole=True)
    )
    """The most restarts after a breakdown. A solve that needs more fails."""

    maximum_replacements: Integer = attrs.field(
        default=MAXIMUM_REPLACEMENTS, validator=bounded(minimum=0, whole=True)
    )
    """The most times the tracked residual is replaced by the true one after it met the target and
    the true one did not."""

    stagnation_window: Integer = attrs.field(
        default=STAGNATION_WINDOW, validator=bounded(minimum=1, whole=True)
    )
    """The iterations over which the residual must at least halve for a solve to be making
    progress."""

    def to_kernel_parameters(self) -> BiCGSTABParameters:
        """
        The settings as the kernel reads them.

        :returns: The parameters, built from numbers of the types the kernel is compiled for.
        """
        return get_bicgstab_parameters(
            breakdown_factor=self.breakdown_factor,
            maximum_restarts=self.maximum_restarts,
            maximum_replacements=self.maximum_replacements,
            stagnation_window=self.stagnation_window,
        )


@attrs.frozen(kw_only=True, slots=True)
class GMRESOptions:
    """
    Settings of the compiled restarted GMRES solver.

    Its residual only falls. It holds a basis that grows with `restart`.
    """

    restart: Integer = attrs.field(
        default=GMRES_RESTART,
        validator=bounded(minimum=1, maximum=MAXIMUM_GMRES_RESTART, whole=True),
    )
    """The Krylov steps of one cycle. The basis holds `restart + 1` vectors of the system's size."""

    reorthogonalization_factor: Number = attrs.field(
        default=REORTHOGONALIZATION_FACTOR,
        validator=bounded(minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True),
    )
    """A vector that keeps less of its norm than this fraction through orthogonalization is
    orthogonalized a second time."""

    maximum_replacements: Integer = attrs.field(
        default=MAXIMUM_REPLACEMENTS, validator=bounded(minimum=0, whole=True)
    )
    """The most times the residual of a cycle's estimate is replaced by the true one after the
    estimate met the target and the true one did not."""

    stagnation_window: Integer = attrs.field(
        default=STAGNATION_WINDOW, validator=bounded(minimum=1, whole=True)
    )
    """The steps over which the residual must at least halve for a solve to be making progress."""

    def to_kernel_parameters(self) -> GMRESParameters:
        """
        The settings as the kernel reads them.

        :returns: The parameters, built from numbers of the types the kernel is compiled for.
        """
        return get_gmres_parameters(
            restart=self.restart,
            reorthogonalization_factor=self.reorthogonalization_factor,
            maximum_replacements=self.maximum_replacements,
            stagnation_window=self.stagnation_window,
        )


@attrs.frozen(kw_only=True, slots=True)
class FGMRESOptions:
    """
    Settings of the compiled restarted flexible GMRES solver.

    Takes a preconditioner that changes between applications, such as a K-cycle.
    """

    restart: Integer = attrs.field(
        default=FGMRES_RESTART,
        validator=bounded(minimum=1, maximum=MAXIMUM_GMRES_RESTART, whole=True),
    )
    """The Krylov steps of one cycle. It holds `2 * restart + 1` vectors of the system's size."""

    reorthogonalization_factor: Number = attrs.field(
        default=REORTHOGONALIZATION_FACTOR,
        validator=bounded(minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True),
    )
    """A vector that keeps less of its norm than this fraction through orthogonalization is
    orthogonalized a second time."""

    maximum_replacements: Integer = attrs.field(
        default=MAXIMUM_REPLACEMENTS, validator=bounded(minimum=0, whole=True)
    )
    """The most times the residual of a cycle's estimate is replaced by the true one after the
    estimate met the target and the true one did not."""

    stagnation_window: Integer = attrs.field(
        default=STAGNATION_WINDOW, validator=bounded(minimum=1, whole=True)
    )
    """The steps over which the residual must at least halve for a solve to be making progress."""

    def to_kernel_parameters(self) -> FGMRESParameters:
        """
        The settings as the kernel reads them.

        :returns: The parameters, built from numbers of the types the kernel is compiled for.
        """
        return get_fgmres_parameters(
            restart=self.restart,
            reorthogonalization_factor=self.reorthogonalization_factor,
            maximum_replacements=self.maximum_replacements,
            stagnation_window=self.stagnation_window,
        )


@attrs.frozen(kw_only=True, slots=True)
class GCROTOptions:
    """
    Settings of the compiled flexible GCROT(m,k) solver.

    Flexible, and the first choice of `"auto"` with `"block_ilu0"`.
    """

    restart: Integer = attrs.field(
        default=GCROT_RESTART,
        validator=bounded(minimum=1, maximum=MAXIMUM_GMRES_RESTART, whole=True),
    )
    """The Krylov steps of one cycle, `m`. It holds `2 * restart + 2 * recycle + 4` vectors of the
    system's size."""

    recycle: Integer = attrs.field(
        default=GCROT_RECYCLE,
        validator=bounded(minimum=1, maximum=MAXIMUM_GMRES_RESTART, whole=True),
    )
    """The pairs kept from cycle to cycle, `k`."""

    recycling: Boolean = False
    """
    Whether the kept pairs are also carried from one Newton iteration's solve to the next in the
    same step, at one product for each pair. They are dropped when many rows switch their primary
    variable, and not carried for the rest of the step once they save less than they cost.
    """

    reorthogonalization_factor: Number = attrs.field(
        default=REORTHOGONALIZATION_FACTOR,
        validator=bounded(minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True),
    )
    """A vector that keeps less of its norm than this fraction through orthogonalization is
    orthogonalized a second time."""

    maximum_replacements: Integer = attrs.field(
        default=MAXIMUM_REPLACEMENTS, validator=bounded(minimum=0, whole=True)
    )
    """The most times the residual of a cycle's estimate is replaced by the true one after the
    estimate met the target and the true one did not."""

    stagnation_window: Integer = attrs.field(
        default=STAGNATION_WINDOW, validator=bounded(minimum=1, whole=True)
    )
    """The steps over which the residual must at least halve for a solve to be making progress."""

    def to_kernel_parameters(self) -> GCROTParameters:
        """
        The settings as the kernel reads them.

        :returns: The parameters, built from numbers of the types the kernel is compiled for.
        """
        return get_gcrot_parameters(
            restart=self.restart,
            recycle=self.recycle,
            reorthogonalization_factor=self.reorthogonalization_factor,
            maximum_replacements=self.maximum_replacements,
            stagnation_window=self.stagnation_window,
        )


@attrs.frozen(kw_only=True, slots=True)
class IDRSOptions:
    """
    Settings of the compiled IDR(s) solver.

    A last resort that often converges where the others stall.
    """

    shadows: Integer = attrs.field(
        default=IDR_SHADOWS, validator=bounded(minimum=1, maximum=32, whole=True)
    )
    """The `s` of IDR(s). It holds `3 * shadows + 4` vectors of the system's size."""

    angle: Number = attrs.field(
        default=IDR_ANGLE, validator=bounded(minimum=0.0, maximum=1.0, open_maximum=True)
    )
    """The least cosine between the preconditioned product of the residual and the residual before
    the minimizing step length is raised."""

    maximum_replacements: Integer = attrs.field(
        default=MAXIMUM_REPLACEMENTS, validator=bounded(minimum=0, whole=True)
    )
    """The most times the tracked residual is replaced by the true one after it met the target and
    the true one did not."""

    stagnation_window: Integer = attrs.field(
        default=2 * STAGNATION_WINDOW, validator=bounded(minimum=1, whole=True)
    )
    """The iterations over which the residual must at least halve for a solve to be making
    progress."""

    def to_kernel_parameters(self) -> IDRSParameters:
        """
        The settings as the kernel reads them.

        :returns: The parameters, built from numbers of the types the kernel is compiled for.
        """
        return get_idrs_parameters(
            shadows=self.shadows,
            angle=self.angle,
            maximum_replacements=self.maximum_replacements,
            stagnation_window=self.stagnation_window,
        )


@attrs.frozen(kw_only=True, slots=True)
class DirectOptions:
    """Settings of the direct (sparse LU) solve."""

    maximum_rows: Integer = attrs.field(
        default=DIRECT_FALLBACK_ROW_LIMIT, validator=bounded(minimum=0, whole=True)
    )
    """The most unknowns of a system that is solved directly after every iterative attempt of a
    solve failed. A larger system fails the Newton iteration, and the step is cut. Zero never
    falls back. A solver chain that ends in `"direct"` is not held to it."""


@attrs.frozen(kw_only=True, slots=True)
class BlockJacobiOptions:
    """
    Settings of the block Jacobi preconditioner.

    The weakest of the preconditioners. It suits only small or easy systems.
    """

    damping: Number = attrs.field(
        default=DEFAULT_DAMPING,
        validator=bounded(minimum=0.0, maximum=2.0, open_minimum=True),
    )
    """The factor the inverted diagonal is multiplied by."""

    def to_kernel_parameters(self, *, pressure_index: Integer = 0) -> PreconditionerParameters:
        """
        The settings as the kernels read them.

        :param pressure_index: The position of the pressure among a cell's unknowns.
        :returns: The parameters.
        """
        return get_preconditioner_parameters(damping=self.damping, pressure_index=pressure_index)


@attrs.frozen(kw_only=True, slots=True)
class BlockILU0Options:
    """
    Settings of the block ILU(0) preconditioner.

    Enough for small or easy systems. Its iterations grow with the model, so large ones want
    `"cpr"`.
    """

    damping: Number = attrs.field(
        default=DEFAULT_DAMPING,
        validator=bounded(minimum=0.0, maximum=2.0, open_minimum=True),
    )
    """The factor the result of the factorization's solve is multiplied by."""

    def to_kernel_parameters(self, *, pressure_index: Integer = 0) -> PreconditionerParameters:
        """
        The settings as the kernels read them.

        :param pressure_index: The position of the pressure among a cell's unknowns.
        :returns: The parameters.
        """
        return get_preconditioner_parameters(damping=self.damping, pressure_index=pressure_index)


@attrs.frozen(kw_only=True, slots=True)
class AMGOptions:
    """
    Settings of the multigrid that the `"cpr"` and `"amg"` preconditioners are built on: pairwise
    aggregation, one smoothing sweep down and `post_sweeps` up.
    """

    strength_threshold: Number = attrs.field(
        default=DEFAULT_STRENGTH_THRESHOLD,
        validator=bounded(minimum=0.0, maximum=1.0, open_maximum=True),
    )
    """The fraction of a row's strongest negative coupling that a coupling must reach for the two
    rows to be paired into one aggregate."""

    smoother: AMGSmootherStr = attrs.field(  # type: ignore
        default="gauss_seidel", validator=one_of(AMG_SMOOTHER_NAMES)
    )
    """The smoother of each level. `"gauss_seidel"` sweeps the rows in order on one thread;
    `"jacobi"` is damped and runs on all threads, and needs more cycles."""

    damping: Number = attrs.field(
        default=JACOBI_DAMPING, validator=bounded(minimum=0.0, maximum=2.0, open_minimum=True)
    )
    """The factor a damped Jacobi sweep multiplies the inverted diagonal by."""

    post_sweeps: Integer = attrs.field(
        default=POST_SWEEPS, validator=bounded(minimum=1, maximum=MAXIMUM_SWEEPS, whole=True)
    )
    """The smoothing sweeps of a level on the way up of a cycle."""

    coarse_sweeps: Integer = attrs.field(
        default=COARSE_SWEEPS, validator=bounded(minimum=1, maximum=MAXIMUM_SWEEPS, whole=True)
    )
    """The symmetric Gauss-Seidel sweeps that solve a coarsest level too large to be inverted."""

    dense_coarse_limit: Integer = attrs.field(
        default=DENSE_COARSE_LIMIT, validator=bounded(minimum=0, whole=True)
    )
    """The most unknowns of the coarsest level that are inverted as a dense matrix. A larger one
    is swept. Its inverse holds the square of this many numbers."""

    maximum_coarse_rows: Integer = attrs.field(
        default=DEFAULT_MAXIMUM_COARSE_ROWS, validator=bounded(minimum=1, whole=True)
    )
    """The rows at or below which a level is the coarsest."""

    maximum_levels: Integer = attrs.field(
        default=MAXIMUM_LEVELS, validator=bounded(minimum=1, whole=True)
    )
    """The most levels of a hierarchy."""

    stall_ratio: Number = attrs.field(
        default=STALL_RATIO, validator=bounded(minimum=0.0, maximum=1.0, open_minimum=True)
    )
    """A level that keeps more than this fraction of its rows after its pairing passes is not
    coarsened: the hierarchy ends above it."""

    pairing_passes: Integer = attrs.field(
        default=PAIRING_PASSES, validator=bounded(minimum=1, maximum=8, whole=True)
    )
    """The pairing passes of one level; each about halves its rows."""

    chunk_rows: Integer = attrs.field(
        default=JACOBI_CHUNK_ROWS, validator=bounded(minimum=1, whole=True)
    )
    """The rows of one chunk of a Jacobi sweep. A sweep is the same on any chunk size and any
    number of threads."""

    cycle: AMGCycleStr = attrs.field(default="v", validator=one_of(AMG_CYCLE_NAMES))  # type: ignore
    """
    The cycle: `"v"`, or `"k"`, which solves every level below the finest by at most two flexible
    Krylov steps (Notay, 2010). A K-cycle is not a linear operator, so it needs a flexible solver
    (`linear_solver="fgmres"`).
    """

    def to_kernel_parameters(self) -> AmgParameters:
        """
        The settings as the kernels read them.

        :returns: The parameters, built from numbers of the types the kernels are compiled for.
        """
        return get_amg_parameters(
            smoother=self.smoother,
            damping=self.damping,
            chunk_rows=self.chunk_rows,
            post_sweeps=self.post_sweeps,
            coarse_sweeps=self.coarse_sweeps,
            dense_coarse_limit=self.dense_coarse_limit,
            strength_threshold=self.strength_threshold,
            maximum_coarse_rows=self.maximum_coarse_rows,
            maximum_levels=self.maximum_levels,
            stall_ratio=self.stall_ratio,
            pairing_passes=self.pairing_passes,
            cycle=self.cycle,
        )


def convert_amg_options(value: typing.Any) -> AMGOptions:
    """
    Turns the multigrid settings of CPR into a typed class.

    :param value: An `AMGOptions` or a mapping of its fields.
    :returns: The options.
    :raises ValidationError: If a field is unknown or not valid.
    """
    return make_options(AMGOptions, value, owner="CPROptions.pressure")


@attrs.frozen(kw_only=True, slots=True)
class CPROptions:
    """
    Settings of the constrained pressure residual preconditioner.

    For two and three phase systems, and the default. `second_stage="block_dilu"` takes as
    many iterations or fewer and about a third less memory than the ILU(0) stage.
    """

    second_stage: str = attrs.field(default="block_ilu0", validator=one_of(SECOND_STAGE_NAMES))
    """What follows the pressure solve: `"block_ilu0"`, a sweep with the block ILU(0) of the whole
    system, `"block_dilu"`, the same with a DILU factorization, which changes the diagonal blocks
    only and so holds no copy of the matrix, `"block_jacobi"`, the block diagonal, or `"none"`,
    the pressure correction alone."""

    pressure: AMGOptions = attrs.field(factory=AMGOptions, converter=convert_amg_options)
    """The multigrid that solves the pressure equations. A mapping of its fields is accepted."""

    pre_sweep: Boolean = False
    """
    Whether the second stage is also swept before the pressure solve (full, pressure, full), with
    the residual formed in between. It takes about one and a half times the work of an application
    and fewer iterations on hard systems.
    """

    direct_pressure_operations: Integer = attrs.field(
        default=DEFAULT_DIRECT_PRESSURE_OPERATIONS, validator=attrs.validators.ge(0)
    )
    """
    The pressure equations are solved exactly, by a sparse factorization, where one factorization
    takes this many floating point operations or fewer, and by the multigrid where it takes more.
    That pays for thin models, whose multigrid converges badly and whose factors stay small. `0`
    always uses the multigrid.
    """

    def to_kernel_parameters(self, *, pressure_index: Integer = 0) -> PreconditionerParameters:
        """
        The settings as the kernels read them.

        :param pressure_index: The position of the pressure among a cell's unknowns.
        :returns: The parameters.
        """
        return get_preconditioner_parameters(
            direct_pressure_operations=self.direct_pressure_operations,
            second_stage=self.second_stage,
            pre_sweep=self.pre_sweep,
            pressure_index=pressure_index,
            amg=self.pressure.to_kernel_parameters(),
        )


LinearOptions = (
    BiCGSTABOptions
    | FGMRESOptions
    | GCROTOptions
    | IDRSOptions
    | GMRESOptions
    | DirectOptions
    | BlockJacobiOptions
    | BlockILU0Options
    | AMGOptions
    | CPROptions
)
"""Any of the settings classes of a solver or preconditioner."""

OPTION_CLASSES: typing.Mapping[str, type] = {
    "bicgstab": BiCGSTABOptions,
    "fgmres": FGMRESOptions,
    "gmres": GMRESOptions,
    "gcrot": GCROTOptions,
    "idrs": IDRSOptions,
    "direct": DirectOptions,
    "block_jacobi": BlockJacobiOptions,
    "block_ilu0": BlockILU0Options,
    "amg": AMGOptions,
    "cpr": CPROptions,
}
"""The settings class of each solver and preconditioner."""

LINEAR_OPTION_NAMES: tuple[str, ...] = tuple(OPTION_CLASSES)
"""The names `NewtonOptions.linear_options` is keyed by."""


def make_options(cls: type, value: typing.Any, *, owner: str) -> typing.Any:
    """
    Makes an options class from a mapping of its fields, or accepts one that is made.

    :param cls: The options class.
    :param value: An instance of `cls`, or a mapping of field names to values.
    :param owner: What the settings are for, for the message.
    :returns: The instance.
    :raises ValidationError: If the value is neither, or a field is unknown or not valid.
    """
    if isinstance(value, cls):
        return value
    if not isinstance(value, typing.Mapping):
        raise ValidationError(
            f"The settings of {owner!r} must be a {cls.__name__} or a mapping of its fields, "
            f"not {value!r}."
        )

    fields = [field.name for field in attrs.fields(cls)]
    unknown = [key for key in value if key not in fields]
    if unknown:
        raise ValidationError(
            f"The settings of {owner!r} have no field {unknown}: the fields are {fields}."
        )
    return cls(**value)


class LinearOptionSet(typing.NamedTuple):
    """The settings of every solver and preconditioner, which cannot be changed."""

    bicgstab: BiCGSTABOptions = BiCGSTABOptions()
    """The settings of `"bicgstab"`."""

    fgmres: FGMRESOptions = FGMRESOptions()
    """The settings of `"fgmres"`."""

    gmres: GMRESOptions = GMRESOptions()
    """The settings of `"gmres"`."""

    gcrot: GCROTOptions = GCROTOptions()
    """The settings of `"gcrot"`."""

    idrs: IDRSOptions = IDRSOptions()
    """The settings of `"idrs"`."""

    direct: DirectOptions = DirectOptions()
    """The settings of `"direct"`."""

    block_jacobi: BlockJacobiOptions = BlockJacobiOptions()
    """The settings of `"block_jacobi"`."""

    block_ilu0: BlockILU0Options = BlockILU0Options()
    """The settings of `"block_ilu0"`."""

    amg: AMGOptions = AMGOptions()
    """The settings of `"amg"`."""

    cpr: CPROptions = CPROptions()
    """The settings of `"cpr"`."""


def resolve_linear_options(value: typing.Any) -> LinearOptionSet:
    """
    Turns the linear options given into a typed class for every solver and preconditioner: each
    plain mapping becomes its class, and a name that is not given has the defaults.

    :param value: A `LinearOptionSet`, a mapping of names (`LINEAR_OPTION_NAMES`) to a settings
        class or a mapping of its fields, or `None` for the defaults of all.
    :returns: The settings of every name.
    :raises ValidationError: If the value is not a mapping, a name is unknown, or the settings of
        a name are not valid.
    """
    if isinstance(value, LinearOptionSet):
        return value

    if value is None:
        value = {}
    if not isinstance(value, typing.Mapping):
        raise ValidationError(
            f"`linear_options` must be a mapping of names to settings, not {value!r}."
        )
    unknown = [name for name in value if name not in OPTION_CLASSES]
    if unknown:
        raise ValidationError(
            f"`linear_options` has no solver or preconditioner {unknown}: "
            f"the names are {list(LINEAR_OPTION_NAMES)}."
        )
    return LinearOptionSet(**{
        name: make_options(cls, value.get(name, {}), owner=name)
        for name, cls in OPTION_CLASSES.items()
    })


class KernelParameters(typing.NamedTuple):
    """The parameters every solver and preconditioner's kernels read, made from the options."""

    bicgstab: BiCGSTABParameters
    """The parameters of `"bicgstab"`."""

    fgmres: FGMRESParameters
    """The parameters of `"fgmres"`."""

    gmres: GMRESParameters
    """The parameters of `"gmres"`."""

    gcrot: GCROTParameters
    """The parameters of `"gcrot"`."""

    idrs: IDRSParameters
    """The parameters of `"idrs"`."""

    block_jacobi: PreconditionerParameters
    """The parameters of `"block_jacobi"`."""

    block_ilu0: PreconditionerParameters
    """The parameters of `"block_ilu0"`."""

    amg: PreconditionerParameters
    """The parameters of `"amg"`."""

    cpr: PreconditionerParameters
    """The parameters of `"cpr"`."""

    def get_solver(
        self, name: str
    ) -> (
        BiCGSTABParameters | FGMRESParameters | GCROTParameters | GMRESParameters | IDRSParameters
    ):
        """
        The parameters of a Krylov solver.

        :param name: One of `ITERATIVE_SOLVER_NAMES`.
        :returns: Its parameters.
        :raises ValidationError: If the name is not a Krylov solver.
        """
        if name == "bicgstab":
            return self.bicgstab
        if name == "fgmres":
            return self.fgmres
        if name == "gmres":
            return self.gmres
        if name == "gcrot":
            return self.gcrot
        if name == "idrs":
            return self.idrs
        raise ValidationError(
            f"There is no Krylov solver {name!r}: they are {list(ITERATIVE_SOLVER_NAMES)}."
        )

    def get_preconditioner(self, name: str) -> PreconditionerParameters:
        """
        The parameters of a preconditioner.

        :param name: One of `PRECONDITIONER_NAMES`.
        :returns: Its parameters.
        :raises ValidationError: If the name is not a preconditioner.
        """
        if name == "cpr":
            return self.cpr
        if name == "amg":
            return self.amg
        if name == "block_ilu0":
            return self.block_ilu0
        if name == "block_jacobi":
            return self.block_jacobi
        raise ValidationError(
            f"There is no preconditioner {name!r}: they are 'cpr', 'amg', 'block_ilu0', "
            "'block_jacobi'."
        )


def make_kernel_parameters(
    options: LinearOptionSet, *, pressure_index: Integer = 0
) -> KernelParameters:
    """
    Makes the parameters of every solver and preconditioner from their options.

    :param options: The settings of each.
    :param pressure_index: The position of the pressure among a cell's unknowns.
    :returns: The parameters, which cannot be changed.
    """
    return KernelParameters(
        bicgstab=options.bicgstab.to_kernel_parameters(),
        fgmres=options.fgmres.to_kernel_parameters(),
        gmres=options.gmres.to_kernel_parameters(),
        gcrot=options.gcrot.to_kernel_parameters(),
        idrs=options.idrs.to_kernel_parameters(),
        block_jacobi=options.block_jacobi.to_kernel_parameters(pressure_index=pressure_index),
        block_ilu0=options.block_ilu0.to_kernel_parameters(pressure_index=pressure_index),
        amg=get_preconditioner_parameters(
            pressure_index=pressure_index, amg=options.amg.to_kernel_parameters()
        ),
        cpr=options.cpr.to_kernel_parameters(pressure_index=pressure_index),
    )
