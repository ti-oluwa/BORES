import inspect
import threading
import typing
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence

import attrs
import numba  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
from numba.np.ufunc.dufunc import DUFunc  # type: ignore[import-untyped]

from bores.errors import ValidationError
from bores.types import AnyDimension, Boolean, Integer, NDimension, Number, NumberOrArray

__all__ = ["Elementwise", "elementwise", "resolve_result_dtype"]

P = typing.ParamSpec("P")
R = typing.TypeVar("R")

Target = typing.Literal["cpu", "parallel"]
"""Where the compiled loop runs: "cpu" on one thread, "parallel" across threads."""

NumbaOption = Boolean | Number | str
"""Value of an option passed through to numba, such as `fastmath=True`."""

Validator = Callable[[Mapping[str, NumberOrArray[AnyDimension]]], None]
"""Check on the arguments of a call, by name, that raises `ValidationError` when they are invalid."""

COMPILED_FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
"""Floating point dtypes the compiled correlations compute in."""

PLAIN_NUMBER_TYPES = frozenset({float, int, bool, np.float64})
"""Operand types that need no dtype resolution, as the compiled scalar loop takes them as they are."""

SUPPORTED_DTYPE_KINDS = frozenset("biuf")
"""NumPy dtype kinds a correlation accepts: boolean, signed and unsigned integer, and floating point."""

PARALLEL_SIGNATURE_TYPES = ("float64", "float32")
"""Argument and result types a parallel correlation is compiled for."""


def resolve_result_dtype(
    *values: NumberOrArray[AnyDimension] | list[Number] | tuple[Number, ...],
) -> npt.DTypeLike:
    """
    Resolves the floating point dtype of a result from its inputs with NumPy's promotion rules.

    Arrays and NumPy scalars set the dtype. Python numbers adapt to it, so a float32
    array combined with a Python float gives float32, while a float32 array combined
    with a float64 array or NumPy float64 scalar gives float64. Integer and boolean
    inputs give float64.

    :param values: Numbers, arrays, or sequences of numbers.
    :return: The floating point dtype of the result.
    """
    operands = [np.asarray(v) if isinstance(v, (list, tuple)) else v for v in values]
    dtype = np.result_type(*operands)
    return dtype if dtype.kind == "f" else np.dtype(np.float64)


def prepare_operand(value: NumberOrArray[NDimension]) -> NumberOrArray[NDimension]:
    """
    Converts floating point operands the compiled code cannot take (float16 and
    extended precision floats) to float64, and leaves everything else unchanged.

    :param value: A number or array.
    :return: The operand in a dtype the compiled code accepts.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f" and value.dtype not in COMPILED_FLOAT_DTYPES:
            return value.astype(np.float64)
    elif isinstance(value, np.floating) and value.dtype not in COMPILED_FLOAT_DTYPES:
        return np.float64(value)
    return value


@attrs.frozen
class Limit:
    """A bound that every element of a checked argument must respect."""

    value: Number
    """The limit itself."""

    strict: Boolean
    """Whether an element equal to the limit is also invalid."""

    message: str
    """Message of the `ValidationError` raised when an element breaks the limit."""


@attrs.frozen
class ArgumentCheck:
    """The checks of one argument, prepared when the function is defined."""

    name: str
    """Name of the argument."""

    index: Integer
    """Position of the argument in the scalar function."""

    lower_limits: tuple[Limit, ...]
    """Limits no element may fall below."""

    upper_limits: tuple[Limit, ...]
    """Limits no element may exceed."""

    needs_minimum: Boolean
    """
    Whether the smallest element is needed. It is also needed to find NaN when the
    argument has no finite limits, as the minimum of an array with NaN is NaN.
    """

    needs_maximum: Boolean
    """Whether the largest element is needed."""


def build_argument_checks(
    argument_names: tuple[str, ...],
    positive: tuple[str, ...],
    non_negative: tuple[str, ...],
    bounds: Mapping[str, tuple[Number, Number]],
) -> tuple[ArgumentCheck, ...]:
    """
    Gathers the declared ranges into one set of checks per argument. A bound that is
    infinite never fails, so it is left out and the pass over the array it needs is saved.

    :param argument_names: Names of the arguments of the scalar function, in order.
    :param positive: Names of arguments that must be greater than zero.
    :param non_negative: Names of arguments that must be at least zero.
    :param bounds: Names of arguments mapped to their inclusive `(lower, upper)` range.
    :return: The checks, in the order of the arguments.
    """
    lower: dict[str, list[Limit]] = {}
    upper: dict[str, list[Limit]] = {}
    for name in positive:
        lower.setdefault(name, []).append(
            Limit(value=0, strict=True, message=f"`{name}` must be greater than zero.")
        )
    for name in non_negative:
        lower.setdefault(name, []).append(
            Limit(value=0, strict=False, message=f"`{name}` must be non-negative.")
        )
    for name, (low, high) in bounds.items():
        message = f"`{name}` must be between {low} and {high}."
        if low != -np.inf:
            lower.setdefault(name, []).append(Limit(value=low, strict=False, message=message))
        if high != np.inf:
            upper.setdefault(name, []).append(Limit(value=high, strict=False, message=message))

    checked = {*positive, *non_negative, *bounds}
    return tuple(
        ArgumentCheck(
            name=name,
            index=index,
            lower_limits=tuple(lower.get(name, ())),
            upper_limits=tuple(upper.get(name, ())),
            needs_minimum=bool(lower.get(name)) or not upper.get(name),
            needs_maximum=bool(upper.get(name)),
        )
        for index, name in enumerate(argument_names)
        if name in checked
    )


class Elementwise(DUFunc, typing.Generic[P, R]):  # type: ignore[misc]
    """
    A function written once as a scalar function and usable on scalars and arrays alike.

    Calling it with plain numbers returns a number. Calling it with arrays of any
    shape (broadcast against each other and against scalars) returns an array.
    Arguments can be passed by keyword or by position. The same object can be
    called from inside other `numba.njit` functions and `elementwise` correlations
    with positional arguments.

    The result has the dtype NumPy's promotion rules give for the inputs when the
    scalar function returns the same kind of number it was given: float32 arrays
    give float32, float64 gives float64, and a function that only uses integer
    operations on integer arrays gives integers. A function that returns floats for
    integer inputs, for example by dividing, gives float64. Float16 and extended
    precision inputs are computed in float64 and the result is returned in the
    input dtype. Calls with only Python numbers skip dtype resolution entirely.

    Argument checks declared on the decorator run once per call, on the whole
    input, before any computation. A NaN in a checked argument is invalid. Arguments
    that are not checked, such as a sentinel default of NaN, may be NaN.

    Operands must be booleans, integers or floats, or sequences of them. Other
    dtypes raise `TypeError` and arrays that cannot be broadcast against each other
    raise `ValueError`, both naming the function. If the parallel loop cannot be
    compiled, one warning is issued and the single-threaded loop is used instead.
    """

    def __init__(
        self,
        py_func: Callable[P, R],
        *,
        positive: Iterable[str] = (),
        non_negative: Iterable[str] = (),
        bounds: Mapping[str, tuple[Number, Number]] | None = None,
        validators: Iterable[Validator] = (),
        validate: Boolean = True,
        cache: Boolean = True,
        target: Target = "cpu",
        numba_options: Mapping[str, NumbaOption] | None = None,
    ) -> None:
        """
        Initializes the function.

        :param py_func: Scalar implementation. Must be compilable by `numba.njit`.
        :param positive: Names of arguments that must be strictly greater than zero.
        :param non_negative: Names of arguments that must be greater than or equal to zero.
        :param bounds: Names of arguments mapped to their inclusive `(lower, upper)` range.
        :param validators: Functions that receive every argument by name and raise
            `ValidationError` for invalid combinations of arguments.
        :param validate: Whether calls check the arguments against the declared ranges and
            validators. Set to `False` when the inputs are known to be valid. `unchecked`
            skips the checks for a single call regardless of this setting.
        :param cache: Whether to cache the compiled code on disk between sessions.
        :param target: "cpu" runs the loop on one thread. "parallel" runs it across
            threads when called with arrays, which pays off for large arrays. Calls
            with only numbers always run on one thread. The parallel loop is compiled
            for float64 and float32 on first use.
        :param numba_options: Options passed through to numba when compiling, such as
            `{"fastmath": True}`.
        :raises ValueError: If `target` is not recognized or a checked argument is
            not a parameter of `py_func`.
        """
        if target not in ("cpu", "parallel"):
            raise ValueError(f"Unknown target {target!r}. Use 'cpu' or 'parallel'.")

        self.numba_options = dict(numba_options or {})
        """Options passed through to numba when compiling."""

        super().__init__(
            py_func,
            identity=None,
            cache=bool(cache),
            targetoptions=dict(self.numba_options),
        )
        self.py_func = py_func
        """The scalar implementation."""

        self.cache = cache
        """Whether compiled code is cached on disk between sessions."""

        self.target = target
        """Where the compiled loop runs for array operands."""

        parameters = inspect.signature(py_func).parameters
        self.argument_names = tuple(parameters)
        """Names of the arguments of the scalar function, in order."""

        self.argument_count = len(self.argument_names)
        """Number of arguments of the scalar function."""

        self.defaults: dict[str, Number] = {
            name: parameter.default
            for name, parameter in parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
        """Default values of the arguments that have one."""

        self.positive = tuple(positive)
        """Names of arguments that must be strictly greater than zero."""

        self.non_negative = tuple(non_negative)
        """Names of arguments that must be greater than or equal to zero."""

        self.bounds = dict(bounds or {})
        """Names of arguments mapped to their inclusive `(lower, upper)` range."""

        self.validators = tuple(validators)
        """Checks of combinations of arguments."""

        self.validate = validate
        """Whether calls check the arguments."""

        self.parallel_loop: np.ufunc | None = None
        """The multi-threaded loop, once compiled."""

        self.float32_loop: np.ufunc | None = None
        """The single-threaded float32 loop, once compiled."""

        self.compile_lock = threading.Lock()
        """Guards the lazy compilation of the loops, so threads share one loop."""

        self.failed_loops: set[str] = set()
        """Names of the loops that could not be compiled and are replaced by a slower path."""

        unknown = {*self.positive, *self.non_negative, *self.bounds} - set(self.argument_names)
        if unknown:
            raise ValueError(
                f"Checked arguments {sorted(unknown)} are not parameters of {py_func.__name__!r}."
            )
        self.argument_checks = build_argument_checks(
            argument_names=self.argument_names,
            positive=self.positive,
            non_negative=self.non_negative,
            bounds=self.bounds,
        )
        """The prepared checks of the declared ranges, one per checked argument."""

        self.has_checks = bool(self.argument_checks or self.validators)
        """Whether there is anything to check."""

    def compile_loop(self, *, name: str, signatures: list[str], target: Target) -> np.ufunc | None:
        """
        Compiles a loop over the scalar function. A failure is warned about once and
        returns `None`, so the caller can use another loop.

        :param name: Name of the loop, for the warning.
        :param signatures: Numba signatures to compile the loop for.
        :param target: Where the loop runs.
        :return: The loop, or `None` if it could not be compiled.
        """
        try:
            return numba.vectorize(
                signatures, target=target, cache=self.cache, **self.numba_options
            )(self.py_func)
        except Exception as error:
            self.failed_loops.add(name)
            warnings.warn(
                f"The {name} loop of {self.__name__!r} could not be compiled "
                f"({type(error).__name__}: {error}). A slower loop is used instead.",
                RuntimeWarning,
                stacklevel=4,
            )
            return None

    def get_parallel_loop(self) -> np.ufunc | None:
        """
        Returns the multi-threaded loop, compiling it on first use. Threads that ask
        at the same time get the same loop.

        :return: A universal function over float64 or float32 arrays, or `None` if it
            could not be compiled.
        """
        if self.parallel_loop is None and "parallel" not in self.failed_loops:
            with self.compile_lock:
                if self.parallel_loop is None and "parallel" not in self.failed_loops:
                    arity = self.argument_count
                    self.parallel_loop = self.compile_loop(
                        name="parallel",
                        signatures=[
                            f"{dtype}({', '.join([dtype] * arity)})"
                            for dtype in PARALLEL_SIGNATURE_TYPES
                        ],
                        target="parallel",
                    )
        return self.parallel_loop

    def get_float32_loop(self) -> np.ufunc | None:
        """
        Returns the single-threaded loop over float32 operands, compiling it on first
        use. Threads that ask at the same time get the same loop.

        The loop writes its result as float32 directly, so no cast of the result is needed.

        :return: A universal function over float32 arrays, or `None` if it could not
            be compiled.
        """
        if self.float32_loop is None and "float32" not in self.failed_loops:
            with self.compile_lock:
                if self.float32_loop is None and "float32" not in self.failed_loops:
                    arity = self.argument_count
                    self.float32_loop = self.compile_loop(
                        name="float32",
                        signatures=[f"float32({', '.join(['float32'] * arity)})"],
                        target="cpu",
                    )
        return self.float32_loop

    def bind(
        self,
        args: tuple[NumberOrArray[AnyDimension], ...],
        kwargs: Mapping[str, NumberOrArray[AnyDimension]],
    ) -> tuple[NumberOrArray[AnyDimension], ...]:
        """
        Orders positional and keyword arguments into the positional order of the scalar
        function, filling omitted arguments from the defaults of the scalar function.

        :param args: Positional arguments of the call.
        :param kwargs: Keyword arguments of the call.
        :return: All arguments in positional order.
        :raises TypeError: If an argument is missing, repeated or unknown. The message
            lists the valid argument names.
        """
        names = self.argument_names
        given = len(args)
        if given > self.argument_count:
            raise TypeError(
                f"{self.__name__}() takes {self.argument_count} arguments but {given} were given. "
                f"Valid arguments are: {', '.join(names)}."
            )

        if given == self.argument_count and not kwargs:
            return args

        filled = list(args)
        used = 0
        for name in names[given:]:
            if name in kwargs:
                filled.append(kwargs[name])
                used += 1
            elif name in self.defaults:
                filled.append(self.defaults[name])
            else:
                raise TypeError(
                    f"{self.__name__}() missing required argument {name!r}. "
                    f"Valid arguments are: {', '.join(names)}."
                )

        if used != len(kwargs):
            for name in kwargs:
                if name in names[:given]:
                    raise TypeError(
                        f"{self.__name__}() got multiple values for argument {name!r}."
                    )
                if name not in names:
                    raise TypeError(
                        f"{self.__name__}() got an unexpected keyword argument {name!r}. "
                        f"Valid arguments are: {', '.join(names)}."
                    )
        return tuple(filled)

    def prepare(
        self, values: tuple[NumberOrArray[AnyDimension], ...]
    ) -> list[NumberOrArray[AnyDimension]]:
        """
        Turns sequences into arrays and rejects operands of an unsupported dtype or
        of shapes that cannot be broadcast against each other.

        :param values: All arguments in positional order.
        :return: The operands, with every sequence replaced by an array.
        :raises TypeError: If an operand is not made of booleans, integers or floats.
        :raises ValueError: If the shapes of the arrays cannot be broadcast.
        """
        operands: list[NumberOrArray[AnyDimension]] = []
        shapes: list[tuple[int, ...]] = []
        for name, value in zip(self.argument_names, values, strict=False):
            if value.__class__ in PLAIN_NUMBER_TYPES:
                operands.append(value)
                continue

            if not isinstance(value, (np.ndarray, np.generic)):
                try:
                    value = np.asarray(value)
                except (ValueError, TypeError) as error:
                    raise TypeError(
                        f"{self.__name__}() argument {name!r} of type "
                        f"{type(value).__name__!r} cannot be converted to an array of numbers."
                    ) from error

            if value.dtype.kind not in SUPPORTED_DTYPE_KINDS:
                raise TypeError(
                    f"{self.__name__}() argument {name!r} has dtype {value.dtype}, but only "
                    "boolean, integer and floating point operands are supported."
                )

            if isinstance(value, np.ndarray):
                shapes.append(value.shape)
            operands.append(value)

        if len(shapes) > 1 and any(shape != shapes[0] for shape in shapes):
            try:
                np.broadcast_shapes(*shapes)
            except ValueError as error:
                raise ValueError(
                    f"{self.__name__}() cannot broadcast its arguments with shapes "
                    f"{', '.join(str(shape) for shape in shapes)}."
                ) from error
        return operands

    def check(self, values: Sequence[NumberOrArray[AnyDimension]]) -> None:
        """
        Validates the declared argument ranges and the validators. A NaN in a checked
        argument is invalid. Empty arrays have nothing to check.

        :param values: All arguments in positional order.
        :raises ValidationError: If any element of a checked argument is outside its
            range or NaN, or a validator rejects the arguments.
        """
        for argument in self.argument_checks:
            value = values[argument.index]  # type: ignore[arg-type]
            if value.__class__ in PLAIN_NUMBER_TYPES:
                low = high = value
            elif isinstance(value, np.ndarray):
                if value.size == 0:
                    continue
                low = np.minimum.reduce(value, axis=None) if argument.needs_minimum else None
                high = np.maximum.reduce(value, axis=None) if argument.needs_maximum else None
            else:
                low = high = value

            if (low is not None and low != low) or (high is not None and high != high):
                raise ValidationError(f"`{argument.name}` must not be NaN.")

            for limit in argument.lower_limits:
                if low <= limit.value if limit.strict else low < limit.value:  # type: ignore[operator]
                    raise ValidationError(limit.message)

            for limit in argument.upper_limits:
                if high > limit.value:  # type: ignore[operator]
                    raise ValidationError(limit.message)

        if self.validators:
            by_name = dict(zip(self.argument_names, values, strict=False))
            for validator in self.validators:
                validator(by_name)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if kwargs or len(args) != self.argument_count:
            values = self.bind(
                args=typing.cast("tuple[NumberOrArray[AnyDimension], ...]", args),
                kwargs=typing.cast("Mapping[str, NumberOrArray[AnyDimension]]", kwargs),
            )
        else:
            values = typing.cast("tuple[NumberOrArray[AnyDimension], ...]", args)
        return self.run(values, validate=self.validate)

    def unchecked(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """
        Calls the function without checking the arguments against the declared ranges and
        validators. Use it where the inputs are already known to be valid.

        :param args: Positional arguments, as for a normal call.
        :param kwargs: Keyword arguments, as for a normal call.
        :return: The same result a normal call gives for valid arguments.
        """
        values = self.bind(
            args=typing.cast("tuple[NumberOrArray[AnyDimension], ...]", args),
            kwargs=typing.cast("Mapping[str, NumberOrArray[AnyDimension]]", kwargs),
        )
        return self.run(values, validate=False)

    def run(self, values: tuple[NumberOrArray[AnyDimension], ...], *, validate: Boolean) -> R:
        """
        Checks the arguments if asked to and computes the result.

        :param values: All arguments in positional order.
        :param validate: Whether to check the arguments against the declared ranges.
        :return: A number for number arguments, otherwise an array.
        """
        for value in values:
            if value.__class__ not in PLAIN_NUMBER_TYPES:
                break
        else:
            if validate and self.has_checks:
                self.check(values)
            return super().__call__(*values)

        operands = self.prepare(values)
        if validate and self.has_checks:
            self.check(operands)
        return self.evaluate(operands)

    def evaluate(self, operands: list[NumberOrArray[AnyDimension]]) -> R:
        """
        Computes the result for operands that are already prepared and checked.

        :param operands: All arguments in positional order, with sequences as arrays.
        :return: A number for number arguments, otherwise an array.
        """
        target = np.result_type(*operands)
        use_parallel = self.target == "parallel" and any(
            isinstance(operand, np.ndarray) for operand in operands
        )

        if target == np.float32:
            loop = self.get_parallel_loop() if use_parallel else None
            if loop is None:
                loop = self.get_float32_loop()
            if loop is not None:
                return loop(*operands)  # type: ignore[no-any-return]

        prepared = [prepare_operand(operand) for operand in operands]  # type: ignore[arg-type]
        loop = self.get_parallel_loop() if use_parallel else None
        if loop is not None:
            result: typing.Any = loop(*(np.asarray(o, dtype=np.float64) for o in prepared))
        else:
            result = super().__call__(*prepared)

        if result.dtype != target and result.dtype.kind == target.kind:
            result = result.astype(target, copy=False)
        return result


@typing.overload
def elementwise(func: Callable[P, R], /) -> Elementwise[P, R]: ...
@typing.overload
def elementwise(
    *,
    positive: Iterable[str] = ...,
    non_negative: Iterable[str] = ...,
    bounds: Mapping[str, tuple[Number, Number]] | None = ...,
    validators: Iterable[Validator] = ...,
    validate: Boolean = ...,
    cache: Boolean = ...,
    target: Target = ...,
    numba_options: Mapping[str, NumbaOption] | None = ...,
) -> Callable[[Callable[P, R]], Elementwise[P, R]]: ...


def elementwise(
    func: Callable[P, R] | None = None,
    /,
    *,
    positive: Iterable[str] = (),
    non_negative: Iterable[str] = (),
    bounds: Mapping[str, tuple[Number, Number]] | None = None,
    validators: Iterable[Validator] = (),
    validate: Boolean = True,
    cache: Boolean = True,
    target: Target = "cpu",
    numba_options: Mapping[str, NumbaOption] | None = None,
) -> Elementwise[P, R] | Callable[[Callable[P, R]], Elementwise[P, R]]:
    """
    Turns a scalar function into an `Elementwise` correlation.

    Usable bare (`@elementwise`) or with options
    (`@elementwise(positive=("pressure",), bounds={"porosity": (0.0, 1.0)}, target="parallel")`).

    :param func: Scalar implementation, when used without options.
    :param positive: Names of arguments that must be strictly greater than zero.
    :param non_negative: Names of arguments that must be greater than or equal to zero.
    :param bounds: Names of arguments mapped to their inclusive `(lower, upper)` range.
    :param validators: Functions that receive every argument by name and raise
        `ValidationError` for invalid combinations of arguments.
    :param validate: Whether calls check the arguments against the declared ranges and
        validators. `unchecked` skips the checks for a single call.
    :param cache: Whether to cache the compiled code on disk between sessions.
    :param target: "cpu" runs the loop on one thread. "parallel" runs it across
        threads when called with arrays.
    :param numba_options: Options passed through to numba when compiling, such as
        `{"fastmath": True}`.
    :return: The `Elementwise` correlation, or a decorator that builds one.
    """

    def decorate(function: Callable[P, R]) -> Elementwise[P, R]:
        return Elementwise(
            function,
            positive=positive,
            non_negative=non_negative,
            bounds=bounds,
            validators=validators,
            validate=validate,
            cache=cache,
            target=target,
            numba_options=numba_options,
        )

    if func is None:
        return decorate
    return decorate(func)
