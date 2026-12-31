import threading
import typing
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
import pytest

from bores.correlations.elementwise import elementwise
from bores.errors import ValidationError
from bores.types import FloatArray, IntArray, Number, OneDimension


@elementwise
def double(x: Number, offset: Number = 1.0) -> Number:
    return 2.0 * x + offset


@elementwise
def chained(x: Number, y: Number) -> Number:
    return double(x, 0.5) * y


@elementwise(positive=("x",), non_negative=("y",), bounds={"z": (0.0, 1.0)})
def checked(x: Number, y: Number, z: Number) -> Number:
    return x + y + z


def check_two_arguments(values: dict[str, Number]) -> None:
    if np.max(values["x"] + values["y"]) > 10:
        raise ValidationError("sum too large")


@elementwise(validators=(check_two_arguments,))
def validated(x: Number, y: Number) -> Number:
    return x + y


def test_scalar_in_scalar_out() -> None:
    result = double(3.0, 2.0)
    assert np.ndim(result) == 0
    assert result == pytest.approx(8.0)


def test_array_in_array_out_and_broadcast() -> None:
    x = np.arange(6.0).reshape(2, 3)
    result = double(x, 1.0)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, 2 * x + 1)
    broadcast = chained(x, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(broadcast, (2 * x + 0.5) * np.array([1.0, 2.0, 3.0]))


def test_keyword_positional_and_mixed_calls_agree() -> None:
    assert double(2.0, offset=3.0) == double(2.0, 3.0) == double(x=2.0, offset=3.0)


def test_defaults_are_filled() -> None:
    assert double(2.0) == pytest.approx(5.0)
    assert double(x=2.0) == pytest.approx(5.0)


def test_bind_errors() -> None:
    with pytest.raises(TypeError, match="missing required argument 'y'"):
        chained(1.0)
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        double(1.0, nope=2.0)
    with pytest.raises(TypeError, match="multiple values for argument 'x'"):
        double(1.0, x=2.0)
    with pytest.raises(TypeError, match=r"takes 2 arguments but 3 were given"):
        double(1.0, 2.0, 3.0)


def test_float32_arrays_stay_float32() -> None:
    result = double(np.ones(4, dtype=np.float32), np.float32(1.0))
    assert result.dtype == np.float32
    assert double(np.ones(4), 1.0).dtype == np.float64


def test_callable_from_njit_code() -> None:
    @numba.njit
    def use(x: Number, y: Number) -> Number:
        return chained(x, y) + double(x, 1.0)

    assert use(2.0, 3.0) == pytest.approx(chained(2.0, 3.0) + double(2.0, 1.0))


def test_positive_non_negative_and_bounds_checks() -> None:
    assert checked(1.0, 0.0, 0.5) == pytest.approx(1.5)
    with pytest.raises(ValidationError, match="`x` must be greater than zero"):
        checked(0.0, 1.0, 0.5)
    with pytest.raises(ValidationError, match="`y` must be non-negative"):
        checked(1.0, -1.0, 0.5)
    with pytest.raises(ValidationError, match=r"`z` must be between 0\.0 and 1\.0"):
        checked(1.0, 1.0, 1.5)


def test_checks_apply_to_every_array_element() -> None:
    with pytest.raises(ValidationError):
        checked(np.array([1.0, 2.0, -3.0]), 1.0, 0.5)


def test_multi_argument_validator() -> None:
    assert validated(1.0, 2.0) == pytest.approx(3.0)
    with pytest.raises(ValidationError, match="sum too large"):
        validated(8.0, 8.0)


def test_unknown_checked_argument_is_rejected_at_definition() -> None:
    with pytest.raises(ValueError, match="not parameters"):

        @elementwise(positive=("missing",))
        def broken(x: Number) -> Number:
            return x


class TestResultDtype:
    def test_resolve_result_dtype_follows_numpy_promotion(self) -> None:
        from bores.correlations.elementwise import resolve_result_dtype

        f32 = np.ones(2, dtype=np.float32)
        assert resolve_result_dtype(f32, 2.0) == np.float32
        assert resolve_result_dtype(f32, np.float64(2.0)) == np.float64
        assert resolve_result_dtype(f32, np.ones(2)) == np.float64
        assert resolve_result_dtype(np.ones(2, dtype=np.float16), f32) == np.float32
        assert resolve_result_dtype(np.ones(2, dtype=np.int32), 1.0) == np.float64
        assert resolve_result_dtype([1.0, 2.0], f32) == np.float64
        assert resolve_result_dtype(1.0, 2.0) == np.float64

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble])
    def test_floating_inputs_keep_their_dtype(self, dtype: type[np.floating]) -> None:
        result = double(np.ones(3, dtype=dtype), 1.0)
        assert result.dtype == dtype
        np.testing.assert_allclose(result.astype(np.float64), 3.0, rtol=1e-3)

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.bool_])
    def test_integer_and_boolean_inputs_give_float64(
        self, dtype: type[bool] | type[np.integer]
    ) -> None:
        assert double(np.ones(3, dtype=dtype), 1.0).dtype == np.float64

    def test_numpy_float64_scalar_promotes_a_float32_array(self) -> None:
        assert double(np.ones(3, dtype=np.float32), np.float64(1.0)).dtype == np.float64

    def test_scalar_numpy_float32_gives_float32(self) -> None:
        assert double(np.float32(2.0), np.float32(1.0)).dtype == np.float32


@elementwise
def product(x: Number, y: Number) -> Number:
    return x * y


class TestIntegerPreservation:
    def test_integer_operations_keep_the_integer_dtype(self) -> None:
        assert product(np.arange(3), np.arange(3)).dtype == np.int64
        a = np.arange(3, dtype=np.int32)
        assert product(a, a).dtype == np.int32

    def test_float_operand_promotes_integer_operations(self) -> None:
        assert product(np.arange(3), np.ones(3, dtype=np.float32)).dtype == np.float64
        assert product(np.ones(3, dtype=np.float32), 2.0).dtype == np.float32

    def test_python_numbers_skip_dtype_resolution(self) -> None:
        assert product(2, 3) == 6
        assert product(2.0, 3.0) == pytest.approx(6.0)

    def test_empty_inputs_and_lists_are_accepted(self) -> None:
        assert double(np.array([]), 1.0).shape == (0,)
        np.testing.assert_allclose(double([1.0, 2.0], 1.0), [3.0, 5.0])


class TestFloat32Loop:
    def test_float32_result_is_written_directly_and_matches_float64(self) -> None:
        x = np.linspace(0.1, 5.0, 50, dtype=np.float32)
        result = double(x, np.float32(1.0))
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, double(x.astype(np.float64), 1.0), rtol=1e-6)

    @pytest.mark.parametrize(
        "operands",
        [
            (np.ones(3, dtype=np.float16), np.ones(3, dtype=np.float32)),
            (np.ones(3, dtype=np.int16), np.ones(3, dtype=np.float32)),
            (np.ones(3, dtype=np.float32), 2.0),
            (np.float32(1.0), np.float32(2.0)),
        ],
    )
    def test_operands_that_promote_to_float32_use_it(
        self,
        operands: tuple[FloatArray[OneDimension], FloatArray[OneDimension]]
        | tuple[FloatArray[OneDimension], Number]
        | tuple[IntArray[OneDimension], FloatArray[OneDimension]]
        | tuple[np.floating, np.floating],
    ) -> None:
        assert double(*operands).dtype == np.float32

    def test_float32_loop_is_compiled_once_and_only_when_needed(self) -> None:
        @elementwise(cache=False)
        def fresh(x: Number) -> Number:
            return x + 1.0

        fresh(np.ones(3))
        assert fresh.float32_loop is None
        fresh(np.ones(3, dtype=np.float32))
        loop = fresh.float32_loop
        assert loop is not None
        fresh(np.ones(4, dtype=np.float32))
        assert fresh.float32_loop is loop

    def test_float32_loop_keeps_argument_checks_and_broadcasting(self) -> None:
        with pytest.raises(ValidationError):
            checked(np.ones(3, dtype=np.float32), -1.0, 0.5)
        result = chained(np.ones((2, 3), dtype=np.float32), np.array([1, 2, 3], dtype=np.float32))
        assert result.shape == (2, 3) and result.dtype == np.float32


@elementwise(target="parallel")
def parallel_scaled(x: Number, y: Number) -> Number:
    return 3.0 * x + y


@elementwise(cache=False, numba_options={"fastmath": True})
def uncached_fast(x: Number) -> Number:
    return x * 2.0


class TestCompilationOptions:
    def test_options_are_exposed(self) -> None:
        assert parallel_scaled.target == "parallel"
        assert parallel_scaled.cache is True
        assert uncached_fast.cache is False
        assert uncached_fast.numba_options == {"fastmath": True}
        assert double.target == "cpu"

    def test_parallel_target_matches_the_cpu_target(self) -> None:
        x = np.linspace(0.0, 10.0, 1001)
        np.testing.assert_allclose(parallel_scaled(x, 2.0), 3.0 * x + 2.0)
        np.testing.assert_allclose(parallel_scaled(x, x), 4.0 * x)

    def test_parallel_target_still_accepts_scalars_and_keywords(self) -> None:
        assert parallel_scaled(2.0, 1.0) == pytest.approx(7.0)
        assert parallel_scaled(y=1.0, x=np.array([1.0, 2.0]))[1] == pytest.approx(7.0)

    def test_parallel_target_keeps_dtypes(self) -> None:
        x = np.ones(5, dtype=np.float32)
        assert parallel_scaled(x, np.float32(1.0)).dtype == np.float32
        assert parallel_scaled(np.ones(5, dtype=np.float16), 1.0).dtype == np.float16
        assert parallel_scaled(np.ones(5, dtype=np.int64), 1.0).dtype == np.float64

    def test_numba_options_are_applied(self) -> None:
        np.testing.assert_allclose(uncached_fast(np.arange(4.0)), 2.0 * np.arange(4.0))

    def test_unknown_target_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown target"):

            @elementwise(target="gpu")  # type: ignore[call-overload]
            def broken(x: Number) -> Number:
                return x


@elementwise(cache=False, positive=("x",), bounds={"y": (0.0, 1.0)})
def uncached_checked(x: Number, y: Number = 0.5) -> Number:
    return x + y


class TestNaNInCheckedArguments:
    @pytest.mark.parametrize(
        "operands",
        [
            {"x": float("nan"), "y": 0.5},
            {"x": np.array([1.0, np.nan]), "y": 0.5},
            {"x": np.float32("nan"), "y": 0.5},
            {"x": [1.0, float("nan")], "y": 0.5},
            {"x": 1.0, "y": np.array([0.5, np.nan])},
        ],
    )
    def test_nan_is_rejected_naming_the_argument(self, operands: dict[str, typing.Any]) -> None:
        bad = "x" if np.isnan(np.asarray(operands["x"])).any() else "y"
        with pytest.raises(ValidationError, match=f"`{bad}` must not be NaN"):
            uncached_checked(**operands)

    def test_nan_in_an_unchecked_argument_is_allowed(self) -> None:
        @elementwise(cache=False, positive=("x",))
        def with_sentinel(x: Number, y: Number = np.nan) -> Number:
            return x if np.isnan(y) else x + y

        assert with_sentinel(x=2.0) == pytest.approx(2.0)
        assert with_sentinel(x=np.array([2.0]), y=np.nan)[0] == pytest.approx(2.0)

    def test_unchecked_calls_skip_the_nan_check(self) -> None:
        assert np.isnan(uncached_checked.unchecked(x=float("nan")))


class TestResultsOnValidInputs:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_checked_results_equal_the_plain_computation(self, dtype: type[np.floating]) -> None:
        x = np.linspace(0.1, 5.0, 40, dtype=dtype)
        y = np.linspace(0.0, 1.0, 40, dtype=dtype)
        np.testing.assert_array_equal(uncached_checked(x=x, y=y), x + y)
        np.testing.assert_array_equal(uncached_checked(x, y), uncached_checked.unchecked(x, y))

    def test_checks_look_at_every_element_of_a_multidimensional_array(self) -> None:
        x = np.ones((2, 3, 4))
        x[1, 2, 3] = -1.0
        with pytest.raises(ValidationError, match="`x` must be greater than zero"):
            uncached_checked(x=x, y=0.5)

    def test_array_scalar_and_sequence_operands_agree(self) -> None:
        expected = uncached_checked(x=np.array([1.0, 2.0]), y=np.array([0.25, 0.5]))
        np.testing.assert_array_equal(uncached_checked(x=[1.0, 2.0], y=(0.25, 0.5)), expected)
        assert uncached_checked(x=1.0, y=0.25) == expected[0]


class TestUnusualOperands:
    def test_empty_arrays_pass_the_checks_and_give_an_empty_result(self) -> None:
        assert uncached_checked(x=np.array([]), y=np.array([])).shape == (0,)

    def test_zero_dimensional_arrays_give_a_number(self) -> None:
        result = uncached_checked(x=np.array(2.0), y=np.array(0.5))
        assert np.ndim(result) == 0 and result == pytest.approx(2.5)

    def test_read_only_and_non_contiguous_arrays_are_accepted(self) -> None:
        base = np.arange(1.0, 11.0)
        read_only = base.copy()
        read_only.setflags(write=False)
        np.testing.assert_allclose(uncached_checked(x=read_only[::2], y=0.5), base[::2] + 0.5)

    @pytest.mark.parametrize("target", ["cpu", "parallel"])
    def test_integer_and_boolean_arrays_give_float64(self, target: str) -> None:
        @elementwise(cache=False, target=target)  # type: ignore[call-overload]
        def halved(x: Number) -> Number:
            return 0.5 * x

        assert halved(np.arange(4)).dtype == np.float64
        assert halved(np.array([True, False])).dtype == np.float64


class TestUnsupportedOperands:
    @pytest.mark.parametrize(
        "operand",
        [
            np.array(["a", "b"]),
            np.array([1 + 2j, 3 + 4j]),
            np.array([None, None], dtype=object),
            np.array(["2020-01-01"], dtype="datetime64[D]"),
            ["a", "b"],
            "text",
            None,
        ],
    )
    def test_a_dtype_that_is_not_numeric_raises_naming_function_and_argument(
        self, operand: typing.Any
    ) -> None:
        with pytest.raises(TypeError, match=r"uncached_checked\(\) argument 'x'"):
            uncached_checked(x=operand, y=0.5)


class TestShapeMismatch:
    def test_arrays_that_cannot_broadcast_raise_with_their_shapes(self) -> None:
        with pytest.raises(ValueError, match=r"uncached_checked\(\).*\(3,\), \(4,\)"):
            uncached_checked(x=np.ones(3), y=np.full(4, 0.5))


class TestBindMessages:
    def test_errors_list_the_valid_argument_names(self) -> None:
        with pytest.raises(TypeError, match="Valid arguments are: x, y"):
            uncached_checked(x=1.0, z=2.0)
        with pytest.raises(TypeError, match="Valid arguments are: x, y"):
            uncached_checked(y=0.5)


class TestParallelFallback:
    def test_a_loop_that_cannot_compile_falls_back_with_one_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @elementwise(cache=False, target="parallel")
        def tripled(x: Number) -> Number:
            return 3.0 * x

        def fail(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
            raise RuntimeError("no threading layer")

        monkeypatch.setattr(numba, "vectorize", fail)
        with pytest.warns(RuntimeWarning, match="parallel loop of 'tripled'") as warned:
            first = tripled(np.arange(4.0))
            second = tripled(np.arange(4.0))
        assert len(warned) == 1
        np.testing.assert_allclose(first, 3.0 * np.arange(4.0))
        np.testing.assert_array_equal(first, second)

    def test_a_float32_loop_that_cannot_compile_falls_back_to_float64(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @elementwise(cache=False)
        def tripled(x: Number) -> Number:
            return 3.0 * x

        def fail(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
            raise RuntimeError("cannot compile")

        monkeypatch.setattr(numba, "vectorize", fail)
        with pytest.warns(RuntimeWarning, match="float32 loop of 'tripled'"):
            result = tripled(np.ones(3, dtype=np.float32))
        assert result.dtype == np.float32

    def test_threads_started_together_share_one_lazily_compiled_loop(self) -> None:
        @elementwise(cache=False, target="parallel")
        def shifted(x: Number) -> Number:
            return x + 1.0

        threads = 6
        barrier = threading.Barrier(threads)

        def get_loop() -> object:
            barrier.wait()
            return shifted.get_parallel_loop()

        with ThreadPoolExecutor(max_workers=threads) as pool:
            loops = list(pool.map(lambda _: get_loop(), range(threads)))
        assert loops[0] is not None
        assert all(loop is loops[0] for loop in loops)
