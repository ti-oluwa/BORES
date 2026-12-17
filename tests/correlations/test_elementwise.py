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
