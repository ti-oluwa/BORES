"""Tests for `bores.utils`."""

import numpy as np
import pytest

from bores.precision import with_precision
from bores.types import (
    AnyDimension,
    FloatOrArray,
    Number,
)
from bores.utils import (
    apply_mask,
    array,
    clip,
    clip_scalar,
    get_mask,
    is_scalar_like,
    max_,
    min_,
    none_if_nan,
    scale,
    scale_and_offset,
    scale_non_empty,
)


class TestArray:
    """`array` builds arrays in the active precision unless told otherwise."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_uses_the_active_precision(self, dtype: type[np.floating]) -> None:
        with with_precision(dtype):
            assert array([1, 2, 3]).dtype == dtype

    def test_an_explicit_dtype_wins(self) -> None:
        with with_precision(np.float32):
            assert array([1, 2], dtype=np.int64).dtype == np.int64


class TestClip:
    """`clip` and `clip_scalar` bound a value into `[low, high]`."""

    @pytest.mark.parametrize(
        ("value", "expected"), [(-1.0, 0.0), (0.5, 0.5), (2.0, 1.0), (0.0, 0.0), (1.0, 1.0)]
    )
    def test_clip_scalar(self, value: Number, expected: Number) -> None:
        assert clip_scalar(value, 0.0, 1.0) == expected

    def test_clip_applies_elementwise(self) -> None:
        values = np.array([-1.0, 0.25, 3.0])
        np.testing.assert_array_equal(clip(values, 0.0, 1.0), [0.0, 0.25, 1.0])


class TestMasks:
    """`apply_mask` writes into the selected cells and `get_mask` fills the others."""

    @pytest.mark.parametrize("shape", [(4,), (3, 2), (2, 2, 2)])
    def test_apply_mask_copies_values_only_where_selected(self, shape: tuple[int, ...]) -> None:
        a = np.zeros(shape)
        mask = np.zeros(shape, dtype=bool)
        mask.flat[::2] = True
        values = np.full(shape, 5.0)
        apply_mask(a, mask, values)
        np.testing.assert_array_equal(a, np.where(mask, 5.0, 0.0))

    @pytest.mark.parametrize("shape", [(3, 2), (2, 2, 2), (2, 2, 2, 2)])
    def test_get_mask_keeps_selected_cells_and_fills_the_rest(
        self, shape: tuple[int, ...]
    ) -> None:
        a = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
        mask = a % 2 == 0
        result = get_mask(a, mask, -1.0)
        np.testing.assert_array_equal(result, np.where(mask, a, -1.0))
        assert result is not a

    def test_get_mask_defaults_to_nan(self) -> None:
        a = np.ones((2, 2))
        result = get_mask(a, np.array([[True, False], [False, True]]))
        assert np.isnan(result[0, 1]) and np.isnan(result[1, 0])
        assert result[0, 0] == 1.0


class TestMinMax:
    """`min_` and `max_` take a float or an array."""

    def test_a_float_is_returned_unchanged(self) -> None:
        assert min_(2.5) == 2.5
        assert max_(2.5) == 2.5

    def test_an_array_is_reduced(self) -> None:
        values = np.array([3.0, -1.0, 2.0])
        assert min_(values) == -1.0
        assert max_(values) == 3.0


class TestScaling:
    """`scale`, `scale_non_empty` and `scale_and_offset` keep the dtype and skip trivial work."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_scale_keeps_the_dtype(self, dtype: type[np.floating]) -> None:
        result = scale(np.array([1.0, 2.0], dtype=dtype), 3.0)
        assert result.dtype == dtype
        np.testing.assert_allclose(result, [3.0, 6.0])

    def test_scale_by_one_returns_the_same_object(self) -> None:
        values = np.array([1.0, 2.0])
        assert scale(values, 1) is values

    def test_none_passes_through(self) -> None:
        assert scale(None, 2.0) is None
        assert scale_non_empty(None, 2.0) is None
        assert scale_and_offset(None, 2.0, 1.0) is None

    def test_scale_works_on_a_scalar(self) -> None:
        assert scale(2.0, 4.0) == 8.0

    def test_scale_non_empty_leaves_an_empty_array_alone(self) -> None:
        empty = np.array([])
        assert scale_non_empty(empty, 3.0) is empty

    def test_scale_non_empty_leaves_zero_alone_and_scales_the_rest(self) -> None:
        assert scale_non_empty(0.0, 3.0) == 0.0
        assert scale_non_empty(2.0, 3.0) == 6.0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_scale_and_offset_applies_the_affine_map(self, dtype: type[np.floating]) -> None:
        result = scale_and_offset(np.array([0.0, 100.0], dtype=dtype), 1.8, 32.0)
        assert result.dtype == dtype
        np.testing.assert_allclose(result, [32.0, 212.0], rtol=1e-6)

    def test_scale_and_offset_with_nothing_to_do_returns_the_same_object(self) -> None:
        values = np.array([1.0])
        assert scale_and_offset(values, 1, 0) is values


class TestSmallHelpers:
    """Small predicates and converters."""

    def test_none_if_nan(self) -> None:
        assert none_if_nan(float("nan")) is None
        assert none_if_nan(0.0) == 0.0

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(1.0, True), (np.float32(1.0), True), (np.array(1.0), True), (np.ones(2), False)],
    )
    def test_is_scalar_like(self, value: FloatOrArray[AnyDimension], expected: bool) -> None:
        assert is_scalar_like(value) is expected
