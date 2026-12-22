"""Tests for `bores.precision`."""

from collections.abc import Iterator

import numpy as np
import pytest

from bores.precision import (
    get_compute_dtype,
    get_dtype,
    get_floating_point_info,
    set_dtype,
    use_32bit_precision,
    use_64bit_precision,
    with_precision,
)


@pytest.fixture(autouse=True)
def restore_precision() -> Iterator[None]:
    """Puts the default precision back after a test that changes it."""
    original = get_dtype()
    yield
    set_dtype(original)


class TestPrecision:
    """The active floating-point precision and how to change it."""

    def test_the_default_is_double_precision(self) -> None:
        assert np.dtype(get_dtype()) == np.float64

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, "float64"])
    def test_set_dtype_changes_the_active_dtype(self, dtype: type[np.floating] | str) -> None:
        set_dtype(dtype)
        assert get_dtype() == np.dtype(dtype)

    def test_use_64bit_and_use_32bit_precision(self) -> None:
        use_64bit_precision()
        assert get_dtype() == np.float64
        use_32bit_precision()
        assert get_dtype() == np.float32

    def test_with_precision_applies_inside_and_restores_after(self) -> None:
        use_32bit_precision()
        with with_precision(np.float64):
            assert get_dtype() == np.float64
        assert get_dtype() == np.float32

    def test_with_precision_restores_after_an_error(self) -> None:
        use_32bit_precision()
        with pytest.raises(RuntimeError):
            with with_precision(np.float64):
                raise RuntimeError
        assert get_dtype() == np.float32

    def test_with_precision_nests(self) -> None:
        with with_precision(np.float64):
            with with_precision(np.float32):
                assert get_dtype() == np.float32
            assert get_dtype() == np.float64

    def test_floating_point_info_of_a_dtype_is_that_dtypes(self) -> None:
        assert get_floating_point_info(np.float32).eps == pytest.approx(np.finfo(np.float32).eps)
        assert get_floating_point_info(np.float64).eps == pytest.approx(np.finfo(np.float64).eps)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_the_compute_dtype_and_its_constants_do_not_follow_the_storage_precision(
        self, dtype: type[np.floating]
    ) -> None:
        with with_precision(dtype):
            assert get_dtype() == np.dtype(dtype)
            assert get_compute_dtype() == np.float64
            assert get_floating_point_info().eps == pytest.approx(np.finfo(np.float64).eps)
