"""Tests for `bores.precision`."""

from collections.abc import Iterator

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.precision import (
    COMPUTE_DTYPE,
    Precision,
    get_output_precision,
    output_precision,
    set_output_precision,
)
from bores.reservoir.state import Hysteresis


@pytest.fixture(autouse=True)
def restore_precision() -> Iterator[None]:
    """Puts the default precision back after a test that changes it."""
    original = get_output_precision()
    yield
    set_output_precision(original)


class TestPrecision:
    """A precision is made from what names single or double, and nothing else."""

    @pytest.mark.parametrize("value", [Precision.SINGLE, "single", "float32", np.float32])
    def test_what_names_single_precision_is_it(self, value: object) -> None:
        assert Precision(value) is Precision.SINGLE

    @pytest.mark.parametrize("value", [None, "float16", np.int64, "half", object()])
    def test_anything_else_is_refused(self, value: object) -> None:
        with pytest.raises(ValidationError):
            Precision(value)


class TestOutputPrecision:
    """The precision new cases yield states in."""

    def test_it_is_double_unless_set(self) -> None:
        assert get_output_precision() is Precision.DOUBLE

    def test_a_block_sets_it_and_restores_after_an_error(self) -> None:
        with pytest.raises(RuntimeError), output_precision("single"):
            assert get_output_precision() is Precision.SINGLE
            raise RuntimeError
        assert get_output_precision() is Precision.DOUBLE

    def test_it_does_not_reach_what_is_solved_from(self) -> None:
        with output_precision("single"):
            assert COMPUTE_DTYPE == np.float64
            hysteresis = Hysteresis.from_saturation(
                water_saturation=np.array([0.2, 0.4]), gas_saturation=np.array([0.0, 0.1])
            )
        assert hysteresis.max_water_saturation.dtype == np.float64
