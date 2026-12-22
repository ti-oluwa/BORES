"""Tests for `bores.reservoir.mass`."""

import numpy as np
import pytest

from bores.reservoir.mass import any_positive
from bores.types import (
    FloatArray,
    OneDimension,
)


class TestAnyPositive:
    """`any_positive` says whether a cell array has a value above zero."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (np.array([-1.0, 0.0]), False),
            (np.array([-1.0, 0.1]), True),
            (np.array([0.0, 0.0]), False),
            (np.array([]), False),
        ],
    )
    def test_it_finds_a_value_above_zero(
        self, value: FloatArray[OneDimension], expected: bool
    ) -> None:
        assert any_positive(value) is expected
