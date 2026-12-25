"""Tests for `bores.reservoir.boundary.types`."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.reservoir.boundary.types import (
    ConstantFluxBoundary,
    ConstantPressureBoundary,
    ProductivityIndexBoundary,
)
from bores.types import Number


class TestParameters:
    """Pressures, fluxes and indices must be finite numbers."""

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_a_pressure_that_is_not_finite_is_refused(self, value: Number) -> None:
        with pytest.raises(ValidationError, match="pressure"):
            ConstantPressureBoundary(pressure=value)

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_a_flux_that_is_not_finite_is_refused(self, value: Number) -> None:
        with pytest.raises(ValidationError, match="flux"):
            ConstantFluxBoundary(flux=value)

    @pytest.mark.parametrize("value", [-1.0, np.nan])
    def test_a_productivity_index_that_is_negative_or_not_a_number_is_refused(
        self, value: Number
    ) -> None:
        with pytest.raises(ValidationError, match="productivity_index"):
            ProductivityIndexBoundary(pressure_boundary=3000.0, productivity_index=value)
