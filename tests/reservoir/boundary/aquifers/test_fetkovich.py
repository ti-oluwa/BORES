"""Tests for `bores.reservoir.boundary.aquifers.fetkovich`."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.types import Number

PHYSICAL = {
    "initial_pressure": 4000.0,
    "aquifer_permeability": 100.0,
    "aquifer_porosity": 0.2,
    "aquifer_compressibility": 1e-5,
    "water_viscosity": 0.5,
    "inner_radius": 1000.0,
    "outer_radius": 5000.0,
    "aquifer_thickness": 50.0,
}


class TestFetkovichAquifer:
    """A Fetkovich aquifer must have a productivity index and a volume that are positive."""

    def test_a_radius_ratio_that_makes_the_index_negative_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="outer_radius"):
            FetkovichAquifer(**{**PHYSICAL, "outer_radius": 2000.0})

    @pytest.mark.parametrize(
        "name",
        [
            "initial_pressure",
            "aquifer_permeability",
            "aquifer_porosity",
            "aquifer_compressibility",
            "water_viscosity",
            "aquifer_thickness",
        ],
    )
    @pytest.mark.parametrize("value", [0.0, -1.0, np.nan])
    def test_a_physical_property_that_is_not_positive_is_refused(
        self, name: str, value: Number
    ) -> None:
        with pytest.raises(ValidationError, match=name):
            FetkovichAquifer(**{**PHYSICAL, name: value})

    @pytest.mark.parametrize("value", [0.0, -5.0, np.nan, np.inf])
    def test_a_calibrated_index_that_is_not_positive_and_finite_is_refused(
        self, value: Number
    ) -> None:
        with pytest.raises(ValidationError, match="aquifer_productivity_index"):
            FetkovichAquifer(
                initial_pressure=4000.0,
                aquifer_productivity_index=value,
                initial_aquifer_water_volume=1e9,
                aquifer_compressibility=3e-6,
            )

    @pytest.mark.parametrize("angle", [0.0, -90.0, 361.0, np.nan])
    def test_an_angle_outside_a_circle_is_refused(self, angle: Number) -> None:
        with pytest.raises(ValidationError, match="angle"):
            FetkovichAquifer(**PHYSICAL, angle=angle)
