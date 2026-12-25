"""Tests for `bores.reservoir.boundary.conditions`."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.reservoir.boundary.conditions import BoundaryConditions, BoundaryRegion
from bores.reservoir.boundary.types import (
    ConstantFluxBoundary,
    ConstantPressureBoundary,
    ProductivityIndexBoundary,
)
from bores.types import UnitSystem

BAR_PER_PSI = 0.0689475729


def make_conditions(condition: ConstantPressureBoundary | ProductivityIndexBoundary):
    region = BoundaryRegion(name="flank", face_positions=np.array([0, 1]), condition=condition)
    return BoundaryConditions(regions=[region])


class TestConvert:
    """Converting boundary conditions rescales their values and changes their unit system."""

    def test_a_pressure_boundary_is_given_in_the_target_unit_system(self) -> None:
        conditions = make_conditions(ConstantPressureBoundary(pressure=5000.0))
        converted = conditions.convert(UnitSystem.METRIC)
        assert converted.unit_system is UnitSystem.METRIC
        condition = converted.get_region("flank").condition
        assert condition.unit_system is UnitSystem.METRIC
        assert condition.pressure == pytest.approx(5000.0 * BAR_PER_PSI, rel=1e-6)

    def test_converting_there_and_back_returns_the_same_values(self) -> None:
        conditions = make_conditions(
            ProductivityIndexBoundary(pressure_boundary=3000.0, productivity_index=2.5)
        )
        back = conditions.convert(UnitSystem.METRIC).convert(UnitSystem.FIELD)
        condition = back.get_region("flank").condition
        assert back.unit_system is UnitSystem.FIELD
        assert condition.pressure_boundary == pytest.approx(3000.0, rel=1e-9)
        assert condition.productivity_index == pytest.approx(2.5, rel=1e-9)

    def test_a_flux_boundary_is_rescaled(self) -> None:
        region = BoundaryRegion(
            name="flank",
            face_positions=np.array([0]),
            condition=ConstantFluxBoundary(flux=1000.0),
        )
        converted = BoundaryConditions(regions=[region]).convert(UnitSystem.METRIC)
        assert converted.get_region("flank").condition.flux == pytest.approx(
            1000.0 * 0.028316846592, rel=1e-6
        )


class TestFaces:
    """A region's faces are each named once, by a position that is not from the end."""

    @pytest.mark.parametrize("positions", [[0, 1, 1], [3, 3]])
    def test_a_repeated_face_is_refused(self, positions: list[int]) -> None:
        with pytest.raises(ValidationError, match="more than once"):
            BoundaryRegion(
                name="flank",
                face_positions=np.array(positions),
                condition=ConstantFluxBoundary(),
            )

    def test_a_negative_face_position_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="negative"):
            BoundaryRegion(
                name="flank",
                face_positions=np.array([0, -1]),
                condition=ConstantFluxBoundary(),
            )
