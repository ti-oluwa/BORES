"""Tests for `bores.blackoil.satfunc.capillary_pressure.tables`."""

import numpy as np

from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
from bores.types import FluidPhase


class TestTwoPhaseCapillaryPressureTable:
    """A two-phase capillary pressure table accepts lists and evaluates arrays."""

    def test_capillary_pressure_table_accepts_lists_and_evaluates_arrays(self) -> None:
        table = TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=[0.2, 0.5, 0.8],
            capillary_pressure=[5.0, 1.0, 0.0],
            reference_phase="wetting",
        )
        values = table.get_capillary_pressure(np.array([[0.3, 0.6], [0.4, 0.7]]))
        assert values.shape == (2, 2)
