"""Tests for `bores.blackoil.satfunc.relperm.tables`."""

import numpy as np

from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
from bores.types import FluidPhase


class TestTwoPhaseRelPermTable:
    """A two-phase relative permeability table accepts lists and evaluates arrays."""

    def test_relperm_table_accepts_lists_and_evaluates_arrays(self) -> None:
        table = TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=[0.2, 0.5, 0.8],
            wetting_phase_relative_permeability=[0.0, 0.3, 1.0],
            non_wetting_phase_relative_permeability=[1.0, 0.4, 0.0],
            reference_phase="wetting",
        )
        values = table.get_wetting_phase_relative_permeability(np.array([[0.3, 0.6], [0.4, 0.7]]))
        assert values.shape == (2, 2)
