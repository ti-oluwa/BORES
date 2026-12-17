"""Tests for `bores.wells.compile`."""

import types

import numpy as np
import pytest

from bores.wells.base import WellType
from bores.wells.compile import CompiledWellControls


def build_compiled_controls() -> CompiledWellControls:
    from bores.types import FluidPhase
    from bores.wells.compile import compile_well_controls
    from bores.wells.controls import (
        InjectorControl,
        InjectorControlMode,
        ProducerControl,
        ProducerControlMode,
    )

    wells = {
        name: types.SimpleNamespace(well_type=well_type)
        for name, well_type in (
            ("P1", WellType.PRODUCER),
            ("I1", WellType.INJECTOR),
            ("P2", WellType.PRODUCER),
        )
    }
    controls = {
        "P1": ProducerControl(
            mode=ProducerControlMode.BHP,
            target_bhp=1000.0,
            vfp_table=3,
            artificial_lift_quantity=250.0,
        ),
        "I1": InjectorControl(
            injected_phase=FluidPhase.WATER,
            mode=InjectorControlMode.BHP,
            target_bhp=4000.0,
            vfp_table=4,
        ),
    }
    return compile_well_controls(names=["P1", "I1", "P2"], controls=controls, wells=wells)


class TestVfpControls:
    """Compiled controls carry VFP table numbers and ALQ."""

    def test_compiled_controls_carry_vfp_table_numbers_and_alq(self) -> None:
        from bores.wells.compile import UNSET_INT

        compiled = build_compiled_controls()
        assert compiled.vfp_table_numbers.tolist() == [3, 4, UNSET_INT]
        assert np.allclose(compiled.artificial_lift_quantities, [250.0, 0.0, 0.0])
        assert compiled.get_vfp_table_number(well_row=0) == 3
        assert compiled.get_vfp_table_number(well_row=2) is None
        compiled.set_vfp_table_number(well_row=np.array([0, 2]), value=np.array([7, 8]))
        compiled.set_artificial_lift_quantity(well_row=0, value=400.0)
        assert compiled.get_vfp_table_number(well_row=np.array([0, 2])).tolist() == [7, 8]
        assert compiled.get_artificial_lift_quantity(well_row=0) == pytest.approx(400.0)
