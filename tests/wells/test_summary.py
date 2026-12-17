"""Tests for `bores.wells.summary`: well summary vectors."""

import types
import typing
from types import SimpleNamespace

import numpy as np
import pytest

from bores.schedule.base import ScheduleContext
from bores.types import UnitSystem
from bores.wells import summary as well_summary


def well_vector_context() -> tuple[SimpleNamespace, ScheduleContext]:
    from bores.schedule.base import ScheduleContext
    from bores.simulation.workspace import SimulationWorkspace
    from bores.wells.compile import WellKind
    from bores.wells.workspace import accumulate_well_volumes, build_wells_workspace

    rows = {"P1": 0, "I1": 1}
    wells = types.SimpleNamespace(
        names=("P1", "I1"),
        well_kinds=np.array([WellKind.PRODUCER, WellKind.INJECTOR], dtype=np.int32),
        well_row=lambda *, name: rows[name],
    )
    workspace = build_wells_workspace(n_wells=2, n_connections=2)
    workspace.surface_oil_rates[:] = [1000.0, 0.0]
    workspace.surface_water_rates[:] = [400.0, 1200.0]
    workspace.surface_gas_rates[:] = [5e5, 0.0]
    accumulate_well_volumes(workspace=workspace, step_size=10.0)
    context = ScheduleContext(
        time=10.0,
        extra={"workspace": SimulationWorkspace(None, None, None, workspace, None, None, None)},
    )
    return types.SimpleNamespace(wells=wells, unit_system=UnitSystem.FIELD), context


class TestPerWellVectors:
    """Per-well vectors report only the wells of their own kind."""

    @pytest.mark.parametrize(
        ("vector", "well_name", "expected"),
        [
            (well_summary.WellWaterProductionRate, "P1", 400.0),
            (well_summary.WellWaterProductionRate, "I1", 0.0),
            (well_summary.WellWaterInjectionRate, "I1", 1200.0),
            (well_summary.WellWaterInjectionRate, "P1", 0.0),
            (well_summary.WellWaterProductionTotal, "I1", 0.0),
            (well_summary.WellWaterInjectionTotal, "P1", 0.0),
            (well_summary.WellWaterInjectionTotal, "I1", 12000.0),
            (well_summary.WellWaterCut, "I1", 0.0),
        ],
    )
    def test_per_well_vectors_only_report_wells_of_their_own_kind(
        self, vector: typing.Any, well_name: str, expected: float
    ) -> None:
        model, context = well_vector_context()
        assert vector(well_name=well_name)(model, context) == pytest.approx(expected)
