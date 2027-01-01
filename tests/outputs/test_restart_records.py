"""Tests for `bores.outputs.restart_records` and the arrays a group holds beyond the solution."""

import datetime
import types
import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.grids.factories.cartesian import make_cartesian_grid
from bores.outputs.records import RecordFile
from bores.outputs.restart import RestartWriter, build_restart_layout
from bores.outputs.restart_records import (
    RestartAquifers,
    RestartDetails,
    build_threshold_pressure_matrix,
)
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.reservoir.boundary.compile import compile_boundary_conditions
from bores.reservoir.boundary.conditions import BoundaryConditions
from bores.reservoir.boundary.factories import make_boundary_conditions
from bores.reservoir.boundary.workspace import build_aquifer_workspace
from bores.reservoir.equilibrium.threshold_pressures import get_pair_keys
from bores.types import UnitSystem
from tests.outputs.factories import make_phases

CUBIC_FEET_PER_BARREL = 5.614583


def make_state(*, history: bool = False) -> typing.Any:
    """Two cells, with a saturation history if asked for."""
    hysteresis = (
        types.SimpleNamespace(
            max_water_saturation=np.array([0.4, 0.5]),
            min_water_saturation=np.array([0.15, 0.25]),
            max_gas_saturation=np.array([0.3, 0.0]),
            min_gas_saturation=np.array([0.0, 0.0]),
            water_reversal_saturation=np.array([0.35, 0.45]),
            gas_reversal_saturation=np.array([0.3, 0.0]),
            water_imbibition_flag=np.array([True, False]),
            gas_imbibition_flag=np.array([False, False]),
        )
        if history
        else None
    )
    return types.SimpleNamespace(
        pressure=np.full(2, 3000.0),
        solution_gor=np.full(2, 500.0),
        gas_saturation=np.full(2, 0.1),
        water_saturation=np.full(2, 0.2),
        hysteresis=hysteresis,
    )


def write_group(path: Path, *, state: typing.Any, details: RestartDetails | None = None) -> None:
    layout = build_restart_layout(
        dimensions=(2, 1, 1),
        active_cells=np.arange(2, dtype=np.int64),
        unit_system=UnitSystem.FIELD,
        start_date=datetime.datetime(2015, 1, 1),
        phases=make_phases(),
        wells=None,
    )
    writer = RestartWriter(layout=layout, path=path)
    writer.add_group(sequence=0, time=0.0, time_steps=0, reservoir=state, details=details)
    writer.close()


class TestHistoryArrays:
    def test_the_highest_oil_saturation_is_what_the_lowest_water_leaves(
        self, tmp_path: Path
    ) -> None:
        write_group(tmp_path / "CASE.UNRST", state=make_state(history=True))
        with RecordFile(tmp_path / "CASE.UNRST") as file:
            np.testing.assert_allclose(file["SOMAX"].read(), [0.85, 0.75], rtol=1e-6)
            np.testing.assert_allclose(file["SGMAX"].read(), [0.3, 0.0], rtol=1e-6)
            np.testing.assert_array_equal(file["SWHYIMB"].read(), [1.0, 0.0])

    def test_a_run_without_history_writes_none_of_it(self, tmp_path: Path) -> None:
        write_group(tmp_path / "CASE.UNRST", state=make_state())
        with RecordFile(tmp_path / "CASE.UNRST") as file:
            names = {entry.name for entry in file.entries}
        assert not names & {"SOMAX", "SGMAX", "SWMAX", "PPCW", "THRESHPR", "WATKR", "IAAQ"}

    def test_what_the_run_knows_is_written_with_the_solution(self, tmp_path: Path) -> None:
        details = RestartDetails(
            oil_relative_permeability=np.array([0.5, 0.6]),
            maximum_water_capillary_pressure=np.array([12.0, 13.0]),
            threshold_pressures=np.array([[0.0, 5.0], [5.0, 0.0]]),
        )
        write_group(tmp_path / "CASE.UNRST", state=make_state(), details=details)
        with RecordFile(tmp_path / "CASE.UNRST") as file:
            np.testing.assert_allclose(file["OILKR"].read(), [0.5, 0.6], rtol=1e-6)
            np.testing.assert_allclose(file["PPCW"].read(), [12.0, 13.0])
            np.testing.assert_allclose(file["THRESHPR"].read(), [0.0, 5.0, 5.0, 0.0])


class TestThresholdPressureMatrix:
    def test_a_defaulted_pair_takes_the_value_its_connections_were_given(self) -> None:
        pairs = get_pair_keys(first=np.array([1, 2]), second=np.array([2, 3]))
        matrix = build_threshold_pressure_matrix(
            regions=np.array([1, 2, 3]),
            pair_keys=pairs,
            pair_pressures=np.array([5.0, np.nan]),
            connection_regions=np.array([[1, 2], [2, 3]]),
            connection_thresholds=np.array([5.0, 7.5]),
        )
        np.testing.assert_array_equal(matrix, [[0, 5, 0], [5, 0, 7.5], [0, 7.5, 0]])


class TestAquiferRecords:
    def test_a_fetkovich_aquifer_states_its_water_in_stock_tank_barrels(
        self, tmp_path: Path
    ) -> None:
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=100.0, dy=100.0, dz=20.0)
        aquifer = FetkovichAquifer(
            initial_pressure=3000.0,
            aquifer_compressibility=3.0e-6,
            initial_aquifer_water_volume=1.0e6 * CUBIC_FEET_PER_BARREL,
            aquifer_productivity_index=50.0 * CUBIC_FEET_PER_BARREL,
            aquifer_id=1,
        )
        conditions: BoundaryConditions = make_boundary_conditions(
            grid, sides={"right": aquifer}, unit_system=UnitSystem.FIELD
        )
        region = attrs.evolve(conditions.regions[0], name="aquifer_1")
        conditions = attrs.evolve(conditions, regions=[region])
        reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
        compiled = compile_boundary_conditions(conditions, reservoir)  # type: ignore[arg-type]
        workspace = build_aquifer_workspace(compiled.aquifers)
        details = RestartDetails(
            aquifers=RestartAquifers(
                compiled=compiled, workspace=workspace, flux_values=np.zeros(compiled.n_faces)
            )
        )
        write_group(tmp_path / "CASE.UNRST", state=make_state(), details=details)
        with RecordFile(tmp_path / "CASE.UNRST") as file:
            constants = file["SAAQ"].read()
            connections = file["ICAQ"].read()
            header = file["INTEHEAD"].read()
        assert constants[1] == pytest.approx(1.0e6, rel=1e-5)
        assert constants[2] == pytest.approx(50.0, rel=1e-5)
        # i, j, k of the cell, its place with k fastest, and the side I+
        assert list(connections[:5]) == [2, 1, 1, 2, 2]
        assert header[40] == 1
