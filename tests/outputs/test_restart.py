"""Tests for `bores.outputs.restart`: what a group of the restart file says about the state."""

import datetime
import types
import typing
from pathlib import Path

import numpy as np
import pytest

from bores.outputs.records import RecordFile
from bores.outputs.restart import (
    RestartCadence,
    RestartFile,
    RestartMode,
    RestartSchedule,
    RestartWriter,
    build_restart_layout,
    get_control_code,
)
from bores.outputs.run import OutputPlan, RunOutputs
from bores.simulation.run import run
from bores.types import UnitSystem
from bores.units import get_darcy_flow_constant
from bores.wells.controls import LimitKind
from bores.wells.runtime.compile import (
    UNSET_INT,
    CompiledLimits,
    InjectorControlModeTag,
    ProducerControlModeTag,
    RateQuantityTag,
)
from tests.outputs.factories import make_phases
from tests.outputs.test_run import build_recording_case
from tests.solvers.factories import make_tiny_case

IWEL_ITEMS = 155
"""The items of one well in `IWEL`."""

XWEL_ITEMS = 131
"""The items of one well in `XWEL`."""

SCON_ITEMS = 42
"""The items of one connection in `SCON`."""

XCON_ITEMS = 58
"""The items of one connection in `XCON`."""


def make_limits(*, kind: LimitKind, quantity: int = UNSET_INT) -> CompiledLimits:
    """Makes the limits of one well that has one limit."""
    empty = np.zeros(1, dtype=np.float64)
    return CompiledLimits(
        well_offsets=np.array([0, 1], dtype=np.int32),
        kinds=np.array([int(kind)], dtype=np.int32),
        quantities=np.array([quantity], dtype=np.int32),
        min_values=empty,
        max_values=empty,
        workover_actions=np.array([UNSET_INT], dtype=np.int32),
        end_run_flags=np.zeros(1, dtype=np.int32),
    )


class TestControlCode:
    @pytest.mark.parametrize(
        ("mode", "is_injector", "phase", "limit", "expected"),
        [
            (ProducerControlModeTag.OIL_RATE, False, 0, None, 1),
            (ProducerControlModeTag.WATER_RATE, False, 0, None, 2),
            (ProducerControlModeTag.GAS_RATE, False, 0, None, 3),
            (ProducerControlModeTag.LIQUID_RATE, False, 0, None, 4),
            (ProducerControlModeTag.BHP, False, 0, None, 7),
            (ProducerControlModeTag.THP, False, 0, None, 6),
            (ProducerControlModeTag.GROUP, False, 0, None, -1),
            (InjectorControlModeTag.RATE, True, 0, None, 1),
            (InjectorControlModeTag.RATE, True, 1, None, 2),
            (InjectorControlModeTag.RATE, True, 2, None, 3),
            (InjectorControlModeTag.BHP, True, 1, None, 7),
            (InjectorControlModeTag.GROUP, True, 2, None, -1),
        ],
    )
    def test_a_well_with_no_binding_limit_has_the_code_of_its_own_control(
        self,
        mode: int,
        is_injector: bool,
        phase: int,
        limit: None,
        expected: int,
    ) -> None:
        code = get_control_code(
            mode=mode,
            is_injector=is_injector,
            phase=phase,
            limits=make_limits(kind=LimitKind.BHP),
            limit_row=UNSET_INT,
        )
        assert code == expected

    @pytest.mark.parametrize(
        ("kind", "quantity", "expected"),
        [
            (LimitKind.BHP, UNSET_INT, 7),
            (LimitKind.THP, UNSET_INT, 6),
            (LimitKind.RATE, RateQuantityTag.OIL, 1),
            (LimitKind.RATE, RateQuantityTag.GAS, 3),
            (LimitKind.RATE, RateQuantityTag.LIQUID, 4),
            (LimitKind.RATE, RateQuantityTag.RESERVOIR, 5),
            (LimitKind.ECONOMIC, UNSET_INT, 1),
        ],
    )
    def test_a_limit_that_binds_gives_the_control_the_well_is_held_at(
        self, kind: LimitKind, quantity: int, expected: int
    ) -> None:
        code = get_control_code(
            mode=ProducerControlModeTag.OIL_RATE,
            is_injector=False,
            phase=0,
            limits=make_limits(kind=kind, quantity=quantity),
            limit_row=0,
        )
        assert code == expected

    def test_a_limit_that_binds_wins_over_group_control(self) -> None:
        code = get_control_code(
            mode=ProducerControlModeTag.GROUP,
            is_injector=False,
            phase=0,
            limits=make_limits(kind=LimitKind.BHP),
            limit_row=0,
        )
        assert code == 7


class TestWellsOfARestartFile:
    @pytest.fixture(scope="class")
    def groups(self, tmp_path_factory: pytest.TempPathFactory) -> dict[str, typing.Any]:
        directory = tmp_path_factory.mktemp("restart")
        list(
            run(
                build_recording_case(days=3.0),
                outputs=OutputPlan(directory=directory, reports=()),
                yield_states=False,
            )
        )
        with RestartFile(directory / "CASE.UNRST") as restart:
            last = len(restart) - 1
            return {
                name: np.asarray(restart.read(name, group=last), dtype=np.float64)
                for name in ("IWEL", "XWEL", "SCON", "XCON")
            }

    def test_the_connection_factor_is_that_of_the_file_and_not_the_geometric_well_index(
        self, groups: dict[str, typing.Any]
    ) -> None:
        factors = groups["SCON"].reshape(-1, SCON_ITEMS)
        assert factors[:, 0] == pytest.approx([10.610335, 10.610335], rel=1e-3)
        assert factors[:, 11].tolist() == factors[:, 0].tolist()

    def test_a_well_with_one_connection_gives_it_what_the_well_flows(
        self, groups: dict[str, typing.Any]
    ) -> None:
        connections = groups["XCON"].reshape(-1, XCON_ITEMS)
        wells = groups["XWEL"].reshape(-1, XWEL_ITEMS)
        assert connections[:, :3] == pytest.approx(wells[:, :3])
        assert connections[:, 49] == pytest.approx(wells[:, 4], rel=1e-3)
        assert np.abs(connections[:, 49]).min() > 0.0

    def test_the_control_of_each_well_is_the_one_it_is_held_at(
        self, groups: dict[str, typing.Any]
    ) -> None:
        wells = groups["IWEL"].reshape(-1, IWEL_ITEMS)
        assert wells[:, 7].tolist() == [1, 3]
        assert wells[:, 8].tolist() == wells[:, 7].tolist()


class TestConnectionFactorScale:
    @pytest.mark.parametrize(
        ("unit_system", "per_unit"),
        [(UnitSystem.METRIC, 1.0), (UnitSystem.FIELD, 1.0 / 5.614583333333333)],
    )
    def test_it_is_the_flow_constant_of_the_unit_system_in_the_unit_of_the_file(
        self, unit_system: UnitSystem, per_unit: float
    ) -> None:
        layout = build_restart_layout(
            dimensions=(2, 2, 2),
            active_cells=np.arange(8, dtype=np.int64),
            unit_system=unit_system,
            start_date=datetime.datetime(2015, 1, 1),
            phases=make_phases(),
            wells=None,
        )
        expected = 2.0 * np.pi * get_darcy_flow_constant(unit_system) * per_unit
        assert layout.connection_factor_scale == pytest.approx(expected, rel=1e-9)


class TestSolutionArrays:
    @pytest.mark.parametrize(
        ("dissolved", "vaporized"), [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_the_header_and_the_arrays_agree_on_the_dissolved_gas_and_vaporized_oil(
        self, tmp_path: Path, dissolved: bool, vaporized: bool
    ) -> None:
        layout = build_restart_layout(
            dimensions=(2, 1, 1),
            active_cells=np.arange(2, dtype=np.int64),
            unit_system=UnitSystem.FIELD,
            start_date=datetime.datetime(2015, 1, 1),
            phases=make_phases(dissolved_gas_in_oil=dissolved, vaporized_oil=vaporized),
            wells=None,
        )
        state = types.SimpleNamespace(
            pressure=np.full(2, 3000.0),
            solution_gor=np.full(2, 500.0),
            vaporized_oil_gas_ratio=np.full(2, 0.001),
            gas_saturation=np.full(2, 0.1),
            water_saturation=np.full(2, 0.2),
            hysteresis=None,
        )
        path = tmp_path / "CASE.UNRST"
        writer = RestartWriter(layout=layout, path=path)
        writer.add_group(
            sequence=0, time=0.0, time_steps=0, reservoir=typing.cast("typing.Any", state)
        )
        writer.close()
        with RecordFile(path) as file:
            logicals = np.asarray(file["LOGIHEAD"].read())
            names = {entry.name for entry in file.entries}
        assert bool(logicals[0]) is dissolved
        assert bool(logicals[1]) is vaporized
        assert ("RS" in names) is dissolved
        assert ("RV" in names) is vaporized


class TestWhichStepsAreWritten:
    """The decision `is_restart_due` makes for each accepted step."""

    @staticmethod
    def make_outputs(*, directory: Path, restart: RestartCadence | RestartSchedule) -> RunOutputs:
        """Makes outputs that write a restart file."""
        outputs = RunOutputs(plan=OutputPlan(directory=directory, restart=restart))
        outputs.restart_layout = typing.cast("typing.Any", object())
        outputs.start_date = datetime.datetime(2015, 1, 1)
        outputs.unit_system = UnitSystem.FIELD
        return outputs

    @pytest.mark.parametrize(
        ("mode", "frequency", "days", "expected"),
        [
            (RestartMode.YEARLY, 1, [100.0, 400.0, 800.0], [False, True, True]),
            (RestartMode.YEARLY, 2, [400.0, 800.0, 1200.0], [False, True, False]),
            (RestartMode.MONTHLY, 3, [20.0, 70.0, 100.0, 150.0], [False, False, True, False]),
        ],
    )
    def test_a_yearly_or_monthly_cadence_writes_the_first_report_step_of_every_frequency_th_period(
        self,
        tmp_path: Path,
        mode: RestartMode,
        frequency: int,
        days: list[float],
        expected: list[bool],
    ) -> None:
        outputs = self.make_outputs(
            directory=tmp_path, restart=RestartCadence(mode=mode, frequency=frequency)
        )
        outputs.last_period = (2015, 1)
        decisions = []
        for index, day in enumerate(days):
            outputs.previous_row_time = day - 1.0
            decided = outputs.is_restart_due(time=day, is_report=True, report_steps=index + 1)
            decisions.append(decided)
            if decided:
                date = outputs.date_at(time=day)
                outputs.last_period = (date.year, date.month)
        assert decisions == expected

    def test_the_cadence_in_force_when_the_step_began_decides(self, tmp_path: Path) -> None:
        schedule = RestartSchedule(entries=((0.0, None), (10.0, RestartCadence())))
        outputs = self.make_outputs(directory=tmp_path, restart=schedule)
        outputs.previous_row_time = 9.0
        assert not outputs.is_restart_due(time=10.0, is_report=True, report_steps=1)
        outputs.previous_row_time = 10.0
        assert outputs.is_restart_due(time=12.0, is_report=True, report_steps=2)


class TestConnectionsOfAWellWithSeveral:
    @pytest.fixture(scope="class")
    def groups(self, tmp_path_factory: pytest.TempPathFactory) -> dict[str, typing.Any]:
        directory = tmp_path_factory.mktemp("restart")
        case, _, _ = make_tiny_case(name="layered_five_spot")
        case = case.update(
            runspec=lambda runspec: runspec.update(
                timer=lambda timer: timer and timer.update(simulation_time=10.0)
            )
        )
        list(run(case, outputs=OutputPlan(directory=directory, reports=()), yield_states=False))
        with RestartFile(directory / "CASE.UNRST") as restart:
            last = len(restart) - 1
            return {
                name: np.asarray(restart.read(name, group=last), dtype=np.float64)
                for name in ("INTEHEAD", "IWEL", "XWEL", "XCON")
            }

    def test_their_surface_rates_add_up_to_those_of_the_well(
        self, groups: dict[str, typing.Any]
    ) -> None:
        wells = groups["XWEL"].reshape(-1, XWEL_ITEMS)
        connections = groups["XCON"].reshape(wells.shape[0], -1, XCON_ITEMS)
        assert groups["IWEL"].reshape(-1, IWEL_ITEMS)[:, 4].tolist() == [3, 3]
        assert connections[:, :, :3].sum(axis=1) == pytest.approx(wells[:, :3], rel=1e-6, abs=1e-9)
        assert np.abs(connections[:, :, :2]).max() > 0.0
