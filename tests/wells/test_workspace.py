"""Tests for `bores.wells.workspace`."""

import numpy as np
import pytest


class TestPerWellVectors:
    """Per-well vectors and cumulative volumes."""

    def test_cumulative_well_volumes_are_double_precision(self) -> None:
        from bores.wells.workspace import build_wells_workspace

        workspace = build_wells_workspace(n_wells=1, n_connections=1)
        assert workspace.cumulative_gas_volumes.dtype == np.float64


class TestWellsSnapshot:
    """A snapshot puts the wells back as they were, in place, so a rejected step can be retried."""

    @staticmethod
    def build() -> tuple:
        from tests.wells.resolution.groups.test_allocation import build_group_system

        workspace, _, _, _, system = build_group_system(
            wells_per_group=2, groups=1, return_system=True
        )
        return workspace, system[0]

    def test_restoring_after_everything_changed_gives_back_every_value(self) -> None:
        from bores.wells.workspace import (
            SNAPSHOT_WORKSPACE_FIELDS,
            make_wells_snapshot,
            restore_wells_workspace,
            snapshot_wells_workspace,
        )

        workspace, compiled = self.build()
        snapshot = make_wells_snapshot(workspace, compiled_system=compiled)
        snapshot_wells_workspace(workspace, compiled_system=compiled, out=snapshot)
        before = {name: getattr(workspace, name).copy() for name in SNAPSHOT_WORKSPACE_FIELDS}
        targets = compiled.group_controls.target_rates.copy()

        for name in SNAPSHOT_WORKSPACE_FIELDS:
            getattr(workspace, name)[...] = 7
        compiled.group_controls.target_rates[:] = 0.5 * targets
        restore_wells_workspace(workspace, compiled_system=compiled, snapshot=snapshot)

        for name in SNAPSHOT_WORKSPACE_FIELDS:
            np.testing.assert_array_equal(getattr(workspace, name), before[name], err_msg=name)
        np.testing.assert_array_equal(compiled.group_controls.target_rates, targets)

    def test_the_arrays_keep_their_identity(self) -> None:
        from bores.wells.workspace import (
            SNAPSHOT_WORKSPACE_FIELDS,
            make_wells_snapshot,
            restore_wells_workspace,
            snapshot_wells_workspace,
        )

        workspace, compiled = self.build()
        snapshot = make_wells_snapshot(workspace, compiled_system=compiled)
        identities = {name: id(getattr(workspace, name)) for name in SNAPSHOT_WORKSPACE_FIELDS} | {
            "targets": id(compiled.group_controls.target_rates),
            "snapshot": id(snapshot.bhps),
        }

        returned = snapshot_wells_workspace(workspace, compiled_system=compiled, out=snapshot)
        restore_wells_workspace(workspace, compiled_system=compiled, snapshot=snapshot)

        assert returned is snapshot
        assert id(snapshot.bhps) == identities.pop("snapshot")
        assert id(compiled.group_controls.target_rates) == identities.pop("targets")
        for name, identity in identities.items():
            assert id(getattr(workspace, name)) == identity, name


class TestCrossflowContinuity:
    """A producer with crossflow keeps its rate continuous as a connection's drawdown changes sign."""

    CONNECTION_PRESSURE = 2000.0

    def rates(
        self, *, drawdowns: tuple[float, float], water_gas_ratio: float = 0.0
    ) -> tuple[np.ndarray, tuple]:
        from bores.wells.workspace import accumulate_rates

        n = 2
        out_oil, out_water, out_gas = (np.zeros(n) for _ in range(3))
        totals = accumulate_rates(
            connection_pressures=np.full(n, self.CONNECTION_PRESSURE),
            well_indices=np.full(n, 10.0),
            reservoir_pressures=self.CONNECTION_PRESSURE + np.array(drawdowns),
            oil_mobilities=np.full(n, 0.2),
            water_mobilities=np.full(n, 0.1),
            gas_mobilities=np.full(n, 0.5),
            oil_formation_volume_factors=np.full(n, 1.2),
            water_formation_volume_factors=np.full(n, 1.0),
            gas_formation_volume_factors=np.full(n, 0.01),
            dissolved_gas_ratios=np.full(n, 300.0),
            dissolved_gas_water_ratios=np.full(n, water_gas_ratio),
            vaporized_oil_ratios=np.full(n, 1e-5),
            stb_to_volume_factor=5.615,
            relevant_oil=True,
            relevant_water=True,
            relevant_gas=True,
            is_injector=False,
            radial_flow_constant=0.0063,
            allows_crossflow=True,
            out_connection_oil_rates=out_oil,
            out_connection_water_rates=out_water,
            out_connection_gas_rates=out_gas,
        )
        return out_oil, totals

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_the_rate_changes_in_proportion_to_the_drawdown_across_zero(self, sign: float) -> None:
        # Connection 1 still produces, so a reversed connection 0 has fluid to take
        _, at_zero = self.rates(drawdowns=(0.0, 100.0))
        slopes = []
        for drawdown in (1e-8, 1e-4):
            _, shifted = self.rates(drawdowns=(sign * drawdown, 100.0))
            slopes.append((shifted[0] - at_zero[0]) / drawdown)
        # A jump would make the smaller step's slope 1e4 times the larger step's
        assert slopes[0] == pytest.approx(slopes[1], rel=1e-3)

    def test_with_nothing_flowing_forward_a_reversed_connection_gets_no_flow(self) -> None:
        """Documented: this is a jump, and the test is here so that a change of it is noticed."""
        reversed_only, _ = self.rates(drawdowns=(-100.0, -100.0))
        one_forward_barely, _ = self.rates(drawdowns=(-100.0, 1e-8))
        assert reversed_only[0] == 0.0
        assert one_forward_barely[0] != 0.0


class TestGasDissolvedInWater:
    """A producer brings up the gas its water holds in solution."""

    def totals(self, rates_case: TestCrossflowContinuity, *, ratio: float) -> tuple:
        return rates_case.rates(drawdowns=(100.0, 100.0), water_gas_ratio=ratio)[1]

    def test_the_surface_gas_grows_by_the_water_rate_times_the_ratio(self) -> None:
        case = TestCrossflowContinuity()
        without = self.totals(case, ratio=0.0)
        with_gas = self.totals(case, ratio=25.0)
        surface_water = without[4]  # surface water rate, the same either way
        assert with_gas[5] - without[5] == pytest.approx(25.0 * surface_water, rel=1e-9)

    def test_water_and_oil_surface_rates_do_not_change(self) -> None:
        case = TestCrossflowContinuity()
        without = self.totals(case, ratio=0.0)
        with_gas = self.totals(case, ratio=25.0)
        assert with_gas[3] == pytest.approx(without[3])
        assert with_gas[4] == pytest.approx(without[4])


class TestInjectorMobility:
    """An injector pushes its fluid with the total mobility, and produces the cell's own."""

    def rates(self, *, reservoir_pressures: tuple[float, float]) -> tuple[tuple, np.ndarray]:
        from bores.wells.workspace import accumulate_rates

        n = 2
        out_oil, out_water, out_gas = (np.zeros(n) for _ in range(3))
        totals = accumulate_rates(
            connection_pressures=np.full(n, 3000.0),
            well_indices=np.full(n, 10.0),
            reservoir_pressures=np.array(reservoir_pressures),
            # No free gas in either cell: a gas injector can only move by the other mobilities
            oil_mobilities=np.full(n, 0.2),
            water_mobilities=np.full(n, 0.1),
            gas_mobilities=np.zeros(n),
            oil_formation_volume_factors=np.full(n, 1.2),
            water_formation_volume_factors=np.full(n, 1.0),
            gas_formation_volume_factors=np.full(n, 0.01),
            dissolved_gas_ratios=np.zeros(n),
            dissolved_gas_water_ratios=np.zeros(n),
            vaporized_oil_ratios=np.zeros(n),
            stb_to_volume_factor=5.615,
            relevant_oil=False,
            relevant_water=False,
            relevant_gas=True,
            is_injector=True,
            radial_flow_constant=0.0063,
            allows_crossflow=True,
            out_connection_oil_rates=out_oil,
            out_connection_water_rates=out_water,
            out_connection_gas_rates=out_gas,
        )
        return totals, np.array([out_oil, out_water, out_gas])

    def test_the_injected_gas_moves_with_the_total_mobility_of_a_cell_without_free_gas(
        self,
    ) -> None:
        totals, connection_rates = self.rates(reservoir_pressures=(2000.0, 2000.0))
        expected = 0.0063 * 10.0 * (0.2 + 0.1 + 0.0) * 1000.0
        np.testing.assert_allclose(connection_rates[2], [expected, expected], rtol=1e-14)
        assert totals[2] == pytest.approx(2 * expected)

    def test_a_reversed_connection_produces_the_cells_own_fluid_and_no_gas_where_there_is_none(
        self,
    ) -> None:
        # The second cell sits above the connection pressure, so it flows into the wellbore
        totals, connection_rates = self.rates(reservoir_pressures=(2000.0, 4000.0))
        assert connection_rates[2, 1] == 0.0
        assert connection_rates[0, 1] < 0.0
        assert connection_rates[1, 1] < 0.0
        assert totals[0] < 0.0
