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


class TestMixtureFractions:
    """A surface stream is split into the phases it makes at a cell's conditions."""

    @staticmethod
    def split(**overrides: float) -> tuple:
        from bores.wells.workspace import get_mixture_fractions

        values = dict(
            oil=1000.0,
            water=200.0,
            gas=600_000.0,
            oil_formation_volume_factor=1.2,
            water_formation_volume_factor=1.0,
            gas_formation_volume_factor=0.005,
            dissolved_gas_ratio=500.0,
            vaporized_oil_ratio=1e-4,
            dissolved_gas_water_ratio=0.0,
            stb_to_volume_factor=5.615,
        )
        values.update(overrides)
        return get_mixture_fractions(**values)

    def test_a_stream_without_dissolved_gas_or_vapor_splits_by_its_formation_volumes(self) -> None:
        oil, water, gas, volume, composed = self.split(
            dissolved_gas_ratio=0.0, vaporized_oil_ratio=0.0
        )
        expected = np.array([1000.0 * 1.2 * 5.615, 200.0 * 5.615, 600_000.0 * 0.005])
        assert composed
        assert volume == pytest.approx(expected.sum(), rel=1e-14)
        np.testing.assert_allclose([oil, water, gas], expected / expected.sum(), rtol=1e-13)

    def test_the_fractions_add_to_one(self) -> None:
        oil, water, gas, _, composed = self.split()
        assert composed
        assert oil + water + gas == pytest.approx(1.0, rel=1e-14)

    def test_the_gas_a_cell_holds_in_its_oil_leaves_less_free_gas(self) -> None:
        # 1000 stb of oil holds 500 Mscf in solution at this cell, so 100 Mscf is free
        _, _, gas, volume, _ = self.split(vaporized_oil_ratio=0.0)
        assert gas * volume == pytest.approx((600_000.0 - 500.0 * 1000.0) * 0.005, rel=1e-12)

    def test_a_stream_with_less_gas_than_the_oil_holds_has_a_negative_gas_fraction(self) -> None:
        _, _, gas, _, composed = self.split(gas=100_000.0, vaporized_oil_ratio=0.0)
        assert composed
        assert gas < 0.0

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(dissolved_gas_ratio=1e4, vaporized_oil_ratio=1e-4),
            dict(oil=0.0, water=0.0, gas=0.0),
            dict(oil=float("nan")),
            dict(oil=-1000.0, water=0.0, gas=0.0),
        ],
        ids=["no_denominator", "nothing", "not_finite", "negative_volume"],
    )
    def test_a_stream_that_makes_no_volume_there_is_not_composed(
        self, overrides: dict[str, float]
    ) -> None:
        oil, water, gas, volume, composed = self.split(**overrides)
        assert not composed
        assert (oil, water, gas, volume) == (0.0, 0.0, 0.0, 0.0)


class TestCrossflowReturnsTheStream:
    """A producer's reversed connection takes back what the others produce, component for component."""

    CONNECTION_PRESSURE = 2000.0

    def accumulate(
        self,
        *,
        drawdowns: tuple[float, ...],
        oil_volume_factors: tuple[float, ...],
        dissolved_gas_ratios: tuple[float, ...],
        vaporized_oil_ratios: tuple[float, ...],
        allows_crossflow: bool = True,
    ) -> tuple[tuple, np.ndarray]:
        from bores.wells.workspace import accumulate_rates

        n = len(drawdowns)
        out_oil, out_water, out_gas = (np.zeros(n) for _ in range(3))
        totals = accumulate_rates(
            connection_pressures=np.full(n, self.CONNECTION_PRESSURE),
            well_indices=np.full(n, 10.0),
            reservoir_pressures=self.CONNECTION_PRESSURE + np.array(drawdowns),
            oil_mobilities=np.full(n, 0.2),
            water_mobilities=np.full(n, 0.1),
            gas_mobilities=np.full(n, 0.5),
            oil_formation_volume_factors=np.array(oil_volume_factors),
            water_formation_volume_factors=np.full(n, 1.0),
            gas_formation_volume_factors=np.full(n, 0.01),
            dissolved_gas_ratios=np.array(dissolved_gas_ratios),
            dissolved_gas_water_ratios=np.full(n, 12.0),
            vaporized_oil_ratios=np.array(vaporized_oil_ratios),
            stb_to_volume_factor=5.615,
            relevant_oil=True,
            relevant_water=True,
            relevant_gas=True,
            is_injector=False,
            radial_flow_constant=0.0063,
            allows_crossflow=allows_crossflow,
            out_connection_oil_rates=out_oil,
            out_connection_water_rates=out_water,
            out_connection_gas_rates=out_gas,
        )
        return totals, np.array([out_oil, out_water, out_gas])

    @pytest.mark.parametrize(
        ("oil_volume_factors", "dissolved_gas_ratios", "vaporized_oil_ratios"),
        [
            ((1.2, 1.2, 1.2), (300.0, 300.0, 300.0), (1e-5, 1e-5, 1e-5)),
            ((1.1, 1.3, 1.5), (200.0, 400.0, 150.0), (1e-5, 3e-5, 2e-5)),
        ],
        ids=["same_cells", "different_cells"],
    )
    def test_every_component_returns_in_the_proportion_it_came(
        self,
        oil_volume_factors: tuple[float, ...],
        dissolved_gas_ratios: tuple[float, ...],
        vaporized_oil_ratios: tuple[float, ...],
    ) -> None:
        options = dict(
            oil_volume_factors=oil_volume_factors,
            dissolved_gas_ratios=dissolved_gas_ratios,
            vaporized_oil_ratios=vaporized_oil_ratios,
        )
        # With nothing taken back, the stream is what the forward connections make
        _, forward = self.accumulate(
            drawdowns=(-100.0, 100.0, 80.0), allows_crossflow=False, **options
        )
        stream, _ = self.accumulate(
            drawdowns=(100.0, 100.0, 80.0), allows_crossflow=False, **options
        )
        # Connection 0 reversed takes part of it back
        net, rates = self.accumulate(drawdowns=(-100.0, 100.0, 80.0), **options)
        assert rates[:, 0].min() < 0.0
        assert forward[:, 0].sum() == 0.0
        kept = np.array(net[3:6]) / np.array(
            self.accumulate(drawdowns=(0.0, 100.0, 80.0), allows_crossflow=False, **options)[0][
                3:6
            ]
        )
        # Oil, water and gas all fall by the same fraction of what the forward connections make
        np.testing.assert_allclose(kept, kept[0], rtol=1e-10)
        assert 0.0 < kept[0] < 1.0
        assert stream[3] > 0.0

    def test_a_connection_that_takes_back_the_whole_stream_leaves_nothing_at_the_surface(
        self,
    ) -> None:
        # One connection flows forward and an identical one backward with the same size of
        # drawdown: it takes back all the stream's volume at its own, equal, conditions
        net, rates = self.accumulate(
            drawdowns=(-100.0, 100.0),
            oil_volume_factors=(1.2, 1.2),
            dissolved_gas_ratios=(300.0, 300.0),
            vaporized_oil_ratios=(1e-5, 1e-5),
        )
        np.testing.assert_allclose(net[3:6], 0.0, atol=1e-8 * 1e3)
        np.testing.assert_allclose(rates[:, 0], -rates[:, 1], rtol=1e-12)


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

    def test_a_reversed_connection_takes_back_only_the_injected_gas_with_the_total_mobility(
        self,
    ) -> None:
        # The second cell sits above the connection pressure, so it flows into the wellbore
        _, connection_rates = self.rates(reservoir_pressures=(2000.0, 4000.0))
        assert connection_rates[2, 1] == pytest.approx(0.0063 * 10.0 * (0.2 + 0.1) * -1000.0)
        assert connection_rates[0, 1] == 0.0
        assert connection_rates[1, 1] == 0.0
