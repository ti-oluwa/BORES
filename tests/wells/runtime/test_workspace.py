"""Tests for `bores.wells.runtime.workspace`."""

import numpy as np
import pytest


class TestPerWellVectors:
    """Per-well vectors and cumulative volumes."""

    def test_cumulative_well_volumes_are_double_precision(self) -> None:
        from bores.wells.runtime.workspace import build_wells_workspace

        workspace = build_wells_workspace(n_wells=1, n_connections=1)
        assert workspace.cumulative_gas_volumes.dtype == np.float64


class TestCrossflowContinuity:
    """A producer with crossflow keeps its rate continuous as a connection's drawdown changes sign."""

    CONNECTION_PRESSURE = 2000.0

    def rates(
        self, *, drawdowns: tuple[float, float], water_gas_ratio: float = 0.0
    ) -> tuple[np.ndarray, tuple]:
        from bores.wells.runtime.workspace import accumulate_rates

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
            vaporized_water_ratios=np.zeros(n),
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
        from bores.wells.runtime.workspace import get_mixture_fractions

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
            vaporized_water_ratio=0.0,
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

    @pytest.mark.parametrize("dissolved_gas_ratio", [0.0, 500.0, 1200.0])
    @pytest.mark.parametrize("vaporized_oil_ratio", [0.0, 1e-4, 4e-4])
    @pytest.mark.parametrize("dissolved_gas_water_ratio", [0.0, 30.0, 200.0])
    @pytest.mark.parametrize("vaporized_water_ratio", [0.0, 2e-5, 1e-3])
    def test_a_stream_made_of_known_phases_splits_back_into_them_and_puts_back_together(
        self,
        dissolved_gas_ratio: float,
        vaporized_oil_ratio: float,
        dissolved_gas_water_ratio: float,
        vaporized_water_ratio: float,
    ) -> None:
        # A cell's oil, water and free gas as they sit at the surface, and the stream they make
        in_oil, in_water, free_gas = 1000.0, 200.0, 2_000_000.0
        stream = dict(
            oil=in_oil + vaporized_oil_ratio * free_gas,
            water=in_water + vaporized_water_ratio * free_gas,
            gas=free_gas + dissolved_gas_ratio * in_oil + dissolved_gas_water_ratio * in_water,
        )
        factors = dict(oil=1.2, water=1.0, gas=0.005)
        oil, water, gas, volume, composed = self.split(
            **stream,
            oil_formation_volume_factor=factors["oil"],
            water_formation_volume_factor=factors["water"],
            gas_formation_volume_factor=factors["gas"],
            dissolved_gas_ratio=dissolved_gas_ratio,
            vaporized_oil_ratio=vaporized_oil_ratio,
            dissolved_gas_water_ratio=dissolved_gas_water_ratio,
            vaporized_water_ratio=vaporized_water_ratio,
        )
        assert composed
        recovered = (
            oil * volume / (factors["oil"] * 5.615),
            water * volume / (factors["water"] * 5.615),
            gas * volume / factors["gas"],
        )
        np.testing.assert_allclose(recovered, [in_oil, in_water, free_gas], rtol=1e-9)
        put_back = (
            recovered[0] + vaporized_oil_ratio * recovered[2],
            recovered[1] + vaporized_water_ratio * recovered[2],
            recovered[2]
            + dissolved_gas_ratio * recovered[0]
            + dissolved_gas_water_ratio * recovered[1],
        )
        np.testing.assert_allclose(
            put_back, [stream["oil"], stream["water"], stream["gas"]], rtol=1e-12
        )

    def test_the_water_a_gas_carries_leaves_less_water_in_the_water_phase(self) -> None:
        _, water, _, volume, _ = self.split(
            oil=0.0,
            water=200.0,
            gas=1_000_000.0,
            dissolved_gas_ratio=0.0,
            vaporized_oil_ratio=0.0,
            vaporized_water_ratio=1e-4,
        )
        # 1e6 scf of gas carries 100 stb of the 200 stb of water
        assert water * volume == pytest.approx(100.0 * 1.0 * 5.615, rel=1e-12)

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
        vaporized_water_ratios: tuple[float, ...] | None = None,
        allows_crossflow: bool = True,
    ) -> tuple[tuple, np.ndarray]:
        from bores.wells.runtime.workspace import accumulate_rates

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
            vaporized_water_ratios=(
                np.zeros(n) if vaporized_water_ratios is None else np.array(vaporized_water_ratios)
            ),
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


class TestWaterVaporizedInGas:
    """A producer brings up the water its gas carries as vapor."""

    @staticmethod
    def totals(
        *,
        water_mobility: float,
        vaporized_water_ratio: float,
        is_injector: bool = False,
        relevant_water: bool = True,
    ) -> tuple:
        from bores.wells.runtime.workspace import accumulate_rates

        n = 2
        out_oil, out_water, out_gas = (np.zeros(n) for _ in range(3))
        return accumulate_rates(
            connection_pressures=np.full(n, 2000.0),
            well_indices=np.full(n, 10.0),
            reservoir_pressures=np.full(n, 2100.0),
            oil_mobilities=np.zeros(n),
            water_mobilities=np.full(n, water_mobility),
            gas_mobilities=np.full(n, 0.5),
            oil_formation_volume_factors=np.full(n, 1.2),
            water_formation_volume_factors=np.full(n, 1.0),
            gas_formation_volume_factors=np.full(n, 0.01),
            dissolved_gas_ratios=np.zeros(n),
            dissolved_gas_water_ratios=np.zeros(n),
            vaporized_oil_ratios=np.zeros(n),
            vaporized_water_ratios=np.full(n, vaporized_water_ratio),
            stb_to_volume_factor=5.615,
            relevant_oil=False,
            relevant_water=relevant_water,
            relevant_gas=True,
            is_injector=is_injector,
            radial_flow_constant=0.0063,
            allows_crossflow=True,
            out_connection_oil_rates=out_oil,
            out_connection_water_rates=out_water,
            out_connection_gas_rates=out_gas,
        )

    @pytest.mark.parametrize("vaporized_water_ratio", [1e-6, 2e-5, 1e-3])
    def test_a_gas_producer_reports_water_equal_to_the_ratio_times_its_gas(
        self, vaporized_water_ratio: float
    ) -> None:
        totals = self.totals(water_mobility=0.0, vaporized_water_ratio=vaporized_water_ratio)
        surface_water, surface_gas = totals[4], totals[5]
        assert surface_gas > 0.0
        assert surface_water == pytest.approx(vaporized_water_ratio * surface_gas, rel=1e-12)

    def test_the_vapor_adds_to_the_water_that_flows_as_liquid(self) -> None:
        without = self.totals(water_mobility=0.1, vaporized_water_ratio=0.0)
        with_vapor = self.totals(water_mobility=0.1, vaporized_water_ratio=2e-5)
        assert with_vapor[4] - without[4] == pytest.approx(2e-5 * without[5], rel=1e-12)
        # The reservoir rates are those of the phases that flow, and do not change
        assert with_vapor[1] == without[1]
        assert with_vapor[2] == without[2]

    def test_an_injector_puts_in_pure_gas(self) -> None:
        totals = self.totals(
            water_mobility=0.0, vaporized_water_ratio=2e-5, is_injector=True, relevant_water=False
        )
        assert totals[4] == 0.0

    def test_a_reversed_connection_returns_the_vapor_with_the_gas(self) -> None:
        crossflow = TestCrossflowReturnsTheStream()
        options = dict(
            oil_volume_factors=(1.2, 1.2, 1.2),
            dissolved_gas_ratios=(300.0, 300.0, 300.0),
            vaporized_oil_ratios=(1e-5, 1e-5, 1e-5),
            vaporized_water_ratios=(2e-5, 3e-5, 4e-5),
        )
        net, _ = crossflow.accumulate(drawdowns=(-100.0, 100.0, 80.0), **options)
        forward, _ = crossflow.accumulate(
            drawdowns=(0.0, 100.0, 80.0), allows_crossflow=False, **options
        )
        # Oil, water and gas all fall by the same fraction of what the forward connections make
        kept = np.array(net[3:6]) / np.array(forward[3:6])
        np.testing.assert_allclose(kept, kept[0], rtol=1e-10)
        assert 0.0 < kept[0] < 1.0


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
    """An injector pushes its fluid with the total mobility, and takes back with the cell's own."""

    def rates(
        self, *, reservoir_pressures: tuple[float, float], gas_mobility: float = 0.0
    ) -> tuple[tuple, np.ndarray]:
        from bores.wells.runtime.workspace import accumulate_rates

        n = 2
        out_oil, out_water, out_gas = (np.zeros(n) for _ in range(3))
        totals = accumulate_rates(
            connection_pressures=np.full(n, 3000.0),
            well_indices=np.full(n, 10.0),
            reservoir_pressures=np.array(reservoir_pressures),
            # Without free gas in a cell a gas injector can only move by the other mobilities
            oil_mobilities=np.full(n, 0.2),
            water_mobilities=np.full(n, 0.1),
            gas_mobilities=np.full(n, gas_mobility),
            oil_formation_volume_factors=np.full(n, 1.2),
            water_formation_volume_factors=np.full(n, 1.0),
            gas_formation_volume_factors=np.full(n, 0.01),
            dissolved_gas_ratios=np.zeros(n),
            dissolved_gas_water_ratios=np.zeros(n),
            vaporized_oil_ratios=np.zeros(n),
            vaporized_water_ratios=np.zeros(n),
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

    @pytest.mark.parametrize("gas_mobility", [0.0, 0.3])
    def test_a_reversed_connection_takes_back_the_gas_the_cell_has_and_no_more(
        self, gas_mobility: float
    ) -> None:
        # The second cell sits above the connection pressure, so it flows into the wellbore
        _, connection_rates = self.rates(
            reservoir_pressures=(2000.0, 4000.0), gas_mobility=gas_mobility
        )
        assert connection_rates[2, 1] == pytest.approx(0.0063 * 10.0 * gas_mobility * -1000.0)
        assert connection_rates[0, 1] == 0.0
        assert connection_rates[1, 1] == 0.0
