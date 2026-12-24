"""Tests for `bores.wells.resolution.engine`."""

import logging

import numpy as np
import pytest

from bores.types import FloatArray, Number, OneDimension, PhaseValues
from bores.wells.compile import FluidPhaseTag, InjectorControlModeTag, ProducerControlModeTag
from bores.wells.resolution.engine import get_rate_target_value, warn_if_rate_target_missed
from bores.wells.resolution.spec import ConnectionPressureMode
from tests.wells.factories import Well, make_crossflow_fluids, resolve_well_workspace

LOGGER = "bores.wells.resolution.engine"


class TestRateTargetValue:
    """The quantity a rate control matches, from the rates a well resolved to."""

    RATES = PhaseValues(oil=10.0, water=20.0, gas=30.0)
    SURFACE_RATES = PhaseValues(oil=1.0, water=2.0, gas=3.0)

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            (ProducerControlModeTag.OIL_RATE, 1.0),
            (ProducerControlModeTag.WATER_RATE, 2.0),
            (ProducerControlModeTag.GAS_RATE, 3.0),
            (ProducerControlModeTag.LIQUID_RATE, 3.0),
            (ProducerControlModeTag.RESERVOIR_VOLUME_RATE, 60.0),
        ],
    )
    def test_a_producer_counts_the_phases_its_mode_names(
        self, mode: ProducerControlModeTag, expected: Number
    ) -> None:
        value = get_rate_target_value(
            control_mode=mode,
            is_injector=False,
            injected_phase=int(FluidPhaseTag.WATER),
            rates=self.RATES,
            surface_rates=self.SURFACE_RATES,
            surface_rate_weights=np.ones(3),
        )
        assert value == expected

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            (InjectorControlModeTag.RATE, 2.0),
            (InjectorControlModeTag.RESERVOIR_VOLUME_RATE, 20.0),
        ],
    )
    def test_an_injector_counts_the_phase_it_injects(
        self, mode: InjectorControlModeTag, expected: Number
    ) -> None:
        value = get_rate_target_value(
            control_mode=mode,
            is_injector=True,
            injected_phase=int(FluidPhaseTag.WATER),
            rates=self.RATES,
            surface_rates=self.SURFACE_RATES,
            surface_rate_weights=np.ones(3),
        )
        assert value == expected

    @pytest.mark.parametrize("is_injector", [False, True])
    def test_a_control_that_is_not_a_rate_has_no_value(self, is_injector: bool) -> None:
        mode = InjectorControlModeTag.BHP if is_injector else ProducerControlModeTag.BHP
        value = get_rate_target_value(
            control_mode=mode,
            is_injector=is_injector,
            injected_phase=int(FluidPhaseTag.WATER),
            rates=self.RATES,
            surface_rates=self.SURFACE_RATES,
            surface_rate_weights=np.ones(3),
        )
        assert value is None


class TestRateTargetWarning:
    """A well that misses its rate target says so."""

    def test_a_target_that_was_missed_is_logged_with_the_well_and_how_far_off(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            warn_if_rate_target_missed(well_name="B-1H", target_rate=178.9, achieved_rate=1894.8)
        assert "B-1H" in caplog.text
        assert "rate target" in caplog.text

    @pytest.mark.parametrize("achieved", [1000.0, 1000.5, float("nan")])
    def test_a_target_that_was_reached_or_cannot_be_judged_is_not_logged(
        self, achieved: Number, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            warn_if_rate_target_missed(well_name="P1", target_rate=1000.0, achieved_rate=achieved)
        assert caplog.text == ""


class TestResolvedWellWarnings:
    """A rate-controlled well warns when its target is out of reach, and not otherwise."""

    def resolve(self, *, target_rate: Number, compiled: bool) -> None:
        well = Well(kind="producer", mode=ConnectionPressureMode.UNIFORM_BHP, bhp=1000.0)
        well.system.controls.control_modes[0] = ProducerControlModeTag.OIL_RATE
        well.system.controls.target_rates[0] = target_rate
        resolve_well_workspace(well, compiled=compiled)

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    def test_a_target_beyond_what_the_reservoir_delivers_is_logged(
        self, compiled: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            self.resolve(target_rate=1e12, compiled=compiled)
        assert "did not reach its rate target" in caplog.text

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    def test_a_target_within_reach_is_not_logged(
        self, compiled: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            self.resolve(target_rate=1000.0, compiled=compiled)
        assert caplog.text == ""


class TestZeroRateTargetProducer:
    """A producer asked for no rate returns every component it takes in, so it nets zero at the surface."""

    @staticmethod
    def get_net_surface_flow(
        *, mode: ProducerControlModeTag, compiled: bool
    ) -> tuple[FloatArray[OneDimension], Number]:
        """The net surface oil, water and gas of the well, and the volume its connections swap."""
        well = Well(kind="producer", mode=ConnectionPressureMode.UNIFORM_BHP, bhp=1000.0)
        well.system.controls.control_modes[0] = mode
        well.system.controls.target_rates[0] = 0.0
        workspace = resolve_well_workspace(well, compiled=compiled, fluids=make_crossflow_fluids())
        net = np.array([
            workspace.surface_oil_rates[0],
            workspace.surface_water_rates[0],
            workspace.surface_gas_rates[0],
        ])
        swapped = float(
            np.abs(
                workspace.connection_oil_rates
                + workspace.connection_water_rates
                + workspace.connection_gas_rates
            ).sum()
        )
        return net, swapped

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    @pytest.mark.parametrize(
        "mode",
        [
            ProducerControlModeTag.OIL_RATE,
            ProducerControlModeTag.WATER_RATE,
            ProducerControlModeTag.GAS_RATE,
            ProducerControlModeTag.LIQUID_RATE,
            ProducerControlModeTag.RESERVOIR_VOLUME_RATE,
        ],
    )
    def test_no_component_enters_or_leaves_the_well(
        self, mode: ProducerControlModeTag, compiled: bool
    ) -> None:
        net, swapped = self.get_net_surface_flow(mode=mode, compiled=compiled)
        # What the crossflowing connections swap is tens of thousands of rb/d
        assert swapped > 1e3
        np.testing.assert_allclose(net, 0.0, atol=1e-4 * swapped)
