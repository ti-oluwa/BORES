"""Tests for `bores.wells.hydraulics.beggs_and_brill`."""

from collections.abc import Iterator

import numpy as np
import pytest

from bores.constants import c
from bores.errors import WellConvergenceError
from bores.precision import with_precision
from bores.types import FloatArray, Number, OneDimension, TwoDimensions
from bores.wells.hydraulics.base import (
    compute_friction_factor,
    compute_swamee_jain_friction_factor,
)
from bores.wells.hydraulics.beggs_and_brill import (
    beggs_and_brill_wellbore,
    compute_two_phase_friction_factor,
)
from bores.wells.hydraulics.gray import gray_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore
from bores.wells.runtime.compile import ProducerControlModeTag
from tests.wells import factories as wells
from tests.wells.factories import DeepWell
from tests.wells.hydraulics import sampling as module
from tests.wells.hydraulics.sampling import Sampled

FACTORIES = {
    "beggs_and_brill": beggs_and_brill_wellbore,
    "hagedorn_brown": hagedorn_brown_wellbore,
}


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with with_precision(np.float64):
        yield


def pressure_curve(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    band: Number,
    flows: FloatArray[OneDimension],
    *,
    water_fraction: Number,
    gas_fraction: Number,
    thp: Number,
) -> FloatArray[OneDimension]:
    monkeypatch.setitem(
        module.WELLBORES,
        name,
        lambda **kwargs: FACTORIES[name](flow_pattern_transition_band=band, **kwargs),
    )
    sampled = Sampled(name, "producer")
    return np.array([sampled.correlation_bhp(q, thp, water_fraction, gas_fraction) for q in flows])


def solved_bhps(band: Number, targets: FloatArray[OneDimension]) -> FloatArray[TwoDimensions]:
    well = DeepWell(
        tubing=beggs_and_brill_wellbore(
            tubing_inner_diameter=0.25, flow_pattern_transition_band=band
        ),
        surface_sample=wells.SURFACE,
    )
    # The switch between flow patterns has to fall inside the targets, which takes a well index of
    # about 114 mD*ft per connection.
    well.system.perforations.well_indices[:] *= 0.2 / 3.0
    well.system.controls.control_modes[0] = ProducerControlModeTag.THP
    pressures = np.array([4500.0, 4505.0, 4510.0])
    results = []
    for target in targets:
        well.system.controls.target_thps[0] = target
        try:
            well.resolve(pressures, wells.NORMAL[1], [0.35, 0.30, 0.40])
        except WellConvergenceError:
            pytest.fail(f"The THP-controlled solve did not converge at a target of {target}.")
        results.append((float(well.workspace.thps[0]), float(well.workspace.bhps[0])))
    return np.array(results)


LAMINAR_LIMIT = float(c.WELLBORE_LAMINAR_REYNOLDS_LIMIT)

TURBULENT_LIMIT = float(c.WELLBORE_TURBULENT_REYNOLDS_LIMIT)


def friction(reynolds_number: Number, relative_roughness: Number, method: int = 0) -> Number:
    return compute_friction_factor(
        reynolds_number=reynolds_number,
        relative_roughness=relative_roughness,
        method=method,
        laminar_reynolds_limit=LAMINAR_LIMIT,
        turbulent_reynolds_limit=TURBULENT_LIMIT,
        friction_max_iterations=int(c.COLEBROOK_MAX_ITERATIONS),
        friction_tolerance=float(c.COLEBROOK_TOLERANCE),
    )


def beggs_and_brill_friction(
    reynolds_number: Number, relative_roughness: Number, method: int = 0
) -> Number:
    """With a no-slip holdup of 0.25 and an in-situ holdup of 0.5 the holdup correction is one."""
    return compute_two_phase_friction_factor(
        no_slip_holdup=0.25,
        in_situ_holdup=0.5,
        no_slip_reynolds_number=reynolds_number,
        relative_roughness=relative_roughness,
        method=method,
        laminar_reynolds_limit=LAMINAR_LIMIT,
        turbulent_reynolds_limit=TURBULENT_LIMIT,
        friction_max_iterations=int(c.COLEBROOK_MAX_ITERATIONS),
        friction_tolerance=float(c.COLEBROOK_TOLERANCE),
    )


def pressure_curve_friction_continuity(
    sampled: Sampled, *, water_fraction: Number, gas_fraction: Number, thp: Number
) -> FloatArray[OneDimension]:
    flows = np.linspace(300.0, 6000.0, 150)
    return np.array([sampled.correlation_bhp(q, thp, water_fraction, gas_fraction) for q in flows])


class TestFlowPatternBlend:
    """Flow patterns blend smoothly."""

    @pytest.mark.parametrize("name", FACTORIES)
    def test_the_blend_is_off_unless_asked_for(self, name: str) -> None:
        options = FACTORIES[name](tubing_inner_diameter=0.25).options
        assert options.flow_pattern_transition_band == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("name", "band", "flows", "fluid"),
        [
            ("beggs_and_brill", 0.1, np.arange(1500.0, 4500.0, 5.0), (0.3, 400.0, 1000.0)),
            ("hagedorn_brown", 0.25, np.arange(150.0, 700.0, 0.5), (0.05, 1300.0, 700.0)),
        ],
    )
    def test_the_blend_spreads_a_jump_in_pressure_over_the_band(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        band: Number,
        flows: FloatArray[OneDimension],
        fluid: tuple[Number, Number, Number],
    ) -> None:
        water_fraction, gas_fraction, thp = fluid
        kwargs = {"water_fraction": water_fraction, "gas_fraction": gas_fraction, "thp": thp}
        abrupt = pressure_curve(monkeypatch, name, 0.0, flows, **kwargs)
        blended = pressure_curve(monkeypatch, name, band, flows, **kwargs)
        assert np.abs(np.diff(abrupt)).max() > 100.0
        assert np.abs(np.diff(blended)).max() < 0.25 * np.abs(np.diff(abrupt)).max()

    @pytest.mark.parametrize(
        ("name", "band", "flows", "fluid"),
        [
            (
                "beggs_and_brill",
                0.1,
                np.array([500.0, 1000.0, 3500.0, 5500.0]),
                (0.3, 400.0, 1000.0),
            ),
            ("hagedorn_brown", 0.25, np.array([1000.0, 2000.0, 4000.0]), (0.05, 1300.0, 700.0)),
        ],
    )
    def test_the_blend_changes_nothing_away_from_the_switch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        band: Number,
        flows: FloatArray[OneDimension],
        fluid: tuple[Number, Number, Number],
    ) -> None:
        water_fraction, gas_fraction, thp = fluid
        kwargs = {"water_fraction": water_fraction, "gas_fraction": gas_fraction, "thp": thp}
        np.testing.assert_allclose(
            pressure_curve(monkeypatch, name, band, flows, **kwargs),
            pressure_curve(monkeypatch, name, 0.0, flows, **kwargs),
            rtol=1e-9,
        )

    def test_a_thp_controlled_well_converges_and_its_bhp_is_smooth_across_the_blended_switch(
        self,
    ) -> None:
        targets = np.linspace(200.0, 2500.0, 461)
        abrupt = solved_bhps(0.0, targets)
        blended = solved_bhps(0.1, targets)
        assert np.abs(np.diff(abrupt[:, 1], n=2)).max() > 20.0
        assert np.abs(np.diff(blended[:, 1], n=2)).max() < 2.0
        np.testing.assert_allclose(blended[:, 0], targets, rtol=1e-4)


class TestFrictionContinuity:
    """Friction is continuous across regimes."""

    @pytest.mark.parametrize("method", [0, 1])
    @pytest.mark.parametrize("relative_roughness", [0.0, 1e-5, 1e-3, 5e-2])
    def test_friction_factor_has_no_steps_in_reynolds_number(
        self, method: int, relative_roughness: Number
    ) -> None:
        reynolds_numbers = np.geomspace(200.0, 5e7, 6000)
        if method == 1:
            reynolds_numbers = reynolds_numbers[reynolds_numbers > LAMINAR_LIMIT]
        factors = np.array([friction(re, relative_roughness, method) for re in reynolds_numbers])
        assert (np.abs(np.diff(factors)) / factors[:-1]).max() < 0.01

    @pytest.mark.parametrize("relative_roughness", [0.0, 1e-3, 5e-2])
    def test_simplified_friction_factor_is_laminar_below_and_turbulent_above_its_limits(
        self,
        relative_roughness: Number,
    ) -> None:
        for reynolds_number in (100.0, 1500.0, LAMINAR_LIMIT):
            assert friction(reynolds_number, relative_roughness) == pytest.approx(
                64.0 / reynolds_number
            )
        for reynolds_number in (TURBULENT_LIMIT, 1e5, 1e7):
            assert friction(reynolds_number, relative_roughness) == pytest.approx(
                compute_swamee_jain_friction_factor(
                    reynolds_number=reynolds_number, relative_roughness=relative_roughness
                )
            )

    @pytest.mark.parametrize("relative_roughness", [0.0, 1e-4, 1e-3])
    def test_turbulent_friction_factor_stays_within_two_percent_of_colebrook(
        self, relative_roughness: Number
    ) -> None:
        for reynolds_number in np.geomspace(5e3, 1e7, 60):
            assert friction(reynolds_number, relative_roughness, method=0) == pytest.approx(
                friction(reynolds_number, relative_roughness, method=1), rel=2e-2
            )

    @pytest.mark.parametrize("method", [0, 1])
    @pytest.mark.parametrize("relative_roughness", [0.0, 1e-3])
    def test_beggs_and_brill_uses_the_shared_friction_factor(
        self, method: int, relative_roughness: Number
    ) -> None:
        for reynolds_number in np.geomspace(3e3, 5e7, 40):
            assert beggs_and_brill_friction(
                reynolds_number, relative_roughness, method
            ) == pytest.approx(friction(reynolds_number, relative_roughness, method))

    @pytest.mark.parametrize("relative_roughness", [0.0, 1e-3, 5e-2])
    def test_beggs_and_brill_friction_factor_has_no_steps_in_reynolds_number(
        self, relative_roughness: Number
    ) -> None:
        reynolds_numbers = np.geomspace(200.0, 5e7, 6000)
        factors = np.array([
            beggs_and_brill_friction(re, relative_roughness) for re in reynolds_numbers
        ])
        assert (np.abs(np.diff(factors)) / factors[:-1]).max() < 0.01

    @pytest.mark.parametrize("name", ["homogeneous", "gray", "woldesemayat_ghajar"])
    @pytest.mark.parametrize(
        ("water_fraction", "gas_fraction", "thp"), [(0.3, 400.0, 1000.0), (0.0, 800.0, 600.0)]
    )
    def test_correlation_pressure_changes_smoothly_with_flow_rate(
        self, name: str, water_fraction: Number, gas_fraction: Number, thp: Number
    ) -> None:
        sampled = Sampled(name, "producer")
        curve = pressure_curve_friction_continuity(
            sampled, water_fraction=water_fraction, gas_fraction=gas_fraction, thp=thp
        )
        assert np.abs(np.diff(curve, n=2)).max() < 5.0

    def test_gray_limits_its_wet_film_roughness_so_slow_flow_stays_bounded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.wells.hydraulics import sampling as module

        results = {}
        for cap in (0.05, 1e6):
            monkeypatch.setitem(
                module.WELLBORES,
                "gray",
                lambda cap=cap, **kwargs: gray_wellbore(maximum_relative_roughness=cap, **kwargs),
            )
            sampled = Sampled("gray", "producer")
            results[cap] = sampled.correlation_bhp(100.0, 1000.0, 0.3, 400.0)

        assert np.isfinite(results[0.05])
        assert results[0.05] < results[1e6]
