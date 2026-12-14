"""
Friction factors and the wellbore correlations that use them must change smoothly with flow.
Beggs and Brill and Hagedorn and Brown are left out of the correlation checks, because they
switch flow pattern at certain rates and their pressure drop jumps there by design.
"""

import numpy as np
import pytest

from bores.constants import c
from bores.precision import with_precision
from bores.wells.hydraulics.base import (
    compute_friction_factor,
    compute_swamee_jain_friction_factor,
)
from bores.wells.hydraulics.beggs_and_brill import compute_two_phase_friction_factor
from bores.wells.hydraulics.gray import gray_wellbore

from .test_vfp_matches_correlation import Sampled

LAMINAR_LIMIT = float(c.WELLBORE_LAMINAR_REYNOLDS_LIMIT)
TURBULENT_LIMIT = float(c.WELLBORE_TURBULENT_REYNOLDS_LIMIT)


def friction(reynolds_number, relative_roughness, method=0):
    return compute_friction_factor(
        reynolds_number=reynolds_number,
        relative_roughness=relative_roughness,
        method=method,
        laminar_reynolds_limit=LAMINAR_LIMIT,
        turbulent_reynolds_limit=TURBULENT_LIMIT,
        friction_max_iterations=int(c.COLEBROOK_MAX_ITERATIONS),
        friction_tolerance=float(c.COLEBROOK_TOLERANCE),
    )


@pytest.mark.parametrize("method", [0, 1])
@pytest.mark.parametrize("relative_roughness", [0.0, 1e-5, 1e-3, 5e-2])
def test_friction_factor_has_no_steps_in_reynolds_number(method, relative_roughness):
    reynolds_numbers = np.geomspace(200.0, 5e7, 6000)
    if method == 1:
        reynolds_numbers = reynolds_numbers[reynolds_numbers > LAMINAR_LIMIT]
    factors = np.array([friction(re, relative_roughness, method) for re in reynolds_numbers])
    assert (np.abs(np.diff(factors)) / factors[:-1]).max() < 0.01


@pytest.mark.parametrize("relative_roughness", [0.0, 1e-3, 5e-2])
def test_simplified_friction_factor_is_laminar_below_and_turbulent_above_its_limits(
    relative_roughness,
):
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
def test_turbulent_friction_factor_stays_within_two_percent_of_colebrook(relative_roughness):
    for reynolds_number in np.geomspace(5e3, 1e7, 60):
        assert friction(reynolds_number, relative_roughness, method=0) == pytest.approx(
            friction(reynolds_number, relative_roughness, method=1), rel=2e-2
        )


def beggs_and_brill_friction(reynolds_number, relative_roughness, method=0):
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


@pytest.mark.parametrize("method", [0, 1])
@pytest.mark.parametrize("relative_roughness", [0.0, 1e-3])
def test_beggs_and_brill_uses_the_shared_friction_factor(method, relative_roughness):
    for reynolds_number in np.geomspace(3e3, 5e7, 40):
        assert beggs_and_brill_friction(
            reynolds_number, relative_roughness, method
        ) == pytest.approx(friction(reynolds_number, relative_roughness, method))


@pytest.mark.parametrize("relative_roughness", [0.0, 1e-3, 5e-2])
def test_beggs_and_brill_friction_factor_has_no_steps_in_reynolds_number(relative_roughness):
    reynolds_numbers = np.geomspace(200.0, 5e7, 6000)
    factors = np.array([
        beggs_and_brill_friction(re, relative_roughness) for re in reynolds_numbers
    ])
    assert (np.abs(np.diff(factors)) / factors[:-1]).max() < 0.01


@pytest.fixture(autouse=True)
def double_precision():
    with with_precision(np.float64):
        yield


def pressure_curve(sampled, *, water_fraction, gas_fraction, thp):
    flows = np.linspace(300.0, 6000.0, 150)
    return np.array([sampled.correlation_bhp(q, thp, water_fraction, gas_fraction) for q in flows])


@pytest.mark.parametrize("name", ["homogeneous", "gray", "woldesemayat_ghajar"])
@pytest.mark.parametrize(
    ("water_fraction", "gas_fraction", "thp"), [(0.3, 400.0, 1000.0), (0.0, 800.0, 600.0)]
)
def test_correlation_pressure_changes_smoothly_with_flow_rate(
    name, water_fraction, gas_fraction, thp
):
    sampled = Sampled(name, "producer")
    curve = pressure_curve(
        sampled, water_fraction=water_fraction, gas_fraction=gas_fraction, thp=thp
    )
    assert np.abs(np.diff(curve, n=2)).max() < 5.0


def test_gray_limits_its_wet_film_roughness_so_slow_flow_stays_bounded(monkeypatch):
    from tests.wells import test_vfp_matches_correlation as module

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
