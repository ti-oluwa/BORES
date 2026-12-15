"""
The optional blend across a correlation's flow-pattern switch removes the jump in pressure drop
there, changes nothing away from the switch, and is off unless asked for.
"""

import numpy as np
import pytest

from bores.errors import WellConvergenceError
from bores.precision import with_precision
from bores.wells.compile import ProducerControlModeTag
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore
from bores.wells.resolution.spec import ConnectionPressureMode

from . import test_vfp_matches_correlation as module
from . import test_well_derivatives as wells
from .test_vfp_matches_correlation import Sampled

FACTORIES = {
    "beggs_and_brill": beggs_and_brill_wellbore,
    "hagedorn_brown": hagedorn_brown_wellbore,
}


@pytest.fixture(autouse=True)
def double_precision():
    with with_precision(np.float64):
        yield


def pressure_curve(monkeypatch, name, band, flows, *, water_fraction, gas_fraction, thp):
    monkeypatch.setitem(
        module.WELLBORES,
        name,
        lambda **kwargs: FACTORIES[name](flow_pattern_transition_band=band, **kwargs),
    )
    sampled = Sampled(name, "producer")
    return np.array([sampled.correlation_bhp(q, thp, water_fraction, gas_fraction) for q in flows])


@pytest.mark.parametrize("name", FACTORIES)
def test_the_blend_is_off_unless_asked_for(name):
    options = FACTORIES[name](tubing_inner_diameter=0.25).options
    assert options.flow_pattern_transition_band == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("name", "band", "flows", "fluid"),
    [
        ("beggs_and_brill", 0.1, np.arange(1500.0, 4500.0, 5.0), (0.3, 400.0, 1000.0)),
        ("hagedorn_brown", 0.25, np.arange(150.0, 700.0, 0.5), (0.05, 1300.0, 700.0)),
    ],
)
def test_the_blend_spreads_a_jump_in_pressure_over_the_band(monkeypatch, name, band, flows, fluid):
    water_fraction, gas_fraction, thp = fluid
    kwargs = {"water_fraction": water_fraction, "gas_fraction": gas_fraction, "thp": thp}
    abrupt = pressure_curve(monkeypatch, name, 0.0, flows, **kwargs)
    blended = pressure_curve(monkeypatch, name, band, flows, **kwargs)
    assert np.abs(np.diff(abrupt)).max() > 100.0
    assert np.abs(np.diff(blended)).max() < 0.25 * np.abs(np.diff(abrupt)).max()


@pytest.mark.parametrize(
    ("name", "band", "flows", "fluid"),
    [
        ("beggs_and_brill", 0.1, np.array([500.0, 1000.0, 3500.0, 5500.0]), (0.3, 400.0, 1000.0)),
        ("hagedorn_brown", 0.25, np.array([1000.0, 2000.0, 4000.0]), (0.05, 1300.0, 700.0)),
    ],
)
def test_the_blend_changes_nothing_away_from_the_switch(monkeypatch, name, band, flows, fluid):
    water_fraction, gas_fraction, thp = fluid
    kwargs = {"water_fraction": water_fraction, "gas_fraction": gas_fraction, "thp": thp}
    np.testing.assert_allclose(
        pressure_curve(monkeypatch, name, band, flows, **kwargs),
        pressure_curve(monkeypatch, name, 0.0, flows, **kwargs),
        rtol=1e-9,
    )


class DeepWell(wells.Well):
    """A three-connection producer whose perforations are about 7900 ft below the surface."""

    def __init__(self, *, tubing, surface_sample, n=3, bhp=3000.0):
        top = 7900.0
        grid = wells.make_cartesian_grid(
            nx=1, ny=1, nz=n, dx=50.0, dy=50.0, dz=50.0, origin=(0.0, 0.0, top)
        )
        well, control = wells.make_producer(
            "W",
            surface_location=(25.0, 25.0),
            perforation_depths=(top, top + 50.0 * n),
            reference_depth=top + 25.0 * n,
            target_bhp=bhp,
            allows_crossflow=True,
            limits=None,
        )
        self.dtype = wells.F64
        self.system = wells.compile_well_system(
            wells.make_wells(well),
            wells.make_well_controls(W=control),
            grid,
            permeabilities={o: np.full(n, 100.0) for o in wells.Orientation},
        )
        self.n = n
        self.tubing = tubing
        self.surface_sample = surface_sample
        self.spec = wells.WellControlSpec(
            connection_pressure_mode=ConnectionPressureMode.HYDRAULIC
        )
        self.workspace = wells.build_wells_workspace(
            n_wells=1,
            n_connections=n,
            well_offsets=self.system.perforations.well_offsets,
            dtype=wells.F64,
        )


def solved_bhps(band, targets):
    well = DeepWell(
        tubing=beggs_and_brill_wellbore(
            tubing_inner_diameter=0.25, flow_pattern_transition_band=band
        ),
        surface_sample=wells.SURFACE,
    )
    well.system.perforations.well_indices[:] *= 0.2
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


def test_a_thp_controlled_well_converges_and_its_bhp_is_smooth_across_the_blended_switch():
    targets = np.linspace(200.0, 2500.0, 461)
    abrupt = solved_bhps(0.0, targets)
    blended = solved_bhps(0.1, targets)
    assert np.abs(np.diff(abrupt[:, 1], n=2)).max() > 20.0
    assert np.abs(np.diff(blended[:, 1], n=2)).max() < 2.0
    np.testing.assert_allclose(blended[:, 0], targets, rtol=1e-4)
