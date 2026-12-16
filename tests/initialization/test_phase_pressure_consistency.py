"""The initial masses and the PVT cache of a simulation evaluate each phase at its own pressure."""

import warnings

import numpy as np
import pytest

from bores.initialization import initialize_reservoir_state

from .test_equilibrium import load, make_capillary_deck


@pytest.fixture(scope="module")
def capillary_case(tmp_path_factory):
    path = make_capillary_deck(tmp_path_factory.mktemp("deck") / "pc.DATA")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load(path)[1]


def implied_masses(case):
    """The masses the workspace's PVT cache implies for the initial saturations."""
    state = case.initial_state
    workspace = case.workspace
    cache = workspace.physics.pvt
    reservoir = case.model.reservoir
    pore_volumes = np.asarray(reservoir.compute_pore_volumes(state.pressure), dtype=np.float64)
    static = case.model.fluid.pvt.region(1).static
    oil_mass = (
        np.asarray(state.oil_saturation)
        * pore_volumes
        / np.asarray(cache.oil_formation_volume_factor)
        * static.stock_tank_oil_density
    )
    water_mass = (
        np.asarray(state.water_saturation)
        * pore_volumes
        / np.asarray(cache.water_formation_volume_factor)
        * static.stock_tank_water_density
    )
    gas_mass = (
        np.asarray(state.gas_saturation)
        * pore_volumes
        / np.asarray(cache.gas_formation_volume_factor)
        * static.stock_tank_gas_density
    )
    return oil_mass, water_mass, gas_mass


def test_the_curves_give_the_phases_different_pressures(capillary_case):
    satfunc = capillary_case.workspace.physics.satfunc
    assert np.abs(satfunc.oil_water_capillary_pressure).max() > 1.0
    assert np.abs(satfunc.gas_oil_capillary_pressure).max() > 1.0


def test_initial_masses_match_the_masses_the_pvt_cache_implies(capillary_case):
    state = capillary_case.initial_state
    oil_mass, water_mass, gas_mass = implied_masses(capillary_case)
    np.testing.assert_allclose(state.oil_mass, oil_mass, rtol=1e-5)
    np.testing.assert_allclose(state.water_mass, water_mass, rtol=1e-5)
    np.testing.assert_allclose(state.free_gas_mass, gas_mass, rtol=1e-5)


def test_the_gas_and_water_masses_differ_from_reading_every_phase_at_the_reference_pressure(
    capillary_case,
):
    model = capillary_case.model
    state = capillary_case.initial_state
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        at_reference = initialize_reservoir_state(
            reservoir=model.reservoir,
            pvt=model.fluid.pvt,
            temperature=state.temperature,
            pressure=state.pressure,
            water_saturation=state.water_saturation,
            gas_saturation=state.gas_saturation,
            solution_gor=state.solution_gor,
            vaporized_oil_gas_ratio=state.vaporized_oil_gas_ratio,
            capillary_effects_enabled=False,
        )
    gas_cells = np.asarray(state.gas_saturation) > 0.0
    water_cells = np.asarray(state.water_saturation) > 0.0
    assert gas_cells.any() and water_cells.any()
    assert not np.allclose(state.free_gas_mass[gas_cells], at_reference.free_gas_mass[gas_cells])
    assert not np.allclose(state.water_mass[water_cells], at_reference.water_mass[water_cells])
    # The oil is read at the reference pressure either way
    np.testing.assert_allclose(state.oil_mass, at_reference.oil_mass, rtol=1e-6)
