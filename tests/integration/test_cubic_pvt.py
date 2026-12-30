"""
A case loaded with cubic PVT interpolation must work through the cache the simulator reads its
fluid properties from: derivatives consistent with the values, and values close to those of the
same case with linear tables.
"""

import warnings
from collections.abc import Iterator

import numpy as np
import pytest

from bores.blackoil.caches.pvt import PVTCache, compute_pvt_cache
from bores.deck import DeckFile
from bores.precision import with_precision
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.deck import load_case
from bores.types import FloatArray, Number, OneDimension

SALINITY = 30000.0
TEMPERATURE = 199.4
"""Between two temperature nodes of the cubic table, where interpolation over temperature acts."""

VALUE_AND_DERIVATIVE = [
    ("oil_formation_volume_factor", "dbo_dp"),
    ("water_formation_volume_factor", "dbw_dp"),
    ("gas_formation_volume_factor", "dbg_dp"),
    ("oil_viscosity", "dμo_dp"),
    ("water_viscosity", "dμw_dp"),
    ("gas_viscosity", "dμg_dp"),
    ("oil_density", "dρo_dp"),
    ("water_density", "dρw_dp"),
    ("gas_density", "dρg_dp"),
    ("solution_gas_oil_ratio", "drs_dp"),
]


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with with_precision(np.float64), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture(scope="module")
def cases() -> dict[str, SimulationCase]:
    with with_precision(np.float64), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deck = DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
        return {
            method: load_case(deck, temperature=200.0, interpolation_method=method)
            for method in ("linear", "cubic")
        }


def pvt_cache(
    case: SimulationCase,
    pressure: FloatArray[OneDimension],
    temperature: Number,
    solution_gor: Number,
) -> PVTCache:
    count = pressure.size
    return compute_pvt_cache(
        pressure=pressure.copy(),
        temperature=np.full(count, temperature),
        solution_gas_oil_ratio=np.full(count, solution_gor),
        pvt_region=np.ones(count, dtype=int),
        pvt=case.model.fluid.pvt,
        salinity=np.full(count, SALINITY),
        dtype=np.float64,
    )


@pytest.mark.parametrize("solution_gor", [600.0, 900.0])
def test_cache_derivatives_match_finite_differences_across_both_regimes(
    cases: dict[str, SimulationCase], solution_gor: Number
) -> None:
    pressure = np.linspace(900.0, 4600.0, 60)
    step = pressure * 1e-5
    case = cases["cubic"]
    middle = pvt_cache(case, pressure, TEMPERATURE, solution_gor)
    above = pvt_cache(case, pressure + step, TEMPERATURE, solution_gor)
    below = pvt_cache(case, pressure - step, TEMPERATURE, solution_gor)

    assert 0 < middle.is_saturated.sum() < pressure.size, "the sweep must cross the bubble point"
    same_regime = (above.is_saturated == middle.is_saturated) & (
        below.is_saturated == middle.is_saturated
    )
    for value, derivative in VALUE_AND_DERIVATIVE:
        expected = (getattr(above, value) - getattr(below, value)) / (2.0 * step)
        np.testing.assert_allclose(
            getattr(middle, derivative)[same_regime],
            expected[same_regime],
            rtol=1e-6,
            atol=1e-12,
            err_msg=derivative,
        )


def test_cubic_and_linear_cases_give_close_fluid_properties_on_the_initial_state(
    cases: dict[str, SimulationCase],
) -> None:
    caches = {}
    for method, case in cases.items():
        state = case.initial_state
        caches[method] = pvt_cache(
            case, state.pressure, state.temperature[0], state.solution_gor[0]
        )
    for value, _ in VALUE_AND_DERIVATIVE:
        linear, cubic = getattr(caches["linear"], value), getattr(caches["cubic"], value)
        assert np.isfinite(cubic).all(), value
        np.testing.assert_allclose(cubic, linear, rtol=1e-2, err_msg=value)
