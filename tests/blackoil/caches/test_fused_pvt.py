"""Tests that reading every field of a live phase in one pass gives what separate reads give."""

import numpy as np
import pytest

from bores.blackoil.caches.pvt import compute_pvt_cache
from bores.blackoil.pvt.fused import OIL_FIELDS
from tests.blackoil.pvt.synthetic_tables import SingleRegionPVT, build_gas_table, build_oil_table

TEMPERATURE = 225.0


@pytest.fixture(scope="module")
def pvt() -> SingleRegionPVT:
    return SingleRegionPVT(
        oil=build_oil_table(with_undersaturated_tables=True, dtype=np.dtype(np.float64)),
        gas=build_gas_table(dtype=np.dtype(np.float64)),
    )


def fill(pvt: SingleRegionPVT, *, count: int, seed: int, **options):
    random = np.random.default_rng(seed)
    oil = pvt[1].tables.oil
    pressures = np.asarray(oil._data.pressures)
    rs_axis = np.asarray(oil._data.solution_gas_to_oil_ratios)
    pressure = random.uniform(pressures[0], pressures[-1], count)
    # Rs from below the first knot to past the last, so the branch tables extrapolate too
    solution_gor = random.uniform(0.0, 1.2 * rs_axis[-1], count)
    regime = random.random(count) < 0.4
    return compute_pvt_cache(
        pressure,  # type: ignore[arg-type]
        np.full(count, TEMPERATURE) + random.uniform(-20.0, 20.0, count),
        solution_gor,  # type: ignore[arg-type]
        np.ones(count, dtype=int),
        pvt,  # type: ignore[arg-type]
        dtype=np.float64,
        oil_is_saturated=regime,  # type: ignore[arg-type]
        **options,
    )


@pytest.mark.integration
class TestFusedLiveOil:
    @pytest.mark.parametrize("count", [211, 5000])
    def test_every_oil_field_is_what_the_separate_reads_give(
        self, pvt: SingleRegionPVT, count: int
    ) -> None:
        oil = pvt[1].tables.oil
        assert oil.get_fused_oil() is not None, "the oil must be one that is read fused"
        fused = fill(pvt, count=count, seed=11)

        oil._split_tables["__oil__"] = None  # the separate reads, which compute_pvt_cache falls to
        try:
            separate = fill(pvt, count=count, seed=11)
        finally:
            del oil._split_tables["__oil__"]

        for name in (*OIL_FIELDS, "is_saturated"):
            np.testing.assert_array_equal(
                getattr(fused, name), getattr(separate, name), err_msg=name
            )
        # Both regimes were read, or the comparison says nothing about either
        assert fused.is_saturated.any() and not fused.is_saturated.all()
