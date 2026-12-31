"""Tests for the frozen and unfrozen saturation pressure modes of the PVT, mobility and transmissibility caches."""

import numpy as np
import pytest

from bores.blackoil.caches import transmissibility as transmissibility_module
from bores.blackoil.caches.mobility import MobilityCache, compute_mobility_cache
from bores.blackoil.caches.pvt import PVTCache, compute_pvt_cache, compute_saturation_pressures
from bores.blackoil.caches.satfunc import make_new_cache as make_satfunc_cache
from bores.types import FloatArray, OneDimension
from tests.blackoil.pvt.synthetic_tables import (
    SingleRegionPVT,
    build_gas_table,
    build_oil_table,
    solution_gor_at_saturation,
)

DTYPE = np.float64
STATE_FIELDS = ("dbo_drs", "dμo_drs", "dρo_drs", "dbg_drv", "dμg_drv", "dρg_drv")
PRESSURE = np.array([1500.0, 4000.0, 4000.0, 3000.0, 2500.0, 5000.0], dtype=DTYPE)
TEMPERATURE = np.full(6, 200.0, dtype=DTYPE)
SOLUTION_GOR = np.array(
    [solution_gor_at_saturation(1500.0, 200.0), 150.0, 300.0, 250.0, 150.0, 400.0], dtype=DTYPE
)
VAPORIZED_OIL_RATIO = np.array([2e-5, 7e-5, 3e-5, 5e-5, 1e-5, 8e-5], dtype=DTYPE)
SALINITY = np.full(6, 35000.0, dtype=DTYPE)
REGION = np.ones(6, dtype=int)


@pytest.fixture(scope="module")
def pvt() -> SingleRegionPVT:
    return SingleRegionPVT(
        oil=build_oil_table(dtype=np.dtype(DTYPE)), gas=build_gas_table(dtype=np.dtype(DTYPE))
    )


def _cache(pvt: SingleRegionPVT, **options: FloatArray[OneDimension] | bool) -> PVTCache | None:
    return compute_pvt_cache(
        PRESSURE,  # type: ignore[arg-type]
        TEMPERATURE,
        SOLUTION_GOR,  # type: ignore[arg-type]
        REGION,
        pvt,  # type: ignore[arg-type]
        salinity=SALINITY,
        dtype=DTYPE,
        **options,  # type: ignore[arg-type]
    )


@pytest.fixture(scope="module")
def unfrozen(pvt: SingleRegionPVT) -> PVTCache:
    return _cache(pvt, vaporized_oil_ratio=VAPORIZED_OIL_RATIO)  # type: ignore[arg-type,return-value]


@pytest.fixture(scope="module")
def saturation_pressures(
    pvt: SingleRegionPVT,
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
    return compute_saturation_pressures(  # type: ignore[return-value]
        TEMPERATURE,
        SOLUTION_GOR,  # type: ignore[arg-type]
        REGION,
        pvt,  # type: ignore[arg-type]
        vaporized_oil_ratio=VAPORIZED_OIL_RATIO,  # type: ignore[arg-type]
        dtype=DTYPE,
    )


@pytest.fixture(scope="module")
def frozen(
    pvt: SingleRegionPVT,
    saturation_pressures: tuple[FloatArray[OneDimension], FloatArray[OneDimension]],
) -> PVTCache:
    bubble_point, dew_point = saturation_pressures
    return _cache(  # type: ignore[return-value]
        pvt,
        freeze_saturation_pressure=True,
        frozen_bubble_point_pressure=bubble_point,
        frozen_dew_point_pressure=dew_point,
    )


class TestUnfrozen:
    def test_oil_derivatives_exist_only_for_undersaturated_cells(self, unfrozen: PVTCache) -> None:
        undersaturated = ~unfrozen.is_saturated
        assert undersaturated.any()
        assert (~undersaturated).any()
        for name in ("dbo_drs", "dμo_drs"):
            values = getattr(unfrozen, name)
            assert np.isfinite(values[undersaturated]).all()
            assert np.isnan(values[~undersaturated]).all()

    def test_gas_derivatives_exist_only_for_undersaturated_cells(self, unfrozen: PVTCache) -> None:
        for name in ("dbg_drv", "dμg_drv"):
            values = getattr(unfrozen, name)
            assert np.isfinite(values).any()
            assert np.isnan(values).any()

    def test_the_cache_matches_the_table_derivatives(
        self, pvt: SingleRegionPVT, unfrozen: PVTCache
    ) -> None:
        oil = pvt[1].tables.oil
        expected = np.asarray(oil.db_drs(PRESSURE, TEMPERATURE, SOLUTION_GOR))
        np.testing.assert_allclose(unfrozen.dbo_drs, expected, equal_nan=True)

    def test_the_derivatives_have_the_expected_sign(self, unfrozen: PVTCache) -> None:
        finite = np.isfinite(unfrozen.dbo_drs)
        assert (unfrozen.dbo_drs[finite] > 0.0).all()  # more dissolved gas swells the oil
        assert (unfrozen.dμo_drs[finite] < 0.0).all()  # and thins it


class TestRegionWithoutAPhase:
    """A region with no table for a phase holds inert properties of it, never `NaN`."""

    @pytest.fixture(scope="class")
    def oil_only(self) -> PVTCache:
        pvt = SingleRegionPVT(oil=build_oil_table(dtype=np.dtype(DTYPE)))
        return _cache(pvt)  # type: ignore[return-value]

    @pytest.fixture(scope="class")
    def oil_and_gas(self) -> PVTCache:
        pvt = SingleRegionPVT(
            oil=build_oil_table(dtype=np.dtype(DTYPE)), gas=build_gas_table(dtype=np.dtype(DTYPE))
        )
        return _cache(pvt, vaporized_oil_ratio=VAPORIZED_OIL_RATIO)  # type: ignore[arg-type,return-value]

    @pytest.mark.parametrize("phase", ["gas", "water"])
    def test_a_missing_phase_has_no_volume_no_mass_and_no_flow_of_its_own(
        self, oil_only: PVTCache, phase: str
    ) -> None:
        assert (getattr(oil_only, f"{phase}_formation_volume_factor") == 1.0).all()
        assert (getattr(oil_only, f"{phase}_viscosity") == 1.0).all()
        assert (getattr(oil_only, f"{phase}_density") == 0.0).all()
        assert (getattr(oil_only, f"{phase}_compressibility") == 0.0).all()

    @pytest.mark.parametrize("name", ["dbg_dp", "dμg_dp", "dρg_dp", "dbw_dp", "dμw_dp", "dρw_dp"])
    def test_a_missing_phase_does_not_change_with_pressure(
        self, oil_only: PVTCache, name: str
    ) -> None:
        assert (getattr(oil_only, name) == 0.0).all()

    def test_the_inert_gas_vaporizes_no_oil_and_is_at_its_dew_point(
        self, oil_only: PVTCache
    ) -> None:
        assert (oil_only.vaporized_oil_gas_ratio == 0.0).all()
        assert oil_only.dew_point_pressure == pytest.approx(PRESSURE)

    def test_the_phases_that_are_present_keep_their_own_properties(
        self, oil_only: PVTCache, oil_and_gas: PVTCache
    ) -> None:
        assert np.isfinite(oil_only.oil_formation_volume_factor).all()
        assert (oil_and_gas.gas_formation_volume_factor != 1.0).all()
        assert (oil_and_gas.gas_density > 0.0).all()
        assert (oil_and_gas.water_formation_volume_factor == 1.0).all()
        assert oil_and_gas.oil_formation_volume_factor == pytest.approx(
            oil_only.oil_formation_volume_factor
        )


class TestFrozen:
    def test_the_state_derivatives_are_not_defined(self, frozen: PVTCache) -> None:
        for name in STATE_FIELDS:
            assert np.isnan(getattr(frozen, name)).all(), name

    def test_matches_the_unfrozen_cache_when_the_state_is_that_of_the_frozen_saturation_pressure(
        self, unfrozen: PVTCache, frozen: PVTCache
    ) -> None:
        """Each cell was frozen at its own `Rs` and `Rv`, so the two modes must agree exactly."""
        assert frozen.is_saturated.tolist() == unfrozen.is_saturated.tolist()
        for name in (
            "oil_formation_volume_factor",
            "oil_viscosity",
            "dbo_dp",
            "dμo_dp",
            "solution_gas_oil_ratio",
            "gas_formation_volume_factor",
            "gas_viscosity",
        ):
            np.testing.assert_allclose(
                getattr(frozen, name),
                getattr(unfrozen, name),
                rtol=1e-12,
                equal_nan=True,
                err_msg=name,
            )

    def test_a_pressure_drop_below_the_frozen_bubble_point_gives_saturated_oil(
        self,
        pvt: SingleRegionPVT,
        saturation_pressures: tuple[FloatArray[OneDimension], FloatArray[OneDimension]],
    ) -> None:
        bubble_point, dew_point = saturation_pressures
        below = np.minimum(PRESSURE, bubble_point - 100.0)
        cache = compute_pvt_cache(
            below,  # type: ignore[arg-type]
            TEMPERATURE,
            SOLUTION_GOR,  # type: ignore[arg-type]
            REGION,
            pvt,  # type: ignore[arg-type]
            salinity=SALINITY,
            freeze_saturation_pressure=True,
            frozen_bubble_point_pressure=bubble_point,
            frozen_dew_point_pressure=dew_point,
            dtype=DTYPE,
        )
        assert cache.is_saturated.all()
        # Saturated oil follows the table's own `Rs(P)` curve
        expected = np.asarray(
            pvt[1].tables.oil.solution_gas_to_oil_ratio(
                below, TEMPERATURE, bubble_point_pressure=bubble_point
            )
        )
        np.testing.assert_allclose(cache.solution_gas_oil_ratio, expected, rtol=1e-9)

    def test_the_frozen_bubble_point_is_required(self, pvt: SingleRegionPVT) -> None:
        with pytest.raises(ValueError, match="frozen_bubble_point_pressure"):
            _cache(pvt, freeze_saturation_pressure=True)


def test_saturation_pressures_are_taken_from_the_state(pvt: SingleRegionPVT) -> None:
    bubble_point, dew_point = compute_saturation_pressures(
        TEMPERATURE,
        SOLUTION_GOR,  # type: ignore[arg-type]
        REGION,
        pvt,  # type: ignore[arg-type]
        vaporized_oil_ratio=VAPORIZED_OIL_RATIO,  # type: ignore[arg-type]
        dtype=DTYPE,
    )
    expected_bubble_point = np.asarray(
        pvt[1].tables.oil.bubble_point_pressure(temperature=TEMPERATURE, solution_gor=SOLUTION_GOR)
    )
    np.testing.assert_allclose(bubble_point, expected_bubble_point)
    assert np.isfinite(dew_point).all()
    _, without_rv = compute_saturation_pressures(
        TEMPERATURE,
        SOLUTION_GOR,  # type: ignore[arg-type]
        REGION,
        pvt,  # type: ignore[arg-type]
        dtype=DTYPE,  # type: ignore[arg-type]
    )
    assert np.isnan(without_rv).all()


def _mobility(pvt_cache: PVTCache) -> MobilityCache:
    satfunc = make_satfunc_cache(len(PRESSURE), DTYPE)
    satfunc.water_relative_permeability[:] = 0.2
    satfunc.oil_relative_permeability[:] = 0.5
    satfunc.gas_relative_permeability[:] = 0.1
    return compute_mobility_cache(pvt_cache, satfunc, dtype=DTYPE)


class TestMobility:
    def test_the_state_derivatives_follow_the_quotient_rule(self, unfrozen: PVTCache) -> None:
        mobility = _mobility(unfrozen)
        oil_expected = -0.5 * unfrozen.dμo_drs / unfrozen.oil_viscosity**2
        gas_expected = -0.1 * unfrozen.dμg_drv / unfrozen.gas_viscosity**2
        np.testing.assert_allclose(mobility.dʎo_drs, oil_expected, equal_nan=True)
        np.testing.assert_allclose(mobility.dʎg_drv, gas_expected, equal_nan=True)
        # Only oil depends on Rs and only gas on Rv
        np.testing.assert_allclose(mobility.dʎT_drs, oil_expected, equal_nan=True)
        np.testing.assert_allclose(mobility.dʎT_drv, gas_expected, equal_nan=True)

    def test_a_gas_with_no_water_vapor_has_no_derivative_with_respect_to_it(
        self, unfrozen: PVTCache
    ) -> None:
        mobility = _mobility(unfrozen)
        assert np.isnan(mobility.dʎg_drvw).all()
        assert np.isnan(mobility.dʎT_drvw).all()

    def test_the_vapor_derivative_follows_the_quotient_rule(self, unfrozen: PVTCache) -> None:
        with_vapor = unfrozen._replace(
            dμg_drvw=np.full(len(PRESSURE), 0.002, dtype=DTYPE),
        )
        expected = -0.1 * 0.002 / with_vapor.gas_viscosity**2
        mobility = _mobility(with_vapor)
        np.testing.assert_allclose(mobility.dʎg_drvw, expected)
        np.testing.assert_allclose(mobility.dʎT_drvw, expected)

    def test_there_is_no_state_derivative_when_frozen(self, frozen: PVTCache) -> None:
        mobility = _mobility(frozen)
        assert np.isnan(mobility.dʎo_drs).all()
        assert np.isnan(mobility.dʎg_drv).all()


class TestTransmissibility:
    def test_the_state_derivatives_use_the_upstream_cell(self, unfrozen: PVTCache) -> None:
        mobility = _mobility(unfrozen)
        owners = np.array([0, 1])
        neighbours = np.array([1, 2])
        geometric = np.array([2.0, 3.0], dtype=DTYPE)
        # Pressure falls along the cells, so the first cell of each face is upstream
        falling = np.array([4000.0, 3000.0, 2000.0], dtype=DTYPE)
        cache = transmissibility_module.make_new_cache(2, DTYPE)
        transmissibility_module.update_transmissibility_cache(
            owners,  # type: ignore[arg-type]
            neighbours,  # type: ignore[arg-type]
            geometric,  # type: ignore[arg-type]
            np.zeros(3, dtype=DTYPE),
            0.0,
            _with_densities(_slice(unfrozen, 3)),  # type: ignore[arg-type]
            _slice(mobility, 3),  # type: ignore[arg-type]
            falling,  # type: ignore[arg-type]
            falling,  # type: ignore[arg-type]
            falling,  # type: ignore[arg-type]
            cache,
        )
        np.testing.assert_allclose(
            cache.dTo_drs, geometric * mobility.dʎo_drs[owners], equal_nan=True
        )
        np.testing.assert_allclose(
            cache.dTg_drv, geometric * mobility.dʎg_drv[owners], equal_nan=True
        )


class TestEndToEnd:
    """Perturb `Rs` and `Rv` in the cache inputs, recompute PVT then mobility, and compare with the analytic term."""

    PRESSURE = np.array([4000.0, 5000.0], dtype=DTYPE)
    TEMPERATURE = np.full(2, 200.0, dtype=DTYPE)
    SOLUTION_GOR = np.array([150.0, 200.0], dtype=DTYPE)
    VAPORIZED_OIL_RATIO = np.array([2e-5, 3e-5], dtype=DTYPE)

    def _mobility(
        self,
        pvt: SingleRegionPVT,
        solution_gor: FloatArray[OneDimension],
        vaporized_oil_ratio: FloatArray[OneDimension],
    ) -> MobilityCache:
        pvt_cache = compute_pvt_cache(
            self.PRESSURE,  # type: ignore[arg-type]
            self.TEMPERATURE,
            solution_gor,
            np.ones(2, dtype=int),
            pvt,  # type: ignore[arg-type]
            salinity=np.full(2, 35000.0, dtype=DTYPE),
            vaporized_oil_ratio=vaporized_oil_ratio,
            dtype=DTYPE,
        )
        satfunc = make_satfunc_cache(2, DTYPE)
        satfunc.water_relative_permeability[:] = 0.2
        satfunc.oil_relative_permeability[:] = 0.5
        satfunc.gas_relative_permeability[:] = 0.1
        return compute_mobility_cache(pvt_cache, satfunc, dtype=DTYPE)

    def test_oil_mobility_derivative_with_respect_to_rs(self, pvt: SingleRegionPVT) -> None:
        step = 1e-3 * self.SOLUTION_GOR
        analytic = self._mobility(pvt, self.SOLUTION_GOR, self.VAPORIZED_OIL_RATIO).dʎo_drs  # type: ignore[arg-type]
        plus = self._mobility(pvt, self.SOLUTION_GOR + step, self.VAPORIZED_OIL_RATIO).oil_mobility  # type: ignore[arg-type]
        minus = self._mobility(
            pvt,
            self.SOLUTION_GOR - step,  # type: ignore[arg-type]
            self.VAPORIZED_OIL_RATIO,  # type: ignore[arg-type]
        ).oil_mobility
        assert np.isfinite(analytic).all()
        np.testing.assert_allclose(analytic, (plus - minus) / (2.0 * step), rtol=1e-3)

    def test_gas_mobility_derivative_with_respect_to_rv(self, pvt: SingleRegionPVT) -> None:
        step = 1e-3 * self.VAPORIZED_OIL_RATIO
        analytic = self._mobility(pvt, self.SOLUTION_GOR, self.VAPORIZED_OIL_RATIO).dʎg_drv  # type: ignore[arg-type]
        plus = self._mobility(pvt, self.SOLUTION_GOR, self.VAPORIZED_OIL_RATIO + step).gas_mobility  # type: ignore[arg-type]
        minus = self._mobility(
            pvt,
            self.SOLUTION_GOR,  # type: ignore[arg-type]
            self.VAPORIZED_OIL_RATIO - step,  # type: ignore[arg-type]
        ).gas_mobility
        assert np.isfinite(analytic).all()
        np.testing.assert_allclose(analytic, (plus - minus) / (2.0 * step), rtol=1e-3)


def _slice(cache: MobilityCache | PVTCache, count: int) -> MobilityCache | PVTCache:
    """The first `count` cells of a per-cell NamedTuple cache."""
    return type(cache)(*(np.asarray(field)[:count] for field in cache))  # type: ignore[arg-type]


def _with_densities(cache: PVTCache) -> PVTCache:
    """The synthetic tables have no density, which would make the potential (and the upstream cell) undefined."""
    ones = np.ones(len(cache.oil_density), dtype=DTYPE)
    return cache._replace(
        oil_density=50.0 * ones, gas_density=5.0 * ones, water_density=62.0 * ones
    )
