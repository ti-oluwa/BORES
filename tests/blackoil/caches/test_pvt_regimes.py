"""Tests for imposing the oil, gas and water regimes on `compute_pvt_cache`."""

import types

import numpy as np
import pytest

from bores.blackoil.caches.pvt import PVTCache, compute_pvt_cache, make_new_cache
from bores.reservoir.regions import group_cells_by_region
from bores.types import FloatArray, IntCellArray, OneDimension
from tests.blackoil.pvt.synthetic_tables import (
    SingleRegionPVT,
    build_constant_salinity_water_table,
    build_dead_oil_table,
    build_deck_dead_oil_table,
    build_dry_gas_in_water_table,
    build_dry_gas_table,
    build_gas_table,
    build_oil_table,
    build_swelling_water_table,
    build_water_table,
    gas_solubility_in_water,
    solution_gor_at_saturation,
)

# Midway between table knots, where the interpolants are smooth and a difference is exact
TEMPERATURE = 225.0
PRESSURE = 3125.0
# Where the analytic curve is, to within the table's interpolation error
RS_SAT = float(solution_gor_at_saturation(PRESSURE, TEMPERATURE))
RV_SAT_FRACTION = 0.5
OIL_FIELDS = (
    "oil_formation_volume_factor",
    "oil_viscosity",
    "oil_density",
    "dbo_dp",
    "dμo_dp",
    "dρo_dp",
    "solution_gas_oil_ratio",
    "drs_dp",
    "bubble_point_pressure",
)
OIL_STATE_FIELDS = ("dbo_drs", "dμo_drs", "dρo_drs")


@pytest.fixture(params=[False, True], ids=["compressibility_branch", "table_branch"])
def pvt(request: pytest.FixtureRequest) -> SingleRegionPVT:
    return SingleRegionPVT(
        oil=build_oil_table(with_undersaturated_tables=request.param, dtype=np.dtype(np.float64)),
        gas=build_gas_table(dtype=np.dtype(np.float64)),
    )


def table_rs_sat(pvt: SingleRegionPVT) -> float:
    """`Rs_sat` as the table interpolates it, the value the cache must report."""
    return float(np.asarray(pvt[1].tables.oil.query("solution_gor", PRESSURE, TEMPERATURE)).item())


def cache_for(
    pvt: SingleRegionPVT,
    *,
    pressure: float | FloatArray[OneDimension],
    solution_gor: float | FloatArray[OneDimension],
    oil_is_saturated: bool | FloatArray[OneDimension] | None,
) -> PVTCache:
    pressures = np.atleast_1d(np.asarray(pressure, dtype=np.float64))
    n_cells = len(pressures)
    regime = (
        None
        if oil_is_saturated is None
        else np.broadcast_to(np.asarray(oil_is_saturated, dtype=bool), n_cells).copy()
    )
    return compute_pvt_cache(
        pressures,  # type: ignore[arg-type]
        np.full(n_cells, TEMPERATURE),
        np.broadcast_to(np.asarray(solution_gor, dtype=np.float64), n_cells).copy(),  # type: ignore[arg-type]
        np.ones(n_cells, dtype=int),
        pvt,  # type: ignore[arg-type]
        dtype=np.float64,
        oil_is_saturated=regime,  # type: ignore[arg-type]
    )


class TestImposedOilRegime:
    """An undersaturated cell keeps its `Rs` even past the curve; a saturated cell sits on it."""

    def test_an_undersaturated_cell_past_the_curve_keeps_its_rs_and_has_finite_derivatives(
        self, pvt: SingleRegionPVT
    ) -> None:
        rs_past_the_curve = 1.2 * RS_SAT
        cache = cache_for(
            pvt, pressure=PRESSURE, solution_gor=rs_past_the_curve, oil_is_saturated=False
        )
        assert cache.solution_gas_oil_ratio[0] == rs_past_the_curve
        assert not cache.is_saturated[0]
        for field in OIL_STATE_FIELDS:
            assert np.isfinite(getattr(cache, field)[0]), field
        # The branch lies above the bubble point, which is above the pressure
        assert cache.bubble_point_pressure[0] > PRESSURE
        # The branch is extrapolated past the curve, so it still has a slope there
        assert cache.dbo_dp[0] != 0.0

    def test_without_the_regime_the_same_cell_is_read_off_the_curve(
        self, pvt: SingleRegionPVT
    ) -> None:
        cache = cache_for(pvt, pressure=PRESSURE, solution_gor=1.2 * RS_SAT, oil_is_saturated=None)
        assert cache.is_saturated[0]
        assert np.isnan(cache.dbo_drs[0])

    def test_a_saturated_cell_reports_the_curve_whatever_rs_it_was_given(
        self, pvt: SingleRegionPVT
    ) -> None:
        cache = cache_for(pvt, pressure=PRESSURE, solution_gor=0.4 * RS_SAT, oil_is_saturated=True)
        assert cache.solution_gas_oil_ratio[0] == pytest.approx(table_rs_sat(pvt))
        assert cache.bubble_point_pressure[0] == PRESSURE
        assert cache.is_saturated[0]
        for field in OIL_STATE_FIELDS:
            assert np.isnan(getattr(cache, field)[0]), field

    def test_both_regimes_report_the_bubble_curve_value_of_rs(self, pvt: SingleRegionPVT) -> None:
        cache = cache_for(
            pvt,
            pressure=[PRESSURE, PRESSURE],
            solution_gor=0.4 * RS_SAT,
            oil_is_saturated=[True, False],
        )
        np.testing.assert_allclose(cache.saturated_solution_gas_oil_ratio, table_rs_sat(pvt))

    def test_an_imposed_regime_that_agrees_with_the_decided_one_changes_nothing(
        self, pvt: SingleRegionPVT
    ) -> None:
        # Rs = 0.5 Rs_sat is undersaturated and 1.5 Rs_sat saturated, so the decision is the same
        solution_gor = np.array([0.5 * RS_SAT, 1.5 * RS_SAT])
        decided = cache_for(
            pvt, pressure=[PRESSURE] * 2, solution_gor=solution_gor, oil_is_saturated=None
        )
        imposed = cache_for(
            pvt, pressure=[PRESSURE] * 2, solution_gor=solution_gor, oil_is_saturated=[False, True]
        )
        # `Rs` itself is the input, bitwise, when imposed, and a re-read of the table when decided
        for field in (f for f in OIL_FIELDS if f != "solution_gas_oil_ratio"):
            np.testing.assert_array_equal(
                getattr(imposed, field)[:1], getattr(decided, field)[:1], err_msg=field
            )
        # The imposed cell's `Rs` derivatives are exact, the decided cell's are differenced
        for field in OIL_STATE_FIELDS:
            np.testing.assert_allclose(
                getattr(imposed, field)[:1], getattr(decided, field)[:1], rtol=1e-6, err_msg=field
            )
        # The saturated cell is read off the curve at its pressure either way
        # An imposed saturated cell reports its own pressure as its bubble point, and the table
        # value of `Rs`; a decided one reports the bubble point of the `Rs` it was given
        for field in OIL_FIELDS:
            if field in ("solution_gas_oil_ratio", "bubble_point_pressure"):
                continue
            np.testing.assert_allclose(
                getattr(imposed, field)[1], getattr(decided, field)[1], rtol=1e-12, err_msg=field
            )


class TestDerivativesAgainstFiniteDifferences:
    """Each derivative matches a central difference of its own value, regime held fixed."""

    @staticmethod
    def central_difference(
        pvt: SingleRegionPVT,
        *,
        field: str,
        along: str,
        regime: bool,
        pressure: float,
        solution_gor: float,
    ) -> float:
        step = 1e-5 * (pressure if along == "pressure" else solution_gor)

        def value(shift: float) -> float:
            cache = cache_for(
                pvt,
                pressure=pressure + (shift if along == "pressure" else 0.0),
                solution_gor=solution_gor + (shift if along == "solution_gor" else 0.0),
                oil_is_saturated=regime,
            )
            return float(getattr(cache, field)[0])

        return (value(step) - value(-step)) / (2.0 * step)

    @pytest.mark.parametrize(
        ("value_field", "derivative_field"),
        [
            ("oil_formation_volume_factor", "dbo_dp"),
            ("oil_viscosity", "dμo_dp"),
            ("oil_density", "dρo_dp"),
        ],
    )
    @pytest.mark.parametrize("rs_fraction", [0.5, 1.25], ids=["on_branch", "past_the_curve"])
    def test_undersaturated_pressure_derivatives_are_partials_at_constant_rs(
        self, pvt: SingleRegionPVT, value_field: str, derivative_field: str, rs_fraction: float
    ) -> None:
        solution_gor = rs_fraction * RS_SAT
        cache = cache_for(
            pvt, pressure=PRESSURE, solution_gor=solution_gor, oil_is_saturated=False
        )
        expected = self.central_difference(
            pvt,
            field=value_field,
            along="pressure",
            regime=False,
            pressure=PRESSURE,
            solution_gor=solution_gor,
        )
        assert getattr(cache, derivative_field)[0] == pytest.approx(
            expected, rel=1e-5, abs=1e-9 * abs(expected)
        )

    @pytest.mark.parametrize(
        ("value_field", "derivative_field"),
        [
            ("oil_formation_volume_factor", "dbo_drs"),
            ("oil_viscosity", "dμo_drs"),
            ("oil_density", "dρo_drs"),
        ],
    )
    @pytest.mark.parametrize("rs_fraction", [0.5, 1.25], ids=["on_branch", "past_the_curve"])
    def test_state_derivatives_match_a_difference_in_rs(
        self, pvt: SingleRegionPVT, value_field: str, derivative_field: str, rs_fraction: float
    ) -> None:
        solution_gor = rs_fraction * RS_SAT
        cache = cache_for(
            pvt, pressure=PRESSURE, solution_gor=solution_gor, oil_is_saturated=False
        )
        expected = self.central_difference(
            pvt,
            field=value_field,
            along="solution_gor",
            regime=False,
            pressure=PRESSURE,
            solution_gor=solution_gor,
        )
        assert getattr(cache, derivative_field)[0] == pytest.approx(
            expected, rel=1e-5, abs=1e-9 * abs(expected)
        )

    @pytest.mark.parametrize(
        ("value_field", "derivative_field"),
        [
            ("oil_formation_volume_factor", "dbo_dp"),
            ("oil_viscosity", "dμo_dp"),
            ("oil_density", "dρo_dp"),
            ("solution_gas_oil_ratio", "drs_dp"),
        ],
    )
    def test_saturated_pressure_derivatives_are_total_along_the_curve(
        self, pvt: SingleRegionPVT, value_field: str, derivative_field: str
    ) -> None:
        cache = cache_for(pvt, pressure=PRESSURE, solution_gor=RS_SAT, oil_is_saturated=True)
        expected = self.central_difference(
            pvt,
            field=value_field,
            along="pressure",
            regime=True,
            pressure=PRESSURE,
            solution_gor=RS_SAT,
        )
        assert getattr(cache, derivative_field)[0] == pytest.approx(
            expected, rel=1e-5, abs=1e-9 * abs(expected)
        )


def gas_cache(
    pvt: SingleRegionPVT,
    *,
    pressure: float,
    vaporized_oil_ratio: float,
    gas_is_saturated: bool | None,
) -> PVTCache:
    regime = None if gas_is_saturated is None else np.array([gas_is_saturated])
    return compute_pvt_cache(
        np.array([pressure]),
        np.array([TEMPERATURE]),
        np.array([0.5 * RS_SAT]),
        np.ones(1, dtype=int),
        pvt,  # type: ignore[arg-type]
        vaporized_oil_ratio=np.array([vaporized_oil_ratio]),
        dtype=np.float64,
        gas_is_saturated=regime,  # type: ignore[arg-type]
    )


class TestImposedGasRegime:
    """The gas follows its own regime, with `Rv` as the state of an undersaturated cell."""

    @pytest.fixture
    def gas_pvt(self) -> SingleRegionPVT:
        return SingleRegionPVT(
            oil=build_oil_table(dtype=np.dtype(np.float64)),
            gas=build_gas_table(dtype=np.dtype(np.float64)),
        )

    def test_an_undersaturated_cell_keeps_its_rv_and_has_finite_state_derivatives(
        self, gas_pvt: SingleRegionPVT
    ) -> None:
        rv = 3e-5
        cache = gas_cache(
            gas_pvt, pressure=PRESSURE, vaporized_oil_ratio=rv, gas_is_saturated=False
        )
        assert cache.vaporized_oil_gas_ratio[0] == rv
        assert cache.drv_dp[0] == 0.0
        for field in ("dbg_drv", "dμg_drv", "dρg_drv"):
            assert np.isfinite(getattr(cache, field)[0]), field

    def test_a_saturated_cell_sits_on_the_dew_curve_and_has_no_state_derivatives(
        self, gas_pvt: SingleRegionPVT
    ) -> None:
        cache = gas_cache(
            gas_pvt, pressure=PRESSURE, vaporized_oil_ratio=3e-5, gas_is_saturated=True
        )
        assert cache.vaporized_oil_gas_ratio[0] == cache.saturated_vaporized_oil_gas_ratio[0]
        assert cache.dew_point_pressure[0] == PRESSURE
        for field in ("dbg_drv", "dμg_drv", "dρg_drv"):
            assert np.isnan(getattr(cache, field)[0]), field

    @pytest.mark.parametrize(
        ("value_field", "derivative_field"),
        [
            ("gas_formation_volume_factor", "dbg_drv"),
            ("gas_viscosity", "dμg_drv"),
            ("gas_density", "dρg_drv"),
        ],
    )
    def test_state_derivatives_match_a_difference_in_rv(
        self, gas_pvt: SingleRegionPVT, value_field: str, derivative_field: str
    ) -> None:
        rv, step = 3e-5, 3e-8

        def value(shift: float) -> float:
            cache = gas_cache(
                gas_pvt,
                pressure=PRESSURE,
                vaporized_oil_ratio=rv + shift,
                gas_is_saturated=False,
            )
            return float(getattr(cache, value_field)[0])

        expected = (value(step) - value(-step)) / (2.0 * step)
        cache = gas_cache(
            gas_pvt, pressure=PRESSURE, vaporized_oil_ratio=rv, gas_is_saturated=False
        )
        assert getattr(cache, derivative_field)[0] == pytest.approx(expected, rel=2e-3, abs=1e-9)


class TestRegimesWithFrozenSaturationPressures:
    """Frozen saturation pressures already decide the regime, so imposing one is refused."""

    def test_imposing_a_regime_together_with_frozen_pressures_is_an_error(
        self, pvt: SingleRegionPVT
    ) -> None:
        with pytest.raises(ValueError, match="freeze_saturation_pressure"):
            compute_pvt_cache(
                np.array([PRESSURE]),
                np.array([TEMPERATURE]),
                np.array([RS_SAT]),
                np.ones(1, dtype=int),
                pvt,  # type: ignore[arg-type]
                freeze_saturation_pressure=True,
                frozen_bubble_point_pressure=np.array([PRESSURE]),
                oil_is_saturated=np.array([True]),
            )


class TestImposedGasRegimeWithoutRv:
    """Undersaturated gas needs its `Rv`; without it the regime cannot be honoured."""

    def test_an_undersaturated_gas_cell_without_rv_is_an_error(self) -> None:
        pvt = SingleRegionPVT(
            oil=build_oil_table(dtype=np.dtype(np.float64)),
            gas=build_gas_table(dtype=np.dtype(np.float64)),
        )
        with pytest.raises(ValueError, match="vaporized_oil_ratio"):
            compute_pvt_cache(
                np.array([PRESSURE]),
                np.array([TEMPERATURE]),
                np.array([0.5 * RS_SAT]),
                np.ones(1, dtype=int),
                pvt,  # type: ignore[arg-type]
                dtype=np.float64,
                gas_is_saturated=np.array([False]),
            )


SALINITY = 35000.0


def water_cache(
    *,
    pressure: float,
    water_is_saturated: bool,
    dissolved_gas: float | None = None,
    with_gas_solubility: bool = True,
) -> PVTCache:
    pvt = SingleRegionPVT(
        oil=build_oil_table(dtype=np.dtype(np.float64)),
        gas=build_gas_table(
            dtype=np.dtype(np.float64), with_solubility_in_water=with_gas_solubility
        ),
        water=build_water_table(dtype=np.dtype(np.float64)),
    )
    return compute_pvt_cache(
        np.array([pressure]),
        np.array([TEMPERATURE]),
        np.array([0.5 * RS_SAT]),
        np.ones(1, dtype=int),
        pvt,  # type: ignore[arg-type]
        salinity=np.array([SALINITY]),
        gas_solubility_in_water=None if dissolved_gas is None else np.array([dissolved_gas]),
        dtype=np.float64,
        water_is_saturated=np.array([water_is_saturated]),
    )


class TestImposedWaterRegime:
    """Saturated water holds `Rsw_sat(P)`; undersaturated water holds the `Rsw` it was given."""

    def test_a_saturated_cell_reads_the_water_at_its_solubility_limit(self) -> None:
        limit = gas_solubility_in_water(PRESSURE)
        saturated = water_cache(pressure=PRESSURE, water_is_saturated=True, dissolved_gas=1.0)
        at_the_limit = water_cache(
            pressure=PRESSURE, water_is_saturated=False, dissolved_gas=limit
        )
        assert saturated.water_formation_volume_factor[0] == pytest.approx(
            at_the_limit.water_formation_volume_factor[0], rel=1e-9
        )
        assert saturated.water_density[0] == pytest.approx(at_the_limit.water_density[0], rel=1e-9)

    def test_a_saturated_cell_has_no_rsw_derivatives_and_an_undersaturated_one_has(self) -> None:
        saturated = water_cache(pressure=PRESSURE, water_is_saturated=True)
        undersaturated = water_cache(
            pressure=PRESSURE, water_is_saturated=False, dissolved_gas=2.0
        )
        assert np.isnan(saturated.dbw_drsw[0]) and np.isnan(saturated.dρw_drsw[0])
        assert np.isfinite(undersaturated.dbw_drsw[0])
        assert np.isfinite(undersaturated.dρw_drsw[0])

    @pytest.mark.parametrize(
        ("value_field", "derivative_field", "state_field"),
        [
            ("water_formation_volume_factor", "dbw_dp", "dbw_drsw"),
            ("water_density", "dρw_dp", "dρw_drsw"),
        ],
    )
    def test_pressure_derivatives_are_total_when_saturated_and_partial_when_not(
        self, value_field: str, derivative_field: str, state_field: str
    ) -> None:
        step = 1e-5 * PRESSURE
        # Both cells hold the solubility limit at `PRESSURE`, so they differ only in how the
        # gas they hold moves with pressure: with the limit, or not at all
        limit = gas_solubility_in_water(PRESSURE)

        def value(shift: float, *, saturated: bool) -> float:
            cache = water_cache(
                pressure=PRESSURE + shift,
                water_is_saturated=saturated,
                dissolved_gas=limit,
            )
            return float(getattr(cache, value_field)[0])

        total = (value(step, saturated=True) - value(-step, saturated=True)) / (2.0 * step)
        partial = (value(step, saturated=False) - value(-step, saturated=False)) / (2.0 * step)
        saturated = water_cache(pressure=PRESSURE, water_is_saturated=True, dissolved_gas=limit)
        undersaturated = water_cache(
            pressure=PRESSURE, water_is_saturated=False, dissolved_gas=limit
        )
        assert getattr(saturated, derivative_field)[0] == pytest.approx(total, rel=1e-5)
        assert getattr(undersaturated, derivative_field)[0] == pytest.approx(partial, rel=1e-5)
        # They differ by the swelling of the extra dissolved gas, `∂/∂Rsw · dRsw_sat/dP`
        assert total - partial == pytest.approx(
            getattr(undersaturated, state_field)[0] * 4e-3, rel=1e-4
        )

    def test_undersaturated_water_without_dissolved_gas_given_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="gas_solubility_in_water"):
            water_cache(pressure=PRESSURE, water_is_saturated=False)

    @pytest.mark.parametrize("saturated", [True, False])
    def test_viscosity_ignores_the_dissolved_gas(self, saturated: bool) -> None:
        dry = water_cache(pressure=PRESSURE, water_is_saturated=saturated, dissolved_gas=0.5)
        wet = water_cache(pressure=PRESSURE, water_is_saturated=saturated, dissolved_gas=9.0)
        assert wet.water_viscosity[0] == dry.water_viscosity[0]
        assert wet.dμw_dp[0] == dry.dμw_dp[0]


class TwoRegionPVT:
    """Region 1 reads compressibility branches, region 2 reads branch tables."""

    def __init__(self) -> None:
        self.regions = {
            1: SingleRegionPVT(oil=build_oil_table(dtype=np.dtype(np.float64))).region(1),
            2: SingleRegionPVT(
                oil=build_oil_table(with_undersaturated_tables=True, dtype=np.dtype(np.float64))
            ).region(2),
        }

    def region(self, pvtnum: int) -> types.SimpleNamespace:
        return self.regions[pvtnum]

    def __getitem__(self, key: int) -> types.SimpleNamespace:
        return self.region(key)


class TestPVTRegionGroups:
    """Grouping the cells once gives the caches the unfiltered search gives, bitwise."""

    PRESSURES = np.array([2500.0, 3125.0, 3700.0, 2900.0, 4100.0, 3300.0])
    REGIONS = np.array([2, 1, 1, 2, 1, 2])

    @pytest.mark.parametrize("regions", [REGIONS, np.ones(6, dtype=int)], ids=["two", "one"])
    def test_every_field_equals_the_search_by_region(self, regions: IntCellArray) -> None:
        pvt = TwoRegionPVT()
        arguments = {
            "pressure": self.PRESSURES,
            "temperature": np.full(6, TEMPERATURE),
            "solution_gas_oil_ratio": np.full(6, 0.6 * RS_SAT),
            "pvt_region": regions,
            "pvt": pvt,
            "dtype": np.float64,
        }
        searched = compute_pvt_cache(**arguments)  # type: ignore[arg-type]
        grouped = compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            pvt_region_groups=group_cells_by_region(saturation_region=regions),
        )
        for field in PVTCache._fields:
            np.testing.assert_array_equal(
                getattr(grouped, field), getattr(searched, field), err_msg=field
            )


class TestSolutionGorCeiling:
    """A saturated cell above its `Rs` ceiling is evaluated as undersaturated oil at the ceiling."""

    @staticmethod
    def evaluate(
        pvt: SingleRegionPVT,
        *,
        solution_gor: FloatArray[OneDimension],
        saturated: list[bool],
        ceiling: FloatArray[OneDimension] | None,
    ) -> PVTCache:
        n_cells = len(solution_gor)
        return compute_pvt_cache(
            np.full(n_cells, PRESSURE),
            np.full(n_cells, TEMPERATURE),
            solution_gor,  # type: ignore[arg-type]
            np.ones(n_cells, dtype=int),
            pvt,  # type: ignore[arg-type]
            dtype=np.float64,
            oil_is_saturated=np.array(saturated),  # type: ignore[arg-type]
            solution_gor_ceiling=ceiling,  # type: ignore[arg-type]
        )

    def test_a_capped_cell_equals_the_cell_evaluated_undersaturated_at_the_ceiling(
        self, pvt: SingleRegionPVT
    ) -> None:
        ceiling = 0.5 * table_rs_sat(pvt)
        rs = np.array([ceiling, ceiling])
        capped = self.evaluate(
            pvt,
            solution_gor=rs,
            saturated=[True, True],
            ceiling=np.array([ceiling, np.inf]),
        )
        undersaturated = self.evaluate(pvt, solution_gor=rs, saturated=[False, True], ceiling=None)
        for field in (*OIL_FIELDS, *OIL_STATE_FIELDS):
            np.testing.assert_array_equal(
                getattr(capped, field)[:1], getattr(undersaturated, field)[:1], err_msg=field
            )
        assert not capped.is_saturated[0]
        assert capped.drs_dp[0] == 0.0

    def test_a_cell_under_its_ceiling_or_without_one_is_left_alone(
        self, pvt: SingleRegionPVT
    ) -> None:
        rs = np.full(2, 0.4 * RS_SAT)
        with_ceiling = self.evaluate(
            pvt,
            solution_gor=rs,
            saturated=[True, True],
            ceiling=np.array([10.0 * RS_SAT, np.inf]),
        )
        without = self.evaluate(pvt, solution_gor=rs, saturated=[True, True], ceiling=None)
        for field in (*OIL_FIELDS, "is_saturated"):
            np.testing.assert_array_equal(
                getattr(with_ceiling, field), getattr(without, field), err_msg=field
            )


class TestDiagnostics:
    """The fields for reporting are left out without changing any the solver reads."""

    @staticmethod
    def evaluate(pvt: SingleRegionPVT, *, out: PVTCache | None, diagnostics: bool | None):
        n_cells = 3
        return compute_pvt_cache(
            np.full(n_cells, PRESSURE),
            np.full(n_cells, TEMPERATURE),
            np.full(n_cells, 0.4 * RS_SAT),
            np.ones(n_cells, dtype=int),
            pvt,  # type: ignore[arg-type]
            dtype=np.float64,
            out=out,
            oil_is_saturated=np.array([True, False, True]),  # type: ignore[arg-type]
            diagnostics=diagnostics,
        )

    def test_a_cache_built_without_them_holds_none_and_the_rest_is_unchanged(
        self, pvt: SingleRegionPVT
    ) -> None:
        from bores.blackoil.caches.pvt import DIAGNOSTIC_FIELDS, make_new_cache

        full = self.evaluate(pvt, out=None, diagnostics=None)
        lean = self.evaluate(
            pvt, out=make_new_cache(3, dtype=np.float64, diagnostics=False), diagnostics=None
        )
        for name in DIAGNOSTIC_FIELDS:
            assert getattr(lean, name) is None, name
            assert getattr(full, name) is not None, name
        for name in full._fields:
            if name not in DIAGNOSTIC_FIELDS:
                np.testing.assert_array_equal(
                    getattr(lean, name), getattr(full, name), err_msg=name
                )

    def test_turning_them_off_for_a_cache_that_has_them_leaves_them_unevaluated(
        self, pvt: SingleRegionPVT
    ) -> None:
        cache = self.evaluate(pvt, out=None, diagnostics=False)
        assert np.isnan(cache.oil_compressibility).all()  # type: ignore[arg-type]
        assert np.isfinite(cache.oil_formation_volume_factor).all()

    def test_asking_for_them_of_a_cache_without_them_is_refused(
        self, pvt: SingleRegionPVT
    ) -> None:
        from bores.blackoil.caches.pvt import make_new_cache

        with pytest.raises(ValueError, match="diagnostics"):
            self.evaluate(
                pvt, out=make_new_cache(3, dtype=np.float64, diagnostics=False), diagnostics=True
            )


class TestSwitchingOnlyEvaluation:
    """What the variable switching reads is the same with and without the rest of the cache."""

    KEPT = (
        "oil_formation_volume_factor",
        "saturated_solution_gas_oil_ratio",
        "gas_formation_volume_factor",
        "saturated_vaporized_oil_gas_ratio",
        "water_formation_volume_factor",
        "water_gas_solubility_ratio",
    )
    SKIPPED = (
        "oil_viscosity",
        "oil_density",
        "dbo_dp",
        "drs_dp",
        "solution_gas_oil_ratio",
        "gas_viscosity",
        "gas_density",
        "dbg_dp",
        "drv_dp",
        "water_viscosity",
        "dbw_dp",
    )

    @staticmethod
    def build(*, switching_only: bool, ceilings: bool) -> PVTCache:
        pvt = SingleRegionPVT(
            oil=build_oil_table(dtype=np.dtype(np.float64)),
            gas=build_gas_table(dtype=np.dtype(np.float64)),
            water=build_water_table(dtype=np.dtype(np.float64)),
        )
        pressures = np.array([PRESSURE, 1.2 * PRESSURE, PRESSURE, 0.8 * PRESSURE])
        n_cells = len(pressures)
        saturated = np.array([True, False, True, False])
        extra = {}
        if ceilings:
            # The first saturated oil cell and the first saturated gas cell are held below their curves
            extra = {
                "solution_gor_ceiling": np.array([0.3 * RS_SAT, np.inf, np.inf, np.inf]),
                "vaporized_oil_ratio_ceiling": np.array([1e-6, np.inf, np.inf, np.inf]),
            }
        return compute_pvt_cache(
            pressures,
            np.full(n_cells, TEMPERATURE),
            np.array([0.5 * RS_SAT, 0.5 * RS_SAT, 1.5 * RS_SAT, 0.5 * RS_SAT]),
            np.ones(n_cells, dtype=int),
            pvt,  # type: ignore[arg-type]
            salinity=np.full(n_cells, SALINITY),
            gas_solubility_in_water=np.full(n_cells, 2.0),
            vaporized_oil_ratio=np.full(n_cells, 3e-5),
            dtype=np.float64,
            oil_is_saturated=saturated,
            gas_is_saturated=saturated,
            water_is_saturated=saturated,
            switching_only=switching_only,
            **extra,  # type: ignore[arg-type]
        )

    @pytest.mark.parametrize("ceilings", [False, True], ids=["no_ceilings", "ceilings"])
    def test_the_fields_the_switching_reads_equal_those_of_a_full_evaluation(
        self, ceilings: bool
    ) -> None:
        full = self.build(switching_only=False, ceilings=ceilings)
        cheap = self.build(switching_only=True, ceilings=ceilings)
        for field in self.KEPT:
            np.testing.assert_array_equal(getattr(cheap, field), getattr(full, field), field)

    def test_the_rest_of_the_cache_is_left_unset_so_that_a_read_of_it_shows(self) -> None:
        full = self.build(switching_only=False, ceilings=False)
        cheap = self.build(switching_only=True, ceilings=False)
        for field in self.SKIPPED:
            assert not np.all(np.isnan(getattr(full, field))), field
            assert np.all(np.isnan(getattr(cheap, field))), field


class MixedRegionPVT:
    """Region 1 has fused tables, region 2 an oil on its compressibility branch, which has none."""

    def __init__(self) -> None:
        double = np.dtype(np.float64)
        self.regions = {
            1: SingleRegionPVT(oil=build_oil_table(with_undersaturated_tables=True, dtype=double)),
            2: SingleRegionPVT(oil=build_oil_table(dtype=double)),
        }

    def __getitem__(self, key: int) -> types.SimpleNamespace:
        return self.regions[key].region(key)


class TestFusedEvaluation:
    """
    The compiled evaluation of a phase gives, bit for bit, what the general path gives.

    The general path is the one a cache that holds diagnostics takes, the compiled one the cache
    the solver builds without them. Cells sit on and off the table's knots, inside and outside
    them, in both regimes, so that every branch of the kernels is read.
    """

    PRESSURES = np.array([
        500.0,
        250.0,
        3000.0,
        6000.0,
        8000.0,
        3125.0,
        1500.0,
        4800.0,
        5500.0,
        900.0,
    ])
    TEMPERATURES = np.array([200.0, 100.0, 250.0, 300.0, 225.0, 150.0, 175.0, 200.0, 260.0, 225.0])
    SOLUTION_GORS = np.array([80.0, 140.0, 10.0, 900.0, 400.0, 20.0, 500.0, 60.0, 800.0, 300.0])
    VAPORIZED_OIL_RATIOS = np.array([
        1.25e-5,
        0.0,
        2e-4,
        3e-5,
        1e-5,
        5e-5,
        7.5e-5,
        1e-4,
        2.5e-5,
        6e-6,
    ])
    OIL_REGIME = np.array([True, False, True, False, False, True, False, False, True, False])
    N_CELLS = len(PRESSURES)

    LIVE = "live"
    FLAT = "flat"
    DECK_FLAT = "deck_flat"

    @staticmethod
    def build_tables(kind: str) -> SingleRegionPVT:
        double = np.dtype(np.float64)
        if kind == TestFusedEvaluation.LIVE:
            return SingleRegionPVT(
                oil=build_oil_table(with_undersaturated_tables=True, dtype=double),
                gas=build_gas_table(dtype=double),
                water=build_constant_salinity_water_table(double),
            )
        return SingleRegionPVT(
            oil=build_deck_dead_oil_table(double)
            if kind == TestFusedEvaluation.DECK_FLAT
            else build_dead_oil_table(double),
            gas=build_dry_gas_table(double),
            water=build_constant_salinity_water_table(double),
        )

    def arguments(self, pvt: object, **overrides: object) -> dict[str, object]:
        arguments = {
            "pressure": self.PRESSURES.copy(),
            "temperature": self.TEMPERATURES.copy(),
            "solution_gas_oil_ratio": self.SOLUTION_GORS.copy(),
            "vaporized_oil_ratio": self.VAPORIZED_OIL_RATIOS.copy(),
            "pvt_region": np.ones(self.N_CELLS, dtype=int),
            "pvt": pvt,
            "dtype": np.float64,
            "oil_is_saturated": self.OIL_REGIME.copy(),
            "gas_is_saturated": ~self.OIL_REGIME,
            "water_is_saturated": self.OIL_REGIME.copy(),
        }
        arguments.update(overrides)
        return arguments

    def assert_equal_to_general_path(
        self, arguments: dict[str, object], *, expect_finite: tuple[str, ...] = ()
    ) -> PVTCache:
        n_cells = len(arguments["pressure"])  # type: ignore[arg-type]
        general = compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            out=make_new_cache(n_cells, dtype=np.float64, diagnostics=True),
            diagnostics=True,
        )
        fused = compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            out=make_new_cache(n_cells, dtype=np.float64, diagnostics=False),
        )
        for field in PVTCache._fields:
            produced = getattr(fused, field)
            if produced is not None:
                np.testing.assert_array_equal(produced, getattr(general, field), err_msg=field)
        # A kernel that wrote nothing would leave the `NaN` the cache starts with
        for field in expect_finite:
            assert np.all(np.isfinite(getattr(fused, field))), field
        return fused

    @pytest.mark.parametrize("kind", [LIVE, FLAT, DECK_FLAT])
    def test_the_tables_of_every_phase_have_a_fused_form(self, kind: str) -> None:
        tables = self.build_tables(kind).region(1).tables
        for table in (tables.oil, tables.gas, tables.water):
            assert table.get_fused_tables() is not None

    @pytest.mark.parametrize("kind", [LIVE, FLAT, DECK_FLAT])
    @pytest.mark.parametrize("ceilings", [False, True], ids=["no_ceilings", "ceilings"])
    @pytest.mark.parametrize("switching_only", [False, True], ids=["full", "switching_only"])
    def test_every_field_equals_the_general_path(
        self, kind: str, ceilings: bool, switching_only: bool
    ) -> None:
        extra: dict[str, object] = {"switching_only": switching_only}
        if ceilings:
            index = np.arange(self.N_CELLS)
            extra["solution_gor_ceiling"] = np.where(index % 3 == 0, 50.0, np.inf)
            extra["vaporized_oil_ratio_ceiling"] = np.where(index % 2 == 0, 1e-5, np.inf)
        fused = self.assert_equal_to_general_path(
            self.arguments(self.build_tables(kind), **extra),
            expect_finite=(
                "oil_formation_volume_factor",
                "gas_formation_volume_factor",
                "water_formation_volume_factor",
            )
            + (
                ()
                if switching_only
                else ("oil_viscosity", "oil_density", "gas_viscosity", "gas_density", "dbo_dp")
            ),
        )
        assert fused.oil_compressibility is None

    def test_a_dry_gas_without_rv_has_no_state_derivatives(self) -> None:
        self.assert_equal_to_general_path(
            self.arguments(self.build_tables(self.FLAT), vaporized_oil_ratio=None),
            expect_finite=("gas_density", "dbg_dp"),
        )

    def test_a_nan_pressure_gives_nan_in_that_cell_only(self) -> None:
        pressure = self.PRESSURES.copy()
        pressure[3] = np.nan
        fused = self.assert_equal_to_general_path(
            self.arguments(self.build_tables(self.LIVE), pressure=pressure)
        )
        others = np.arange(self.N_CELLS) != 3
        for field in ("oil_formation_volume_factor", "gas_density", "water_viscosity"):
            values = getattr(fused, field)
            assert np.isnan(values[3]), field
            assert np.all(np.isfinite(values[others])), field

    def test_cells_in_two_regions_equal_the_general_path_by_group_and_by_search(self) -> None:
        regions = np.array([2, 1, 1, 2, 1, 2, 2, 1, 1, 2])
        live = self.build_tables(self.LIVE)
        flat = self.build_tables(self.FLAT)

        class Regions:
            def __getitem__(self, key: int) -> types.SimpleNamespace:
                return (live if key == 1 else flat).region(key)

        for groups in (None, group_cells_by_region(saturation_region=regions)):
            extra = {} if groups is None else {"pvt_region_groups": groups}
            self.assert_equal_to_general_path(
                self.arguments(Regions(), pvt_region=regions, **extra),
                expect_finite=("oil_formation_volume_factor", "gas_density", "water_density"),
            )

    def test_a_region_with_fused_tables_beside_one_without_equals_the_general_path(self) -> None:
        regions = np.array([2, 1, 1, 2, 1, 2, 2, 1, 1, 2])
        self.assert_equal_to_general_path(
            {
                **self.arguments(MixedRegionPVT(), pvt_region=regions),
                "vaporized_oil_ratio": None,
                "gas_is_saturated": None,
                "water_is_saturated": None,
            },
            expect_finite=("oil_formation_volume_factor", "oil_viscosity"),
        )

    @pytest.mark.parametrize("kind", [LIVE, FLAT, DECK_FLAT])
    def test_a_nan_rs_or_rv_gives_nan_derivatives_as_the_query_does(self, kind: str) -> None:
        rs = self.SOLUTION_GORS.copy()
        rv = self.VAPORIZED_OIL_RATIOS.copy()
        rs[1] = rs[4] = np.nan
        rv[2] = rv[3] = np.nan
        self.assert_equal_to_general_path(
            self.arguments(
                self.build_tables(kind), solution_gas_oil_ratio=rs, vaporized_oil_ratio=rv
            )
        )

    def test_a_dead_oil_from_a_deck_fills_its_ratio_fields_like_the_general_path(self) -> None:
        fused = self.assert_equal_to_general_path(
            self.arguments(self.build_tables(self.DECK_FLAT)),
            expect_finite=("saturated_solution_gas_oil_ratio", "solution_gas_oil_ratio", "drs_dp"),
        )
        assert np.all(fused.saturated_solution_gas_oil_ratio == 0.0)


class TestSaturatedDensityBetweenKnots:
    """A saturated density is the one the cell's own `Rs` or `Rv` and `B` give, off the knots too."""

    PRESSURES = np.array([1111.0, 3125.0, 4777.0])
    TEMPERATURES = np.array([173.0, 225.0, 241.0])

    def test_the_oil_density_follows_its_rs_and_bo(self) -> None:
        table = build_oil_table(with_undersaturated_tables=True, dtype=np.dtype(np.float64))
        rs = np.asarray(table.query("solution_gor", self.PRESSURES, self.TEMPERATURES))
        bo = np.asarray(table.query("formation_volume_factor", self.PRESSURES, self.TEMPERATURES))
        expected = (53.0 + rs * 0.0494 / table._stb_to_volume) / bo
        density = table.density(
            self.PRESSURES,
            self.TEMPERATURES,
            solution_gor=rs,
            saturated=np.ones(3, dtype=bool),
        )
        np.testing.assert_allclose(density, expected, rtol=1e-12)

    def test_the_gas_density_follows_its_rv_and_bg(self) -> None:
        table = build_gas_table(dtype=np.dtype(np.float64))
        rv = np.asarray(table.query("vaporized_oil_gas_ratio", self.PRESSURES, self.TEMPERATURES))
        bg = np.asarray(table.query("formation_volume_factor", self.PRESSURES, self.TEMPERATURES))
        expected = (0.0494 + rv * 53.0 * table._stb_to_volume) / bg
        density = table.density(
            self.PRESSURES,
            self.TEMPERATURES,
            vaporized_oil_ratio=rv,
            saturated=np.ones(3, dtype=bool),
        )
        np.testing.assert_allclose(density, expected, rtol=1e-12)

    def test_the_slope_along_the_curve_matches_a_difference_of_the_density(self) -> None:
        table = build_oil_table(with_undersaturated_tables=True, dtype=np.dtype(np.float64))
        step = 1.0
        rs = np.asarray(table.query("solution_gor", self.PRESSURES, self.TEMPERATURES))
        saturated = np.ones(3, dtype=bool)
        slope = table.dρ_dp(
            self.PRESSURES, self.TEMPERATURES, solution_gor=rs, saturated=saturated
        )
        above = table.density(
            self.PRESSURES + step, self.TEMPERATURES, solution_gor=rs, saturated=saturated
        )
        below = table.density(
            self.PRESSURES - step, self.TEMPERATURES, solution_gor=rs, saturated=saturated
        )
        np.testing.assert_allclose(slope, (above - below) / (2 * step), rtol=1e-5)


class TestOutsideTheTable:
    """Cells beyond the pressure knots are said once per table, as the tables hold their ends."""

    def test_cells_beyond_the_pressure_knots_are_logged_once_per_table(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        double = np.dtype(np.float64)
        pvt = SingleRegionPVT(
            oil=build_oil_table(with_undersaturated_tables=True, dtype=double),
            gas=build_gas_table(dtype=double),
        )
        pressure = np.array([3000.0, 9000.0, 100.0, 4000.0])
        arguments = {
            "pressure": pressure,
            "temperature": np.full(4, TEMPERATURE),
            "solution_gas_oil_ratio": np.full(4, 0.5 * RS_SAT),
            "pvt_region": np.ones(4, dtype=int),
            "pvt": pvt,
            "dtype": np.float64,
            "vaporized_oil_ratio": np.full(4, 3e-5),
            "oil_is_saturated": np.zeros(4, dtype=bool),
            "gas_is_saturated": np.zeros(4, dtype=bool),
            "out": make_new_cache(4, dtype=np.float64, diagnostics=False),
        }
        with caplog.at_level("WARNING", logger="bores.blackoil.pvt.tables"):
            compute_pvt_cache(**arguments)  # type: ignore[arg-type]
            compute_pvt_cache(**arguments)  # type: ignore[arg-type]
        messages = [record.getMessage() for record in caplog.records]
        # One for the oil and one for the gas, however often the cache is evaluated
        assert len(messages) == 2
        assert all(message.startswith("2 cell(s)") for message in messages)

    def test_cells_inside_the_knots_say_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        double = np.dtype(np.float64)
        pvt = SingleRegionPVT(oil=build_dead_oil_table(double))
        with caplog.at_level("WARNING", logger="bores.blackoil.pvt.tables"):
            compute_pvt_cache(
                pressure=np.array([1500.0, 3000.0]),
                temperature=np.full(2, TEMPERATURE),
                solution_gas_oil_ratio=np.full(2, 100.0),
                pvt_region=np.ones(2, dtype=int),
                pvt=pvt,  # type: ignore[arg-type]
                dtype=np.float64,
                oil_is_saturated=np.zeros(2, dtype=bool),
                out=make_new_cache(2, dtype=np.float64, diagnostics=False),
            )
        assert caplog.records == []


class TestFusedGasWater:
    """A dry gas and the water that holds it are read together, and equal the general path."""

    PRESSURES = np.array([
        500.0,
        250.0,
        3000.0,
        6000.0,
        8000.0,
        3125.0,
        1500.0,
        4800.0,
        900.0,
        np.nan,
    ])
    TEMPERATURES = np.array([200.0, 100.0, 250.0, 300.0, 225.0, 150.0, 175.0, 200.0, 225.0, 200.0])
    SOLUBILITIES = np.array([10.0, 12.0, 8.0, 30.0, 25.0, 9.0, 14.0, 18.0, 11.0, 15.0])
    REGIME = np.array([True, False, True, False, False, True, False, True, False, True])

    @staticmethod
    def build_pvt(*, with_vaporized_water: bool = True) -> SingleRegionPVT:
        double = np.dtype(np.float64)
        return SingleRegionPVT(
            gas=build_dry_gas_in_water_table(double, with_vaporized_water=with_vaporized_water),
            water=build_swelling_water_table(double),
        )

    def arguments(self, **overrides: object) -> dict[str, object]:
        count = len(self.PRESSURES)
        arguments: dict[str, object] = {
            "pressure": self.PRESSURES.copy(),
            "temperature": self.TEMPERATURES.copy(),
            "solution_gas_oil_ratio": np.zeros(count),
            "pvt_region": np.ones(count, dtype=int),
            "pvt": self.build_pvt(),
            "dtype": np.float64,
            "oil_is_saturated": np.ones(count, dtype=bool),
            "gas_is_saturated": np.ones(count, dtype=bool),
            "water_is_saturated": self.REGIME.copy(),
            "gas_solubility_in_water": self.SOLUBILITIES.copy(),
        }
        arguments.update(overrides)
        return arguments

    def test_the_pair_has_a_fused_form(self) -> None:
        tables = self.build_pvt().region(1).tables
        assert tables.gas.get_fused_gas_water_tables(tables.water) is not None

    @pytest.mark.parametrize("with_vaporized_water", [True, False], ids=["rvw", "no_rvw"])
    @pytest.mark.parametrize("switching_only", [False, True], ids=["full", "switching_only"])
    def test_every_field_equals_the_general_path(
        self, switching_only: bool, with_vaporized_water: bool
    ) -> None:
        arguments = self.arguments(
            switching_only=switching_only,
            pvt=self.build_pvt(with_vaporized_water=with_vaporized_water),
        )
        count = len(self.PRESSURES)
        general = compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            out=make_new_cache(count, dtype=np.float64, diagnostics=True),
            diagnostics=True,
        )
        fused = compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            out=make_new_cache(count, dtype=np.float64, diagnostics=False),
        )
        for field in PVTCache._fields:
            produced = getattr(fused, field)
            if produced is not None:
                np.testing.assert_array_equal(produced, getattr(general, field), err_msg=field)
        # A kernel that wrote nothing would leave the `NaN` the cache starts with, so what a
        # healthy cell has is read back
        healthy = np.isfinite(self.PRESSURES)
        for field in ("water_formation_volume_factor", "gas_formation_volume_factor"):
            assert np.all(np.isfinite(getattr(fused, field)[healthy])), field

    def test_the_kernel_runs_once_for_both_phases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import bores.blackoil.caches.pvt as module

        calls: list[int] = []
        original = module.evaluate_gas_water

        def spy(**keywords: object) -> int:
            calls.append(1)
            return original(**keywords)  # type: ignore[arg-type]

        monkeypatch.setattr(module, "evaluate_gas_water", spy)
        arguments = self.arguments()
        compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            out=make_new_cache(len(self.PRESSURES), dtype=np.float64, diagnostics=False),
        )
        assert calls == [1]

    def test_a_pair_without_the_water_solubility_given_takes_the_general_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import bores.blackoil.caches.pvt as module

        calls: list[int] = []
        monkeypatch.setattr(module, "evaluate_gas_water", lambda **keywords: calls.append(1))
        count = len(self.PRESSURES)
        arguments = self.arguments(
            gas_solubility_in_water=None, water_is_saturated=np.ones(count, dtype=bool)
        )
        compute_pvt_cache(
            **arguments,  # type: ignore[arg-type]
            out=make_new_cache(count, dtype=np.float64, diagnostics=False),
        )
        assert calls == []
