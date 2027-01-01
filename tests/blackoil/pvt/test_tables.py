"""Tests for `bores.blackoil.pvt.tables`."""

import typing
import warnings
from collections.abc import Callable, Iterator

import numpy as np
import pytest

from bores.blackoil.pvt.data import PVTData
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.pvt.tables import PVTTable, broadcast_query_arrays, check_physical_consistency
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.types import FloatArray, FluidPhase, Number, OneDimension, UnitSystem
from tests.blackoil.pvt import synthetic_tables as synthetic
from tests.blackoil.pvt.synthetic_tables import (
    RS_AXIS,
    RV_AXIS,
    bubble_point,
    build_gas_table,
    build_oil_table,
    dew_point,
)

# States at the middle of a table interval, so a reference difference never straddles a knot


KG_PER_M3_PER_LBM_PER_FT3 = 16.018463


def gas_data(density: Number, unit_system: UnitSystem) -> PVTData:
    return PVTData(
        phase=FluidPhase.GAS,
        pressures=np.array([1000.0, 2000.0]),
        temperatures=np.array([100.0, 200.0]),
        density_table=np.full((2, 2), density),
        dtype=np.float64,
        unit_system=unit_system,
    )


RELATIVE_STEP = 1e-5

TOLERANCE = 1e-6

TEMPERATURES = [200.0, 173.0]
"""A temperature node of the synthetic tables and one between nodes."""


@pytest.fixture
def five_temperatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cubic interpolation needs at least four temperature nodes."""
    monkeypatch.setattr(synthetic, "TEMPERATURES", np.linspace(150.0, 250.0, 5))


def central_difference(function: Callable[..., typing.Any], pressure: Number) -> Number:
    step = pressure * RELATIVE_STEP
    return (function(pressure + step) - function(pressure - step)) / (2.0 * step)


def assert_derivative_matches(
    derivative: Callable[..., typing.Any],
    value: Callable[..., typing.Any],
    pressures: FloatArray[OneDimension],
) -> None:
    for pressure in pressures:
        expected = float(central_difference(value, pressure))
        actual = float(derivative(pressure))
        assert actual == pytest.approx(expected, rel=TOLERANCE, abs=1e-12), (
            f"at pressure {pressure:.1f}"
        )


def resample(table: PVTTable, method: str, pvt_extrapolation: str = "linear") -> PVTTable:
    return PVTTable(
        table._data,
        interpolation_method=method,
        pvt=table._pvt,
        validate=False,
        pvt_extrapolation=pvt_extrapolation,
    )


PRESSURES = np.array([4700.0, 200.0, 3456.0, 10000.0, 4000.0])

RS_UNDERSATURATED = np.array([RS_AXIS[2] + 30.0, RS_AXIS[4] + 30.0, RS_AXIS[6] + 30.0])

RV_UNDERSATURATED = np.array([RV_AXIS[1] + 6e-6, RV_AXIS[3] + 6e-6, RV_AXIS[5] + 6e-6])

TEMPERATURE = 200.0


def _reference(
    value: Callable[..., typing.Any], state: FloatArray[OneDimension], step: Number
) -> FloatArray[OneDimension]:
    """Central difference of the table's own value function, with the saturation pressure following the state."""
    return (value(state + step) - value(state - step)) / (2.0 * step)


@pytest.fixture(params=[False, True], ids=["formula", "undersaturated-tables"])
def oil(request: pytest.FixtureRequest) -> PVTTable:
    return build_oil_table(with_undersaturated_tables=request.param, dtype=np.dtype("float64"))


@pytest.fixture
def gas() -> PVTTable:
    return build_gas_table(dtype=np.dtype("float64"))


class TestCheckPhysicalConsistency:
    """`check_physical_consistency` flags gas densities no gas can reach."""

    def test_dense_co2_in_field_units_is_not_reported(self) -> None:
        """CO2 at 440 bar and 32 C is about 1000 kg/m3, which is 62 lbm/ft3."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_physical_consistency(gas_data(62.0, UnitSystem.FIELD))

    def test_dense_co2_in_metric_units_is_not_reported(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_physical_consistency(
                gas_data(62.0 * KG_PER_M3_PER_LBM_PER_FT3, UnitSystem.METRIC)
            )

    def test_a_density_no_gas_reaches_is_reported(self) -> None:
        with pytest.warns(UserWarning, match="Gas density table"):
            check_physical_consistency(gas_data(90.0, UnitSystem.FIELD))

    def test_a_field_table_read_as_metric_is_reported(self) -> None:
        """Natural gas at about 14 lbm/ft3 is 224 kg/m3, so the same number in the wrong unit is caught."""
        with pytest.warns(UserWarning, match="Gas density table"):
            check_physical_consistency(gas_data(224.0, UnitSystem.FIELD))


class TestPressureDerivatives:
    """Every pressure derivative equals a finite difference of its value function."""

    @pytest.fixture(autouse=True)
    def without_warnings(self) -> Iterator[None]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield

    @pytest.mark.parametrize("method", ["linear", "cubic"])
    @pytest.mark.parametrize("with_undersaturated_tables", [False, True])
    @pytest.mark.parametrize("solution_gor", [200.0, 300.0])
    @pytest.mark.parametrize("temperature", TEMPERATURES)
    def test_oil_pressure_derivatives_match_finite_differences(
        self,
        five_temperatures: None,
        method: str,
        with_undersaturated_tables: bool,
        solution_gor: Number,
        temperature: Number,
    ) -> None:
        oil = resample(synthetic.build_oil_table(with_undersaturated_tables), method)
        bubble_point = float(
            oil.bubble_point_pressure(temperature=temperature, solution_gor=solution_gor)
        )
        state = {"solution_gor": solution_gor, "bubble_point_pressure": bubble_point}
        saturated = np.linspace(0.4 * bubble_point, 0.95 * bubble_point, 6)
        undersaturated = np.linspace(1.05 * bubble_point, 1.3 * bubble_point, 6)
        for pressures in (saturated, undersaturated):
            assert_derivative_matches(
                lambda p: oil.db_dp(p, temperature, **state),
                lambda p: oil.formation_volume_factor(p, temperature, **state),
                pressures,
            )
            assert_derivative_matches(
                lambda p: oil.dμ_dp(p, temperature, **state),
                lambda p: oil.viscosity(p, temperature, **state),
                pressures,
            )
            assert_derivative_matches(
                lambda p: oil.dρ_dp(p, temperature, **state),
                lambda p: oil.density(p, temperature, **state),
                pressures,
            )
        assert_derivative_matches(
            lambda p: oil.drs_dp(p, temperature, **state),
            lambda p: oil.solution_gas_to_oil_ratio(p, temperature, **state),
            saturated,
        )

    @pytest.mark.parametrize("method", ["linear", "cubic"])
    @pytest.mark.parametrize("vaporized_oil_ratio", [2e-5, 6e-5])
    @pytest.mark.parametrize("temperature", TEMPERATURES)
    def test_gas_pressure_derivatives_match_finite_differences(
        self,
        five_temperatures: None,
        method: str,
        vaporized_oil_ratio: Number,
        temperature: Number,
    ) -> None:
        gas = resample(synthetic.build_gas_table(), method)
        dew_point = float(
            gas.dew_point_pressure(
                temperature=temperature, vaporized_oil_ratio=vaporized_oil_ratio
            )
        )
        state = {"vaporized_oil_ratio": vaporized_oil_ratio, "bubble_point_pressure": dew_point}
        # Off the table's knots, where the slopes jump
        for pressures in (
            1.01 * np.linspace(0.4 * dew_point, 0.95 * dew_point, 6),
            1.01 * np.linspace(1.05 * dew_point, 1.5 * dew_point, 6),
        ):
            assert_derivative_matches(
                lambda p: gas.db_dp(p, temperature, **state),
                lambda p: gas.formation_volume_factor(p, temperature, **state),
                pressures,
            )
            assert_derivative_matches(
                lambda p: gas.dμ_dp(p, temperature, **state),
                lambda p: gas.viscosity(p, temperature, **state),
                pressures,
            )
            assert_derivative_matches(
                lambda p: gas.dρ_dp(p, temperature, **state),
                lambda p: gas.density(p, temperature, **state),
                pressures,
            )


class TestBroadcastQueryArrays:
    """Query arrays are paired, broadcast or gridded by shape."""

    def test_inputs_of_the_same_shape_are_paired_element_by_element(self) -> None:
        temperatures = np.array([200.0, 210.0, 220.0, 230.0, 240.0])
        pressure, temperature = broadcast_query_arrays(
            pressure=PRESSURES, temperature=temperatures
        )
        assert pressure.shape == temperature.shape == (5,)
        np.testing.assert_array_equal(pressure, PRESSURES)
        np.testing.assert_array_equal(temperature, temperatures)

    def test_a_scalar_is_broadcast_against_an_array(self) -> None:
        pressure, temperature = broadcast_query_arrays(pressure=PRESSURES, temperature=200.0)
        assert pressure.shape == temperature.shape == (5,)
        np.testing.assert_array_equal(temperature, np.full(5, 200.0))

    def test_a_column_and_a_row_give_a_grid(self) -> None:
        pressure, temperature = broadcast_query_arrays(
            pressure=PRESSURES[:, None], temperature=np.array([200.0, 400.0, 600.0])[None, :]
        )
        assert pressure.shape == temperature.shape == (5, 3)
        assert temperature[2, 1] == pytest.approx(400.0)
        assert pressure[2, 1] == pytest.approx(3456.0)

    def test_the_order_of_the_inputs_is_kept(self) -> None:
        first, second, third = broadcast_query_arrays(a=1.0, b=np.array([1.0, 2.0]), c=3.0)
        assert (first[0], second[0], third[0]) == pytest.approx((1.0, 1.0, 3.0))

    def test_unpairable_shapes_raise_a_clear_error(self) -> None:
        """The reported case: 5 pressures with 3 temperatures."""
        with pytest.raises(ValidationError) as error:
            broadcast_query_arrays(pressure=PRESSURES, temperature=np.array([200.0, 400.0, 600.0]))
        message = str(error.value)
        assert "pressure (5,)" in message
        assert "temperature (3,)" in message
        assert "pressure[:, None]" in message
        assert "temperature[None, :]" in message

    def test_the_error_names_every_input(self) -> None:
        with pytest.raises(
            ValidationError, match=r"pressure \(5,\), temperature \(5,\), salinity \(3,\)"
        ):
            broadcast_query_arrays(pressure=PRESSURES, temperature=PRESSURES, salinity=np.ones(3))


class TestOil:
    def _undersaturated_pressure(self) -> FloatArray[OneDimension]:
        return bubble_point(RS_UNDERSATURATED, TEMPERATURE) + 800.0

    def test_formation_volume_factor_derivative_matches_the_value_function(
        self, oil: PVTTable
    ) -> None:
        pressure = self._undersaturated_pressure()
        temperature = np.full(3, TEMPERATURE)
        expected = _reference(
            lambda rs: np.asarray(
                oil.formation_volume_factor(pressure, temperature, solution_gor=rs)
            ),
            RS_UNDERSATURATED,
            1e-4,
        )
        np.testing.assert_allclose(
            oil.db_drs(pressure, temperature, RS_UNDERSATURATED), expected, rtol=1e-4
        )

    def test_viscosity_derivative_matches_the_value_function(self, oil: PVTTable) -> None:
        pressure = self._undersaturated_pressure()
        temperature = np.full(3, TEMPERATURE)
        expected = _reference(
            lambda rs: np.asarray(oil.viscosity(pressure, temperature, solution_gor=rs)),
            RS_UNDERSATURATED,
            1e-4,
        )
        np.testing.assert_allclose(
            oil.dμ_drs(pressure, temperature, RS_UNDERSATURATED), expected, rtol=1e-4
        )

    def test_density_derivative_matches_the_value_function(self, oil: PVTTable) -> None:
        """The density depends on `Rs` directly and through `Bo`: `(rho_sto + Rs * rho_gas / f) / Bo`."""
        pressure = self._undersaturated_pressure()
        temperature = np.full(3, TEMPERATURE)
        expected = _reference(
            lambda rs: np.asarray(oil.density(pressure, temperature, solution_gor=rs)),
            RS_UNDERSATURATED,
            1e-4,
        )
        derivative = np.asarray(oil.dρ_drs(pressure, temperature, RS_UNDERSATURATED))
        assert (np.abs(derivative) > 0.0).all()
        np.testing.assert_allclose(derivative, expected, rtol=1e-4)

    def test_saturated_cells_have_no_derivative(self, oil: PVTTable) -> None:
        rs = RS_UNDERSATURATED
        pressure = bubble_point(rs, TEMPERATURE) - 50.0  # below the bubble point
        derivative = np.asarray(oil.db_drs(pressure, np.full(3, TEMPERATURE), rs))
        assert np.isnan(derivative).all()

    def test_just_undersaturated_cell_uses_a_one_sided_step(self, oil: PVTTable) -> None:
        """A forward step would cross the bubble point, so the derivative is taken backwards."""
        rs = np.array([RS_AXIS[4] + 30.0])
        pressure = bubble_point(rs, TEMPERATURE) + 1e-3
        temperature = np.full(1, TEMPERATURE)

        def fvf(state: FloatArray[OneDimension]) -> Number:
            return float(
                np.asarray(oil.formation_volume_factor(pressure, temperature, solution_gor=state))
            )

        step = 1e-4
        backward = (fvf(rs) - fvf(rs - step)) / step
        derivative = float(np.asarray(oil.db_drs(pressure, temperature, rs)))
        assert np.isfinite(derivative)
        assert derivative == pytest.approx(backward, rel=1e-3)

    def test_multidimensional_inputs_keep_their_shape(self, oil: PVTTable) -> None:
        pressure = np.broadcast_to(self._undersaturated_pressure()[:, None], (3, 2))
        state = np.broadcast_to(RS_UNDERSATURATED[:, None], (3, 2))
        derivative = np.asarray(oil.db_drs(pressure, np.full((3, 2), TEMPERATURE), state))
        assert derivative.shape == (3, 2)
        np.testing.assert_allclose(derivative[:, 0], derivative[:, 1])

    def test_scalar_inputs_give_a_scalar(self, oil: PVTTable) -> None:
        pressure = float(self._undersaturated_pressure()[0])
        assert np.ndim(oil.db_drs(pressure, TEMPERATURE, float(RS_UNDERSATURATED[0]))) == 0

    def test_other_phases_have_no_oil_derivatives(self, gas: PVTTable) -> None:
        assert gas.db_drs(3000.0, TEMPERATURE, 200.0) is None
        assert gas.dμ_drs(3000.0, TEMPERATURE, 200.0) is None
        assert gas.dρ_drs(3000.0, TEMPERATURE, 200.0) is None


class TestGas:
    def _undersaturated_pressure(self) -> FloatArray[OneDimension]:
        return dew_point(RV_UNDERSATURATED, TEMPERATURE) + 1500.0

    def test_formation_volume_factor_derivative_matches_the_value_function(
        self, gas: PVTTable
    ) -> None:
        pressure = self._undersaturated_pressure()
        temperature = np.full(3, TEMPERATURE)
        expected = _reference(
            lambda rv: np.asarray(
                gas.formation_volume_factor(pressure, temperature, vaporized_oil_ratio=rv)
            ),
            RV_UNDERSATURATED,
            1e-8,
        )
        np.testing.assert_allclose(
            gas.db_drv(pressure, temperature, RV_UNDERSATURATED), expected, rtol=1e-4
        )

    def test_viscosity_derivative_matches_the_value_function(self, gas: PVTTable) -> None:
        pressure = self._undersaturated_pressure()
        temperature = np.full(3, TEMPERATURE)
        expected = _reference(
            lambda rv: np.asarray(gas.viscosity(pressure, temperature, vaporized_oil_ratio=rv)),
            RV_UNDERSATURATED,
            1e-8,
        )
        np.testing.assert_allclose(
            gas.dμ_drv(pressure, temperature, RV_UNDERSATURATED), expected, rtol=1e-4
        )

    def test_the_step_scales_with_the_small_magnitude_of_rv(self, gas: PVTTable) -> None:
        """`Rv` is of order 1e-5, so a step relative to a state of 1 would span the whole axis."""
        pressure = self._undersaturated_pressure()[:1]
        temperature = np.full(1, TEMPERATURE)
        derivative = float(np.asarray(gas.dμ_drv(pressure, temperature, RV_UNDERSATURATED[:1])))
        # The 3-D table has mu = mu_dry * (1 + 500 Rv), read as the ratio of `1/B` and `1/(B·mu)`,
        # which is linear in Rv to within a percent here
        mu_dry = 0.012 + 2e-6 * float(pressure[0]) + 1e-5 * (TEMPERATURE - 150.0)
        assert derivative == pytest.approx(mu_dry * 500.0, rel=1e-2)

    def test_density_derivative_matches_the_value_function(self, gas: PVTTable) -> None:
        pressure = self._undersaturated_pressure()
        temperature = np.full(3, TEMPERATURE)
        expected = _reference(
            lambda rv: np.asarray(gas.density(pressure, temperature, vaporized_oil_ratio=rv)),
            RV_UNDERSATURATED,
            1e-8,
        )
        derivative = np.asarray(gas.dρ_drv(pressure, temperature, RV_UNDERSATURATED))
        assert (np.abs(derivative) > 0.0).all()
        np.testing.assert_allclose(derivative, expected, rtol=1e-4)

    def test_saturated_gas_has_no_derivative(self, gas: PVTTable) -> None:
        pressure = dew_point(RV_UNDERSATURATED, TEMPERATURE) - 50.0
        assert np.isnan(
            np.asarray(gas.db_drv(pressure, np.full(3, TEMPERATURE), RV_UNDERSATURATED))
        ).all()

    def test_other_phases_have_no_gas_derivatives(self, oil: PVTTable) -> None:
        assert oil.db_drv(3000.0, TEMPERATURE, 2e-5) is None
        assert oil.dμ_drv(3000.0, TEMPERATURE, 2e-5) is None
        assert oil.dρ_drv(3000.0, TEMPERATURE, 2e-5) is None


class TestLinearTablesAreFlatOutsideTheirPressureKnots:
    """A linear 2-D table that holds its ends holds its value outside the pressure knots, and so its slope is zero."""

    @pytest.fixture(autouse=True)
    def without_warnings(self) -> Iterator[None]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield

    @pytest.mark.parametrize("pressure", [200.0, 9000.0])
    @pytest.mark.parametrize("quantity", ["formation_volume_factor", "viscosity"])
    def test_the_pressure_slope_is_zero_where_the_value_is_held(
        self, quantity: str, pressure: Number
    ) -> None:
        oil = resample(synthetic.build_oil_table(False), "linear", "hold")
        state = {"solution_gor": 300.0, "bubble_point_pressure": 20000.0}
        derivative = {"formation_volume_factor": oil.db_dp, "viscosity": oil.dμ_dp}[quantity]
        value = getattr(oil, quantity)
        expected = central_difference(lambda p: value(p, 200.0, **state), pressure)
        assert float(derivative(pressure, 200.0, **state)) == pytest.approx(expected, abs=1e-12)
        assert float(derivative(pressure, 200.0, **state)) == pytest.approx(0.0, abs=1e-12)

    def test_the_bubble_point_slope_is_zero_beyond_the_last_rs_node(self) -> None:
        oil = resample(synthetic.build_oil_table(False), "linear")
        beyond = np.array([RS_AXIS[-1] + 100.0])
        assert float(oil.dpb_drs(beyond, np.array([200.0]))) == pytest.approx(0.0, abs=1e-12)


class TestBubblePointSlopeBroadcasts:
    @pytest.mark.parametrize("method", ["linear", "cubic"])
    def test_a_scalar_temperature_pairs_with_every_solution_gor(
        self, five_temperatures: None, method: str
    ) -> None:
        oil = resample(synthetic.build_oil_table(False), method)
        solution_gor = np.array([250.0, 600.0])
        scalar = oil.dpb_drs(solution_gor, 200.0)
        paired = oil.dpb_drs(solution_gor, np.full(2, 200.0))
        np.testing.assert_allclose(scalar, paired)


class TestDtypeSpelling:
    """A table built from data of any dtype spelling answers scalar and one-element queries."""

    @pytest.mark.parametrize("dtype", [None, np.float32, np.float64, "float64"])
    def test_a_single_point_query_works_whatever_the_dtype_spelling(self, dtype: object) -> None:
        data = PVTData(
            phase=FluidPhase.GAS,
            pressures=np.array([1000.0, 2000.0]),
            temperatures=np.array([100.0, 200.0]),
            density_table=np.full((2, 2), 5.0),
            dtype=dtype,
            unit_system=UnitSystem.FIELD,
        )
        table = PVTTable(data, validate=False)
        assert isinstance(table.dtype, np.dtype)
        assert float(table.density(1500.0, 150.0)) == pytest.approx(5.0)
        assert float(table.density(np.array([1500.0]), np.array([150.0]))) == pytest.approx(5.0)


class TestPickling:
    """A pickled table is rebuilt from its data and reads the same values."""

    @pytest.fixture(params=["oil", "oil-with-undersaturated-tables", "gas", "gas-in-water"])
    def table(self, request: pytest.FixtureRequest) -> PVTTable:
        dtype = np.dtype("float64")
        if request.param == "oil":
            return build_oil_table(with_undersaturated_tables=False, dtype=dtype)
        if request.param == "oil-with-undersaturated-tables":
            return build_oil_table(with_undersaturated_tables=True, dtype=dtype)
        return build_gas_table(
            dtype=dtype, with_solubility_in_water=request.param == "gas-in-water"
        )

    def test_the_copy_reads_the_same_values_bit_for_bit(self, table: PVTTable) -> None:
        import pickle

        copy = pickle.loads(pickle.dumps(table, protocol=5))
        pressure = np.linspace(600.0, 5900.0, 17)
        temperature = np.full(17, 200.0)
        state: dict[str, typing.Any] = {}
        if table.phase == FluidPhase.OIL:
            gor = np.full(17, 400.0)
            state = {
                "solution_gor": gor,
                "bubble_point_pressure": table.bubble_point_pressure(
                    temperature=temperature, solution_gor=gor
                ),
            }
        elif table.phase == FluidPhase.GAS:
            state = {"vaporized_oil_ratio": np.full(17, 1e-4)}
        for name in ("viscosity", "formation_volume_factor", "compressibility"):
            original = getattr(table, name)(pressure, temperature, **state)
            restored = getattr(copy, name)(pressure, temperature, **state)
            assert original is not None
            assert np.array_equal(original, restored, equal_nan=True)

    def test_the_interpolators_and_caches_are_not_pickled(self, table: PVTTable) -> None:
        state = table.__getstate__()
        assert "_interpolatants" not in state
        assert "_derivative_interpolatants" not in state
        assert "_gas_water_tables" not in state

    def test_the_copy_has_an_interpolator_for_every_property_of_the_original(
        self, table: PVTTable
    ) -> None:
        import pickle

        copy = pickle.loads(pickle.dumps(table, protocol=5))
        assert set(copy._interpolatants) == set(table._interpolatants)
        assert set(copy._derivative_interpolatants) == set(table._derivative_interpolatants)

    def test_the_fused_tables_are_found_again_after_the_copy_is_made_from_a_used_table(
        self, table: PVTTable
    ) -> None:
        import pickle

        table.get_fused_tables()
        copy = pickle.loads(pickle.dumps(table, protocol=5))
        assert (copy.get_fused_tables() is None) == (table.get_fused_tables() is None)


class TestUndersaturatedBranchesMeetTheSaturationCurve:
    """
    A property is the same read as just saturated and as just undersaturated, between table rows as
    on them. If it jumped, a cell that rests at the change of regime would have no solution there.
    """

    @pytest.mark.parametrize("phase", ["oil", "gas"])
    def test_a_property_does_not_jump_at_the_change_of_regime(self, phase: str) -> None:
        deck = {"oil": "data/spe1/SPE1CASE1.DATA", "gas": "data/spe3/SPE3CASE1.DATA"}[phase]
        tables = (
            PVT.from_deck(DeckFile(deck, encoding="utf-8"), temperature=200.0).region(1).tables
        )
        table = getattr(tables, phase)
        low, high = (1500.0, 4800.0) if phase == "oil" else (600.0, 3400.0)
        pressure = np.linspace(low, high, 41)
        ratio_name = "solution_gor" if phase == "oil" else "vaporized_oil_ratio"
        ratio = (
            table.solution_gas_to_oil_ratio(pressure, 200.0, bubble_point_pressure=pressure)
            if phase == "oil"
            else table.vaporized_oil_gas_ratio(pressure, 200.0)
        )
        for name in ("formation_volume_factor", "viscosity"):
            saturated, undersaturated = (
                getattr(table, name)(
                    pressure,
                    200.0,
                    **{ratio_name: ratio},
                    saturated=np.full(pressure.shape, regime),
                )
                for regime in (True, False)
            )
            np.testing.assert_allclose(undersaturated, saturated, rtol=1e-12)
