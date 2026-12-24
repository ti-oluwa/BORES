"""Tests for `bores.blackoil.satfunc.capillary_pressure.scaled`: tables read through end-points."""

import attrs
import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.tables import (
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
    query_gas_oil_capillary_pressure,
    query_oil_water_capillary_pressure,
)
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, make_table_axis_buffers
from bores.types import Number, NumberArray, OneDimension

SWC = 0.2
SCRATCH = make_table_axis_buffers(size=64, dtype=np.float64)
WATER = np.linspace(0.2, 0.95, 16)
GAS = np.linspace(0.0, 0.75, 16)
OIL_WATER_PRESSURE = 12.0 * (1.0 - (WATER - 0.2) / 0.75) ** 2 - 1.0
GAS_OIL_PRESSURE = 6.0 * (GAS / 0.75) ** 1.5


def make_oil_water(axis: str) -> TwoPhaseCapillaryPressureTable:
    if axis == "water":
        return TwoPhaseCapillaryPressureTable(
            wetting_phase="water",
            non_wetting_phase="oil",
            reference_saturation=WATER,
            capillary_pressure=OIL_WATER_PRESSURE,
            reference_phase="wetting",
            dtype=np.float64,
        )
    return TwoPhaseCapillaryPressureTable(
        wetting_phase="water",
        non_wetting_phase="oil",
        reference_saturation=(1.0 - WATER)[::-1],
        capillary_pressure=OIL_WATER_PRESSURE[::-1],
        reference_phase="non_wetting",
        dtype=np.float64,
    )


def make_gas_oil(axis: str) -> TwoPhaseCapillaryPressureTable:
    if axis == "gas":
        return TwoPhaseCapillaryPressureTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=GAS,
            capillary_pressure=GAS_OIL_PRESSURE,
            reference_phase="non_wetting",
            dtype=np.float64,
        )
    return TwoPhaseCapillaryPressureTable(
        wetting_phase="oil",
        non_wetting_phase="gas",
        reference_saturation=(1.0 - SWC - GAS)[::-1],
        capillary_pressure=GAS_OIL_PRESSURE[::-1],
        reference_phase="wetting",
        dtype=np.float64,
    )


def make_endpoints(**overrides: Number) -> CellEndpoints:
    """End-points of the tables above, except where `overrides` say otherwise."""
    values = dict(
        connate_water=0.2,
        critical_water=0.25,
        maximum_water=0.95,
        connate_gas=0.0,
        critical_gas=0.05,
        maximum_gas=0.75,
        critical_oil_water=0.2,
        critical_oil_gas=0.1,
        capillary_connate_water=0.2,
        capillary_connate_gas=0.0,
        maximum_water_relperm=np.nan,
        water_relperm_at_critical_oil=np.nan,
        maximum_oil_relperm=np.nan,
        oil_relperm_at_critical_water=np.nan,
        oil_relperm_at_critical_gas=np.nan,
        maximum_gas_relperm=np.nan,
        gas_relperm_at_critical_oil=np.nan,
        maximum_oil_water_capillary_pressure=np.nan,
        maximum_gas_oil_capillary_pressure=np.nan,
    )
    values.update(overrides)
    return CellEndpoints(
        **{name: np.array([value], dtype=np.float64) for name, value in values.items()},
        three_point=False,
    )


class TestTablesAsTheirOwnEndpoints:
    """A cell whose end-points are the table's reads the table as it is."""

    @pytest.mark.parametrize("axis", ["water", "oil"])
    @pytest.mark.parametrize("derivative", [False, True])
    def test_oil_water_curve_is_unchanged(self, axis: str, derivative: bool) -> None:
        table = make_oil_water(axis)
        points = np.linspace(0.22, 0.93, 21)
        expected = query_oil_water_capillary_pressure(
            table=table, water_saturation=points, derivative=derivative
        )
        result = query_oil_water_capillary_pressure(
            table=table,
            water_saturation=points,
            derivative=derivative,
            endpoints=make_endpoints(),
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(result, expected, atol=1e-9)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    @pytest.mark.parametrize("derivative", [False, True])
    def test_gas_oil_curve_is_unchanged(self, axis: str, derivative: bool) -> None:
        table = make_gas_oil(axis)
        points = np.linspace(0.02, 0.73, 21)
        expected = query_gas_oil_capillary_pressure(
            table=table, gas_saturation=points, connate_water_saturation=SWC, derivative=derivative
        )
        result = query_gas_oil_capillary_pressure(
            table=table,
            gas_saturation=points,
            connate_water_saturation=SWC,
            derivative=derivative,
            endpoints=make_endpoints(),
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(result, expected, atol=1e-9)


class TestScaledCapillaryPressure:
    """The curve starts and ends at the cell's saturations and reaches the cell's maximum."""

    @pytest.mark.parametrize("axis", ["water", "oil"])
    def test_oil_water_curve_is_shifted_to_the_cells_range_and_scaled_to_its_maximum(
        self, axis: str
    ) -> None:
        table = make_oil_water(axis)
        endpoints = make_endpoints(
            capillary_connate_water=0.3,
            maximum_water=0.9,
            maximum_oil_water_capillary_pressure=22.0,
        )
        # The table's largest pressure is 11 at its first row, so the factor is 2.
        start, end = query_oil_water_capillary_pressure(
            table=table,
            water_saturation=np.array([0.3, 0.9]),
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        assert start == pytest.approx(22.0, abs=1e-6)
        assert end == pytest.approx(2.0 * OIL_WATER_PRESSURE[-1], abs=1e-6)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    def test_gas_oil_curve_is_shifted_to_the_cells_range_and_scaled_to_its_maximum(
        self, axis: str
    ) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(
            capillary_connate_gas=0.1, maximum_gas=0.6, maximum_gas_oil_capillary_pressure=3.0
        )
        start, end = query_gas_oil_capillary_pressure(
            table=table,
            gas_saturation=np.array([0.1, 0.6]),
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        assert start == pytest.approx(0.0, abs=1e-6)
        assert end == pytest.approx(3.0, abs=1e-6)

    @pytest.mark.parametrize("axis", ["water", "oil"])
    def test_oil_water_slope_is_that_of_the_scaled_values(self, axis: str) -> None:
        table = make_oil_water(axis)
        endpoints = make_endpoints(
            capillary_connate_water=0.25,
            maximum_water=0.9,
            maximum_oil_water_capillary_pressure=7.0,
        )
        points = np.linspace(0.3, 0.85, 15)
        step = 1e-6
        slope = query_oil_water_capillary_pressure(
            table=table,
            water_saturation=points,
            derivative=True,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        up = query_oil_water_capillary_pressure(
            table=table, water_saturation=points + step, endpoints=endpoints, axis_buffers=SCRATCH
        )
        down = query_oil_water_capillary_pressure(
            table=table, water_saturation=points - step, endpoints=endpoints, axis_buffers=SCRATCH
        )
        np.testing.assert_allclose(slope, (up - down) / (2.0 * step), atol=2e-4)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    def test_gas_oil_slope_is_that_of_the_scaled_values(self, axis: str) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(
            capillary_connate_gas=0.05, maximum_gas=0.7, maximum_gas_oil_capillary_pressure=4.0
        )
        points = np.linspace(0.1, 0.65, 15)
        step = 1e-6
        slope = query_gas_oil_capillary_pressure(
            table=table,
            gas_saturation=points,
            connate_water_saturation=SWC,
            derivative=True,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        up = query_gas_oil_capillary_pressure(
            table=table,
            gas_saturation=points + step,
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        down = query_gas_oil_capillary_pressure(
            table=table,
            gas_saturation=points - step,
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(slope, (up - down) / (2.0 * step), atol=2e-4)


class TestThreePhaseTableScaling:
    """A three-phase table scales both of its curves, and the slopes follow."""

    def test_both_curves_reach_the_cells_maximum_and_the_slopes_are_consistent(self) -> None:
        table = ThreePhaseCapillaryPressureTable(
            oil_water_table=attrs.evolve(make_oil_water("water"), curve_interpolation="smooth"),
            gas_oil_table=attrs.evolve(make_gas_oil("gas"), curve_interpolation="smooth"),
        )
        endpoints = make_endpoints(
            maximum_oil_water_capillary_pressure=22.0, maximum_gas_oil_capillary_pressure=3.0
        )
        arguments = dict(
            water_saturation=np.array([0.2, 0.5]),
            oil_saturation=np.array([0.8, 0.3]),
            gas_saturation=np.array([0.75, 0.3]),
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        pressures = table.evaluate(**arguments)
        assert pressures["oil_water"][0] == pytest.approx(22.0, abs=1e-6)
        assert pressures["gas_oil"][0] == pytest.approx(3.0, abs=1e-6)
        slopes = table.derivatives(**arguments)
        step = 1e-6
        shifted = table.evaluate(**{
            **arguments,
            "water_saturation": arguments["water_saturation"] + step,
        })
        np.testing.assert_allclose(
            slopes["dpcow_dsw"],
            (shifted["oil_water"] - pressures["oil_water"]) / step,
            atol=2e-3,
        )


GAS_WATER_GAS = np.linspace(0.0, 0.8, 17)
GAS_WATER_PRESSURE = 5.0 * GAS_WATER_GAS


def make_gas_water(axis: str) -> TwoPhaseCapillaryPressureTable:
    if axis == "gas":
        return TwoPhaseCapillaryPressureTable(
            wetting_phase="water",
            non_wetting_phase="gas",
            reference_saturation=GAS_WATER_GAS,
            capillary_pressure=GAS_WATER_PRESSURE,
            reference_phase="non_wetting",
            dtype=np.float64,
        )
    return TwoPhaseCapillaryPressureTable(
        wetting_phase="water",
        non_wetting_phase="gas",
        reference_saturation=(1.0 - GAS_WATER_GAS)[::-1],
        capillary_pressure=GAS_WATER_PRESSURE[::-1],
        reference_phase="wetting",
        dtype=np.float64,
    )


class TestGasWaterScaling:
    """The gas-water pressure is a function of water saturation, scaled to `PCW` as the oil-water
    one is."""

    @pytest.mark.parametrize("axis", ["gas", "water"])
    def test_water_saturation_maps_from_the_cells_range_onto_the_tables(self, axis: str) -> None:
        endpoints = make_endpoints(
            capillary_connate_water=0.3,
            maximum_water=1.0,
            maximum_oil_water_capillary_pressure=8.0,
        )
        result = make_gas_water(axis).evaluate(
            water_saturation=np.array([0.65]),
            oil_saturation=np.zeros(1),
            gas_saturation=np.array([0.35]),
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        # Sw = 0.65 is halfway through the cell's [0.3, 1.0], so halfway through the table's
        # [0.2, 1.0] (Sw = 0.6, Sg = 0.4, Pc = 2), and the table's largest pressure (4) becomes 8
        assert result["gas_water"][0] == pytest.approx(4.0)
        assert result["oil_water"][0] == 0.0
        assert result["gas_oil"][0] == 0.0

    @pytest.mark.parametrize("axis", ["gas", "water"])
    def test_the_tables_own_end_points_change_nothing(self, axis: str) -> None:
        table = make_gas_water(axis)
        sw = np.linspace(0.25, 0.95, 15)
        arguments = dict(water_saturation=sw, oil_saturation=0.0 * sw, gas_saturation=1.0 - sw)
        own = make_endpoints(capillary_connate_water=0.2, maximum_water=1.0)
        np.testing.assert_allclose(
            table.evaluate(**arguments, endpoints=own, axis_buffers=SCRATCH)["gas_water"],
            table.evaluate(**arguments)["gas_water"],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            table.derivatives(**arguments, endpoints=own, axis_buffers=SCRATCH)["dpcgw_dsg"],
            table.derivatives(**arguments)["dpcgw_dsg"],
            atol=1e-9,
        )

    @pytest.mark.parametrize("axis", ["gas", "water"])
    def test_the_slope_is_that_of_the_scaled_pressure_along_gas_saturation(
        self, axis: str
    ) -> None:
        table = make_gas_water(axis)
        endpoints = make_endpoints(
            capillary_connate_water=0.3,
            maximum_water=0.95,
            maximum_oil_water_capillary_pressure=7.0,
        )
        sg = np.array([0.12, 0.25, 0.4, 0.55])
        step = 1e-6

        def pressure(gas: NumberArray[OneDimension]) -> NumberArray[OneDimension]:
            return table.evaluate(
                water_saturation=1.0 - gas,
                oil_saturation=0.0 * gas,
                gas_saturation=gas,
                endpoints=endpoints,
                axis_buffers=SCRATCH,
            )["gas_water"]

        slope = table.derivatives(
            water_saturation=1.0 - sg,
            oil_saturation=0.0 * sg,
            gas_saturation=sg,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )["dpcgw_dsg"]
        numerical = (pressure(sg + step) - pressure(sg - step)) / (2 * step)
        np.testing.assert_allclose(slope, numerical, atol=1e-5)
