"""Tests for `bores.blackoil.satfunc.scaling.common`: the kernels that scale curves to a cell's end-points."""

import numpy as np
import pytest

from bores.blackoil.satfunc.scaling import common as scaling_common
from bores.blackoil.satfunc.scaling.endpoints import (
    CellEndpoints,
    TableAxisBuffers,
    make_table_axis_buffers,
)
from bores.types import FloatArray, Number, OneDimension

EPSILON = 1e-12

DEFAULTS: dict[str, Number] = dict(
    connate_water=0.2,
    critical_water=0.25,
    maximum_water=0.95,
    connate_gas=0.0,
    critical_gas=0.05,
    maximum_gas=0.8,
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


def make_endpoints(*, three_point: bool = False, **values: Number) -> CellEndpoints:
    merged = {**DEFAULTS, **values}
    return CellEndpoints(
        **{name: np.array([value], dtype=np.float64) for name, value in merged.items()},
        three_point=three_point,
    )


class TestSaturationMap:
    """A saturation maps piecewise linearly from the cell's range onto the table's."""

    def test_two_point_map_matches_a_hand_calculation(self) -> None:
        # Cell range 0.3 to 0.9 onto table range 0.2 to 1.0: 0.6 maps to 0.2 + 0.3 * 0.8 / 0.6.
        mapped, slope = scaling_common.map_saturation(
            saturation=0.6,
            low=0.3,
            middle=np.nan,
            high=0.9,
            table_low=0.2,
            table_middle=np.nan,
            table_high=1.0,
            three_point=False,
            epsilon=EPSILON,
        )
        assert mapped == pytest.approx(0.6)
        assert slope == pytest.approx(0.8 / 0.6)

    @pytest.mark.parametrize(
        ("saturation", "mapped", "slope"),
        [(0.35, 0.2, 0.2 / 0.3), (0.5, 0.3, 0.7 / 0.4), (0.7, 0.65, 0.7 / 0.4)],
    )
    def test_three_point_map_goes_through_the_middle_point(
        self, saturation: Number, mapped: Number, slope: Number
    ) -> None:
        # Cell 0.2, 0.5, 0.9 onto table 0.1, 0.3, 1.0. At the middle point the slope is the upper one.
        result = scaling_common.map_saturation(
            saturation=saturation,
            low=0.2,
            middle=0.5,
            high=0.9,
            table_low=0.1,
            table_middle=0.3,
            table_high=1.0,
            three_point=True,
            epsilon=EPSILON,
        )
        assert result[0] == pytest.approx(mapped)
        assert result[1] == pytest.approx(slope)

    def test_three_point_map_is_continuous_at_the_middle_point(self) -> None:
        below = scaling_common.map_saturation(
            saturation=0.5 - 1e-9,
            low=0.2,
            middle=0.5,
            high=0.9,
            table_low=0.1,
            table_middle=0.3,
            table_high=1.0,
            three_point=True,
            epsilon=EPSILON,
        )
        above = scaling_common.map_saturation(
            saturation=0.5 + 1e-9,
            low=0.2,
            middle=0.5,
            high=0.9,
            table_low=0.1,
            table_middle=0.3,
            table_high=1.0,
            three_point=True,
            epsilon=EPSILON,
        )
        assert below[0] == pytest.approx(above[0], abs=1e-8)

    @pytest.mark.parametrize("middle", [0.1, 0.95, np.nan])
    def test_a_middle_point_outside_the_range_leaves_the_cell_two_point(
        self, middle: Number
    ) -> None:
        three = scaling_common.map_saturation(
            saturation=0.6,
            low=0.2,
            middle=middle,
            high=0.9,
            table_low=0.1,
            table_middle=0.3,
            table_high=1.0,
            three_point=True,
            epsilon=EPSILON,
        )
        two = scaling_common.map_saturation(
            saturation=0.6,
            low=0.2,
            middle=np.nan,
            high=0.9,
            table_low=0.1,
            table_middle=np.nan,
            table_high=1.0,
            three_point=False,
            epsilon=EPSILON,
        )
        assert three == pytest.approx(two)

    @pytest.mark.parametrize(
        ("saturation", "table_middle", "mapped"),
        [(0.35, 1.0, 0.55), (0.7, 1.0, 1.0), (0.35, 0.1, 0.1), (0.7, 0.1, 0.55)],
    )
    def test_a_table_middle_on_an_end_leaves_the_cell_three_point(
        self, saturation: Number, table_middle: Number, mapped: Number
    ) -> None:
        result, _ = scaling_common.map_saturation(
            saturation=saturation,
            low=0.2,
            middle=0.5,
            high=0.9,
            table_low=0.1,
            table_middle=table_middle,
            table_high=1.0,
            three_point=True,
            epsilon=EPSILON,
        )
        assert result == pytest.approx(mapped)

    @pytest.mark.parametrize(
        ("table_saturation", "table_middle", "saturation"),
        [(0.55, 1.0, 0.35), (1.0, 1.0, 0.5), (0.55, 0.1, 0.7), (0.1, 0.1, 0.5)],
    )
    def test_the_inverse_of_a_segment_of_no_width_stops_at_the_cells_middle_point(
        self, table_saturation: Number, table_middle: Number, saturation: Number
    ) -> None:
        result = scaling_common.unmap_saturation(
            table_saturation=table_saturation,
            low=0.2,
            middle=0.5,
            high=0.9,
            table_low=0.1,
            table_middle=table_middle,
            table_high=1.0,
            three_point=True,
            epsilon=EPSILON,
        )
        assert result == pytest.approx(saturation)

    @pytest.mark.parametrize(("saturation", "mapped"), [(0.3, 0.2), (0.5, 1.0)])
    def test_a_range_of_no_width_is_a_step(self, saturation: Number, mapped: Number) -> None:
        result = scaling_common.map_saturation(
            saturation=saturation,
            low=0.4,
            middle=np.nan,
            high=0.4,
            table_low=0.2,
            table_middle=np.nan,
            table_high=1.0,
            three_point=False,
            epsilon=EPSILON,
        )
        assert result == (mapped, 0.0)

    def test_the_map_is_increasing(self) -> None:
        saturations = np.linspace(0.0, 1.0, 41)
        mapped = [
            scaling_common.map_saturation(
                saturation=s,
                low=0.2,
                middle=0.5,
                high=0.9,
                table_low=0.1,
                table_middle=0.3,
                table_high=1.0,
                three_point=True,
                epsilon=EPSILON,
            )[0]
            for s in saturations
        ]
        assert np.all(np.diff(mapped) > 0.0)


class TestAxisMap:
    """The table is read at the saturation of the curve's own phase, in the table's frame."""

    def axis(
        self,
        curve: int,
        saturation: FloatArray[OneDimension],
        endpoints: CellEndpoints,
        *,
        table: tuple[Number, Number, Number],
        axis_is_own: bool,
        complement: Number,
    ) -> TableAxisBuffers:
        axis_buffers = make_table_axis_buffers(size=saturation.size)
        scaling_common.map_to_table_axis(
            curve,
            saturation,
            endpoints,
            *table,
            complement,
            axis_is_own,
            EPSILON,
            axis_buffers.axis_saturation,
            axis_buffers.axis_slope,
        )
        return axis_buffers

    def test_the_water_curve_reads_the_table_at_the_hand_calculated_saturation(self) -> None:
        endpoints = make_endpoints(critical_water=0.3, maximum_water=0.9)
        axis_buffers = self.axis(
            scaling_common.WATER_RELPERM,
            np.array([0.6]),
            endpoints,
            table=(0.2, np.nan, 1.0),
            axis_is_own=True,
            complement=1.0,
        )
        assert axis_buffers.axis_saturation[0] == pytest.approx(0.6)
        assert axis_buffers.axis_slope[0] == pytest.approx(0.8 / 0.6)

    @pytest.mark.parametrize("axis_is_own", [True, False])
    @pytest.mark.parametrize(
        ("curve", "table", "complement"),
        [
            (scaling_common.WATER_RELPERM, (0.22, 0.75, 0.97), 1.0),
            (scaling_common.OIL_WATER_RELPERM, (0.18, 0.78, 0.82), 1.0),
            (scaling_common.GAS_RELPERM, (0.04, 0.66, 0.78), 0.85),
            (scaling_common.OIL_GAS_RELPERM, (0.08, 0.76, 0.83), 0.85),
            (scaling_common.OIL_WATER_PC, (0.18, np.nan, 0.97), 1.0),
            (scaling_common.GAS_OIL_PC, (0.01, np.nan, 0.79), 0.85),
        ],
    )
    @pytest.mark.parametrize("three_point", [False, True])
    def test_the_slope_is_the_derivative_of_the_table_saturation(
        self,
        curve: int,
        table: tuple[Number, Number, Number],
        complement: Number,
        axis_is_own: bool,
        three_point: bool,
    ) -> None:
        endpoints = make_endpoints(three_point=three_point)
        saturation = np.array([0.31, 0.43, 0.52, 0.64])
        step = 1e-6
        arguments = dict(table=table, axis_is_own=axis_is_own, complement=complement)
        centre = self.axis(curve, saturation, endpoints, **arguments)
        up = self.axis(curve, saturation + step, endpoints, **arguments)
        down = self.axis(curve, saturation - step, endpoints, **arguments)
        numeric = (up.axis_saturation - down.axis_saturation) / (2.0 * step)
        np.testing.assert_allclose(centre.axis_slope, numeric, rtol=1e-6)

    @pytest.mark.parametrize("axis_is_own", [True, False])
    def test_endpoints_equal_to_the_tables_read_the_table_where_the_cell_is(
        self, axis_is_own: bool
    ) -> None:
        endpoints = make_endpoints()
        saturation = np.array([0.3, 0.5, 0.7])
        # The oil-water oil curve on a water-indexed table: the table is read at the water saturation.
        axis_buffers = self.axis(
            scaling_common.OIL_WATER_RELPERM,
            saturation,
            endpoints,
            table=(0.2, np.nan, 0.8),
            axis_is_own=axis_is_own,
            complement=1.0,
        )
        expected = 1.0 - saturation if axis_is_own else saturation
        np.testing.assert_allclose(axis_buffers.axis_saturation, expected)
        np.testing.assert_allclose(axis_buffers.axis_slope, -1.0 if axis_is_own else 1.0)


class TestVerticalScaling:
    """A relative permeability is scaled to the cell's maximum, or through its middle value."""

    def scale(self, relperm: Number, axis: Number, **values: Number) -> tuple[Number, Number]:
        endpoints = make_endpoints(**values)
        value = np.array([relperm])
        derivative = np.array([2.0])
        scaling_common.scale_relperm(
            curve=scaling_common.WATER_RELPERM,
            relperm=value,
            derivative=derivative,
            axis_slope=np.array([1.5]),
            axis_saturation=np.array([axis]),
            with_derivative=True,
            endpoints=endpoints,
            table_maximum=0.5,
            table_middle_value=0.1,
            table_middle_saturation=0.6,
            complement=1.0,
            axis_is_own=True,
        )
        return float(value[0]), float(derivative[0])

    def test_a_cell_that_gives_nothing_keeps_its_value_and_takes_the_map_slope(self) -> None:
        assert self.scale(0.3, 0.7) == pytest.approx((0.3, 3.0))

    def test_the_maximum_alone_scales_the_whole_curve(self) -> None:
        # The table reaches 0.5 and the cell reaches 0.8, a factor of 1.6.
        assert self.scale(0.3, 0.7, maximum_water_relperm=0.8) == pytest.approx((0.48, 4.8))

    @pytest.mark.parametrize(
        ("axis", "relperm", "expected", "factor"),
        [
            (0.4, 0.05, 0.05 * 0.3 / 0.1, 3.0),  # Below the middle point, scaled to reach 0.3.
            (0.6, 0.1, 0.3, 3.0),  # At the middle point it is the cell's value.
            (0.8, 0.3, 0.3 + (0.3 - 0.1) * (0.9 - 0.3) / (0.5 - 0.1), 1.5),  # Above it.
            (1.0, 0.5, 0.9, 1.5),  # The end is the cell's maximum.
        ],
    )
    def test_a_middle_value_scales_each_side_to_reach_it(
        self, axis: Number, relperm: Number, expected: Number, factor: Number
    ) -> None:
        value, derivative = self.scale(
            relperm,
            axis,
            maximum_water_relperm=0.9,
            water_relperm_at_critical_oil=0.3,
        )
        assert value == pytest.approx(expected)
        assert derivative == pytest.approx(2.0 * 1.5 * factor)

    def test_capillary_pressure_is_scaled_to_the_cells_maximum(self) -> None:
        endpoints = make_endpoints(maximum_oil_water_capillary_pressure=30.0)
        pressure, derivative = np.array([5.0]), np.array([-2.0])
        scaling_common.scale_capillary_pressure(
            curve=scaling_common.OIL_WATER_PC,
            capillary_pressure=pressure,
            derivative=derivative,
            axis_slope=np.array([0.5]),
            with_derivative=True,
            endpoints=endpoints,
            table_maximum=10.0,
        )
        assert pressure[0] == pytest.approx(15.0)
        assert derivative[0] == pytest.approx(-2.0 * 0.5 * 3.0)


class TestParallelAxisMap:
    """Many cells are mapped across the threads, to the same axis as one thread gives."""

    @pytest.mark.parametrize(
        "curve",
        [
            scaling_common.WATER_RELPERM,
            scaling_common.OIL_WATER_RELPERM,
            scaling_common.GAS_RELPERM,
            scaling_common.OIL_GAS_RELPERM,
        ],
    )
    def test_the_threads_map_every_cell_as_one_thread_does(self, curve: int) -> None:
        size = scaling_common.PARALLEL_CELLS + 17
        random = np.random.default_rng(5)
        per_cell = dict(
            critical_water=random.uniform(0.15, 0.3, size),
            critical_oil_water=random.uniform(0.1, 0.3, size),
            maximum_water=random.uniform(0.85, 1.0, size),
            critical_gas=random.uniform(0.0, 0.1, size),
        )
        endpoints = CellEndpoints(
            **{
                name: per_cell.get(name, np.array([value], dtype=np.float64))
                for name, value in DEFAULTS.items()
            },
            three_point=False,
        )
        saturation = random.uniform(0.0, 1.0, size)

        def run(kernel):
            buffers = make_table_axis_buffers(size=size)
            kernel(
                curve=curve,
                saturation=saturation,
                endpoints=endpoints,
                table_low=0.2,
                table_middle=0.5,
                table_high=1.0,
                complement=1.0,
                axis_is_own=False,
                epsilon=EPSILON,
                out_axis=buffers.axis_saturation,
                out_slope=buffers.axis_slope,
            )
            return buffers

        serial = run(scaling_common.map_to_table_axis)
        parallel = run(scaling_common.map_to_table_axis_parallel)
        np.testing.assert_array_equal(parallel.axis_saturation, serial.axis_saturation)
        np.testing.assert_array_equal(parallel.axis_slope, serial.axis_slope)
