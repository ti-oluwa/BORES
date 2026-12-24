"""Tests for `bores.blackoil.satfunc.relperm.scaled`: tables read through each cell's end-points."""

import typing

import numpy as np
import pytest

from bores.blackoil.satfunc.relperm.scaled import gas_oil_table_points
from bores.blackoil.satfunc.relperm.tables import (
    ThreePhaseRelPermTable,
    TwoPhaseRelPermTable,
    query_gas_oil_system,
    query_oil_water_system,
)
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, make_table_axis_buffers
from bores.blackoil.satfunc.scaling.factories import get_table_endpoints
from bores.types import Number, NumberArray, OneDimension

SWC = 0.2
WATER_SATURATIONS = np.linspace(0.2, 1.0, 17)
GAS_SATURATIONS = np.linspace(0.0, 0.8, 17)


def make_oil_water(axis: str) -> TwoPhaseRelPermTable:
    krw = 0.8 * np.clip((WATER_SATURATIONS - 0.25) / 0.5, 0.0, 1.0) ** 2
    kro = np.clip((0.75 - WATER_SATURATIONS) / 0.55, 0.0, 1.0) ** 2
    if axis == "water":
        return TwoPhaseRelPermTable(
            wetting_phase="water",
            non_wetting_phase="oil",
            reference_saturation=WATER_SATURATIONS,
            wetting_phase_relative_permeability=krw,
            non_wetting_phase_relative_permeability=kro,
            reference_phase="wetting",
            dtype=np.float64,
            curve_interpolation="smooth",
        )
    return TwoPhaseRelPermTable(
        wetting_phase="water",
        non_wetting_phase="oil",
        reference_saturation=(1.0 - WATER_SATURATIONS)[::-1],
        wetting_phase_relative_permeability=krw[::-1],
        non_wetting_phase_relative_permeability=kro[::-1],
        reference_phase="non_wetting",
        dtype=np.float64,
        curve_interpolation="smooth",
    )


def make_gas_oil(axis: str) -> TwoPhaseRelPermTable:
    kro = np.clip((0.7 - GAS_SATURATIONS) / 0.7, 0.0, 1.0) ** 2
    krg = 0.9 * np.clip((GAS_SATURATIONS - 0.05) / 0.75, 0.0, 1.0) ** 2
    if axis == "gas":
        return TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=GAS_SATURATIONS,
            wetting_phase_relative_permeability=kro,
            non_wetting_phase_relative_permeability=krg,
            reference_phase="non_wetting",
            dtype=np.float64,
            curve_interpolation="smooth",
        )
    return TwoPhaseRelPermTable(
        wetting_phase="oil",
        non_wetting_phase="gas",
        reference_saturation=(1.0 - SWC - GAS_SATURATIONS)[::-1],
        wetting_phase_relative_permeability=kro[::-1],
        non_wetting_phase_relative_permeability=krg[::-1],
        reference_phase="wetting",
        dtype=np.float64,
        curve_interpolation="smooth",
    )


def make_endpoints(
    oil_water: TwoPhaseRelPermTable,
    gas_oil: TwoPhaseRelPermTable,
    *,
    three_point: bool = False,
    **overrides: Number,
) -> CellEndpoints:
    """End-points that are the tables' own, except where `overrides` say otherwise."""
    critical_gas, maximum_gas, connate_gas, critical_oil = gas_oil_table_points(
        table=gas_oil, connate_water=SWC
    )
    values = dict(
        connate_water=oil_water.get_connate_water_saturation(),
        critical_water=oil_water.get_critical_water_saturation(),
        maximum_water=oil_water.get_maximum_water_saturation(),
        connate_gas=connate_gas,
        critical_gas=critical_gas,
        maximum_gas=maximum_gas,
        critical_oil_water=oil_water.get_residual_oil_saturation_water(),
        critical_oil_gas=critical_oil,
        capillary_connate_water=oil_water.get_connate_water_saturation(),
        capillary_connate_gas=connate_gas,
    )
    nothing = dict.fromkeys(
        (
            "maximum_water_relperm",
            "water_relperm_at_critical_oil",
            "maximum_oil_relperm",
            "oil_relperm_at_critical_water",
            "oil_relperm_at_critical_gas",
            "maximum_gas_relperm",
            "gas_relperm_at_critical_oil",
            "maximum_oil_water_capillary_pressure",
            "maximum_gas_oil_capillary_pressure",
        ),
        np.nan,
    )
    merged = {**values, **nothing, **overrides}
    return CellEndpoints(
        **{name: np.array([value], dtype=np.float64) for name, value in merged.items()},
        three_point=three_point,
    )


SCRATCH = make_table_axis_buffers(size=64, dtype=np.float64)
WATER_POINTS = np.linspace(0.21, 0.97, 23)
GAS_POINTS = np.linspace(0.01, 0.78, 23)


class TestTablesAsTheirOwnEndpoints:
    """A cell whose end-points are the table's reads the table as it is."""

    @pytest.mark.parametrize("axis", ["water", "oil"])
    @pytest.mark.parametrize("derivative", [False, True])
    def test_oil_water_system_is_unchanged(self, axis: str, derivative: bool) -> None:
        table = make_oil_water(axis)
        endpoints = make_endpoints(table, make_gas_oil("gas"), three_point=True)
        expected = query_oil_water_system(
            table=table, water_saturation=WATER_POINTS, derivative=derivative
        )
        result = query_oil_water_system(
            table=table,
            water_saturation=WATER_POINTS,
            derivative=derivative,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(result[0], expected[0], atol=1e-5)
        np.testing.assert_allclose(result[1], expected[1], atol=1e-5)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    @pytest.mark.parametrize("derivative", [False, True])
    def test_gas_oil_system_is_unchanged(self, axis: str, derivative: bool) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(make_oil_water("water"), table, three_point=True)
        expected = query_gas_oil_system(
            table=table,
            gas_saturation=GAS_POINTS,
            connate_water_saturation=SWC,
            derivative=derivative,
        )
        result = query_gas_oil_system(
            table=table,
            gas_saturation=GAS_POINTS,
            connate_water_saturation=SWC,
            derivative=derivative,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(result[0], expected[0], atol=1e-5)
        np.testing.assert_allclose(result[1], expected[1], atol=1e-5)


class TestScaledOilWaterCurves:
    """Each curve is scaled to the cell's critical saturations and its maximum."""

    @pytest.mark.parametrize("axis", ["water", "oil"])
    def test_water_flows_from_the_cells_critical_saturation_to_its_maximum(
        self, axis: str
    ) -> None:
        table = make_oil_water(axis)
        endpoints = make_endpoints(
            table,
            make_gas_oil("gas"),
            critical_water=0.35,
            maximum_water=0.9,
            maximum_water_relperm=0.6,
        )
        krw, _ = query_oil_water_system(
            table=table,
            water_saturation=np.array([0.3, 0.35, 0.9, 0.95]),
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(krw, [0.0, 0.0, 0.6, 0.6], atol=1e-5)

    @pytest.mark.parametrize("axis", ["water", "oil"])
    def test_oil_flows_down_to_the_cells_residual_oil_and_up_to_its_maximum(
        self, axis: str
    ) -> None:
        table = make_oil_water(axis)
        endpoints = make_endpoints(
            table,
            make_gas_oil("gas"),
            connate_water=0.3,
            critical_oil_water=0.15,
            maximum_oil_relperm=0.7,
        )
        # Residual oil 0.15 puts the last mobile oil at Sw = 0.85, and connate water 0.3 the first.
        _, kro = query_oil_water_system(
            table=table,
            water_saturation=np.array([0.2, 0.3, 0.85, 0.9]),
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(kro, [0.7, 0.7, 0.0, 0.0], atol=1e-5)

    def test_a_value_at_the_critical_saturation_is_reached_there(self) -> None:
        table = make_oil_water("water")
        endpoints = make_endpoints(
            table,
            make_gas_oil("gas"),
            maximum_water_relperm=0.9,
            water_relperm_at_critical_oil=0.4,
            critical_oil_water=0.25,
        )
        # Residual oil 0.25 puts the critical oil point at Sw = 0.75.
        krw, _ = query_oil_water_system(
            table=table,
            water_saturation=np.array([0.75, 0.95]),
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(krw, [0.4, 0.9], atol=1e-5)

    @pytest.mark.parametrize("axis", ["water", "oil"])
    @pytest.mark.parametrize("three_point", [False, True])
    def test_slopes_are_those_of_the_scaled_values(self, axis: str, three_point: bool) -> None:
        table = make_oil_water(axis)
        endpoints = make_endpoints(
            table,
            make_gas_oil("gas"),
            three_point=three_point,
            connate_water=0.25,
            critical_water=0.3,
            maximum_water=0.9,
            critical_oil_water=0.1,
            maximum_water_relperm=0.7,
            water_relperm_at_critical_oil=0.45,
            maximum_oil_relperm=0.85,
            oil_relperm_at_critical_water=0.6,
        )
        points = np.linspace(0.33, 0.8, 19)
        step = 1e-6
        slopes = query_oil_water_system(
            table=table,
            water_saturation=points,
            derivative=True,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        up = query_oil_water_system(
            table=table, water_saturation=points + step, endpoints=endpoints, axis_buffers=SCRATCH
        )
        down = query_oil_water_system(
            table=table, water_saturation=points - step, endpoints=endpoints, axis_buffers=SCRATCH
        )
        for slope, high, low in zip(slopes, up, down, strict=True):
            np.testing.assert_allclose(slope, (high - low) / (2.0 * step), atol=2e-4)


class TestScaledGasOilCurves:
    """The gas-oil curves are scaled in the cell's own connate water."""

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    def test_gas_flows_from_the_cells_critical_saturation_to_its_maximum(self, axis: str) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(
            make_oil_water("water"),
            table,
            critical_gas=0.1,
            maximum_gas=0.7,
            maximum_gas_relperm=0.5,
        )
        krg, _ = query_gas_oil_system(
            table=table,
            gas_saturation=np.array([0.05, 0.1, 0.7, 0.75]),
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(krg, [0.0, 0.0, 0.5, 0.5], atol=1e-5)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    def test_oil_stops_at_the_cells_residual_oil_in_its_own_connate_water(self, axis: str) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(
            make_oil_water("water"),
            table,
            connate_water=0.3,
            critical_oil_gas=0.1,
            maximum_oil_relperm=0.8,
        )
        # With connate water 0.3 and residual oil 0.1 the oil stops at Sg = 0.6.
        _, kro = query_gas_oil_system(
            table=table,
            gas_saturation=np.array([0.0, 0.6, 0.65]),
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        np.testing.assert_allclose(kro, [0.8, 0.0, 0.0], atol=1e-5)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    @pytest.mark.parametrize("three_point", [False, True])
    def test_slopes_are_those_of_the_scaled_values(self, axis: str, three_point: bool) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(
            make_oil_water("water"),
            table,
            three_point=three_point,
            connate_water=0.25,
            critical_gas=0.08,
            maximum_gas=0.7,
            critical_oil_gas=0.12,
            maximum_gas_relperm=0.6,
            gas_relperm_at_critical_oil=0.4,
            oil_relperm_at_critical_gas=0.7,
        )
        points = np.linspace(0.1, 0.6, 19)
        step = 1e-6
        slopes = query_gas_oil_system(
            table=table,
            gas_saturation=points,
            connate_water_saturation=SWC,
            derivative=True,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        up = query_gas_oil_system(
            table=table,
            gas_saturation=points + step,
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        down = query_gas_oil_system(
            table=table,
            gas_saturation=points - step,
            connate_water_saturation=SWC,
            endpoints=endpoints,
            axis_buffers=SCRATCH,
        )
        for slope, high, low in zip(slopes, up, down, strict=True):
            np.testing.assert_allclose(slope, (high - low) / (2.0 * step), atol=2e-4)


class TestScaledShape:
    """The result has the shape of the saturations it was given."""

    def test_a_grid_of_saturations_gives_a_grid(self) -> None:
        table = make_oil_water("water")
        endpoints = make_endpoints(table, make_gas_oil("gas"), maximum_water_relperm=0.6)
        grid = np.full((2, 3, 4), 0.5)
        krw, kro = query_oil_water_system(
            table=table, water_saturation=grid, endpoints=endpoints, axis_buffers=SCRATCH
        )
        assert krw.shape == kro.shape == grid.shape


class TestThreePhaseTableScaling:
    """A three-phase table passes the cell's end-points to the mixing rule too."""

    RULES: typing.ClassVar[list[str]] = [
        "min_rule",
        "baker_linear_rule",
        "stone_II_rule",
        "stone_I_rule",
    ]
    SW = np.array([0.3, 0.4, 0.5, 0.35])
    SG = np.array([0.1, 0.2, 0.15, 0.3])

    def make(self, rule: str) -> ThreePhaseRelPermTable:
        return ThreePhaseRelPermTable(
            oil_water_table=make_oil_water("water"),
            gas_oil_table=make_gas_oil("gas"),
            mixing_rule=rule,
        )

    @pytest.mark.parametrize("rule", RULES)
    def test_the_tables_own_end_points_change_nothing(self, rule: str) -> None:
        table = self.make(rule)
        endpoints = make_endpoints(table.oil_water_table, table.gas_oil_table, three_point=True)
        arguments = dict(
            water_saturation=self.SW,
            oil_saturation=1.0 - self.SW - self.SG,
            gas_saturation=self.SG,
        )
        plain, scaled = (
            table.evaluate(**arguments),
            table.evaluate(**arguments, endpoints=endpoints, axis_buffers=SCRATCH),
        )
        for phase in ("water", "oil", "gas"):
            np.testing.assert_allclose(scaled[phase], plain[phase], atol=1e-9)
        plain_slopes = table.derivatives(**arguments)
        scaled_slopes = table.derivatives(**arguments, endpoints=endpoints, axis_buffers=SCRATCH)
        for name, value in plain_slopes.items():
            np.testing.assert_allclose(scaled_slopes[name], value, atol=1e-7, err_msg=name)

    @pytest.mark.parametrize("rule", RULES)
    def test_the_oil_maximum_scales_the_mixed_oil_relative_permeability(self, rule: str) -> None:
        table = self.make(rule)
        endpoints = make_endpoints(
            table.oil_water_table, table.gas_oil_table, maximum_oil_relperm=0.5
        )
        arguments = dict(
            water_saturation=np.array([0.2]),
            oil_saturation=np.array([0.8]),
            gas_saturation=np.array([0.0]),
        )
        kro = table.evaluate(**arguments, endpoints=endpoints, axis_buffers=SCRATCH)["oil"]
        assert kro[0] == pytest.approx(0.5, abs=1e-6)


def make_gas_water(axis: str) -> TwoPhaseRelPermTable:
    krw = 0.8 * np.clip((WATER_SATURATIONS - 0.25) / 0.7, 0.0, 1.0) ** 2
    krg = 0.9 * np.clip((0.75 - WATER_SATURATIONS) / 0.55, 0.0, 1.0) ** 1.5
    if axis == "water":
        return TwoPhaseRelPermTable(
            wetting_phase="water",
            non_wetting_phase="gas",
            reference_saturation=WATER_SATURATIONS,
            wetting_phase_relative_permeability=krw,
            non_wetting_phase_relative_permeability=krg,
            reference_phase="wetting",
            dtype=np.float64,
            curve_interpolation="smooth",
        )
    return TwoPhaseRelPermTable(
        wetting_phase="water",
        non_wetting_phase="gas",
        reference_saturation=(1.0 - WATER_SATURATIONS)[::-1],
        wetting_phase_relative_permeability=krw[::-1],
        non_wetting_phase_relative_permeability=krg[::-1],
        reference_phase="non_wetting",
        dtype=np.float64,
        curve_interpolation="smooth",
    )


def own_endpoints(table: TwoPhaseRelPermTable, *, three_point: bool = False) -> CellEndpoints:
    """The end-points a cell takes from its two-phase table, with no vertical value."""
    return get_table_endpoints(table=table, three_point=three_point)


CASES = [
    ("oil_water", "water"),
    ("oil_water", "oil"),
    ("gas_oil", "gas"),
    ("gas_oil", "oil"),
    ("gas_water", "water"),
    ("gas_water", "gas"),
]


def make_system_table(system: str, axis: str) -> TwoPhaseRelPermTable:
    if system == "gas_oil" and axis == "oil":
        # A deck with no water indexes its gas-oil table by `So = 1 - Sg`
        gas = make_gas_oil("gas")
        return TwoPhaseRelPermTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=(1.0 - GAS_SATURATIONS)[::-1],
            wetting_phase_relative_permeability=gas.wetting_phase_relative_permeability[::-1],
            non_wetting_phase_relative_permeability=gas.non_wetting_phase_relative_permeability[
                ::-1
            ],
            reference_phase="wetting",
            dtype=np.float64,
            curve_interpolation="smooth",
        )
    return {"oil_water": make_oil_water, "gas_oil": make_gas_oil, "gas_water": make_gas_water}[
        system
    ](axis)


def system_path(
    system: str, points: NumberArray[OneDimension]
) -> tuple[dict[str, NumberArray[OneDimension]], tuple[float, float, float]]:
    """The three saturations along the system, and how each moves with `points`."""
    nothing = 0.0 * points
    if system == "oil_water":
        return dict(
            water_saturation=points, oil_saturation=1.0 - points, gas_saturation=nothing
        ), (1.0, -1.0, 0.0)
    if system == "gas_oil":
        return dict(
            water_saturation=nothing, oil_saturation=1.0 - points, gas_saturation=points
        ), (0.0, -1.0, 1.0)
    return dict(water_saturation=points, oil_saturation=nothing, gas_saturation=1.0 - points), (
        1.0,
        0.0,
        -1.0,
    )


class TestTwoPhaseTableScaling:
    """A deck with two phases scales its two-phase table as the matching half of a three-phase one."""

    @pytest.mark.parametrize(("system", "axis"), CASES)
    def test_the_tables_own_end_points_change_nothing(self, system: str, axis: str) -> None:
        table = make_system_table(system, axis)
        saturations, _ = system_path(system, np.linspace(0.32, 0.68, 9))
        scaling = dict(endpoints=own_endpoints(table), axis_buffers=SCRATCH)
        for name, values in table.evaluate(**saturations).items():
            np.testing.assert_allclose(
                table.evaluate(**saturations, **scaling)[name], values, atol=1e-4, err_msg=name
            )
        for name, values in table.derivatives(**saturations).items():
            np.testing.assert_allclose(
                table.derivatives(**saturations, **scaling)[name], values, atol=1e-3, err_msg=name
            )

    @pytest.mark.parametrize(("system", "axis"), CASES)
    @pytest.mark.parametrize("three_point", [False, True])
    def test_slopes_along_the_system_are_those_of_the_scaled_values(
        self, system: str, axis: str, three_point: bool
    ) -> None:
        table = make_system_table(system, axis)
        endpoints = own_endpoints(table, three_point=three_point)._replace(
            critical_water=np.array([0.29]),
            critical_gas=np.array([0.07]),
            critical_oil_water=np.array([0.17]),
            maximum_water_relperm=np.array([0.55]),
            maximum_oil_relperm=np.array([0.85]),
            maximum_gas_relperm=np.array([0.7]),
            water_relperm_at_critical_oil=np.array([0.2 if three_point else np.nan]),
        )
        points = np.array([0.34, 0.43, 0.52, 0.61, 0.66])
        step = 1e-6
        scaling = dict(endpoints=endpoints, axis_buffers=SCRATCH)
        saturations, rates = system_path(system, points)
        slopes = table.derivatives(**saturations, **scaling)
        shifted_up, _ = system_path(system, points + step)
        shifted_down, _ = system_path(system, points - step)
        up = table.evaluate(**shifted_up, **scaling)
        down = table.evaluate(**shifted_down, **scaling)
        for phase, key in (("water", "w"), ("oil", "o"), ("gas", "g")):
            total = sum(
                rate * slopes[f"dkr{key}_ds{wrt}"]
                for rate, wrt in zip(rates, ("w", "o", "g"), strict=True)
            )
            numerical = (np.asarray(up[phase]) - np.asarray(down[phase])) / (2 * step)
            np.testing.assert_allclose(total, numerical, atol=2e-5, err_msg=phase)

    def test_gas_water_curves_reach_the_cells_maxima_at_the_cells_upper_saturations(self) -> None:
        table = make_gas_water("water")
        endpoints = own_endpoints(table)._replace(
            maximum_water=np.array([0.95]),
            maximum_gas=np.array([0.7]),
            maximum_water_relperm=np.array([0.5]),
            maximum_gas_relperm=np.array([0.6]),
        )
        scaling = dict(endpoints=endpoints, axis_buffers=SCRATCH)
        at_water_maximum = table.evaluate(
            water_saturation=np.array([0.95]),
            oil_saturation=np.zeros(1),
            gas_saturation=np.array([0.05]),
            **scaling,
        )
        at_gas_maximum = table.evaluate(
            water_saturation=np.array([0.3]),
            oil_saturation=np.zeros(1),
            gas_saturation=np.array([0.7]),
            **scaling,
        )
        assert at_water_maximum["water"][0] == pytest.approx(0.5)
        assert at_gas_maximum["gas"][0] == pytest.approx(0.6)


class TestFusedScaledRead:
    """Reading and scaling in one pass gives what reading the table and scaling it in parts does."""

    SCALED: typing.ClassVar[dict[str, float]] = dict(
        connate_water=0.25,
        critical_water=0.3,
        maximum_water=0.9,
        critical_oil_water=0.1,
        maximum_water_relperm=0.7,
        water_relperm_at_critical_oil=0.45,
        maximum_oil_relperm=0.85,
        oil_relperm_at_critical_water=0.6,
        maximum_gas_relperm=0.8,
        gas_relperm_at_critical_oil=0.3,
        oil_relperm_at_critical_gas=0.5,
    )

    @pytest.fixture
    def by_parts(self, monkeypatch: pytest.MonkeyPatch) -> typing.Callable[..., typing.Any]:
        from bores.blackoil.satfunc.relperm import scaled

        fused = scaled.scale_phase

        def run(query: typing.Callable[[], typing.Any]) -> tuple[typing.Any, typing.Any]:
            fused_result = query()
            with monkeypatch.context() as patch:
                patch.setattr(
                    scaled,
                    "scale_phase",
                    lambda *, axis_buffers, saturation, **kwargs: scaled.scale_phase_by_parts(
                        axes=(
                            axis_buffers.axis_saturation[: saturation.shape[0]],
                            axis_buffers.axis_slope[: saturation.shape[0]],
                        ),
                        saturation=saturation,
                        **kwargs,
                    ),
                )
                parts_result = query()
            assert fused is scaled.scale_phase
            return fused_result, parts_result

        return run

    @pytest.mark.parametrize("axis", ["water", "oil"])
    @pytest.mark.parametrize("three_point", [False, True])
    @pytest.mark.parametrize("derivative", [False, True])
    @pytest.mark.parametrize("floored", [False, True])
    @pytest.mark.parametrize("cells", [23, 5000])
    def test_oil_water_system(
        self, by_parts, axis: str, three_point: bool, derivative: bool, floored: bool, cells: int
    ) -> None:
        import attrs

        table = make_oil_water(axis)
        if floored:
            table = attrs.evolve(
                table, minimum_wetting_relperm=1e-3, minimum_non_wetting_relperm=2e-3
            )
        endpoints = make_endpoints(
            table, make_gas_oil("gas"), three_point=three_point, **self.SCALED
        )
        points = np.linspace(0.1, 1.05, cells)  # beyond both ends of the table too
        fused, parts = by_parts(
            lambda: query_oil_water_system(
                table=table,
                water_saturation=points,
                derivative=derivative,
                endpoints=endpoints,
                axis_buffers=make_table_axis_buffers(size=cells, dtype=np.float64),
            )
        )
        for found, expected in zip(fused, parts, strict=True):
            np.testing.assert_array_equal(found, expected)

    @pytest.mark.parametrize("axis", ["gas", "oil"])
    @pytest.mark.parametrize("three_point", [False, True])
    @pytest.mark.parametrize("derivative", [False, True])
    @pytest.mark.parametrize("cells", [23, 5000])
    def test_gas_oil_system(
        self, by_parts, axis: str, three_point: bool, derivative: bool, cells: int
    ) -> None:
        table = make_gas_oil(axis)
        endpoints = make_endpoints(
            make_oil_water("water"), table, three_point=three_point, **self.SCALED
        )
        points = np.linspace(-0.02, 0.85, cells)
        fused, parts = by_parts(
            lambda: query_gas_oil_system(
                table=table,
                gas_saturation=points,
                connate_water_saturation=SWC,
                derivative=derivative,
                endpoints=endpoints,
                axis_buffers=make_table_axis_buffers(size=cells, dtype=np.float64),
            )
        )
        for found, expected in zip(fused, parts, strict=True):
            np.testing.assert_array_equal(found, expected)
