"""Tests for `bores.blackoil.satfunc.relperm.hysteresis.base`: hysteresis read in each cell's frame.

A hysteresis table given end-points scales its drainage curves to the cell's drainage end-points
and its imbibition curves to the cell's imbibition ones, and works its scanning curves out between
the two scaled curves.
"""

import numpy as np
import pytest

from bores.blackoil.satfunc.hysteresis import HysteresisOptions, as_hysteresis_relperm_table
from bores.blackoil.satfunc.relperm.hysteresis.base import HysteresisRelPermTable
from bores.blackoil.satfunc.relperm.hysteresis.land import trap_scanning_saturation
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, make_table_axis_buffers
from bores.blackoil.satfunc.scaling.factories import get_table_endpoints
from bores.types import (
    BooleanArray,
    FloatArray,
    Number,
    OneDimension,
    RelPermHysteresisModel,
)
from tests.blackoil.satfunc.relperm.hysteresis.test_blended import _tabular
from tests.blackoil.satfunc.relperm.hysteresis.test_scaled import _imbibition_table

CONNATE_WATER = 0.2
MODELS = [
    RelPermHysteresisModel.KILLOUGH,
    RelPermHysteresisModel.KILLOUGH_BLENDED,
    RelPermHysteresisModel.CARLSON,
]
History = dict[str, BooleanArray[OneDimension] | FloatArray[OneDimension]]


def make_table(
    model: RelPermHysteresisModel, *, wetting: bool = False
) -> tuple[HysteresisRelPermTable, ThreePhaseRelPermTable, ThreePhaseRelPermTable]:
    drainage = _tabular("baker_linear_rule")
    imbibition = _imbibition_table()
    table = as_hysteresis_relperm_table(
        drainage=drainage,
        imbibition=imbibition,
        options=HysteresisOptions(relperm_model=model, wetting_phase_uses_imbibition=wetting),
    )
    return table, drainage, imbibition


def gas_history(peak: FloatArray[OneDimension]) -> History:
    return dict(
        max_gas_saturation=peak,
        gas_imbibition_flag=np.zeros(peak.size, dtype=bool),
        gas_reversal_saturation=peak,
        min_gas_saturation=np.zeros(peak.size),
    )


def water_history(minimum: FloatArray[OneDimension]) -> History:
    return dict(
        max_water_saturation=np.full(minimum.size, 0.7),
        water_imbibition_flag=np.ones(minimum.size, dtype=bool),
        water_reversal_saturation=minimum,
        min_water_saturation=minimum,
    )


def evaluate(
    table: HysteresisRelPermTable,
    water: FloatArray[OneDimension],
    gas: FloatArray[OneDimension],
    history: History,
    drainage: CellEndpoints | None = None,
    imbibition: CellEndpoints | None = None,
) -> tuple[dict[str, FloatArray[OneDimension]], dict[str, FloatArray[OneDimension]]]:
    scaling = {}
    if drainage is not None:
        scaling = dict(
            endpoints=drainage,
            imbibition_endpoints=imbibition,
            axis_buffers=make_table_axis_buffers(size=water.size, dtype=np.float64),
        )
    values, slopes = table.evaluate_with_derivatives(
        water_saturation=water,
        oil_saturation=1.0 - water - gas,
        gas_saturation=gas,
        **history,
        **scaling,
    )
    assert slopes is not None
    return values, slopes


def scanning_gas(count: int = 12) -> tuple[FloatArray[OneDimension], History]:
    """Gas falling from its peak at the connate water, scanning in every cell."""
    peak = np.linspace(0.3, 0.45, count)
    return peak - np.linspace(0.01, 0.12, count), gas_history(peak)


def scanning_water(count: int = 12) -> tuple[FloatArray[OneDimension], History]:
    """Water rising from its minimum without gas, scanning oil in every cell."""
    minimum = np.linspace(0.25, 0.35, count)
    return minimum + np.linspace(0.01, 0.15, count), water_history(minimum)


class TestTablesAsTheirOwnEndpoints:
    """Cells whose end-points are their tables' read the hysteresis table as it is."""

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("wetting", [False, True])
    @pytest.mark.parametrize("system", ["gas", "oil"])
    def test_the_scanning_curves_are_unchanged(
        self, model: RelPermHysteresisModel, wetting: bool, system: str
    ) -> None:
        table, drainage, imbibition = make_table(model, wetting=wetting)
        if system == "gas":
            gas, history = scanning_gas()
            water = np.full(gas.size, CONNATE_WATER)
        else:
            water, history = scanning_water()
            gas = np.zeros(water.size)
        plain, plain_slopes = evaluate(table, water, gas, history)
        scaled, scaled_slopes = evaluate(
            table,
            water,
            gas,
            history,
            drainage=get_table_endpoints(drainage),
            imbibition=get_table_endpoints(imbibition),
        )
        # The scan must be active, or the comparison says nothing about it.
        assert not np.allclose(plain[system], evaluate(table, water, gas, {})[0][system])
        # Carlson finds a cell's translation on a tabulated envelope of its imbibition curve
        # rather than on the curve itself, which costs it a little more.
        for name in plain:
            np.testing.assert_allclose(scaled[name], plain[name], atol=2e-5)
        for name in plain_slopes:
            np.testing.assert_allclose(scaled_slopes[name], plain_slopes[name], atol=5e-4)


class TestScaledMaximumRelativePermeability:
    """Scaling both curves to twice their largest gas relative permeability doubles the scan."""

    @pytest.mark.parametrize("model", MODELS)
    def test_twice_the_maximum_doubles_drainage_and_scanning_gas(
        self, model: RelPermHysteresisModel
    ) -> None:
        table, drainage, imbibition = make_table(model)
        gas, history = scanning_gas()
        water = np.full(gas.size, CONNATE_WATER)
        maximum = 1.0 - CONNATE_WATER

        def doubled(of: ThreePhaseRelPermTable) -> CellEndpoints:
            top = of.evaluate(CONNATE_WATER, 0.0, maximum)["gas"]
            return get_table_endpoints(of)._replace(
                maximum_gas_relperm=np.full(1, 2.0 * float(top))
            )

        plain, _ = evaluate(table, water, gas, history)
        scaled, _ = evaluate(
            table, water, gas, history, drainage=doubled(drainage), imbibition=doubled(imbibition)
        )
        assert np.all(plain["gas"] > 0.0)
        np.testing.assert_allclose(scaled["gas"], 2.0 * plain["gas"], rtol=1e-4, atol=1e-9)
        peak = history["max_gas_saturation"]
        at_peak, _ = evaluate(
            table, water, peak, history, drainage=doubled(drainage), imbibition=doubled(imbibition)
        )
        np.testing.assert_allclose(
            at_peak["gas"],
            2.0 * drainage.evaluate(water, 1.0 - water - peak, peak)["gas"],
            rtol=1e-4,
        )


class TestScaledImbibitionCriticalGas:
    """A cell's own imbibition critical gas moves where its scanning curve traps gas."""

    PEAK = 0.4

    def frames(self, imbibition: ThreePhaseRelPermTable, critical: Number) -> CellEndpoints:
        return get_table_endpoints(imbibition)._replace(critical_gas=np.full(1, critical))

    def zero_gas_saturation(
        self,
        table: HysteresisRelPermTable,
        drainage: ThreePhaseRelPermTable,
        imbibition: CellEndpoints,
    ) -> Number:
        gas = np.linspace(0.0, self.PEAK, 4001)
        water = np.full(gas.size, CONNATE_WATER)
        values, _ = evaluate(
            table,
            water,
            gas,
            gas_history(np.full(gas.size, self.PEAK)),
            drainage=get_table_endpoints(drainage),
            imbibition=imbibition,
        )
        return float(gas[np.flatnonzero(values["gas"] > 0.0)[0]])

    # The blended scheme reads gas below its trapped saturation off the table's own axis, out of
    # range, so its trapping is checked on the kernel instead (`TestCellLandTrapping`).
    @pytest.mark.parametrize(
        "model", [RelPermHysteresisModel.KILLOUGH, RelPermHysteresisModel.CARLSON]
    )
    def test_a_larger_critical_gas_traps_more(self, model: RelPermHysteresisModel) -> None:
        table, drainage, imbibition = make_table(model)
        own = imbibition.get_residual_gas_saturation()
        trapped = [
            self.zero_gas_saturation(table, drainage, self.frames(imbibition, critical))
            for critical in (own, own + 0.05)
        ]
        assert trapped[1] > trapped[0] + 0.01

    @pytest.mark.parametrize("model", MODELS)
    def test_the_scan_leaves_the_scaled_drainage_curve_at_the_reversal(
        self, model: RelPermHysteresisModel
    ) -> None:
        table, drainage, imbibition = make_table(model)
        # The drainage curve is scaled as well: it must be its scaled value the scan starts from.
        cell_drainage = get_table_endpoints(drainage)._replace(
            critical_gas=np.full(1, drainage.get_residual_gas_saturation() + 0.03),
        )
        cell_imbibition = self.frames(imbibition, imbibition.get_residual_gas_saturation() + 0.05)
        water = np.array([CONNATE_WATER, CONNATE_WATER])
        gas = np.array([self.PEAK - 1e-7, self.PEAK])
        values, _ = evaluate(
            table,
            water,
            gas,
            gas_history(np.full(2, self.PEAK)),
            drainage=cell_drainage,
            imbibition=cell_imbibition,
        )
        on_drainage = drainage.evaluate(
            water,
            1.0 - water - gas,
            gas,
            endpoints=cell_drainage,
            axis_buffers=make_table_axis_buffers(size=2, dtype=np.float64),
        )["gas"]
        assert on_drainage[1] != pytest.approx(
            drainage.evaluate(water, 1.0 - water - gas, gas)["gas"][1]
        )
        np.testing.assert_allclose(values["gas"], on_drainage[1], rtol=1e-4)

    def test_killough_traps_the_land_saturation_of_the_cell(self) -> None:
        table, drainage, imbibition = make_table(RelPermHysteresisModel.KILLOUGH)
        cell = get_table_endpoints(drainage)
        drainage_critical = float(cell.critical_gas[0])
        critical = imbibition.get_residual_gas_saturation() + 0.05
        largest = 1.0 - float(cell.connate_water[0]) - float(cell.critical_oil_gas[0])
        coefficient = 1.0 / (critical - drainage_critical) - 1.0 / (largest - drainage_critical)
        excess = self.PEAK - drainage_critical
        expected = drainage_critical + excess / (1.0 + coefficient * excess)
        found = self.zero_gas_saturation(table, drainage, self.frames(imbibition, critical))
        assert found == pytest.approx(expected, abs=2e-4)


class TestScaledDerivatives:
    """The derivatives of a scaled scan are those of its values."""

    STEP = 1e-6

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("system", ["gas", "oil"])
    def test_they_match_central_differences(
        self, model: RelPermHysteresisModel, system: str
    ) -> None:
        table, drainage, imbibition = make_table(model, wetting=True)
        cell_drainage = get_table_endpoints(drainage)._replace(
            critical_gas=np.full(1, drainage.get_residual_gas_saturation() + 0.02),
            critical_oil_water=np.full(1, drainage.get_residual_oil_saturation_water() + 0.02),
            maximum_gas_relperm=np.full(1, 0.7),
        )
        cell_imbibition = get_table_endpoints(imbibition)._replace(
            critical_gas=np.full(1, imbibition.get_residual_gas_saturation() + 0.03),
            critical_oil_water=np.full(1, imbibition.get_residual_oil_saturation_water() - 0.03),
            maximum_oil_relperm=np.full(1, 0.6),
        )
        if system == "gas":
            gas, history = scanning_gas(6)
            water = np.full(gas.size, CONNATE_WATER)
            names = {"water": "dkrw_dsg", "oil": "dkro_dsg", "gas": "dkrg_dsg"}
            # Gas moves against oil, with water fixed.
            step = (np.zeros(gas.size), -self.STEP, self.STEP)
        else:
            water, history = scanning_water(6)
            gas = np.zeros(water.size)
            names = {"water": "dkrw_dsw", "oil": "dkro_dsw", "gas": "dkrg_dsw"}
            step = (self.STEP, -self.STEP, np.zeros(water.size))

        def at(sign: int) -> dict[str, FloatArray[OneDimension]]:
            sw, so, sg = (
                water + sign * step[0],
                1.0 - water - gas + sign * step[1],
                gas + sign * step[2],
            )
            return table.evaluate(
                sw,
                so,
                sg,
                **history,
                endpoints=cell_drainage,
                imbibition_endpoints=cell_imbibition,
                axis_buffers=make_table_axis_buffers(size=sw.size, dtype=np.float64),
            )

        _, slopes = evaluate(
            table, water, gas, history, drainage=cell_drainage, imbibition=cell_imbibition
        )
        up, down = at(1), at(-1)
        other = "dkr{}_dso"
        for phase, name in names.items():
            fd = (up[phase] - down[phase]) / (2 * self.STEP)
            analytic = slopes[name] - slopes[other.format(name[3])]
            np.testing.assert_allclose(analytic, fd, atol=1e-4, rtol=1e-4)


class TestCellLandTrapping:
    """Land traps gas in each cell by that cell's own critical and largest saturation."""

    def test_each_cell_traps_by_its_own_coefficient(self) -> None:
        reversal = np.array([0.4, 0.4, 0.3])
        most_trapped = np.array([0.15, 0.25, 0.25])
        largest = np.array([0.65, 0.65, 0.55])
        saturation = reversal - 0.05
        trapped = np.empty(3)
        mapped = np.empty(3)
        scale = np.empty(3)
        trap_scanning_saturation(
            size=3,
            saturation=saturation,
            reversal_saturation=reversal,
            other_saturation=np.zeros(3),
            from_remaining_oil=False,
            on_wetting_axis=False,
            maximum_trapped_saturation=most_trapped,
            maximum_saturation=largest,
            curve_start=0.1,
            curve_end=0.6,
            land_epsilon=1e-9,
            span_epsilon=1e-9,
            out_trapped_saturation=trapped,
            out_saturation=mapped,
            out_scale=scale,
        )
        coefficient = 1.0 / most_trapped - 1.0 / largest
        expected = reversal / (1.0 + coefficient * reversal)
        np.testing.assert_allclose(trapped, expected, rtol=1e-12)
        # The cell's span from its trapped gas to its reversal lands on the curve's span.
        np.testing.assert_allclose(mapped, 0.1 + (saturation - expected) * scale, rtol=1e-12)
        np.testing.assert_allclose(scale, 0.5 / (reversal - expected), rtol=1e-12)


class TestCarlsonTranslationReuse:
    """What a cell's translation depends on is worked out once, never at the cost of an answer."""

    def cell_frames(self, drainage, imbibition):
        cell_drainage = get_table_endpoints(drainage)._replace(
            critical_gas=np.full(1, drainage.get_residual_gas_saturation() + 0.02),
            maximum_gas_relperm=np.full(1, 0.7),
        )
        cell_imbibition = get_table_endpoints(imbibition)._replace(
            critical_gas=np.full(1, imbibition.get_residual_gas_saturation() + 0.03),
            critical_oil_water=np.full(1, imbibition.get_residual_oil_saturation_water() - 0.03),
            maximum_oil_relperm=np.full(1, 0.6),
        )
        return cell_drainage, cell_imbibition

    @pytest.mark.parametrize("system", ["gas", "oil"])
    def test_a_table_that_has_seen_the_history_answers_as_a_fresh_one(self, system: str) -> None:
        model = RelPermHysteresisModel.CARLSON
        used, drainage, imbibition = make_table(model, wetting=True)
        frames = self.cell_frames(drainage, imbibition)
        scanning = scanning_gas if system == "gas" else scanning_water

        def fresh(water, gas, history):
            table, _, _ = make_table(model, wetting=True)
            return evaluate(table, water, gas, history, *frames)

        def pair(saturation, history):
            if system == "gas":
                return np.full(saturation.size, CONNATE_WATER), saturation, history
            return saturation, np.zeros(saturation.size), history

        saturation, history = scanning()
        # The same history at other saturations reuses the translation worked out for the first
        for scale in (1.0, 0.97, 1.02):
            water, gas, _ = pair(saturation * scale if system == "gas" else saturation, history)
            if system == "oil":
                water = saturation * scale
            reused = evaluate(used, water, gas, history, *frames)
            expected = fresh(water, gas, history)
            for found, wanted in zip(reused, expected, strict=True):
                for name in wanted:
                    np.testing.assert_array_equal(found[name], wanted[name], err_msg=name)

        # A new reversal replaces the translation
        saturation, history = scanning(saturation.size + 3)
        water, gas, _ = pair(saturation, history)
        reused = evaluate(used, water, gas, history, *frames)
        expected = fresh(water, gas, history)
        for found, wanted in zip(reused, expected, strict=True):
            for name in wanted:
                np.testing.assert_array_equal(found[name], wanted[name], err_msg=name)


class TestThreePhaseScanDerivatives:
    """In a cell with water and gas both mobile, the slopes are those of the values."""

    STEP = 1e-6

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("scaled", [False, True])
    @pytest.mark.parametrize("moves", ["water", "gas"])
    def test_oil_slopes_match_central_differences_against_oil(
        self, model: RelPermHysteresisModel, scaled: bool, moves: str
    ) -> None:
        table, drainage, imbibition = make_table(model, wetting=True)
        frames: tuple = ()
        if scaled:
            frames = (get_table_endpoints(drainage), get_table_endpoints(imbibition))
        peak = np.linspace(0.30, 0.42, 5)
        gas = peak - np.linspace(0.02, 0.08, 5)
        water = np.full(5, 0.32)
        history = gas_history(peak)

        def kro(sw, sg):
            values, _ = evaluate(table, sw, sg, history, *frames)
            return values["oil"]

        _, slopes = evaluate(table, water, gas, history, *frames)
        h = self.STEP
        if moves == "gas":
            numerical = (kro(water, gas + h) - kro(water, gas - h)) / (2 * h)
            analytic = slopes["dkro_dsg"] - slopes["dkro_dso"]
        else:
            numerical = (kro(water + h, gas) - kro(water - h, gas)) / (2 * h)
            analytic = slopes["dkro_dsw"] - slopes["dkro_dso"]
        np.testing.assert_allclose(analytic, numerical, rtol=1e-4, atol=1e-5)
