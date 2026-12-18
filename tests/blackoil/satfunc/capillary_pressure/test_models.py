import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.models import (
    BrooksCoreyCapillaryPressureTable,
    LeverettJCapillaryPressureTable,
    VanGenuchtenCapillaryPressureTable,
)
from bores.blackoil.satfunc.capillary_pressure.tables import ThreePhaseCapillaryPressureTable
from bores.blackoil.satfunc.tables import as_three_phase_capillary_pressure_table
from bores.types import FloatArray, FluidPhase, Number, OneDimension, Wettability

ENDPOINTS = {
    "irreducible_water_saturation": 0.2,
    "residual_oil_saturation_water": 0.25,
    "residual_oil_saturation_gas": 0.15,
    "residual_gas_saturation": 0.05,
}

SWC = ENDPOINTS["irreducible_water_saturation"]

# Distinct oil-wet parameters and an unbalanced blend, so the mixed-wet curves are not zero

MODEL_OPTIONS = {
    "brooks_corey": (
        BrooksCoreyCapillaryPressureTable,
        {
            "oil_water_entry_pressure_oil_wet": 3.0,
            "oil_water_pore_size_distribution_index_oil_wet": 1.5,
            "mixed_wet_water_fraction": 0.7,
        },
    ),
    "van_genuchten": (
        VanGenuchtenCapillaryPressureTable,
        {
            "oil_water_alpha_oil_wet": 0.02,
            "oil_water_n_oil_wet": 2.5,
            "mixed_wet_water_fraction": 0.7,
        },
    ),
    "leverett_j": (LeverettJCapillaryPressureTable, {"mixed_wet_water_fraction": 0.7}),
}


def _model(
    name: str, wettability: Wettability = Wettability.WATER_WET
) -> (
    BrooksCoreyCapillaryPressureTable
    | LeverettJCapillaryPressureTable
    | VanGenuchtenCapillaryPressureTable
):
    cls, options = MODEL_OPTIONS[name]
    return cls(**ENDPOINTS, **options, wettability=wettability)


def _points(count: int = 25, seed: int = 5) -> list[tuple[Number, Number, Number]]:
    rng = np.random.default_rng(seed)
    points = []
    while len(points) < count:
        sw, sg = rng.uniform(0.26, 0.64), rng.uniform(0.08, 0.5)
        if 1.0 - sw - sg > 0.1:
            points.append((sw, 1.0 - sw - sg, sg))
    return points


def _pressures(
    table: BrooksCoreyCapillaryPressureTable
    | LeverettJCapillaryPressureTable
    | ThreePhaseCapillaryPressureTable
    | VanGenuchtenCapillaryPressureTable,
    sw: Number,
    so: Number,
    sg: Number,
) -> np.ndarray:
    result = table.evaluate(sw, so, sg)
    return np.array([float(result["oil_water"]), float(result["gas_oil"])])


def _assert_derivatives_match_finite_differences(
    table: BrooksCoreyCapillaryPressureTable
    | LeverettJCapillaryPressureTable
    | ThreePhaseCapillaryPressureTable
    | VanGenuchtenCapillaryPressureTable,
    points: list[tuple[Number, Number, Number]],
    step: Number = 1e-6,
    tolerance: Number = 1e-5,
) -> None:
    """
    The solver uses the derivatives with respect to the independent `Sw` and `Sg`:
    `dpcow_dsw - dpcow_dso`, `-dpcow_dso`, `-dpcgo_dso` and `dpcgo_dsg - dpcgo_dso`.
    """
    for sw, so, sg in points:
        d = {key: float(value) for key, value in table.derivatives(sw, so, sg).items()}
        analytical = np.array([
            d["dpcow_dsw"] - d["dpcow_dso"],
            -d["dpcow_dso"],
            -d["dpcgo_dso"],
            d["dpcgo_dsg"] - d["dpcgo_dso"],
        ])
        along_sw = (
            _pressures(table, sw + step, so - step, sg)
            - _pressures(table, sw - step, so + step, sg)
        ) / (2 * step)
        along_sg = (
            _pressures(table, sw, so - step, sg + step)
            - _pressures(table, sw, so + step, sg - step)
        ) / (2 * step)
        numerical = np.array([along_sw[0], along_sg[0], along_sw[1], along_sg[1]])
        error = np.abs(analytical - numerical) / np.maximum(1.0, np.abs(numerical))
        assert error.max() < tolerance, (
            f"at (Sw, So, Sg) = {(sw, so, sg)}: analytical {analytical}, numerical {numerical}"
        )


SGR = ENDPOINTS["residual_gas_saturation"]

SORG = ENDPOINTS["residual_oil_saturation_gas"]

MOBILE_GAS_MAX = 1.0 - SWC - SORG  # gas saturation at which the liquid is exhausted


def brooks_corey_capillary_arguments() -> dict[str, FloatArray[OneDimension]]:
    from bores.types import Wettability

    sw = np.array([0.2, 0.2 + 1e-9, 0.3, 0.6])

    def full(value: Number) -> FloatArray[OneDimension]:
        return np.full_like(sw, value)

    return dict(
        water_saturation=sw,
        oil_saturation=1.0 - sw,
        gas_saturation=np.zeros_like(sw),
        irreducible_water_saturation=full(0.2),
        residual_oil_saturation_water=full(0.2),
        residual_oil_saturation_gas=full(0.1),
        residual_gas_saturation=full(0.05),
        wettability=Wettability.WATER_WET,
        oil_water_entry_pressure_water_wet=2.0,
        oil_water_entry_pressure_oil_wet=1.0,
        oil_water_pore_size_distribution_index_water_wet=2.0,
        oil_water_pore_size_distribution_index_oil_wet=2.0,
        gas_oil_entry_pressure=1.0,
        gas_oil_pore_size_distribution_index=2.0,
    )


@pytest.mark.parametrize("wettability", list(Wettability), ids=lambda w: w.name)
@pytest.mark.parametrize("name", list(MODEL_OPTIONS))
def test_model_derivatives_match_finite_differences(name: str, wettability: Wettability) -> None:
    _assert_derivatives_match_finite_differences(_model(name, wettability), _points())


def test_mixed_wet_curve_is_not_trivially_zero() -> None:
    for name in MODEL_OPTIONS:
        assert abs(_pressures(_model(name, Wettability.MIXED_WET), 0.4, 0.4, 0.2)[0]) > 1e-6


@pytest.mark.parametrize("name", list(MODEL_OPTIONS))
class TestTabularConversion:
    def test_matches_the_analytic_model(self, name: str) -> None:
        model = _model(name)
        table = as_three_phase_capillary_pressure_table(
            model, n_points=400, n_endpoint_extra=0, dtype=np.float64
        )
        for point in _points():
            np.testing.assert_allclose(
                _pressures(table, *point), _pressures(model, *point), rtol=1e-2
            )

    def test_pcow_depends_on_sw_only_and_pcgo_on_sg_only(self, name: str) -> None:
        table = as_three_phase_capillary_pressure_table(
            _model(name), n_points=300, n_endpoint_extra=0, dtype=np.float64
        )
        assert _pressures(table, 0.4, 0.6, 0.0)[0] == pytest.approx(
            _pressures(table, 0.4, 0.4, 0.2)[0]
        )
        assert _pressures(table, 0.2, 0.6, 0.2)[1] == pytest.approx(
            _pressures(table, 0.4, 0.4, 0.2)[1]
        )

    def test_orientation_does_not_change_the_pressures(self, name: str) -> None:
        """A table is queried at its own system's saturations whatever its reference axis."""
        model = _model(name)
        default = as_three_phase_capillary_pressure_table(
            model, n_points=500, n_endpoint_extra=0, dtype=np.float64
        )
        reoriented = as_three_phase_capillary_pressure_table(
            model,
            n_points=500,
            n_endpoint_extra=0,
            dtype=np.float64,
            oil_water_reference_phase="non_wetting",
            gas_oil_reference_phase="wetting",
        )
        assert reoriented.oil_water_table.get_reference_axis_phase() == FluidPhase.OIL
        assert reoriented.gas_oil_table.get_reference_axis_phase() == FluidPhase.OIL
        for point in _points():
            np.testing.assert_allclose(
                _pressures(reoriented, *point), _pressures(default, *point), rtol=1e-9
            )

    @pytest.mark.parametrize("oriented", [False, True], ids=["default", "reoriented"])
    def test_tabular_derivatives_match_finite_differences(self, name: str, oriented: bool) -> None:
        options = (
            {"oil_water_reference_phase": "non_wetting", "gas_oil_reference_phase": "wetting"}
            if oriented
            else {}
        )
        table = as_three_phase_capillary_pressure_table(
            _model(name), n_points=500, n_endpoint_extra=0, dtype=np.float64, **options
        )
        _assert_derivatives_match_finite_differences(table, _points())


@pytest.mark.parametrize("oil_water_reference_phase", ["wetting", "non_wetting"])
def test_connate_water_is_recovered_from_either_axis(oil_water_reference_phase: str) -> None:
    table = as_three_phase_capillary_pressure_table(
        _model("brooks_corey"),
        n_points=300,
        n_endpoint_extra=0,
        oil_water_reference_phase=oil_water_reference_phase,
    )
    assert table.get_connate_water_saturation() == pytest.approx(SWC)
    assert table.oil_water_table.get_connate_water_saturation() == pytest.approx(SWC)


# --------------------------------------------------------------------------------------
# Gas-oil capillary pressure and clipped regions
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(MODEL_OPTIONS))
class TestGasOilCapillaryPressure:
    def test_rises_with_gas_saturation(self, name: str) -> None:
        """Pcgo = Pg - Po grows as gas displaces oil (it is driven by the liquid saturation)."""
        model = _model(name)
        gas_saturations = np.linspace(SGR + 0.01, MOBILE_GAS_MAX - 0.02, 25)
        pcgo = np.array([_pressures(model, SWC, 1.0 - SWC - sg, sg)[1] for sg in gas_saturations])
        assert np.all(np.diff(pcgo) > 0.0)

    def test_is_largest_where_the_oil_is_nearly_exhausted(self, name: str) -> None:
        model = _model(name)
        low = _pressures(model, SWC, 1.0 - SWC - 0.1, 0.1)[1]
        high = _pressures(model, SWC, 1.0 - SWC - 0.6, 0.6)[1]
        assert high > 3.0 * low > 0.0

    def test_does_not_depend_on_water_saturation(self, name: str) -> None:
        model = _model(name)
        assert _pressures(model, 0.3, 0.5, 0.2)[1] == pytest.approx(
            _pressures(model, 0.45, 0.35, 0.2)[1]
        )

    def test_brooks_corey_is_zero_without_mobile_gas(self, name: str) -> None:
        if name != "brooks_corey":
            pytest.skip("Only the Brooks-Corey model sets Pc to zero at full liquid saturation")
        assert _pressures(_model(name), 0.4, 0.57, 0.03)[1] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", list(MODEL_OPTIONS))
@pytest.mark.parametrize(
    ("label", "point"),
    [
        ("no mobile gas", (0.4, 0.57, 0.03)),
        ("gas above the mobile range", (0.3, 0.01, 0.69)),
        ("water below connate", (0.15, 0.55, 0.3)),
        ("water above the mobile range", (0.76, 0.2, 0.04)),
    ],
)
def test_derivative_vanishes_where_the_value_is_clipped(
    name: str, label: str, point: tuple[Number, Number, Number]
) -> None:
    """
    Where the saturation is clipped the curve is flat, so its slope is exactly zero. A slope
    taken at the clipping value would be enormous (e.g. -5e9 for Brooks-Corey at connate water).
    """
    model = _model(name)
    derivatives = {k: float(v) for k, v in model.derivatives(*point).items()}
    sw, so, sg = point
    step = 1e-6
    numerical_sw = (
        _pressures(model, sw + step, so - step, sg) - _pressures(model, sw - step, so + step, sg)
    ) / (2 * step)
    numerical_sg = (
        _pressures(model, sw, so - step, sg + step) - _pressures(model, sw, so + step, sg - step)
    ) / (2 * step)
    analytical_sw = (
        derivatives["dpcow_dsw"] - derivatives["dpcow_dso"],
        -derivatives["dpcgo_dso"],
    )
    analytical_sg = (
        -derivatives["dpcow_dso"],
        derivatives["dpcgo_dsg"] - derivatives["dpcgo_dso"],
    )
    np.testing.assert_allclose(analytical_sw, numerical_sw, atol=1e-6, err_msg=label)
    np.testing.assert_allclose(analytical_sg, numerical_sg, atol=1e-6, err_msg=label)


def test_derivative_at_exactly_connate_water_is_finite_and_flat() -> None:
    """A cell at connate water (the usual initial state) must not feed a huge slope to the Jacobian."""
    for name in MODEL_OPTIONS:
        derivatives = _model(name).derivatives(SWC, 0.5, 0.3)
        assert float(derivatives["dpcow_dsw"]) == pytest.approx(0.0, abs=1e-12)


class TestClosedForms:
    """The water-wet oil-water curves are the textbook functions of the effective water saturation."""

    SW = np.array([0.25, 0.35, 0.5, 0.6, 0.7])

    @staticmethod
    def effective_water_saturation(sw: FloatArray[OneDimension]) -> FloatArray[OneDimension]:
        return (sw - SWC) / (1.0 - SWC - ENDPOINTS["residual_oil_saturation_water"])  # type: ignore[return-value]

    def oil_water_pressure(
        self, table: BrooksCoreyCapillaryPressureTable | VanGenuchtenCapillaryPressureTable
    ) -> FloatArray[OneDimension]:
        sw = self.SW
        result = table.evaluate(
            water_saturation=sw, oil_saturation=1.0 - sw, gas_saturation=np.zeros_like(sw)
        )
        return np.asarray(result["oil_water"])  # type: ignore[return-value]

    def test_brooks_corey_is_entry_pressure_times_effective_saturation_to_minus_one_over_lambda(
        self,
    ) -> None:
        table = BrooksCoreyCapillaryPressureTable(
            **ENDPOINTS,  # type: ignore[arg-type]
            oil_water_entry_pressure_water_wet=5.0,
            oil_water_pore_size_distribution_index_water_wet=2.0,
            wettability=Wettability.WATER_WET,
        )
        expected = 5.0 * self.effective_water_saturation(self.SW) ** (-1.0 / 2.0)  # type: ignore[arg-type]
        assert self.oil_water_pressure(table) == pytest.approx(expected)

    def test_van_genuchten_is_the_inverse_of_its_retention_curve(self) -> None:
        table = VanGenuchtenCapillaryPressureTable(**ENDPOINTS, wettability=Wettability.WATER_WET)  # type: ignore[arg-type]
        alpha, n = table.oil_water_alpha_water_wet, table.oil_water_n_water_wet
        m = 1.0 - 1.0 / n
        se = self.effective_water_saturation(self.SW)  # type: ignore[arg-type]
        expected = (1.0 / alpha) * (se ** (-1.0 / m) - 1.0) ** (1.0 / n)
        assert self.oil_water_pressure(table) == pytest.approx(expected)

    def test_water_wet_pressure_falls_as_water_saturation_rises(self) -> None:
        table = BrooksCoreyCapillaryPressureTable(**ENDPOINTS, wettability=Wettability.WATER_WET)  # type: ignore[arg-type]
        assert (np.diff(self.oil_water_pressure(table)) < 0.0).all()


@pytest.mark.parametrize("name", list(MODEL_OPTIONS))
class TestOilWaterCurveDirection:
    """`Pcow = Po - Pw` never rises with water saturation, whatever the wettability."""

    SW = np.linspace(0.25, 0.74, 30)

    def curve(self, name: str, wettability: Wettability) -> FloatArray[OneDimension]:
        result = _model(name, wettability).evaluate(
            water_saturation=self.SW,
            oil_saturation=1.0 - self.SW,
            gas_saturation=np.zeros_like(self.SW),
        )
        return np.asarray(result["oil_water"])  # type: ignore[return-value]

    @pytest.mark.parametrize("wettability", list(Wettability))
    def test_it_does_not_rise_with_water_saturation(
        self, name: str, wettability: Wettability
    ) -> None:
        assert (np.diff(self.curve(name, wettability)) <= 1e-12).all()

    def test_oil_wet_pressure_is_negative_and_grows_in_size_as_the_oil_is_displaced(
        self, name: str
    ) -> None:
        curve = self.curve(name, Wettability.OIL_WET)
        assert (curve < 0.0).all()
        assert (np.diff(np.abs(curve)) >= -1e-12).all()

    def test_mixed_wet_pressure_changes_sign_as_water_saturation_rises(self, name: str) -> None:
        curve = self.curve(name, Wettability.MIXED_WET)
        assert curve[0] > 0.0 > curve[-1]


def test_brooks_corey_oil_wet_is_minus_entry_pressure_times_effective_oil_saturation_power() -> (
    None
):
    table = BrooksCoreyCapillaryPressureTable(
        **ENDPOINTS,  # type: ignore[arg-type]
        oil_water_entry_pressure_oil_wet=3.0,
        oil_water_pore_size_distribution_index_oil_wet=1.5,
        wettability=Wettability.OIL_WET,
    )
    sw = np.array([0.25, 0.35, 0.5, 0.6, 0.7])
    result = table.evaluate(
        water_saturation=sw, oil_saturation=1.0 - sw, gas_saturation=np.zeros_like(sw)
    )
    effective_water = (sw - SWC) / (1.0 - SWC - ENDPOINTS["residual_oil_saturation_water"])
    expected = -3.0 * (1.0 - effective_water) ** (-1.0 / 1.5)
    assert np.asarray(result["oil_water"]) == pytest.approx(expected)
