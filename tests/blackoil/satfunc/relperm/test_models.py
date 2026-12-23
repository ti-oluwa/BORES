"""Tests for the compiled relative permeability models and their consistency guarantees."""

import typing
from collections.abc import Callable

import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.models import (
    BrooksCoreyCapillaryPressureTable,
    LeverettJCapillaryPressureTable,
    VanGenuchtenCapillaryPressureTable,
)
from bores.blackoil.satfunc.relperm.mixing_rules import (
    MixingRule,
    baker_linear_rule,
    get_builtin_rule_id,
    min_rule,
    stone_I_rule,
    stone_II_rule,
)
from bores.blackoil.satfunc.relperm.models import (
    BrooksCoreyRelPermTable,
    LETParameters,
    LETRelPermTable,
)
from bores.errors import ValidationError
from bores.types import FloatArray, Number, OneDimension, UnitSystem, Wettability

ENDPOINTS = dict(
    irreducible_water_saturation=0.2,
    residual_oil_saturation_water=0.25,
    residual_oil_saturation_gas=0.15,
    residual_gas_saturation=0.05,
)
RULES = [min_rule, baker_linear_rule, stone_II_rule, stone_I_rule]


def make_table(
    model: str, **kwargs: Callable[..., typing.Any] | Wettability | Number
) -> BrooksCoreyRelPermTable | LETRelPermTable:
    if model == "brooks_corey":
        return BrooksCoreyRelPermTable(
            water_exponent=2.3, oil_exponent=1.7, gas_exponent=3.1, **ENDPOINTS, **kwargs
        )
    return LETRelPermTable(
        water=LETParameters(L=2.1, E=1.3, T=2.4),
        oil_water=LETParameters(L=3.0, E=0.9, T=1.8),
        gas_oil=LETParameters(L=1.6, E=1.7, T=2.9),
        gas=LETParameters(L=2.7, E=1.1, T=2.2),
        **ENDPOINTS,
        **kwargs,
    )


@pytest.fixture(scope="module")
def saturations() -> tuple[
    FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
]:
    rng = np.random.default_rng(11)
    p = rng.dirichlet([2.0, 2.0, 1.0], size=300)
    return p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy()


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
@pytest.mark.parametrize("wettability", list(Wettability))
@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.name if hasattr(r, "name") else str(r))
def test_fused_call_equals_separate_calls(
    model: str,
    wettability: Wettability,
    rule: Callable[..., typing.Any],
    saturations: tuple[
        FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
    ],
) -> None:
    table = make_table(
        model, wettability=wettability, mixing_rule=rule, mixed_wet_water_fraction=0.4
    )
    relperm, derivatives = table.evaluate_with_derivatives(*saturations)
    expected_relperm = table.evaluate(*saturations)
    expected_derivatives = table.derivatives(*saturations)
    for key in expected_relperm:
        np.testing.assert_array_equal(relperm[key], expected_relperm[key])
    for key in expected_derivatives:
        np.testing.assert_array_equal(derivatives[key], expected_derivatives[key])


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
def test_scalar_and_array_calls_agree(
    model: str,
    saturations: tuple[
        FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
    ],
) -> None:
    table = make_table(model, wettability=Wettability.MIXED_WET, mixing_rule=stone_II_rule)
    sw, so, sg = saturations
    array_relperm = table.evaluate(sw, so, sg)
    array_derivatives = table.derivatives(sw, so, sg)
    for i in (0, 7, 123):
        scalar_relperm = table.evaluate(float(sw[i]), float(so[i]), float(sg[i]))
        scalar_derivatives = table.derivatives(float(sw[i]), float(so[i]), float(sg[i]))
        assert isinstance(scalar_relperm["oil"], float)
        for key in array_relperm:
            assert scalar_relperm[key] == pytest.approx(array_relperm[key][i], rel=1e-12)
        for key in array_derivatives:
            assert scalar_derivatives[key] == pytest.approx(
                array_derivatives[key][i], rel=1e-12, abs=1e-14
            )


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
def test_float32_input_gives_float32_output(
    model: str,
    saturations: tuple[
        FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
    ],
) -> None:
    table = make_table(model, mixing_rule=stone_II_rule)
    sw, so, sg = (s.astype(np.float32) for s in saturations)
    assert table.evaluate(sw, so, sg)["oil"].dtype == np.float32
    assert table.derivatives(sw, so, sg)["dkro_dso"].dtype == np.float32


def test_builtin_rules_are_identified_and_modified_ones_are_not() -> None:
    ids = [get_builtin_rule_id(rule) for rule in RULES]
    assert None not in ids
    assert len(set(ids)) == len(RULES)
    assert get_builtin_rule_id(MixingRule(func=baker_linear_rule.func)) is None
    original = stone_II_rule._dfunc
    try:
        stone_II_rule._dfunc = lambda **kwargs: None
        assert get_builtin_rule_id(stone_II_rule) is None
    finally:
        stone_II_rule._dfunc = original
    assert get_builtin_rule_id(stone_II_rule) is not None


def test_eclipse_rule_has_an_identifier_of_its_own() -> None:
    from bores.blackoil.satfunc.relperm.mixing_rules import ECLIPSE_RULE, eclipse_rule

    assert get_builtin_rule_id(eclipse_rule) == ECLIPSE_RULE
    assert ECLIPSE_RULE != get_builtin_rule_id(baker_linear_rule)


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
def test_custom_rule_takes_the_python_path_and_agrees_on_values(
    model: str,
    saturations: tuple[
        FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
    ],
) -> None:
    custom = MixingRule(func=baker_linear_rule.func)
    builtin_table = make_table(model, mixing_rule=baker_linear_rule)
    custom_table = make_table(model, mixing_rule=custom)
    expected = builtin_table.evaluate(*saturations)
    actual = custom_table.evaluate(*saturations)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)
    fused_relperm, _ = custom_table.evaluate_with_derivatives(*saturations)
    for key in expected:
        np.testing.assert_array_equal(fused_relperm[key], actual[key])


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
@pytest.mark.parametrize("wettability", list(Wettability))
def test_derivatives_are_evaluated_at_the_normalised_saturations(
    model: str, wettability: Wettability
) -> None:
    table = make_table(model, wettability=wettability, mixing_rule=stone_II_rule)
    sw, so, sg = np.array([0.3, 0.25]), np.array([0.4, 0.3]), np.array([0.2, 0.3])
    total = sw + so + sg
    assert np.all(np.abs(total - 1.0) > 0.05)
    raw = table.derivatives(sw, so, sg)
    normalised = table.derivatives(sw / total, so / total, sg / total)
    for key in raw:
        np.testing.assert_allclose(raw[key], normalised[key], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
@pytest.mark.parametrize("method", ["evaluate", "derivatives"])
def test_out_of_range_saturation_raises_in_both_paths(model: str, method: str) -> None:
    table = make_table(model, mixing_rule=stone_II_rule)
    with pytest.raises(ValidationError, match="between 0 and 1"):
        getattr(table, method)(np.array([1.2]), np.array([0.1]), np.array([0.1]))


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
def test_unknown_wettability_raises_in_the_derivative_path(
    model: str,
    saturations: tuple[
        FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
    ],
) -> None:
    table = make_table(model, mixing_rule=stone_II_rule)
    object.__setattr__(table, "wettability", "neutral")
    with pytest.raises(ValidationError, match="not implemented"):
        table.derivatives(*saturations)


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
def test_degenerate_mobile_range_is_consistent_between_value_and_derivative(model: str) -> None:
    degenerate = dict(
        irreducible_water_saturation=0.6,
        residual_oil_saturation_water=0.4,
        residual_oil_saturation_gas=0.1,
        residual_gas_saturation=0.05,
    )
    kwargs = dict(wettability=Wettability.WATER_WET, mixing_rule=baker_linear_rule, **degenerate)
    if model == "brooks_corey":
        table = BrooksCoreyRelPermTable(
            water_exponent=2.0, oil_exponent=2.0, gas_exponent=2.0, **kwargs
        )
        python_table = BrooksCoreyRelPermTable(
            water_exponent=2.0,
            oil_exponent=2.0,
            gas_exponent=2.0,
            **{
                **kwargs,
                "mixing_rule": MixingRule(
                    func=baker_linear_rule.func, dfunc=baker_linear_rule._dfunc
                ),
            },
        )
    else:
        table = LETRelPermTable(**kwargs)
        python_table = LETRelPermTable(**{
            **kwargs,
            "mixing_rule": MixingRule(func=baker_linear_rule.func, dfunc=baker_linear_rule._dfunc),
        })
    sw, so = np.array([0.7, 0.8]), np.array([0.2, 0.1])
    sg = 1.0 - sw - so
    compiled = table.derivatives(sw, so, sg)
    python = python_table.derivatives(sw, so, sg)
    for key in compiled:
        np.testing.assert_allclose(compiled[key], python[key], atol=1e-9)


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(maximum_water_relperm=0.0), "maximum_water_relperm"),
        (dict(maximum_oil_relperm=1.2), "maximum_oil_relperm"),
        (dict(mixed_wet_water_fraction=1.5), "mixed_wet_water_fraction"),
        (dict(irreducible_water_saturation=1.3), "irreducible_water_saturation"),
    ],
)
@pytest.mark.parametrize("model", ["brooks_corey", "let"])
def test_invalid_table_parameters_are_rejected(
    model: str, overrides: dict[str, Number], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        if model == "brooks_corey":
            BrooksCoreyRelPermTable(**overrides)
        else:
            LETRelPermTable(**overrides)


@pytest.mark.parametrize("name", ["water_exponent", "oil_exponent", "gas_exponent"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_non_positive_corey_exponents_are_rejected(name: str, value: Number) -> None:
    with pytest.raises(ValidationError, match=name):
        BrooksCoreyRelPermTable(**{name: value})


@pytest.mark.parametrize(
    "table_class",
    [
        BrooksCoreyCapillaryPressureTable,
        VanGenuchtenCapillaryPressureTable,
        LeverettJCapillaryPressureTable,
    ],
)
@pytest.mark.parametrize("wettability", list(Wettability))
def test_capillary_derivatives_are_evaluated_at_the_normalised_saturations(
    table_class: type[BrooksCoreyCapillaryPressureTable]
    | type[LeverettJCapillaryPressureTable]
    | type[VanGenuchtenCapillaryPressureTable],
    wettability: Wettability,
) -> None:
    table = table_class(wettability=wettability, **ENDPOINTS)
    sw, so, sg = np.array([0.3, 0.25]), np.array([0.4, 0.3]), np.array([0.2, 0.3])
    total = sw + so + sg
    raw = table.derivatives(sw, so, sg)
    normalised = table.derivatives(sw / total, so / total, sg / total)
    for key in raw:
        np.testing.assert_allclose(raw[key], normalised[key], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "unit_system", list(__import__("bores.units", fromlist=["UnitSystem"]).UnitSystem)
)
def test_leverett_j_table_uses_the_conversion_of_its_unit_system(unit_system: UnitSystem) -> None:
    from bores.blackoil.satfunc.capillary_pressure.models.leverett_j import (
        compute_leverett_j_capillary_pressures,
        convert_dyne_per_cm_to_pressure_unit,
    )
    from bores.constants import c

    factor = convert_dyne_per_cm_to_pressure_unit(unit_system)
    assert factor != 4.725e-4
    if unit_system.name == "FIELD":
        assert factor == c.DYNE_PER_CENTIMETER_TO_PSI
    table = LeverettJCapillaryPressureTable(
        wettability=Wettability.WATER_WET, unit_system=unit_system, **ENDPOINTS
    )
    sw, so, sg = np.array([0.35]), np.array([0.5]), np.array([0.15])
    from_table = table.evaluate(sw, so, sg)["oil_water"]
    doubled = compute_leverett_j_capillary_pressures(
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        **ENDPOINTS,
        wettability=Wettability.WATER_WET,
        permeability=table.permeability,
        porosity=table.porosity,
        oil_water_interfacial_tension=table.oil_water_interfacial_tension,
        gas_oil_interfacial_tension=table.gas_oil_interfacial_tension,
        dyne_per_cm_to_pressure_unit=2.0 * factor,
        saturation_epsilon=c.SATURATION_EPSILON,
        minimum_mobile_pore_space=c.MINIMUM_MOBILE_PORE_SPACE,
    )[0]
    np.testing.assert_allclose(doubled, 2.0 * from_table, rtol=1e-12)


@pytest.mark.parametrize(
    "saturation, position, kind",
    [
        ([0.2, 0.4, 0.3, 0.6, 1.0], 2, "is not larger than"),
        ([0.2, 0.3, 0.3, 0.6, 1.0], 2, "repeats"),
    ],
)
def test_reference_saturation_must_be_strictly_increasing_with_a_located_message(
    saturation: list[Number], position: int, kind: str
) -> None:
    from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
    from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
    from bores.types import FluidPhase

    values = np.array(saturation)
    with pytest.raises(ValidationError, match=f"entry {position} .* {kind}") as relperm_error:
        TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=values,
            wetting_phase_relative_permeability=np.linspace(0.0, 1.0, values.size),
            non_wetting_phase_relative_permeability=np.linspace(1.0, 0.0, values.size),
            reference_phase="wetting",
        )
    assert "strictly increasing" in str(relperm_error.value)
    assert "`/`" in str(relperm_error.value)
    with pytest.raises(ValidationError, match=f"entry {position} .* {kind}"):
        TwoPhaseCapillaryPressureTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=values,
            capillary_pressure=np.linspace(2.0, 0.0, values.size),
        )


@pytest.mark.parametrize(
    "table_class",
    [
        BrooksCoreyCapillaryPressureTable,
        VanGenuchtenCapillaryPressureTable,
        LeverettJCapillaryPressureTable,
    ],
)
@pytest.mark.parametrize("wettability", list(Wettability))
def test_capillary_fused_call_matches_separate_calls(
    table_class: type[BrooksCoreyCapillaryPressureTable]
    | type[LeverettJCapillaryPressureTable]
    | type[VanGenuchtenCapillaryPressureTable],
    wettability: Wettability,
    saturations: tuple[
        FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]
    ],
) -> None:
    table = table_class(wettability=wettability, mixed_wet_water_fraction=0.4, **ENDPOINTS)
    pressures, derivatives = table.evaluate_with_derivatives(*saturations)
    expected_pressures = table.evaluate(*saturations)
    expected_derivatives = table.derivatives(*saturations)
    for key in expected_pressures:
        np.testing.assert_array_equal(pressures[key], expected_pressures[key])
    for key in expected_derivatives:
        np.testing.assert_allclose(
            derivatives[key], expected_derivatives[key], rtol=1e-9, atol=1e-10
        )
    sw, so, sg = (float(values[5]) for values in saturations)
    scalar_pressures, scalar_derivatives = table.evaluate_with_derivatives(sw, so, sg)
    assert isinstance(scalar_pressures["oil_water"], float)
    assert scalar_derivatives["dpcow_dsw"] == pytest.approx(
        derivatives["dpcow_dsw"][5], rel=1e-9, abs=1e-10
    )


@pytest.mark.parametrize("model", ["brooks_corey", "let"])
@pytest.mark.parametrize("wettability", list(Wettability))
class TestPhysicalCurves:
    """Along each two-phase path the curves are bounded and move the way the saturations do."""

    @staticmethod
    def paths(
        model: str, wettability: Wettability
    ) -> tuple[dict[str, FloatArray[OneDimension]], dict[str, FloatArray[OneDimension]]]:
        table = make_table(model, wettability=wettability)
        sw = np.linspace(0.2, 0.75, 40)
        zero = np.zeros_like(sw)
        water_oil = table.evaluate(
            water_saturation=sw, oil_saturation=1.0 - sw, gas_saturation=zero
        )
        sg = np.linspace(0.0, 0.8, 40)
        gas_oil = table.evaluate(
            water_saturation=np.full_like(sg, 0.2),
            oil_saturation=0.8 - sg,
            gas_saturation=sg,
        )
        return water_oil, gas_oil  # type: ignore[return-value]

    def test_every_value_is_between_zero_and_one(
        self, model: str, wettability: Wettability
    ) -> None:
        for path in self.paths(model, wettability):
            for values in path.values():
                assert np.min(values) >= 0.0
                assert np.max(values) <= 1.0 + 1e-9

    def test_water_and_gas_rise_and_oil_falls_with_their_own_saturation(
        self, model: str, wettability: Wettability
    ) -> None:
        water_oil, gas_oil = self.paths(model, wettability)
        assert (np.diff(water_oil["water"]) >= -1e-12).all()
        assert (np.diff(water_oil["oil"]) <= 1e-12).all()
        assert (np.diff(gas_oil["gas"]) >= -1e-12).all()
        assert (np.diff(gas_oil["oil"]) <= 1e-12).all()

    def test_oil_flows_freely_and_water_barely_at_connate_water(
        self, model: str, wettability: Wettability
    ) -> None:
        water_oil, _ = self.paths(model, wettability)
        assert water_oil["oil"][0] == pytest.approx(1.0)
        assert water_oil["water"][0] < 1e-5


class TestBrooksCoreyDerivativeAboveTheMobileRange:
    """Above the top of its mobile range a phase's relative permeability stays at its maximum."""

    @pytest.mark.parametrize("wettability", [Wettability.WATER_WET])
    def test_water_slope_is_zero_where_water_relative_permeability_is_flat(
        self, wettability: Wettability
    ) -> None:
        table = make_table("brooks_corey", wettability=wettability)
        # The mobile range of water ends at 1 - Sorw = 0.75.
        sw = np.array([0.5, 0.9, 1.0])
        derivatives = table.derivatives(sw, 1.0 - sw, np.zeros(3))
        relperm = table.evaluate(sw, 1.0 - sw, np.zeros(3))["water"]
        assert derivatives["dkrw_dsw"][0] > 0.0
        assert derivatives["dkrw_dsw"][1:] == pytest.approx(0.0, abs=1e-12)
        assert relperm[1] == pytest.approx(relperm[2])


class TestPerCellRelpermMaxima:
    """A cell's own KRW, KRO and KRG replace the model's maxima, cell by cell."""

    N_CELLS = 40

    @pytest.fixture(scope="class")
    def maxima(self) -> dict[str, FloatArray[OneDimension]]:
        rng = np.random.default_rng(5)
        return {
            "maximum_water_relperm": rng.uniform(0.2, 1.0, self.N_CELLS),
            "maximum_oil_relperm": rng.uniform(0.5, 1.0, self.N_CELLS),
            "maximum_gas_relperm": rng.uniform(0.2, 1.0, self.N_CELLS),
        }

    @pytest.fixture(scope="class")
    def cells(
        self,
    ) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]:
        p = np.random.default_rng(8).dirichlet([2.0, 2.0, 1.0], size=self.N_CELLS)
        return p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy()

    @pytest.mark.parametrize("model", ["brooks_corey", "let"])
    @pytest.mark.parametrize("wettability", list(Wettability))
    @pytest.mark.parametrize("rule", RULES, ids=lambda r: getattr(r, "name", str(r)))
    def test_matches_a_model_with_that_cells_scalar_maxima(
        self,
        model: str,
        wettability: Wettability,
        rule: Callable[..., typing.Any],
        maxima: dict[str, FloatArray[OneDimension]],
        cells: tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]],
    ) -> None:
        sw, so, sg = cells
        table = make_table(model, wettability=wettability, mixing_rule=rule)
        relperm, derivatives = table.evaluate_with_derivatives(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg, **maxima
        )
        for i in range(self.N_CELLS):
            reference = make_table(
                model,
                wettability=wettability,
                mixing_rule=rule,
                **{name: float(values[i]) for name, values in maxima.items()},
            )
            expected, expected_derivatives = reference.evaluate_with_derivatives(
                water_saturation=sw[i : i + 1],
                oil_saturation=so[i : i + 1],
                gas_saturation=sg[i : i + 1],
            )
            for phase in ("water", "oil", "gas"):
                assert relperm[phase][i] == pytest.approx(expected[phase][0], rel=1e-12, abs=1e-14)
            for name, value in expected_derivatives.items():
                assert derivatives[name][i] == pytest.approx(value[0], rel=1e-10, abs=1e-12)

    @pytest.mark.parametrize("model", ["brooks_corey", "let"])
    def test_custom_mixing_rule_reads_the_maxima_per_cell_too(
        self,
        model: str,
        maxima: dict[str, FloatArray[OneDimension]],
        cells: tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]],
    ) -> None:
        sw, so, sg = cells

        def custom_rule(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            return baker_linear_rule(*args, **kwargs)

        assert get_builtin_rule_id(custom_rule) is None
        custom = make_table(model, mixing_rule=custom_rule).evaluate(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg, **maxima
        )
        builtin = make_table(model, mixing_rule=baker_linear_rule).evaluate(
            water_saturation=sw, oil_saturation=so, gas_saturation=sg, **maxima
        )
        for phase in ("water", "oil", "gas"):
            np.testing.assert_allclose(custom[phase], builtin[phase], rtol=1e-12)


def test_the_former_name_of_the_let_table_is_the_same_class() -> None:
    from bores.blackoil.satfunc.relperm.models import LETRelPermTable, LETThreePhaseRelPermTable

    assert LETThreePhaseRelPermTable is LETRelPermTable
