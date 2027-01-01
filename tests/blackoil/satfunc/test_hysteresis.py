"""Tests for `bores.blackoil.satfunc.hysteresis`: options from the deck and tables assembled per region."""

import logging

import numpy as np
import pytest

from bores.blackoil.caches.satfunc import compute_satfunc_cache
from bores.blackoil.satfunc.capillary_pressure.hysteresis import CurvatureCapillaryPressureTable
from bores.blackoil.satfunc.hysteresis import (
    LIMITING_CURVES_MAP,
    RELPERM_HYSTERESIS_MODEL_MAP,
    HysteresisOptions,
    as_hysteresis_capillary_pressure_table,
    as_hysteresis_relperm_table,
    as_hysteresis_tables,
    derive_land_parameters,
    get_hysteresis_roles,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.hysteresis import (
    BlendedKilloughRelPermTable,
    CarlsonRelPermTable,
    KilloughRelPermTable,
    compute_land_residual_saturation,
)
from bores.constants import c
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.reservoir.regions import Regions
from bores.types import (
    BooleanArray,
    FloatArray,
    FluidPhase,
    Number,
    OneDimension,
    RelPermHysteresisModel,
)

DRAINAGE_WATER_OIL = """
0.20 0.00 1.00 4.0
0.30 0.05 0.70 2.0
0.50 0.20 0.30 1.0
0.70 0.50 0.05 0.5
0.80 0.70 0.00 0.0 /
"""

IMBIBITION_WATER_OIL = """
0.20 0.00 1.00 3.0
0.30 0.08 0.60 1.5
0.50 0.30 0.20 0.7
0.65 0.55 0.00 0.3 /
"""

DRAINAGE_GAS_OIL = """
0.05 0.00 0.80 0.1
0.30 0.20 0.30 0.4
0.55 0.70 0.00 0.8
0.80 0.90 0.00 1.0 /
"""

IMBIBITION_GAS_OIL = """
0.15 0.00 0.75 0.1
0.40 0.25 0.20 0.3
0.55 0.60 0.00 0.5
0.80 0.90 0.00 1.0 /
"""


def _deck(
    *, satopts: str = " HYSTER /", ehystr: str | None = "0.2 0 1.0 0.1 BOTH RETR DRAIN WATER"
) -> DeckFile:
    text = (
        "METRIC\nRUNSPEC\nDIMENS\n 6 1 1 /\nOIL\nWATER\nGAS\nTABDIMS\n 2 1 /\n"
        f"SATOPTS\n{satopts}\nPROPS\n"
        f"SWOF\n{DRAINAGE_WATER_OIL}{IMBIBITION_WATER_OIL}"
        f"SGOF\n{DRAINAGE_GAS_OIL}{IMBIBITION_GAS_OIL}"
    )
    if ehystr is not None:
        text += f"EHYSTR\n {ehystr} /\n"
    return DeckFile(text)


def _satfunc(**options: str) -> SatFunc:
    return SatFunc.from_deck(_deck(**options))


def _history(
    size: int,
) -> tuple[
    FloatArray[OneDimension],
    FloatArray[OneDimension],
    dict[str, BooleanArray[OneDimension] | FloatArray[OneDimension]],
]:
    rng = np.random.default_rng(2)
    water = rng.uniform(0.3, 0.6, size)
    gas = rng.uniform(0.1, 0.3, size)
    return (
        water,
        gas,
        dict(
            max_water_saturation=water + 0.1,
            min_water_saturation=water - 0.08,
            water_imbibition_flag=rng.random(size) > 0.5,
            water_reversal_saturation=water - 0.08,
            max_gas_saturation=gas + 0.1,
            min_gas_saturation=gas - 0.05,
            gas_imbibition_flag=rng.random(size) > 0.5,
            gas_reversal_saturation=gas + 0.1,
        ),
    )


def _deck_hysteresis_options(*, satopts: str = " HYSTER /", ehystr: str | None = None) -> DeckFile:
    text = f"FIELD\nRUNSPEC\nDIMENS\n 1 1 1 /\nSATOPTS\n{satopts}\nPROPS\n"
    if ehystr is not None:
        text += f"EHYSTR\n {ehystr} /\n"
    return DeckFile(text)


class TestHysteresisAssembly:
    """Hysteresis tables assembled from a deck and picked per `(SATNUM, IMBNUM)` pair."""

    def test_a_deck_with_hyster_carries_its_options_and_one_without_does_not(self) -> None:
        assert _satfunc().hysteresis is not None
        assert _satfunc(satopts=" /").hysteresis is None

    def test_land_is_derived_so_the_largest_start_traps_the_imbibition_tables_critical_saturation(
        self,
    ) -> None:
        satfunc = _satfunc()
        drainage = satfunc[1].relative_permeability
        imbibition = satfunc[2].relative_permeability
        land = derive_land_parameters(drainage=drainage, imbibition=imbibition)
        assert land.maximum_residual_gas_saturation == pytest.approx(0.15)
        assert land.maximum_residual_oil_saturation_water == pytest.approx(0.35)
        largest_gas = (
            1.0
            - drainage.get_connate_water_saturation()
            - drainage.get_residual_oil_saturation_gas()
        )
        trapped = compute_land_residual_saturation(
            initial_non_wetting_saturation=largest_gas,
            maximum_residual_saturation=land.maximum_residual_gas_saturation,
            land_trapping_coefficient=land.land_trapping_coefficient_gas,
        )
        assert trapped == pytest.approx(land.maximum_residual_gas_saturation, rel=1e-6)
        assert land.land_trapping_coefficient_gas > 0.0

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            (RelPermHysteresisModel.CARLSON, CarlsonRelPermTable),
            (RelPermHysteresisModel.KILLOUGH, KilloughRelPermTable),
            (RelPermHysteresisModel.KILLOUGH_BLENDED, BlendedKilloughRelPermTable),
        ],
    )
    def test_the_chosen_model_builds_its_table(
        self,
        model: RelPermHysteresisModel,
        expected: type[BlendedKilloughRelPermTable]
        | type[CarlsonRelPermTable]
        | type[KilloughRelPermTable],
    ) -> None:
        satfunc = _satfunc()
        table = as_hysteresis_relperm_table(
            drainage=satfunc[1].relative_permeability,
            imbibition=satfunc[2].relative_permeability,
            options=HysteresisOptions(relperm_model=model, wetting_phase=FluidPhase.WATER),
        )
        assert type(table) is expected

    def test_relperm_stays_on_the_drainage_table_when_it_does_not_follow_hysteresis(self) -> None:
        satfunc = _satfunc()
        drainage, imbibition = satfunc[1].relative_permeability, satfunc[2].relative_permeability
        for options in (
            HysteresisOptions(relperm_model=RelPermHysteresisModel.NONE),
            HysteresisOptions(apply_to_relperm=False),
        ):
            assert (
                as_hysteresis_relperm_table(
                    drainage=drainage, imbibition=imbibition, options=options
                )
                is drainage
            )

    def test_the_killough_options_reach_the_eclipse_killough_table(self) -> None:
        satfunc = _satfunc()
        options = HysteresisOptions(
            relperm_model=RelPermHysteresisModel.KILLOUGH,
            wetting_phase=FluidPhase.WATER,
            wetting_phase_uses_imbibition=True,
            killough_wetting_curvature=2.5,
        )
        table = as_hysteresis_relperm_table(
            drainage=satfunc[1].relative_permeability,
            imbibition=satfunc[2].relative_permeability,
            options=options,
        )
        assert isinstance(table, KilloughRelPermTable)
        assert table.wetting_phase_hysteresis
        assert table.wetting_phase_curvature == pytest.approx(2.5)

    def test_capillary_pressure_follows_the_options(self) -> None:
        satfunc = _satfunc()
        drainage, imbibition = satfunc[1].capillary_pressure, satfunc[2].capillary_pressure
        options = HysteresisOptions(
            capillary_pressure_curvature=0.3,
            retrace_capillary_pressure=False,
            wetting_phase=FluidPhase.WATER,
        )
        table = as_hysteresis_capillary_pressure_table(
            drainage=drainage, imbibition=imbibition, options=options
        )
        assert isinstance(table, CurvatureCapillaryPressureTable)
        assert table.scanning_curvature == pytest.approx(0.3)
        assert not table.retrace_scanning_curves
        off = HysteresisOptions(apply_to_capillary_pressure=False)
        assert (
            as_hysteresis_capillary_pressure_table(
                drainage=drainage, imbibition=imbibition, options=off
            )
            is drainage
        )
        assert (
            as_hysteresis_capillary_pressure_table(
                drainage=None, imbibition=imbibition, options=options
            )
            is None
        )

    def test_a_pair_of_tables_is_assembled_into_one_set_of_tables(self) -> None:
        satfunc = _satfunc()
        assembled = as_hysteresis_tables(
            drainage=satfunc[1],
            imbibition=satfunc[2],
            options=satfunc.hysteresis,
        )
        assert isinstance(assembled.relative_permeability, CarlsonRelPermTable)
        assert isinstance(assembled.capillary_pressure, CurvatureCapillaryPressureTable)

    @pytest.mark.parametrize(
        ("model", "reads_at_oil_saturation"),
        [
            (RelPermHysteresisModel.CARLSON, True),
            (RelPermHysteresisModel.KILLOUGH, False),
        ],
    )
    def test_a_pair_mixes_the_oil_as_its_drainage_table_does_when_the_model_can(
        self, model: RelPermHysteresisModel, reads_at_oil_saturation: bool
    ) -> None:
        satfunc = _satfunc()
        table = as_hysteresis_relperm_table(
            drainage=satfunc[1].relative_permeability,
            imbibition=satfunc[2].relative_permeability,
            options=HysteresisOptions(relperm_model=model, wetting_phase=FluidPhase.WATER),
        )
        rule = table.mixing_rule  # type: ignore[attr-defined]
        assert getattr(rule, "reads_at_oil_saturation", False) is reads_at_oil_saturation

    def test_a_pair_is_assembled_once_and_a_cell_without_hysteresis_gets_its_drainage_tables(
        self,
    ) -> None:
        satfunc = _satfunc()
        assert satfunc.resolve(1, 2) is satfunc.resolve(1, 2)
        assert satfunc.resolve(1, 2) is not satfunc.resolve(2, 1)
        plain = _satfunc(satopts=" /")
        assert plain.resolve(1, 2) is plain[1]
        assert plain.resolve(2) is plain[2]

    def test_hysteresis_needs_an_imbibition_region_that_exists(self) -> None:
        satfunc = _satfunc()
        with pytest.raises(ValidationError):
            satfunc.resolve(1)
        with pytest.raises(KeyError):
            satfunc.resolve(1, 7)
        groups = Regions(
            saturation_region=np.array([1, 1, 2, 2, 1, 2], dtype=np.int32)
        ).group_saturation_cells()
        with pytest.raises(ValidationError, match="IMBNUM"):
            satfunc.validate_region_groups(groups)
        complete = Regions(
            saturation_region=np.array([1, 1, 2, 2, 1, 2], dtype=np.int32),
            imbibition_region=np.array([2, 2, 1, 1, 2, 1], dtype=np.int32),
        ).group_saturation_cells(use_imbibition_region=True)
        satfunc.validate_region_groups(complete)

    def test_the_wetting_roles_come_from_the_tables_and_a_disagreeing_ehystr_is_only_a_warning(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        water_wet = _satfunc()
        assert water_wet.get_hysteresis_roles() == (True, False)
        assert get_hysteresis_roles(water_wet[1].relative_permeability) == (True, False)
        disagreeing = _satfunc(ehystr="0.2 0 1.0 0.1 BOTH RETR DRAIN OIL")
        with caplog.at_level(logging.WARNING):
            assert disagreeing.get_hysteresis_roles() == (True, False)
        assert "wetting phase" in caplog.text

    @pytest.mark.parametrize(
        "model", [None, RelPermHysteresisModel.KILLOUGH_BLENDED], ids=["carlson", "blended"]
    )
    def test_the_cache_evaluates_each_cell_with_the_tables_of_its_own_pair(
        self,
        model: RelPermHysteresisModel | None,
    ) -> None:
        satfunc = SatFunc.from_deck(_deck(), relperm_model=model)
        size = 6
        saturation_region = np.array([1, 1, 2, 2, 1, 2], dtype=np.int32)
        imbibition_region = np.array([2, 2, 1, 1, 2, 1], dtype=np.int32)
        groups = Regions(
            saturation_region=saturation_region, imbibition_region=imbibition_region
        ).group_saturation_cells(use_imbibition_region=True)
        water, gas, history = _history(size)
        oil = 1.0 - water - gas
        cache = compute_satfunc_cache(
            water_saturation=water,
            oil_saturation=oil,
            gas_saturation=gas,
            saturation_region=saturation_region,
            satfunc=satfunc,
            region_groups=groups,
            **history,
        )
        for pair in ((1, 2), (2, 1)):
            cells = (saturation_region == pair[0]) & (imbibition_region == pair[1])
            tables = satfunc.resolve(*pair)
            expected = tables.relative_permeability.evaluate(
                water[cells],
                oil[cells],
                gas[cells],
                **{name: value[cells] for name, value in history.items()},
            )
            np.testing.assert_allclose(
                cache.water_relative_permeability[cells], expected["water"], rtol=1e-12
            )
            np.testing.assert_allclose(
                cache.oil_relative_permeability[cells], expected["oil"], rtol=1e-12
            )
            np.testing.assert_allclose(
                cache.gas_relative_permeability[cells], expected["gas"], rtol=1e-12
            )
            assert not np.isnan(cache.oil_water_capillary_pressure[cells]).any()

    def test_the_cache_groups_by_both_regions_itself_when_no_groups_are_given(self) -> None:
        satfunc = _satfunc()
        saturation_region = np.array([1, 1, 2, 2, 1, 2], dtype=np.int32)
        imbibition_region = np.array([2, 2, 1, 1, 2, 1], dtype=np.int32)
        water, gas, history = _history(6)
        arguments = dict(
            water_saturation=water,
            oil_saturation=1.0 - water - gas,
            gas_saturation=gas,
            saturation_region=saturation_region,
            satfunc=satfunc,
            **history,
        )
        groups = Regions(
            saturation_region=saturation_region, imbibition_region=imbibition_region
        ).group_saturation_cells(use_imbibition_region=True)
        explicit = compute_satfunc_cache(**arguments, region_groups=groups)
        implicit = compute_satfunc_cache(**arguments, imbibition_region=imbibition_region)
        for field in explicit._fields:
            np.testing.assert_array_equal(getattr(explicit, field), getattr(implicit, field))

    def test_hysteresis_changes_the_result_only_where_a_cell_has_a_history_to_follow(self) -> None:
        satfunc = _satfunc()
        plain = _satfunc(satopts=" /")
        size = 6
        saturation_region = np.ones(size, dtype=np.int32)
        imbibition_region = np.full(size, 2, dtype=np.int32)
        water, gas, history = _history(size)
        arguments = dict(
            water_saturation=water,
            oil_saturation=1.0 - water - gas,
            gas_saturation=gas,
            saturation_region=saturation_region,
        )
        without_history = compute_satfunc_cache(
            **arguments, satfunc=satfunc, imbibition_region=imbibition_region
        )
        drainage = compute_satfunc_cache(**arguments, satfunc=plain)
        np.testing.assert_array_equal(
            without_history.gas_relative_permeability, drainage.gas_relative_permeability
        )
        with_history = compute_satfunc_cache(
            **arguments, satfunc=satfunc, imbibition_region=imbibition_region, **history
        )
        assert not np.allclose(
            with_history.gas_relative_permeability, drainage.gas_relative_permeability
        )

    def test_converting_units_keeps_the_hysteresis_options_and_converts_the_scanned_pressures(
        self,
    ) -> None:
        from bores.types import UnitSystem
        from bores.units import get_conversion_factors

        metric = _satfunc()
        field = metric.convert(UnitSystem.FIELD)
        assert field.hysteresis is metric.hysteresis
        assert metric.resolve(1, 2).capillary_pressure.unit_system == UnitSystem.METRIC
        assert field.resolve(1, 2).capillary_pressure.unit_system == UnitSystem.FIELD

        water = np.array([0.35, 0.45])
        gas = np.array([0.1, 0.1])
        history = dict(
            max_water_saturation=np.full(2, 0.6),
            min_water_saturation=np.full(2, 0.3),
            water_imbibition_flag=np.full(2, True),
            water_reversal_saturation=np.full(2, 0.3),
        )
        in_metric = metric.resolve(1, 2).capillary_pressure.evaluate(
            water, 1.0 - water - gas, gas, **history
        )["oil_water"]
        in_field = field.resolve(1, 2).capillary_pressure.evaluate(
            water, 1.0 - water - gas, gas, **history
        )["oil_water"]
        factor = get_conversion_factors(UnitSystem.METRIC, UnitSystem.FIELD)["pressure"]
        np.testing.assert_allclose(in_field, np.asarray(in_metric) * factor, rtol=1e-9)


class TestHysteresisOptions:
    """`SATOPTS` and `EHYSTR` translated into `HysteresisOptions`."""

    def test_a_deck_without_the_hyster_option_has_no_hysteresis(self) -> None:
        assert HysteresisOptions.from_deck(_deck_hysteresis_options(satopts=" /")) is None
        assert (
            HysteresisOptions.from_deck(DeckFile("FIELD\nRUNSPEC\nDIMENS\n 1 1 1 /\nPROPS\n"))
            is None
        )

    def test_hyster_without_ehystr_gives_the_eclipse_defaults(self) -> None:
        options = HysteresisOptions.from_deck(_deck_hysteresis_options())
        assert options == HysteresisOptions()
        assert options.relperm_model == RelPermHysteresisModel.CARLSON
        assert not options.wetting_phase_uses_imbibition
        assert options.capillary_pressure_curvature == pytest.approx(
            c.HYSTERESIS_CAPILLARY_PRESSURE_CURVATURE
        )
        assert options.killough_wetting_curvature == pytest.approx(
            c.HYSTERESIS_KILLOUGH_WETTING_CURVATURE
        )
        assert options.killough_trapped_modifier == pytest.approx(
            c.HYSTERESIS_KILLOUGH_TRAPPED_MODIFIER
        )
        assert options.apply_to_relperm and options.apply_to_capillary_pressure
        assert options.wetting_phase == FluidPhase.OIL

    @pytest.mark.parametrize(
        ("code", "model", "wetting_phase_uses_imbibition"),
        [
            (-1, RelPermHysteresisModel.NONE, False),
            (0, RelPermHysteresisModel.CARLSON, False),
            (1, RelPermHysteresisModel.CARLSON, True),
            (2, RelPermHysteresisModel.KILLOUGH, False),
            (3, RelPermHysteresisModel.KILLOUGH, True),
        ],
    )
    def test_ehystr_item_two_selects_the_model_and_the_wetting_phase_curve(
        self, code: int, model: RelPermHysteresisModel, wetting_phase_uses_imbibition: bool
    ) -> None:
        options = HysteresisOptions.from_deck(_deck_hysteresis_options(ehystr=f"0.1 {code}"))
        assert options.relperm_model == model
        assert options.wetting_phase_uses_imbibition is wetting_phase_uses_imbibition

    def test_an_unknown_model_code_is_rejected(self) -> None:
        assert set(RELPERM_HYSTERESIS_MODEL_MAP) == {-1, 0, 1, 2, 3}
        with pytest.raises(ValidationError):
            HysteresisOptions.from_deck(_deck_hysteresis_options(ehystr="0.1 7"))

    @pytest.mark.parametrize(
        ("limiting_curves", "relperm", "capillary_pressure"),
        [("BOTH", True, True), ("KR", True, False), ("PC", False, True)],
    )
    def test_limiting_curves_switch_relperm_and_capillary_pressure_hysteresis(
        self, limiting_curves: str, relperm: bool, capillary_pressure: bool
    ) -> None:
        options = HysteresisOptions.from_deck(
            _deck_hysteresis_options(ehystr=f"0.1 0 1.0 0.1 {limiting_curves}")
        )
        assert (options.apply_to_relperm, options.apply_to_capillary_pressure) == (
            relperm,
            capillary_pressure,
        )
        assert set(LIMITING_CURVES_MAP) == {"BOTH", "KR", "PC"}

    def test_every_item_reaches_its_own_field(self) -> None:
        options = HysteresisOptions.from_deck(
            _deck_hysteresis_options(
                ehystr="0.25 3 1.5 0.2 KR NEW IMBIB WATER YES NO YES 0.05 1 1"
            )
        )
        assert options.capillary_pressure_curvature == pytest.approx(0.25)
        assert options.relperm_model == RelPermHysteresisModel.KILLOUGH
        assert options.wetting_phase_uses_imbibition
        assert options.killough_wetting_curvature == pytest.approx(1.5)
        assert options.killough_trapped_modifier == pytest.approx(0.2)
        assert (options.apply_to_relperm, options.apply_to_capillary_pressure) == (True, False)
        assert not options.retrace_capillary_pressure
        assert options.starts_on_imbibition_curve
        assert options.wetting_phase == FluidPhase.WATER
        assert options.baker_interpolation_oil
        assert not options.baker_interpolation_gas
        assert options.baker_interpolation_water
        assert options.threshold_saturation == pytest.approx(0.05)
        assert options.fix_killough_wetting_phase
        assert options.scale_capillary_pressure

    def test_the_blended_model_is_chosen_explicitly_and_the_deck_still_sets_the_rest(self) -> None:
        options = HysteresisOptions.from_deck(
            _deck_hysteresis_options(ehystr="0.3 3"),
            relperm_model=RelPermHysteresisModel.KILLOUGH_BLENDED,
        )
        assert options.relperm_model == RelPermHysteresisModel.KILLOUGH_BLENDED
        assert options.wetting_phase_uses_imbibition
        assert options.capillary_pressure_curvature == pytest.approx(0.3)
        without_ehystr = HysteresisOptions.from_deck(
            _deck_hysteresis_options(), relperm_model=RelPermHysteresisModel.KILLOUGH_BLENDED
        )
        assert without_ehystr.relperm_model == RelPermHysteresisModel.KILLOUGH_BLENDED

    def test_relperm_hysteresis_is_inactive_when_the_model_is_none_or_relperm_is_not_limited(
        self,
    ) -> None:
        assert HysteresisOptions().relperm_hysteresis_active
        assert not HysteresisOptions(
            relperm_model=RelPermHysteresisModel.NONE
        ).relperm_hysteresis_active
        assert not HysteresisOptions(apply_to_relperm=False).relperm_hysteresis_active

    @pytest.mark.parametrize(
        ("wetting_phase", "water_increasing", "gas_increasing"),
        [
            (FluidPhase.OIL, False, False),
            (FluidPhase.WATER, True, False),
            (FluidPhase.GAS, False, True),
        ],
    )
    def test_the_wetting_phase_sets_which_way_each_phase_imbibes(
        self, wetting_phase: FluidPhase, water_increasing: bool, gas_increasing: bool
    ) -> None:
        options = HysteresisOptions(wetting_phase=wetting_phase)
        assert options.water_imbibition_when_increasing is water_increasing
        assert options.gas_imbibition_when_increasing is gas_increasing

    @pytest.mark.parametrize(
        "overrides",
        [
            {"capillary_pressure_curvature": -0.1},
            {"killough_wetting_curvature": 0.0},
            {"killough_trapped_modifier": -1.0},
            {"threshold_saturation": 1.0},
            {"wetting_phase": FluidPhase.LIQUID_OIL},
        ],
    )
    def test_out_of_range_options_are_rejected(
        self,
        overrides: dict[str, FluidPhase] | dict[str, Number],
    ) -> None:
        with pytest.raises(ValidationError):
            HysteresisOptions(**overrides)
