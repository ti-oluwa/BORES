"""Tests for evaluating the saturation function cache over precomputed region groups."""

import numpy as np
import pytest

from bores.blackoil.caches.satfunc import compute_satfunc_cache
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.reservoir.regions import Regions, group_cells_by_region
from bores.types import FloatArray, OneDimension
from tests.blackoil.satfunc.capillary_pressure.hysteresis.test_killough import (
    _tabular as _capillary_table,
)
from tests.blackoil.satfunc.relperm.hysteresis.test_blended import _tabular as _relperm_table


def _satfunc() -> SatFunc:
    first = _relperm_table("baker_linear_rule")
    second = _relperm_table("baker_linear_rule", oil_water_reference_phase="wetting")
    return SatFunc({
        1: SatFuncTables(relative_permeability=first, capillary_pressure=_capillary_table()),
        2: SatFuncTables(relative_permeability=second, capillary_pressure=None),
        3: SatFuncTables(relative_permeability=first, capillary_pressure=None),
    })


def _saturations(
    size: int, seed: int = 4
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]:
    rng = np.random.default_rng(seed)
    sw = rng.uniform(0.25, 0.6, size)
    sg = rng.uniform(0.07, 0.3, size)
    return sw, 1.0 - sw - sg, sg


def test_groups_hold_ascending_cells_of_each_region() -> None:
    groups = group_cells_by_region(saturation_region=np.array([2, 1, 2, 1, 3], dtype=np.int32))
    assert groups.saturation_regions == (1, 2, 3)
    assert groups.imbibition_regions == (0, 0, 0)
    assert [cells.tolist() for cells in groups.cell_indices] == [[1, 3], [0, 2], [4]]


def test_one_region_is_a_single_group_over_every_cell() -> None:
    groups = group_cells_by_region(saturation_region=np.ones(5, dtype=np.int32))
    assert len(groups) == 1
    assert groups.cell_indices == (None,)


def test_groups_follow_the_pair_of_saturation_and_imbibition_regions() -> None:
    groups = group_cells_by_region(
        saturation_region=np.array([1, 1, 2, 1], dtype=np.int32),
        imbibition_region=np.array([2, 1, 1, 2], dtype=np.int32),
    )
    assert list(zip(groups.saturation_regions, groups.imbibition_regions, strict=True)) == [
        (1, 1),
        (1, 2),
        (2, 1),
    ]
    assert [cells.tolist() for cells in groups.cell_indices] == [[1], [0, 3], [2]]


def test_regions_without_a_saturation_region_cannot_be_grouped() -> None:
    from bores.errors import ValidationError

    with pytest.raises(ValidationError):
        Regions().group_saturation_cells()


@pytest.mark.parametrize("precomputed", [True, False])
def test_each_cell_gets_the_value_of_its_own_regions_tables(precomputed: bool) -> None:
    satfunc = _satfunc()
    size = 60
    region = (np.arange(size) % 3 + 1).astype(np.int32)
    sw, so, sg = _saturations(size)
    groups = group_cells_by_region(saturation_region=region) if precomputed else None
    cache = compute_satfunc_cache(
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        saturation_region=region,
        satfunc=satfunc,
        region_groups=groups,
        dtype=np.float64,
    )
    for number in (1, 2, 3):
        cells = region == number
        tables = satfunc[number]
        relperm, derivatives = tables.relative_permeability.evaluate_with_derivatives(
            water_saturation=sw[cells], oil_saturation=so[cells], gas_saturation=sg[cells]
        )
        np.testing.assert_array_equal(cache.water_relative_permeability[cells], relperm["water"])
        np.testing.assert_array_equal(cache.oil_relative_permeability[cells], relperm["oil"])
        np.testing.assert_array_equal(cache.dkrg_dsg[cells], derivatives["dkrg_dsg"])
        if tables.capillary_pressure is None:
            assert (cache.oil_water_capillary_pressure[cells] == 0.0).all()
        else:
            capillary, _ = tables.capillary_pressure.evaluate_with_derivatives(
                water_saturation=sw[cells], oil_saturation=so[cells], gas_saturation=sg[cells]
            )
            np.testing.assert_array_equal(
                cache.oil_water_capillary_pressure[cells], capillary["oil_water"]
            )
    np.testing.assert_array_equal(cache.saturation_region, region)


def test_reusing_the_cache_leaves_no_value_from_the_previous_regions() -> None:
    satfunc = _satfunc()
    size = 30
    sw, so, sg = _saturations(size)
    with_capillary = np.ones(size, dtype=np.int32)
    without_capillary = np.full(size, 2, dtype=np.int32)

    cache = compute_satfunc_cache(
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        saturation_region=with_capillary,
        satfunc=satfunc,
        region_groups=group_cells_by_region(saturation_region=with_capillary),
        dtype=np.float64,
    )
    assert not np.isnan(cache.oil_water_capillary_pressure).any()

    reused = compute_satfunc_cache(
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        saturation_region=without_capillary,
        satfunc=satfunc,
        region_groups=group_cells_by_region(saturation_region=without_capillary),
        out=cache,
    )
    assert reused is cache
    assert (reused.oil_water_capillary_pressure == 0.0).all()
    assert (reused.dpcgo_dsg == 0.0).all()
    assert not np.isnan(reused.water_relative_permeability).any()


def test_region_numbers_without_a_table_are_reported_together() -> None:
    from bores.errors import ValidationError

    satfunc = _satfunc()
    groups = group_cells_by_region(
        saturation_region=np.array([1, 2, 7], dtype=np.int32),
        imbibition_region=np.array([2, 9, 1], dtype=np.int32),
    )
    with pytest.raises(ValidationError, match=r"`SATNUM` \[7\].*`IMBNUM` \[9\]"):
        satfunc.validate_region_groups(groups)


def test_valid_region_numbers_and_unused_imbibition_regions_pass() -> None:
    satfunc = _satfunc()
    satfunc.validate_region_groups(
        group_cells_by_region(saturation_region=np.array([1, 2, 3], dtype=np.int32))
    )
    satfunc.validate_region_groups(
        group_cells_by_region(
            saturation_region=np.array([1, 2, 3], dtype=np.int32),
            imbibition_region=np.array([3, 2, 1], dtype=np.int32),
        )
    )


def test_a_region_without_capillary_pressure_leaves_its_phase_pressures_finite() -> None:
    from bores.blackoil.caches.pvt import compute_pvt_cache
    from bores.types import FluidPhase
    from tests.blackoil.pvt.synthetic_tables import (
        SingleRegionPVT,
        build_gas_table,
        build_oil_table,
    )

    size = 12
    sw, so, sg = _saturations(size)
    region = np.full(size, 3, dtype=np.int32)
    satfunc_cache = compute_satfunc_cache(
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        saturation_region=region,
        satfunc=_satfunc(),
        dtype=np.float64,
    )
    pvt = SingleRegionPVT(
        oil=build_oil_table(dtype=np.dtype(np.float64)),
        gas=build_gas_table(dtype=np.dtype(np.float64)),
    )
    cache = compute_pvt_cache(
        pressure=np.full(size, 3000.0),
        temperature=np.full(size, 200.0),
        solution_gas_oil_ratio=np.full(size, 150.0),
        pvt_region=np.ones(size, dtype=np.int32),
        pvt=pvt,
        reference_phase=FluidPhase.OIL,
        oil_water_capillary_pressure=satfunc_cache.oil_water_capillary_pressure,
        gas_oil_capillary_pressure=satfunc_cache.gas_oil_capillary_pressure,
        dtype=np.float64,
    )
    assert np.isfinite(cache.gas_formation_volume_factor).all()
    assert np.isfinite(cache.gas_viscosity).all()


class TestScaledSaturationFunctions:
    """Cells scaled to their own end-points get curves of their own, others are read as they are."""

    def make(self) -> tuple[SatFunc, np.ndarray]:
        from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable
        from tests.blackoil.satfunc.relperm.test_scaled import make_gas_oil, make_oil_water

        table = ThreePhaseRelPermTable(
            oil_water_table=make_oil_water("water"),
            gas_oil_table=make_gas_oil("gas"),
            mixing_rule="min_rule",
        )
        return SatFunc(tables={1: SatFuncTables(table), 2: SatFuncTables(table)}), np.array(
            [1, 1, 2, 2], dtype=np.int32
        )

    def test_a_group_scales_to_its_maximum_and_the_other_is_unchanged(self) -> None:
        import attrs

        from bores.blackoil.satfunc.scaling.factories import build_endpoint_scaling
        from tests.blackoil.satfunc.scaling.test_factories import make_rock

        satfunc, regions = self.make()
        rock = make_rock("KRW\n 0.4 0.4 0.8 0.8 /\n")
        # Only the first region has end-points of its own: the second keeps its table's.
        rock = attrs.evolve(
            rock,
            drainage_endpoints=attrs.evolve(
                rock.drainage_endpoints,
                maximum_water_relative_permeability=np.array([0.4, 0.4, np.nan, np.nan]),
            ),
        )
        scaling = build_endpoint_scaling(rock=rock, satfunc=satfunc, saturation_region=regions)
        assert scaling is not None
        groups = group_cells_by_region(saturation_region=regions)
        grouped = scaling.for_groups(region_groups=groups, satfunc=satfunc)
        sw = np.full(4, 0.95)
        so = np.full(4, 0.05)
        sg = np.zeros(4)
        plain = compute_satfunc_cache(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
        )
        scaled = compute_satfunc_cache(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
            endpoints=grouped,
        )
        np.testing.assert_allclose(scaled.water_relative_permeability[:2], 0.4, atol=1e-6)
        np.testing.assert_allclose(
            scaled.water_relative_permeability[2:],
            plain.water_relative_permeability[2:],
            atol=1e-6,
        )


class TestLeverettJPerCellRock:
    """A Leverett J-function curve is evaluated with each cell's own porosity and permeability."""

    def table(self, *, porosity: float, permeability: float):
        from bores.blackoil.satfunc.capillary_pressure.models.leverett_j import (
            LeverettJCapillaryPressureTable,
        )

        return LeverettJCapillaryPressureTable(
            irreducible_water_saturation=0.2,
            residual_oil_saturation_water=0.2,
            residual_oil_saturation_gas=0.1,
            residual_gas_saturation=0.05,
            porosity=porosity,
            permeability=permeability,
        )

    def satfunc(self, **rock: float) -> SatFunc:
        return SatFunc(
            tables={
                1: SatFuncTables(
                    relative_permeability=_relperm_table("baker_linear_rule"),
                    capillary_pressure=self.table(**rock),
                )
            }
        )

    def test_two_cells_get_the_pressure_of_two_scalar_rocks(self) -> None:
        from bores.blackoil.satfunc.scaling.factories import get_leverett_rock_arguments_by_group

        regions = np.ones(2, dtype=np.int32)
        sw = np.array([0.4, 0.4])
        so = np.array([0.5, 0.5])
        sg = np.array([0.1, 0.1])
        groups = group_cells_by_region(saturation_region=regions)
        rock = type("RockLike", (), {})()
        rock.porosity = np.array([0.1, 0.3])
        rock.absolute_permeability = type(
            "Permeability",
            (),
            dict(x=np.array([50.0, 400.0]), y=np.array([150.0, 400.0])),
        )()
        satfunc = self.satfunc(porosity=0.2, permeability=100.0)
        per_cell = compute_satfunc_cache(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=regions,
            satfunc=satfunc,
            region_groups=groups,
            leverett_rock=get_leverett_rock_arguments_by_group(
                rock=rock,  # type: ignore[arg-type]
                satfunc=satfunc,
                region_groups=groups,
            ),
            dtype=np.float64,
        )
        for cell, (porosity, permeability) in enumerate([(0.1, 100.0), (0.3, 400.0)]):
            scalar = compute_satfunc_cache(
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                saturation_region=regions,
                satfunc=self.satfunc(porosity=porosity, permeability=permeability),
                region_groups=groups,
                dtype=np.float64,
            )
            np.testing.assert_allclose(
                per_cell.oil_water_capillary_pressure[cell],
                scalar.oil_water_capillary_pressure[cell],
                rtol=1e-12,
            )
        assert per_cell.oil_water_capillary_pressure[0] != pytest.approx(
            per_cell.oil_water_capillary_pressure[1]
        )

    def test_a_table_that_does_not_depend_on_the_rock_gets_nothing(self) -> None:
        from bores.blackoil.satfunc.scaling.factories import get_leverett_rock_arguments_by_group

        groups = group_cells_by_region(saturation_region=np.array([1, 1], dtype=np.int32))
        assert (
            get_leverett_rock_arguments_by_group(
                rock=None,  # type: ignore[arg-type]
                satfunc=_satfunc(),
                region_groups=groups,
            )
            is None
        )


def test_without_capillary_effects_the_pressures_are_not_evaluated_and_the_rest_is_unchanged() -> (
    None
):
    satfunc = _satfunc()
    size = 60
    region = (np.arange(size) % 3 + 1).astype(np.int32)
    sw, so, sg = _saturations(size)

    def evaluate(enabled: bool):
        return compute_satfunc_cache(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            saturation_region=region,
            satfunc=satfunc,
            capillary_effects_enabled=enabled,
            dtype=np.float64,
        )

    on, off = evaluate(True), evaluate(False)
    pressure_fields = (
        "oil_water_capillary_pressure",
        "gas_oil_capillary_pressure",
        "gas_water_capillary_pressure",
        "dpcow_dsw",
        "dpcow_dso",
        "dpcgo_dso",
        "dpcgo_dsg",
        "dpcgw_dsg",
    )
    assert np.abs(on.oil_water_capillary_pressure).max() > 0.0
    for name in pressure_fields:
        assert not np.any(np.nan_to_num(getattr(off, name))), name
    for name in on._fields:
        if name not in pressure_fields:
            np.testing.assert_array_equal(getattr(off, name), getattr(on, name), err_msg=name)
