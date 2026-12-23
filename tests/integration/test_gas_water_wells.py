"""Wells in a gas-water model resolve without oil."""

from collections.abc import Iterator

import numpy as np
import pytest

from bores.blackoil.pvt.tables import PVTTables
from bores.precision import with_precision
from bores.types import FluidPhase, Number
from bores.wells.compile import InjectorControlModeTag, ProducerControlModeTag
from bores.wells.hydraulics.base import PhaseValues, compile_connection_fluids
from bores.wells.resolution.engine import resolve_well_control
from bores.wells.resolution.spec import ConnectionPressureMode
from bores.wells.state import ConnectionSample
from bores.wells.workspace import WellsWorkspace
from tests.wells.factories import CORRELATIONS, Well, make_samples

WATER_SATURATIONS = [0.6, 0.7, 0.8]

PRESSURES = [3000.0, 3010.0, 3020.0]

# What the PVT cache holds for an absent oil: a formation volume factor of one, a viscosity of
# one and zero density, with no saturation, mobility, or dissolved gas.

ABSENT_OIL_DENSITY = 0.0

ABSENT_OIL_VISCOSITY = 1.0

ABSENT_OIL_FORMATION_VOLUME_FACTOR = 1.0


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with with_precision(np.float64):
        yield


def gas_water_samples(
    pressures: list[Number] = PRESSURES, water_saturations: list[Number] = WATER_SATURATIONS
) -> list[ConnectionSample]:
    """Samples with water and gas filling the pores and the oil values of an absent oil."""
    gas_saturations = [1.0 - water for water in water_saturations]
    samples = []
    for sample in make_samples(pressures, water_saturations, gas_saturations):
        samples.append(
            sample._replace(
                saturations=PhaseValues(0.0, *sample.saturations[1:]),
                mobilities=PhaseValues(0.0, *sample.mobilities[1:]),
                densities=PhaseValues(ABSENT_OIL_DENSITY, *sample.densities[1:]),
                viscosities=PhaseValues(ABSENT_OIL_VISCOSITY, *sample.viscosities[1:]),
                formation_volume_factors=PhaseValues(
                    ABSENT_OIL_FORMATION_VOLUME_FACTOR, *sample.formation_volume_factors[1:]
                ),
                solution_gas_oil_ratio=0.0,
                vaporized_oil_gas_ratio=0.0,
            )
        )
    return samples


def resolve(
    well: Well,
    *,
    control_mode: InjectorControlModeTag | ProducerControlModeTag,
    target_rate: Number | None = None,
    bhp: None = None,
) -> WellsWorkspace:
    well.system.controls.control_modes[0] = control_mode
    if target_rate is not None:
        well.system.controls.target_rates[0] = target_rate
    if bhp is not None:
        well.system.controls.target_bhps[0] = bhp
    fluids = compile_connection_fluids(connection_samples=gas_water_samples(), dtype=np.float64)
    resolve_well_control(
        compiled_system=well.system,
        well_row=0,
        tubing_performance=well.tubing,
        connection_fluids=fluids,
        workspace=well.workspace,
        spec=well.spec,
        surface_sample=well.surface_sample,
    )
    return well.workspace


@pytest.fixture(scope="module")
def gas_water_pvt_tables(tmp_path_factory: pytest.TempPathFactory) -> PVTTables:
    import warnings

    from bores.deck import DeckFile
    from bores.simulation.case.deck import load_case
    from tests.factories import build_gas_water_text

    path = tmp_path_factory.mktemp("deck") / "gaswater.DATA"
    path.write_text(build_gas_water_text(), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = load_case(DeckFile(path, encoding="utf-8"), temperature=200.0)
    return case.model.fluid.pvt.regions[1].tables


class TestGasWaterWells:
    """Wells in a model without oil."""

    @pytest.mark.parametrize(
        "mode", [ConnectionPressureMode.UNIFORM_BHP, ConnectionPressureMode.HYDRAULIC]
    )
    def test_a_rate_controlled_gas_injector_reaches_its_target_with_no_oil(
        self, mode: ConnectionPressureMode
    ) -> None:
        from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

        tubing = homogeneous_wellbore(tubing_inner_diameter=0.25)
        well = Well(kind="injector", bhp=4500.0, injected=FluidPhase.GAS, mode=mode, tubing=tubing)
        free = resolve(well, control_mode=InjectorControlModeTag.BHP)
        unconstrained_rate = float(free.surface_gas_rates[0])
        assert unconstrained_rate > 0.0

        target = 0.5 * unconstrained_rate
        workspace = resolve(well, control_mode=InjectorControlModeTag.RATE, target_rate=target)
        assert float(workspace.surface_gas_rates[0]) == pytest.approx(target, rel=1e-6)
        assert np.isfinite(workspace.bhps[0]) and 0.0 < workspace.bhps[0] < 4500.0
        assert not np.any(workspace.connection_oil_rates)
        assert not workspace.surface_oil_rates[0]
        assert not workspace.surface_water_rates[0]
        for field in ("connection_gas_rates", "connection_pressures", "surface_gas_rates"):
            assert np.all(np.isfinite(getattr(workspace, field))), field

    @pytest.mark.parametrize(
        "mode", [ConnectionPressureMode.UNIFORM_BHP, ConnectionPressureMode.HYDRAULIC]
    )
    def test_a_producer_makes_water_and_gas_and_no_oil(self, mode: ConnectionPressureMode) -> None:
        from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

        tubing = homogeneous_wellbore(tubing_inner_diameter=0.25)
        well = Well(kind="producer", bhp=1000.0, mode=mode, tubing=tubing)
        workspace = resolve(well, control_mode=ProducerControlModeTag.BHP)
        assert float(workspace.surface_water_rates[0]) > 0.0
        assert float(workspace.surface_gas_rates[0]) > 0.0
        assert not workspace.surface_oil_rates[0]
        assert not np.any(workspace.connection_oil_rates)
        for field in ("bhps", "connection_water_rates", "connection_gas_rates"):
            assert np.all(np.isfinite(getattr(workspace, field))), field

    def test_tubing_fluids_are_built_without_an_oil_table(
        self, gas_water_pvt_tables: PVTTables
    ) -> None:
        from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

        assert gas_water_pvt_tables.oil is None
        table = build_tubing_fluid_table(
            pvt_tables=gas_water_pvt_tables, temperature=200.0, gas_liquid_surface_tension=20.0
        )
        for name in table._fields:
            values = np.asarray(getattr(table, name))
            assert np.all(np.isfinite(values)), name
        np.testing.assert_array_equal(table.oil_formation_volume_factors, 1.0)
        assert not np.any(table.solution_gas_oil_ratios)
        assert not np.any(table.oil_densities)
        assert not table.oil_surface_density
        assert table.gas_surface_density > 0.0
        assert np.all(table.gas_densities > 0.0) and np.all(table.water_densities > 0.0)

    @pytest.mark.parametrize(
        "name",
        ["homogeneous", "beggs_and_brill", "hagedorn_brown", "gray", "woldesemayat_ghajar"],
    )
    def test_tubing_head_pressure_is_finite_and_below_bottom_hole_pressure_with_no_oil(
        self, gas_water_pvt_tables: PVTTables, name: str
    ) -> None:
        from bores.wells.hydraulics.dispatch import compute_tubing_head_pressure_from_table
        from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

        table = build_tubing_fluid_table(
            pvt_tables=gas_water_pvt_tables, temperature=200.0, gas_liquid_surface_tension=20.0
        )
        wellbore = CORRELATIONS[name](tubing_inner_diameter=0.25, tubing_fluid_table=table)
        thp = compute_tubing_head_pressure_from_table(
            wellbore=wellbore,
            reference_depth=8000.0,
            reference_pressure=3000.0,
            surface_rates=PhaseValues(0.0, 200.0, 2.0e5),
            is_injector=False,
            static_density=float("nan"),
        )
        assert np.isfinite(thp)
        assert 0.0 <= thp < 3000.0
