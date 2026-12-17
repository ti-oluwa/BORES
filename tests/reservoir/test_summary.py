"""Tests for `bores.reservoir.summary`."""

import types

import numpy as np
import pytest

from bores.constants import c
from bores.deck import DeckFile
from bores.errors import SummaryError
from bores.reservoir import summary as reservoir_summary
from bores.reservoir import summary as rs
from bores.reservoir.deck import get_fluid_in_place_regions
from bores.simulation.case import load_summary_schedule
from bores.types import UnitSystem
from bores.wells import summary as well_summary

PORE_VOLUMES = np.array([1000.0, 2000.0, 3000.0, 4000.0])


def make_workspace(pressure=3000.0):
    state = types.SimpleNamespace(
        pressure=np.full(4, pressure),
        oil_saturation=np.array([0.5, 0.6, 0.4, 0.0]),
        water_saturation=np.array([0.3, 0.3, 0.3, 0.3]),
        gas_saturation=np.array([0.2, 0.1, 0.3, 0.7]),
        solution_gor=np.array([500.0, 400.0, 300.0, 200.0]),
        gas_solubility_in_water=np.array([20.0, 20.0, 10.0, np.nan]),
    )
    pvt = types.SimpleNamespace(
        oil_formation_volume_factor=np.array([1.2, 1.25, 1.3, 1.35]),
        water_formation_volume_factor=np.ones(4),
        gas_formation_volume_factor=np.array([0.005, 0.005, 0.006, 0.006]),
        vaporized_oil_gas_ratio=np.array([1e-4, 2e-4, np.nan, 5e-5]),
    )
    return types.SimpleNamespace(reservoir=state, physics=types.SimpleNamespace(pvt=pvt))


def make_model(regions=None, unit_system=UnitSystem.FIELD):
    reservoir = types.SimpleNamespace(
        compute_pore_volumes=lambda pressure: PORE_VOLUMES * (1.0 + 1e-5 * (pressure - 3000.0)),
        regions=None
        if regions is None
        else types.SimpleNamespace(fluid_in_place_region=np.asarray(regions)),
        grid=types.SimpleNamespace(
            dimensions=types.SimpleNamespace(
                nx=2, ny=2, nz=1, flat_index=lambda i, j, k: i + 2 * j + 4 * k
            )
        ),
    )
    return types.SimpleNamespace(reservoir=reservoir, unit_system=unit_system)


@pytest.fixture
def workspace(monkeypatch):
    workspace = make_workspace()
    monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
    return workspace


def cell_volumes():
    to_stb = c.CUBIC_FEET_TO_STB
    oil = np.array([0.5, 0.6, 0.4, 0.0]) * PORE_VOLUMES / np.array([1.2, 1.25, 1.3, 1.35])
    water = 0.3 * PORE_VOLUMES
    free_gas = (
        np.array([0.2, 0.1, 0.3, 0.7]) * PORE_VOLUMES / np.array([0.005, 0.005, 0.006, 0.006])
    )
    vaporized = np.array([1e-4, 2e-4, 0.0, 5e-5]) * free_gas / to_stb
    gas_in_oil = np.array([500.0, 400.0, 300.0, 200.0]) * oil * to_stb
    gas_in_water = np.array([20.0, 20.0, 10.0, 0.0]) * water * to_stb
    return oil, vaporized, free_gas, gas_in_oil, gas_in_water, water


def deck_from(tmp_path, text, unit="FIELD"):
    path = tmp_path / "case.DATA"
    path.write_text(f"RUNSPEC\n{unit}\nSCHEDULE\n{text}")
    return DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)


def region_model(region_numbers, unit_system=UnitSystem.FIELD):
    pore_volumes = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    regions = (
        None
        if region_numbers is None
        else types.SimpleNamespace(fluid_in_place_region=np.asarray(region_numbers))
    )
    reservoir = types.SimpleNamespace(
        pore_volumes=pore_volumes,
        compute_pore_volumes=lambda pressure: pore_volumes * (1.0 + 1e-5 * (pressure - 3000.0)),
        regions=regions,
    )
    return types.SimpleNamespace(reservoir=reservoir, unit_system=unit_system)


def region_workspace():
    state = types.SimpleNamespace(
        pressure=np.full(4, 3000.0),
        oil_saturation=np.array([0.5, 0.6, 0.4, 0.3]),
        water_saturation=np.array([0.3, 0.3, 0.3, 0.3]),
        gas_saturation=np.array([0.2, 0.1, 0.3, 0.4]),
        solution_gor=np.array([500.0, 400.0, 300.0, 200.0]),
        gas_solubility_in_water=np.array([20.0, 20.0, 10.0, 10.0]),
    )
    pvt = types.SimpleNamespace(
        oil_formation_volume_factor=np.array([1.2, 1.25, 1.3, 1.35]),
        water_formation_volume_factor=np.array([1.0, 1.0, 1.0, 1.0]),
        gas_formation_volume_factor=np.array([0.005, 0.005, 0.006, 0.006]),
        vaporized_oil_gas_ratio=np.array([1e-4, 2e-4, np.nan, 5e-5]),
    )
    return types.SimpleNamespace(reservoir=state, physics=types.SimpleNamespace(pvt=pvt))


@pytest.fixture
def with_workspace(monkeypatch):
    monkeypatch.setattr(reservoir_summary, "get_workspace", lambda *, context: region_workspace())


def well_vector_context():
    from bores.schedule.base import ScheduleContext
    from bores.simulation.workspace import SimulationWorkspace
    from bores.wells.compile import WellKind
    from bores.wells.workspace import accumulate_well_volumes, build_wells_workspace

    rows = {"P1": 0, "I1": 1}
    wells = types.SimpleNamespace(
        names=("P1", "I1"),
        well_kinds=np.array([WellKind.PRODUCER, WellKind.INJECTOR], dtype=np.int32),
        well_row=lambda *, name: rows[name],
    )
    workspace = build_wells_workspace(n_wells=2, n_connections=2)
    workspace.surface_oil_rates[:] = [1000.0, 0.0]
    workspace.surface_water_rates[:] = [400.0, 1200.0]
    workspace.surface_gas_rates[:] = [5e5, 0.0]
    accumulate_well_volumes(workspace=workspace, step_size=10.0)
    context = ScheduleContext(
        time=10.0,
        extra={"workspace": SimulationWorkspace(None, None, None, workspace, None, None, None)},
    )
    return types.SimpleNamespace(wells=wells, unit_system=UnitSystem.FIELD), context


def test_field_in_place_splits_add_up_to_the_totals(workspace):
    model = make_model()
    oil, vaporized, free_gas, gas_in_oil, gas_in_water, water = cell_volumes()

    assert rs.FieldOilInPlaceInOil()(model, None) == pytest.approx(oil.sum())
    assert rs.FieldOilInPlaceInGas()(model, None) == pytest.approx(vaporized.sum())
    assert rs.FieldOilInPlace()(model, None) == pytest.approx(oil.sum() + vaporized.sum())
    assert rs.FieldGasInPlaceFree()(model, None) == pytest.approx(free_gas.sum())
    assert rs.FieldGasInPlaceDissolved()(model, None) == pytest.approx(
        gas_in_oil.sum() + gas_in_water.sum()
    )
    assert rs.FieldGasInPlace()(model, None) == pytest.approx(
        free_gas.sum() + gas_in_oil.sum() + gas_in_water.sum()
    )
    assert rs.FieldWaterInPlace()(model, None) == pytest.approx(water.sum())


def test_field_equals_the_sum_of_its_regions(workspace):
    model = make_model(regions=[1, 1, 2, 2])
    for field_cls, region_cls in [
        (rs.FieldOilInPlace, rs.RegionOilInPlace),
        (rs.FieldGasInPlace, rs.RegionGasInPlace),
        (rs.FieldGasInPlaceDissolved, rs.RegionGasInPlaceDissolved),
        (rs.FieldPoreVolume, rs.RegionPoreVolume),
    ]:
        regions_total = sum(region_cls(region=r)(model, None) for r in (1, 2))
        assert field_cls()(model, None) == pytest.approx(regions_total)


def test_pore_volume_follows_the_current_pressure(workspace):
    model = make_model()
    assert rs.FieldPoreVolume()(model, None) == pytest.approx(PORE_VOLUMES.sum())
    workspace.reservoir.pressure = np.full(4, 4000.0)
    assert rs.FieldPoreVolume()(model, None) == pytest.approx(PORE_VOLUMES.sum() * 1.01)


def test_average_pressure_weights(workspace):
    workspace.reservoir.pressure = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    model = make_model(regions=[1, 1, 2, 2])
    pressures = workspace.reservoir.pressure

    # Pore volumes shift with pressure here, so weight by the model's own current volumes.
    volumes = model.reservoir.compute_pore_volumes(pressures)
    assert rs.FieldAveragePressure()(model, None) == pytest.approx(
        (pressures * volumes).sum() / volumes.sum()
    )

    hydrocarbon = (np.array([0.5, 0.6, 0.4, 0.0]) + np.array([0.2, 0.1, 0.3, 0.7])) * volumes
    assert rs.FieldHydrocarbonAveragePressure()(model, None) == pytest.approx(
        (pressures * hydrocarbon).sum() / hydrocarbon.sum()
    )
    assert rs.RegionAveragePressure(region=2)(model, None) == pytest.approx(
        (pressures[2:] * volumes[2:]).sum() / volumes[2:].sum()
    )


def test_hydrocarbon_average_pressure_is_nan_without_hydrocarbon(workspace):
    workspace.reservoir.oil_saturation = np.zeros(4)
    workspace.reservoir.gas_saturation = np.zeros(4)
    assert np.isnan(rs.FieldHydrocarbonAveragePressure()(make_model(), None))


def test_region_with_no_cells_is_an_error(workspace):
    with pytest.raises(SummaryError, match="region 3 has no cells"):
        rs.RegionOilInPlace(region=3)(make_model(regions=[1, 1, 2, 2]), None)


def test_no_regions_means_region_one_covers_the_field(workspace):
    model = make_model()
    assert rs.RegionOilInPlace(region=1)(model, None) == pytest.approx(
        rs.FieldOilInPlace()(model, None)
    )
    with pytest.raises(SummaryError):
        rs.RegionOilInPlace(region=2)(model, None)


def test_report_keys():
    assert rs.FieldOilInPlace().key == "FOIP"
    assert rs.RegionGasInPlaceFree(region=4).key == "RGIPG:4"
    assert rs.BlockPoreVolume(i=0, j=1, k=0).key == "BPORV:1,2,1"


def test_block_pore_volume_reads_the_model(workspace):
    model = make_model()
    assert rs.BlockPoreVolume(i=1, j=1, k=0)(model, None) == pytest.approx(4000.0)
    workspace.reservoir.pressure = np.full(4, 4000.0)
    assert rs.BlockPoreVolume(i=0, j=1, k=0)(model, None) == pytest.approx(3000.0 * 1.01)


class TestRegionInPlaceFromDeck:
    """Region fluids in place and their deck vectors."""

    def test_region_in_place_matches_hand_calculation(self, with_workspace):
        model = region_model([1, 1, 2, 2])
        to_stb = c.CUBIC_FEET_TO_STB
        oil_ft3 = np.array([
            0.5 * 1000 / 1.2,
            0.6 * 2000 / 1.25,
            0.4 * 3000 / 1.3,
            0.3 * 4000 / 1.35,
        ])
        free_gas = np.array([0.2 * 1000 / 0.005, 0.1 * 2000 / 0.005, 0.3 * 3000 / 0.006])
        water_ft3 = np.array([0.3 * 1000, 0.3 * 2000, 0.3 * 3000, 0.3 * 4000])

        # Oil in the oil phase plus oil vaporized in the free gas, in cubic feet. Rv is in STB per scf.
        vaporized = np.array([1e-4, 2e-4, 0.0]) * free_gas / to_stb
        roip = reservoir_summary.RegionOilInPlace(region=1)(model, None)
        assert roip == pytest.approx(oil_ft3[:2].sum() + vaporized[:2].sum())
        assert reservoir_summary.RegionOilInPlace(region=2)(model, None) == pytest.approx(
            oil_ft3[2:].sum() + 5e-5 * (0.4 * 4000 / 0.006) / to_stb
        )

        assert reservoir_summary.RegionWaterInPlace(region=2)(model, None) == pytest.approx(
            water_ft3[2:].sum()
        )

        # Free gas, gas in the oil (Rs, scf/STB) and gas in the water (Rsw, scf/STB), in scf.
        in_oil = np.array([500.0, 400.0]) * oil_ft3[:2] * to_stb
        in_water = np.array([20.0, 20.0]) * water_ft3[:2] * to_stb
        assert reservoir_summary.RegionGasInPlace(region=1)(model, None) == pytest.approx(
            (free_gas[:2] + in_oil + in_water).sum()
        )

    def test_a_model_without_vaporized_oil_or_gas_in_water_reads_those_as_zero(self, monkeypatch):
        workspace = region_workspace()
        workspace.physics.pvt.vaporized_oil_gas_ratio = np.full(4, np.nan)
        workspace.reservoir.gas_solubility_in_water = np.full(4, np.nan)
        monkeypatch.setattr(reservoir_summary, "get_workspace", lambda *, context: workspace)
        model = region_model(None)
        oil_ft3 = np.array([
            0.5 * 1000 / 1.2,
            0.6 * 2000 / 1.25,
            0.4 * 3000 / 1.3,
            0.3 * 4000 / 1.35,
        ])
        assert reservoir_summary.RegionOilInPlace(region=1)(model, None) == pytest.approx(
            oil_ft3.sum()
        )
        free = np.array([
            0.2 * 1000 / 0.005,
            0.1 * 2000 / 0.005,
            0.3 * 3000 / 0.006,
            0.4 * 4000 / 0.006,
        ])
        dissolved = np.array([500.0, 400.0, 300.0, 200.0]) * oil_ft3 * c.CUBIC_FEET_TO_STB
        assert reservoir_summary.RegionGasInPlace(region=1)(model, None) == pytest.approx(
            (free + dissolved).sum()
        )

    def test_regions_partition_the_field_and_other_unit_systems_need_no_barrel_conversion(
        self,
        with_workspace,
    ):
        model = region_model([1, 2, 1, 2])
        total = sum(reservoir_summary.RegionOilInPlace(region=r)(model, None) for r in (1, 2))
        assert total == pytest.approx(
            reservoir_summary.RegionOilInPlace(region=1)(region_model(None), None)
        )
        metric_model = region_model(None, UnitSystem.METRIC)
        metric_water = reservoir_summary.RegionWaterInPlace(region=1)(metric_model, None)
        field_water = reservoir_summary.RegionWaterInPlace(region=1)(region_model(None), None)
        assert metric_water == pytest.approx(field_water)

    def test_region_without_cells_and_keys(self, with_workspace):
        with pytest.raises(Exception, match="has no cells"):
            reservoir_summary.RegionOilInPlace(region=7)(region_model([1, 1, 2, 2]), None)
        assert reservoir_summary.RegionGasInPlace(region=3).key == "RGIP:3"

    def test_deck_loads_region_vectors_for_listed_and_all_regions(self, tmp_path):
        deck = deck_from(tmp_path, "")
        assert get_fluid_in_place_regions(deck) == [1]
        text = "RUNSPEC\nFIELD\nSUMMARY\nROIP\n 2 /\nRGIP\n/\nTSTEP\n 10 /\n"
        path = tmp_path / "s.DATA"
        path.write_text(text)
        summary_deck = (
            DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)
        )
        items = load_summary_schedule(summary_deck)
        names = {
            type(quantity).__name__ + ":" + str(quantity.region)
            for item in items
            for quantity in getattr(item.action, "quantities", ())
        }
        assert {"RegionOilInPlace:2", "RegionGasInPlace:1"} <= names


class TestRegionInPlaceAtPressure:
    """Region in place uses the pore volume at the current pressure."""

    def test_region_in_place_uses_the_pore_volume_at_the_current_pressure(self, monkeypatch):
        workspace = region_workspace()
        workspace.reservoir.pressure = np.full(4, 4000.0)
        monkeypatch.setattr(reservoir_summary, "get_workspace", lambda *, context: workspace)
        reference = reservoir_summary.RegionWaterInPlace(region=1)(region_model(None), None)
        compressed = 0.3 * 1000 + 0.3 * 2000 + 0.3 * 3000 + 0.3 * 4000
        assert reference == pytest.approx(compressed * 1.01)

    @pytest.mark.parametrize(
        ("vector", "well_name", "expected"),
        [
            (well_summary.WellWaterProductionRate, "P1", 400.0),
            (well_summary.WellWaterProductionRate, "I1", 0.0),
            (well_summary.WellWaterInjectionRate, "I1", 1200.0),
            (well_summary.WellWaterInjectionRate, "P1", 0.0),
            (well_summary.WellWaterProductionTotal, "I1", 0.0),
            (well_summary.WellWaterInjectionTotal, "P1", 0.0),
            (well_summary.WellWaterInjectionTotal, "I1", 12000.0),
            (well_summary.WellWaterCut, "I1", 0.0),
        ],
    )
    def test_per_well_vectors_only_report_wells_of_their_own_kind(
        self, vector, well_name, expected
    ):
        model, context = well_vector_context()
        assert vector(well_name=well_name)(model, context) == pytest.approx(expected)
