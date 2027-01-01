"""Tests for `bores.reservoir.summary`."""

import pickle
import types
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bores.constants import c
from bores.deck import DeckFile
from bores.errors import SummaryError
from bores.reservoir import summary as reservoir_summary
from bores.reservoir import summary as rs
from bores.reservoir.deck import get_fluid_in_place_regions
from bores.schedule.base import ScheduleContext
from bores.schedule.summary import SHARED_VALUES_KEY, SummaryReport
from bores.simulation.case.deck import load_summary_schedule
from bores.types import FloatArray, Number, OneDimension, UnitSystem

PORE_VOLUMES = np.array([1000.0, 2000.0, 3000.0, 4000.0])


def make_workspace(pressure: Number = 3000.0) -> SimpleNamespace:
    state = types.SimpleNamespace(
        pressure=np.full(4, pressure),
        oil_saturation=np.array([0.5, 0.6, 0.4, 0.0]),
        water_saturation=np.array([0.3, 0.3, 0.3, 0.3]),
        gas_saturation=np.array([0.2, 0.1, 0.3, 0.7]),
        solution_gor=np.array([500.0, 400.0, 300.0, 200.0]),
        gas_solubility_in_water=np.array([20.0, 20.0, 10.0, np.nan]),
        vaporized_water_gas_ratio=np.full(4, np.nan),
        water_vapor_volume_ratio=np.zeros(4),
    )
    pvt = types.SimpleNamespace(
        oil_formation_volume_factor=np.array([1.2, 1.25, 1.3, 1.35]),
        water_formation_volume_factor=np.ones(4),
        gas_formation_volume_factor=np.array([0.005, 0.005, 0.006, 0.006]),
        vaporized_oil_gas_ratio=np.array([1e-4, 2e-4, np.nan, 5e-5]),
        solution_gas_oil_ratio=np.array([500.0, 400.0, 300.0, 200.0]),
        vaporized_water_gas_ratio=np.full(4, np.nan),
    )
    return types.SimpleNamespace(reservoir=state, physics=types.SimpleNamespace(pvt=pvt))


def make_model(
    regions: list[int] | None = None, unit_system: UnitSystem = UnitSystem.FIELD
) -> SimpleNamespace:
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
def workspace(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    workspace = make_workspace()
    monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
    return workspace


def cell_volumes() -> tuple[FloatArray[OneDimension], ...]:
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


def deck_from(tmp_path: Path, text: str, unit: str = "FIELD") -> DeckFile:
    path = tmp_path / "case.DATA"
    path.write_text(f"RUNSPEC\n{unit}\nSCHEDULE\n{text}")
    return DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)


def region_model(
    region_numbers: list[int] | None, unit_system: UnitSystem = UnitSystem.FIELD
) -> SimpleNamespace:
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


def region_workspace() -> SimpleNamespace:
    state = types.SimpleNamespace(
        pressure=np.full(4, 3000.0),
        oil_saturation=np.array([0.5, 0.6, 0.4, 0.3]),
        water_saturation=np.array([0.3, 0.3, 0.3, 0.3]),
        gas_saturation=np.array([0.2, 0.1, 0.3, 0.4]),
        solution_gor=np.array([500.0, 400.0, 300.0, 200.0]),
        gas_solubility_in_water=np.array([20.0, 20.0, 10.0, 10.0]),
        vaporized_water_gas_ratio=np.full(4, np.nan),
        water_vapor_volume_ratio=np.zeros(4),
    )
    pvt = types.SimpleNamespace(
        oil_formation_volume_factor=np.array([1.2, 1.25, 1.3, 1.35]),
        water_formation_volume_factor=np.array([1.0, 1.0, 1.0, 1.0]),
        gas_formation_volume_factor=np.array([0.005, 0.005, 0.006, 0.006]),
        vaporized_oil_gas_ratio=np.array([1e-4, 2e-4, np.nan, 5e-5]),
        solution_gas_oil_ratio=np.array([500.0, 400.0, 300.0, 200.0]),
        vaporized_water_gas_ratio=np.full(4, np.nan),
    )
    return types.SimpleNamespace(reservoir=state, physics=types.SimpleNamespace(pvt=pvt))


@pytest.fixture
def with_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reservoir_summary, "get_workspace", lambda *, context: region_workspace())


def test_dissolved_gas_in_place_follows_the_ratio_the_solve_evaluated(
    workspace: SimpleNamespace,
) -> None:
    """The reservoir workspace keeps the ratio a cell had before its gas came out of solution."""
    workspace.physics.pvt.solution_gas_oil_ratio = np.array([100.0, 100.0, 100.0, 100.0])
    oil = cell_volumes()[0]
    expected = 100.0 * oil.sum() * c.CUBIC_FEET_TO_STB
    assert rs.FieldGasInPlaceDissolved()(make_model(), None) == pytest.approx(
        expected + cell_volumes()[4].sum()
    )


def test_field_in_place_splits_add_up_to_the_totals(workspace: SimpleNamespace) -> None:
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


def test_field_equals_the_sum_of_its_regions(workspace: SimpleNamespace) -> None:
    model = make_model(regions=[1, 1, 2, 2])
    for field_cls, region_cls in [
        (rs.FieldOilInPlace, rs.RegionOilInPlace),
        (rs.FieldGasInPlace, rs.RegionGasInPlace),
        (rs.FieldGasInPlaceDissolved, rs.RegionGasInPlaceDissolved),
        (rs.FieldPoreVolume, rs.RegionPoreVolume),
    ]:
        regions_total = sum(region_cls(region=r)(model, None) for r in (1, 2))
        assert field_cls()(model, None) == pytest.approx(regions_total)


def test_pore_volume_follows_the_current_pressure(workspace: SimpleNamespace) -> None:
    model = make_model()
    assert rs.FieldPoreVolume()(model, None) == pytest.approx(PORE_VOLUMES.sum())
    workspace.reservoir.pressure = np.full(4, 4000.0)
    assert rs.FieldPoreVolume()(model, None) == pytest.approx(PORE_VOLUMES.sum() * 1.01)


def test_average_pressure_weights(workspace: SimpleNamespace) -> None:
    workspace.reservoir.pressure = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    model = make_model(regions=[1, 1, 2, 2])
    pressures = workspace.reservoir.pressure

    # Pore volumes shift with pressure here, so weight by the model's own current volumes.
    volumes = model.reservoir.compute_pore_volumes(pressures)
    assert rs.FieldPoreVolumeAveragePressure()(model, None) == pytest.approx(
        (pressures * volumes).sum() / volumes.sum()
    )

    # The field pressure leaves out the water-only cells: here the weight is hydrocarbon volume.
    hydrocarbon = (np.array([0.5, 0.6, 0.4, 0.0]) + np.array([0.2, 0.1, 0.3, 0.7])) * volumes
    for vector in (rs.FieldAveragePressure, rs.FieldHydrocarbonAveragePressure):
        assert vector()(model, None) == pytest.approx(
            (pressures * hydrocarbon).sum() / hydrocarbon.sum()
        )
    assert rs.RegionPoreVolumeAveragePressure(region=2)(model, None) == pytest.approx(
        (pressures[2:] * volumes[2:]).sum() / volumes[2:].sum()
    )


def test_hydrocarbon_average_pressure_is_by_pore_volume_without_hydrocarbon(
    workspace: SimpleNamespace,
) -> None:
    workspace.reservoir.pressure = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    workspace.reservoir.oil_saturation = np.zeros(4)
    workspace.reservoir.gas_saturation = np.zeros(4)
    model = make_model()

    assert rs.FieldHydrocarbonAveragePressure()(model, None) == pytest.approx(
        rs.FieldPoreVolumeAveragePressure()(model, None)
    )


def test_average_pressure_of_co2_storage_is_by_pore_volume(
    workspace: SimpleNamespace,
) -> None:
    workspace.reservoir.pressure = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    model = make_model()
    runspec = types.SimpleNamespace(phases=types.SimpleNamespace(co2_storage=True))
    context = types.SimpleNamespace(extra={"runspec": runspec})

    assert rs.FieldAveragePressure()(model, context) == pytest.approx(
        rs.FieldPoreVolumeAveragePressure()(model, context)
    )


def test_region_with_no_cells_is_an_error(workspace: SimpleNamespace) -> None:
    with pytest.raises(SummaryError, match="region 3 has no cells"):
        rs.RegionOilInPlace(region=3)(make_model(regions=[1, 1, 2, 2]), None)


def test_no_regions_means_region_one_covers_the_field(workspace: SimpleNamespace) -> None:
    model = make_model()
    assert rs.RegionOilInPlace(region=1)(model, None) == pytest.approx(
        rs.FieldOilInPlace()(model, None)
    )
    with pytest.raises(SummaryError):
        rs.RegionOilInPlace(region=2)(model, None)


def test_report_keys() -> None:
    assert rs.FieldOilInPlace().key == "FOIP"
    assert rs.RegionGasInPlaceFree(region=4).key == "RGIPG:4"
    assert rs.BlockPoreVolume(i=0, j=1, k=0).key == "BPORV:1,2,1"


def test_block_pore_volume_reads_the_model(workspace: SimpleNamespace) -> None:
    model = make_model()
    assert rs.BlockPoreVolume(i=1, j=1, k=0)(model, None) == pytest.approx(4000.0)
    workspace.reservoir.pressure = np.full(4, 4000.0)
    assert rs.BlockPoreVolume(i=0, j=1, k=0)(model, None) == pytest.approx(3000.0 * 1.01)


class TestRegionInPlaceFromDeck:
    """Region fluids in place and their deck vectors."""

    def test_region_in_place_matches_hand_calculation(self, with_workspace: None) -> None:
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

    def test_a_model_without_vaporized_oil_or_gas_in_water_reads_those_as_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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
        with_workspace: None,
    ) -> None:
        model = region_model([1, 2, 1, 2])
        total = sum(reservoir_summary.RegionOilInPlace(region=r)(model, None) for r in (1, 2))
        assert total == pytest.approx(
            reservoir_summary.RegionOilInPlace(region=1)(region_model(None), None)
        )
        metric_model = region_model(None, UnitSystem.METRIC)
        metric_water = reservoir_summary.RegionWaterInPlace(region=1)(metric_model, None)
        field_water = reservoir_summary.RegionWaterInPlace(region=1)(region_model(None), None)
        assert metric_water == pytest.approx(field_water)

    def test_region_without_cells_and_keys(self, with_workspace: None) -> None:
        with pytest.raises(Exception, match="has no cells"):
            reservoir_summary.RegionOilInPlace(region=7)(region_model([1, 1, 2, 2]), None)
        assert reservoir_summary.RegionGasInPlace(region=3).key == "RGIP:3"

    def test_deck_loads_region_vectors_for_listed_and_all_regions(self, tmp_path: Path) -> None:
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

    def test_deck_loads_the_water_phase_and_gas_phase_water_vectors(self, tmp_path: Path) -> None:
        path = tmp_path / "w.DATA"
        path.write_text(
            "RUNSPEC\nFIELD\nSUMMARY\nFWIPL\nFWIPG\nRWIPL\n 2 /\nRWIPG\n/\nTSTEP\n 10 /\n"
        )
        items = load_summary_schedule(DeckFile(path))
        names = {
            type(quantity).__name__ + ":" + str(getattr(quantity, "region", ""))
            for item in items
            for quantity in getattr(item.action, "quantities", ())
        }
        assert {
            "FieldWaterInPlaceInWater:",
            "FieldWaterInPlaceInGas:",
            "RegionWaterInPlaceInWater:2",
            "RegionWaterInPlaceInGas:1",
        } <= names


class TestRegionInPlaceAtPressure:
    """Region in place uses the pore volume at the current pressure."""

    def test_region_in_place_uses_the_pore_volume_at_the_current_pressure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = region_workspace()
        workspace.reservoir.pressure = np.full(4, 4000.0)
        monkeypatch.setattr(reservoir_summary, "get_workspace", lambda *, context: workspace)
        reference = reservoir_summary.RegionWaterInPlace(region=1)(region_model(None), None)
        compressed = 0.3 * 1000 + 0.3 * 2000 + 0.3 * 3000 + 0.3 * 4000
        assert reference == pytest.approx(compressed * 1.01)


class TestInPlaceMnemonics:
    """Every fluid-in-place mnemonic, for the field and for a region, reads its own fluid."""

    REGIONS: typing.ClassVar[list[int]] = [1, 1, 2, 2]

    @staticmethod
    def cells(quantity: str) -> FloatArray[OneDimension]:
        oil, vaporized, free_gas, gas_in_oil, gas_in_water, water = cell_volumes()
        return {
            "OIP": oil + vaporized,
            "OIPL": oil,
            "OIPG": vaporized,
            "GIP": free_gas + gas_in_oil + gas_in_water,
            "GIPL": gas_in_oil + gas_in_water,
            "GIPG": free_gas,
            "WIP": water,
        }[quantity]

    @pytest.mark.parametrize("quantity", ["OIP", "OIPL", "OIPG", "GIP", "GIPL", "GIPG", "WIP"])
    def test_the_field_vector_totals_every_cell(
        self, workspace: SimpleNamespace, quantity: str
    ) -> None:
        vector = getattr(rs, f"F{quantity}")()
        assert vector(make_model(), None) == pytest.approx(self.cells(quantity).sum())
        assert vector.key == f"F{quantity}"

    @pytest.mark.parametrize("quantity", ["OIP", "OIPL", "OIPG", "GIP", "GIPL", "GIPG", "WIP"])
    @pytest.mark.parametrize(("region", "cells"), [(1, slice(0, 2)), (2, slice(2, 4))])
    def test_the_region_vector_totals_only_its_cells(
        self, workspace: SimpleNamespace, quantity: str, region: int, cells: slice
    ) -> None:
        vector = getattr(rs, f"R{quantity}")(region=region)
        model = make_model(regions=self.REGIONS)
        assert vector(model, None) == pytest.approx(self.cells(quantity)[cells].sum())
        assert vector.key == f"R{quantity}:{region}"

    def test_the_oil_split_adds_up(self, workspace: SimpleNamespace) -> None:
        model = make_model()
        assert rs.FOIP()(model, None) == pytest.approx(
            rs.FOIPL()(model, None) + rs.FOIPG()(model, None)
        )

    def test_the_gas_split_adds_up(self, workspace: SimpleNamespace) -> None:
        model = make_model()
        assert rs.FGIP()(model, None) == pytest.approx(
            rs.FGIPL()(model, None) + rs.FGIPG()(model, None)
        )

    def test_volumes_do_not_need_conversion_outside_field_units(
        self, workspace: SimpleNamespace
    ) -> None:
        """Only FIELD states its ratios per stock-tank barrel, so gas in oil is bigger there."""
        field = rs.FGIPL()(make_model(unit_system=UnitSystem.FIELD), None)
        metric = rs.FGIPL()(make_model(unit_system=UnitSystem.METRIC), None)
        assert field / metric == pytest.approx(c.CUBIC_FEET_TO_STB)


class TestPressureAndPoreVolumeMnemonics:
    """Average pressure and pore volume, for the field and for a region."""

    @pytest.fixture
    def pressures(self, workspace: SimpleNamespace) -> FloatArray[OneDimension]:
        workspace.reservoir.pressure = np.array([1000.0, 2000.0, 3000.0, 4000.0])
        return workspace.reservoir.pressure

    @pytest.mark.parametrize("region", [1, 2])
    def test_region_pore_volume_and_average_pressure(
        self, pressures: FloatArray[OneDimension], region: int
    ) -> None:
        model = make_model(regions=[1, 1, 2, 2])
        cells = slice(0, 2) if region == 1 else slice(2, 4)
        volumes = model.reservoir.compute_pore_volumes(pressures)[cells]
        hydrocarbon = (
            ((np.array([0.5, 0.6, 0.4, 0.0]) + np.array([0.2, 0.1, 0.3, 0.7]))[cells]) * volumes
        )
        assert rs.RPORV(region=region)(model, None) == pytest.approx(volumes.sum())
        assert rs.RPRP(region=region)(model, None) == pytest.approx(
            (pressures[cells] * volumes).sum() / volumes.sum()
        )
        assert rs.RPRH(region=region)(model, None) == pytest.approx(
            (pressures[cells] * hydrocarbon).sum() / hydrocarbon.sum()
        )

    def test_the_region_hydrocarbon_pressure_is_by_pore_volume_without_hydrocarbon(
        self, workspace: SimpleNamespace
    ) -> None:
        workspace.reservoir.oil_saturation = np.zeros(4)
        workspace.reservoir.gas_saturation = np.zeros(4)
        model = make_model()

        assert rs.RPRH()(model, None) == pytest.approx(rs.RPRP()(model, None))

    @pytest.mark.parametrize(
        ("mnemonic", "key"),
        [
            ("FPR", "FPR"),
            ("FPRH", "FPRH"),
            ("FPRP", "FPRP"),
            ("FPORV", "FPORV"),
            ("RPR", "RPR:2"),
            ("RPRH", "RPRH:2"),
            ("RPRP", "RPRP:2"),
            ("RPORV", "RPORV:2"),
        ],
    )
    def test_keys(self, mnemonic: str, key: str) -> None:
        vector = getattr(rs, mnemonic)(region=2) if mnemonic[0] == "R" else getattr(rs, mnemonic)()
        assert vector.key == key


class TestBlockMnemonics:
    """Every block vector reads its own property of the cell it names."""

    @pytest.fixture
    def block_workspace(self, workspace: SimpleNamespace) -> SimpleNamespace:
        workspace.reservoir.pressure = np.array([3000.0, 3100.0, 3200.0, 3300.0])
        workspace.physics.pvt.vaporized_oil_gas_ratio = np.array([1e-4, np.nan, 3e-4, 5e-5])
        workspace.physics.satfunc = types.SimpleNamespace(
            oil_relative_permeability=np.array([0.9, 0.8, 0.7, 0.6]),
            water_relative_permeability=np.array([0.1, 0.2, 0.3, 0.4]),
            gas_relative_permeability=np.array([0.01, 0.02, 0.03, 0.04]),
        )
        return workspace

    # (i, j, k) -> flat index with nx = 2: (0,0)=0, (1,0)=1, (0,1)=2, (1,1)=3
    CELLS: typing.ClassVar[list[tuple[tuple[int, int, int], int]]] = [
        ((0, 0, 0), 0),
        ((1, 0, 0), 1),
        ((0, 1, 0), 2),
        ((1, 1, 0), 3),
    ]

    @pytest.mark.parametrize(
        ("mnemonics", "expected"),
        [
            (("BPR", "BPRESSUR"), [3000.0, 3100.0, 3200.0, 3300.0]),
            (("BGSAT", "BSGAS"), [0.2, 0.1, 0.3, 0.7]),
            (("BOSAT", "BSOIL"), [0.5, 0.6, 0.4, 0.0]),
            (("BWSAT", "BSWAT"), [0.3, 0.3, 0.3, 0.3]),
            (("BRS",), [500.0, 400.0, 300.0, 200.0]),
            (("BRV",), [1e-4, 0.0, 3e-4, 5e-5]),
            (("BOKR",), [0.9, 0.8, 0.7, 0.6]),
            (("BWKR",), [0.1, 0.2, 0.3, 0.4]),
            (("BGKR",), [0.01, 0.02, 0.03, 0.04]),
            (("BPORV",), [1000.0 * 1.0, 2000.0 * 1.001, 3000.0 * 1.002, 4000.0 * 1.003]),
        ],
        ids=[
            "pressure",
            "gas-sat",
            "oil-sat",
            "water-sat",
            "rs",
            "rv",
            "kro",
            "krw",
            "krg",
            "pore-volume",
        ],
    )
    def test_reads_that_property_of_each_cell(
        self,
        block_workspace: SimpleNamespace,
        mnemonics: tuple[str, ...],
        expected: list[Number],
    ) -> None:
        model = make_model()
        for mnemonic in mnemonics:
            for (i, j, k), cell in self.CELLS:
                vector = getattr(rs, mnemonic)(i=i, j=j, k=k)
                assert vector(model, None) == pytest.approx(expected[cell]), (mnemonic, i, j)

    def test_the_key_counts_cells_from_one(self) -> None:
        assert rs.BPR(i=0, j=1, k=2).key == "BPR:1,2,3"

    @pytest.mark.parametrize(
        ("i", "j", "k"), [(-1, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 1), (0, -1, 0)]
    )
    def test_a_cell_outside_the_grid_is_an_error(
        self, block_workspace: SimpleNamespace, i: int, j: int, k: int
    ) -> None:
        with pytest.raises(SummaryError, match="outside the 2 x 2 x 1 grid"):
            rs.BPR(i=i, j=j, k=k)(make_model(), None)

    def test_a_grid_without_a_layout_is_an_error(self, block_workspace: SimpleNamespace) -> None:
        model = make_model()
        model.reservoir.grid.dimensions = None
        with pytest.raises(SummaryError, match="no `i`, `j`, `k` layout"):
            rs.BPR(i=0, j=0, k=0)(model, None)


def make_large_case(n_cells: int = 6000) -> tuple[SimpleNamespace, SimpleNamespace, np.ndarray]:
    """A model and workspace of `n_cells` random cells in four regions, region 0 among them."""
    generator = np.random.default_rng(7)
    regions = generator.integers(0, 5, size=n_cells)
    saturations = generator.dirichlet([2.0, 2.0, 1.0], size=n_cells)
    state = types.SimpleNamespace(
        pressure=generator.uniform(1000.0, 5000.0, n_cells),
        oil_saturation=saturations[:, 0],
        water_saturation=saturations[:, 1],
        gas_saturation=saturations[:, 2],
        solution_gor=generator.uniform(100.0, 900.0, n_cells),
        gas_solubility_in_water=generator.uniform(1.0, 30.0, n_cells),
        vaporized_water_gas_ratio=np.full(n_cells, np.nan),
        water_vapor_volume_ratio=np.zeros(n_cells),
    )
    pvt = types.SimpleNamespace(
        oil_formation_volume_factor=generator.uniform(1.1, 1.5, n_cells),
        water_formation_volume_factor=generator.uniform(0.95, 1.05, n_cells),
        gas_formation_volume_factor=generator.uniform(0.003, 0.01, n_cells),
        vaporized_oil_gas_ratio=generator.uniform(0.0, 1e-3, n_cells),
        solution_gas_oil_ratio=state.solution_gor,
        vaporized_water_gas_ratio=np.full(n_cells, np.nan),
    )
    workspace = types.SimpleNamespace(reservoir=state, physics=types.SimpleNamespace(pvt=pvt))
    volumes = generator.uniform(500.0, 5000.0, n_cells)
    reservoir = types.SimpleNamespace(
        compute_pore_volumes=lambda pressure: volumes * (1.0 + 1e-5 * (pressure - 3000.0)),
        regions=types.SimpleNamespace(fluid_in_place_region=regions),
    )
    model = types.SimpleNamespace(reservoir=reservoir, unit_system=UnitSystem.FIELD)
    return model, workspace, regions


REGION_VECTORS = [
    (rs.RegionOilInPlace, rs.InPlaceQuantity.OIL),
    (rs.RegionOilInPlaceInOil, rs.InPlaceQuantity.OIL_IN_OIL_PHASE),
    (rs.RegionOilInPlaceInGas, rs.InPlaceQuantity.OIL_IN_GAS_PHASE),
    (rs.RegionGasInPlace, rs.InPlaceQuantity.GAS),
    (rs.RegionGasInPlaceDissolved, rs.InPlaceQuantity.GAS_IN_LIQUID),
    (rs.RegionGasInPlaceFree, rs.InPlaceQuantity.GAS_FREE),
    (rs.RegionWaterInPlace, rs.InPlaceQuantity.WATER),
    (rs.RegionWaterInPlaceInWater, rs.InPlaceQuantity.WATER_IN_WATER_PHASE),
    (rs.RegionWaterInPlaceInGas, rs.InPlaceQuantity.WATER_IN_GAS_PHASE),
]


class TestRegionVectorsShareTheirWork:
    """Vectors read together share cell volumes and still give the value a mask would."""

    @pytest.fixture(params=["alone", "shared"])
    def context(self, request: pytest.FixtureRequest) -> ScheduleContext | None:
        if request.param == "alone":
            return None
        return ScheduleContext(time=1.0, extra={SHARED_VALUES_KEY: {}})

    @pytest.mark.parametrize(("vector", "quantity"), REGION_VECTORS)
    def test_a_region_value_equals_the_masked_sum_exactly(
        self,
        monkeypatch: pytest.MonkeyPatch,
        context: ScheduleContext | None,
        vector: typing.Any,
        quantity: rs.InPlaceQuantity,
    ) -> None:
        model, workspace, regions = make_large_case()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        pore_volumes = model.reservoir.compute_pore_volumes(workspace.reservoir.pressure)
        cells = rs.compute_cell_in_place(
            quantity=quantity,
            workspace=workspace,
            pore_volumes=pore_volumes,
            unit_system=model.unit_system,
        )
        for region in (1, 2, 3, 4):
            assert vector(region=region)(model, context) == cells[regions == region].sum()

    def test_the_regions_add_up_to_the_field_and_region_zero_is_left_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, workspace, regions = make_large_case()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        total = sum(rs.RegionOilInPlace(region=r)(model, None) for r in (0, 1, 2, 3, 4))
        assert total == pytest.approx(rs.FieldOilInPlace()(model, None))
        assert (regions == 0).any()

    @pytest.mark.parametrize(
        "vector", [rs.RegionPoreVolumeAveragePressure, rs.RegionHydrocarbonAveragePressure]
    )
    def test_a_regions_average_pressure_equals_the_masked_average_exactly(
        self, monkeypatch: pytest.MonkeyPatch, vector: typing.Any
    ) -> None:
        model, workspace, regions = make_large_case()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        state = workspace.reservoir
        pore_volumes = model.reservoir.compute_pore_volumes(state.pressure)
        weights = (
            (state.oil_saturation + state.gas_saturation) * pore_volumes
            if vector is rs.RegionHydrocarbonAveragePressure
            else pore_volumes
        )
        context = ScheduleContext(time=1.0, extra={SHARED_VALUES_KEY: {}})
        for region in (1, 4):
            mask = regions == region
            expected = (state.pressure[mask] * weights[mask]).sum() / weights[mask].sum()
            assert vector(region=region)(model, context) == expected

    def test_a_region_without_cells_is_still_an_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, workspace, _ = make_large_case()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        with pytest.raises(SummaryError, match="region 9 has no cells"):
            rs.RegionOilInPlace(region=9)(model, ScheduleContext(time=1.0))

    def test_the_ordering_is_kept_with_the_report_for_the_whole_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, workspace, _ = make_large_case()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        report = SummaryReport()
        for time in (1.0, 2.0):
            context = ScheduleContext(
                time=time, extra={"summary_report": report, SHARED_VALUES_KEY: {}}
            )
            rs.RegionOilInPlace(region=1)(model, context)
        assert len(report.run_cache) == 1
        assert pickle.loads(pickle.dumps(report)).run_cache == {}


class TestAquiferVectorsKeepTheirMemoryWithTheRun:
    """A vector that two runs share starts afresh in the second."""

    def make(self, monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, SimpleNamespace]:
        workspace = make_workspace()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        model = make_model()
        model.reservoir.regions = types.SimpleNamespace(
            numerical_aquifer=np.array([0, 0, 1, 1]), fluid_in_place_region=None
        )
        return model, workspace

    def run(
        self, *, vector: rs.AquiferVector, model: SimpleNamespace, workspace: SimpleNamespace
    ) -> list[float]:
        """Reads the vector at two times in a new run, the water draining between them."""
        report = SummaryReport()
        values = []
        for time, saturation in ((1.0, 0.3), (2.0, 0.2)):
            workspace.reservoir.water_saturation = np.array([0.3, 0.3, saturation, saturation])
            context = ScheduleContext(time=time, extra={"summary_report": report})
            values.append(float(vector(model, context)))
        return values

    @pytest.mark.parametrize(
        "vector", [rs.AquiferWaterRate(aquifer=1), rs.AquiferWaterInflux(aquifer=1)]
    )
    def test_a_second_run_gives_what_the_first_gave(
        self, monkeypatch: pytest.MonkeyPatch, vector: rs.AquiferVector
    ) -> None:
        model, workspace = self.make(monkeypatch)
        first = self.run(vector=vector, model=model, workspace=workspace)
        second = self.run(vector=vector, model=model, workspace=workspace)
        assert first == second
        assert first[-1] != 0.0

    def test_a_read_outside_a_run_keeps_its_memory_on_the_vector(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model, workspace = self.make(monkeypatch)
        vector = rs.AquiferWaterInflux(aquifer=1)
        context = ScheduleContext(time=1.0)
        vector(model, context)
        workspace.reservoir.water_saturation = np.array([0.3, 0.3, 0.1, 0.1])
        assert vector(model, context) > 0.0


class TestAquiferRateIsTheRateOfTheLastStep:
    """`ANQR` is the influx of the step that ends at the report time over its size."""

    def test_a_report_after_two_steps_gives_the_second_steps_rate_and_not_the_interval_mean(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = make_workspace()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        model = make_model()
        model.reservoir.regions = types.SimpleNamespace(
            numerical_aquifer=np.array([0, 0, 1, 1]), fluid_in_place_region=None
        )
        vector = rs.AquiferWaterRate(aquifer=1)
        report = SummaryReport()
        influx = {}
        for time, saturation in ((1.0, 0.3), (1.5, 0.25), (2.0, 0.1)):
            workspace.reservoir.water_saturation = np.array([0.3, 0.3, saturation, saturation])
            context = ScheduleContext(time=time, extra={"summary_report": report})
            vector.track(model=model, context=context)
            influx[time] = rs.AquiferWaterInflux(
                aquifer=1, initial_water_volume=influx_start(workspace)
            )(model, ScheduleContext(time=time))
        rate = vector(model, ScheduleContext(time=2.0, extra={"summary_report": report}))
        assert rate == pytest.approx((influx[2.0] - influx[1.5]) / 0.5)
        assert rate != pytest.approx(influx[2.0] / 2.0)


def influx_start(workspace: SimpleNamespace) -> float:
    """The stock-tank water of the aquifer's two cells at a saturation of 0.3."""
    return float(
        (PORE_VOLUMES[2:] * 0.3 / workspace.physics.pvt.water_formation_volume_factor[2:]).sum()
    )


class TestAquiferInfluxIsStockTankWater:
    """The influx counts the water's own expansion: the stock-tank water that left the cells."""

    def test_a_full_aquifer_that_only_expands_still_gives_its_water(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workspace = make_workspace()
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        model = make_model()
        model.reservoir.regions = types.SimpleNamespace(
            numerical_aquifer=np.array([0, 0, 1, 1]), fluid_in_place_region=None
        )
        start = (PORE_VOLUMES[2:] / np.array([1.02, 1.02])).sum()
        vector = rs.AquiferWaterInflux(aquifer=1, initial_water_volume=start)
        # The pressure falls, the pore volume shrinks, the water swells, the cells stay full
        workspace.reservoir.water_saturation = np.ones(4)
        workspace.reservoir.pressure = np.full(4, 2000.0)
        workspace.physics.pvt.water_formation_volume_factor = np.full(4, 1.03)
        pore_volumes = PORE_VOLUMES[2:] * (1.0 + 1e-5 * (2000.0 - 3000.0))
        expected = start - (pore_volumes / 1.03).sum()
        assert expected > 0.0
        assert vector(model, ScheduleContext(time=1.0)) == pytest.approx(expected)


class TestBlockPoreVolumeSharesPoreVolumes:
    """Several block vectors read the pore volumes of the grid once."""

    def test_the_pore_volumes_are_computed_once_for_many_blocks(
        self, monkeypatch: pytest.MonkeyPatch, workspace: SimpleNamespace
    ) -> None:
        model = make_model()
        calls = []
        original = model.reservoir.compute_pore_volumes
        model.reservoir.compute_pore_volumes = lambda pressure: (
            calls.append(1) or original(pressure)
        )
        context = ScheduleContext(time=1.0, extra={SHARED_VALUES_KEY: {}})
        values = [
            rs.BlockPoreVolume(i=i, j=j, k=0)(model, context) for j in (0, 1) for i in (0, 1)
        ]
        assert values == PORE_VOLUMES.tolist()
        assert len(calls) == 1


class TestWaterInPlaceOfAGasThatCarriesWater:
    """
    Water in place of a gas-water model: the water in the water phase, plus the water the gas
    carries as vapor. A cell whose gas fills the pore space carries less than it could, and its gas
    takes the volume of the vapor it holds.
    """

    SATURATED_RATIO = 2e-5
    DRY_RATIO = 1e-5
    VOLUME_RATIO = 0.3
    GAS_FVF = 0.005

    @pytest.fixture
    def vapor_workspace(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        state = types.SimpleNamespace(
            pressure=np.full(4, 3000.0),
            oil_saturation=np.zeros(4),
            water_saturation=np.array([0.6, 0.0, 0.5, 0.0]),
            gas_saturation=np.array([0.4, 1.0, 0.5, 1.0]),
            solution_gor=np.zeros(4),
            gas_solubility_in_water=np.zeros(4),
            vaporized_water_gas_ratio=np.array([np.nan, self.DRY_RATIO, np.nan, 0.0]),
            water_vapor_volume_ratio=np.full(4, self.VOLUME_RATIO),
        )
        pvt = types.SimpleNamespace(
            oil_formation_volume_factor=np.ones(4),
            water_formation_volume_factor=np.full(4, 1.02),
            gas_formation_volume_factor=np.full(4, self.GAS_FVF),
            vaporized_oil_gas_ratio=np.zeros(4),
            solution_gas_oil_ratio=np.zeros(4),
            vaporized_water_gas_ratio=np.full(4, self.SATURATED_RATIO),
        )
        workspace = types.SimpleNamespace(reservoir=state, physics=types.SimpleNamespace(pvt=pvt))
        monkeypatch.setattr(rs, "get_workspace", lambda *, context: workspace)
        return workspace

    def expected(self) -> tuple[np.ndarray, np.ndarray]:
        """The water in the water phase and in the gas phase of each cell, by hand."""
        k, saturated = self.VOLUME_RATIO, self.SATURATED_RATIO
        ratio = np.array([saturated, self.DRY_RATIO, saturated, 0.0])
        gas_fvf = self.GAS_FVF * (1.0 + k * ratio) / (1.0 + k * saturated)
        saturation = np.array([0.4, 1.0, 0.5, 1.0])
        free_gas = saturation * PORE_VOLUMES / gas_fvf
        in_water = np.array([0.6, 0.0, 0.5, 0.0]) * PORE_VOLUMES / 1.02
        return in_water, ratio * free_gas / c.CUBIC_FEET_TO_STB

    def test_the_water_phase_and_the_gas_phase_add_up_to_the_water_in_place(
        self, vapor_workspace: SimpleNamespace
    ) -> None:
        in_water, in_gas = self.expected()
        model = make_model()
        assert rs.FWIPL()(model, None) == pytest.approx(in_water.sum())
        assert rs.FWIPG()(model, None) == pytest.approx(in_gas.sum())
        assert rs.FWIP()(model, None) == pytest.approx((in_water + in_gas).sum())

    def test_a_region_reports_the_water_of_its_own_cells(
        self, vapor_workspace: SimpleNamespace
    ) -> None:
        in_water, in_gas = self.expected()
        model = make_model(regions=[1, 1, 2, 2])
        assert rs.RWIPL(region=2)(model, None) == pytest.approx(in_water[2:].sum())
        assert rs.RWIPG(region=1)(model, None) == pytest.approx(in_gas[:2].sum())

    def test_a_dry_cell_holds_less_water_than_one_saturated_with_it(
        self, vapor_workspace: SimpleNamespace
    ) -> None:
        _, in_gas = self.expected()
        saturated = self.SATURATED_RATIO * PORE_VOLUMES[1] / self.GAS_FVF / c.CUBIC_FEET_TO_STB
        assert 0.0 < in_gas[1] < saturated
        assert in_gas[3] == 0.0


class TestAnalyticAquiferVectors:
    """An analytic aquifer's committed state is reported by aquifer number."""

    @staticmethod
    def make_state() -> object:
        import types

        return types.SimpleNamespace(
            origin_time=np.array([0.0]),
            previous_time=np.array([10.0]),
            previous_cumulative_influx=np.array([500.0]),
            previous_aquifer_pressure=np.array([4321.0]),
        )

    def test_the_influx_is_the_committed_cumulative_influx(self) -> None:
        vector = rs.AnalyticAquiferWaterInflux(aquifer=1)
        value = vector.get_value(row=0, state=self.make_state(), time=10.0, memory={})
        assert value == 500.0

    def test_the_rate_is_the_influx_since_the_last_read_over_the_time_since(self) -> None:
        vector = rs.AnalyticAquiferWaterRate(aquifer=1)
        memory: dict[str, float] = {}
        state = self.make_state()
        assert vector.get_value(row=0, state=state, time=10.0, memory=memory) == 50.0
        state.previous_time[0] = 20.0  # type: ignore[attr-defined]
        state.previous_cumulative_influx[0] = 800.0  # type: ignore[attr-defined]
        assert vector.get_value(row=0, state=state, time=20.0, memory=memory) == 30.0

    def test_the_pressure_is_the_committed_aquifer_pressure(self) -> None:
        vector = rs.AnalyticAquiferPressure(aquifer=1)
        assert vector.get_value(row=0, state=self.make_state(), time=10.0, memory={}) == 4321.0
