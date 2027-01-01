"""Tests for `bores.initialization`: equilibrium, saturations and initial phase pressures."""

import re
import typing
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import bores.initialization as initialization
from bores.blackoil.pvt.factories import build_pvt_dataset
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.pvt.tables import PVTTables
from bores.blackoil.satfunc.capillary_pressure.models import (
    BrooksCoreyCapillaryPressureTable,
    Wettability,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.constants import c
from bores.deck.file import DeckFile
from bores.deck.phases import DeckPhases
from bores.errors import CaseLoadError, ValidationError
from bores.initialization import (
    CapillarySaturations,
    EquilibriumArrays,
    get_hydrostatic_gradient_factor,
    initialize_horizontal_subdivision_equilibrium,
    initialize_reservoir_state,
    initialize_water_gas_state,
    integrate_hydrostatic_pressure,
    invert_capillary_pressure_curves,
    invert_curves,
)
from bores.reservoir.equilibrium.regions import Equilibrium
from bores.reservoir.model import Reservoir
from bores.reservoir.state import ReservoirState
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.deck import load_case
from bores.types import (
    BooleanArray,
    FloatArray,
    IntArray,
    Number,
    OneDimension,
    TwoDimensions,
    UnitSystem,
)
from tests.factories import DEAD_OIL_WATER_DECK, SPE1_DECK

WATER_PRESSURE_BY_SATURATION = {
    0.12: 12, 0.18: 9, 0.24: 7, 0.3: 5.5, 0.36: 4.5, 0.42: 3.6, 0.48: 2.8,
    0.54: 2.1, 0.6: 1.5, 0.66: 1.0, 0.72: 0.6, 0.78: 0.3, 0.84: 0.15, 0.91: 0.05, 1.0: 0.0,
}  # fmt: skip


def make_capillary_deck(path: Path) -> Path:
    """SPE1 with real capillary pressure curves and a gas cap above and aquifer below the oil."""
    lines = SPE1_DECK.read_text().split("\n")
    out: list[str] = []
    mode = None
    for line in lines:
        stripped = line.strip()
        if stripped == "SWOF":
            mode = "water"
        elif stripped == "SGOF":
            mode = "gas"
        elif stripped.startswith("EQUIL"):
            mode = "equil"
        elif (
            stripped
            and not stripped.startswith("--")
            and mode in ("water", "gas")
            and re.match(r"^[0-9.]", stripped)
        ):
            ends = stripped.endswith("/")
            tokens = stripped.replace("/", " ").split()
            if len(tokens) >= 4:
                saturation = float(tokens[0])
                tokens[3] = (
                    str(WATER_PRESSURE_BY_SATURATION.get(round(saturation, 2), 0))
                    if mode == "water"
                    else str(round(saturation * 10, 3))
                )
                line = "\t".join(tokens[:4]) + (" /" if ends else "")
            if ends:
                mode = None
        elif mode == "equil" and stripped.startswith("8400"):
            line = "8365 4800 8380 0 8350 0 1 0 0 /"
            mode = None
        out.append(line)
    path.write_text("\n".join(out))
    return path


def load(path: Path) -> tuple[DeckFile, SimulationCase]:
    deck_file = DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)
    case = SimulationCase.from_deck(deck_file, temperature=200.0)
    return deck_file, case


@pytest.fixture(scope="module")
def spe1() -> tuple[DeckFile, SimulationCase]:
    return load(SPE1_DECK)


@pytest.fixture(scope="module")
def spe1_capillary(tmp_path_factory: pytest.TempPathFactory) -> tuple[DeckFile, SimulationCase]:
    return load(make_capillary_deck(tmp_path_factory.mktemp("deck") / "spe1_pc.DATA"))


class TestIndexingUniqueEndpoints:
    """Cells are grouped as `np.unique` groups their rows of endpoints."""

    @pytest.mark.parametrize("constant_columns", [(), (0,), (1, 2)])
    def test_it_groups_like_unique_rows(self, constant_columns: tuple[int, ...]) -> None:
        random = np.random.default_rng(seed=7)
        columns = [random.choice([0.0, 0.15, 0.2, 0.8], size=500) for _ in range(4)]
        for column in constant_columns:
            columns[column] = np.full(500, 0.25)
        expected, expected_ids = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)

        curve_ids, endpoints = initialization.index_unique_endpoints(*columns)

        np.testing.assert_array_equal(curve_ids, expected_ids.reshape(-1))
        np.testing.assert_array_equal(np.stack(endpoints, axis=1), expected)


class LinearCapillaryPressure:
    """`Pcow = 4 (1 - Sw)` and `Pcgo = 2 Sg`, so `Pcgw = 6 (1 - Sw)` with no oil."""

    def evaluate(
        self,
        water_saturation: FloatArray[OneDimension],
        oil_saturation: FloatArray[OneDimension],
        gas_saturation: FloatArray[OneDimension],
        **endpoints: FloatArray[OneDimension],
    ) -> dict[str, FloatArray[OneDimension]]:
        water_saturation = np.asarray(water_saturation, dtype=float)
        gas_saturation = np.asarray(gas_saturation, dtype=float)
        return {"oil_water": 4.0 * (1.0 - water_saturation), "gas_oil": 2.0 * gas_saturation}


SALINITIES = np.array([10000.0, 30000.0, 60000.0])

PRESSURES = np.array([1000.0, 2500.0, 4000.0, 5500.0])

TEMPERATURE = np.full(4, 200.0)

SALINITY = np.full(4, 30000.0)

REGION = np.ones(4, dtype=int)


class SingleRegionPVT:
    def __init__(self, tables: PVTTables | SimpleNamespace) -> None:
        self.region_tables = SimpleNamespace(tables=tables)

    def region(self, pvtnum: np.integer) -> SimpleNamespace:
        return self.region_tables


@pytest.fixture(scope="module")
def tables() -> PVTTables:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = build_pvt_dataset(
            pressures=np.linspace(500.0, 6000.0, 24),
            temperatures=np.array([150.0, 200.0, 250.0]),
            gas_gravity=0.7,
            build_oil_data=False,
            salinities=SALINITIES,
        )
        return PVTTables.from_dataset(dataset=dataset, interpolation_method="linear")


def saturated_rsw(
    tables: PVTTables, pressure: FloatArray[OneDimension]
) -> FloatArray[OneDimension]:
    return tables.gas.solubility_in_water(
        pressure=pressure, temperature=TEMPERATURE, salinity=SALINITY
    )


def run(
    tables: PVTTables, **kwargs: FloatArray[OneDimension] | int
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
    return initialize_water_gas_state(
        pvt=SingleRegionPVT(tables),
        pvt_region_index=REGION,
        pressure=PRESSURES,
        temperature=TEMPERATURE,
        salinity=SALINITY,
        **kwargs,
    )


@pytest.fixture(scope="module")
def spe1_water_gas_state() -> tuple[DeckFile, SimulationCase]:
    deck_file = DeckFile(str(SPE1_DECK), encoding="utf-8", unit_system=UnitSystem.FIELD)
    case = SimulationCase.from_deck(deck_file, temperature=200.0)
    return deck_file, case


def initialize(
    spe1_water_gas_state: tuple[DeckFile, SimulationCase],
    **kwargs: DeckPhases | FloatArray[OneDimension],
) -> ReservoirState | None:
    deck_file, case = spe1_water_gas_state
    return initialize_reservoir_state(
        reservoir=case.model.reservoir,
        pvt=case.model.fluid.pvt,
        deck_file=deck_file,
        satfunc=None,
        temperature=200.0,
        **kwargs,
    )


def make_phases(**overrides: bool) -> DeckPhases:
    from bores.deck.phases import DeckPhases

    flags = dict(
        oil=True,
        water=True,
        gas=True,
        dissolved_gas_in_oil=True,
        vaporized_oil=False,
        dissolved_gas_in_water=True,
        vaporized_water=False,
        co2_storage=False,
        aqueous_slot="water",
    )
    return DeckPhases(**{**flags, **overrides})


SPE1 = SPE1_DECK

CELLS = 300


def deck_with(solution: str) -> DeckFile:
    """SPE1 with its `EQUIL` replaced by `solution`, a block of explicit arrays."""
    text = SPE1.read_text()
    replaced, count = re.subn(r"(?ms)^EQUIL\b.*?(?=^SUMMARY)", solution + "\n", text, count=1)
    assert count == 1
    return DeckFile(replaced)


def explicit(water: Number | None, gas: Number | None, oil: Number | None) -> str:
    arrays = {"PRESSURE": 4000.0, "RS": 1.0, "RV": 0.0, "SWAT": water, "SGAS": gas, "SOIL": oil}
    return "\n".join(
        f"{name}\n {CELLS}*{value} /\n" for name, value in arrays.items() if value is not None
    )


def load_oil_saturation_input(solution: str) -> ReservoirState | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_case(deck_file=deck_with(solution), temperature=200.0).initial_state


@pytest.fixture(scope="module")
def deck_with_pressure(tmp_path_factory: pytest.TempPathFactory) -> DeckFile:
    text = SPE1_DECK.read_text().replace("EQUIL\n", "PRESSURE\n 300*4000 /\nEQUIL\n", 1)
    path = tmp_path_factory.mktemp("units") / "pressure.DATA"
    path.write_text(text)
    return DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)


@pytest.fixture(scope="module")
def case(deck_with_pressure: DeckFile) -> SimulationCase:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(deck_with_pressure, temperature=200.0)


@pytest.fixture(scope="module")
def deck_with_gas_ratios(tmp_path_factory: pytest.TempPathFactory) -> DeckFile:
    text = SPE1_DECK.read_text().replace("EQUIL\n", "RS\n 300*1.1 /\nRSW\n 300*0.0 /\nEQUIL\n", 1)
    path = tmp_path_factory.mktemp("units") / "ratios.DATA"
    path.write_text(text)
    return DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)


@pytest.fixture(scope="module")
def capillary_case(tmp_path_factory: pytest.TempPathFactory) -> SimulationCase:
    path = make_capillary_deck(tmp_path_factory.mktemp("deck") / "pc.DATA")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load(path)[1]


def implied_masses(
    case: SimulationCase,
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]:
    """The masses the workspace's PVT cache implies for the initial saturations."""
    state = case.initial_state
    workspace = case.workspace
    cache = workspace.physics.pvt
    reservoir = case.model.reservoir
    pore_volumes = np.asarray(reservoir.compute_pore_volumes(state.pressure), dtype=np.float64)
    static = case.model.fluid.pvt.region(1).static
    oil_mass = (
        np.asarray(state.oil_saturation)
        * pore_volumes
        / np.asarray(cache.oil_formation_volume_factor)
        * static.stock_tank_oil_density
    )
    water_mass = (
        np.asarray(state.water_saturation)
        * pore_volumes
        / np.asarray(cache.water_formation_volume_factor)
        * static.stock_tank_water_density
    )
    gas_mass = (
        np.asarray(state.gas_saturation)
        * pore_volumes
        / np.asarray(cache.gas_formation_volume_factor)
        * static.stock_tank_gas_density
    )
    return oil_mass, water_mass, gas_mass


class TestEquilibrium:
    """Equilibrium initialisation from `EQUIL`."""

    class TestInvertCapillaryPressureCurves:
        saturation = np.tile(np.linspace(0.12, 1.0, 11), (3, 1))

        def invert(
            self,
            pressure_grid: FloatArray[TwoDimensions],
            target: list[Number],
            *,
            falls: bool,
            prefer_highest: bool,
        ) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
            return invert_capillary_pressure_curves(
                saturation_grid=self.saturation,
                capillary_pressure_grid=pressure_grid,
                target_capillary_pressure=np.asarray(target, dtype=float),
                pressure_falls_with_saturation=falls,
                prefer_highest_pressure_end=prefer_highest,
            )

        def test_flat_curve_is_a_sharp_contact(self) -> None:
            flat = np.zeros((3, 11))
            saturation, pressure = self.invert(
                flat, [5.0, -5.0, 0.0], falls=True, prefer_highest=True
            )
            # Above the contact is connate, below it is water-filled, on it is oil-bearing
            np.testing.assert_allclose(saturation, [0.12, 1.0, 0.12])
            np.testing.assert_allclose(pressure, 0.0)

        def test_interior_target_is_reproduced_for_either_direction(self) -> None:
            rising = np.tile(np.linspace(0.0, 10.0, 11), (3, 1))
            for grid, falls in ((rising, False), (rising[:, ::-1], True)):
                saturation, pressure = self.invert(
                    grid, [2.5, 5.0, 7.5], falls=falls, prefer_highest=False
                )
                reproduced = np.array([
                    np.interp(s, self.saturation[0], g)
                    for s, g in zip(saturation, grid, strict=False)
                ])
                np.testing.assert_allclose(reproduced, [2.5, 5.0, 7.5], atol=1e-9)
                np.testing.assert_allclose(pressure, [2.5, 5.0, 7.5])

        def test_unreachable_target_is_clamped(self) -> None:
            falling = np.tile(np.linspace(10.0, 0.0, 11), (3, 1))
            saturation, pressure = self.invert(
                falling, [50.0, -50.0, 5.0], falls=True, prefer_highest=True
            )
            assert saturation[0] == pytest.approx(0.12)
            assert saturation[1] == pytest.approx(1.0)
            np.testing.assert_allclose(pressure, [10.0, 0.0, 5.0])

    @pytest.mark.integration
    class TestCapillaryEquilibrium:
        def test_zero_capillary_pressure_gives_connate_water_in_the_oil_zone(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            _, case = spe1
            state = case.initial_state
            np.testing.assert_allclose(state.water_saturation, 0.12, atol=1e-6)
            np.testing.assert_allclose(state.gas_saturation, 0.0, atol=1e-6)
            assert np.all(state.solution_gor > 0.0)

        def test_gas_cap_oil_zone_and_aquifer(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            _, case = spe1_capillary
            state = case.initial_state
            depth = case.model.reservoir.depth
            gas_cap, oil_zone, aquifer = (
                depth < 8350,
                (depth > 8350) & (depth < 8380),
                depth > 8380,
            )
            assert state.gas_saturation[gas_cap].min() > 0.1  # was exactly zero before
            np.testing.assert_allclose(state.gas_saturation[oil_zone], 0.0, atol=1e-6)
            np.testing.assert_allclose(state.water_saturation[aquifer], 1.0, atol=1e-6)

        def test_pressure_increases_with_depth(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            _, case = spe1_capillary
            order = np.argsort(case.model.reservoir.depth, kind="stable")
            assert np.all(np.diff(case.initial_state.pressure[order]) >= -1e-3)

    class TestBrooksCoreyDtype:
        @pytest.mark.parametrize("wettability", list(Wettability))
        @pytest.mark.parametrize("dtype", [np.float32, np.float64])
        def test_array_evaluation_keeps_the_input_dtype(
            self, wettability: Wettability, dtype: type[np.floating]
        ) -> None:
            table = BrooksCoreyCapillaryPressureTable(
                unit_system=UnitSystem.FIELD, wettability=wettability
            )
            sw = np.linspace(0.2, 0.9, 7).astype(dtype)

            def full(value: Number) -> FloatArray[OneDimension]:
                return np.full(7, value, dtype=dtype)

            result = table.evaluate(
                sw, 1 - sw, np.zeros(7, dtype=dtype),
                irreducible_water_saturation=full(0.2), residual_oil_saturation_water=full(0.1),
                residual_oil_saturation_gas=full(0.1), residual_gas_saturation=full(0.05),
            )  # fmt: skip
            assert result["oil_water"].dtype == dtype
            assert result["gas_oil"].dtype == dtype

    @pytest.mark.integration
    class TestSubdivisionAveraging:
        def test_cell_straddling_the_goc_keeps_the_dissolved_gas_of_its_oil(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1_capillary
            equilibrium = Equilibrium.from_deck(deck_file)
            region = equilibrium.region(1)
            pvt_tables = case.model.fluid.pvt.region(1).tables
            n = 2
            arrays = initialize_horizontal_subdivision_equilibrium(
                region=region,
                cell_top=np.array([8340.0, 8360.0]),
                cell_bottom=np.array([8360.0, 8370.0]),  # the first cell straddles the GOC at 8350
                n_subdivisions=10,
                connate_water_saturation=np.full(n, 0.12),
                oil_table=pvt_tables.oil,
                gas_table=pvt_tables.gas,
                water_table=pvt_tables.water,
                rsvd_table=equilibrium.rsvd_tables.get(region.rsvd_table),
                rvvd_table=None,
                temperature=np.full(n, 200.0),
                unit_system=UnitSystem.FIELD,
                capillary_pressure=None,
                residual_oil_saturation_water=None,
                residual_oil_saturation_gas=None,
                residual_gas_saturation=None,
                dtype=np.float64,
            )  # fmt: skip
            assert 0.0 < arrays.gas_saturation[0] < 0.88
            assert arrays.solution_gor[0] == pytest.approx(arrays.solution_gor[1])
            assert arrays.oil_bubble_point_pressure[0] == pytest.approx(
                arrays.oil_bubble_point_pressure[1]
            )

    @pytest.mark.integration
    class TestActiveCellsSetTheDepthRange:
        """A cell that takes no part in the simulation must not stretch the integrated columns."""

        def run(
            self,
            spe1_capillary: tuple[DeckFile, SimulationCase],
            *,
            depths: FloatArray[OneDimension],
            active: BooleanArray[OneDimension] | None,
            monkeypatch: pytest.MonkeyPatch,
        ) -> tuple[EquilibriumArrays, Number]:
            deck_file, case = spe1_capillary
            equilibrium = Equilibrium.from_deck(deck_file).convert(UnitSystem.FIELD)
            region = equilibrium.region(1)
            pvt_tables = case.model.fluid.pvt.region(1).tables
            deepest_endpoint = []
            real = initialization.integrate_hydrostatic_pressure

            def spy(
                *args: typing.Any, **kwargs: typing.Any
            ) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
                deepest_endpoint.append(max(kwargs["reference_depth"], kwargs["endpoint_depth"]))
                return real(*args, **kwargs)

            monkeypatch.setattr(initialization, "integrate_hydrostatic_pressure", spy)
            n = len(depths)
            arrays = initialization.initialize_center_point_equilibrium(
                region=region,
                depths=depths,
                connate_water_saturation=np.full(n, 0.12),
                oil_table=pvt_tables.oil,
                gas_table=pvt_tables.gas,
                water_table=pvt_tables.water,
                rsvd_table=equilibrium.rsvd_tables.get(region.rsvd_table),
                rvvd_table=None,
                temperature=np.full(n, 200.0),
                unit_system=UnitSystem.FIELD,
                capillary_pressure=None,
                active=active,
            )  # fmt: skip
            return arrays, max(deepest_endpoint)

        def test_a_corrupt_inactive_depth_is_left_out_of_the_range(
            self, spe1_capillary: tuple[DeckFile, SimulationCase], monkeypatch: pytest.MonkeyPatch
        ) -> None:
            sane = np.array([8340.0, 8360.0, 8370.0, 8390.0])
            corrupt = np.append(sane, 2.0e5)
            reference, reference_deepest = self.run(
                spe1_capillary, depths=sane, active=None, monkeypatch=monkeypatch
            )
            arrays, deepest = self.run(
                spe1_capillary,
                depths=corrupt,
                active=np.array([True, True, True, True, False]),
                monkeypatch=monkeypatch,
            )
            assert deepest == pytest.approx(reference_deepest)
            # The capillary target is `NaN` where equilibrium has no water profile, by design
            for name in set(arrays._fields) - {"oil_water_capillary_target"}:
                values = getattr(arrays, name)
                assert np.all(np.isfinite(values)), name
                np.testing.assert_allclose(
                    values[:4], getattr(reference, name), rtol=1e-6, atol=1e-9
                )

        def test_without_the_mask_the_corrupt_depth_does_stretch_the_range(
            self, spe1_capillary: tuple[DeckFile, SimulationCase], monkeypatch: pytest.MonkeyPatch
        ) -> None:
            corrupt = np.array([8340.0, 8360.0, 8370.0, 8390.0, 2.0e5])
            with pytest.warns(UserWarning, match="hydrostatic column"):
                _, deepest = self.run(
                    spe1_capillary, depths=corrupt, active=None, monkeypatch=monkeypatch
                )
            assert deepest >= 2.0e5

    class TestStateConsistency:
        @pytest.mark.integration
        def test_explicit_solution_gor_gets_its_own_bubble_point(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1
            reservoir, pvt = case.model.reservoir, case.model.fluid.pvt
            with pytest.warns(UserWarning):
                state = initialize_reservoir_state(
                    reservoir=reservoir, pvt=pvt, deck_file=deck_file, satfunc=None, temperature=200.0,
                    solution_gor=np.full(reservoir.n_cells, 600.0, dtype=np.float32),
                )  # fmt: skip
            expected = np.ravel(
                pvt.region(1).tables.oil.bubble_point_pressure(
                    temperature=np.array([200.0]), solution_gor=np.array([600.0])
                )
            )[0]
            np.testing.assert_allclose(state.oil_bubble_point_pressure, expected, rtol=1e-4)

        @pytest.mark.integration
        def test_an_equilibrium_state_is_consistent(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1
            reservoir, pvt = case.model.reservoir, case.model.fluid.pvt
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                initialize_reservoir_state(
                    reservoir=reservoir,
                    pvt=pvt,
                    deck_file=deck_file,
                    satfunc=None,
                    temperature=200.0,
                )

        @pytest.mark.integration
        def test_explicit_pressure_below_the_equilibrium_bubble_point_is_reported(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1
            reservoir, pvt = case.model.reservoir, case.model.fluid.pvt
            with pytest.warns(UserWarning, match="below its bubble point without free gas"):
                initialize_reservoir_state(
                    reservoir=reservoir, pvt=pvt, deck_file=deck_file, satfunc=None, temperature=200.0,
                    pressure=np.full(reservoir.n_cells, 1000.0, dtype=np.float32),
                )  # fmt: skip

        @pytest.mark.integration
        def test_explicit_free_gas_in_undersaturated_oil_is_reported(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1
            reservoir, pvt = case.model.reservoir, case.model.fluid.pvt
            with pytest.warns(UserWarning, match="free gas in oil that is above its bubble point"):
                initialize_reservoir_state(
                    reservoir=reservoir, pvt=pvt, deck_file=deck_file, satfunc=None, temperature=200.0,
                    gas_saturation=np.full(reservoir.n_cells, 0.2, dtype=np.float32),
                )  # fmt: skip

        def test_inactive_cells_are_not_examined(self) -> None:
            count = 4
            active = np.array([True, True, False, False])
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                initialization.warn_on_inconsistent_phase_state(
                    pressure=np.array([3000.0, 3000.0, 1000.0, 1000.0]),
                    oil_bubble_point_pressure=np.array([2000.0, 2000.0, 2500.0, 2500.0]),
                    gas_dew_point_pressure=np.zeros(count),
                    water_saturation=np.full(count, 0.2),
                    gas_saturation=np.zeros(count),
                    oil_saturation=np.full(count, 0.8),
                    active=active,
                    explicit_fields=[],
                )
            with pytest.warns(UserWarning, match="2 cell"):
                initialization.warn_on_inconsistent_phase_state(
                    pressure=np.array([3000.0, 3000.0, 1000.0, 1000.0]),
                    oil_bubble_point_pressure=np.array([2000.0, 2000.0, 2500.0, 2500.0]),
                    gas_dew_point_pressure=np.zeros(count),
                    water_saturation=np.full(count, 0.2),
                    gas_saturation=np.zeros(count),
                    oil_saturation=np.full(count, 0.8),
                    active=None,
                    explicit_fields=[],
                )

        def test_gas_below_its_dew_point_without_free_oil_is_reported(self) -> None:
            with pytest.warns(UserWarning, match="gas below its dew point without free oil"):
                initialization.warn_on_inconsistent_phase_state(
                    pressure=np.array([2000.0]),
                    oil_bubble_point_pressure=np.array([2000.0]),
                    gas_dew_point_pressure=np.array([3000.0]),
                    water_saturation=np.array([0.2]),
                    gas_saturation=np.array([0.8]),
                    oil_saturation=np.array([0.0]),
                    active=None,
                    explicit_fields=["pressure"],
                )

        @pytest.mark.integration
        @pytest.mark.parametrize("bad", [-0.2, 1.3, np.nan])
        def test_invalid_explicit_saturation_is_rejected(
            self, spe1: tuple[DeckFile, SimulationCase], bad: Number
        ) -> None:
            deck_file, case = spe1
            reservoir, pvt = case.model.reservoir, case.model.fluid.pvt
            water = np.full(reservoir.n_cells, 0.12, dtype=np.float32)
            water[0] = bad
            with pytest.raises(ValidationError):
                initialize_reservoir_state(
                    reservoir=reservoir, pvt=pvt, deck_file=deck_file, satfunc=None, temperature=200.0,
                    water_saturation=water,
                )  # fmt: skip

    class TestIntegrateHydrostaticPressure:
        compressibility = 2.0e-6
        gradient_factor = get_hydrostatic_gradient_factor(UnitSystem.FIELD)

        def density(
            self,
            pressure: FloatArray[OneDimension] | Number,
            depth: FloatArray[OneDimension] | Number,
        ) -> FloatArray[OneDimension] | Number:
            # Density proportional to pressure, which has the exact solution `P0 * exp(k * dz)`
            return self.compressibility * np.asarray(pressure, dtype=np.float64)

        @pytest.mark.parametrize("endpoint", [8000.0, 11000.0])
        def test_matches_the_analytic_solution_in_both_directions(self, endpoint: Number) -> None:
            depths, pressures = integrate_hydrostatic_pressure(
                density_fn=self.density,
                reference_depth=9000.0,
                reference_pressure=4800.0,
                endpoint_depth=endpoint,
                gradient_factor=self.gradient_factor,
                step=1.0,
            )
            assert np.all(np.diff(depths) > 0.0)
            exact = 4800.0 * np.exp(
                self.gradient_factor * self.compressibility * (depths - 9000.0)
            )
            np.testing.assert_allclose(pressures, exact, rtol=1e-10)

        def test_visits_the_same_depths_as_the_step_by_step_march(self) -> None:
            reference = initialization._rk4_march(
                density_fn=self.density,
                reference_depth=9000.0,
                reference_pressure=4800.0,
                endpoint_depth=8333.3,
                gradient_factor=self.gradient_factor,
                step=1.0,
            )
            result = integrate_hydrostatic_pressure(
                density_fn=self.density,
                reference_depth=9000.0,
                reference_pressure=4800.0,
                endpoint_depth=8333.3,
                gradient_factor=self.gradient_factor,
                step=1.0,
            )
            np.testing.assert_allclose(result[0], reference[0])
            np.testing.assert_allclose(result[1], reference[1], rtol=1e-9)

        def test_depth_bound_density_gives_exactly_the_same_profile(self) -> None:
            def bind_depths(depth: FloatArray[OneDimension]) -> Callable[..., typing.Any]:
                return lambda pressure: self.density(pressure=pressure, depth=depth)

            plain = integrate_hydrostatic_pressure(
                density_fn=self.density,
                reference_depth=9000.0,
                reference_pressure=4800.0,
                endpoint_depth=8333.3,
                gradient_factor=self.gradient_factor,
                step=1.0,
            )
            bound = integrate_hydrostatic_pressure(
                density_fn=self.density, reference_depth=9000.0, reference_pressure=4800.0, endpoint_depth=8333.3, gradient_factor=self.gradient_factor, step=1.0, 
                bind_depths=bind_depths,
            )  # fmt: skip
            np.testing.assert_array_equal(bound[0], plain[0])
            np.testing.assert_array_equal(bound[1], plain[1])

        def test_warns_when_the_column_is_taller_than_any_reservoir(self) -> None:
            with pytest.warns(UserWarning, match="hydrostatic column"):
                integrate_hydrostatic_pressure(
                    density_fn=self.density, reference_depth=9000.0, reference_pressure=4800.0, endpoint_depth=9000.0 + 2.0 * c.MAX_PLAUSIBLE_COLUMN_SPAN,
                    gradient_factor=self.gradient_factor, step=50.0, 
                )  # fmt: skip

        def test_falls_back_to_the_step_by_step_march_when_the_solve_does_not_settle(self) -> None:
            reference = initialization._rk4_march(
                density_fn=self.density,
                reference_depth=9000.0,
                reference_pressure=4800.0,
                endpoint_depth=8000.0,
                gradient_factor=self.gradient_factor,
                step=1.0,
            )
            result = integrate_hydrostatic_pressure(
                density_fn=self.density,
                reference_depth=9000.0,
                reference_pressure=4800.0,
                endpoint_depth=8000.0,
                gradient_factor=self.gradient_factor,
                step=1.0,
                maximum_iterations=1,
            )
            np.testing.assert_array_equal(result[1], reference[1])

    @pytest.mark.integration
    class TestSaturatedDissolvedRatiosOutsideTheOilZone:
        def test_gas_cap_and_aquifer_cells_carry_the_oil_properties_of_their_depth(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            _, case = spe1_capillary
            state = case.initial_state
            depth = case.model.reservoir.depth
            oil_zone = (depth > 8350) & (depth < 8380)
            for outside in (depth < 8350, depth > 8380):
                assert np.all(state.solution_gor[outside] > 0.0)
                assert np.all(state.oil_bubble_point_pressure[outside] > 0.0)
            free_gas = (state.gas_saturation > 0) & (
                state.water_saturation + state.gas_saturation < 1
            )
            np.testing.assert_allclose(
                state.solution_gor[~free_gas], state.solution_gor[oil_zone][0], rtol=1e-5
            )

        def test_oil_standing_with_free_gas_is_saturated_at_its_own_pressure(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            _, case = spe1_capillary
            state = case.initial_state
            free_gas = (state.gas_saturation > 0) & (
                state.water_saturation + state.gas_saturation < 1
            )
            assert free_gas.any()
            assert np.all(
                state.oil_bubble_point_pressure[free_gas] >= state.pressure[free_gas] * (1 - 1e-6)
            )

        def test_sharp_contact_gas_cap_carries_them_too(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1_capillary
            reservoir, pvt = case.model.reservoir, case.model.fluid.pvt
            state = initialize_reservoir_state(
                reservoir=reservoir, pvt=pvt, deck_file=deck_file, satfunc=None, temperature=200.0
            )
            gas_cap = reservoir.depth < 8350
            assert np.all(state.gas_saturation[gas_cap] > 0.8)
            assert np.all(state.solution_gor[gas_cap] > 0.0)

    @pytest.mark.integration
    class TestTiltedSubdivision:
        def test_a_flat_grid_gives_the_same_answer_as_horizontal_subdivision(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            deck_file, case = spe1_capillary
            reservoir = case.model.reservoir
            equilibrium = Equilibrium.from_deck(deck_file)
            region = equilibrium.region(1)
            tables = case.model.fluid.pvt.region(1).tables
            n = reservoir.n_cells
            shared = dict(
                region=region,
                connate_water_saturation=np.full(n, 0.12),
                oil_table=tables.oil,
                gas_table=tables.gas,
                water_table=tables.water,
                rsvd_table=equilibrium.rsvd_tables.get(region.rsvd_table),
                rvvd_table=None,
                temperature=np.full(n, 200.0),
                unit_system=UnitSystem.FIELD,
                capillary_pressure=None,
                residual_oil_saturation_water=None,
                residual_oil_saturation_gas=None,
                residual_gas_saturation=None,
                n_subdivisions=6,
            )  # fmt: skip
            grid = reservoir.grid
            tilted = initialization.initialize_tilted_subdivision_equilibrium(
                grid=grid, cell_indices=np.arange(n), **shared
            )
            horizontal = initialize_horizontal_subdivision_equilibrium(
                cell_top=grid.cell_min_xyz[:, 2], cell_bottom=grid.cell_max_xyz[:, 2], **shared
            )
            for name in tilted._fields:
                np.testing.assert_allclose(
                    getattr(tilted, name), getattr(horizontal, name), rtol=1e-6, atol=1e-6
                )

    @pytest.mark.integration
    class TestTiltedSubdivisionOnADippingGrid:
        """Checked against a Monte Carlo average over the actual cells, which uses none of the grid's face geometry."""

        def build(
            self, spe1_capillary: tuple[DeckFile, SimulationCase], dip_degrees: Number
        ) -> tuple[FloatArray[OneDimension], EquilibriumArrays, EquilibriumArrays]:
            from bores.grids.factories.corner_point import make_corner_point_grid

            deck_file, case = spe1_capillary
            nx, ny, nz, dx, dy, dz = 8, 2, 4, 100.0, 100.0, 20.0
            slope = np.tan(np.deg2rad(dip_degrees))
            z0 = 8340.0 - slope * 300.0
            coord = np.zeros((ny + 1, nx + 1, 6))
            for j in range(ny + 1):
                for i in range(nx + 1):
                    coord[j, i] = [i * dx, j * dy, 0.0, i * dx, j * dy, 1000.0]
            zcorn = np.zeros((nz * 2, ny * 2, nx * 2))
            for kk in range(nz * 2):
                for ii in range(nx * 2):
                    zcorn[kk, :, ii] = z0 + slope * (((ii + 1) // 2) * dx) + ((kk + 1) // 2) * dz
            grid = make_corner_point_grid(coord=coord, zcorn=zcorn, unit_system=UnitSystem.FIELD)

            cells = np.arange(grid.n_cells)
            i, _, k = grid.ijk_indices(cells)
            rng = np.random.default_rng(0)
            reference = np.empty(grid.n_cells)
            for cell in cells:
                u, w = rng.random((2, 20000))
                z = z0 + slope * (i[cell] + u) * dx + (k[cell] + w) * dz
                reference[cell] = np.where(
                    z < 8350.0, 1.0 - 0.12, 0.0
                ).mean()  # sharp gas cap above 8350

            equilibrium = Equilibrium.from_deck(deck_file)
            region = equilibrium.region(1)
            tables = case.model.fluid.pvt.region(1).tables
            n = grid.n_cells
            shared = dict(
                region=region,
                connate_water_saturation=np.full(n, 0.12),
                oil_table=tables.oil,
                gas_table=tables.gas,
                water_table=tables.water,
                rsvd_table=equilibrium.rsvd_tables.get(region.rsvd_table),
                rvvd_table=None,
                temperature=np.full(n, 200.0),
                unit_system=UnitSystem.FIELD,
                capillary_pressure=None,
                residual_oil_saturation_water=None,
                residual_oil_saturation_gas=None,
                residual_gas_saturation=None,
                n_subdivisions=20,
            )  # fmt: skip
            tilted = initialization.initialize_tilted_subdivision_equilibrium(
                grid=grid, cell_indices=cells, **shared
            )
            horizontal = initialize_horizontal_subdivision_equilibrium(
                cell_top=grid.cell_min_xyz[:, 2], cell_bottom=grid.cell_max_xyz[:, 2], **shared
            )
            return reference, tilted, horizontal

        def test_a_moderate_dip_is_averaged_correctly_and_better_than_the_bounding_box(
            self, spe1_capillary: tuple[DeckFile, SimulationCase]
        ) -> None:
            reference, tilted, horizontal = self.build(spe1_capillary, dip_degrees=5.0)
            tilted_error = np.abs(tilted.gas_saturation - reference)
            horizontal_error = np.abs(horizontal.gas_saturation - reference)
            assert tilted_error.mean() < 0.005
            assert tilted_error.max() < 0.03
            assert tilted_error.mean() < horizontal_error.mean() / 2

    class TestWaterGasSplitWhereThereIsNoOil:
        def saturations(
            self, *, gas_pressures: list[Number], swc: Number = 0.0
        ) -> CapillarySaturations:
            n = 2
            zeros = np.zeros(n)
            return initialization.get_saturations_from_capillary_pressure(
                depths=np.array([0.0, 10.0]),
                oil_pressure=np.full(n, 100.0),
                connate_water_saturation=np.full(n, swc),
                residual_oil_saturation_water=zeros,
                residual_oil_saturation_gas=zeros,
                residual_gas_saturation=zeros,
                capillary_pressure=LinearCapillaryPressure(),  # type: ignore[arg-type]
                water_profile=(np.array([0.0, 10.0]), np.array([97.0, 97.0])),  # Pcow = 3
                gas_profile=(np.array([0.0, 10.0]), np.array(gas_pressures)),
                saturation_samples=1001,
            )

        def test_overlapping_curves_split_by_the_gas_water_capillary_pressure(self) -> None:
            # Cell 0: Pcow = 3 alone gives Sw = 0.25 and Pcgo = 1.8 alone gives Sg = 0.9, which sum
            # above one. Pcgw = 4.8 = 6 (1 - Sw) gives Sw = 0.2 and Sg = 0.8 with no oil.
            # Cell 1: Pcgo = 0 gives no gas, so the independent water saturation stands.
            result = self.saturations(gas_pressures=[101.8, 100.0])
            np.testing.assert_allclose(result.water_saturation, [0.2, 0.25], atol=1e-3)
            np.testing.assert_allclose(result.gas_saturation, [0.8, 0.0], atol=1e-6)
            assert np.all(result.water_saturation + result.gas_saturation <= 1.0 + 1e-9)

        def test_capillary_pressures_reported_are_those_of_the_final_saturations(self) -> None:
            result = self.saturations(gas_pressures=[101.8, 100.0])
            assert result.gas_oil_capillary_pressure[0] == pytest.approx(
                2.0 * result.gas_saturation[0], abs=1e-9
            )
            assert result.oil_water_capillary_pressure[0] == pytest.approx(
                4.0 * (1.0 - result.water_saturation[0]), abs=1e-9
            )

        def test_gas_far_above_the_contact_holds_only_gas_and_connate_water(self) -> None:
            # Pcgw = 9 is above the curve's highest value of 6, so the cell sits at connate water.
            result = self.saturations(gas_pressures=[106.0, 106.0], swc=0.1)
            np.testing.assert_allclose(result.water_saturation, 0.1, atol=1e-9)
            np.testing.assert_allclose(result.gas_saturation, 0.9, atol=1e-9)

    @pytest.mark.integration
    class TestRsvdIsCappedAtSaturation:
        """Oil cannot hold more gas than it dissolves at its own pressure, whatever `RSVD` says."""

        @pytest.fixture(scope="class")
        def capped(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[SimulationCase, list]:
            text = SPE1_DECK.read_text()
            text, count = re.subn(
                r"8400\s+4800\s+8450\s+0\s+8300\s+0\s+1 0 0 /",
                "8400 4030 8450 0 8300 0 1 0 0 /",
                text,
            )
            assert count == 1
            path = tmp_path_factory.mktemp("rsvd") / "capped.DATA"
            path.write_text(text)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, case = load(path)
            return case, caught

        def layer(self, case: SimulationCase, depth: Number) -> tuple[ReservoirState, int]:
            state = case.initial_state
            cell = int(np.argmin(np.abs(np.asarray(case.model.reservoir.depth) - depth)))
            return state, cell

        def test_oil_above_the_depth_it_saturates_at_is_saturated_at_its_own_pressure(
            self, capped: tuple[SimulationCase, list]
        ) -> None:
            case, _ = capped
            state, cell = self.layer(case, 8335.0)
            pressure = float(state.pressure[cell])
            oil = case.model.fluid.pvt.region(1).tables.oil
            assert pressure < 4014.7
            assert float(state.oil_bubble_point_pressure[cell]) == pytest.approx(
                pressure, rel=1e-6
            )
            saturated = oil.solution_gas_to_oil_ratio(
                pressure=np.array([pressure]), temperature=np.array([200.0]),
                bubble_point_pressure=np.array([pressure]),
            )  # fmt: skip
            assert float(state.solution_gor[cell]) == pytest.approx(
                float(np.ravel(saturated)[0]), rel=1e-6
            )
            assert float(state.solution_gor[cell]) < 1270.0

        @pytest.mark.parametrize("depth", [8360.0, 8400.0])
        def test_undersaturated_oil_keeps_the_rs_and_bubble_point_of_the_table(
            self, capped: tuple[SimulationCase, list], depth: Number
        ) -> None:
            case, _ = capped
            state, cell = self.layer(case, depth)
            assert float(state.pressure[cell]) > 4014.7
            assert float(state.solution_gor[cell]) == pytest.approx(1270.0)
            assert float(state.oil_bubble_point_pressure[cell]) == pytest.approx(4014.7, rel=1e-4)

        def test_no_cell_has_a_bubble_point_above_its_pressure(
            self, capped: tuple[SimulationCase, list]
        ) -> None:
            case, caught = capped
            state = case.initial_state
            assert np.all(state.oil_bubble_point_pressure <= state.pressure * (1.0 + 1e-6))
            assert not [w for w in caught if "bubble point" in str(w.message)]

    class TestFreeOilInUndersaturatedGas:
        def check(self, *, dew_point: Number) -> None:
            initialization.warn_on_inconsistent_phase_state(
                pressure=np.array([3000.0]),
                oil_bubble_point_pressure=np.array([3000.0]),
                gas_dew_point_pressure=np.array([dew_point]),
                water_saturation=np.array([0.2]),
                gas_saturation=np.array([0.4]),
                oil_saturation=np.array([0.4]),
                active=None,
                explicit_fields=[],
            )

        def test_free_oil_in_gas_above_its_dew_point_is_reported(self) -> None:
            with pytest.warns(UserWarning, match="free oil in gas that is above its dew point"):
                self.check(dew_point=2000.0)

        def test_free_oil_in_gas_at_its_dew_point_is_not_reported(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.check(dew_point=3000.0)

        def test_dry_gas_has_no_dew_point_to_be_above(self) -> None:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.check(dew_point=0.0)

    class TestInvertCapillaryPressureCurvesChecksItsShapes:
        saturation = np.linspace(0.0, 1.0, 11)[None, :]
        pressure = 100.0 * (1.0 - np.linspace(0.0, 1.0, 11))[None, :]

        def invert(
            self,
            *,
            targets: list[Number],
            curve_index: IntArray[OneDimension] | None = None,
            pressure: FloatArray[TwoDimensions] | None = None,
        ) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]] | None:
            return invert_capillary_pressure_curves(
                saturation_grid=self.saturation,
                capillary_pressure_grid=self.pressure if pressure is None else pressure,
                target_capillary_pressure=np.asarray(targets),
                pressure_falls_with_saturation=True,
                prefer_highest_pressure_end=False,
                curve_index=curve_index,
            )

        def test_several_targets_need_a_curve_index_when_there_is_one_curve(self) -> None:
            with pytest.raises(ValidationError, match="curve_index"):
                self.invert(targets=[10.0, 20.0, 30.0], curve_index=np.array([0, 0, 1]))

        def test_without_a_curve_index_every_target_needs_its_own_curve(self) -> None:
            with pytest.raises(ValidationError, match="curve_index"):
                self.invert(targets=[10.0, 20.0, 30.0])

        def test_a_curve_index_must_match_the_targets(self) -> None:
            with pytest.raises(ValidationError, match="curve_index"):
                self.invert(targets=[10.0, 20.0], curve_index=np.array([0]))

        def test_the_grids_must_have_the_same_shape(self) -> None:
            with pytest.raises(ValidationError, match="same shape"):
                self.invert(targets=[10.0], pressure=self.pressure[:, :5])

        def test_targets_sharing_one_curve_are_inverted_on_it(self) -> None:
            saturation, _ = self.invert(
                targets=[10.0, 20.0, 30.0], curve_index=np.zeros(3, dtype=int)
            )
            np.testing.assert_allclose(saturation, [0.9, 0.8, 0.7])

    @pytest.mark.integration
    class TestDatumOutsideTheOilZone:
        """The datum pressure is that of the phase at the datum: gas in the gas cap, water in the aquifer."""

        DEPTHS = np.arange(8300.0, 8481.0, 5.0)

        def pressures(
            self, spe1: tuple[DeckFile, SimulationCase], **changes: Number
        ) -> FloatArray[OneDimension]:
            import attrs

            deck_file, case = spe1
            equilibrium = Equilibrium.from_deck(deck_file).convert(UnitSystem.FIELD)
            region = attrs.evolve(equilibrium.region(1), **changes)
            tables = case.model.fluid.pvt.region(1).tables
            n = len(self.DEPTHS)
            arrays = initialization.initialize_center_point_equilibrium(
                region=region,
                depths=self.DEPTHS,
                connate_water_saturation=np.full(n, 0.12),
                oil_table=tables.oil,
                gas_table=tables.gas,
                water_table=tables.water,
                rsvd_table=equilibrium.rsvd_tables.get(region.rsvd_table),
                rvvd_table=None,
                temperature=np.full(n, 200.0),
                unit_system=UnitSystem.FIELD,
                capillary_pressure=None,
            )
            return arrays.pressure

        def at(self, values: FloatArray[OneDimension], depth: Number) -> Number:
            return float(values[int(np.argmin(np.abs(self.DEPTHS - depth)))])

        @pytest.mark.parametrize("pcgo_at_goc", [0.0, 10.0])
        def test_a_datum_in_the_gas_cap_reproduces_the_pressures_of_an_oil_zone_datum(
            self, spe1: tuple[DeckFile, SimulationCase], pcgo_at_goc: Number
        ) -> None:
            contacts = dict(goc_depth=8350.0, woc_depth=8450.0, pcgo_at_goc=pcgo_at_goc)
            reference = self.pressures(spe1, datum_depth=8400.0, datum_pressure=4800.0, **contacts)
            # With a sharp contact the gas cap reports its oil-extended pressure, which is the gas
            # pressure less the gas-oil capillary pressure
            gas_pressure = self.at(reference, 8330.0) + pcgo_at_goc
            moved = self.pressures(
                spe1, datum_depth=8330.0, datum_pressure=gas_pressure, **contacts
            )
            np.testing.assert_allclose(moved, reference, atol=1e-6)

        @pytest.mark.parametrize("pcow_at_woc", [0.0, 5.0])
        def test_a_datum_in_the_aquifer_reproduces_the_pressures_of_an_oil_zone_datum(
            self, spe1: tuple[DeckFile, SimulationCase], pcow_at_woc: Number
        ) -> None:
            contacts = dict(goc_depth=8300.0, woc_depth=8380.0, pcow_at_woc=pcow_at_woc)
            reference = self.pressures(spe1, datum_depth=8360.0, datum_pressure=4790.0, **contacts)
            # The aquifer reports its oil-extended pressure, which is the water pressure plus the
            # oil-water capillary pressure
            water_pressure = self.at(reference, 8440.0) - pcow_at_woc
            moved = self.pressures(
                spe1, datum_depth=8440.0, datum_pressure=water_pressure, **contacts
            )
            np.testing.assert_allclose(moved, reference, atol=1e-6)

        def test_a_datum_in_the_oil_zone_still_gives_its_own_pressure(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            reference = self.pressures(
                spe1, datum_depth=8400.0, datum_pressure=4800.0, goc_depth=8350.0, woc_depth=8450.0
            )
            assert self.at(reference, 8400.0) == pytest.approx(4800.0)

    @pytest.mark.integration
    class TestEquilibrationRegionSpanningSeveralFluidRegions:
        """A region of cells in several PVT and saturation regions is equilibrated against its own datum."""

        def arrays(
            self,
            case: SimulationCase,
            monkeypatch: pytest.MonkeyPatch,
            *,
            pvt: PVT,
            equilibrium: Equilibrium,
            pvt_region_index: IntArray[OneDimension],
            saturation_region_index: IntArray[OneDimension] | None = None,
            satfunc: SatFunc | None = None,
        ) -> EquilibriumArrays:
            import attrs

            reservoir = case.model.reservoir
            regions = attrs.evolve(
                reservoir.regions,
                pvt_region=pvt_region_index,
                saturation_region=(
                    saturation_region_index
                    if saturation_region_index is not None
                    else reservoir.regions.saturation_region
                ),
            )
            monkeypatch.setattr(reservoir, "regions", regions)
            return initialization.initialize_equilibrium_arrays(
                reservoir=reservoir,
                pvt=pvt,
                equilibrium=equilibrium,
                temperature=case.initial_state.temperature,
                satfunc=satfunc,
            )

        def test_cells_in_two_pvt_regions_with_the_same_tables_match_the_single_region_result(
            self, spe1: tuple[DeckFile, SimulationCase], monkeypatch: pytest.MonkeyPatch
        ) -> None:
            from bores.blackoil.pvt.regions import PVT

            deck_file, case = spe1
            pvt = case.model.fluid.pvt
            equilibrium = Equilibrium.from_deck(deck_file).convert(UnitSystem.FIELD)
            n_cells = case.model.reservoir.n_cells
            one = np.ones(n_cells, dtype=np.int32)
            alternating = (1 + (np.arange(n_cells) % 2)).astype(np.int32)
            two_regions = PVT(
                regions={1: pvt.region(1), 2: pvt.region(1)}, unit_system=UnitSystem.FIELD
            )
            reference = self.arrays(
                case, monkeypatch, pvt=pvt, equilibrium=equilibrium, pvt_region_index=one
            )
            split = self.arrays(
                case,
                monkeypatch,
                pvt=two_regions,
                equilibrium=equilibrium,
                pvt_region_index=alternating,
            )
            for name in reference._fields:
                np.testing.assert_allclose(
                    getattr(split, name), getattr(reference, name), rtol=1e-6, err_msg=name
                )

        def test_cells_in_two_saturation_regions_with_the_same_curves_match_the_single_region_result(
            self, spe1_capillary: tuple[DeckFile, SimulationCase], monkeypatch: pytest.MonkeyPatch
        ) -> None:
            from bores.blackoil.satfunc.regions import SatFunc

            deck_file, case = spe1_capillary
            pvt = case.model.fluid.pvt
            satfunc = case.model.fluid.satfunc
            equilibrium = Equilibrium.from_deck(deck_file).convert(UnitSystem.FIELD)
            n_cells = case.model.reservoir.n_cells
            one = np.ones(n_cells, dtype=np.int32)
            alternating = (1 + (np.arange(n_cells) % 2)).astype(np.int32)
            two_regions = SatFunc(
                tables={1: satfunc.region(1), 2: satfunc.region(1)}, unit_system=UnitSystem.FIELD
            )
            reference = self.arrays(
                case,
                monkeypatch,
                pvt=pvt,
                equilibrium=equilibrium,
                pvt_region_index=one,
                saturation_region_index=one,
                satfunc=satfunc,
            )
            split = self.arrays(
                case,
                monkeypatch,
                pvt=pvt,
                equilibrium=equilibrium,
                pvt_region_index=one,
                saturation_region_index=alternating,
                satfunc=two_regions,
            )
            for name in reference._fields:
                np.testing.assert_allclose(
                    getattr(split, name), getattr(reference, name), rtol=1e-6, err_msg=name
                )

    @pytest.mark.integration
    class TestPbvdSetsTheDissolvedGas:
        """A `PBVD` table gives the oil the gas it dissolves at the bubble point of that depth."""

        @pytest.fixture(scope="class")
        def case(self, tmp_path_factory: pytest.TempPathFactory) -> SimulationCase:
            text = SPE1_DECK.read_text()
            text, count = re.subn(
                r"^RSVD\s*\n(?:--.*\n)*8300 1.270\n8450 1.270 /",
                "PBVD\n8300 4014.7\n8450 4014.7 /",
                text,
                flags=re.M,
            )
            assert count == 1
            path = tmp_path_factory.mktemp("pbvd") / "pbvd.DATA"
            path.write_text(text)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return load(path)[1]

        def test_oil_holds_the_gas_it_dissolves_at_the_tabulated_bubble_point(
            self, case: SimulationCase
        ) -> None:
            state = case.initial_state
            oil = case.model.fluid.pvt.region(1).tables.oil
            expected = oil.solution_gas_to_oil_ratio(
                pressure=np.array([4014.7]),
                temperature=np.array([200.0]),
                bubble_point_pressure=np.array([4014.7]),
            )
            oil_zone = np.asarray(state.pressure) > 4014.7
            assert oil_zone.any()
            np.testing.assert_allclose(
                np.asarray(state.solution_gor)[oil_zone], float(np.ravel(expected)[0]), rtol=1e-6
            )
            np.testing.assert_allclose(
                np.asarray(state.oil_bubble_point_pressure)[oil_zone], 4014.7, rtol=1e-4
            )

    class TestWetGasHoldsTheOilItVaporizesAtTheContact:
        """Without `RVVD` or `PDVD` the gas keeps the `Rv` it has at the gas-oil contact."""

        @pytest.fixture(scope="class")
        def arrays(self) -> tuple[EquilibriumArrays, typing.Any, Number]:
            from bores.reservoir.equilibrium.regions import EquilibriumRegion
            from tests.blackoil.pvt.test_regions import DENSITY, PVTG, PVTO, PVTW, make_deck

            deck = make_deck(PVTO + PVTG + PVTW + DENSITY)
            tables = PVT.from_deck(deck, temperature=200.0).region(1).tables
            region = EquilibriumRegion(
                datum_depth=8400.0,
                datum_pressure=2000.0,
                woc_depth=8600.0,
                goc_depth=8300.0,
                unit_system=UnitSystem.FIELD,
            )
            depths = np.array([8100.0, 8200.0, 8290.0, 8400.0, 8590.0])
            result = initialization.initialize_center_point_equilibrium(
                region=region,
                depths=depths,
                connate_water_saturation=np.full(5, 0.2),
                oil_table=tables.oil,
                gas_table=tables.gas,
                water_table=tables.water,
                rsvd_table=None,
                rvvd_table=None,
                temperature=np.full(5, 200.0),
                unit_system=UnitSystem.FIELD,
            )
            return result, tables.gas, 200.0

        def test_gas_below_the_contact_keeps_the_saturated_rv_of_the_contact(
            self, arrays: tuple[EquilibriumArrays, typing.Any, Number]
        ) -> None:
            result, gas, temperature = arrays
            # The contact is at 8300, 10 ft below the cell at 8290, so its pressure follows the
            # gradient of the gas above it
            gradient = float(result.pressure[2] - result.pressure[1]) / 90.0
            pressure_at_contact = float(result.pressure[2]) + 10.0 * gradient
            expected = gas.vaporized_oil_gas_ratio(
                pressure=np.array([pressure_at_contact]), temperature=np.array([temperature])
            )
            np.testing.assert_allclose(
                result.vaporized_oil_gas_ratio[3:], float(np.ravel(expected)[0]), rtol=2e-3
            )
            # Saturated gas at the higher pressure down there would hold more
            deeper = gas.vaporized_oil_gas_ratio(
                pressure=np.asarray(result.pressure[3:]), temperature=np.full(2, temperature)
            )
            assert float(np.asarray(deeper)[-1]) > 1.02 * float(result.vaporized_oil_gas_ratio[-1])

        def test_gas_above_the_contact_is_never_richer_than_saturated_gas_at_its_pressure(
            self, arrays: tuple[EquilibriumArrays, typing.Any, Number]
        ) -> None:
            result, gas, temperature = arrays
            saturated = gas.vaporized_oil_gas_ratio(
                pressure=result.pressure[:3], temperature=np.full(3, temperature)
            )
            assert np.all(result.vaporized_oil_gas_ratio[:3] <= np.asarray(saturated) * (1 + 1e-9))

    @pytest.mark.integration
    class TestOneSidedContact:
        """A region with only a gas-oil or only a water-oil contact."""

        SWC = 0.1

        def equilibrate(
            self,
            spe1: tuple[DeckFile, SimulationCase],
            *,
            woc_depth: Number | None,
            goc_depth: Number | None,
            depths: list[Number],
            with_capillary_pressure: bool = True,
            subdivisions: int = 0,
        ) -> EquilibriumArrays:
            from bores.reservoir.equilibrium.regions import EquilibriumRegion

            _, case = spe1
            tables = case.model.fluid.pvt.region(1).tables
            n = len(depths)
            zeros = np.zeros(n)
            region = EquilibriumRegion(
                datum_depth=8400.0,
                datum_pressure=4800.0,
                woc_depth=woc_depth,
                goc_depth=goc_depth,
                accuracy_flag=subdivisions,
                unit_system=UnitSystem.FIELD,
            )
            arguments = dict(
                region=region,
                connate_water_saturation=np.full(n, self.SWC),
                oil_table=tables.oil,
                gas_table=tables.gas,
                water_table=tables.water,
                rsvd_table=None,
                rvvd_table=None,
                temperature=np.full(n, 200.0),
                unit_system=UnitSystem.FIELD,
                capillary_pressure=LinearCapillaryPressure() if with_capillary_pressure else None,
                residual_oil_saturation_water=zeros,
                residual_oil_saturation_gas=zeros,
                residual_gas_saturation=zeros,
            )
            if subdivisions:
                top = np.asarray(depths, dtype=float) - 5.0
                return initialization.initialize_horizontal_subdivision_equilibrium(
                    cell_top=top,
                    cell_bottom=top + 10.0,
                    n_subdivisions=subdivisions,
                    **arguments,
                )
            return initialization.initialize_center_point_equilibrium(
                depths=np.asarray(depths, dtype=float), **arguments
            )

        @pytest.mark.parametrize("subdivisions", [0, 5])
        def test_a_water_contact_just_below_the_grid_still_gives_its_transition_zone(
            self, spe1: tuple[DeckFile, SimulationCase], subdivisions: int
        ) -> None:
            depths = [8380.0, 8390.0, 8400.0, 8410.0]
            result = self.equilibrate(
                spe1, woc_depth=8415.0, goc_depth=None, depths=depths, subdivisions=subdivisions
            )
            water = np.asarray(result.water_saturation)
            assert np.all(np.diff(water) >= -1e-9)
            assert water[-1] > self.SWC
            assert water[-1] < 1.0

        @pytest.mark.parametrize("subdivisions", [0, 5])
        @pytest.mark.parametrize("with_capillary_pressure", [True, False])
        def test_a_gas_contact_alone_leaves_the_oil_zone_at_connate_water(
            self,
            spe1: tuple[DeckFile, SimulationCase],
            subdivisions: int,
            with_capillary_pressure: bool,
        ) -> None:
            depths = [8200.0, 8300.0, 8360.0, 8400.0]
            result = self.equilibrate(
                spe1,
                woc_depth=None,
                goc_depth=8350.0,
                depths=depths,
                with_capillary_pressure=with_capillary_pressure,
                subdivisions=subdivisions,
            )
            np.testing.assert_allclose(result.water_saturation[2:], self.SWC, atol=1e-6)
            np.testing.assert_allclose(result.gas_saturation[2:], 0.0, atol=1e-6)
            assert np.all(np.isfinite(result.water_saturation))

        def test_deep_gas_cap_cells_hold_only_gas_and_connate_water(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            result = self.equilibrate(
                spe1, woc_depth=None, goc_depth=8350.0, depths=[7000.0, 8400.0]
            )
            assert float(result.gas_saturation[0]) == pytest.approx(1.0 - self.SWC, abs=1e-6)
            assert float(result.water_saturation[0]) == pytest.approx(self.SWC, abs=1e-6)

        @pytest.mark.parametrize("goc_depth,woc_depth", [(8350.0, None), (None, 8415.0)])
        @pytest.mark.parametrize("subdivisions", [0, 5])
        def test_no_cell_has_more_than_all_of_its_pore_space_filled(
            self,
            spe1: tuple[DeckFile, SimulationCase],
            goc_depth: Number | None,
            woc_depth: Number | None,
            subdivisions: int,
        ) -> None:
            result = self.equilibrate(
                spe1,
                woc_depth=woc_depth,
                goc_depth=goc_depth,
                depths=[8300.0, 8340.0, 8360.0, 8400.0, 8410.0],
                subdivisions=subdivisions,
            )
            total = np.asarray(result.water_saturation) + np.asarray(result.gas_saturation)
            assert np.all(total <= 1.0 + 1e-9)

        def test_a_cell_straddling_the_gas_contact_averages_its_samples_by_phase(
            self, spe1: tuple[DeckFile, SimulationCase]
        ) -> None:
            result = self.equilibrate(
                spe1,
                woc_depth=None,
                goc_depth=8350.0,
                depths=[8350.0, 8400.0],
                with_capillary_pressure=False,
                subdivisions=10,
            )
            # Half the straddling cell's samples are gas cap, so it holds about half a cap of gas
            assert 0.3 < float(result.gas_saturation[0]) < 0.6
            assert float(result.solution_gor[0]) == pytest.approx(
                float(result.solution_gor[1]), rel=1e-6
            )
            assert float(result.pressure[0]) < float(result.pressure[1])

    class TestOilSaturatedAtTheContactWithoutRsvd:
        """Without `RSVD` the oil is saturated at the gas-oil contact, and keeps that `Rs` below it."""

        ORIGINAL_EQUIL = r"8400\s+4800\s+8450\s+0\s+8300\s+0\s+1 0 0 /"

        def case_with(
            self, tmp_path_factory: pytest.TempPathFactory, equil: str
        ) -> SimulationCase:
            text, count = re.subn(self.ORIGINAL_EQUIL, equil, SPE1_DECK.read_text())
            assert count == 1
            text = re.sub(r"^RSVD\s*\n.*?/\s*\n", "", text, flags=re.M | re.S)
            assert "RSVD" not in text.replace("-- Item 7: RSVD-table", "")
            path = tmp_path_factory.mktemp("rs") / "nonrsvd.DATA"
            path.write_text(text)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return load(path)[1]

        def layers(self, case: SimulationCase) -> tuple[ReservoirState, dict[Number, int]]:
            state = case.initial_state
            depth = np.asarray(case.model.reservoir.depth)
            cells = {z: int(np.argmin(np.abs(depth - z))) for z in (8335.0, 8360.0, 8400.0)}
            return state, cells

        def test_rs_is_constant_below_the_contact_and_undersaturated(
            self, tmp_path_factory: pytest.TempPathFactory
        ) -> None:
            case = self.case_with(tmp_path_factory, "8400 4800 8450 0 8350 0 0 0 0 /")
            state, cells = self.layers(case)
            shallow, deep = cells[8360.0], cells[8400.0]
            assert float(state.solution_gor[shallow]) == pytest.approx(
                float(state.solution_gor[deep])
            )
            assert float(state.oil_bubble_point_pressure[shallow]) == pytest.approx(
                float(state.oil_bubble_point_pressure[deep])
            )
            assert float(state.oil_bubble_point_pressure[deep]) < float(state.pressure[deep])

        def test_the_bubble_point_below_the_contact_is_the_pressure_at_the_contact(
            self, tmp_path_factory: pytest.TempPathFactory
        ) -> None:
            case = self.case_with(tmp_path_factory, "8400 4800 8450 0 8350 0 0 0 0 /")
            state, cells = self.layers(case)
            shallow, deep = cells[8360.0], cells[8400.0]
            gradient = (float(state.pressure[deep]) - float(state.pressure[shallow])) / 40.0
            pressure_at_contact = float(state.pressure[shallow]) - gradient * 10.0
            assert float(state.oil_bubble_point_pressure[deep]) == pytest.approx(
                pressure_at_contact, abs=0.05
            )

        def test_gas_cap_cells_are_saturated_at_their_own_pressure(
            self, tmp_path_factory: pytest.TempPathFactory
        ) -> None:
            case = self.case_with(tmp_path_factory, "8400 4800 8450 0 8350 0 0 0 0 /")
            state, cells = self.layers(case)
            cap, below = cells[8335.0], cells[8360.0]
            assert float(state.oil_bubble_point_pressure[cap]) == pytest.approx(
                float(state.pressure[cap]), rel=1e-6
            )
            assert float(state.solution_gor[cap]) < float(state.solution_gor[below])

        def test_a_contact_above_the_grid_still_sets_the_rs_of_the_whole_column(
            self, tmp_path_factory: pytest.TempPathFactory
        ) -> None:
            case = self.case_with(tmp_path_factory, "8400 4800 8450 0 8250 0 0 0 0 /")
            state, cells = self.layers(case)
            values = {float(state.solution_gor[cell]) for cell in cells.values()}
            assert max(values) - min(values) < 1e-3 * max(values)
            top, deep = cells[8335.0], cells[8400.0]
            gradient = (float(state.pressure[deep]) - float(state.pressure[top])) / 65.0
            pressure_at_contact = float(state.pressure[top]) - gradient * 85.0
            assert float(state.oil_bubble_point_pressure[top]) == pytest.approx(
                pressure_at_contact, abs=0.2
            )


class TestContactTies:
    @pytest.mark.parametrize("rounding", [-1e-10, 0.0, 1e-10])
    @pytest.mark.parametrize(
        ("falls", "prefer_highest", "expected"),
        [(True, False, 0.8), (False, True, 0.8)],
        ids=["water_at_water_contact", "gas_at_gas_contact"],
    )
    def test_a_cell_at_a_sharp_contact_takes_the_same_side_whatever_the_rounding(
        self, rounding: float, falls: bool, prefer_highest: bool, expected: float
    ) -> None:
        saturation = np.zeros(1)
        capillary_pressure = np.zeros(1)
        invert_curves(
            saturation_grid=np.array([[0.0, 0.8]]),
            capillary_pressure_grid=np.zeros((1, 2)),
            curve_index=np.zeros(1, dtype=np.int64),
            target_capillary_pressure=np.array([rounding]),
            pressure_falls_when_flat=falls,
            prefer_highest_pressure_end=prefer_highest,
            saturation_out=saturation,
            capillary_pressure_out=capillary_pressure,
        )
        assert saturation[0] == expected


class TestWaterGasState:
    """Initial state of gas-water and oil-water models."""

    def test_default_is_saturated_water(self, tables: PVTTables) -> None:
        rsw, bubble_point = run(tables)
        assert np.allclose(rsw, saturated_rsw(tables, PRESSURES), rtol=1e-6)
        assert np.allclose(bubble_point, PRESSURES, rtol=1e-4)

    def test_explicit_undersaturated_rsw_gives_the_pressure_that_holds_it(
        self, tables: PVTTables
    ) -> None:
        explicit = np.asarray(saturated_rsw(tables, 0.6 * PRESSURES))
        rsw, bubble_point = run(tables, gas_solubility_in_water=explicit)
        assert np.allclose(rsw, explicit, rtol=1e-6)
        assert np.allclose(bubble_point, 0.6 * PRESSURES, rtol=1e-3)

    def test_explicit_rsw_above_saturation_is_capped_at_the_pressure(
        self, tables: PVTTables
    ) -> None:
        explicit = 1.5 * np.asarray(saturated_rsw(tables, PRESSURES))
        _, bubble_point = run(tables, gas_solubility_in_water=explicit)
        assert np.allclose(bubble_point, PRESSURES)

    def test_region_without_rsw_data(self, tables: PVTTables) -> None:
        no_gas = SimpleNamespace(gas=None, water=None)
        pvt = SingleRegionPVT(no_gas)
        kwargs = dict(
            pvt=pvt, pvt_region_index=REGION, pressure=PRESSURES, temperature=TEMPERATURE
        )
        rsw, bubble_point = initialize_water_gas_state(**kwargs)
        assert not rsw.any() and not bubble_point.any()
        explicit = np.full(4, 3.0)
        rsw, bubble_point = initialize_water_gas_state(gas_solubility_in_water=explicit, **kwargs)
        assert np.allclose(rsw, 3.0) and np.allclose(bubble_point, PRESSURES)

    @pytest.mark.integration
    def test_deck_without_rsw_data_keeps_zero_dissolved_gas_in_water(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase]
    ) -> None:
        state = initialize(spe1_water_gas_state)
        assert not state.gas_solubility_in_water.any()
        assert not state.water_bubble_point_pressure.any()
        assert not state.dissolved_gas_mass_in_water.any()

    @pytest.mark.integration
    def test_explicit_rsw_reaches_the_state(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase]
    ) -> None:
        n_cells = spe1_water_gas_state[1].model.reservoir.n_cells
        state = initialize(spe1_water_gas_state, gas_solubility_in_water=np.full(n_cells, 4.0))
        assert np.allclose(state.gas_solubility_in_water, 4.0)
        assert np.allclose(state.water_bubble_point_pressure, state.pressure)
        assert (state.dissolved_gas_mass_in_water > 0).all()

    @pytest.mark.integration
    def test_rsw_keyword_in_the_deck_reaches_the_state(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase], tmp_path: Path
    ) -> None:
        n_cells = spe1_water_gas_state[1].model.reservoir.n_cells
        lines = SPE1_DECK.read_text().split("\n")
        at = next(i for i, line in enumerate(lines) if line.strip() == "SOLUTION")
        lines[at + 1 : at + 1] = ["RSW", f"{n_cells}*5.0 /", ""]
        path = tmp_path / "spe1_rsw.DATA"
        path.write_text("\n".join(lines))
        deck_file = DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)
        case = SimulationCase.from_deck(deck_file, temperature=200.0)
        state = initialize_reservoir_state(
            reservoir=case.model.reservoir,
            pvt=case.model.fluid.pvt,
            deck_file=deck_file,
            satfunc=None,
            temperature=200.0,
        )
        # A FIELD deck gives `RSW` in Mscf/stb, and the state holds scf/stb
        assert np.allclose(state.gas_solubility_in_water, 5000.0)

    @pytest.mark.integration
    @pytest.mark.parametrize("bad", [-1.0, np.nan])
    def test_invalid_explicit_rsw_is_rejected(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase], bad: Number
    ) -> None:
        values = np.full(spe1_water_gas_state[1].model.reservoir.n_cells, 4.0)
        values[0] = bad
        with pytest.raises(ValidationError):
            initialize(spe1_water_gas_state, gas_solubility_in_water=values)

    @pytest.mark.integration
    def test_wrong_shape_is_rejected(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase]
    ) -> None:
        with pytest.raises(ValidationError):
            initialize(spe1_water_gas_state, gas_solubility_in_water=np.zeros(3))

    def test_more_bisection_iterations_tighten_the_bubble_point(self, tables: PVTTables) -> None:
        explicit = np.asarray(saturated_rsw(tables, 0.6 * PRESSURES))
        _, coarse = run(tables, gas_solubility_in_water=explicit, iterations=3)
        _, fine = run(tables, gas_solubility_in_water=explicit)
        assert np.abs(coarse - 0.6 * PRESSURES).max() > np.abs(fine - 0.6 * PRESSURES).max()

    def test_explicit_rsw_above_saturation_is_reported_but_kept(self, tables: PVTTables) -> None:
        explicit = 1.5 * np.asarray(saturated_rsw(tables, PRESSURES))
        with pytest.warns(
            UserWarning, match="more dissolved gas in water than the water can hold"
        ):
            rsw, _ = run(tables, gas_solubility_in_water=explicit)
        assert np.allclose(rsw, explicit)

    def test_explicit_rsw_within_saturation_does_not_warn(self, tables: PVTTables) -> None:
        explicit = np.asarray(saturated_rsw(tables, 0.6 * PRESSURES))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run(tables, gas_solubility_in_water=explicit)
            run(tables, gas_solubility_in_water=np.asarray(saturated_rsw(tables, PRESSURES)))

    @pytest.mark.integration
    class TestInitialDissolvedGasInWater:
        @pytest.fixture
        def calls(self, monkeypatch: pytest.MonkeyPatch) -> list:
            import bores.initialization as initialization

            recorded = []
            original = initialization.initialize_water_gas_state

            def spy(
                **kwargs: typing.Any,
            ) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
                recorded.append(kwargs)
                return original(**kwargs)

            monkeypatch.setattr(initialization, "initialize_water_gas_state", spy)
            return recorded

        def test_water_starts_saturated_when_gas_can_dissolve_in_it(
            self, spe1_water_gas_state: tuple[DeckFile, SimulationCase], calls: list
        ) -> None:
            initialize(spe1_water_gas_state, phases=make_phases())
            assert len(calls) == 1

        def test_a_co2_storage_model_starts_with_gas_free_water(
            self, spe1_water_gas_state: tuple[DeckFile, SimulationCase], calls: list
        ) -> None:
            state = initialize(spe1_water_gas_state, phases=make_phases(co2_storage=True))
            assert not calls
            assert not state.gas_solubility_in_water.any()
            assert not state.water_bubble_point_pressure.any()

        def test_a_model_that_does_not_dissolve_gas_in_water_starts_gas_free(
            self, spe1_water_gas_state: tuple[DeckFile, SimulationCase], calls: list
        ) -> None:
            state = initialize(
                spe1_water_gas_state, phases=make_phases(dissolved_gas_in_water=False)
            )
            assert not calls
            assert not state.gas_solubility_in_water.any()

        def test_an_explicit_rsw_is_still_used_for_a_co2_storage_model(
            self, spe1_water_gas_state: tuple[DeckFile, SimulationCase], calls: list
        ) -> None:
            n_cells = spe1_water_gas_state[1].model.reservoir.n_cells
            state = initialize(
                spe1_water_gas_state,
                phases=make_phases(co2_storage=True),
                gas_solubility_in_water=np.full(n_cells, 4.0),
            )
            assert len(calls) == 1
            assert np.allclose(state.gas_solubility_in_water, 4.0)

        def test_dissolved_gas_the_model_does_not_allow_is_reported(
            self, spe1_water_gas_state: tuple[DeckFile, SimulationCase]
        ) -> None:
            n_cells = spe1_water_gas_state[1].model.reservoir.n_cells
            with pytest.warns(UserWarning, match="gas_solubility_in_water.*does not allow"):
                initialize(
                    spe1_water_gas_state,
                    phases=make_phases(dissolved_gas_in_water=False),
                    gas_solubility_in_water=np.full(n_cells, 4.0),
                )


class TestOilSaturationInput:
    """An explicit oil saturation (`SOIL`) with `SWAT` and `SGAS`: any two fix the third."""

    def test_water_and_oil_give_the_gas_saturation(self) -> None:
        state = load_oil_saturation_input(explicit(water=0.25, gas=None, oil=0.75))
        np.testing.assert_allclose(state.gas_saturation, 0.0, atol=1e-12)
        np.testing.assert_allclose(state.oil_saturation, 0.75)

    def test_gas_and_oil_give_the_water_saturation(self) -> None:
        state = load_oil_saturation_input(explicit(water=None, gas=0.05, oil=0.7))
        np.testing.assert_allclose(state.water_saturation, 0.25)
        np.testing.assert_allclose(state.oil_saturation, 0.7)

    def test_all_three_that_agree_load(self) -> None:
        state = load_oil_saturation_input(explicit(water=0.25, gas=0.05, oil=0.7))
        np.testing.assert_allclose(state.oil_saturation, 0.7)

    def test_all_three_that_disagree_are_rejected_naming_the_discrepancy(self) -> None:
        with pytest.raises(CaseLoadError) as raised:
            load_oil_saturation_input(explicit(water=0.25, gas=0.05, oil=0.5))
        assert "must add up to 1.0" in str(raised.value.__cause__)

    def test_an_oil_saturation_that_leaves_a_negative_phase_is_rejected(self) -> None:
        with pytest.raises(CaseLoadError) as raised:
            load_oil_saturation_input(explicit(water=0.6, gas=None, oil=0.6))
        assert "would be negative" in str(raised.value.__cause__)

    def test_without_soil_oil_is_still_what_water_and_gas_leave(self) -> None:
        state = load_oil_saturation_input(explicit(water=0.25, gas=0.05, oil=None))
        np.testing.assert_allclose(state.oil_saturation, 0.7)

    def test_soil_alone_is_ignored_with_a_warning_when_equilibration_is_available(self) -> None:
        text = SPE1.read_text().replace("\nEQUIL", f"\nSOIL\n {CELLS}*0.5 /\n\nEQUIL", 1)
        with pytest.warns(UserWarning, match="oil saturation was given without"):
            state = load_case(deck_file=DeckFile(text), temperature=200.0).initial_state
        assert not np.allclose(state.oil_saturation, 0.5)


@pytest.mark.integration
class TestDeckUnitSystem:
    """Explicit arrays read from a deck are in the deck's units, so they must match the reservoir's."""

    def test_a_deck_pressure_array_is_rejected_for_a_reservoir_in_other_units(
        self, case: SimulationCase, deck_with_pressure: DeckFile
    ) -> None:
        model = case.model
        metric = UnitSystem.METRIC
        with pytest.raises(ValidationError, match=r"PRESSURE.*wrong units"):
            initialize_reservoir_state(
                reservoir=model.reservoir.convert(metric),
                pvt=model.fluid.pvt.convert(metric),
                temperature=case.initial_state.convert(metric).temperature,
                deck_file=deck_with_pressure,
            )

    def test_a_deck_pressure_array_is_used_when_the_units_match(
        self, case: SimulationCase, deck_with_pressure: DeckFile
    ) -> None:
        model = case.model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = initialize_reservoir_state(
                reservoir=model.reservoir,
                pvt=model.fluid.pvt,
                temperature=case.initial_state.temperature,
                deck_file=deck_with_pressure,
            )
        assert float(state.pressure.min()) == pytest.approx(4000.0)

    def test_a_field_deck_rs_in_mscf_per_stb_is_read_as_scf_per_stb(
        self, case: SimulationCase, deck_with_gas_ratios: DeckFile
    ) -> None:
        model = case.model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = initialize_reservoir_state(
                reservoir=model.reservoir,
                pvt=model.fluid.pvt,
                temperature=case.initial_state.temperature,
                deck_file=deck_with_gas_ratios,
            )
        assert float(state.solution_gor.min()) == pytest.approx(1100.0)
        assert float(state.solution_gor.max()) == pytest.approx(1100.0)

    def test_rs_passed_directly_is_taken_to_be_in_scf_per_stb(
        self, case: SimulationCase, deck_with_gas_ratios: DeckFile
    ) -> None:
        model = case.model
        explicit = case.initial_state.solution_gor * 0.0 + 900.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = initialize_reservoir_state(
                reservoir=model.reservoir,
                pvt=model.fluid.pvt,
                temperature=case.initial_state.temperature,
                deck_file=deck_with_gas_ratios,
                solution_gor=explicit,
            )
        assert float(state.solution_gor.min()) == pytest.approx(900.0)


@pytest.mark.integration
class TestPhasePressureConsistency:
    """The initial masses and the PVT cache evaluate each phase at its own pressure."""

    def test_the_curves_give_the_phases_different_pressures(
        self, capillary_case: SimulationCase
    ) -> None:
        satfunc = capillary_case.workspace.physics.satfunc
        assert np.abs(satfunc.oil_water_capillary_pressure).max() > 1.0
        assert np.abs(satfunc.gas_oil_capillary_pressure).max() > 1.0

    def test_initial_masses_match_the_masses_the_pvt_cache_implies(
        self, capillary_case: SimulationCase
    ) -> None:
        state = capillary_case.initial_state
        oil_mass, water_mass, gas_mass = implied_masses(capillary_case)
        np.testing.assert_allclose(state.oil_mass, oil_mass, rtol=1e-5)
        np.testing.assert_allclose(state.water_mass, water_mass, rtol=1e-5)
        np.testing.assert_allclose(state.free_gas_mass, gas_mass, rtol=1e-5)

    def test_the_gas_and_water_masses_differ_from_reading_every_phase_at_the_reference_pressure(
        self,
        capillary_case: SimulationCase,
    ) -> None:
        model = capillary_case.model
        state = capillary_case.initial_state
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            at_reference = initialize_reservoir_state(
                reservoir=model.reservoir,
                pvt=model.fluid.pvt,
                temperature=state.temperature,
                pressure=state.pressure,
                water_saturation=state.water_saturation,
                gas_saturation=state.gas_saturation,
                solution_gor=state.solution_gor,
                vaporized_oil_gas_ratio=state.vaporized_oil_gas_ratio,
                capillary_effects_enabled=False,
            )
        gas_cells = np.asarray(state.gas_saturation) > 0.0
        water_cells = np.asarray(state.water_saturation) > 0.0
        assert gas_cells.any() and water_cells.any()
        assert not np.allclose(
            state.free_gas_mass[gas_cells], at_reference.free_gas_mass[gas_cells]
        )
        assert not np.allclose(state.water_mass[water_cells], at_reference.water_mass[water_cells])
        # The oil is read at the reference pressure either way
        np.testing.assert_allclose(state.oil_mass, at_reference.oil_mass, rtol=1e-6)


@pytest.mark.integration
class TestDeadOilWithoutGas:
    """A deck of dead oil and water, which has no bubble point and no gas table."""

    @pytest.fixture(scope="class")
    def dead_oil_case(self, tmp_path_factory: pytest.TempPathFactory) -> SimulationCase:
        path = tmp_path_factory.mktemp("dead_oil") / "dead_oil.DATA"
        path.write_text(DEAD_OIL_WATER_DECK)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deck = DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)
            return SimulationCase.from_deck(deck, temperature=200.0)

    def test_the_oil_is_undersaturated_everywhere(self, dead_oil_case: SimulationCase) -> None:
        state = dead_oil_case.initial_state
        assert (state.solution_gor == 0.0).all()
        assert (state.oil_bubble_point_pressure == 0.0).all()
        assert (state.gas_saturation == 0.0).all()

    def test_the_saturations_fill_the_pore_space(self, dead_oil_case: SimulationCase) -> None:
        state = dead_oil_case.initial_state
        total = state.oil_saturation + state.water_saturation + state.gas_saturation
        assert total == pytest.approx(1.0)

    def test_the_oil_zone_holds_oil_and_the_aquifer_water(
        self, dead_oil_case: SimulationCase
    ) -> None:
        state = dead_oil_case.initial_state
        assert state.oil_saturation.max() > 0.5
        assert state.water_saturation.max() == pytest.approx(1.0)

    def test_the_missing_gas_does_not_make_the_mobilities_nan(
        self, dead_oil_case: SimulationCase
    ) -> None:
        mobility = dead_oil_case.build_workspace(diagnostics=True).physics.mobility
        assert np.isfinite(mobility.total_mobility).all()
        assert (mobility.gas_mobility == 0.0).all()
        assert (mobility.total_mobility > 0.0).all()


class TestExplicitStateWithoutUnusedRatios:
    """A model that does not let a component move between phases needs no ratio for it."""

    def state(
        self,
        spe1_water_gas_state: tuple[DeckFile, SimulationCase],
        phases: DeckPhases,
    ) -> ReservoirState | None:
        _, case = spe1_water_gas_state
        count = case.model.reservoir.rock.porosity.size
        return initialize_reservoir_state(
            reservoir=case.model.reservoir,
            pvt=case.model.fluid.pvt,
            deck_file=None,
            satfunc=None,
            temperature=200.0,
            phases=phases,
            pressure=np.full(count, 3000.0),
            water_saturation=np.full(count, 0.2),
            gas_saturation=np.zeros(count),
            solution_gor=np.full(count, 500.0),
        )

    def test_no_vaporized_oil_ratio_is_needed_when_oil_cannot_vaporize(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase]
    ) -> None:
        state = self.state(spe1_water_gas_state, make_phases(vaporized_oil=False))
        assert state is not None
        np.testing.assert_array_equal(state.vaporized_oil_gas_ratio, 0.0)

    def test_a_vaporized_oil_ratio_is_still_needed_when_oil_can_vaporize(
        self, spe1_water_gas_state: tuple[DeckFile, SimulationCase]
    ) -> None:
        with pytest.raises(ValidationError, match="vaporized_oil_gas_ratio"):
            self.state(spe1_water_gas_state, make_phases(vaporized_oil=True))


class TestSharpGasWaterContact:
    """Without a capillary pressure curve, the gas above the contact is in equilibrium itself."""

    def equilibrate(self, tables: PVTTables, *, capillary_pressure: object = None) -> tuple:
        from bores.initialization import initialize_gas_water_center_point_equilibrium
        from bores.reservoir.equilibrium.regions import EquilibriumRegion

        depths = np.array([7900.0, 7950.0, 8000.0, 8050.0, 8100.0, 8200.0])
        arrays = initialize_gas_water_center_point_equilibrium(
            region=EquilibriumRegion(
                datum_depth=8000.0,
                datum_pressure=3500.0,
                woc_depth=8000.0,
                unit_system=UnitSystem.FIELD,
            ),
            depths=depths,
            connate_water_saturation=np.full(depths.size, 0.2),
            gas_table=tables.gas,
            water_table=tables.water,
            temperature=np.full(depths.size, 200.0),
            unit_system=UnitSystem.FIELD,
            capillary_pressure=capillary_pressure,
        )
        return depths, arrays

    def test_gas_above_the_contact_follows_the_gas_gradient(self, tables: PVTTables) -> None:
        depths, arrays = self.equilibrate(tables)
        above = depths < 8000.0
        gradient = np.diff(arrays.pressure[above]) / np.diff(depths[above])
        water_gradient = np.diff(arrays.pressure[~above]) / np.diff(depths[~above])
        # Gas is far lighter than water, so its pressure gradient is far smaller.
        assert np.all(gradient > 0.0)
        assert gradient.max() < 0.5 * water_gradient.min()

    def test_a_capillary_pressure_of_nothing_is_a_sharp_contact(self, tables: PVTTables) -> None:
        from bores.blackoil.satfunc.capillary_pressure.tables import (
            TwoPhaseCapillaryPressureTable,
        )

        none_at_all = TwoPhaseCapillaryPressureTable(
            wetting_phase="water",
            non_wetting_phase="gas",
            reference_saturation=np.array([0.2, 1.0]),
            capillary_pressure=np.zeros(2),
            reference_phase="wetting",
        )

        _, sharp = self.equilibrate(tables)
        _, arrays = self.equilibrate(tables, capillary_pressure=none_at_all)

        np.testing.assert_allclose(arrays.pressure, sharp.pressure, rtol=1e-12)

    def test_pressure_is_continuous_across_the_contact(self, tables: PVTTables) -> None:
        _, arrays = self.equilibrate(tables)
        assert arrays.pressure[2] == pytest.approx(3500.0, rel=1e-3)
        assert arrays.pressure[1] < arrays.pressure[2] < arrays.pressure[3]


class TestCapillaryInversionOfScaledCurves:
    """Cells scaled to their own end-points are initialised on their own capillary pressure curve."""

    def invert(self, targets: np.ndarray, scaling: object) -> typing.Any:
        from bores.blackoil.satfunc.capillary_pressure.tables import (
            ThreePhaseCapillaryPressureTable,
        )
        from bores.initialization import get_saturations_from_capillary_pressure
        from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
            make_gas_oil,
            make_oil_water,
        )

        table = ThreePhaseCapillaryPressureTable(
            oil_water_table=make_oil_water("water"), gas_oil_table=make_gas_oil("gas")
        )
        depths = np.array([10.0, 20.0, 30.0])
        water_profile = (np.array([0.0, 100.0]), np.array([1000.0, 1043.0]))
        water_pressure = np.interp(depths, *water_profile)
        zeros = np.zeros(3)
        return get_saturations_from_capillary_pressure(
            depths=depths,
            oil_pressure=water_pressure + targets,
            connate_water_saturation=np.full(3, 0.2),
            residual_oil_saturation_water=zeros,
            residual_oil_saturation_gas=zeros,
            residual_gas_saturation=zeros,
            capillary_pressure=table,
            water_profile=water_profile,
            gas_profile=None,
            scaling=scaling,  # type: ignore[arg-type]
        )

    def test_a_curve_scaled_to_twice_the_pressure_gives_the_same_saturations_at_twice_the_target(
        self,
    ) -> None:
        from tests.blackoil.satfunc.capillary_pressure.test_scaled import make_endpoints

        targets = np.array([2.0, 5.0, 8.0])
        plain = self.invert(targets, None)
        scaled = self.invert(
            2.0 * targets, make_endpoints(maximum_oil_water_capillary_pressure=22.0)
        )
        np.testing.assert_allclose(scaled.water_saturation, plain.water_saturation, atol=5e-4)
        np.testing.assert_allclose(
            scaled.oil_water_capillary_pressure,
            2.0 * plain.oil_water_capillary_pressure,
            rtol=1e-3,
        )


class TestScaledGasWaterCapillaryInversion:
    """A gas-water cell is initialised on the capillary pressure curve it is scaled to."""

    DEPTHS = np.array([7940.0, 7960.0, 7975.0, 7990.0, 7997.0])

    def equilibrate(self, tables: PVTTables, *, maximum_pressure: float | None) -> typing.Any:
        from bores.initialization import initialize_gas_water_center_point_equilibrium
        from bores.reservoir.equilibrium.regions import EquilibriumRegion
        from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
            make_endpoints,
            make_gas_water,
        )

        scaling = (
            None
            if maximum_pressure is None
            else make_endpoints(
                capillary_connate_water=0.2,
                maximum_water=1.0,
                maximum_oil_water_capillary_pressure=maximum_pressure,
            )
        )
        return initialize_gas_water_center_point_equilibrium(
            region=EquilibriumRegion(
                datum_depth=8000.0,
                datum_pressure=3500.0,
                woc_depth=8000.0,
                unit_system=UnitSystem.FIELD,
            ),
            depths=self.DEPTHS,
            connate_water_saturation=np.full(self.DEPTHS.size, 0.2),
            gas_table=tables.gas,
            water_table=tables.water,
            temperature=np.full(self.DEPTHS.size, 200.0),
            unit_system=UnitSystem.FIELD,
            capillary_pressure=make_gas_water("water"),
            depth_step=1.0,
            saturation_samples=64,
            scaling=scaling,
        )

    def test_the_tables_own_pressure_scale_changes_nothing(self, tables: PVTTables) -> None:
        plain = self.equilibrate(tables, maximum_pressure=None)
        own = self.equilibrate(tables, maximum_pressure=4.0)
        np.testing.assert_allclose(own.water_saturation, plain.water_saturation, atol=1e-6)

    def test_a_larger_maximum_pressure_holds_more_water_at_the_same_height(
        self, tables: PVTTables
    ) -> None:
        plain = self.equilibrate(tables, maximum_pressure=None)
        scaled = self.equilibrate(tables, maximum_pressure=8.0)
        assert np.all(scaled.water_saturation >= plain.water_saturation - 1e-9)
        assert np.any(scaled.water_saturation > plain.water_saturation + 1e-3)


class TestSwatinitHonoured:
    """`SWATINIT` is held by scaling each cell's oil-water capillary pressure curve."""

    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory: pytest.TempPathFactory) -> dict[str, typing.Any]:
        import attrs

        from bores.initialization import initialize_state_and_rock
        from bores.reservoir.equilibrium.regions import Equilibrium

        path = make_capillary_deck(tmp_path_factory.mktemp("deck") / "swatinit.DATA")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deck_file, case = load(path)
        reservoir = case.model.reservoir
        satfunc = case.model.fluid.satfunc
        pvt = case.model.fluid.pvt
        equilibrium = Equilibrium.from_deck(deck_file)
        plain_state, plain_rock = initialize_state_and_rock(
            reservoir=reservoir,
            pvt=pvt,
            deck_file=deck_file,
            equilibrium=equilibrium,
            satfunc=satfunc,
            temperature=200.0,
        )
        wanted = np.full(reservoir.n_cells, np.nan)
        # Every cell of the first layer asks for 0.05 more water than equilibrium gave it
        layer = np.arange(reservoir.n_cells) % 3 == 0
        wanted[layer] = np.clip(np.asarray(plain_state.water_saturation)[layer] + 0.05, 0.0, 1.0)
        rock = attrs.evolve(reservoir.rock, initial_water_saturation=wanted)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            state, new_rock = initialize_state_and_rock(
                reservoir=Reservoir(grid=reservoir.grid, rock=rock, regions=reservoir.regions),
                pvt=pvt,
                deck_file=deck_file,
                equilibrium=equilibrium,
                satfunc=satfunc,
                temperature=200.0,
            )
        return dict(
            wanted=wanted,
            plain=plain_state,
            state=state,
            rock=new_rock,
            warnings=[str(item.message) for item in caught],
            plain_rock=plain_rock,
        )

    def test_a_cell_with_swatinit_starts_at_it(self, run: dict[str, typing.Any]) -> None:
        honoured = np.asarray(run["rock"].drainage_endpoints.maximum_oil_water_capillary_pressure)
        honoured = np.isfinite(honoured)
        assert honoured.any()
        np.testing.assert_allclose(
            np.asarray(run["state"].water_saturation)[honoured], run["wanted"][honoured]
        )

    def test_a_cell_without_swatinit_keeps_what_equilibrium_gave_it(
        self, run: dict[str, typing.Any]
    ) -> None:
        free = ~np.isfinite(run["wanted"])
        np.testing.assert_allclose(
            np.asarray(run["state"].water_saturation)[free],
            np.asarray(run["plain"].water_saturation)[free],
        )

    def test_the_scaled_curve_gives_the_pressure_equilibrium_asked_for(
        self, run: dict[str, typing.Any], capillary_case: SimulationCase
    ) -> None:
        """Held at `SWATINIT` on the scaled curve, a cell sits at the pressure it was in equilibrium at."""
        from bores.initialization import compute_initial_capillary_pressures
        from bores.reservoir.model import Reservoir

        reservoir = capillary_case.model.reservoir
        satfunc = capillary_case.model.fluid.satfunc

        def pressures(rock: typing.Any, state: typing.Any) -> np.ndarray:
            return np.asarray(
                compute_initial_capillary_pressures(
                    reservoir=Reservoir(grid=reservoir.grid, rock=rock, regions=reservoir.regions),
                    water_saturation=state.water_saturation,
                    oil_saturation=state.oil_saturation,
                    gas_saturation=state.gas_saturation,
                    satfunc=satfunc,
                ).oil_water
            )

        honoured = np.isfinite(
            np.asarray(run["rock"].drainage_endpoints.maximum_oil_water_capillary_pressure)
        )
        held = pressures(run["rock"], run["state"])[honoured]
        asked = pressures(run["plain_rock"], run["plain"])[honoured]
        np.testing.assert_allclose(held, asked, rtol=1e-3, atol=1e-6)


class TestSwatinitNotHonoured:
    """A cell that cannot hold its `SWATINIT` keeps equilibrium's saturation, and is counted."""

    def honour(self, case: SimulationCase, target: float) -> typing.Any:
        from bores.initialization import scale_capillary_pressure_to_initial_water

        reservoir = case.model.reservoir
        n_cells = reservoir.n_cells
        return scale_capillary_pressure_to_initial_water(
            initial_water_saturation=np.full(n_cells, 0.5),
            capillary_target=np.full(n_cells, target),
            water_saturation=np.full(n_cells, 0.3),
            gas_saturation=np.zeros(n_cells),
            rock=reservoir.rock,
            satfunc=case.model.fluid.satfunc,
            saturation_region=np.ones(n_cells, dtype=np.int32),
        )

    @pytest.mark.parametrize("target", [0.0, -2.0, float("nan")])
    def test_no_positive_capillary_pressure_keeps_the_saturation(
        self, capillary_case: SimulationCase, target: float
    ) -> None:
        with pytest.warns(UserWarning, match="not honoured in 300 cell"):
            result = self.honour(capillary_case, target)
        assert not result.honoured.any()
        np.testing.assert_array_equal(result.water_saturation, 0.3)

    def test_a_cell_already_at_its_swatinit_is_not_counted(
        self, capillary_case: SimulationCase, recwarn: pytest.WarningsRecorder
    ) -> None:
        """In the water zone `SWATINIT` and equilibrium are both 1, so there is nothing to warn of."""
        from bores.initialization import scale_capillary_pressure_to_initial_water

        reservoir = capillary_case.model.reservoir
        n_cells = reservoir.n_cells
        result = scale_capillary_pressure_to_initial_water(
            initial_water_saturation=np.ones(n_cells),
            capillary_target=np.full(n_cells, -1.0),
            water_saturation=np.ones(n_cells),
            gas_saturation=np.zeros(n_cells),
            rock=reservoir.rock,
            satfunc=capillary_case.model.fluid.satfunc,
            saturation_region=np.ones(n_cells, dtype=np.int32),
        )
        assert not [w for w in recwarn if "not honoured" in str(w.message)]
        np.testing.assert_array_equal(result.water_saturation, 1.0)

    def test_a_positive_capillary_pressure_holds_it(self, capillary_case: SimulationCase) -> None:
        result = self.honour(capillary_case, 3.0)
        assert result.honoured.all()
        np.testing.assert_array_equal(result.water_saturation, 0.5)
        assert np.all(result.maximum_water_capillary_pressure > 0.0)


class TestSwatinitBelowConnate:
    """A cell whose `SWATINIT` is under its connate water starts its curve at `SWATINIT`."""

    def test_a_rock_without_swlpc_gets_a_complete_one(
        self, capillary_case: SimulationCase
    ) -> None:
        from bores.initialization import (
            rock_with_scaled_capillary_pressure,
            scale_capillary_pressure_to_initial_water,
        )

        reservoir = capillary_case.model.reservoir
        rock = reservoir.rock
        assert rock.capillary_connate_water_saturation is None
        n_cells = reservoir.n_cells
        below = np.full(n_cells, np.nan)
        below[::2] = rock.connate_water_saturation[::2] * 0.5
        result = scale_capillary_pressure_to_initial_water(
            initial_water_saturation=below,
            capillary_target=np.full(n_cells, 3.0),
            water_saturation=np.full(n_cells, 0.3),
            gas_saturation=np.zeros(n_cells),
            rock=rock,
            satfunc=capillary_case.model.fluid.satfunc,
            saturation_region=np.ones(n_cells, dtype=np.int32),
        )
        scaled = rock_with_scaled_capillary_pressure(rock=rock, result=result)
        start = scaled.capillary_connate_water_saturation
        np.testing.assert_allclose(start[::2], below[::2])
        np.testing.assert_allclose(start[1::2], rock.connate_water_saturation[1::2])


class TestLeverettJInversionWithEachCellsRock:
    """Cells of a Leverett J-function region are initialised on the curve of their own rock."""

    def table(self, *, porosity: float, permeability: float) -> typing.Any:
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

    def invert(self, table: typing.Any, rock: dict[str, np.ndarray] | None) -> typing.Any:
        from bores.initialization import get_saturations_from_capillary_pressure

        depths = np.array([10.0, 10.0])
        water_profile = (np.array([0.0, 100.0]), np.array([1000.0, 1043.0]))
        return get_saturations_from_capillary_pressure(
            depths=depths,
            oil_pressure=np.interp(depths, *water_profile) + 3.0,
            connate_water_saturation=np.full(2, 0.2),
            residual_oil_saturation_water=np.full(2, 0.2),
            residual_oil_saturation_gas=np.full(2, 0.1),
            residual_gas_saturation=np.full(2, 0.05),
            capillary_pressure=table,
            water_profile=water_profile,
            gas_profile=None,
            rock_overrides=rock,
        )

    def test_each_cell_matches_the_scalar_table_of_its_rock(self) -> None:
        rock = {"porosity": np.array([0.1, 0.3]), "permeability": np.array([100.0, 400.0])}
        per_cell = self.invert(self.table(porosity=0.2, permeability=100.0), rock)
        for cell, (porosity, permeability) in enumerate([(0.1, 100.0), (0.3, 400.0)]):
            scalar = self.invert(self.table(porosity=porosity, permeability=permeability), None)
            assert per_cell.water_saturation[cell] == pytest.approx(
                scalar.water_saturation[cell], abs=1e-6
            )
        assert per_cell.water_saturation[0] != pytest.approx(
            per_cell.water_saturation[1], abs=1e-3
        )


class LinearGasWaterCapillaryPressure:
    """`Pcgw = 6 (1 - Sw)`."""

    def evaluate(
        self,
        water_saturation: FloatArray[OneDimension],
        oil_saturation: FloatArray[OneDimension],
        gas_saturation: FloatArray[OneDimension],
        **endpoints: FloatArray[OneDimension],
    ) -> dict[str, FloatArray[OneDimension]]:
        return {"gas_water": 6.0 * (1.0 - np.asarray(water_saturation, dtype=float))}


class TestMaximumWaterSaturation:
    """Below the water contact a cell holds the largest water saturation of its tables, not 1."""

    MAXIMUM = 0.88
    SWC = 0.12

    def capillary_saturations(self, *, maximum: Number | None) -> CapillarySaturations:
        n = 3
        zeros = np.zeros(n)
        extra = {} if maximum is None else {"maximum_water_saturation": np.full(n, maximum)}
        return initialization.get_saturations_from_capillary_pressure(
            depths=np.array([0.0, 5.0, 10.0]),
            oil_pressure=np.full(n, 100.0),
            connate_water_saturation=np.full(n, self.SWC),
            residual_oil_saturation_water=zeros,
            residual_oil_saturation_gas=zeros,
            residual_gas_saturation=zeros,
            capillary_pressure=LinearCapillaryPressure(),  # type: ignore[arg-type]
            # Pcow = Po - Pw is 4, 0.1 and -20: far above, near and far below the contact
            water_profile=(np.array([0.0, 5.0, 10.0]), np.array([96.0, 99.9, 120.0])),
            gas_profile=None,
            saturation_samples=1001,
            **extra,  # type: ignore[arg-type]
        )

    def test_a_cell_far_below_the_contact_holds_the_largest_water_saturation(self) -> None:
        result = self.capillary_saturations(maximum=self.MAXIMUM)
        assert result.water_saturation[2] == pytest.approx(self.MAXIMUM)

    def test_the_transition_zone_above_the_largest_saturation_is_unchanged(self) -> None:
        # Pcow = 0.1 gives Sw = 0.975 on a curve to 1, which the table's end at 0.88 cuts off
        full = self.capillary_saturations(maximum=None)
        cut = self.capillary_saturations(maximum=self.MAXIMUM)
        assert full.water_saturation[2] == pytest.approx(1.0)
        assert cut.water_saturation[1] == pytest.approx(self.MAXIMUM)
        assert cut.water_saturation[0] == pytest.approx(full.water_saturation[0], abs=1e-3)

    def test_a_table_that_ends_at_one_gives_the_same_saturations(self) -> None:
        explicit = self.capillary_saturations(maximum=1.0)
        default = self.capillary_saturations(maximum=None)
        np.testing.assert_array_equal(explicit.water_saturation, default.water_saturation)

    @pytest.mark.parametrize("with_capillary_pressure", [True, False])
    def test_the_oil_left_below_the_contact_carries_the_dissolved_gas_of_its_depth(
        self, spe1: tuple[DeckFile, SimulationCase], with_capillary_pressure: bool
    ) -> None:
        from bores.reservoir.equilibrium.regions import EquilibriumRegion

        _, case = spe1
        tables = case.model.fluid.pvt.region(1).tables
        depths = np.array([8300.0, 8450.0, 8500.0])
        n = len(depths)
        zeros = np.zeros(n)
        arrays = initialization.initialize_center_point_equilibrium(
            region=EquilibriumRegion(
                datum_depth=8400.0,
                datum_pressure=4800.0,
                woc_depth=8420.0,
                goc_depth=None,
                unit_system=UnitSystem.FIELD,
            ),
            depths=depths,
            connate_water_saturation=np.full(n, self.SWC),
            maximum_water_saturation=np.full(n, self.MAXIMUM),
            oil_table=tables.oil,
            gas_table=tables.gas,
            water_table=tables.water,
            rsvd_table=None,
            rvvd_table=None,
            temperature=np.full(n, 200.0),
            unit_system=UnitSystem.FIELD,
            capillary_pressure=LinearCapillaryPressure() if with_capillary_pressure else None,  # type: ignore[arg-type]
            residual_oil_saturation_water=zeros,
            residual_oil_saturation_gas=zeros,
            residual_gas_saturation=zeros,
        )
        np.testing.assert_allclose(arrays.water_saturation[1:], self.MAXIMUM)
        np.testing.assert_allclose(1.0 - arrays.water_saturation[1:] - arrays.gas_saturation[1:], 1.0 - self.MAXIMUM)  # fmt: skip
        assert np.all(arrays.solution_gor[1:] > 0.0)

    @pytest.mark.parametrize("with_capillary_pressure", [True, False])
    def test_a_gas_water_model_holds_the_largest_water_saturation_below_the_contact(
        self, tables: PVTTables, with_capillary_pressure: bool
    ) -> None:
        from bores.initialization import initialize_gas_water_center_point_equilibrium
        from bores.reservoir.equilibrium.regions import EquilibriumRegion

        depths = np.array([7900.0, 8100.0, 8200.0])
        n = len(depths)
        arrays = initialize_gas_water_center_point_equilibrium(
            region=EquilibriumRegion(
                datum_depth=8000.0,
                datum_pressure=3500.0,
                woc_depth=8000.0,
                unit_system=UnitSystem.FIELD,
            ),
            depths=depths,
            connate_water_saturation=np.full(n, 0.2),
            maximum_water_saturation=np.full(n, 0.9),
            gas_table=tables.gas,
            water_table=tables.water,
            temperature=np.full(n, 200.0),
            unit_system=UnitSystem.FIELD,
            capillary_pressure=LinearGasWaterCapillaryPressure()
            if with_capillary_pressure
            else None,  # type: ignore[arg-type]
        )
        np.testing.assert_allclose(arrays.water_saturation[1:], 0.9)
        np.testing.assert_allclose(arrays.gas_saturation[1:], 0.1)

    def test_the_largest_water_saturation_is_the_scaled_one_where_end_points_scale(self) -> None:
        from bores.blackoil.satfunc.scaling.factories import EndpointScaling
        from tests.blackoil.satfunc.capillary_pressure.test_scaled import make_endpoints

        scaling = EndpointScaling(drainage=make_endpoints(maximum_water=0.8), n_cells=3)
        rock = SimpleNamespace(maximum_water_saturation=np.full(3, 0.9))
        largest = initialization.get_maximum_water_saturation(
            rock=rock,  # type: ignore[arg-type]
            scaling=scaling,
            satfunc=None,
            saturation_region=None,
            n_cells=3,
        )
        np.testing.assert_allclose(largest, 0.8)

    def test_the_largest_water_saturation_is_the_rock_s_when_nothing_scales(self) -> None:
        rock = SimpleNamespace(maximum_water_saturation=np.array([0.9, 0.85]))
        largest = initialization.get_maximum_water_saturation(
            rock=rock,  # type: ignore[arg-type]
            scaling=None,
            satfunc=None,
            saturation_region=None,
            n_cells=2,
        )
        np.testing.assert_allclose(largest, [0.9, 0.85])

    def test_the_largest_water_saturation_is_the_end_of_the_table_when_the_rock_gives_none(
        self,
    ) -> None:
        table = SimpleNamespace(get_maximum_water_saturation=lambda: 0.88)
        table_endpoints = {
            name: 0.0
            for name in (
                "get_connate_water_saturation",
                "get_critical_water_saturation",
                "get_connate_gas_saturation",
                "get_residual_gas_saturation",
                "get_maximum_gas_saturation",
                "get_residual_oil_saturation_water",
                "get_residual_oil_saturation_gas",
            )
        }
        for name, value in table_endpoints.items():
            setattr(table, name, lambda value=value: value)
        satfunc = SimpleNamespace(
            region=lambda number: SimpleNamespace(relative_permeability=table)
        )
        largest = initialization.get_maximum_water_saturation(
            rock=SimpleNamespace(maximum_water_saturation=None),  # type: ignore[arg-type]
            scaling=None,
            satfunc=satfunc,  # type: ignore[arg-type]
            saturation_region=np.ones(2, dtype=np.int32),
            n_cells=2,
        )
        np.testing.assert_allclose(largest, 0.88)

    def test_the_largest_water_saturation_is_one_when_nothing_gives_it(self) -> None:
        largest = initialization.get_maximum_water_saturation(
            rock=SimpleNamespace(maximum_water_saturation=None),  # type: ignore[arg-type]
            scaling=None,
            satfunc=None,
            saturation_region=None,
            n_cells=2,
        )
        np.testing.assert_allclose(largest, [1.0, 1.0])


class TestCapillaryInversionAtTheTablePoints:
    """The capillary pressure curves are sampled at the table's own saturations too."""

    WATER = np.array([0.2, 0.3, 0.55, 0.9, 1.0])
    PRESSURE = np.array([10.0, 6.0, 3.0, 0.5, 0.0])

    def table(self, axis: str = "water") -> typing.Any:
        from bores.blackoil.satfunc.capillary_pressure.tables import (
            ThreePhaseCapillaryPressureTable,
            TwoPhaseCapillaryPressureTable,
        )

        if axis == "water":
            oil_water = TwoPhaseCapillaryPressureTable(
                wetting_phase="water",
                non_wetting_phase="oil",
                reference_saturation=self.WATER,
                capillary_pressure=self.PRESSURE,
                reference_phase="wetting",
            )
        else:
            oil_water = TwoPhaseCapillaryPressureTable(
                wetting_phase="water",
                non_wetting_phase="oil",
                reference_saturation=(1.0 - self.WATER)[::-1],
                capillary_pressure=self.PRESSURE[::-1],
                reference_phase="non_wetting",
            )
        gas_oil = TwoPhaseCapillaryPressureTable(
            wetting_phase="oil",
            non_wetting_phase="gas",
            reference_saturation=np.array([0.0, 0.35, 0.8]),
            capillary_pressure=np.array([0.0, 1.0, 4.0]),
            reference_phase="non_wetting",
        )
        return ThreePhaseCapillaryPressureTable(oil_water_table=oil_water, gas_oil_table=gas_oil)

    def fractions(self, curve: str, axis: str = "water") -> np.ndarray:
        return initialization.get_table_saturation_fractions(
            capillary_pressure=self.table(axis),
            curve=curve,  # type: ignore[arg-type]
            connate_water_saturation=0.2,
            fractions=np.linspace(0.0, 1.0, 5),
        )

    @pytest.mark.parametrize("axis", ["water", "oil"])
    def test_the_water_curve_has_a_sample_at_each_table_saturation(self, axis: str) -> None:
        fractions = self.fractions("water", axis)
        sampled = 0.2 + fractions * (1.0 - 0.2)
        for saturation in self.WATER:
            assert np.min(np.abs(sampled - saturation)) < 1e-12

    def test_the_gas_curve_has_a_sample_at_each_table_saturation(self) -> None:
        sampled = self.fractions("gas") * (1.0 - 0.2)
        for saturation in (0.0, 0.35, 0.8):
            assert np.min(np.abs(sampled - saturation)) < 1e-12

    def test_the_samples_increase_and_do_not_repeat(self) -> None:
        fractions = self.fractions("water")
        assert fractions[0] == 0.0
        assert fractions[-1] == 1.0
        assert np.all(np.diff(fractions) > 0.0)

    def test_a_curve_that_is_not_tabulated_keeps_the_even_samples(self) -> None:
        even = np.linspace(0.0, 1.0, 5)
        result = initialization.get_table_saturation_fractions(
            capillary_pressure=LinearCapillaryPressure(),  # type: ignore[arg-type]
            curve="water",
            connate_water_saturation=0.2,
            fractions=even,
        )
        np.testing.assert_array_equal(result, even)

    @pytest.mark.parametrize("target", [6.0, 3.0, 0.5])
    def test_a_target_at_a_table_point_is_inverted_to_its_saturation_with_few_samples(
        self, target: float
    ) -> None:
        depths = np.array([10.0])
        water_profile = (np.array([0.0, 100.0]), np.array([1000.0, 1043.0]))
        zeros = np.zeros(1)
        result = initialization.get_saturations_from_capillary_pressure(
            depths=depths,
            oil_pressure=np.interp(depths, *water_profile) + target,
            connate_water_saturation=np.full(1, 0.2),
            residual_oil_saturation_water=zeros,
            residual_oil_saturation_gas=zeros,
            residual_gas_saturation=zeros,
            capillary_pressure=self.table(),
            water_profile=water_profile,
            gas_profile=None,
            saturation_samples=6,
        )
        expected = self.WATER[list(self.PRESSURE).index(target)]
        assert result.water_saturation[0] == pytest.approx(expected, abs=1e-3)


class TestIntegrateHydrostaticPressure:
    """A column takes a limited number of steps, however far apart the depths are."""

    @staticmethod
    def water_density(pressure: np.ndarray, depth: np.ndarray) -> np.ndarray:
        return np.full(np.shape(depth), 62.4)

    def test_a_column_within_the_limit_is_integrated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(initialization, "MAXIMUM_HYDROSTATIC_STEPS", 100)
        depths, pressures = initialization.integrate_hydrostatic_pressure(
            density_fn=self.water_density,
            reference_depth=0.0,
            reference_pressure=1000.0,
            endpoint_depth=100.0,
            gradient_factor=1.0,
            step=1.0,
        )
        assert len(depths) == 101
        assert pressures[-1] > pressures[0]

    @pytest.mark.parametrize("function", ["integrate_hydrostatic_pressure", "_rk4_march"])
    def test_a_column_over_the_limit_is_refused_before_it_is_allocated(
        self, function: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(initialization, "MAXIMUM_HYDROSTATIC_STEPS", 100)
        with pytest.raises(ValidationError, match="MAXIMUM_HYDROSTATIC_STEPS"):
            getattr(initialization, function)(
                density_fn=self.water_density,
                reference_depth=0.0,
                reference_pressure=1000.0,
                endpoint_depth=101.0,
                gradient_factor=1.0,
                step=1.0,
            )

    @pytest.mark.parametrize("function", ["integrate_hydrostatic_pressure", "_rk4_march"])
    @pytest.mark.parametrize("endpoint", [1e10, float("inf"), float("nan")])
    def test_a_corrupt_depth_is_refused(self, function: str, endpoint: float) -> None:
        with pytest.raises(ValidationError, match="hydrostatic column"):
            getattr(initialization, function)(
                density_fn=self.water_density,
                reference_depth=0.0,
                reference_pressure=1000.0,
                endpoint_depth=endpoint,
                gradient_factor=1.0,
                step=1.0,
            )


class TestGroupRegionNumbers:
    """Cells are grouped by their numbers in every region family without merging groups."""

    def test_small_numbers_keep_the_order_of_their_values(self) -> None:
        first = np.array([1, 1, 2, 2], dtype=np.int32)
        second = np.array([1, 2, 1, 2], dtype=np.int32)

        keys = initialization.group_region_numbers(first, second)

        assert keys.tolist() == [4, 5, 7, 8]

    def test_a_family_that_is_not_used_is_skipped(self) -> None:
        first = np.array([1, 2], dtype=np.int32)

        keys = initialization.group_region_numbers(first, None)

        assert keys.tolist() == [1, 2]

    def test_numbers_whose_product_would_wrap_still_give_distinct_groups(self) -> None:
        big = 2_000_000_000
        first = np.array([big, big, 1, 1], dtype=np.int32)
        second = np.array([big, 1, big, 1], dtype=np.int32)
        third = np.array([big, big, big, 1], dtype=np.int32)

        keys = initialization.group_region_numbers(first, second, third)

        assert len(np.unique(keys)) == 4
