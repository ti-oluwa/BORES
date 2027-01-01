"""Tests that SPE1 built by hand, without its deck, runs as the case loaded from the deck does."""

import datetime

import numpy as np
import pandas as pd
import pytest

import bores
from bores.blackoil.compile import compile_model
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.model import BlackOilModel
from bores.blackoil.pvt.data import PVTDataSet
from bores.blackoil.pvt.regions import (
    PVT,
    PVTRegion,
    build_gas_data_from_pvdg,
    build_oil_data_from_pvto,
    build_water_data_from_pvtw,
)
from bores.blackoil.pvt.static import StaticPVT
from bores.blackoil.pvt.tables import PVTTables
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.initialization import initialize_reservoir_state
from bores.reservoir.equilibrium.regions import DepthTable, Equilibrium, EquilibriumRegion
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import Regions
from bores.reservoir.rock import (
    Permeability,
    Rock,
    RockCompressibilityTable,
    RockCompressibilityTables,
)
from bores.reservoir.summary import BlockPressure
from bores.schedule.base import Schedule
from bores.schedule.summary import record_at
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.physics import PhysicsOptions
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import FluidPhase, Phases
from bores.wells.factories import make_injector, make_producer, make_well_controls, make_wells
from bores.wells.model import WellSystem
from bores.wells.summary import (
    FieldGasOilRatio,
    FieldOilProductionRate,
    WellBottomHolePressure,
)
from tests.factories import SPE1_DECK

FIELD = bores.UnitSystem.FIELD
TEMPERATURE = 200.0
COLUMNS = ["FOPR", "FGOR", "WBHP:PROD", "WBHP:INJ", "BPR:1,1,1", "BPR:10,10,3"]


def build_manual_spe1() -> bores.SimulationCase:
    """Builds SPE1 through the public API, as the README does, with one year of report times."""
    # Grid: 10 x 10 x 3 cells of 1000 ft, layers 20, 30 and 50 ft thick, tops at 8325 ft
    grid = make_cartesian_grid(
        nx=10,
        ny=10,
        nz=3,
        dx=1000.0,
        dy=1000.0,
        dz=np.array([20.0, 30.0, 50.0]),
        origin=(0.0, 0.0, 8325.0),
    )
    n = grid.n_cells
    layers = np.repeat([500.0, 50.0, 200.0], 100)  # permeability of each layer, mD

    # Relative permeability: water-oil against Sw, gas-oil against Sg
    sw = np.array([
        0.12,
        0.18,
        0.24,
        0.3,
        0.36,
        0.42,
        0.48,
        0.54,
        0.6,
        0.66,
        0.72,
        0.78,
        0.84,
        0.91,
        1.0,
    ])
    krw = np.array([
        0,
        4.64876033057851e-8,
        1.86e-7,
        4.18388429752066e-7,
        7.43801652892562e-7,
        1.16219008264463e-6,
        1.67355371900826e-6,
        2.27789256198347e-6,
        2.97520661157025e-6,
        3.7654958677686e-6,
        4.64876033057851e-6,
        5.625e-6,
        6.69421487603306e-6,
        8.05914256198347e-6,
        1e-5,
    ])
    krow = np.array([1, 1, 0.997, 0.98, 0.7, 0.35, 0.2, 0.09, 0.021, 0.01, 0.001, 0.0001, 0, 0, 0])
    sg = np.array([
        0,
        0.001,
        0.02,
        0.05,
        0.12,
        0.2,
        0.25,
        0.3,
        0.4,
        0.45,
        0.5,
        0.6,
        0.7,
        0.85,
        0.88,
    ])
    krg = np.array([
        0,
        0,
        0,
        0.005,
        0.025,
        0.075,
        0.125,
        0.19,
        0.41,
        0.6,
        0.72,
        0.87,
        0.94,
        0.98,
        0.984,
    ])
    krog = np.array([1, 1, 0.997, 0.98, 0.7, 0.35, 0.2, 0.09, 0.021, 0.01, 0.001, 0.0001, 0, 0, 0])
    relperm = ThreePhaseRelPermTable(
        oil_water_table=TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.WATER,
            non_wetting_phase=FluidPhase.OIL,
            reference_saturation=sw,
            wetting_phase_relative_permeability=krw,
            non_wetting_phase_relative_permeability=krow,
        ),
        gas_oil_table=TwoPhaseRelPermTable(
            wetting_phase=FluidPhase.OIL,
            non_wetting_phase=FluidPhase.GAS,
            reference_saturation=sg,
            reference_phase="non_wetting",
            wetting_phase_relative_permeability=krog,
            non_wetting_phase_relative_permeability=krg,
        ),
        mixing_rule="eclipse_rule",
    )
    # SPE1 has no capillary pressure, so the saturation functions have none
    satfunc = SatFunc({1: SatFuncTables(relative_permeability=relperm)})

    rock = Rock(
        porosity=np.full(n, 0.3),
        net_to_gross=np.ones(n),
        absolute_permeability=Permeability(x=layers),  # y and z are the same
        compressibility=RockCompressibilityTables.from_one(
            RockCompressibilityTable.from_rock_record(
                reference_pressure=14.7, rock_compressibility=3e-6
            )
        ),
        # The saturation end points of every cell, read off the curves above
        **Rock.get_saturation_endpoints(satfunc, np.ones(n, dtype=np.int64), n),
    )

    # PVT. The table builders take the numbers as a FIELD deck writes them (Rs in Mscf/STB,
    # gas formation volume factor in rb/Mscf)
    density = {"oil": 53.66, "water": 64.49, "gas": 0.0533}  # lbm/ft3 at surface conditions
    pvto = [  # Rs, pressure, Bo, viscosity
        (0.001, 14.7, 1.062, 1.04),
        (0.0905, 264.7, 1.15, 0.975),
        (0.18, 514.7, 1.207, 0.91),
        (0.371, 1014.7, 1.295, 0.83),
        (0.636, 2014.7, 1.435, 0.695),
        (0.775, 2514.7, 1.5, 0.641),
        (0.93, 3014.7, 1.565, 0.594),
        (1.27, 4014.7, 1.695, 0.51),
        (1.27, 9014.7, 1.579, 0.74),
        (1.618, 5014.7, 1.827, 0.449),
        (1.618, 9014.7, 1.737, 0.631),
    ]
    pvdg = [  # pressure, Bg, viscosity
        (14.7, 166.666, 0.008),
        (264.7, 12.093, 0.0096),
        (514.7, 6.274, 0.0112),
        (1014.7, 3.197, 0.014),
        (2014.7, 1.614, 0.0189),
        (2514.7, 1.294, 0.0208),
        (3014.7, 1.08, 0.0228),
        (4014.7, 0.811, 0.0268),
        (5014.7, 0.649, 0.0309),
        (9014.7, 0.386, 0.047),
    ]
    water = {
        "reference_pressure": 4017.55,
        "fvf": 1.038,
        "compressibility": 3.22e-6,
        "viscosity": 0.318,
    }
    fluids = PVTDataSet(
        oil=build_oil_data_from_pvto(
            [
                dict(zip(("solution_gor", "pressure", "fvf", "viscosity"), row, strict=True))
                for row in pvto
            ],
            density_record=density,
            temperature=TEMPERATURE,
            unit_system=FIELD,
        ),
        gas=build_gas_data_from_pvdg(
            [dict(zip(("pressure", "fvf", "viscosity"), row, strict=True)) for row in pvdg],
            density_record=density,
            temperature=TEMPERATURE,
            unit_system=FIELD,
        ),
        water=build_water_data_from_pvtw(
            water,
            density_record=density,
            temperature=TEMPERATURE,
            unit_system=FIELD,
        ),
    )
    static = StaticPVT(
        stock_tank_oil_density=density["oil"],
        stock_tank_water_density=density["water"],
        stock_tank_gas_density=density["gas"],
        water_reference_pressure=water["reference_pressure"],
        water_reference_fvf=water["fvf"],
        water_reference_compressibility=water["compressibility"],
        water_reference_viscosity=water["viscosity"],
        water_viscosibility=0.0,
    )
    tables = PVTTables.from_dataset(fluids, pvt=static)
    pvt = PVT({1: PVTRegion(static=static, tables=tables, unit_system=FIELD)})

    # Initial state: 4800 psia at 8400 ft, oil with 1270 scf/STB, contacts outside the reservoir
    reservoir = Reservoir(
        grid=grid, rock=rock, regions=Regions(saturation_region=np.ones(n, dtype=np.int64))
    )
    equilibrium = Equilibrium(
        regions={
            1: EquilibriumRegion(
                datum_depth=8400.0,
                datum_pressure=4800.0,
                woc_depth=8450.0,
                goc_depth=8300.0,
                rsvd_table=1,
            )
        },
        rsvd_tables={
            1: DepthTable(
                depths=np.array([8300.0, 8450.0]),
                values=np.array([1270.0, 1270.0]),  # scf/STB
                quantity="gas_oil_ratio",
            )
        },
    )
    state = initialize_reservoir_state(
        reservoir, pvt, equilibrium=equilibrium, satfunc=satfunc, temperature=TEMPERATURE
    )

    # Wells. A well is placed by where it is, not by cell numbers. Cell (10, 10) has its centre
    # at x = y = 9500 ft, and layer 3 runs from 8375 to 8425 ft
    producer, producer_control = make_producer(
        "PROD",
        surface_location=(9500.0, 9500.0),
        perforation_depths=(8375.0, 8425.0),
        reference_depth=8400.0,
        wellbore_radius=0.25,
        preferred_phase=FluidPhase.OIL,
        target_rate=20_000.0,  # STB/day of oil
        min_bhp=1000.0,
        group="G1",
    )
    injector, injector_control = make_injector(
        "INJ",
        injected_phase=FluidPhase.GAS,
        surface_location=(500.0, 500.0),
        perforation_depths=(8325.0, 8345.0),
        reference_depth=8335.0,
        wellbore_radius=0.25,
        target_rate=100_000_000.0,  # scf/day (100 MMscf/day)
        max_bhp=9014.0,
        group="G1",
    )
    model = BlackOilModel(
        reservoir=reservoir,
        fluid=BlackOil(pvt=pvt, satfunc=satfunc),
        wells=WellSystem(
            wells=make_wells(producer, injector),
            well_controls=make_well_controls(PROD=producer_control, INJ=injector_control),
        ),
    )

    # Results at the end of each month, for one year
    report_times = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]).tolist()
    quantities = [
        FieldOilProductionRate(),
        FieldGasOilRatio(),
        WellBottomHolePressure(well_name="PROD"),
        WellBottomHolePressure(well_name="INJ"),
        BlockPressure(i=0, j=0, k=0),
        BlockPressure(i=9, j=9, k=2),
    ]
    return bores.SimulationCase(
        title="SPE1 by hand",
        model=compile_model(model),
        source_model=model,
        initial_state=state,
        runspec=RunSpec(
            start_date=datetime.datetime(2015, 1, 1),
            # Which fluids there are, and that gas can dissolve in the oil
            phases=Phases(
                oil=True,
                water=True,
                gas=True,
                dissolved_gas_in_oil=True,
                vaporized_oil=False,
                dissolved_gas_in_water=False,
                vaporized_water=False,
                co2_storage=False,
            ),
            timer=bores.Timer(
                initial_step_size=1.0,
                maximum_step_size=365.0,
                minimum_step_size=0.01,
                simulation_time=report_times[-1],
                unit_system=FIELD,
            ),
            physics_options=PhysicsOptions(
                maximum_solution_gor_increase_rate=0.0,  # gas does not go back into the oil
                well_index_regime_constant=0.0,  # Peaceman's well index, as decks use
            ),
            newton_options=bores.NewtonOptions(linear_tolerance=1e-2),
            # These wells have no tubing model, so their columns are hydrostatic
            well_solve=WellSolveOptions(
                connection_pressure_mode=ConnectionPressureMode.HYDROSTATIC
            ),
        ),
        schedule=Schedule(items=[record_at(time=t, quantities=quantities) for t in report_times]),
    )


def run_to_table(case: bores.SimulationCase) -> pd.DataFrame:
    """Runs a case and gives its summary vectors by time."""
    *_, summary = case.run()
    return summary.report.as_dataframe().set_index("time")


class TestManualSPE1:
    """SPE1 assembled by hand, against the case its deck gives."""

    def test_it_gives_the_same_results_as_the_deck(self) -> None:
        by_hand = run_to_table(build_manual_spe1())
        from_deck = run_to_table(
            bores.load_case(bores.DeckFile(SPE1_DECK, encoding="utf-8"), temperature=TEMPERATURE)
        )
        times = by_hand.index
        assert len(times) == 12
        assert by_hand[COLUMNS].to_numpy() == pytest.approx(
            from_deck.loc[times, COLUMNS].to_numpy(), rel=1e-9
        )
