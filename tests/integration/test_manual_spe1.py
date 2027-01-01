"""Tests that SPE1 built by hand, without its deck, runs as the case loaded from the deck does."""

import datetime

import numpy as np
import pandas as pd
import pytest

import bores
from bores.types import FluidPhase
from tests.factories import SPE1_DECK

TEMPERATURE = 200.0
COLUMNS = ["FOPR", "FGOR", "WBHP:PROD", "WBHP:INJ", "BPR:1,1,1", "BPR:10,10,3"]


def build_manual_spe1() -> bores.SimulationCase:
    """Builds SPE1 through the public API, as the README does, with one year of report times."""
    # Grid: 10 x 10 x 3 cells of 1000 ft, layers 20, 30 and 50 ft thick, tops at 8325 ft
    grid = bores.make_cartesian_grid(
        nx=10, ny=10, nz=3, dx=1000.0, dy=1000.0, dz=[20.0, 30.0, 50.0], origin=(0.0, 0.0, 8325.0)
    )

    # Relative permeability: water-oil against Sw, gas-oil against Sg. No capillary pressure
    oil_relperm = [1, 1, 0.997, 0.98, 0.7, 0.35, 0.2, 0.09, 0.021, 0.01, 0.001, 0.0001, 0, 0, 0]
    satfunc = bores.build_satfunc_from_tables(
        water_saturation=[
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
        ],
        water_relperm=[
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
        ],
        oil_water_relperm=oil_relperm,
        gas_saturation=[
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
        ],
        gas_relperm=[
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
        ],
        oil_gas_relperm=oil_relperm,
    )
    reservoir = bores.build_reservoir(
        grid,
        porosity=0.3,
        permeability=bores.layers(grid, [500.0, 50.0, 200.0]),  # mD, y and z alike
        satfunc=satfunc,
        rock_compressibility=3e-6,
        reference_pressure=14.7,
    )

    pvt = bores.build_pvt(
        oil=bores.LiveOil(
            solution_gor=[
                0.001,
                0.0905,
                0.18,
                0.371,
                0.636,
                0.775,
                0.93,
                1.27,
                1.27,
                1.618,
                1.618,
            ],
            pressure=[
                14.7,
                264.7,
                514.7,
                1014.7,
                2014.7,
                2514.7,
                3014.7,
                4014.7,
                9014.7,
                5014.7,
                9014.7,
            ],
            fvf=[1.062, 1.15, 1.207, 1.295, 1.435, 1.5, 1.565, 1.695, 1.579, 1.827, 1.737],
            viscosity=[1.04, 0.975, 0.91, 0.83, 0.695, 0.641, 0.594, 0.51, 0.74, 0.449, 0.631],
            solution_gor_unit="Mscf/STB",
        ),
        gas=bores.DryGas(
            pressure=[14.7, 264.7, 514.7, 1014.7, 2014.7, 2514.7, 3014.7, 4014.7, 5014.7, 9014.7],
            fvf=[166.666, 12.093, 6.274, 3.197, 1.614, 1.294, 1.08, 0.811, 0.649, 0.386],
            viscosity=[
                0.008,
                0.0096,
                0.0112,
                0.014,
                0.0189,
                0.0208,
                0.0228,
                0.0268,
                0.0309,
                0.047,
            ],
            fvf_unit="rb/Mscf",
        ),
        water=bores.WaterPVT(
            reference_pressure=4017.55, fvf=1.038, compressibility=3.22e-6, viscosity=0.318
        ),
        densities=bores.SurfaceDensities(oil=53.66, water=64.49, gas=0.0533),
        temperature=TEMPERATURE,
    )

    # Wells, placed by cell (counted from 0). The producer holds 20,000 STB/day of oil down to
    # 1000 psia, the injector puts in 100 MMscf/day of gas
    wells = bores.make_well_system(
        bores.make_producer(
            "PROD",
            wellbore_radius=0.25,
            preferred_phase=FluidPhase.OIL,
            target_rate=20_000.0,
            min_bhp=1000.0,
            group="G1",
            **bores.get_vertical_placement(grid, i=9, j=9, k=2),
        ),
        bores.make_injector(
            "INJ",
            injected_phase=FluidPhase.GAS,
            wellbore_radius=0.25,
            target_rate=100_000_000.0,  # scf/day
            max_bhp=9014.0,
            group="G1",
            **bores.get_vertical_placement(grid, i=0, j=0, k=0),
        ),
    )

    # Results at the end of each month, for one year
    report_times = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]).tolist()
    return bores.build_case(
        title="SPE1 by hand",
        reservoir=reservoir,
        pvt=pvt,
        satfunc=satfunc,
        temperature=TEMPERATURE,
        wells=wells,
        # 4800 psia at 8400 ft, oil with 1270 scf/STB, contacts outside the reservoir
        equilibrium=bores.build_equilibrium(
            datum_depth=8400.0,
            datum_pressure=4800.0,
            woc_depth=8450.0,
            goc_depth=8300.0,
            solution_gor=1270.0,
        ),
        report_times=report_times,
        quantities=[
            bores.FieldOilProductionRate(),
            bores.FieldGasOilRatio(),
            bores.WellBottomHolePressure(well_name="PROD"),
            bores.WellBottomHolePressure(well_name="INJ"),
            bores.BlockPressure(i=0, j=0, k=0),
            bores.BlockPressure(i=9, j=9, k=2),
        ],
        # DRSDT 0 stops free gas dissolving back into the oil
        runspec={
            "start_date": datetime.datetime(2015, 1, 1),
            "physics_options": {"maximum_solution_gor_increase_rate": 0.0},
        },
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
