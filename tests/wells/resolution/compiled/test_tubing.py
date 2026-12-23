"""Tests for `bores.wells.resolution.compiled.tubing`: the tubing head pressure in compiled code."""

import numpy as np
import pytest

from bores.types import PhaseValues
from bores.wells.base import WellType
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable, build_tubing_fluid_table
from bores.wells.hydraulics.vfp import VFPTable
from bores.wells.resolution.compiled.inputs import (
    build_compiled_fluid_tables,
    build_compiled_surface_samples,
    build_compiled_vfp_tables,
    build_compiled_wellbores,
)
from bores.wells.resolution.compiled.tubing import (
    compute_datum_shift,
    compute_thp,
    get_tubing_fluid_table,
    get_vfp_grid,
)
from bores.wells.resolution.tubing import (
    FlowingFluid,
    WellTubing,
    compute_datum_pressure_shift,
    compute_tubing_head_pressure,
    compute_zero_flow_density,
)
from bores.wells.workspace import ConnectionRates
from tests.wells.factories import (
    SURFACE,
    WELLBORES,
    make_connection_fluids,
    make_vfp_table,
)

pytestmark = pytest.mark.usefixtures("double_precision")

REFERENCE_DEPTH = 75.0
SURFACE_RATES = PhaseValues(oil=800.0, water=300.0, gas=900_000.0)
RESERVOIR_RATES = PhaseValues(oil=1200.0, water=300.0, gas=4000.0)
CONNECTION_OIL_RATES = np.array([500.0, 400.0, 300.0])
CONNECTION_WATER_RATES = np.array([100.0, 100.0, 100.0])
CONNECTION_GAS_RATES = np.array([1500.0, 1300.0, 1200.0])


@pytest.fixture(scope="module")
def tubing_fluids() -> TubingFluidTable:
    from bores.deck import DeckFile
    from bores.simulation.case.deck import load_case

    case = load_case(
        DeckFile.from_file("data/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    return build_tubing_fluid_table(
        pvt_tables=case.model.fluid.pvt.regions[1].tables,
        temperature=200.0,
        gas_liquid_surface_tension=20.0,
    )


def make_flowing_fluid() -> FlowingFluid:
    fluids = make_connection_fluids()
    return FlowingFluid(
        oil_densities=fluids.oil_densities,
        water_densities=fluids.water_densities,
        gas_densities=fluids.gas_densities,
        zero_flow_density=compute_zero_flow_density(
            well_indices=np.array([1.0, 2.0, 3.0]),
            oil_mobilities=fluids.oil_mobilities,
            water_mobilities=fluids.water_mobilities,
            gas_mobilities=fluids.gas_mobilities,
            oil_densities=fluids.oil_densities,
            water_densities=fluids.water_densities,
            gas_densities=fluids.gas_densities,
            oil_flows=True,
            water_flows=True,
            gas_flows=True,
        ),
    )


class TestJoinedTables:
    """Tables joined into flat arrays are read back as the tables they were made from."""

    def test_vfp_grids_read_back_from_the_joined_tables_are_the_tables_own(self) -> None:
        producer = make_vfp_table(artificial_lift_quantities=(0.0, 20.0, 40.0))
        injector = make_vfp_table(well_type=WellType.INJECTOR, number=4)
        vfps = build_compiled_vfp_tables(
            vfp_tables=[producer, None, injector, producer],
            artificial_lift_quantities=np.zeros(4),
        )
        assert vfps.well_indices.tolist() == [0, -1, 1, 0]
        for index, table in enumerate((producer, injector)):
            grid = get_vfp_grid(vfps=vfps, index=index)
            for name in grid._fields:
                np.testing.assert_array_equal(getattr(grid, name), getattr(table.grid, name))

    def test_a_tubing_fluid_table_read_back_from_the_joined_tables_is_the_tables_own(
        self, tubing_fluids: TubingFluidTable
    ) -> None:
        models = [
            WELLBORES["gray"](tubing_inner_diameter=0.25, tubing_fluid_table=tubing_fluids),
            WELLBORES["gray"](tubing_inner_diameter=0.25),
            WELLBORES["homogeneous"](
                tubing_inner_diameter=0.25,
                tubing_fluid_table=tubing_fluids,
                use_tubing_fluid_table=True,
            ),
        ]
        joined = build_compiled_fluid_tables(wellbore_models=models)
        assert joined.well_indices.tolist() == [0, -1, 0]
        assert joined.pressures_from_table.tolist() == [0, 0, 1]
        table = get_tubing_fluid_table(tables=joined, index=0)
        for name in table._fields:
            np.testing.assert_array_equal(getattr(table, name), getattr(tubing_fluids, name))


def find_thp_in_compiled_code(
    *,
    wellbore: WellBoreModel | None,
    table: VFPTable | None,
    artificial_lift_quantity: float = 0.0,
    surface_rates: PhaseValues = SURFACE_RATES,
    is_injector: bool = False,
    zero_flow_density: float = 50.0,
) -> float:
    """The tubing head pressure of a one-well pass, at a bottom-hole pressure of 2500."""
    return compute_thp(
        wellbores=build_compiled_wellbores(wellbore_models=[wellbore]),
        surface_samples=build_compiled_surface_samples(samples=[SURFACE]),
        vfps=build_compiled_vfp_tables(
            vfp_tables=[table],
            artificial_lift_quantities=np.array([artificial_lift_quantity]),
        ),
        tubing_fluids=build_compiled_fluid_tables(wellbore_models=[wellbore]),
        row=0,
        reference_depth=REFERENCE_DEPTH,
        reference_pressure=2500.0,
        rates=RESERVOIR_RATES,
        surface_rates=surface_rates,
        is_injector=is_injector,
        fluids=make_connection_fluids(),
        connection_oil_rates=CONNECTION_OIL_RATES,
        connection_water_rates=CONNECTION_WATER_RATES,
        connection_gas_rates=CONNECTION_GAS_RATES,
        zero_flow_density=zero_flow_density,
    )


class TestTubingHeadPressure:
    """The compiled tubing head pressure is the one the Python path finds."""

    @pytest.mark.parametrize("datum_depth", [REFERENCE_DEPTH, 2000.0, 30.0])
    @pytest.mark.parametrize("artificial_lift_quantity", [0.0, 25.0])
    @pytest.mark.parametrize("well_type", [WellType.PRODUCER, WellType.INJECTOR])
    def test_a_vfp_table_gives_the_thp_the_python_path_gives(
        self, datum_depth: float, artificial_lift_quantity: float, well_type: WellType
    ) -> None:
        table = make_vfp_table(
            well_type=well_type,
            number=3,
            datum_depth=datum_depth,
            artificial_lift_quantities=(0.0, 50.0),
        )
        is_injector = well_type == WellType.INJECTOR
        flowing = make_flowing_fluid()
        surface = (
            PhaseValues(oil=0.0, water=SURFACE_RATES.water, gas=0.0)
            if is_injector
            else SURFACE_RATES
        )
        expected = compute_tubing_head_pressure(
            tubing=WellTubing(None, table, artificial_lift_quantity, flowing),
            reference_depth=REFERENCE_DEPTH,
            reference_pressure=2500.0,
            rates=RESERVOIR_RATES,
            surface_rates=surface,
            surface_sample=None,
            is_injector=is_injector,
            connection_rates=ConnectionRates(
                oil=CONNECTION_OIL_RATES,
                water=CONNECTION_WATER_RATES,
                gas=CONNECTION_GAS_RATES,
            ),
        )
        assert (
            find_thp_in_compiled_code(
                wellbore=None,
                table=table,
                artificial_lift_quantity=artificial_lift_quantity,
                surface_rates=surface,
                is_injector=is_injector,
                zero_flow_density=flowing.zero_flow_density,
            )
            == expected
        )

    def test_a_datum_shift_is_the_weight_of_the_flowing_column(self) -> None:
        table = make_vfp_table(datum_depth=2000.0)
        flowing = make_flowing_fluid()
        rates = ConnectionRates(
            oil=CONNECTION_OIL_RATES, water=CONNECTION_WATER_RATES, gas=CONNECTION_GAS_RATES
        )
        shift = compute_datum_shift(
            vfps=build_compiled_vfp_tables(
                vfp_tables=[table], artificial_lift_quantities=np.zeros(1)
            ),
            table_index=0,
            reference_depth=REFERENCE_DEPTH,
            fluids=make_connection_fluids(),
            connection_oil_rates=rates.oil,
            connection_water_rates=rates.water,
            connection_gas_rates=rates.gas,
            zero_flow_density=flowing.zero_flow_density,
        )
        assert shift == compute_datum_pressure_shift(
            table=table,
            reference_depth=REFERENCE_DEPTH,
            flowing_fluid=flowing,
            connection_rates=rates,
        )
        assert shift > 0.0

    @pytest.mark.parametrize("correlation", sorted(WELLBORES))
    @pytest.mark.parametrize("with_table", [False, True])
    def test_a_correlation_gives_the_thp_the_python_path_gives(
        self, correlation: str, with_table: bool, tubing_fluids: TubingFluidTable
    ) -> None:
        wellbore = WELLBORES[correlation](
            tubing_inner_diameter=0.25,
            tubing_fluid_table=tubing_fluids if with_table else None,
        )
        flowing = make_flowing_fluid()
        expected = compute_tubing_head_pressure(
            tubing=WellTubing(wellbore, None, 0.0, flowing if with_table else None),
            reference_depth=REFERENCE_DEPTH,
            reference_pressure=2500.0,
            rates=RESERVOIR_RATES,
            surface_rates=SURFACE_RATES,
            surface_sample=SURFACE,
            is_injector=False,
            connection_rates=ConnectionRates(
                oil=CONNECTION_OIL_RATES,
                water=CONNECTION_WATER_RATES,
                gas=CONNECTION_GAS_RATES,
            ),
        )
        assert (
            find_thp_in_compiled_code(
                wellbore=wellbore, table=None, zero_flow_density=flowing.zero_flow_density
            )
            == expected
        )

    def test_a_vfp_table_that_gives_no_thp_gives_nan(self) -> None:
        table = make_vfp_table(bhp_falls_with_thp=True)
        assert np.isnan(find_thp_in_compiled_code(wellbore=None, table=table))
