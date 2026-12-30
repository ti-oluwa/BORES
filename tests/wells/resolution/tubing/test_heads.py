"""Tests for `bores.wells.resolution.tubing.heads`: the tubing head pressure in compiled code."""

import typing

import numpy as np
import pytest

from bores.types import PhaseValues
from bores.wells.base import WellType
from bores.wells.hydraulics.base import WellBoreModel, make_single_bore_tree
from bores.wells.hydraulics.hydrostatic import walk_hydrostatic_pressures_from_table
from bores.wells.hydraulics.tubing_fluids import (
    TubingFluidTable,
    build_tubing_fluid_table,
    compute_connection_surface_rates,
    evaluate_tubing_state,
)
from bores.wells.hydraulics.vfp import VFPTable
from bores.wells.resolution.status import (
    INVALID_TUBING_DIAMETER,
    MISSING_COLUMN_DENSITY,
    MISSING_SURFACE_DENSITY,
    MISSING_SURFACE_TENSION,
    MISSING_SURFACE_VISCOSITY,
    NON_FINITE_PRESSURE,
)
from bores.wells.resolution.sweep.inputs import (
    build_compiled_fluid_tables,
    build_compiled_surface_samples,
    build_compiled_vfp_tables,
    build_compiled_wellbores,
)
from bores.wells.resolution.tubing.heads import (
    classify_thp_failure,
    compute_datum_shift,
    compute_thp,
    compute_zero_flow_density,
    get_tubing_fluid_table,
    get_vfp_grid,
)
from bores.wells.runtime.workspace import ConnectionRates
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
        DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    return build_tubing_fluid_table(
        pvt_tables=case.model.fluid.pvt.regions[1].tables,
        temperature=200.0,
        gas_liquid_surface_tension=20.0,
    )


def get_zero_flow_density() -> float:
    """The density of the fluid in the tubing of a well that flows nothing, at the test conditions."""
    fluids = make_connection_fluids()
    return float(
        compute_zero_flow_density(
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
        )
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
    """The tubing head pressure of a well in compiled code."""

    @pytest.mark.parametrize("datum_depth", [REFERENCE_DEPTH, 2000.0, 30.0])
    @pytest.mark.parametrize("artificial_lift_quantity", [0.0, 25.0])
    @pytest.mark.parametrize("well_type", [WellType.PRODUCER, WellType.INJECTOR])
    def test_a_vfp_table_gives_a_thp_the_table_can_give_back(
        self, datum_depth: float, artificial_lift_quantity: float, well_type: WellType
    ) -> None:
        table = make_vfp_table(
            well_type=well_type,
            number=3,
            datum_depth=datum_depth,
            artificial_lift_quantities=(0.0, 50.0),
        )
        is_injector = well_type == WellType.INJECTOR
        surface = (
            PhaseValues(oil=0.0, water=SURFACE_RATES.water, gas=0.0)
            if is_injector
            else SURFACE_RATES
        )
        thp = find_thp_in_compiled_code(
            wellbore=None,
            table=table,
            artificial_lift_quantity=artificial_lift_quantity,
            surface_rates=surface,
            is_injector=is_injector,
            zero_flow_density=get_zero_flow_density(),
        )
        assert np.isfinite(thp)

    def test_a_datum_shift_is_the_weight_of_the_flowing_column(self) -> None:
        table = make_vfp_table(datum_depth=2000.0)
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
            zero_flow_density=get_zero_flow_density(),
        )
        assert shift > 0.0

    @pytest.mark.parametrize("correlation", sorted(WELLBORES))
    @pytest.mark.parametrize("with_table", [False, True])
    def test_a_correlation_gives_a_finite_thp_below_the_bhp(
        self, correlation: str, with_table: bool, tubing_fluids: TubingFluidTable
    ) -> None:
        wellbore = WELLBORES[correlation](
            tubing_inner_diameter=0.25,
            tubing_fluid_table=tubing_fluids if with_table else None,
        )
        thp = find_thp_in_compiled_code(
            wellbore=wellbore, table=None, zero_flow_density=get_zero_flow_density()
        )
        assert np.isfinite(thp)
        assert thp < 2500.0

    def test_a_vfp_table_that_gives_no_thp_gives_nan(self) -> None:
        table = make_vfp_table(bhp_falls_with_thp=True)
        assert np.isnan(find_thp_in_compiled_code(wellbore=None, table=table))


class TestFailureOfAThpThatIsNotFinite:
    """A correlation that cannot give a tubing head pressure gives `NaN`, and the cause is named."""

    NAN = float("nan")

    @staticmethod
    def classify(
        *, correlation: str, sample: typing.Any, rates: PhaseValues, diameter: float = 0.25
    ) -> int:
        wellbore = WELLBORES[correlation](tubing_inner_diameter=diameter)
        return classify_thp_failure(
            wellbores=build_compiled_wellbores(wellbore_models=[wellbore]),
            surface_samples=build_compiled_surface_samples(samples=[sample]),
            tubing_fluids=build_compiled_fluid_tables(wellbore_models=[wellbore]),
            row=0,
            rates=rates,
            zero_flow_density=float("nan"),
        )

    @pytest.mark.parametrize(
        ("correlation", "sample", "rates", "diameter", "code"),
        [
            ("beggs_brill", SURFACE, RESERVOIR_RATES, 0.0, INVALID_TUBING_DIAMETER),
            (
                "beggs_brill",
                SURFACE._replace(density=NAN),
                PhaseValues(oil=0.0, water=0.0, gas=0.0),
                0.25,
                MISSING_COLUMN_DENSITY,
            ),
            (
                "beggs_brill",
                SURFACE._replace(densities=PhaseValues(oil=NAN, water=62.0, gas=0.05)),
                RESERVOIR_RATES,
                0.25,
                MISSING_SURFACE_DENSITY,
            ),
            (
                "gray",
                SURFACE._replace(viscosities=PhaseValues(oil=0.8, water=NAN, gas=0.02)),
                RESERVOIR_RATES,
                0.25,
                MISSING_SURFACE_VISCOSITY,
            ),
            (
                "hagedorn_brown",
                SURFACE._replace(gas_liquid_surface_tension=NAN),
                RESERVOIR_RATES,
                0.25,
                MISSING_SURFACE_TENSION,
            ),
            (
                "homogeneous",
                SURFACE._replace(density=NAN, densities=PhaseValues(oil=NAN, water=NAN, gas=NAN)),
                RESERVOIR_RATES,
                0.25,
                MISSING_SURFACE_DENSITY,
            ),
            (
                "homogeneous",
                SURFACE._replace(
                    viscosity=NAN, viscosities=PhaseValues(oil=NAN, water=NAN, gas=NAN)
                ),
                RESERVOIR_RATES,
                0.25,
                MISSING_SURFACE_VISCOSITY,
            ),
            ("beggs_brill", SURFACE, RESERVOIR_RATES, 0.25, NON_FINITE_PRESSURE),
        ],
        ids=[
            "tubing_diameter",
            "column_density",
            "surface_density",
            "surface_viscosity",
            "surface_tension",
            "mixture_density",
            "mixture_viscosity",
            "nothing_found",
        ],
    )
    def test_each_cause_gets_its_own_code(
        self, correlation: str, sample: typing.Any, rates: PhaseValues, diameter: float, code: int
    ) -> None:
        assert (
            self.classify(correlation=correlation, sample=sample, rates=rates, diameter=diameter)
            == code
        )

    def test_a_phase_that_does_not_flow_needs_no_density_in_a_mixture(self) -> None:
        sample = SURFACE._replace(
            density=self.NAN, densities=PhaseValues(oil=62.0, water=self.NAN, gas=0.05)
        )
        rates = PhaseValues(oil=100.0, water=0.0, gas=10.0)
        assert self.classify(correlation="homogeneous", sample=sample, rates=rates) == (
            NON_FINITE_PRESSURE
        )

    @pytest.mark.parametrize("correlation", sorted(WELLBORES))
    def test_a_surface_sample_without_a_density_gives_a_thp_that_is_not_a_number(
        self, correlation: str
    ) -> None:
        wellbore = WELLBORES[correlation](tubing_inner_diameter=0.25)
        sample = SURFACE._replace(
            density=self.NAN, densities=PhaseValues(oil=self.NAN, water=self.NAN, gas=self.NAN)
        )
        value = compute_thp(
            wellbores=build_compiled_wellbores(wellbore_models=[wellbore]),
            surface_samples=build_compiled_surface_samples(samples=[sample]),
            vfps=build_compiled_vfp_tables(
                vfp_tables=[None], artificial_lift_quantities=np.zeros(1)
            ),
            tubing_fluids=build_compiled_fluid_tables(wellbore_models=[wellbore]),
            row=0,
            reference_depth=REFERENCE_DEPTH,
            reference_pressure=2500.0,
            rates=RESERVOIR_RATES,
            surface_rates=SURFACE_RATES,
            is_injector=False,
            fluids=make_connection_fluids(),
            connection_oil_rates=CONNECTION_OIL_RATES,
            connection_water_rates=CONNECTION_WATER_RATES,
            connection_gas_rates=CONNECTION_GAS_RATES,
            zero_flow_density=50.0,
        )
        assert np.isnan(value)


class TestPairwiseSum:
    """The sum is what `numpy` gives, bit for bit, whatever the number of values."""

    @pytest.mark.parametrize("count", [1, 3, 7, 8, 9, 15, 64, 127, 128, 129, 130, 255, 1000, 4097])
    def test_the_mean_has_the_bits_of_numpys(self, count: int) -> None:
        from bores.wells.resolution.tubing.heads import pairwise_mean

        values = np.random.default_rng(count).normal(3000.0, 300.0, count)
        assert pairwise_mean(values=values) == float(np.mean(values))


class TestHydrostaticColumnAtTheWellborePressure:
    """The column of a well without a wellbore model holds the stream at the wellbore's pressure."""

    @staticmethod
    def get_head(*, table: TubingFluidTable, reference_pressure: float) -> float:
        """The head from a datum 1000 above three connections at one depth down to them."""
        pressures = np.empty(3)
        walk_hydrostatic_pressures_from_table(
            reference_depth=8000.0,
            reference_measured_depth=8000.0,
            reference_pressure=reference_pressure,
            representative_depths=np.full(3, 9000.0),
            representative_measured_depths=np.full(3, 9000.0),
            connection_fluids=make_connection_fluids(),
            connection_oil_rates=CONNECTION_OIL_RATES,
            connection_water_rates=CONNECTION_WATER_RATES,
            connection_gas_rates=CONNECTION_GAS_RATES,
            tubing_fluid_table=table,
            is_injector=False,
            branches=make_single_bore_tree(),
            pressure_per_density_and_depth=1.0 / 144.0,
            pressures=pressures,
        )
        assert np.ptp(pressures) == 0.0
        return float(pressures[0]) - reference_pressure

    def test_the_column_is_the_weight_of_the_stream_at_the_pressure_of_each_depth(
        self, tubing_fluids: TubingFluidTable
    ) -> None:
        fluids = make_connection_fluids()
        rates = compute_connection_surface_rates(
            CONNECTION_OIL_RATES,
            CONNECTION_WATER_RATES,
            CONNECTION_GAS_RATES,
            fluids.oil_formation_volume_factors,
            fluids.water_formation_volume_factors,
            fluids.gas_formation_volume_factors,
            fluids.solution_gas_oil_ratios,
            fluids.vaporized_oil_gas_ratios,
            fluids.solution_gas_water_ratios,
            fluids.vaporized_water_gas_ratios,
            tubing_fluids.stb_to_volume_factor,
            False,
        )
        heads = []
        for reference_pressure in (1000.0, 3000.0):
            pressure = reference_pressure
            for _ in range(4000):
                state = evaluate_tubing_state(
                    tubing_fluids, pressure, *(float(rate.sum()) for rate in rates)
                )
                volumes, densities = np.array(state.rates), np.array(state.sample.densities)
                pressure += 0.25 / 144.0 * float(volumes @ densities / volumes.sum())
            head = self.get_head(table=tubing_fluids, reference_pressure=reference_pressure)
            assert head == pytest.approx(pressure - reference_pressure, rel=1e-3)
            heads.append(head)
        # The gas of the stream has expanded further at the lower pressure
        assert heads[0] < 0.8 * heads[1]
